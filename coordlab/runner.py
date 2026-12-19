import itertools
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict

import jax
import numpy as np

from .ippo import Engine, mask_for
from .kitchen import FIELDS, audit
from .protocol import BASELINE, HISTORY, LEVELS, ROUTES, Map, history_maps, target
from .storage import dump, fingerprint, hashes, load, put, read_state, save_state


def key(seed, *parts):
    k = jax.random.PRNGKey(seed)
    for x in parts:
        k = jax.random.fold_in(k, x)
    return k


def gpu():
    if jax.default_backend() != "gpu":
        return str(jax.devices()[0])
    idx = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    try:
        s = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                idx,
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        )
        u, m, t = s.splitlines()[0].split(", ")
        return f"GPU {idx} {u}% {m}/{t} MiB"
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return str(jax.devices()[0])


class Progress:
    def __init__(self, total, c):
        self.start = time.monotonic()
        self.done = 0
        self.skipped = 0
        self.total = total
        self.batch = c.envs * c.rollout

    def print(self, label):
        used = (time.monotonic() - self.start) / 3600
        n = self.done + self.skipped
        eta = f"{used * (self.total - n) / self.done:.2f} h" if self.done else "..."
        print(
            f"[{label}] {n}/{self.total} updates | {n * self.batch:,} joint steps | "
            f"elapsed {used:.2f} h | ETA ~{eta} | {gpu()}",
            flush=True,
        )


def measure(e, model, board, rng, route, path):
    """Save every eval action and initial orientation. A paired key never depends on history."""
    data = jax.device_get(e.evaluate(model.weights, board, rng, mask_for(route)))
    if not all(np.isfinite(x).all() for x in data.values()):
        raise FloatingPointError(f"Non-finite evaluation: {path}")
    put(path.with_suffix(".npz"), lambda f: np.savez_compressed(f, **data))
    soups = data["delivered"].sum(1)
    summary = {
        "rate": float(data["hits"].mean()),
        "soups": float(soups.mean()),
        "return_unshaped": float(20 * soups.mean()),
        "individual": data["delivered"].mean(0).tolist(),
        "entropy": data["entropy"].mean(0).tolist(),
        "inactive": data["inactive"].tolist(),
        "norm": data["norm"].tolist(),
        "events": dict(zip(FIELDS, data["events"].mean(0).T.tolist())),
    }
    if route != "J" and int(board.spec[0]) == 0:
        i = "ABC".index(route)
        other = soups - data["delivered"][:, i]
        if np.any(other > e.c.low_ref_cap):
            raise RuntimeError("Reference delivery cap violated")
        summary["learner_served_rate"] = float((data["delivered"][:, i] > 0).mean())
    dump(path.with_suffix(".json"), summary)
    return summary


def schedule_scales(c, n, end):
    """Use the start of rollout n for both learning rate and shaping."""
    elapsed = (n - 1) * c.envs * c.rollout
    horizon = getattr(c, "shaping_steps", None)
    fraction = elapsed / horizon if horizon else (n - 1) / max(1, end - 1)
    lr = 1 - (n - 1) / end if getattr(c, "anneal_lr", False) else 1.
    return np.float32(c.shaping * max(0., 1 - fraction)), np.float32(lr)


def advance(e, board, model, stream, start, stop, end, route, progress, label, log,
            *, update_mask=None, script_mode=None, donor=None, activity_window=None):
    c = e.c
    mask = mask_for(route) if update_mask is None else update_mask
    event_names = getattr(e.env, "event_names", ())
    interval = {}
    since = start
    for n in range(start + 1, stop + 1):
        scale, lr_scale = schedule_scales(c, n, end)
        model, stream, metrics = e.update(model, stream, board, mask, scale, script_mode, donor, lr_scale)
        if event_names:
            for name in (*event_names, "orders"):
                interval[name] = interval.get(name, 0) + metrics[name]
        progress.done += 1
        if activity_window is not None:
            activity_window.append(np.asarray(metrics['unit_activity']))
        if n == 1 or n % c.log_every == 0 or n == stop:
            m, totals = jax.device_get((metrics, interval))
            totals = {k: int(v) for k, v in totals.items()}
            if not all(np.isfinite(x).all() for x in m.values()):
                raise FloatingPointError(label + " invalid loss or gradient")
            dump(
                log / f"u{n:05}.json",
                dict(
                    update=n,
                    shaping=float(scale), lr=float(lr_scale * c.lr),
                    interval_start=since + 1, interval_events=totals,
                    **{a: x.tolist() for a, x in m.items() if a != 'unit_activity'},
                ),
            )
            details = ""
            if totals:
                details = (f" u{since+1}-{n} take={totals['onion_taken']} "
                           f"start={totals['started']} put={totals['first_placed']} "
                           f"recv={totals['accepted']} load={totals['loaded']} "
                           f"plate={totals['plate_taken']} useful={totals['useful_plate']} "
                           f"scoop={totals['scooped']} "
                           f"serve={totals['orders']} shape={scale:.3f} lr={lr_scale*c.lr:.2g}")
            progress.print(f"{label} {n}/{end}{details}")
            interval = {}
            since = n
    return model, stream


def history(e, root, seed, group, model, layouts, progress):
    c = e.c
    for segment, i in enumerate(HISTORY[group], 1):
        folder = root / "history" / f"{segment:02}_H{i:02}"
        ck = folder / "end.msgpack"
        b = e.env.board(layouts[i])
        # Align the last task across histories, and align L/R by stage.
        rng = key(seed, 1, 20 - len(HISTORY[group]) + segment)
        stream = e.start(b, rng)
        if ck.exists():
            model, _ = read_state(ck, (model, stream))
            progress.skipped += c.history_updates
            continue
        if not (folder / "initial.json").exists():
            measure(e, model, b, key(seed, 2, i), "J", folder / "initial")
        model, stream = advance(
            e,
            b,
            model,
            stream,
            0,
            c.history_updates,
            c.history_updates,
            "J",
            progress,
            f"seed{seed} {group} {segment}/{len(HISTORY[group])} H{i}",
            folder / "log",
        )
        result = measure(e, model, b, key(seed, 2, i), "J", folder / "final")
        print(
            f"[history] H{i} rate={result['rate']:.3f} soups={result['soups']:.2f}",
            flush=True,
        )
        save_state(ck, (model, stream))
    return model


def old_scores(e, model, layouts, seed, folder):
    for name, b, i in (
        ("H20", layouts[20], 20),
        ("anchor", Map("high", *BASELINE), 21),
    ):
        measure(e, model, e.env.board(b), key(seed, 2, i), "J", folder / name)


def branch(e, folder, seed, layouts, group, pair, kind, route, model, progress):
    c = e.c
    b = e.env.board(target(pair, kind))
    label = f"seed{seed} {group} D{pair} {kind}/{route}"
    folder = folder / f"D{pair}" / kind / route
    level = LEVELS.index(kind)
    stream = e.start(b, key(seed, 3, pair, level))
    original = hashes(model)
    if (folder / "done.json").exists():
        audit_record = load(folder / "done.json")
        if audit_record["initial"] != original or not audit_record["frozen_ok"]:
            raise RuntimeError("Checkpoint origin mismatch")
        progress.skipped += c.marks[-1]
        return
    last = 0
    for n in c.marks:
        path = folder / f"u{n:05}"
        ck = path / "state.msgpack"
        if ck.exists():
            model, stream = read_state(ck, (model, stream))
            progress.skipped += n - last
            last = n
            continue
        if n:
            model, stream = advance(
                e,
                b,
                model,
                stream,
                last,
                n,
                c.marks[-1],
                route,
                progress,
                label,
                folder / "log",
            )
        summary = measure(
            e, model, b, key(seed, 4, pair, level, n), route, path / "eval"
        )
        current = hashes(model)
        if any(
            old != new and not active
            for old, new, active in zip(original, current, ROUTES[route])
        ):
            raise RuntimeError(f"Frozen learner changed: {label}")
        dump(path / "hashes.json", current)
        print(
            f"[eval] {label} u{n} rate={summary['rate']:.3f} soups={summary['soups']:.2f}",
            flush=True,
        )
        save_state(ck, (model, stream))
        last = n
    old_scores(e, model, layouts, seed, folder / "after")
    dump(
        folder / "done.json",
        {"initial": original, "final": hashes(model), "frozen_ok": True},
    )


def run(c, root, seeds, require_gpu=False):
    print("JAX", jax.__version__, jax.devices(), flush=True)
    if require_gpu and jax.default_backend() != "gpu":
        raise RuntimeError("Requested GPU but JAX has no GPU device")
    root.mkdir(exist_ok=True, parents=True)
    dump(root / "config.json", asdict(c))
    progress = Progress(c.budget()["updates"] // len(c.seeds) * len(seeds), c)
    for seed in seeds:
        if (root / f"seed{seed}" / "complete.json").exists():
            print(f"seed{seed} already complete", flush=True)
            progress.skipped += c.budget()["updates"] // len(c.seeds)
    pending = [s for s in seeds if not (root / f"seed{s}" / "complete.json").exists()]
    if not pending:
        return
    report = audit(c, root / "audit" / f"worker{pending[0]}")
    dump(root / "audit" / f"worker{pending[0]}" / "maps.json", report)
    e = Engine(c)
    for seed in pending:
        folder = root / f"seed{seed}"
        folder.mkdir(exist_ok=True, parents=True)
        lock = folder / ".running"
        try:
            with lock.open("x") as f:
                f.write(f"host={platform.node()} pid={os.getpid()}\n")
        except FileExistsError:
            raise RuntimeError(
                f"Seed locked. Check the recorded host and pid before clearing {lock}"
            ) from None
        try:
            layouts = history_maps(seed, c.shuffle_early)
            start = e.initialize(key(seed, 0))
            dump(
                folder / "manifest.json",
                {
                    "seed": seed,
                    "config": asdict(c),
                    "fingerprint": fingerprint(c),
                    "python": sys.version,
                    "jax": jax.__version__,
                    "device": str(jax.devices()[0]),
                    "initial": hashes(start),
                    "history": {i: m.json() for i, m in layouts.items()},
                    "anchor": Map("high", *BASELINE).json(),
                    "target_layouts": report,
                    "schedule": {g: HISTORY[g] for g in c.histories},
                },
            )
            for group in c.histories:
                d = folder / group
                trained = history(e, d, seed, group, start, layouts, progress)
                old_scores(e, trained, layouts, seed, d / "before")
                entry = e.enter(trained)
                for pair, kind, route in itertools.product(c.pairs, LEVELS, ROUTES):
                    branch(
                        e, d, seed, layouts, group, pair, kind, route, entry, progress
                    )
            dump(
                folder / "complete.json", {"fingerprint": fingerprint(c), "seed": seed}
            )
        finally:
            lock.unlink(missing_ok=True)
    progress.print("finished")
