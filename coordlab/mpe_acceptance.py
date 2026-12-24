"""Four matched controls on native MEAL MPE. Plan/report do not import JAX."""
import argparse
from pathlib import Path

import numpy as np

from .mpe_evaluation import Evaluation, _digest
from .mpe_protocol import folder, jobs, marks, probe_marks
from .mpe_report import report
from .storage import csv_file, dump, hashes, load, read_state, save_state


def _sources():
    base = Path(__file__).parent
    files = [*base.glob("mpe_*.py"), *(base / "_meal/env/mpe").glob("*.py"),
             *(base / name for name in ("ippo.py", "runner.py", "storage.py", "protocol.py"))]
    return _digest(*(np.frombuffer(p.read_bytes().replace(b"\r\n", b"\n"), np.uint8)
                     for p in sorted(files)))


def _run_job(root, spec, job, engines, evaluations, initial, progress, members="ABC"):
    import jax
    import jax.numpy as j
    from .runner import key

    stage = root / job.name
    done_file = stage / "complete.json"
    latest = stage / "resume.msgpack"
    if done_file.exists():
        if not (stage / "weights.msgpack").is_file():
            raise FileNotFoundError(f"Missing completed weights at {stage}")
        progress.skipped += job.updates
        print(f"[skip] {job.name}, {job.updates} completed", flush=True)
        return

    eng = engines[job.train_map]
    # All adaptations start with the same anchor weights and fresh Adam.
    model = eng.enter(initial)
    start_hashes = hashes(model)
    # Use one random stream for paired adaptation; held-out evaluations use 31..34.
    tag = (19, job.train_map) if job.is_history else ((20,) if job.name == "anchor" else (21,))
    stream = eng.start(False, key(spec["seed"], *tag))
    last = -1
    if latest.exists():
        step, model, stream = read_state(latest, (j.asarray(0, j.int32), model, stream))
        last = int(step)
        if last not in marks(spec, job):
            raise ValueError("Resume step not on this protocol's grid")
        progress.skipped += last
        print(f"[resume] {job.name} u{last}/{job.updates}", flush=True)

    grid = marks(spec, job)
    checkpoints = set(grid)
    probes = probe_marks(spec, job)
    mask = j.asarray([member in members for member in "ABC"], dtype=bool)
    rows = []
    for u in range(job.updates + 1):
        if u > last and u:
            model, stream, _ = eng.update(model, stream, False, mask, 0.)
            progress.done += 1
        if u not in checkpoints:
            continue
        for target in job.test_maps:
            loc = folder(root, job, target, u)
            if u <= last:
                cached = load(loc / "summary.json")
                stats = {k: v for k, v in cached.items() if k not in
                         ("initial_sha256", "horizon", "probes")}
            else:
                stats = evaluations[target].measure(model.weights, loc, u in probes)
            rows.append(dict(update=u, steps=u * spec["envs"] * 32, target=target, **stats))
            if u > last:
                print(f"[{job.name} → {target} u{u}] coverage={stats['coverage']:.3f} "
                      f"full={stats['full_time']:.3f} duplicate+gap={stats['duplicate_with_gap']:.3f}",
                      flush=True)
        if u > last:
            csv_file(stage / "curve.csv", rows)
            save_state(stage / "weights" / f"u{u:05d}.msgpack", model.weights)
            state = (j.asarray(u, j.int32), model, stream)
            save_state(latest, state)
            if len(grid) > 1 and u == grid[1]:
                # Check an actual nonzero update, including Adam and the live rollouts.
                recovered = read_state(latest, state)
                if (jax.tree.structure(state) != jax.tree.structure(recovered) or
                        not all(a.dtype == b.dtype and np.array_equal(a, b)
                                for a, b in zip(jax.tree.leaves(jax.device_get(state)),
                                                jax.tree.leaves(jax.device_get(recovered)), strict=True))):
                    raise RuntimeError(f"Checkpoint round-trip failed: {latest}")
                print(f"[checkpoint verified] {job.name} u{u} model, Adam, RNG and environments",
                      flush=True)
            if u == 0 or u == job.updates or u % spec["log_every"] == 0:
                progress.print(f"MPE {spec['history']} seed{spec['seed']} {job.name} {u}/{job.updates}")

    if not all(np.isfinite(x).all() for x in jax.tree.leaves(jax.device_get(model))):
        raise FloatingPointError(f"Non-finite parameters: {job.name}")
    end_hashes = hashes(model)
    for index, member in enumerate("ABC"):
        if member not in members and start_hashes[index] != end_hashes[index]:
            raise RuntimeError(f"Frozen member {member} changed in {job.name}")
    save_state(stage / "weights.msgpack", model.weights)
    dump(done_file, dict(start=start_hashes, end=end_hashes, updates=job.updates,
                         train_map=job.train_map, test_maps=list(job.test_maps)))


def run(root, spec, anchor_only, require_gpu):
    import jax
    from .mpe_sequence import build_engine
    from .runner import Progress, key

    if require_gpu and jax.default_backend() != "gpu":
        raise RuntimeError("No GPU backend. Refusing a silent CPU training run.")
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "inputs.json"
    if manifest.exists():
        if load(manifest) != spec:
            raise ValueError("Different configuration/source. Use a fresh output directory.")
    elif any(root.iterdir()):
        raise ValueError("Unrecognized experiment directory")
    else:
        dump(manifest, spec)
    plan = list(jobs(spec))
    if anchor_only:
        plan = [job for job in plan if job.is_pretraining]
    engines, evaluators = {}, {}
    def register(layout):
        if layout not in engines:
            eng = build_engine(layout, spec["envs"], spec["episodes"])
            engines[layout] = eng
            evaluators[layout] = Evaluation(eng, spec, layout)
        return engines[layout]

    base = register(spec["common_map"])
    progress = Progress(sum(j.updates for j in plan), base.c)
    initial = base.initialize(key(spec["seed"], 11))
    previous = initial
    anchor = None
    for index, job in enumerate(plan, 1):
        # Scratch always gets the untrained network. Only H1..H19 feed H20.
        parent = previous if job.is_pretraining else (anchor if job.from_anchor else initial)
        print(f"[{spec['history']} seed{spec['seed']} {index}/{len(plan)}] "
              f"{job.name} train={job.train_map} test={job.test_maps}", flush=True)
        if not (root / job.name / "complete.json").exists():
            for layout in (job.train_map, *job.test_maps):
                register(layout)
        _run_job(root, spec, job, engines, evaluators, parent, progress)
        meta = load(root / job.name / "complete.json")
        if meta["start"] != hashes(base.enter(parent)):
            raise RuntimeError(f"Wrong initial weights or Adam state for {job.name}")
        if job.is_pretraining:
            previous = initial._replace(weights=read_state(root / job.name / "weights.msgpack",
                                                           initial.weights))
            if job.name == "anchor":
                anchor = previous
            else:
                engines.pop(job.train_map, None)
                evaluators.pop(job.train_map, None)
    progress.print("finished MPE")
    if not anchor_only:
        report(root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plan", "run", "report"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--history", choices=("S", "L"), default="S")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--common-map", type=int, default=300)
    p.add_argument("--targets", nargs="+", type=int, default=[1000, 1001, 1002, 1003])
    p.add_argument("--envs", type=int, default=128)
    p.add_argument("--episodes", type=int, default=144)
    p.add_argument("--anchor-updates", type=int, default=256)
    p.add_argument("--updates", type=int, default=512)
    p.add_argument("--scratch-updates", type=int)
    p.add_argument("--eval-every", type=int, default=4)
    p.add_argument("--log-every", type=int, default=16)
    p.add_argument("--peer-repeats", type=int, default=24)
    p.add_argument("--anchor-only", action="store_true", help="Stop after the common map")
    p.add_argument("--require-gpu", action="store_true")
    args = p.parse_args()
    root = args.out / f"seed{args.seed}"
    if args.mode == "report":
        report(root)
        return
    spec = {k: v for k, v in vars(args).items()
            if k not in ("mode", "out", "anchor_only", "require_gpu")}
    if spec["scratch_updates"] is None:
        spec["scratch_updates"] = args.updates
    spec.update(schema=2, horizon=100, rollout=32, source=_sources())
    if args.log_every < 1:
        p.error("log-every must be positive")
    try:
        tasks = list(jobs(spec))
    except ValueError as exc:
        p.error(str(exc))
    if args.mode == "plan":
        if args.anchor_only:
            tasks = [job for job in tasks if job.is_pretraining]
        for job in tasks:
            print(f"{job.name} train={job.train_map} test={job.test_maps} updates={job.updates}")
        print("Frozen = old at update zero. Training joint steps:",
              sum(x.updates for x in tasks) * args.envs * 32)
    else:
        run(root, spec, args.anchor_only, args.require_gpu)


if __name__ == "__main__":
    main()
