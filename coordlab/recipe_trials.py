"""Four-recipe environment checks, recurrent PPO, and switch diagnostics."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
from pathlib import Path
import sys

import jax
import jax.numpy as j
import numpy as np

from .four_recipes import DISPLAY, RECIPES, FourRecipeKitchen, audit
from .order_kitchen import FIELDS
from .order_recurrent import RecurrentConfig, RecurrentEngine, advance_recurrent
from .order_runner import evaluate
from .recombine import combine_weights, member_audit, restore
from .runner import Progress, key
from .storage import csv_file, dump, hashes, load, put, read_state, result_root, save_state
from .v2_protocol import HISTORIES, ROUTES


def summarize(events):
    data = dict(zip(FIELDS, np.moveaxis(events, -1, 0), strict=True))
    correct, wrong = data["correct"], data["wrong"]
    attempts = correct + wrong
    right = correct[np.arange(len(correct)), attempts.argmax(axis=1)]
    result = dict(
        episodes=len(correct), soups=float(correct.sum(axis=1).mean()),
        wrong=float(wrong.sum(axis=1).mean()),
        return_unshaped=float(20*(correct-wrong).sum(axis=1).mean()),
        no_delivery=float((~attempts.any(axis=1)).mean()), first_correct=float(right.mean()),
    )
    for i in range(len(RECIPES)):
        selected = data["recipe"][:, 0] == i
        result[f"initial_{i}"] = int(selected.sum())
        result[f"first_correct_{i}"] = float(right[selected].mean()) if selected.any() else None
        result[f"served_{i}"] = int((data["dish"] == i).sum())
    result["invalid_dishes"] = int((data["dish"] == len(RECIPES)).sum())
    return result


def measure(evaluator, c, seed, task, mark, path, weights):
    dest = path / "summary.json"
    if dest.exists():
        return load(dest)
    events, actions = map(np.asarray, evaluator(weights, task == "beta", key(seed, 72)))
    result = dict(seed=seed, task=task, update=mark, **summarize(events))
    put(path / "episodes.npz", lambda f: np.savez_compressed(f, fields=FIELDS,
                                                          events=events, actions=actions))
    dump(dest, result)
    print(f"[four] seed={seed} {path.parent.name}/{task} u{mark} "
          f"net={result['return_unshaped']:.2f} first={result['first_correct']:.1%}",
          flush=True)
    return result


def stage(engine, evaluator, initial, seed, task, path, progress, route, rng, marks):
    c = engine.c
    member_mask = ROUTES[route]
    mask = j.ones(1, bool) if engine.shared else j.array(member_mask)
    if engine.shared and not all(member_mask):
        raise ValueError("A shared network requires joint updates")
    board = task == "beta"
    stream = engine.start(board, rng)
    model = initial
    origin = hashes(initial)
    metadata = dict(task=task, incoming=origin, route=route, seed=seed)
    manifest = path / "start.json"
    if manifest.exists() and load(manifest) != metadata:
        raise ValueError(f"Unexpected starting weights in {path}")
    dump(manifest, metadata)
    rows = []
    last = 0
    for mark in marks:
        point = path / f"u{mark:05}"
        checkpoint = point / "state.msgpack"
        if mark:
            if checkpoint.exists():
                leaves, tree = jax.tree.flatten((model, stream))
                model, stream = jax.tree.unflatten(tree, read_state(checkpoint, leaves))
                progress.skipped += mark - last
            else:
                label = f"four seed{seed} {path.parent.name}/{path.name} {task}"
                model, stream = advance_recurrent(engine, board, model, stream, last, mark,
                                                   marks[-1], progress, label, path / "log", mask)
                save_state(checkpoint, jax.tree.leaves((model, stream)))
        rows.append(measure(evaluator, c, seed, task, mark, point, model.weights))
        csv_file(path / "curve.csv", rows)
        last = mark
    outgoing = hashes(model)
    if not engine.shared and any(a != b and not update
                                 for a, b, update in zip(origin, outgoing, member_mask)):
        raise AssertionError(f"Frozen member changed in {path}")
    dump(path / "end.json", dict(outgoing=outgoing, updates=last))
    return model


def diagnose(c, root, history_engine, engine, evaluator, seeds, tasks, history):
    rows = []
    for seed in seeds:
        for old_task in tasks:
            target = "beta" if old_task == "alpha" else "alpha"
            base = root / f"seed{seed}" / f"{history}_{old_task}"
            if not (base / "switch_complete.json").exists():
                print(f"Pending switch {base}", flush=True)
                continue
            old_path = base / f"stage_20_{old_task}"
            old = restore(history_engine, old_path / f"u{c.history_updates:05}/state.msgpack",
                          seed, old_task)
            if hashes(old) != load(old_path / "end.json")["outgoing"]:
                raise ValueError(f"Invalid historical checkpoint in {base}")
            entry = engine.enter(old)
            singles = {}
            for route in ("A", "B"):
                path = base / route
                expected = dict(task=target, incoming=hashes(entry), route=route, seed=seed)
                if load(path / "start.json") != expected:
                    raise ValueError(f"Invalid branch origin in {path}")
                learner = restore(engine, path / f"u{c.marks[-1]:05}/state.msgpack", seed, target)
                if hashes(learner) != load(path / "end.json")["outgoing"]:
                    raise ValueError(f"Invalid final checkpoint in {path}")
                for i, name in enumerate("ABC"):
                    if name != route:
                        same = member_audit(entry, learner, i)
                        if not (same["weights_identical"] and same["optimizer_identical"]):
                            raise ValueError(f"Frozen member changed in {path}")
                singles[route] = learner
            combined = combine_weights(singles["A"], singles["B"], entry)
            for task in (target, old_task):
                path = base / "diagnostics" / "separate_then_recombine" / task
                result = measure(evaluator, c, seed, task, c.marks[-1], path, combined)
                rows.append(dict(history=base.name, combination="separate_then_recombine", **result))
            joint = base / "AB"
            expected = dict(task=target, incoming=hashes(entry), route="AB", seed=seed)
            if load(joint / "start.json") != expected:
                raise ValueError(f"Invalid AB origin in {base}")
            for mark in c.marks:
                current = (restore(engine, joint / f"u{mark:05}/state.msgpack", seed, target)
                           if mark else entry)
                frozen = member_audit(entry, current, 2)
                if not (frozen["weights_identical"] and frozen["optimizer_identical"]):
                    raise ValueError(f"C changed at AB update {mark}")
                if mark == c.marks[-1] and hashes(current) != load(joint / "end.json")["outgoing"]:
                    raise ValueError(f"Invalid AB checkpoint in {base}")
                teams = {
                    "current_A_old_B": combine_weights(current, entry, entry),
                    "old_A_current_B": combine_weights(entry, current, entry),
                    "current_AB": current.weights,
                }
                for name, weights in teams.items():
                    path = base / "diagnostics" / f"u{mark:05}" / name
                    result = measure(evaluator, c, seed, target, mark, path, weights)
                    rows.append(dict(history=base.name, combination=name, **result))
    if rows:
        label = "-".join(str(s) for s in seeds)
        csv_file(root / f"diagnostics_{history}_{label}_{'-'.join(tasks)}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "plan", "run", "report", "diagnose"))
    parser.add_argument("--change", choices=tuple(DISPLAY), required=True)
    parser.add_argument("--config", default="configs/orders_rnn.json")
    parser.add_argument("--out", default="results/four_recipes")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--task", choices=("alpha", "beta", "both"), default="both")
    parser.add_argument("--history", choices=tuple(HISTORIES), default="short")
    parser.add_argument("--switch", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    c = RecurrentConfig.load(args.config)
    if len(set(args.seeds)) != len(args.seeds) or set(args.seeds) - set(c.seeds):
        parser.error("Select distinct seeds from the configuration")
    if c.shaping_steps is None or c.envs % c.minibatches:
        parser.error("Recurrent training requires shaping steps and even minibatches")
    if args.require_gpu and jax.default_backend() != "gpu":
        parser.error("A GPU was requested but JAX did not detect one")
    src = Path(__file__).parent
    digest = hashlib.sha256()
    for f in [src / "four_recipes.py", Path(__file__), src / "recombine.py",
              *sorted(src.glob("order*.py")), *sorted((src / "_ocv2").glob("*.py"))]:
        digest.update(f.read_bytes().replace(b"\r\n", b"\n"))
    root = result_root(c, args.out) / f"{args.change}_{digest.hexdigest()[:12]}"
    print("Output", root.resolve(), flush=True)
    tasks = ("alpha", "beta") if args.task == "both" else (args.task,)
    count = len(args.seeds) * len(tasks)
    total = count * (len(HISTORIES[args.history])*c.history_updates +
                     (4*c.marks[-1] if args.switch else 0))
    if args.action == "plan":
        print("Updates", total, "joint steps", total*c.envs*c.rollout, flush=True)
        return
    if args.action == "check":
        rows = audit(args.change)
        csv_file(root / "audit.csv", rows)
        print(f"Checked {len(rows)} scripted one-order scenarios", flush=True)
        return
    env = FourRecipeKitchen(args.change)
    history_engine = RecurrentEngine(c, env, shared=c.shared_policy)
    engine = RecurrentEngine(c, env, shared=False)
    history_eval = evaluate(env, c, history_engine)
    evaluator = evaluate(env, c, engine)
    if args.action == "diagnose":
        diagnose(c, root, history_engine, engine, evaluator, args.seeds, tasks, args.history)
        return
    if args.action == "run":
        dump(root / "config.json", dict(members=3, change=args.change, recipes=RECIPES,
                                       config=asdict(c)))
        progress = Progress(total, c)
        for seed in args.seeds:
            for old_task in tasks:
                target = "beta" if old_task == "alpha" else "alpha"
                sequence = tuple(old_task if t == "alpha" else target
                                 for t in HISTORIES[args.history])
                base = root / f"seed{seed}" / f"{args.history}_{old_task}"
                base.mkdir(parents=True, exist_ok=True)
                with ExitStack() as stack:
                    if sys.platform != "win32":
                        import fcntl
                        lock = stack.enter_context((base / "run.lock").open("a"))
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    model = history_engine.initialize(key(seed, 0))
                    for i, task in enumerate(sequence, 21-len(sequence)):
                        model = stage(history_engine, history_eval, model, seed, task,
                                      base / f"stage_{i:02}_{task}", progress, "ABC",
                                      key(seed, 65, i), c.pilot_points())
                    measure(history_eval, c, seed, target, 0, base / "flip", model.weights)
                    if args.switch:
                        entry = engine.enter(model)
                        for route in ROUTES:
                            marks = (0,) if route == "frozen" else c.marks
                            adapted = stage(engine, evaluator, entry, seed, target, base / route,
                                            progress, route, key(seed, 73), marks)
                            measure(evaluator, c, seed, old_task, marks[-1],
                                    base / route / "revisit", adapted.weights)
                    dump(base / ("switch_complete.json" if args.switch else "pilot_complete.json"),
                         dict(seed=seed, history=args.history, task=old_task, change=args.change))
        progress.print("finished four recipes")
    rows = []
    for seed in args.seeds:
        for task in tasks:
            base = root / f"seed{seed}" / f"{args.history}_{task}"
            paths = [(f"stage_20_{task}", c.history_updates), ("flip", None)]
            if args.switch:
                paths.extend((route, 0 if route == "frozen" else c.marks[-1]) for route in ROUTES)
            for route, mark in paths:
                path = base / route / (f"u{mark:05}" if mark is not None else "") / "summary.json"
                if not path.exists():
                    print("Pending", path, flush=True)
                    continue
                result = load(path)
                old_eval = base / route / "revisit" / "summary.json"
                rows.append(dict(history=base.name, branch=route,
                                 old_task_net=load(old_eval)["return_unshaped"] if old_eval.exists() else None,
                                 **result))
    if rows:
        dest = root / f"{args.history}_{'-'.join(tasks)}_{'switch' if args.switch else 'pilot'}_s{'-'.join(map(str, args.seeds))}.csv"
        csv_file(dest, rows)
        print("Report", dest, flush=True)


if __name__ == "__main__":
    main()
