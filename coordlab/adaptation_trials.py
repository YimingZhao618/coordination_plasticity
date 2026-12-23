"""Cross-history single-member adaptation and continuation from a joint AB update."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from .h19_transfer import source_config
from .history_comparison import SCORES, behavior_counts, delivery_accuracy, mean_auc
from .order_kitchen import OrderKitchen
from .order_recurrent import RecurrentConfig, RecurrentEngine, advance_recurrent
from .order_runner import checkpoint_eval, evaluate
from .runner import Progress, key
from .storage import csv_file, dump, hashes, load, read_state, save_state
from .v2_protocol import ROUTES


def checked_restore(path, template):
    leaves, tree = jax.tree.flatten(template)
    restored = read_state(path, leaves)
    for expected, actual in zip(leaves, restored, strict=True):
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise ValueError(f"Checkpoint shape/dtype mismatch in {path}")
    return jax.tree.unflatten(tree, restored)


def entry_from(root, history, task, seed, trainer, engine):
    folder = root / f"seed{seed}" / f"{history}_{task}" / f"stage_20_{task}"
    if not (folder / "end.json").is_file():
        raise ValueError(f"Wait for the completed old-rule H20 stage: {folder}")
    start, end = load(folder / "start.json"), load(folder / "end.json")
    n = trainer.c.history_updates
    if (start["task"], start["seed"], start["route"], end["updates"]) != (task, seed, "ABC", n):
        raise ValueError(f"Wrong old-task training record in {folder}")
    ck = folder / f"u{n:05}" / "state.msgpack"
    template = trainer.initialize(key(seed, 0)), trainer.start(task == "beta", key(seed, 65, 20))
    model, _ = checked_restore(ck, template)
    if hashes(model) != end["outgoing"]:
        raise ValueError(f"Old-task learner hash mismatch in {ck}")
    return engine.enter(model)


def restore_joint(base, entry, engine, seed, old, target, mark):
    folder = base / "AB"
    start = dict(task=target, incoming=hashes(entry), route="AB", seed=seed)
    if load(folder / "start.json") != start:
        raise ValueError(f"AB predecessor mismatch in {folder}")
    point = folder / f"u{mark:05}"
    info = load(point / "summary.json")
    c = engine.c
    if (info["seed"], info["task"], info["update"], info["joint_steps"], info["episodes"]) != (
            seed, target, mark, mark*c.envs*c.rollout, c.episodes):
        raise ValueError(f"Wrong AB checkpoint metadata in {point}")
    ck = point / "state.msgpack"
    model, stream = checked_restore(ck, (entry, engine.start(target == "beta", key(seed, 73))))
    current = hashes(model)
    if current[2] != start["incoming"][2]:
        raise ValueError(f"Frozen C changed before the fork in {ck}")
    audit = base / "joint_compatibility" / point.name / "sources.json"
    if audit.exists():
        evidence = load(audit)
        expected = dict(seed=seed, source_update=mark, old_task=old, target=target,
                        joint_hashes=current, entry_hashes=start["incoming"])
        if any(evidence[k] != v for k, v in expected.items()):
            raise ValueError(f"AB hashes disagree with prior cross-evaluation in {audit}")
    print(f"Restored {ck} | prior AB hash audit={audit.exists()} | C unchanged", flush=True)
    return model, stream, sha256(ck.read_bytes()).hexdigest()


def mix(a, b, c):
    # Includes each selected member's optimizer. No shared trainable arrays.
    return jax.tree.map(lambda x, y, z: jnp.stack((x[0], y[1], z[2])), a, b, c)


def evaluation_schedule(c, start):
    if not 0 <= start < c.marks[-1] or (start and start not in c.marks):
        raise ValueError("Choose a saved AB update strictly before the original endpoint")
    dense = RecurrentConfig.load(Path(__file__).resolve().parents[1] / "configs/orders_rnn.json")
    marks = set(c.marks)
    if c.marks[-1] == dense.marks[-1]:
        marks.update(dense.marks)
    return tuple(sorted(n for n in marks if n >= start))


def check_config(c, other):
    # Older runs used fewer evaluation points. Do not import a different training budget.
    aligned = replace(other, seeds=c.seeds, marks=c.marks, pilot_marks=c.pilot_marks,
                      log_every=c.log_every)
    if aligned != c or other.marks[-1] != c.marks[-1]:
        raise ValueError("Short and comparison runs have different training/evaluation settings")


def prepare(args, c, trainer, engine):
    old, target = args.task, args.target
    base = args.root / f"seed{args.seed}" / f"{args.history}_{old}"
    entry = entry_from(args.root, args.history, old, args.seed, trainer, engine)
    if args.mode == "fork":
        model, stream, digest = restore_joint(base, entry, engine, args.seed, old, target, args.mark)
        return {"AB": model}, stream, {"source_sha256": digest}
    short = args.short_root or args.root
    check_config(c, source_config(short))
    s = entry_from(short, "short", old, args.seed, trainer, engine)
    letter = "R" if args.history == "repeat" else "L"
    sources = {"S": s, letter: entry}
    third = "S" if args.c_from == "short" else letter
    teams = {a+b: mix(x, y, sources[third]) for a, x in sources.items() for b, y in sources.items()}
    # Also evaluate the native team whose C is not used in this factorial block.
    other = letter if third == "S" else "S"
    teams[other*3] = sources[other]
    return teams, engine.start(target == "beta", key(args.seed, 73)), {
        "C": third, "short_root": str(short.resolve())}


def measure(evaluator, c, seed, task, n, point, model):
    row = checkpoint_eval(evaluator, c, seed, task, n, point, model.weights)
    with np.load(point / "episodes.npz", allow_pickle=False) as data:
        behavior = behavior_counts(data["events"], data["fields"].tolist())
    return {**row, "delivery_accuracy": delivery_accuracy(row), **behavior}


def summarize(rows):
    marks = [r["update"] for r in rows]
    result = dict(start=marks[0], end=marks[-1], points=len(marks),
                  additional_steps=rows[-1]["additional_steps"])
    for field in SCORES:
        values = [r[field] for r in rows]
        result[field+"_auc"] = mean_auc(marks, values)
        result[field+"_start"], result[field+"_end"] = values[0], values[-1]
    for field in ("first_correct_0", "first_correct_1", "no_delivery",
                  "fixed_opening", "correction_rate", "later_accuracy"):
        result[field+"_start"], result[field+"_end"] = rows[0][field], rows[-1][field]
    return result


def contrasts(scores, letter):
    """Change only one source at a time, holding the update mask and C fixed."""
    index = {(row["pair"], row["route"]): row for row in scores}
    for route in "AB":
        for changed in "AB":
            for fixed in ("S", letter):
                before, after = (("S"+fixed, letter+fixed) if changed == "A"
                                 else (fixed+"S", fixed+letter))
                s, other = index.get((before, route)), index.get((after, route))
                if s is None or other is None:
                    continue
                row = dict(route=route, changed=changed,
                           role="learner" if changed == route else "partner",
                           before=before, after=after)
                for score in SCORES:
                    for suffix in ("start", "auc", "end"):
                        field = f"{score}_{suffix}"
                        x, y = s[field], other[field]
                        row["delta_"+field] = y-x if x is not None and y is not None else None
                yield row

def run_branch(args, path, engine, evaluator, model, stream, route, progress, measurement=measure):
    c = engine.c
    start, last = c.marks[0], c.marks[-1]
    mask = (False, False, True) if route == "C" else ROUTES[route]
    incoming = hashes(model)
    label = f"{args.mode} seed{args.seed} {path.parent.name}/{route}"
    print(f"[{label}] u{start} -> u{last}", flush=True)
    rows = []
    previous = start
    for n in c.marks:
        point = path / f"u{n:05}"
        ck = point / "state.msgpack"
        if n > start:
            if ck.exists():
                model, stream = checked_restore(ck, (model, stream))
                progress.skipped += n-previous
            else:
                if (point / "summary.json").exists():
                    raise ValueError(f"Missing state for existing evaluation {point}")
                # Absolute update index, original schedule horizon, original RNG and GRU.
                model, stream = advance_recurrent(
                    engine, args.target == "beta", model, stream, previous, n, last,
                    progress, label, path / "log", jnp.array(mask))
                save_state(ck, jax.tree.leaves((model, stream)))
        row = measurement(evaluator, c, args.seed, args.target, n, point, model)
        rows.append(dict(additional_steps=(n-start)*c.envs*c.rollout, **row))
        csv_file(path / "curve.csv", rows)
        previous = n
    outgoing = hashes(model)
    if any(not learn and x != y for learn, x, y in zip(mask, incoming, outgoing, strict=True)):
        raise AssertionError(f"Frozen weights or optimizer changed in {path}")
    dump(path / "end.json", dict(route=route, incoming=incoming, outgoing=outgoing,
                                  start=start, updates=last, frozen_verified=True))
    result = summarize(rows)
    if args.mode == "fork" and route == "AB":
        # Exact replay is a diagnostic, not a requirement across different GPU kernels.
        original = args.root / f"seed{args.seed}" / f"{args.history}_{args.task}" / "AB"
        end = original / "end.json"
        matched = load(end)["outgoing"] == outgoing if end.exists() else None
        comparisons = []
        for row in rows:
            src = original / f"u{row['update']:05}" / "summary.json"
            if src.exists():
                reference = load(src)
                reference["delivery_accuracy"] = delivery_accuracy(reference)
                comparisons.append(dict(update=row["update"],
                                        **{"original_"+k: reference[k] for k in SCORES},
                                        **{"replay_"+k: row[k] for k in SCORES}))
        csv_file(path / "replay.csv", comparisons)
        dump(path / "replay.json", dict(original_end_hash_match=matched))
        print(f"[replay] original final learner hashes match: {matched}", flush=True)
    dump(path / "scores.json", result)


def trials(args, out, engine, teams, stream, metadata):
    c = engine.c
    manifest = out / "inputs.json"
    source = dict(schema=1, mode=args.mode, history=args.history, old=args.task, target=args.target,
                  root=str(args.root.resolve()), seed=args.seed, config=asdict(c),
                  incoming={name: hashes(team) for name, team in teams.items()}, **metadata)
    if manifest.exists():
        if load(manifest) != json.loads(json.dumps(source)):
            raise ValueError("Inputs changed. Choose a separate --out for this run.")
    else:
        if any(p.name != "run.lock" for p in out.iterdir()):
            raise ValueError(f"Unidentified trial files in {out}")
        dump(manifest, source)
    evaluator = evaluate(engine.env, c, engine)
    if args.mode == "cross":
        preflight = out / "compatibility.csv"
        if args.pairs and not preflight.exists():
            raise ValueError("First run cross without --pairs, then review compatibility.csv")
        baseline = []
        for pair, model in teams.items():
            for task in (args.task, args.target):
                row = measure(evaluator, c, args.seed, task, 0, out / pair / "baseline" / task, model)
                baseline.append(dict(team=pair[:2]+metadata["C"] if len(pair)==2 else pair,
                                     pair=pair, native_reference_only=len(pair)==3, **row))
        csv_file(preflight, baseline)
        if not args.pairs:
            print(f"Compatibility only. Review {preflight} before choosing --pairs.")
            return
        jobs = [(pair, route) for pair in args.pairs for route in ("A", "B")]
    else:
        jobs = [("AB", route) for route in args.routes]
    progress = Progress(len(jobs)*(c.marks[-1]-c.marks[0]), c)
    for pair, route in jobs:
        run_branch(args, out / pair / route, engine, evaluator, teams[pair], stream, route, progress)
        scores = []
        for path in sorted(out.glob("*/*/scores.json")):
            scores.append(dict(pair=path.parent.parent.name, route=path.parent.name,
                               **load(path)))
        csv_file(out / "scores.csv", scores)
        if args.mode == "cross":
            differences = list(contrasts(scores, "R" if args.history == "repeat" else "L"))
            if differences:
                csv_file(out / "contrasts.csv", differences)
    progress.print("finished adaptation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    cross = modes.add_parser("cross", help="Check compatibility before single-member adaptation")
    fork = modes.add_parser("fork", help="Resume A, B and AB from the same saved joint state")
    for p in (cross, fork):
        p.add_argument("--root", type=Path, required=True, help="Existing team3 result directory")
        p.add_argument("--history", choices=("repeat", "H20_L"), default="repeat")
        p.add_argument("--task", choices=("alpha", "beta"), default="alpha", help="Old rule")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out", type=Path, default=Path("results/adaptation"))
        p.add_argument("--require-gpu", action="store_true")
        p.add_argument("--audit-only", action="store_true", help="Restore and validate only, no output")
    cross.add_argument("--short-root", type=Path, help="Defaults to --root")
    cross.add_argument("--c-from", choices=("short", "other"), default="short")
    cross.add_argument("--pairs", nargs="+", help="A,B sources e.g. SS SR RS RR or SS SL LS LL")
    fork.add_argument("--mark", type=int, default=114)
    fork.add_argument("--routes", nargs="+", choices=("A", "B", "AB"), default=["A", "B", "AB"])
    args = parser.parse_args()
    args.target = "beta" if args.task == "alpha" else "alpha"
    if args.mode == "cross":
        letter = "R" if args.history == "repeat" else "L"
        allowed = {a+b for a in ("S", letter) for b in ("S", letter)}
        if args.pairs and (set(args.pairs)-allowed or len(set(args.pairs)) != len(args.pairs)):
            parser.error(f"Choose distinct pairs from {sorted(allowed)}")
        tag = f"cross_C_{args.c_from}"
    else:
        if args.mark <= 0 or len(set(args.routes)) != len(args.routes):
            parser.error("Use a positive saved update and distinct routes")
        tag = f"fork_u{args.mark:05}"
    if args.require_gpu and jax.default_backend() != "gpu":
        parser.error("GPU not detected")
    c = source_config(args.root)
    marks = evaluation_schedule(c, args.mark if args.mode == "fork" else 0)
    env = OrderKitchen(3, recurrent=True)
    trainer = RecurrentEngine(c, env, shared=c.shared_policy)
    engine = RecurrentEngine(replace(c, marks=marks), env, shared=False)
    teams, stream, metadata = prepare(args, c, trainer, engine)
    print(f"Validated {list(teams)} | {args.history} {args.task} -> {args.target} | "
          f"u{marks[0]}..u{marks[-1]} | {len(marks)} evaluations per route", flush=True)
    if args.audit_only:
        return
    out = (args.out / f"seed{args.seed}" / f"{args.history}_{args.task}" / tag).resolve()
    for root in (args.root, getattr(args, "short_root", None)):
        if root and out.is_relative_to(root.resolve()):
            parser.error("Trial output must be outside the source experiment")
    out.mkdir(parents=True, exist_ok=True)
    print("Output", out, flush=True)
    with (out / "run.lock").open("a") as lock:
        if sys.platform != "win32":
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trials(args, out, engine, teams, stream, metadata)


if __name__ == "__main__":
    main()
