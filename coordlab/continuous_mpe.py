"""Continue the saved S and L20 teams through four consecutive detection maps."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from .mpe_acceptance import _run_job, _sources
from .mpe_evaluation import Evaluation
from .mpe_pilot import summarize
from .mpe_protocol import Job, routes
from .mpe_report import profile, records
from .storage import csv_file, dump, hashes, load, read_state

TEAMS = ("L20", "S")
MEASURES = ("coverage", "full_time", "reach", "time_near", "first_distinct")


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def endpoint(stage, updates, layout):
    meta = load(stage / "complete.json")
    if meta["updates"] != updates or meta["train_map"] != layout:
        raise ValueError(f"Unexpected endpoint metadata: {stage}")
    weights = stage / "weights.msgpack"
    if file_hash(weights) != file_hash(stage / "weights" / f"u{updates:05d}.msgpack"):
        raise ValueError(f"Endpoint and checkpoint weights differ: {stage}")
    return weights


def acceptance_inputs(root, seed):
    specs, anchors = {}, {}
    for team in TEAMS:
        history = "L" if team == "L20" else "S"
        source = root / history / f"seed{seed}"
        spec = load(source / "inputs.json")
        if spec["history"] != history or spec["seed"] != seed:
            raise ValueError(f"Unexpected history or seed: {source}")
        if spec["schema"] != 2 or spec["common_map"] != 300 or spec["rollout"] != 32 or spec["horizon"] != 100:
            raise ValueError(f"Incompatible acceptance schema: {source}")
        specs[team] = {k: v for k, v in spec.items() if k != "history"}
        anchors[team] = endpoint(source / "anchor", spec["anchor_updates"], spec["common_map"])
    if specs["L20"] != specs["S"]:
        raise ValueError("Saved L20 and S came from different acceptance configurations")
    return specs["L20"], anchors


def summarize_windows(stage, updates):
    curves = {route: records(stage / route / "behavior.csv") for route in routes()}
    # Keep the original pilot's 512-update budget visible even in the extended run.
    for stop in (512, updates) if updates > 512 else (updates,):
        row = dict(window_updates=stop)
        for field in MEASURES:
            base = float(curves["frozen"][0][field])
            a = {"frozen": base}
            for route, curve in curves.items():
                if route == "frozen":
                    continue
                part = [p for p in curve if int(p["update"]) <= stop]
                if int(part[-1]["update"]) != stop:
                    raise ValueError(f"Missing u{stop} in {stage / route}")
                a[route] = profile([int(p["steps"]) for p in part],
                                   [float(p[field]) for p in part])["auc"]
            single = float(np.mean([a[member] for member in "ABC"]))
            row.update({field + "_frozen": base, field + "_I": single,
                        field + "_J": a["ABC"], field + "_I_gain": single-base,
                        field + "_J_gain": a["ABC"]-base, field + "_G": a["ABC"]-single,
                        field + "_ABC_minus_best_double": a["ABC"]-max(a[r] for r in ("AB", "AC", "BC"))})
        yield row


def run(root, spec, anchors, history_source, build_engine, progress_type, key):
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "inputs.json"
    identity = dict(config=spec, acceptance=history_source, source=_sources(),
                    entry=sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                    anchors={name: file_hash(path) for name, path in anchors.items()})
    if manifest.exists():
        if load(manifest) != identity:
            raise ValueError("Changed settings, weights, or source. Use a fresh --out")
    else:
        if any(root.iterdir()):
            raise ValueError("Unrecognized output directory")
        dump(manifest, identity)

    seed, updates = spec["seed"], spec["updates"]
    total = len(TEAMS) * len(spec["targets"]) * (len(routes())-1) * updates
    engines = {}
    evaluations = {}
    all_scores, all_windows = [], []
    lineage_rows = []
    progress = None
    for team in TEAMS:
        previous = anchors[team]
        for number, target in enumerate(spec["targets"], 21):
            if target not in engines:
                engines[target] = build_engine(target, spec["envs"], spec["episodes"])
                evaluations[target] = Evaluation(engines[target], spec, target)
            engine = engines[target]
            if progress is None:
                progress = progress_type(total, engine.c)
            stage = root / team / f"H{number}_map{target}"
            lineage = dict(phase=f"H{number}", layout=target,
                           from_phase="H20" if number == 21 else f"H{number-1}",
                           input_sha256=file_hash(previous))
            lineage_file = stage / "lineage.json"
            if lineage_file.exists():
                if load(lineage_file) != lineage:
                    raise ValueError(f"Starting checkpoint changed: {stage}")
            else:
                if stage.exists() and any(stage.iterdir()):
                    raise ValueError(f"Missing starting checkpoint record: {stage}")
                dump(lineage_file, lineage)
            initial = engine.initialize(key(seed, 11))
            start = initial._replace(weights=read_state(previous, initial.weights))
            expected_hashes = hashes(engine.enter(start))
            for route in routes():
                frozen = route == "frozen"
                job = Job(route, target, (target,), 0 if frozen else updates, True)
                print(f"[{team} H{number} map{target}] {route}", flush=True)
                _run_job(stage, dict(spec, history=f"{team}/H{number}"), job,
                         engines, evaluations, start, progress, members="" if frozen else route)
                meta = load(stage / route / "complete.json")
                if meta["start"] != expected_hashes or meta["updates"] != job.updates:
                    raise ValueError(f"Wrong branch start or budget: {stage / route}")
                for index, member in enumerate("ABC"):
                    if (frozen or member not in route) and meta["end"][index] != expected_hashes[index]:
                        raise ValueError(f"Frozen member {member} changed: {stage / route}")
            # Only the ABC endpoint feeds the next stage. All routes start at the same checkpoint.
            previous = endpoint(stage / "ABC", updates, target)
            scores, _ = summarize(stage, target, team)
            all_scores.extend(dict(stage=number, **row) for row in scores)
            all_windows.extend(dict(team=team, stage=number, target=target, **row)
                               for row in summarize_windows(stage, updates))
            lineage_rows.append(dict(team=team, **lineage, abc_sha256=file_hash(previous)))
            csv_file(root / "scores.csv", all_scores)
            csv_file(root / "sequence.csv", all_windows)
            csv_file(root / "lineage.csv", lineage_rows)
            row = all_windows[-1]
            print(f"[result] {team} H{number} map{target} "
                  f"coverage I={row['coverage_I']:.4f} J={row['coverage_J']:.4f} G={row['coverage_G']:+.4f} "
                  f"full I={row['full_time_I']:.4f} J={row['full_time_J']:.4f} G={row['full_time_G']:+.4f}",
                  flush=True)
    progress.print("finished H21–H24 main sequence")
    print("Results:", root, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--input", type=Path, default=Path("results/mpe_sl_1224"))
    parser.add_argument("--out", type=Path, default=Path("results/mpe_main_h21_h24"))
    parser.add_argument("--targets", type=int, nargs=4)
    parser.add_argument("--updates", type=int, default=1024)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    source, anchors = acceptance_inputs(args.input, args.seed)
    targets = list(source["targets"] if args.targets is None else args.targets)
    if len(targets) != 4 or set(targets) != set(source["targets"]):
        parser.error("--targets must be an ordering of the four held-out acceptance maps")
    every = source["eval_every"]
    if every < 1 or args.updates < every or args.updates % every or (args.updates >= 512 and 512 % every):
        parser.error("--updates and the secondary 512-update checkpoint must fit the evaluation grid")
    output = args.out / f"seed{args.seed}"
    if output.resolve().is_relative_to(args.input.resolve()):
        parser.error("Output must be outside the acceptance archive")
    spec = dict(source, updates=args.updates, targets=targets)
    if args.plan:
        for team in TEAMS:
            print(f"{team} loads {anchors[team]} then follows {targets}")
        batch = spec["envs"] * spec["rollout"]
        total = len(TEAMS) * len(targets) * (len(routes())-1) * args.updates
        print(f"{total:,} updates, {total * batch:,} joint training steps. No training in plan.")
        return

    import fcntl
    import jax
    from .mpe_sequence import build_engine
    from .runner import Progress, key

    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"seed{args.seed}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Already running: {output}") from exc
        run(output, spec, anchors, source, build_engine, Progress, key)


if __name__ == "__main__":
    main()
