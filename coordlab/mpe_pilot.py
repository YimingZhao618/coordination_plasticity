"""Paired map-300 replay and independent experiment-7 branches from saved teams."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from .mpe_acceptance import _run_job, _sources
from .mpe_evaluation import Evaluation
from .mpe_metrics import groups, mean, member_matrix, paired
from .mpe_protocol import Job, folder, jobs, routes
from .mpe_report import arrays, profile, records
from .storage import csv_file, dump, load, read_state

TARGETS = (1003, 1002)
MATCH = ("coverage", "full_time", "reach", "time_near")


def behavior(path):
    stats = arrays(path / "stats.npz")
    trace = arrays(path / "natural.npz")
    dist = np.linalg.norm(trace["agents"][:, :, :, None] - trace["goals"][:, None, None], axis=-1)
    near = (dist < .2).any(axis=-1)
    first = member_matrix(stats, "first")
    fields = {k: stats[k] for k in ("coverage", "full_time", "duplicate_with_gap",
                                    "obstacle_contact", "stable_assignment", "early_same_goal")}
    fields["reach"] = near.any(1).mean(1)
    fields["time_near"] = near.sum(1).mean(1)
    fields["first_distinct"] = (np.sort(first, axis=1) == np.arange(3)).all(1)
    for i, member in enumerate("ABC"):
        fields["reach_" + member] = near[:, :, i].any(1)
        fields["time_near_" + member] = near[:, :, i].sum(1)
    return fields


def compare(candidate, reference):
    result = {k: mean(v) for k, v in candidate.items()}
    for k in MATCH:
        delta = candidate[k].astype(float) - reference[k]
        result[k + "_delta"] = mean(delta)
        result[k + "_paired_se"] = float(np.std(delta, ddof=1) / np.sqrt(len(delta)))
    # Fractions and time near a goal expressed as a fraction of the 100-step episode.
    result["distance"] = float(np.mean([abs(result[k + "_delta"]) / (100 if k == "time_near" else 1)
                                        for k in MATCH]))
    return result


def inputs(root, seed):
    sources = {}
    settings = {}
    for history in ("S", "L"):
        base = root / history / f"seed{seed}"
        spec = load(base / "inputs.json")
        if spec["history"] != history or spec["seed"] != seed:
            raise ValueError("Unexpected source history or seed")
        settings[history] = {k: v for k, v in spec.items() if k != "history"}
        for job in jobs(spec):
            if not job.is_pretraining:
                continue
            label = "S" if history == "S" else ("L20" if job.name == "anchor" else
                                                "L" + job.name.split("_")[1])
            stage = base / job.name
            meta = load(stage / "complete.json")
            path = stage / "weights.msgpack"
            if meta["updates"] != job.updates or meta["train_map"] != job.train_map:
                raise ValueError(f"Incorrect source stage: {stage}")
            if path.read_bytes() != (stage / "weights" / f"u{job.updates:05d}.msgpack").read_bytes():
                raise ValueError(f"Endpoint weights differ: {path}")
            sources[label] = (path, meta, job)
    if settings["S"] != settings["L"] or settings["L"]["common_map"] != 300:
        raise ValueError("Incompatible source runs")
    return settings["L"], sources


def load_team(initial, source):
    import jax
    path, _, _ = source
    team = initial._replace(weights=read_state(path, initial.weights))
    if not all(np.isfinite(v).all() for v in jax.tree.leaves(team.weights)):
        raise ValueError(f"Nonfinite weights: {path}")
    return team


def replay(root, spec, sources, engine, initial):
    import time

    evaluation = Evaluation(engine, spec, 300)
    ref = sources["S"]
    original = folder(ref[0].parent.parent, ref[2], 300, ref[2].updates)
    digest = load(original / "summary.json")["initial_sha256"]
    started = time.monotonic()
    results = []
    for label, source in sources.items():
        dest = root / "replay" / label
        if not (dest / "summary.json").exists():
            team = load_team(initial, source)
            evaluation.measure(team.weights, dest, False)
        else:
            print(f"[skip] {label} map300", flush=True)
        if load(dest / "summary.json")["initial_sha256"] != digest:
            raise ValueError("Replay positions differ from the original S run")
        current = behavior(dest)
        if label == "S":
            reference = current
            if not np.allclose(current["coverage"], behavior(original)["coverage"], atol=1e-6):
                raise ValueError("S replay did not reproduce the original coverage")
        row = dict(team=label, layout=source[2].train_map, **compare(current, reference))
        results.append(row)
        csv_file(root / "match.csv", results)
        done = len(results)
        elapsed = (time.monotonic() - started) / 3600
        eta = elapsed * (len(sources) - done) / done
        print(f"[map300 {done}/{len(sources)}] {label} coverage={row['coverage']:.4f} "
              f"full={row['full_time']:.4f} ETA ~{eta:.3f} h", flush=True)
    ranked = sorted(results[1:], key=lambda r: r["distance"])
    csv_file(root / "ranked.csv", ranked)
    for r in ranked[:3]:
        print(r["team"], "distance", round(r["distance"], 4),
              "deltas vs S", {k: round(r[k + "_delta"], 4) for k in MATCH})
    print("Replay:", root / "match.csv")


def summarize(stage, target, label):
    scores = []
    base = None
    digest = None
    for route in routes():
        job = Job(route, target, (target,), 0, True)
        curve = records(stage / route / "curve.csv")
        start = folder(stage, job, target, 0)
        meta = load(start / "summary.json")
        initial = arrays(start / "stats.npz")
        if route == "frozen":
            base = initial
            digest = meta["initial_sha256"]
        if meta["initial_sha256"] != digest or not np.array_equal(initial["coverage"], base["coverage"]):
            raise ValueError(f"Different initial evaluation: {stage / route}")
        rows = []
        for point in curve:
            path = folder(stage, job, target, int(point["update"]))
            if load(path / "summary.json")["initial_sha256"] != digest:
                raise ValueError(f"Unpaired evaluation: {path}")
            rows.append(dict(update=int(point["update"]), steps=int(point["steps"]),
                             **{k: mean(v) for k, v in behavior(path).items()}))
        csv_file(stage / route / "behavior.csv", rows)
        result = dict(team=label, target=target, route=route)
        for field in behavior(start):
            values = [r[field] for r in rows]
            if len(rows) == 1:
                stats = dict(start=values[0], end=values[0], auc=values[0], gain_auc=0.)
            else:
                stats = profile([r["steps"] for r in rows], values)
            result.update({field + "_" + k: v for k, v in stats.items()})
        scores.append(result)
        end = arrays(path / "stats.npz")
        csv_file(stage / route / "assignment_pairs.csv", [
            dict(stratum=name, **paired(base, end, mask)) for name, mask in groups(base)])
    table = {r["route"]: r for r in scores}
    contrasts = dict(team=label, target=target)
    for field in ("coverage", "full_time", "first_distinct", "reach", "time_near"):
        for metric in ("auc", "gain_auc"):
            key = field + "_" + metric
            single = np.mean([table[m][key] for m in "ABC"])
            joint = table["ABC"][key]
            contrasts.update({key + "_I": single, key + "_J": joint, key + "_G": joint-single})
    return scores, contrasts


def pilot(root, spec, sources, initial, selected):
    from .mpe_sequence import build_engine
    from .runner import Progress

    if not (root / "ranked.csv").exists():
        raise ValueError("Run replay before pilot")
    if selected is None:
        nearest = records(root / "ranked.csv")[0]["team"]
        labels = tuple(dict.fromkeys(("L20", "S", nearest)))
        directory = root / "pilot_all"
        print(f"[pilot] Nearest to S on map 300: {nearest}. Teams: {labels}", flush=True)
    else:
        labels = ("S", selected)
        directory = root / ("pilot_" + selected)
    updates = spec["updates"]
    progress = None
    all_scores, all_contrasts = [], []
    evaluators = {}
    for label in labels:
        for target in TARGETS:
            if target not in evaluators:
                engine = build_engine(target, spec["envs"], spec["episodes"])
                evaluators[target] = Evaluation(engine, spec, target)
            evaluation = evaluators[target]
            engine = evaluation.engine
            if progress is None:
                progress = Progress(len(labels) * len(TARGETS) * (len(routes()) - 1) * updates, engine.c)
            stage = directory / label / f"map{target}"
            team = load_team(initial, sources[label])
            for route in routes():
                frozen = route == "frozen"
                job = Job(route, target, (target,), 0 if frozen else updates, True)
                print(f"[pilot] {label} map{target} {route}", flush=True)
                _run_job(stage, dict(spec, history=f"{label}/map{target}"), job, {target: engine},
                         {target: evaluation}, team, progress, members="" if frozen else route)
                meta = load(stage / route / "complete.json")
                if meta["start"] != load(stage / "frozen" / "complete.json")["start"]:
                    raise ValueError("Mixed starting weights")
            scores, contrast = summarize(stage, target, label)
            all_scores.extend(scores)
            all_contrasts.append(contrast)
            csv_file(directory / "scores.csv", all_scores)
            csv_file(directory / "contrasts.csv", all_contrasts)
            print(f"[result] {label} map{target} coverage G={contrast['coverage_auc_G']:+.4f} "
                  f"full G={contrast['full_time_auc_G']:+.4f}", flush=True)
    progress.print("finished experiment 7 pilot")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("replay", "pilot", "all"))
    parser.add_argument("--stage", choices=[f"L{i:02}" for i in range(1, 21)])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--input", type=Path, default=Path("results/mpe_sl_1224"))
    parser.add_argument("--out", type=Path, default=Path("results/mpe_pilot"))
    args = parser.parse_args()
    if (args.mode == "pilot") != bool(args.stage):
        parser.error("Use --stage L01..L20 for pilot only")
    spec, sources = inputs(args.input, args.seed)
    if not set(TARGETS).issubset(spec["targets"]) or spec["horizon"] != 100 or spec["rollout"] != 32:
        raise ValueError("Incompatible acceptance data")
    if args.out.resolve().is_relative_to(args.input.resolve()):
        parser.error("Output must be outside the acceptance archive")
    if args.stage and not (args.out / f"seed{args.seed}" / "ranked.csv").is_file():
        parser.error("Run replay before pilot")
    import jax
    from .mpe_sequence import build_engine
    from .runner import key

    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    root = args.out / f"seed{args.seed}"
    manifest = root / "inputs.json"
    identity = dict(source=spec, current=_sources(), targets=list(TARGETS),
                    weights={k: sha256(v[0].read_bytes()).hexdigest() for k, v in sources.items()})
    if manifest.exists() and load(manifest) != identity:
        raise ValueError("Changed inputs or software. Choose a fresh --out")
    if not manifest.exists():
        if root.exists() and any(root.iterdir()):
            raise ValueError("Unrecognized output directory")
        dump(manifest, identity)
    engine = build_engine(300, spec["envs"], spec["episodes"])
    initial = engine.initialize(key(args.seed, 11))
    if args.mode in ("replay", "all"):
        replay(root, spec, sources, engine, initial)
    if args.mode in ("pilot", "all"):
        pilot(root, spec, sources, initial, args.stage)


if __name__ == "__main__":
    main()
