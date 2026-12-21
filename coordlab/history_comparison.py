"""Compare completed switch histories using matched seeds and checkpoints."""

import argparse
import csv
from pathlib import Path

from .storage import csv_file, load
from .v2_protocol import HISTORIES

ORIGINAL_MARKS = (0, 8, 16, 32, 48, 76, 114, 152, 190, 228, 267, 305, 343, 381, 419, 457)


def mean_auc(marks, values):
    return sum((b-a)*(x+y)/2 for a, b, x, y in
               zip(marks[:-1], marks[1:], values[:-1], values[1:])) / (marks[-1]-marks[0])


def summarize(base, marks, seed, history, task):
    if not (base / "switch_complete.json").exists():
        return None
    result = dict(seed=seed, history=history, source_task=task)
    for route in ("A", "B", "AB", "ABC"):
        with (base / route / "curve.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if [int(row["update"]) for row in rows] != marks:
            raise ValueError(f"Mismatched evaluation budget in {base / route}")
        for field in ("first_correct", "return_unshaped"):
            values = [float(row[field]) for row in rows]
            result[f"{route}_{field}_auc"] = mean_auc(marks, values)
            result[f"{route}_{field}_final"] = values[-1]
            if marks[-1] == ORIGINAL_MARKS[-1] and set(ORIGINAL_MARKS) <= set(marks):
                measured = dict(zip(marks, values))
                coarse = mean_auc(ORIGINAL_MARKS, [measured[n] for n in ORIGINAL_MARKS])
                result[f"{route}_{field}_auc_original16"] = coarse
                result[f"{route}_{field}_auc_full_minus_original16"] = result[f"{route}_{field}_auc"] - coarse
    for route in ("A", "B"):
        for field in ("first_correct", "return_unshaped"):
            result[f"{route}_minus_AB_{field}_auc"] = (
                result[f"{route}_{field}_auc"] - result[f"AB_{field}_auc"])
    target = "beta" if task == "alpha" else "alpha"
    frozen = load(base / "frozen" / "u00000" / "summary.json")
    rec = base / "recombined_AB" / target / "summary.json"
    result["recombined_first"] = load(rec)["first_correct"] if rec.exists() else None
    combinations = ("current_A_old_B", "old_A_current_B", "current_AB")
    files = [[base / "joint_compatibility" / f"u{mark:05}" / name / "summary.json"
              for name in combinations] for mark in marks]
    for field in ("first_correct", "return_unshaped"):
        result[f"joint_{field}_gap_auc"] = None
        result[f"joint_{field}_positive_gap_auc"] = None
        result[f"joint_{field}_max_gap"] = None
        result[f"joint_{field}_both_improve_and_joint_worse_count"] = None
        if not all(f.exists() for group in files for f in group):
            continue
        scores = [[float(load(f)[field]) for f in group] for group in files]
        gaps = [min(a, b)-ab for a, b, ab in scores]
        positive = [max(0., gap) if min(a, b) > frozen[field] else 0.
                    for gap, (a, b, _) in zip(gaps, scores)]
        result[f"joint_{field}_gap_auc"] = mean_auc(marks, gaps)
        result[f"joint_{field}_positive_gap_auc"] = mean_auc(marks, positive)
        result[f"joint_{field}_max_gap"] = max(gaps)
        result[f"joint_{field}_both_improve_and_joint_worse_count"] = sum(v > 0 for v in positive)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--history", nargs="+", choices=(*HISTORIES, "H20_L", "H20_M", "H20_R", "H20_L_blocked"), default=list(HISTORIES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--task", choices=("alpha", "beta", "both"), default="both")
    args = parser.parse_args()
    marks = load(args.root / "config.json")["config"]["marks"]
    tasks = ("alpha", "beta") if args.task == "both" else (args.task,)
    rows = []
    indexed = {}
    for seed in args.seeds:
        for history in args.history:
            for task in tasks:
                base = args.root / f"seed{seed}" / f"{history}_{task}"
                row = summarize(base, marks, seed, history, task)
                if row is None:
                    print("Pending", base)
                    continue
                rows.append(row)
                indexed[seed, history, task] = row
    if not rows:
        return
    pairs = []
    for seed in args.seeds:
        for task in tasks:
            for first, second in (("short", "repeat"), ("alternating", "blocked"),
                                  ("short", "H20_L"), ("repeat", "H20_L")):
                old, new = indexed.get((seed, first, task)), indexed.get((seed, second, task))
                if old is None or new is None:
                    continue
                row = dict(seed=seed, source_task=task, reference=first, comparison=second)
                for name in old:
                    if name in ("seed", "history", "source_task"):
                        continue
                    a, b = old[name], new[name]
                    row[f"delta_{name}"] = b-a if a is not None and b is not None else None
                # delta is comparison minus reference. D uses the opposite
                # sign for losses and is reported in percentage points.
                for grid in ("auc", "auc_original16"):
                    score = f"first_correct_{grid}"
                    if f"delta_AB_{score}" in row:
                        for member in ("A", "B"):
                            row[f"D_{member}_{grid}_pp"] = 100 * (
                                row[f"delta_{member}_{score}"] - row[f"delta_AB_{score}"])
                        row[f"D_mean_{grid}_pp"] = (
                            row[f"D_A_{grid}_pp"] + row[f"D_B_{grid}_pp"]) / 2
                pairs.append(row)
    label = f"s{'-'.join(map(str, args.seeds))}_{args.task}_{'-'.join(args.history)}"
    csv_file(args.root / f"history_diagnostics_{label}.csv", rows)
    if pairs:
        csv_file(args.root / f"history_paired_differences_{label}.csv", pairs)
    print(f"Completed history blocks: {len(rows)}; matched comparisons: {len(pairs)}")


if __name__ == "__main__":
    main()
