"""Compare completed switch histories using matched seeds and checkpoints."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .storage import csv_file, load
from .v2_protocol import HISTORIES

ORIGINAL_MARKS = (0, 8, 16, 32, 48, 76, 114, 152, 190, 228, 267, 305, 343, 381, 419, 457)
SCORES = ("first_correct", "return_unshaped", "soups", "delivery_accuracy")


def mean_auc(marks, values):
    # Bridge interior points with no deliveries. Do not extrapolate either endpoint.
    if values[0] is None or values[-1] is None:
        return None
    measured = [(u, v) for u, v in zip(marks, values, strict=True) if v is not None]
    marks, values = zip(*measured)
    return sum((b-a)*(x+y)/2 for a, b, x, y in
               zip(marks[:-1], marks[1:], values[:-1], values[1:])) / (marks[-1]-marks[0])


def delivery_accuracy(row):
    correct = float(row["soups"])
    total = correct + float(row["wrong"])
    return correct / total if total else None


def behavior_counts(events, fields):
    """One row per evaluation. All three ratios are fractions, undefined if empty."""
    correct = events[:, :, fields.index("correct")].astype(bool)
    wrong = events[:, :, fields.index("wrong")].astype(bool)
    dish = events[:, :, fields.index("dish")]
    delivered = correct | wrong
    if not np.array_equal(delivered, dish >= 0) or (correct & wrong).any():
        raise ValueError("Delivery outcomes disagree with recorded dishes")
    episode, step = np.nonzero(delivered)
    counts = delivered.sum(axis=1)
    first = counts.cumsum() - counts
    active = counts > 0
    first_dishes = dish[episode, step][first[active]]
    frequencies = np.bincount(first_dishes, minlength=3)
    served = int(active.sum())
    first_wrong = active & wrong[np.arange(len(counts)), delivered.argmax(axis=1)]
    mistakes = int(first_wrong.sum())
    # A missed second delivery remains in the denominator of the correction rate.
    second = first[first_wrong & (counts > 1)] + 1
    corrections = int(correct[episode[second], step[second]].sum())
    # Exclude every attempt through the first success, including any retry.
    subsequent = np.arange(correct.shape[1]) > correct.argmax(axis=1)[:, None]
    subsequent &= correct.any(axis=1)[:, None]
    later = int((subsequent & delivered).sum())
    later_right = int((subsequent & correct).sum())
    return dict(
        episodes=len(counts), served_episodes=served, no_delivery_count=len(counts)-served,
        first_dish_0=int(frequencies[0]), first_dish_1=int(frequencies[1]),
        first_dish_mixed=int(frequencies[2]), dominant_count=int(frequencies.max()),
        fixed_opening=float(frequencies.max()) / served if served else None,
        first_wrong_count=mistakes, no_retry_count=int((first_wrong & (counts == 1)).sum()),
        corrected_count=corrections, correction_rate=corrections / mistakes if mistakes else None,
        completed_first=int(correct.any(axis=1).sum()), later_correct=later_right,
        later_deliveries=later, later_accuracy=later_right / later if later else None,
    )


def behavior_rows(base, seed, history, task, route, rows):
    for row in rows:
        update = int(row["update"])
        archive = base / route / f"u{update:05}" / "episodes.npz"
        with np.load(archive, allow_pickle=False) as source:
            counts = behavior_counts(source["events"], source["fields"].tolist())
        if counts["episodes"] != int(row["episodes"]):
            raise ValueError(f"Inconsistent episode count in {archive}")
        yield dict(seed=seed, history=history, source_task=task, route=route,
                   update=update, joint_steps=row["joint_steps"], first_correct=row["first_correct"],
                   delivery_accuracy=delivery_accuracy(row), **counts)


def summarize(base, marks, seed, history, task, behavior=None):
    if not (base / "switch_complete.json").exists():
        return None
    result = dict(seed=seed, history=history, source_task=task)
    for route in ("A", "B", "AB", "ABC"):
        with (base / route / "curve.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if [int(row["update"]) for row in rows] != marks:
            raise ValueError(f"Mismatched evaluation budget in {base / route}")
        if behavior is not None:
            behavior.extend(behavior_rows(base, seed, history, task, route, rows))
        for field in SCORES:
            values = [delivery_accuracy(row) if field == "delivery_accuracy" else float(row[field])
                      for row in rows]
            full = mean_auc(marks, values)
            result[f"{route}_{field}_auc"] = full
            result[f"{route}_{field}_final"] = values[-1]
            if marks[-1] == ORIGINAL_MARKS[-1] and set(ORIGINAL_MARKS) <= set(marks):
                measured = dict(zip(marks, values))
                coarse = mean_auc(ORIGINAL_MARKS, [measured[n] for n in ORIGINAL_MARKS])
                result[f"{route}_{field}_auc_original16"] = coarse
                result[f"{route}_{field}_auc_full_minus_original16"] = (
                    full - coarse if full is not None and coarse is not None else None)
    for route in ("A", "B"):
        for field in SCORES:
            single = result[f"{route}_{field}_auc"]
            joint = result[f"AB_{field}_auc"]
            result[f"{route}_minus_AB_{field}_auc"] = (
                single - joint if single is not None and joint is not None else None)
    target = "beta" if task == "alpha" else "alpha"
    frozen = load(base / "frozen" / "u00000" / "summary.json")
    if behavior is not None:
        behavior.extend(behavior_rows(base, seed, history, task, "frozen", [frozen]))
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
    parser.add_argument("--behavior", action="store_true",
                        help="Also read saved episodes.npz and export checkpoint behavior counts")
    parser.add_argument("--history", nargs="+", choices=(*HISTORIES, "H20_L", "H20_M", "H20_R", "H20_L_blocked"), default=list(HISTORIES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--task", choices=("alpha", "beta", "both"), default="both")
    args = parser.parse_args()
    marks = load(args.root / "config.json")["config"]["marks"]
    tasks = ("alpha", "beta") if args.task == "both" else (args.task,)
    rows = []
    behavior = [] if args.behavior else None
    indexed = {}
    for seed in args.seeds:
        for history in args.history:
            for task in tasks:
                base = args.root / f"seed{seed}" / f"{history}_{task}"
                row = summarize(base, marks, seed, history, task, behavior)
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
    if behavior:
        csv_file(args.root / f"history_behavior_{label}.csv", behavior)
    if pairs:
        csv_file(args.root / f"history_paired_differences_{label}.csv", pairs)
    print(f"Completed history blocks: {len(rows)}; matched comparisons: {len(pairs)}")


if __name__ == "__main__":
    main()
