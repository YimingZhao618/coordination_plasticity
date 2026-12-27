"""Analysis of paired Spread switches without importing the training stack."""
import numpy as np

from .mpe_metrics import member_matrix
from .mpe_report import arrays, profile, records
from .spread_layout_pairs import assignment_scores
from .storage import csv_file


FIELDS = ("full_time", "coverage", "mean_member_return", "stable_assignment", "first_full_capped")


def behavior_rows(points, old, old_votes, frozen, trained, reference, min_gap):
    original, gap = assignment_scores(reference["full_steps"], old)
    zero = member_matrix(frozen, "end")
    latest = member_matrix(trained, "end")
    zero = np.where(frozen["stable_assignment"][:, None], zero, -1)
    latest = np.where(trained["stable_assignment"][:, None], latest, -1)
    zero_score, _ = assignment_scores(reference["full_steps"], zero)
    new_score, _ = assignment_scores(reference["full_steps"], latest)
    original_reward, _ = assignment_scores(reference["reward"], old)
    zero_reward, _ = assignment_scores(reference["reward"], zero)
    new_reward, _ = assignment_scores(reference["reward"], latest)
    immediate = (zero_score - original >= min_gap) & (zero_reward > original_reward)
    eligible = (gap >= min_gap) & ~immediate
    changed_directly = (zero != old).any(axis=1) & (zero >= 0).all(axis=1) & (old >= 0).all(axis=1)
    changed_after_training = (latest != zero).any(axis=1) & (latest >= 0).all(axis=1)
    effective = (eligible & changed_after_training & (new_score - original >= min_gap)
                 & (new_reward > original_reward) & (trained["full_time"] > frozen["full_time"]))
    def value(x):
        return float(x) if np.isfinite(x) else None

    for i in range(len(points)):
        yield dict(opening=i, old_assignment="".join(str(x) for x in old[i]) if np.isfinite(original[i]) else "",
                   old_votes=int(old_votes[i]), zero_assignment=str(zero[i].tolist()),
                   trained_assignment=str(latest[i].tolist()), best_minus_old_steps=value(gap[i]),
                   zero_full=float(frozen["full_time"][i]), trained_full=float(trained["full_time"][i]),
                   zero_reassigned=bool(changed_directly[i]), zero_effective=bool(immediate[i]),
                   eligible=bool(eligible[i]), effective=bool(effective[i]),
                   newly_stable=bool(trained["stable_assignment"][i] and not frozen["stable_assignment"][i]))


def route_scores(stage, labels, windows, target=None, mask=None):
    result = []
    for label in labels:
        rows = records(stage / label / "curve.csv")
        if mask is not None:
            for row in rows:
                path = stage / label / f"map{target}" / f"u{int(row['update']):05d}" / "stats.npz"
                outcomes = arrays(path)
                row.update({name: float(outcomes[name][mask].mean()) for name in FIELDS})
        for window in windows:
            window_rows = [r for r in rows if int(r["update"]) <= window]
            row = dict(route=label, window=window)
            for name in FIELDS:
                vals = [float(r[name]) for r in window_rows]
                values = profile([int(r["steps"]) for r in window_rows], vals) if len(vals) > 1 else {
                    "start": vals[0], "end": vals[0], "auc": vals[0], "gain_auc": 0.}
                row.update({f"{name}_{k}": v for k, v in values.items()})
            result.append(row)
    return result


def contrasts(rows):
    indexed = {(row["window"], row["route"]): row for row in rows}
    for window in sorted({r["window"] for r in rows}):
        for field in ("full_time", "coverage"):
            def metric(route, measure):
                return indexed[window, route][f"{field}_{measure}"]
            single = np.mean([metric(x, "auc") for x in "ABC"])
            joint = metric("ABC", "auc")
            yield dict(window=window, measure=field, frozen=metric("frozen", "auc"),
                       I=float(single), J=float(joint), G=float(joint-single),
                       I_gain=float(single-metric("frozen", "auc")), J_gain=metric("ABC", "gain_auc"),
                       J_minus_best_pair=joint-max(metric(x, "auc") for x in ("AB", "BC", "AC")),
                       reference_I=float(np.mean([metric(f"ref_{x}", "auc") for x in "ABC"])),
                       reference_I_gain=float(np.mean([metric(f"ref_{x}", "gain_auc") for x in "ABC"])))


def interaction_report(root, seeds, pair_ids):
    per_condition, interactions = [], []
    from .spread_layout_pairs import TYPES
    for seed in seeds:
        for pair in pair_ids:
            values = {}
            for team in ("S", "R", "L20"):
                for kind in TYPES:
                    path = root / f"seed{seed}" / team / pair / kind / "contrasts.csv"
                    for row in records(path):
                        per_condition.append(dict(seed=seed, pair=pair, team=team, kind=kind, **row))
                        values[team, kind, row["window"], row["measure"]] = row
            for window, measure in sorted({(k[2], k[3]) for k in values}):
                row = dict(seed=seed, pair=pair, window=window, measure=measure)
                for stat in ("G", "I_gain", "J_gain", "reference_I_gain"):
                    by_kind = {kind: float(values["L20", kind, window, measure][stat]) -
                               float(values["R", kind, window, measure][stat]) for kind in TYPES}
                    for kind, delta in by_kind.items():
                        row[f"{stat}_L20_minus_R_{kind}"] = delta
                    row[f"{stat}_interaction"] = by_kind["allocation"] - by_kind["route"]
                interactions.append(row)
    csv_file(root / "conditions.csv", per_condition)
    csv_file(root / "interactions.csv", interactions)
