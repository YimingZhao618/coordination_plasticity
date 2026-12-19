
"""Per-seed curves and paired comparisons for experiments one through six."""

import itertools
from collections import defaultdict

import numpy as np

from .full_runner import SETUPS
from .metrics import auc_loss_summary, threshold
from .report import area, block_summary
from .storage import csv_file, load
from .v2_runner import process_fields


def summarize_curve(marks, values, field):
    scores = [row[field] for row in values]
    average = area(marks, scores) if len(marks) > 1 else scores[0]
    return average, scores[0], scores[-1]


def rows_for(c, path, route, regime, meta, curves):
    folder = path / route
    marks = [t for t in c.marks if (folder / f"u{t:05}" / regime / "summary.json").exists()]
    if not marks:
        return None
    values = [load(folder / f"u{t:05}" / regime / "summary.json") for t in marks]
    info = dict(**meta, route=route)
    for mark, value in zip(marks, values):
        curves.append(dict(
            **info, update=mark, regime=regime, soups=value["soups"], rate=value["orders_met_rate"],
            completed_steps=value["mean_completed_steps"], unfinished=value["unfinished"],
            **process_fields(value),
        ))
    auc, initial, final = summarize_curve(marks, values, "orders_met_rate")
    soups, soup_initial, soup_final = summarize_curve(marks, values, "soups")
    return dict(
        **info, auc=auc, auc_minus_initial=auc-initial, initial=initial, final=final,
        soup_auc=soups, soup_initial=soup_initial, soup_final=soup_final,
        **threshold(marks, [v["orders_met_rate"] for v in values], 0.5, c.envs*c.rollout),
    )


def personal_scores(c, path, meta):
    for name, variant in itertools.product("ABC", (0, 1)):
        branch = path / "personal" / name / str(variant)
        data = [load(branch / f"u{n:05}" / "test.json") for n in c.skill_marks]
        auc, initial, final = summarize_curve(c.skill_marks, data, "rate")
        basic = load(path / "personal" / name / "basic.json")
        yield dict(**meta, member=name, variant=variant, auc=auc, initial=initial, final=final,
                   probe_basic=basic["rate"], wrong_final=data[-1]["wrong_rate"],
                   final_success_steps=data[-1]["time_if_success"])


def write_if_rows(path, rows):
    if rows:
        csv_file(path, rows)


def report_suite(c, root, seeds, groups, setups):
    curves, scores, skills, start_scores, paired, relative, skill_pairs = [], [], [], [], [], [], []
    release, independent = [], []
    for cfg in setups:
        _, previous, target = SETUPS[cfg]
        for seed in seeds:
            disk = root / "multi" / f"seed{seed}"
            by = {}
            person = {}
            for group in groups:
                base = disk / group / cfg
                for dependency in ("strong", "weak"):
                    path = base / dependency
                    if not (path / "complete.json").exists():
                        continue
                    meta = dict(seed=seed, setup=cfg, group=group, dependency=dependency)
                    for route in ("frozen", "A", "B", "AB", "ABC", "I-A", "I-B", "I-C",
                                  "AB-script-C", "F", "stay"):
                        row = rows_for(c, path, route, previous if route == "stay" else target,
                                       meta, curves)
                        if row is not None:
                            scores.append(row)
                            by[group, dependency, route] = row
                    for donor in sorted(path.glob("donor_*")):
                        for route in ("I-A", "I-B", "I-C"):
                            row = rows_for(c, donor, route, target, meta, curves)
                            if row is not None:
                                # The donor label is part of the result identity.
                                row["route"] = f"{donor.name}/{route}"
                                for point in curves[-len(c.marks):]:
                                    point["route"] = row["route"]
                                scores.append(row)
                    old_pre = load(path / "H20" / "before" / "summary.json")
                    old_post = load(path / "H20" / "after" / "summary.json")
                    old_end = load(path / "ABC" / f"u{c.marks[-1]:05}" / previous / "summary.json")
                    start_scores.append(dict(
                        **meta, H20_entry_rate=old_pre["orders_met_rate"],
                        H20_end_rate=old_post["orders_met_rate"],
                        target_start_rate=by[group, dependency, "frozen"]["initial"],
                        after_target_old_rate=old_end["orders_met_rate"],
                        old_forgetting=old_post["orders_met_rate"] - old_end["orders_met_rate"],
                    ))
                    if dependency == "strong":
                        for row in personal_scores(c, path, meta):
                            skills.append(row)
                            person[group, row["member"], row["variant"]] = row
                        for n in c.skill_marks:
                            rates = [load(path / "personal" / who / "0" /
                                          f"u{n:05}" / "test.json")["rate"] for who in "ABC"]
                            independent.append(dict(**meta, update=n, A=rates[0], B=rates[1],
                                                    C=rates[2], all_pass_if_independent=float(np.prod(rates))))
                        for n in c.marks:
                            freed = load(path / "release_same_counter" / f"u{n:05}" / "summary.json")
                            normal = load(path / "ABC" / f"u{n:05}" / target / "summary.json")
                            release.append(dict(**meta, update=n, strong=normal["soups"],
                                                released=freed["soups"],
                                                improvement=freed["soups"] - normal["soups"]))
            scratch = rows_for(c, disk / "scratch", cfg, target, dict(
                seed=seed, setup=cfg, group="scratch", dependency="strong"
            ), curves)
            if scratch is not None:
                scores.append(scratch)
            for first, second in (("S", "L"), ("L", "R"), ("S", "M"),
                                  ("M", "L"), ("S", "R"), ("L", "L_blocked")):
                if not all((g, d, "ABC") in by for g in (first, second) for d in ("strong", "weak")):
                    continue
                for field in ("auc", "soup_auc"):
                    item = dict(seed=seed, setup=cfg, comparison=f"{first}_minus_{second}",
                                measure=field)
                    for dep in ("strong", "weak"):
                        def gap(route):
                            return by[first, dep, route][field] - by[second, dep, route][field]
                        item[f"{dep}_dJ"] = gap("ABC")
                        solos = [gap(r) for r in ("I-A", "I-B", "I-C")]
                        item[f"{dep}_dI"] = float(np.mean(solos))
                        item[f"{dep}_dI_AB"] = float(np.mean(solos[:2]))
                        item[f"{dep}_D"] = item[f"{dep}_dJ"] - item[f"{dep}_dI"]
                        item[f"{dep}_dF"] = gap("F")
                        one, two = (by[g, dep, "ABC"] for g in (first, second))
                        item[f"{dep}_initial_gap"] = one["initial"] - two["initial"]
                        if field == "auc":
                            item[f"{dep}_centered_dJ"] = one["auc_minus_initial"] - two["auc_minus_initial"]
                    item["K"] = item["strong_D"] - item["weak_D"]
                    paired.append(item)
                for g in (first, second):
                    tag = f"{first}|{second}"
                    for row in (r for r in by.values() if r["group"] == g and r["route"] in
                                ("ABC", "I-A", "I-B", "I-C", "F")):
                        relative.append(dict(seed=seed, pair=cfg, history=g, contrast=tag,
                                             level=row["dependency"], route=row["route"], auc=row["auc"]))
                for who, variant in itertools.product("ABC", (0, 1)):
                    a, b = person.get((first, who, variant)), person.get((second, who, variant))
                    if a is not None and b is not None:
                        skill_pairs.append(dict(
                            seed=seed, setup=cfg, comparison=f"{first}_minus_{second}",
                            member=who, variant=variant, auc_gap=a["auc"] - b["auc"],
                            short_terminal=a["final"], other_terminal=b["final"],
                        ))
    if not scores:
        raise ValueError("No complete multi-map results")
    out = root / "multi"
    for name, data in (
        ("curves", curves), ("scores", scores), ("personal_scores", skills),
        ("entry_and_forgetting", start_scores), ("paired_D_K", paired),
        ("paired_personal", skill_pairs), ("independent_all_pass", independent),
        ("release_same_counter", release),
    ):
        write_if_rows(out / f"{name}.csv", data)
    intervals = []
    for cfg, contrast, measure in sorted({(r["setup"], r["comparison"], r["measure"]) for r in paired}):
        subset = [dict(r, contrast=contrast) for r in paired
                  if (r["setup"], r["comparison"], r["measure"]) == (cfg, contrast, measure)]
        samples = [{k: v for k, v in r.items() if k not in ("setup", "comparison")} for r in subset]
        intervals.extend(dict(setup=cfg, comparison=contrast, measure=measure, **r)
                         for r in block_summary(samples))
    write_if_rows(out / "paired_intervals.csv", intervals)
    losses = []
    for cfg, tag in sorted({(r["pair"], r["contrast"]) for r in relative}):
        subset = [r for r in relative if (r["pair"], r["contrast"]) == (cfg, tag)]
        pair = tuple(tag.split("|"))
        losses.extend(dict(setup=cfg, **r) for r in auc_loss_summary(subset, [pair]))
    write_if_rows(out / "relative_auc_loss.csv", losses)
    intervals_p = defaultdict(list)
    for row in skill_pairs:
        tag = row["setup"], row["comparison"], row["member"], row["variant"]
        intervals_p[tag].append({k: row[k] for k in
                                 ("seed", "auc_gap", "short_terminal", "other_terminal")})
    write_if_rows(out / "personal_intervals.csv", [
        dict(setup=cfg, comparison=contrast, member=who, variant=variant, **x)
        for (cfg, contrast, who, variant), rows in intervals_p.items()
        for x in block_summary(rows)
    ])
    print(f"Summarized {len(scores)} curves and {len(paired)} paired contrasts at {out}", flush=True)
