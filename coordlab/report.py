"""Paired summaries. A training seed is a block; episodes and layouts aren't replicates."""

from collections import defaultdict

import numpy as np

from .protocol import HISTORY, LEVELS, ROUTES
from .storage import csv_file, fingerprint, load, put


def area(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.any(np.diff(x) <= 0) or y.shape != x.shape:
        raise ValueError("Bad learning curve")
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) * 0.5) / (x[-1] - x[0]))


def contrasts(curves, first="S", second="L"):
    out = {}
    for level in LEVELS:
        d = {r: curves[first, level, r] - curves[second, level, r] for r in ROUTES}
        d["I"] = np.mean([d[r] for r in "ABC"])
        for r, v in d.items():
            out[level + "_d" + r] = v
        out[level + "_D"] = d["J"] - d["I"]
    out["K"] = out["high_D"] - out["low_D"]
    return out


def block_summary(rows):
    keys = [k for k in rows[0] if k not in ("seed", "pair", "measure", "contrast")]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["seed"]].append([row[k] for k in keys])
    data = np.array([np.mean(grouped[s], axis=0) for s in sorted(grouped)])
    n = len(data)
    if n >= 2:
        indices = np.random.default_rng(2179).integers(n, size=(10000, n))
        q = np.percentile(data[indices].mean(1), [5, 95, 2.5, 97.5], axis=0)
    else:
        q = np.full((4, len(keys)), None)
    return [
        {
            "metric": k,
            "seeds": n,
            "mean": data[:, i].mean(),
            "lo90": q[0, i],
            "hi90": q[1, i],
            "lo95": q[2, i],
            "hi95": q[3, i],
        }
        for i, k in enumerate(keys)
    ]


def detail(row, x):
    for i, a in enumerate("ABC"):
        for name in ("individual", "entropy", "inactive", "norm"):
            row[a + "_" + name] = x[name][i]
        for ev, v in x["events"].items():
            row[a + "_" + ev] = v[i]
    return row


def plots(c, path, points, intervals):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, sharey=True)
    for i, k in enumerate(LEVELS):
        for j, r in enumerate(ROUTES):
            ax = axes[i, j]
            for h in c.histories:
                ys = np.array(
                    [
                        p["rate"]
                        for p in points
                        if p["level"] == k and p["route"] == r and p["history"] == h
                    ]
                ).reshape(-1, len(c.marks))
                ln = ax.plot(c.marks, ys.mean(0), ".-", label=h)[0]
                ax.plot(c.marks, ys.T, alpha=0.13, color=ln.get_color())
            ax.set_title(k + " / " + r)
            ax.set_ylim(-0.03, 1.03)
            ax.grid(alpha=0.2)
            if not j:
                ax.set_ylabel(f"P(orders >= {c.orders})")
            if i:
                ax.set_xlabel("IPPO updates")
    axes[0, 0].legend()
    fig.suptitle(c.phase + " | Mean and individual seed-layout curves")
    fig.tight_layout()
    fig.savefig(path / "curves.png", dpi=165)
    plt.close(fig)
    names = [
        "high_dJ",
        "high_dA",
        "high_dB",
        "high_dC",
        "high_dI",
        "high_D",
        "low_D",
        "K",
    ]
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, k in enumerate(names):
        item = next(s for s in intervals if s["metric"] == k)
        level = "90" if k in ("high_dA", "high_dB", "high_dC") else "95"
        ax.plot([100 * item["mean"]], [i], "o", color="#126586")
        if item["seeds"] > 1:
            ax.hlines(
                i,
                100 * item["lo" + level],
                100 * item["hi" + level],
                color="#126586",
                lw=2,
            )
    ax.axvline(0, color="grey", ls="--")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Percentage points, S minus L")
    ax.set_title(c.phase + " | Paired bootstrap, 90% A/B/C, 95% others (if n>=2)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path / "differences.png", dpi=165)
    plt.close(fig)


def report(c, root, seeds):
    raw, points, old, history, areas, diffs, by_seed = [], [], [], [], [], [], []
    comparisons = [("S", "L")]
    if "R" in c.histories:
        comparisons.append(("R", "L"))
    if "M" in c.histories:
        comparisons.extend([("S", "M"), ("M", "L")])
    for s in seeds:
        base = root / f"seed{s}"
        if not (base / "complete.json").is_file() or load(base / "complete.json")[
            "fingerprint"
        ] != fingerprint(c):
            raise RuntimeError(
                f"Missing/incompatible seed {s}. Supply explicit --seeds for a partial report."
            )
        for h in c.histories:
            d = base / h
            for pos, idx in enumerate(HISTORY[h], 1):
                f = d / "history" / f"{pos:02}_H{idx:02}"
                a, b = [load(f / (n + ".json")) for n in ("initial", "final")]
                history.append(
                    {
                        "seed": s,
                        "history": h,
                        "segment": pos,
                        "task": idx,
                        "initial": a["rate"],
                        "final": b["rate"],
                        "soups_before": a["soups"],
                        "soups_after": b["soups"],
                    }
                )
        for pair in c.pairs:
            sets = defaultdict(dict)
            for h in c.histories:
                d = base / h
                for level in LEVELS:
                    for r in ROUTES:
                        path = d / f"D{pair}" / level / r
                        if not load(path / "done.json")["frozen_ok"]:
                            raise RuntimeError("Freeze violation")
                        who = {
                            "seed": s,
                            "pair": pair,
                            "history": h,
                            "level": level,
                            "route": r,
                        }
                        ys = []
                        for t in c.marks:
                            at = path / f"u{t:05}"
                            x = load(at / "eval.json")
                            row = dict(
                                **who,
                                update=t,
                                steps=t * c.rollout * c.envs,
                                rate=x["rate"],
                                soups=x["soups"],
                                solo_served=x.get("learner_served_rate", ""),
                            )
                            detail(row, x)
                            ys.append(row)
                            with np.load(at / "eval.npz") as z:
                                servings = z["delivered"]
                                first = z["first"]
                                events = z["events"]
                                acts = z["actions"]
                                hist = np.stack(
                                    [
                                        (acts == action).mean(axis=(0, 1))
                                        for action in range(6)
                                    ],
                                    axis=1,
                                )
                                if t == 0:
                                    initial_actions = hist.copy()
                                for member, a in enumerate("ABC"):
                                    row[a + "_controller"] = (
                                        "network" if r == "J" or r == a else "script"
                                    )
                                    row[a + "_action_tv"] = float(
                                        abs(
                                            hist[member] - initial_actions[member]
                                        ).sum()
                                        / 2
                                    )
                                    for ii, name in enumerate(x["events"]):
                                        row[f"{a}_{name}_any_rate"] = float(
                                            (events[:, member, ii] > 0).mean()
                                        )
                                points.append(row)
                                for i, (n, ft) in enumerate(zip(servings, first)):
                                    raw.append(
                                        dict(
                                            **who,
                                            update=t,
                                            episode=i,
                                            A=n[0],
                                            B=n[1],
                                            C=n[2],
                                            orders=n.sum(),
                                            success=int(ft > 0),
                                            first_step=ft if ft > 0 else "",
                                            censored=int(ft < 0),
                                        )
                                    )
                        rates = [v["rate"] for v in ys]
                        auc = area(c.marks, rates)
                        values = {
                            "auc": auc,
                            "centered": auc - rates[0],
                            "start": rates[0],
                            "end": rates[-1],
                            "soups_auc": area(c.marks, [v["soups"] for v in ys]),
                        }
                        for k, v in values.items():
                            sets[k][h, level, r] = v
                        reached = next(
                            (t for t, v in zip(c.marks, rates) if v >= c.target_rate),
                            None,
                        )
                        areas.append(
                            dict(
                                **who,
                                **values,
                                first_observed_update=""
                                if reached is None
                                else reached,
                                censored=int(reached is None),
                                all_zero=int(max(rates) == 0),
                                all_full=int(min(rates) == 1),
                            )
                        )
                        for task in ("H20", "anchor"):
                            a = load(d / "before" / (task + ".json"))
                            b = load(path / "after" / (task + ".json"))
                            old.append(
                                dict(
                                    **who,
                                    task=task,
                                    before=a["rate"],
                                    after=b["rate"],
                                    delta=b["rate"] - a["rate"],
                                    soups_before=a["soups"],
                                    soups_after=b["soups"],
                                )
                            )
            for first, second in comparisons:
                for measure, vals in sets.items():
                    diffs.append(
                        dict(
                            seed=s,
                            pair=pair,
                            measure=measure,
                            contrast=first + "-" + second,
                            **contrasts(vals, first, second),
                        )
                    )
    intervals = []
    for contrast in sorted({r["contrast"] for r in diffs}):
        for m in sorted({r["measure"] for r in diffs}):
            sample = [
                r for r in diffs if r["measure"] == m and r["contrast"] == contrast
            ]
            for s in seeds:
                subset = [r for r in sample if r["seed"] == s]
                by_seed.append(
                    dict(
                        seed=s,
                        contrast=contrast,
                        measure=m,
                        **{
                            k: np.mean([r[k] for r in subset])
                            for k in subset[0]
                            if k not in ("seed", "pair", "measure", "contrast")
                        },
                    )
                )
            intervals.extend(
                dict(contrast=contrast, measure=m, **i) for i in block_summary(sample)
            )
    out = root / (
        "report"
        if tuple(seeds) == tuple(c.seeds)
        else "partial_" + "_".join(map(str, seeds))
    )
    out.mkdir(exist_ok=True, parents=True)
    for title, rows in [
        ("checkpoints", points),
        ("episodes", raw),
        ("curves", areas),
        ("paired", diffs),
        ("per_seed", by_seed),
        ("intervals", intervals),
        ("retention", old),
        ("history", history),
    ]:
        csv_file(out / (title + ".csv"), rows)
    main = [i for i in intervals if i["measure"] == "auc" and i["contrast"] == "S-L"]
    plots(c, out, points, main)

    def fmt(v):
        return "—" if v is None else f"{100 * v:+.2f}"

    lines = [
        "# 协作可塑性筛查",
        "",
        f"阶段 {c.phase}，{len(seeds)} 个种子，{len(c.pairs)} 对布局。单位为百分点。",
        "方向取短历史减长历史。个人测验使用固定脚本支持，不能据此单独断定个人能力完好。",
        "工程检查与小样本筛查不作显著性结论。区间按种子整块重采样，单种子不算区间。",
        "",
        "![学习曲线](curves.png)",
        "",
        "![配对差](differences.png)",
        "",
        "| 指标 | 均值 | 90% 区间 | 95% 区间 |",
        "|---|---:|---:|---:|",
    ]
    for d in main:
        lines.append(
            f"| {d['metric']} | {fmt(d['mean'])} | {fmt(d['lo90'])} 至 {fmt(d['hi90'])} | "
            f"{fmt(d['lo95'])} 至 {fmt(d['hi95'])} |"
        )
    start = [d for d in diffs if d["measure"] == "start" and d["contrast"] == "S-L"]
    largest = max(abs(d[k + "_d" + r]) for d in start for k in LEVELS for r in ROUTES)
    negatives = [
        d
        for d in diffs
        if d["measure"] == "auc"
        and d["contrast"] == "S-L"
        and min(d["high_dJ"], d["high_D"], d["K"]) <= 0
    ]
    lines += [
        "",
        "## 先检查结果能否解释",
        "",
        (
            f"- 所有配对中最大的逐路线起点差为 {largest * 100:.2f} 个百分点。"
            "结合 intervals.csv 里的 start 和 centered 复查，保留所有种子。"
        ),
        (
            f"- {len(areas)} 条曲线中全程零分 {sum(a['all_zero'] for a in areas)} 条，"
            f"全程满分 {sum(a['all_full'] for a in areas)} 条。检查 history.csv 和连续汤数，排查难度。"
        ),
        "- 每位成员完成各环节的次数和策略熵见 checkpoints.csv。未达标时间留空，censored 为 1。",
        "- 强弱布局的资源数量和路径不同。K 为两种条件下的差值，仍需检查难度及脚本支持差异。",
        "",
        "## 检查不符合预期的情况",
        "",
    ]
    if negatives:
        d = negatives[0]
        lines.append(
            f"种子 {d['seed']}，布局对 {d['pair']}，强依赖 dJ 为 {fmt(d['high_dJ'])}，"
            f"D 为 {fmt(d['high_D'])}，K 为 {fmt(d['K'])}。至少一项没有呈现预期的正方向。"
            "这也可能来自零分、满分或起点不同，不能直接解释机制。"
        )
    else:
        lines.append(
            "本批未见强依赖 dJ、D 或 K 非正的配对。仍需检查逐人区间、独立技能、不同布局和脚本。"
        )
    put(out / "summary.md", ("\n".join(lines) + "\n").encode())
    print(out / "summary.md")
