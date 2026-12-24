"""Pure NumPy acceptance report. No JAX import or policy execution."""
import csv
from pathlib import Path

import numpy as np

from .mpe_metrics import MEMBERS, OUTCOMES, auc, groups, mean, paired, summary
from .mpe_protocol import folder, jobs, marks, probe_marks
from .storage import csv_file, load, put


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def destinations(metrics):
    for a in MEMBERS:
        for phase in ("approach", "first", "end"):
            goal = metrics[phase + "_" + a]
            for number in (-1, 0, 1, 2):
                yield dict(member=a, phase=phase, goal=number, n=len(goal),
                           frequency=mean(goal == number))


def profile(points, values):
    y = np.asarray(values, float)
    return dict(start=float(y[0]), end=float(y[-1]), auc=auc(points, y),
                gain_auc=auc(points, y - y[0]))


def _load_curve(root, job, target, spec, per_point, preference, permutation, peer):
    curves = {}
    identities = {}
    for u in marks(spec, job):
        if u > spec["updates"] and job.name != "anchor" and u != job.updates:
            continue
        loc = folder(root, job, target, u)
        key = dict(seed=spec["seed"], target=target, arm=job.name, update=u,
                   steps=u * spec["envs"] * 32)
        meta = load(loc / "summary.json")
        m = arrays(loc / "stats.npz")
        identities[u] = meta["initial_sha256"]
        if len(m["coverage"]) != spec["episodes"] or meta["horizon"] != spec["horizon"]:
            raise ValueError(f"Different evaluation budget: {loc}")
        curves[u] = m
        per_point.append({**key, **summary(m, np.ones(spec["episodes"], bool))})
        if u in probe_marks(spec, job):
            preference.extend({**key, **x} for x in destinations(m))
            permutation.extend({**key, **x} for x in records(loc / "permutations.csv"))
            peer.extend({**key, **x} for x in records(loc / "peer_response.csv"))
    if len(set(identities.values())) != 1:
        raise ValueError("A curve changed its initial positions")
    return curves, identities[0]


def _summaries(spec, target, curves, scores, contrasts, transitions):
    end = spec["updates"]
    points = sorted(curves["old"])
    if points != sorted(curves["new"]) or not set(points).issubset(curves["scratch"]):
        raise ValueError("Unpaired checkpoints")
    steps = [u * spec["envs"] * 32 for u in points]
    base = curves["old"][0]
    if any(not np.array_equal(base[k], curves["new"][0][k], equal_nan=True) for k in base):
        raise ValueError("New-map branch is not paired at update zero")
    # No learning is performed for frozen. Its constant AUC is a reference line.
    curves["frozen"] = dict.fromkeys(points, base)
    for name, mask in groups(base):
        key = dict(seed=spec["seed"], target=target, stratum=name, n=int(mask.sum()))
        if not mask.any():
            # Keep support counts even when a conditional comparison is undefined.
            contrasts.append({**key, **{k: None for k in CONTRAST_FIELDS}})
            continue
        data = {}
        for arm, curve in curves.items():
            row = dict(key, arm=arm, budget=steps[-1], measured_updates=0 if arm == "frozen" else end)
            for field in OUTCOMES:
                stats = profile(steps, [curve[u][field][mask].mean() for u in points])
                row.update({field + "_" + k: v for k, v in stats.items()})
            scores.append(row)
            data[arm] = row
        contrasts.append({**key, **{label: data[arm][field] - data[ref][field]
                                    for label, (arm, ref, field) in CONTRAST_FIELDS.items()}})
        for u in sorted({points[len(points) // 2], end}):
            for arm, ref in (("new", "old"), ("new", "frozen"), ("old", "frozen")):
                transitions.append(dict(seed=spec["seed"], target=target, stratum=name,
                                        update=u, after=arm, before=ref,
                                        **paired(curves[ref][u], curves[arm][u], mask)))


CONTRAST_FIELDS = {
    f"{arm}_minus_{ref}_{metric}_{stat}": (arm, ref, f"{metric}_{stat}")
    for arm, ref in (("new", "old"), ("new", "frozen"), ("old", "frozen"), ("new", "scratch"))
    for metric in ("coverage", "full_time", "duplicate_with_gap", "early_same_goal",
                   "missing_goal_steps", "obstacle_contact", "agent_contact")
    for stat in ("auc", "end")
}


def _overview(spec, scores, contrasts, transitions, orders, peers):
    """One concise, descriptive page per seed. Never label a mechanism automatically."""
    def fmt(x, factor=1, unit=""):
        return "—" if x is None else f"{float(x) * factor:.2f}{unit}"

    def avg(records, key):
        values = [float(r[key]) for r in records if r[key] not in (None, "")]
        return mean(values) if values else None

    def row(values):
        lines.append("| " + " | ".join(str(x) for x in values) + " |")

    lines = [
        f"# 三人 MPE 验收 · {spec.get('history', 'S')} 组 · 训练种子 {spec['seed']}",
        "",
        "四个条件使用同一批新图开局。旧图续练和新图训练都从同一个公共终点出发。"
        "冻结的 AUC 取第 0 次评测值。表中横线表示缺少可比较样本。",
        "",
        "## 换图后，专门练新图多学到了多少？", "",
        "| 地图 | 冻结覆盖率 | 续练旧图 AUC | 练新图 AUC | 从头练 AUC | 新减旧 AUC（百分点） | 新减旧终点（百分点） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for target in spec["targets"]:
        arms = {r["arm"]: r for r in scores if r["target"] == target and r["stratum"] == "all"}
        row([target, *[fmt(arms[a]["coverage_auc"], 100, "%") for a in ("frozen","old","new","scratch")],
             *[fmt(arms["new"]["coverage_" + k] - arms["old"]["coverage_" + k], 100)
               for k in ("auc", "end")]])
    lines.extend([
        "", "## 哪些开局改善得更多？", "",
        "以下差值均为练新图减去续练旧图。分组只依据开局直线距离。"
        "重复占位指多人同时接近同一目标且另有目标空置。负值表示这种情况减少。",
        "", "| 地图 | 最近目标 | 局数 | 三人分别到位 AUC 差（百分点） | 重复占位 AUC 差（百分点） | 终点空置目标步数差 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    names = {"distinct": "各不相同", "two_share": "两人相同", "three_share": "三人相同"}
    for r in contrasts:
        if r["stratum"] in names:
            row([r["target"], names[r["stratum"]], r["n"],
                 fmt(r["new_minus_old_full_time_auc"], 100),
                 fmt(r["new_minus_old_duplicate_with_gap_auc"], 100),
                 fmt(r["new_minus_old_missing_goal_steps_end"])])
    lines.extend([
        "", "## 同一开局的终点分工和路线", "",
        "两边最后三步都能明确分工才可比较去向。其余局保留在总成绩中。"
        "到位步数和路程差只在分工相同的局计算。越早到达、路越短，差值越负。",
        "", "| 地图 | 分工相同 | 分工改变 | 至少一边无法判定 | 到位步数差 | 路程差 | 同分工／改变／未判定各自贡献的覆盖率差（百分点） |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    end = spec["updates"]
    for r in transitions:
        if (r["stratum"], r["update"], r["after"], r["before"]) == ("all", end, "new", "old"):
            row([r["target"], r["same_n"], r["changed_n"], r["n"]-r["both_stable_n"],
                 fmt(r["same_arrival_delta"]), fmt(r["same_path_delta"]),
                 " ／ ".join(fmt(r[s + "_coverage_weighted"], 100)
                           for s in ("same", "changed", "unresolved"))])
    lines.extend([
        "", "## 目标编号和队友位置的影响", "",
        "物理目标保持和列表序号保持在两次都能明确到位的成员中计算。首动作变化比较开局的动作概率，"
        "发生在身体接触之前。改去别处只统计三种条件下均有明确去向，且原先去了竞争目标的情况。"
        "两项净变化都已扣除等距离移动对照。", "",
        "| 地图 | 分支 | 序号对照有效成员次 | 物理目标保持 | 列表序号保持 | 首动作变化净值 | 有效换目标对数 | 改去别处净变化（百分点） |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for target in spec["targets"]:
        for arm, u, label in (("old", 0, "冻结"), ("old", end, "续练旧图"),
                              (f"new_{target}", end, "练新图")):
            def relevant(r):
                return r["target"] == target and r["arm"] == arm and r["update"] == u and r["phase"] == "end"

            p = [r for r in peers if relevant(r) and r["subset"] == "all"]
            o = [r for r in orders if relevant(r)]
            def weighted(records, k, size):
                count = sum(int(r[size]) for r in records)
                return sum(float(r[k]) * int(r[size]) for r in records if int(r[size])) / count if count else None

            row([target, label, sum(int(r["paired_n"]) for r in o),
                 fmt(weighted(o, "physical_same", "paired_n"), 100, "%"),
                 fmt(weighted(o, "slot_same", "paired_n"), 100, "%"),
                 fmt(avg(p, "first_tv_excess"), 100, "%"), sum(int(r["eligible_n"]) for r in p),
                 fmt(weighted(p, "switch_excess", "eligible_n"), 100)])
    lines.extend(["", "**解释范围。** 分工相同、改派和未判定三部分按总局数加权，数值之和为终点覆盖率差。"
                  "这种拆分描述得分来自哪些局，无法直接证明原因。"
                  "若提升集中在多人最近目标相同的开局，同时空置减少、随队友位置改去其他目标的比例增加，"
                  "可继续查分工调整。若分工保持且主要改善路线与到位速度，优先查导航。"
                  "请结合各组分母、障碍分层和独立训练种子判断。"])
    return "\n".join(lines) + "\n"


def report(root):
    root = Path(root)
    spec = load(root / "inputs.json")
    plan = {job.name: job for job in jobs(spec)}
    for job in plan.values():
        if not (root / job.name / "complete.json").is_file():
            raise ValueError(f"Unfinished branch {job.name}, no final comparison")
    points, prefs, orders, peers = [], [], [], []
    scores, contrasts, transitions = [], [], []
    output = (points, prefs, orders, peers)
    history = []
    for job in plan.values():
        if not job.is_pretraining:
            continue
        times = marks(spec, job)
        if job.is_history:
            data = [load(folder(root, job, job.train_map, u) / "summary.json") for u in times]
            if len({r["initial_sha256"] for r in data}) != 1:
                raise ValueError(f"Different evaluation starts in {job.name}")
        else:
            _load_curve(root, job, job.train_map, spec, *output)
            data = [r for r in points if r["arm"] == job.name]
        row = dict(history=spec.get("history", "S"), seed=spec["seed"], stage=job.name,
                   layout=job.train_map, updates=job.updates, steps=job.updates*spec["envs"]*32)
        for field in ("coverage", "full_time", "duplicate_with_gap", "mean_member_return"):
            stats = profile(times, [r[field] for r in data])
            row.update({field + "_" + k: v for k, v in stats.items()})
        history.append(row)
    for target in spec["targets"]:
        curves = {}
        resets = set()
        for arm, name in (("old", "old"), ("new", f"new_{target}"), ("scratch", f"scratch_{target}")):
            curves[arm], initial = _load_curve(root, plan[name], target, spec, *output)
            resets.add(initial)
        if len(resets) != 1:
            raise ValueError(f"Unpaired evaluation positions for map {target}")
        _summaries(spec, target, curves, scores, contrasts, transitions)
    path = root / "report"
    for filename, rows in (("history", history), ("checkpoints", points),
                           ("scores", scores), ("contrasts", contrasts),
                           ("assignment_pairs", transitions), ("destinations", prefs),
                           ("permutations", orders), ("peer_response", peers)):
        csv_file(path / (filename + ".csv"), rows)
    overview = _overview(spec, scores, contrasts, transitions, orders, peers)
    put(path / "overview.md", overview.encode("utf-8"))
    for r in contrasts:
        if r["stratum"] == "all":
            print(f"[map {r['target']}] new-old coverage AUC "
                  f"{r['new_minus_old_coverage_auc']:+.4f}, "
                  f"distinct full time AUC {r['new_minus_old_full_time_auc']:+.4f}")
    print("Report:", path)
