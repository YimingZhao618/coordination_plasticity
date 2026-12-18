"""Statistics computed from saved measurements. No environment or JAX required."""
from collections import defaultdict

import numpy as np


def threshold(marks, rates, target, stride):
    hit = next((t for t, v in zip(marks, rates, strict=True) if v >= target), None)
    return dict(target_rate=target, first_observed_update=hit,
                ttt_steps=None if hit is None else hit * stride,
                censored=int(hit is None), budget_steps=marks[-1] * stride)


def threshold_groups(areas):
    # One observation per training seed within each layout. Never pool censored
    # and reached times as if all curves crossed the threshold by the deadline.
    groups = defaultdict(list)
    for a in areas:
        groups[a["pair"], a["history"], a["level"], a["route"]].append(a)
    rows = []
    for (pair,h,k,r), group in groups.items():
        hits = [a["ttt_steps"] for a in group if not a["censored"]]
        rows.append(dict(pair=pair, history=h, level=k, route=r,
                         target_rate=group[0]["target_rate"], budget_steps=group[0]["budget_steps"],
                         seeds=len(group), reached=len(hits), censored=len(group)-len(hits),
                         reached_at_start=hits.count(0),
                         median_steps_if_reached=float(np.median(hits)) if hits else None))
    return rows


def auc_loss_summary(areas, comparisons):
    """Use ratios of paired means, including zero-score seeds in both means."""
    groups = defaultdict(dict)
    for a in areas:
        ix = (a["level"], a["route"])
        unit = (a["seed"], a["pair"])
        groups[ix].setdefault(unit, {})[a["history"]] = a["auc"]
    rows = []
    for (level, route), pairs in groups.items():
        for first, second in comparisons:
            grouped = defaultdict(list)
            for (s, _), scores in pairs.items():
                grouped[s].append([scores[first], scores[second]])
            data = np.array([np.mean(grouped[s],axis=0) for s in sorted(grouped)])
            n = len(data)
            ref, test = data.mean(0)
            loss = 1 - test/ref if ref > 0 else None
            q = [None] * 4
            undefined = None
            if n >= 2:
                idx = np.random.default_rng(2179).integers(n,size=(10000,n))
                a, b = data[idx].mean(1).T
                undefined = int((a == 0).sum())
                # Do not silently condition on a nonzero reference.
                if not undefined:
                    q = np.percentile(1-b/a,[5,95,2.5,97.5])
            rows.append(dict(contrast=first+"-"+second, level=level, route=route,
                             seeds=n, pairs=len(pairs), reference_auc=ref, comparison_auc=test,
                             abs_gap=ref-test, auc_loss=loss, zero_reference_draws=undefined,
                             lo90=q[0], hi90=q[1], lo95=q[2], hi95=q[3]))
    return rows


def interactions(values):
    """Keys indicate which members were replaced by their later policy."""
    base = values["none"]
    additive = base + sum(values[i]-base for i in "ABC")
    pairs = {p:values[p] - values[p[0]] - values[p[1]] + base for p in ("AB","AC","BC")}
    total = values["ABC"] - additive
    return dict(E=total, additive=additive, **{"E_"+p:v for p,v in pairs.items()},
                E_ABC_only=total-sum(pairs.values()))


def network_rows(fau, ua, learners, c, t):
    """Arrays are indexed by member, network, ReLU layer, then (UA only) unit."""
    if not np.isfinite(fau).all() or ((fau<0)|(fau>1)).any():
        raise ValueError("Invalid fixed-bank activity")
    if (t == 0) != (ua is None):
        raise ValueError("Gradient windows must be absent at zero and present thereafter")
    if ua is not None and (not np.isfinite(ua).all() or np.any(ua < 0)):
        raise ValueError("Invalid gradient window")
    rows = []
    for i, active in enumerate(learners):
        if not active:
            continue
        for n,name in enumerate(("actor","critic")):
            for layer in range(2):
                avg = sr = None
                if ua is not None:
                    units = ua[i,n,layer]
                    avg = float(np.mean(units,dtype=np.float64))
                    if avg > 0:
                        sr = float(np.mean(units/avg < c.rua_threshold))
                rows.append(dict(member="ABC"[i], network=name, layer=layer+1,
                                 fau=float(fau[i,n,layer]), ua_mean=avg,
                                 stagnation_ratio=sr, no_gradient=None if ua is None else int(avg==0),
                                 threshold=c.rua_threshold, window_updates=c.sr_window if t else 0,
                                 window_minibatches=c.sr_window*c.minibatches*c.epochs if t else 0))
    return rows
