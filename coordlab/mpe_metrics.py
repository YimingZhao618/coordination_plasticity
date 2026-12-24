"""Offline statistics for three-agent MEAL Spread. Never used as rewards."""
from itertools import permutations

import numpy as np

PERMS = np.array(list(permutations(range(3))))
MEMBERS = "ABC"
TOUCH = .20
BODY = .15
WINDOW = 10
STABLE = 3


def length(v):
    return np.linalg.norm(v, axis=-1)


def auc(steps, values):
    """Time average; use actual intervals, including the shorter final one."""
    t, y = np.asarray(steps, float), np.asarray(values, float)
    if (t.ndim != 1 or len(t) < 2 or t[0] != 0 or y.shape != t.shape
            or not np.isfinite(t).all() or not np.isfinite(y).all() or np.any(np.diff(t) <= 0)):
        raise ValueError("Incomplete or unordered learning curve")
    return float(np.diff(t) @ ((y[1:] + y[:-1]) / 2) / t[-1])


def matching_size(hits):
    """Maximum number of simultaneously covered goals with distinct agents."""
    return hits[..., np.arange(3), PERMS].sum(-1).max(-1)


def groups(m):
    # Strata depend only on the initial geometry. Keep empty cells explicit.
    yield "all", np.ones(len(m["coverage"]), bool)
    for k, name in [(3, "distinct"), (2, "two_share"), (1, "three_share")]:
        yield name, m["nearest_count"] == k
    yield "shared", m["nearest_count"] < 3
    for name, group in [
        ("blocked", m["blocked"]), ("far", m["start_distance"] >= .6),
        ("close_goals", m["goal_spacing"] < .4),
    ]:
        yield name, group
        yield "not_" + name, ~group
        for conflict, label in [(True, "shared"), (False, "distinct")]:
            selected = (m["nearest_count"] < 3) == conflict
            yield label + "/" + name, selected & group
            yield label + "/not_" + name, selected & ~group


def mean(x, mask=None):
    x = np.asarray(x)
    if mask is not None:
        x = x[mask]
    finite = np.isfinite(x)
    return float(x[finite].mean()) if finite.any() else None


def _geometry(start, targets, dist, obs, radii):
    n = len(start)
    nearest = dist.argmin(-1)
    delta = targets[np.arange(n)[:, None], nearest] - start
    rel = obs - start[:, :, None, :]
    vec = delta[:, :, None, :]
    t = (rel * vec).sum(-1) / np.maximum((vec ** 2).sum(-1), 1e-12)
    closest = rel - np.clip(t, 0, 1)[..., None] * vec
    i, j = np.triu_indices(3, 1)
    return dict(
        nearest_count=1 + (np.diff(np.sort(nearest, axis=1), axis=1) != 0).sum(-1),
        start_distance=dist.min(-1).mean(1),
        goal_spacing=length(targets[:, i] - targets[:, j]).min(1),
        blocked=(length(closest) < radii + BODY).any((1, 2)),
        initial_overlap=((length(start[:, i] - start[:, j]) < 2 * BODY).any(1)
                         | (length(rel) < radii + BODY).any((1, 2))),
    )


def _longest_empty(empty):
    # Longest consecutive empty spell on any single landmark, including tails.
    tick = np.arange(1, empty.shape[1] + 1)[None, :, None]
    last = np.maximum.accumulate(np.where(empty, 0, tick), axis=1)
    return (tick - last).max((1, 2))


def _member_outcomes(d, start_d, motion):
    """Physical goal indices 0,1,2. -1 means unresolved, not a fourth target."""
    n, steps = d.shape[:2]
    inside = d < TOUCH
    # In overlapping target disks, do not guess an agent's assignment.
    chosen = np.where(inside.sum(-1) == 1, d.argmin(-1), -1)
    first_t = (chosen >= 0).argmax(1)
    first = np.take_along_axis(chosen, first_t[:, None], axis=1)[:, 0]
    last = chosen[:, -1]
    stable = np.where((chosen[:, -STABLE:] == last[:, None]).all(1), last, -1)
    complete = (np.sort(stable, axis=1) == np.arange(3)).all(1)
    # "Pursuit" is a displacement proxy only. Count an early destination
    # if its distance fell by >= 0.05 and it had the largest net drop.
    progress = start_d - d[:, min(WINDOW, steps) - 1]
    approach = np.where(progress.max(-1) >= .05, progress.argmax(-1), -1)
    i, j = np.triu_indices(3, 1)
    duplicate = ((approach[:, i] == approach[:, j]) & (approach[:, i] >= 0)).any(1)
    m = dict(stable_assignment=complete, early_same_goal=duplicate,
             early_directed_count=(approach >= 0).sum(-1))
    # Only compare travel to an observed destination. Initial occupiers may
    # arrive at t=0. They are excluded from route efficiency for that member.
    reached = (chosen == stable[:, None]) & (stable[:, None] >= 0)
    starting = (start_d < TOUCH)
    already = (starting.sum(-1) == 1) & (starting.argmax(-1) == stable)
    arrival = np.where(already, 0, reached.argmax(1) + 1)
    tick = np.arange(1, steps + 1)[None, :, None]
    traveled = (motion * (tick <= arrival[:, None])).sum(1)
    direct = np.take_along_axis(start_d, np.maximum(stable, 0)[..., None], axis=2)[..., 0]
    valid = (stable >= 0) & (direct > TOUCH) & (traveled > 1e-7)
    efficiency = np.where(valid, np.maximum(direct - TOUCH, 0) / np.maximum(traveled, 1e-7), np.nan)
    away = ((tick > arrival[:, None]) & ~reached).sum(1)
    for k, name in enumerate(MEMBERS):
        m["first_" + name] = first[:, k]
        m["end_" + name] = stable[:, k]
        m["approach_" + name] = approach[:, k]
        m["arrival_" + name] = np.where(stable[:, k] >= 0, arrival[:, k], np.nan)
        m["path_" + name] = np.where(stable[:, k] >= 0, traveled[:, k], np.nan)
        m["efficiency_" + name] = efficiency[:, k]
        m["away_" + name] = np.where(stable[:, k] >= 0, away[:, k], np.nan)
    return m


def analyze(trace):
    """Return one equal-length vector per statistic. Axis order episode, step, member."""
    p, start, g = (trace[k] for k in ("agents", "initial", "goals"))
    obs, radii = trace["obstacles"], trace["radii"]
    n, steps = p.shape[:2]
    if (p.shape != (n, steps, 3, 2) or start.shape != (n, 3, 2) or g.shape != start.shape
            or steps < STABLE or n == 0 or obs.shape != (4, 2) or radii.shape != (4,)
            or trace["coverage"].shape != (n, steps) or trace["rewards"].shape != (n, steps, 3)):
        raise ValueError("Expected full three-member Spread traces")
    for x in (p, start, g, obs, radii, trace["coverage"], trace["rewards"], trace["initial_policy"]):
        if not np.isfinite(x).all():
            raise FloatingPointError("Non-finite trajectory")
    if trace["initial_policy"].shape != (n, 3, 5) or not np.allclose(
            trace["initial_policy"].sum(-1), 1, atol=1e-5):
        raise ValueError("Invalid first action probabilities")
    done = trace["done"]
    if done.shape != (n, steps) or done[:, :-1].any() or not done[:, -1].all():
        raise ValueError("Train/eval horizon mismatch or early reset")
    start_d = length(start[:, :, None] - g[:, None])
    d = length(p[:, :, :, None] - g[:, None, None])
    hits = d < TOUCH
    occupied = hits.any(2)
    match = matching_size(hits)
    full = match == 3
    i, j = np.triu_indices(3, 1)
    contacts = length(p[:, :, i] - p[:, :, j]) < 2 * BODY
    wall = length(p[:, :, :, None] - obs) < radii + BODY
    motion = length(np.diff(p, axis=1, prepend=start[:, None]))
    m = _geometry(start, g, start_d, obs, radii)
    m.update(
        coverage=trace["coverage"].mean(1),
        mean_member_return=trace["rewards"].sum(1).mean(1),
        distinct_coverage=match.mean(1) / 3,
        full_time=full.mean(1),
        any_full=full.any(1),
        first_full_capped=np.where(full.any(1), full.argmax(1) + 1, steps + 1),
        missing_goal_steps=(~occupied).sum((1, 2)),
        longest_vacancy=_longest_empty(~occupied),
        duplicate_occupancy=(hits.sum(2) >= 2).any(-1).mean(1),
        duplicate_with_gap=((hits.sum(2) >= 2).any(-1) & ~occupied.all(-1)).mean(1),
        multi_credit=(hits.sum(-1) >= 2).any(-1).mean(1),
        agent_contact=contacts.any(-1).mean(1),
        obstacle_contact=wall.any((2, 3)).mean(1),
        path_total=motion.sum((1, 2)),
    )
    for k, name in enumerate(MEMBERS):
        involved = (i == k) | (j == k)
        m["contact_" + name] = contacts[:, :, involved].any(-1).mean(1)
        m["policy_" + name] = trace["initial_policy"][:, k]
    m.update(_member_outcomes(d, start_d, motion))
    return m


OUTCOMES = (
    "coverage", "mean_member_return", "distinct_coverage", "full_time", "any_full",
    "first_full_capped", "missing_goal_steps", "longest_vacancy", "duplicate_occupancy",
    "duplicate_with_gap", "early_same_goal", "early_directed_count", "multi_credit",
    "agent_contact", "obstacle_contact", "path_total", "stable_assignment",
)


def summary(m, mask):
    return dict(n=int(mask.sum()), **{x: mean(m[x], mask) for x in OUTCOMES})


def member_matrix(m, name):
    return np.column_stack([m[name + "_" + a] for a in MEMBERS])


def paired(before, after, mask):
    """Only compare assignments observed on both sides, report selection counts."""
    old, new = member_matrix(before, "end"), member_matrix(after, "end")
    both = mask & before["stable_assignment"] & after["stable_assignment"]
    same = both & (old == new).all(1)
    changed = both & ~same
    out = dict(n=int(mask.sum()), both_stable_n=int(both.sum()), same_n=int(same.sum()),
               changed_n=int(changed.sum()), changed_rate=mean(changed, both),
               newly_stable_n=int((mask & ~before["stable_assignment"] & after["stable_assignment"]).sum()),
               lost_stable_n=int((mask & before["stable_assignment"] & ~after["stable_assignment"]).sum()))
    for k in OUTCOMES:
        delta = after[k].astype(float) - before[k]
        out[k + "_delta"] = mean(delta, mask)
        if k in ("full_time", "coverage", "obstacle_contact", "agent_contact", "early_same_goal"):
            out["same_" + k + "_delta"] = mean(delta, same)
            out["changed_" + k + "_delta"] = mean(delta, changed)
    # These three terms sum to the observed difference in *all* paired episodes.
    # Partition by observed endpoints, without claiming a causal decomposition.
    for k in ("coverage", "full_time"):
        delta = after[k].astype(float) - before[k]
        for name, subset in (("same", same), ("changed", changed), ("unresolved", mask & ~both)):
            out[name + "_" + k + "_weighted"] = (
                float(delta[subset].sum() / mask.sum()) if mask.any() else None
            )
    for name in ("arrival", "path", "efficiency", "away"):
        diff = member_matrix(after, name) - member_matrix(before, name)
        valid = same[:, None] & np.isfinite(diff)
        out["same_" + name + "_members"] = int(valid.sum())
        out["same_" + name + "_delta"] = mean(diff, valid)
    return out
