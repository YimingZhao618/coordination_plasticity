"""Evaluation-only controls. No training, reset policy or reward changes."""
import numpy as np

from .mpe_metrics import BODY, MEMBERS, PERMS, TOUCH, length, mean, member_matrix

ORDERS = {"natural": (0, 1, 2), "rotate1": (1, 2, 0), "rotate2": (2, 0, 1)}
PEER = ("far", "near", "sham")


def peer_starts(seed, layout, obstacles, radii, repetitions):
    """Matched triples with all six directed focal/peer pairs. Synthetic, eval only.

    The peer's displacement from far has equal length in the near and sham arms.
    In sham its nearest goal remains unchanged. Only the peer moves at reset.
    """
    rng = np.random.default_rng([seed, layout, 9203])
    count = len(PERMS) * repetitions
    chunks = []
    for _ in range(128):
        # Sample uniformly before conditioning. Roles here are focal, peer, third.
        p = rng.uniform(-1, 1, size=(1024, 3, 2))
        g = rng.uniform(-1, 1, size=p.shape)
        i, j = np.triu_indices(3, 1)
        dist = length(p[:, :, None] - g[:, None])
        nearest = dist.argmin(-1)
        unique = (np.diff(np.sort(nearest, axis=1), axis=1) > 0).all(-1)
        ok = unique & (length(g[:, i] - g[:, j]).min(1) > .50)
        ok &= (length(p[:, i] - p[:, j]).min(1) > .35)
        ok &= (length(p[:, :, None] - obstacles) > radii + BODY + .02).all((1, 2))
        ok &= (length(g[:, :, None] - obstacles) > radii + BODY).all((1, 2))
        ok &= (dist.min((1, 2)) > TOUCH) & (dist[:, 0].min(1) > .42)
        if not ok.any():
            continue
        for start, goals, ids in zip(p[ok], g[ok], nearest[ok], strict=True):
            # Require a closer competitor for the focal member's nearest landmark.
            theta = rng.uniform(0, 2 * np.pi, (2, 96))
            unit = np.stack([np.cos(theta), np.sin(theta)], -1)
            near = goals[ids[0]] + unit[0] * rng.uniform(.22, .37, (96, 1))
            sham = start[1] + unit[1] * length(near - start[1])[:, None]
            valid = length(near - start[1]) > .3
            for pos, target in ((near, ids[0]), (sham, ids[1])):
                d = length(pos[:, None] - goals)
                valid &= (d.argmin(1) == target) & (d.min(1) > TOUCH)
                valid &= (np.abs(pos) <= 1).all(1)
                valid &= (length(pos[:, None] - start[[0, 2]]) > .35).all(1)
                valid &= (length(pos[:, None] - obstacles) > radii + BODY + .02).all(1)
            if not valid.any():
                continue
            k = valid.argmax()
            roles = PERMS[len(chunks) % len(PERMS)]
            s = np.empty_like(start)
            s[roles] = start
            chunks.append((s, goals, near[k], sham[k], *roles, ids[0]))
            if len(chunks) == count:
                break
        if len(chunks) == count:
            break
    if len(chunks) != count:
        raise ValueError(f"Insufficient non-overlapping probe positions on layout {layout}")
    starts, goals, near, sham, focal, peer, other, goal = map(np.array, zip(*chunks))
    out = dict(far=starts, goals=goals, focal=focal, peer=peer, other=other, goal=goal)
    for name, coordinates in (("near", near), ("sham", sham)):
        shifted = starts.copy()
        shifted[np.arange(count), peer] = coordinates
        out[name] = shifted
    return {k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in out.items()}


def order_rows(base, altered, order):
    """Compare physical destinations and the input slots they correspond to."""
    inv = np.argsort(order)
    for phase in ("first", "end"):
        for a in MEMBERS:
            x, y = base[phase + "_" + a], altered[phase + "_" + a]
            valid = (x >= 0) & (y >= 0)
            yield dict(member=a, phase=phase, n=len(x), paired_n=int(valid.sum()),
                       physical_same=mean(x == y, valid),
                       slot_same=mean(x == inv[np.maximum(y, 0)], valid),
                       coverage_delta=mean(altered["coverage"] - base["coverage"]),
                       full_time_delta=mean(altered["full_time"] - base["full_time"]))


def peer_rows(spec, metrics):
    f, b, goal = spec["focal"], spec["peer"], spec["goal"]
    idx = np.arange(len(f))
    clean = np.ones(len(f), bool)
    for name in PEER:
        clean &= member_matrix(metrics[name], "contact")[idx, f] == 0
    # Compare the very first decision before motion, collisions or action sampling.
    # Native action order is still, -x, +x, -y, +y.
    direction = spec["goals"][idx, goal] - spec["far"][idx, f]
    direction /= length(direction)[:, None]
    forces = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
    probabilities = {arm: np.stack([metrics[arm]["policy_" + a] for a in MEMBERS], axis=1)[idx, f]
                     for arm in PEER}
    projection = {arm: ((p @ forces) * direction).sum(-1) for arm, p in probabilities.items()}
    for phase in ("first", "end"):
        chosen = {k: member_matrix(metrics[k], phase)[idx, f] for k in PEER}
        for a, peer, _ in PERMS:
            pair = (f == a) & (b == peer)
            for subset, mask in (("all", pair), ("no_focal_contact", pair & clean)):
                row = dict(member=MEMBERS[a], moved=MEMBERS[peer], phase=phase, subset=subset,
                           n=int(mask.sum()))
                common = mask.copy()
                for arm in PEER:
                    common &= chosen[arm] >= 0
                    row[arm + "_unresolved"] = mean(chosen[arm] < 0, mask)
                    row[arm + "_takes_goal"] = mean(chosen[arm] == goal, mask)
                    for field in ("full_time", "coverage", "missing_goal_steps", "agent_contact"):
                        row[arm + "_" + field] = mean(metrics[arm][field], mask)
                row["all_resolved_n"] = int(common.sum())
                # Switching to another actual goal excludes merely failing to arrive.
                eligible = common & (chosen["far"] == goal)
                row["eligible_n"] = int(eligible.sum())
                for arm in ("near", "sham"):
                    row[arm + "_switch"] = mean(chosen[arm] != goal, eligible)
                    tv = .5 * np.abs(probabilities[arm] - probabilities["far"]).sum(-1)
                    row[arm + "_first_tv"] = mean(tv, mask)
                    row[arm + "_toward_delta"] = mean(projection[arm] - projection["far"], mask)
                row["first_tv_excess"] = mean(
                    .5 * (np.abs(probabilities["near"] - probabilities["far"]).sum(-1) -
                          np.abs(probabilities["sham"] - probabilities["far"]).sum(-1)), mask)
                row["toward_excess"] = mean(projection["near"] - projection["sham"], mask)
                row["switch_excess"] = (
                    row["near_switch"] - row["sham_switch"] if eligible.any() else None
                )
                yield row
