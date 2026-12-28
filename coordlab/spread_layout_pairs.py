"""Geometry-only screening of matched MEAL Spread task changes."""
from itertools import permutations

import numpy as np


ASSIGNMENTS = np.asarray(list(permutations(range(3))))
MEMBERS = np.arange(3)
TYPES = ("route", "allocation")
BODY = 0.15
GOAL_RADIUS = 0.20


def distances_to_segments(start, end, centers):
    delta = end - start
    offset = centers - start[..., None, :]
    length_squared = np.sum(delta * delta, axis=-1)
    fraction = np.clip(np.sum(offset * delta[..., None, :], axis=-1) /
                       np.maximum(length_squared[..., None], 1e-12), 0, 1)
    return np.linalg.norm(offset - fraction[..., None] * delta[..., None, :], axis=-1)


def clear_segments(start, end, centers, clearance):
    return (distances_to_segments(start, end, centers) >= clearance).all(axis=-1)


def propose_layouts(rng, radii, count):
    distances = radii[:, None] + radii[None, :] + 0.06
    i, j = np.triu_indices(4, 1)
    proposals = []
    while len(proposals) < count:
        points = rng.uniform(-1., 1., (1024, 4, 2)) * (0.85 - radii[None, :, None])
        valid = (np.linalg.norm(points[:, i] - points[:, j], axis=-1) >= distances[i, j]).all(1)
        proposals.extend(points[valid])
    return np.asarray(proposals[:count], dtype=np.float32)


def sample_openings(rng, count):
    return valid_openings(rng.uniform(-1., 1., (count, 6, 2)).astype(np.float32))


def valid_openings(points, *, mask=False):
    i, j = np.triu_indices(3, 1)
    good = (np.abs(points) <= 1).all((1, 2))
    good &= (np.linalg.norm(points[:, i] - points[:, j], axis=-1) > 0.34).all(1)
    good &= (np.linalg.norm(points[:, 3+i] - points[:, 3+j], axis=-1) > 0.44).all(1)
    good &= (np.linalg.norm(points[:, :3, None] - points[:, None, 3:], axis=-1) > 0.25).all((1, 2))
    return good if mask else points[good]


def crossing(rng, center, axis, before=0., after=0.):
    normal = np.column_stack((-axis[:, 1], axis[:, 0]))
    center = center + normal * rng.uniform(-0.13, 0.13, (len(center), 1))
    lengths = rng.uniform(0.32, 0.92, (len(center), 2))
    return center - axis * (lengths[:, :1] + before), center + axis * (lengths[:, 1:] + after)


def obstacle_openings(rng, count, route, allocation):
    """Propose old assignments whose direct routes cross the newly placed obstacles.

    All proposals are fresh coordinates. Constructing a crossing only biases the
    sampler. A reference policy and the physical controls still determine whether
    that opening qualifies. Randomize the identities and landmark input order.
    """
    pts = rng.uniform(-1., 1., (count, 6, 2))
    selected_route = rng.integers(4, size=count)
    selected_alloc = rng.integers(4, size=count)
    r, a = route.centers[selected_route], allocation.centers[selected_alloc]
    angles = rng.uniform(0., 2*np.pi, (count, 2))
    unit = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    family = rng.random(count)
    # A route crosses one obstacle in the route control, a different member's
    # route crosses an obstacle in the allocation control.
    separate = family < .44
    pts[separate, 0], pts[separate, 3] = crossing(rng, r[separate], unit[separate, 0])
    alloc_only = (family >= .44) & (family < .70)
    changed = separate | alloc_only
    pts[changed, 1], pts[changed, 4] = crossing(rng, a[changed], unit[changed, 1])
    # A single original leg passes near a disk in each condition. Endpoints
    # are drawn on opposite sides of the two disks.
    same = (family >= .70) & (family < .94)
    delta = a[same] - r[same]
    distance = np.linalg.norm(delta, axis=1, keepdims=True)
    axis = np.where(distance > 1e-6, delta / np.maximum(distance, 1e-6), unit[same, 0])
    axis *= rng.choice([-1, 1], (len(axis), 1))
    pts[same, 0], pts[same, 3] = crossing(rng, (a[same]+r[same])*.5, axis, distance*.5, distance*.5)
    order = rng.integers(len(ASSIGNMENTS), size=(2, count))
    points = np.concatenate((pts[np.arange(count)[:, None], ASSIGNMENTS[order[0]]],
                             pts[np.arange(count)[:, None], ASSIGNMENTS[order[1]]+3]), axis=1)
    return valid_openings(points.astype(np.float32))


class Paths:
    """A visibility graph around inflated obstacles, shared by all openings on a layout."""

    def __init__(self, centers, radii):
        self.centers = np.asarray(centers)
        self.clearance = np.asarray(radii) + BODY + 0.025
        angles = np.arange(12) * (2 * np.pi / 12)
        directions = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
        ring = self.clearance / np.cos(np.pi / 12) + 0.012
        nodes = (self.centers[:, None] + ring[:, None, None] * directions).reshape(-1, 2)
        self.nodes = nodes[self.valid(nodes)]
        free = clear_segments(self.nodes[:, None], self.nodes[None], self.centers, self.clearance)
        edges = np.linalg.norm(self.nodes[:, None] - self.nodes[None], axis=-1)
        self.cost = np.where(free, edges, np.inf)
        self.next = np.where(free, np.arange(len(self.nodes))[None, :], -1)
        for k in range(len(self.nodes)):
            via = self.cost[:, k, None] + self.cost[None, k, :]
            shorter = via < self.cost
            self.next = np.where(shorter, self.next[:, k, None], self.next)
            self.cost = np.minimum(self.cost, via)

    def valid(self, points):
        distances = np.linalg.norm(points[..., None, :] - self.centers, axis=-1)
        return (distances >= self.clearance + 0.015).all(-1)

    def paths(self, points, waypoints=False):
        if not waypoints and len(points) > 512:
            blocks = [self.paths(points[i:i+512]) for i in range(0, len(points), 512)]
            return tuple(np.concatenate(items, axis=0) for items in zip(*blocks, strict=True))
        starts, goals = points[:, :3], points[:, 3:]
        def attachments(positions):
            free = clear_segments(positions[..., None, :], self.nodes, self.centers, self.clearance)
            d = np.linalg.norm(positions[..., None, :] - self.nodes, axis=-1)
            return np.where(free, d, np.inf)

        first, last = attachments(starts), attachments(goals)
        via_start = first[..., :, None] + self.cost
        best_start = via_start.argmin(axis=-2)
        best_end = via_start.min(axis=-2)[:, :, None, :] + last[:, None, :, :]
        end = best_end.argmin(axis=-1)
        detour = best_end.min(axis=-1)
        direct = np.linalg.norm(starts[:, :, None] - goals[:, None], axis=-1)
        free = clear_segments(starts[:, :, None], goals[:, None], self.centers, self.clearance)
        cost = np.where(free, direct, detour)
        if not waypoints:
            return cost, free

        # Paths are padded with their final goal. The controller may skip passed waypoints.
        paths = np.broadcast_to(goals[:, None, :, None], (*cost.shape, len(self.nodes) + 1, 2)).copy()
        for case, member, goal in np.argwhere(~free & np.isfinite(cost)):
            finish = end[case, member, goal]
            node = best_start[case, member, finish]
            for i in range(len(self.nodes)):
                paths[case, member, goal, i] = self.nodes[node]
                if node == finish:
                    break
                node = self.next[node, finish]
            else:
                raise RuntimeError("Cycle in obstacle waypoint graph")
        return paths.astype(np.float32)


def best_cost(cost):
    return cost[:, MEMBERS, ASSIGNMENTS].max(axis=-1).min(axis=-1)


def geometry_screen(points, old, reference, candidates):
    """Match by best arrival cost, with a separation in the cost of keeping old goals."""
    old_cost, old_free = old.paths(points)
    # Unstable reference assignments remain in the exported data as unresolved.
    known = (reference >= 0).all(axis=1)
    # Fall back to a geometry proposal on unresolved openings for screening only.
    # The physical/learned gate uses the observed old assignments exclusively.
    default = ASSIGNMENTS[old_cost[:, MEMBERS, ASSIGNMENTS].max(axis=-1).argmin(axis=-1)]
    reference = np.where(known[:, None], reference, default)
    i = np.arange(len(points))[:, None]
    with np.errstate(invalid="ignore"):
        old_gap = old_cost[i, MEMBERS, reference].max(axis=1) - best_cost(old_cost)
        old_good = old.valid(points).all(axis=1) & (old_gap <= 0.12)
        record = []
        for layout in candidates:
            cost, free = layout.paths(points)
            assigned = cost[i, MEMBERS, reference]
            new_block = (~free[i, MEMBERS, reference] & old_free[i, MEMBERS, reference]).any(axis=1)
            best = best_cost(cost)
            finite = np.isfinite(cost).all((1, 2))
            valid = old_good & layout.valid(points).all(axis=1) & finite
            gap = assigned.max(axis=1) - best
            record.append((valid & (gap <= 0.10) & new_block,
                           valid & (gap >= 0.15), best, cost.mean((1, 2))))
    return record


def select_pairs(screen, known, limit, *, distinct=True, per_role=None):
    ranked = []
    for i, route in enumerate(screen):
        for j, allocation in enumerate(screen):
            if i == j:
                continue
            mask = matched(route, allocation)
            if mask.any():
                ranked.append((int((mask & known).sum()), int(mask.sum()), i, j))
    if not ranked:
        raise ValueError("No geometric pair found. Increase --openings or --candidates before calibration.")
    ranked.sort(key=lambda row: (-row[0], -row[1], row[2:]))
    selected = []
    route_count, allocation_count = {}, {}
    for _, _, i, j in ranked:
        if distinct and any(i in pair or j in pair for pair in selected):
            continue
        if per_role is not None and (route_count.get(i, 0) >= per_role or allocation_count.get(j, 0) >= per_role):
            continue
        selected.append((i, j))
        route_count[i] = route_count.get(i, 0) + 1
        allocation_count[j] = allocation_count.get(j, 0) + 1
        if len(selected) == limit:
            break
    return selected


def matched(route, allocation):
    with np.errstate(invalid="ignore"):
        return (route[0] & allocation[1] & (abs(route[2] - allocation[2]) <= 0.30)
                & (abs(route[3] - allocation[3]) <= 0.22))


def paired_assignment_errors(points, old, route, allocation, *, with_strength=False):
    """Zero error meets the geometry screen. Distance to it guides new proposals."""
    usable = (old.valid(points) & route.valid(points) & allocation.valid(points)).all(axis=1)
    errors = np.full((len(points), len(ASSIGNMENTS)), np.inf)
    strength = np.full_like(errors, -np.inf) if with_strength else None
    if not usable.any():
        return (errors, strength) if with_strength else errors
    pts = points[usable]
    old_cost, old_free = old.paths(pts)
    route_cost, route_free = route.paths(pts)
    alloc_cost, _ = allocation.paths(pts)
    old_costs, route_costs, alloc_costs = [
        cost[:, MEMBERS, ASSIGNMENTS].max(axis=-1) for cost in (old_cost, route_cost, alloc_cost)]
    old_best, route_best, alloc_best = [c.min(axis=1) for c in (old_costs, route_costs, alloc_costs)]
    new_block = (old_free & ~route_free)[:, MEMBERS, ASSIGNMENTS].any(axis=-1)
    with np.errstate(invalid="ignore"):
        route_gap = route_costs - route_best[:, None]
        alloc_gap = alloc_costs - alloc_best[:, None]
        old_gap = old_costs - old_best[:, None]
        best_mismatch = abs(route_best - alloc_best)
        average_mismatch = abs(route_cost.mean((1, 2)) - alloc_cost.mean((1, 2)))
        difficulty_mismatch = np.maximum(best_mismatch - .30, 0) + np.maximum(average_mismatch - .22, 0)
        error = (difficulty_mismatch[:, None] + .08 * ~new_block
                 + np.maximum(old_gap - .12, 0) + np.maximum(route_gap - .10, 0)
                 + np.maximum(.15 - alloc_gap, 0))
        if with_strength:
            priority = (alloc_gap - old_gap - route_gap
                        - .5 * (best_mismatch + average_mismatch)[:, None])
            strength[usable] = np.where(np.isfinite(priority), priority, -np.inf)
    errors[usable] = np.where(np.isfinite(error) & np.isfinite(alloc_costs), error, np.inf)
    return (errors, strength) if with_strength else errors


def paired_assignment_masks(points, old, route, allocation):
    return paired_assignment_errors(points, old, route, allocation) == 0


def refine_openings(rng, points, assignments, old, route, allocation, count=192, attempts=192):
    """Vary independent confirmed templates near the two-condition geometry boundary."""
    lookup = (assignments[:, None] == ASSIGNMENTS).all(axis=-1).argmax(axis=1)
    e = paired_assignment_errors(points, old, route, allocation)[np.arange(len(points)), lookup]
    order = np.argsort(e, kind="stable")
    order = order[np.isfinite(e[order])]
    if not len(order):
        return np.empty((0, 6, 2), dtype=np.float32), np.empty(0, dtype=int)
    best = allocation.paths(points[order])[0][:, MEMBERS, ASSIGNMENTS].max(axis=-1).argmin(axis=-1)
    # Keep the nearest templates and give rarer alternative allocations a chance.
    close_count = count * 2 // 3
    extra = [order[close_count:][best[close_count:] == i][:(count-close_count)//len(ASSIGNMENTS)]
             for i in range(len(ASSIGNMENTS))]
    sources = np.concatenate([order[:close_count], *extra])
    scales = np.resize(np.array([.035, .08, .15]), attempts)
    jitter = rng.normal(0, 1, (len(sources), attempts, 6, 2)) * scales[None, :, None, None]
    jitter[:, 0] = 0
    parents = np.repeat(sources, attempts)
    proposed = (points[sources, None] + jitter).reshape(-1, 6, 2).astype(np.float32)
    good = valid_openings(proposed, mask=True)
    proposed, parents = proposed[good], parents[good]
    e = paired_assignment_errors(proposed, old, route, allocation)
    use = e[np.arange(len(proposed)), lookup[parents]] == 0
    return proposed[use], parents[use]


def stable_mode(samples, minimum):
    votes = np.stack([(samples == a).all(axis=-1).sum(axis=0) for a in ASSIGNMENTS], axis=1)
    winner = votes.argmax(axis=1)
    support = votes.max(axis=1)
    known = (support >= minimum) & ((votes == support[:, None]).sum(1) == 1)
    return np.where(known[:, None], ASSIGNMENTS[winner], -1), support


def assignment_scores(scores, assignment):
    """Select a known assignment's physical reference and best-minus-old gap."""
    matches = (assignment[:, None] == ASSIGNMENTS).all(axis=-1)
    known = matches.any(axis=1)
    old = np.where(known, scores[np.arange(len(scores)), matches.argmax(axis=1)], np.nan)
    return old, scores.max(axis=1) - old
