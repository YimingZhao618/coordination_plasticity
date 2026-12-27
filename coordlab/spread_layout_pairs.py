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
    points = rng.uniform(-1., 1., (count, 6, 2)).astype(np.float32)
    i, j = np.triu_indices(3, 1)
    good = (np.linalg.norm(points[:, i] - points[:, j], axis=-1) > 0.34).all(1)
    good &= (np.linalg.norm(points[:, 3+i] - points[:, 3+j], axis=-1) > 0.44).all(1)
    good &= (np.linalg.norm(points[:, :3, None] - points[:, None, 3:], axis=-1) > 0.25).all((1, 2))
    return points[good]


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


def select_pairs(screen, known, limit, *, distinct=True):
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
    for _, _, i, j in ranked:
        if distinct and any(i in pair or j in pair for pair in selected):
            continue
        selected.append((i, j))
        if len(selected) == limit:
            break
    return selected


def matched(route, allocation):
    with np.errstate(invalid="ignore"):
        return (route[0] & allocation[1] & (abs(route[2] - allocation[2]) <= 0.30)
                & (abs(route[3] - allocation[3]) <= 0.22))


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
