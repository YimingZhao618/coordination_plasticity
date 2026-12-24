"""Matched frozen rollouts, archives and diagnostics for native MPE."""
from hashlib import sha256

import numpy as np

from .mpe_metrics import analyze, summary
from .mpe_probes import ORDERS, PEER, order_rows, peer_rows, peer_starts
from .storage import csv_file, dump, put


def _archive(path, **data):
    put(path, lambda fp: np.savez_compressed(fp, **data))


def _digest(*arrays):
    h = sha256()
    for x in arrays:
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


class Evaluation:
    """Same natural positions, action sampling keys and probes at every checkpoint."""

    def __init__(self, engine, spec, layout):
        import jax
        from .runner import key

        self.engine = engine
        self.spec = spec
        self.layout = layout
        self.natural = engine.reset_batch(
            False, jax.random.split(key(spec["seed"], 31, layout), spec["episodes"]))
        self.actions = key(spec["seed"], 32, layout)
        self.peer_key = key(spec["seed"], 34, layout)
        self.cases = None

    def _cases(self, geometry):
        import jax
        import jax.numpy as j
        from .runner import key

        if self.cases is None:
            spec = self.spec
            self.cases = peer_starts(spec["seed"], self.layout, geometry["obstacles"],
                                     geometry["radii"], spec["peer_repeats"])
            self.template = self.engine.reset_batch(False, jax.random.split(
                key(spec["seed"], 33, self.layout), len(self.cases["goals"])))
        cases = self.cases
        for variant in PEER:
            pos = self.template.state.p_pos.at[:, :3].set(j.asarray(cases[variant]))
            pos = pos.at[:, 3:6].set(j.asarray(cases["goals"]))
            yield variant, self.template._replace(state=self.template.state.replace(p_pos=pos))

    def measure(self, weights, dest, probes):
        import jax
        import jax.numpy as j

        def rollout(tag, start, action_key):
            order = j.asarray(ORDERS.get(tag, ORDERS["natural"]), dtype=j.int32)
            arrays = jax.device_get(self.engine.trace(weights, start, action_key, order))
            stats = analyze(arrays)
            _archive(dest / (tag + ".npz"), **arrays)
            return arrays, stats

        trace, data = rollout("natural", self.natural, self.actions)
        _archive(dest / "stats.npz", **data)
        stats = summary(data, np.ones(self.spec["episodes"], bool))
        if probes:
            ordering = []
            for tag in ("rotate1", "rotate2"):
                _, m = rollout(tag, self.natural, self.actions)
                ordering.extend(dict(order=tag, **row) for row in order_rows(data, m, ORDERS[tag]))
            csv_file(dest / "permutations.csv", ordering)
            metrics = {}
            for tag, start in self._cases(trace):
                _, metrics[tag] = rollout(tag, start, self.peer_key)
            _archive(dest / "peer_cases.npz", **self.cases)
            csv_file(dest / "peer_response.csv", list(peer_rows(self.cases, metrics)))
        digest = _digest(*(trace[k] for k in ("initial", "goals", "obstacles", "radii")))
        dump(dest / "summary.json", dict(stats, initial_sha256=digest,
                                          horizon=trace["agents"].shape[1], probes=probes))
        return stats
