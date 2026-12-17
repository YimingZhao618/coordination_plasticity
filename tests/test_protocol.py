import unittest

from coordlab.protocol import (
    BASELINE,
    HISTORY,
    LEVELS,
    TARGETS,
    Config,
    Map,
    history_maps,
    target,
)
from coordlab.report import area, block_summary, contrasts


class ProtocolTest(unittest.TestCase):
    def test_teacher_budget(self):
        budget = Config.load("configs/pilot.json").budget()
        self.assertEqual(budget["branches"], 48)
        self.assertEqual(budget["updates"], 40704)
        self.assertEqual(budget["joint_steps"], 83361792)
        self.assertEqual(budget["target_eval_steps"], 4915200)

    def test_maps_and_history(self):
        reserved = {target(i, k).key() for k in LEVELS for i in range(len(TARGETS))}
        reserved.add(Map("high", *BASELINE).key())
        for seed in range(50):
            h = history_maps(seed)
            keys = {m.key() for m in h.values()}
            self.assertEqual(len(keys), 20)
            self.assertTrue(keys.isdisjoint(reserved))
            self.assertEqual(h[20], history_maps(seed, True)[20])
            self.assertEqual(set(h.values()), set(history_maps(seed, True).values()))
        self.assertEqual([len(HISTORY[h]) for h in "SMLR"], [1, 5, 20, 20])
        self.assertTrue(all(v[-1] == 20 for v in HISTORY.values()))

    def test_unequal_intervals(self):
        self.assertAlmostEqual(area([0, 1, 4], [0, 1, 1]), 0.875)
        with self.assertRaises(ValueError):
            area([0, 3, 3], [0, 1, 1])

    def test_separation(self):
        a = {(g, k, r): 0.7 for g in "SL" for k in LEVELS for r in "JABC"}
        a["L", "high", "J"] = 0.58
        a["L", "high", "A"] = 0.64
        a["L", "low", "J"] = 0.67
        result = contrasts(a)
        self.assertAlmostEqual(result["high_D"], 0.10)
        self.assertAlmostEqual(result["K"], 0.07)

    def test_counterexample(self):
        a = {(g, k, r): 0.90 for g in "SL" for k in LEVELS for r in "JABC"}
        a["L", "high", "J"] -= 0.0721
        for r in "ABC":
            a["L", "high", r] -= 0.1568
        self.assertLess(contrasts(a)["high_D"], 0)

    def test_paired_sampling(self):
        d = [
            {"seed": 0, "pair": 1, "K": -1},
            {"seed": 0, "pair": 2, "K": 1},
            {"seed": 1, "pair": 1, "K": 1},
        ]
        self.assertEqual(block_summary(d)[0]["mean"], 0.5)
        self.assertIsNone(block_summary(d[:2])[0]["lo95"])
