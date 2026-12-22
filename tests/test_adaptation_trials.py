"""Small regression tests for the two diagnostic branches. No training jobs."""

import unittest
from dataclasses import replace

try:
    import jax.numpy as jnp
    import flax
    import optax
except ImportError:
    jnp = None


@unittest.skipIf(jnp is None, "requires recurrent trainer dependencies")
class TrialTests(unittest.TestCase):
    def test_checkpoint_grid_and_original_clock(self):
        from coordlab.adaptation_trials import evaluation_schedule, check_config
        from coordlab.history_comparison import ORIGINAL_MARKS
        from coordlab.order_recurrent import RecurrentConfig
        dense = RecurrentConfig.load("configs/orders_rnn.json")
        c = replace(dense, marks=ORIGINAL_MARKS)
        check_config(c, dense)
        marks = evaluation_schedule(c, 114)
        self.assertEqual((marks[0], marks[-1]), (114, 457))
        self.assertEqual(marks, tuple(n for n in dense.marks if n >= 114))
        with self.assertRaises(ValueError):
            evaluation_schedule(c, 116)  # Available on dense grid but not in the old source.
        with self.assertRaises(ValueError):
            check_config(c, replace(dense, rollout=128))

    def test_mix_copies_the_right_member_including_optimizer(self):
        from coordlab.adaptation_trials import mix
        def member(n):
            return dict(w=jnp.arange(3)+n, adam=jnp.arange(3)+n*10)
        composed = mix(member(1), member(2), member(3))
        self.assertEqual(composed["w"].tolist(), [1, 3, 5])
        self.assertEqual(composed["adam"].tolist(), [10, 21, 32])

    def test_fixed_partner_and_learner_contrasts(self):
        from coordlab.adaptation_trials import contrasts, SCORES
        scores = []
        for route in "AB":
            for pair in ("SS", "SL", "LS", "LL"):
                value = int(pair[0] == "L")*2 + int(pair[1] == "L")
                scores.append(dict(pair=pair, route=route, **{
                    f"{field}_{part}": value if field != "delivery_accuracy" else None
                    for part in ("auc", "start", "end") for field in SCORES}))
        out = list(contrasts(scores, "L"))
        self.assertEqual(len(out), 8)
        for item in out:
            self.assertEqual(item["role"] == "learner", item["changed"] == item["route"])
            self.assertEqual(item["delta_soups_auc"], 2 if item["changed"] == "A" else 1)
            self.assertIsNone(item["delta_delivery_accuracy_auc"])

    def test_auc_uses_only_remaining_window(self):
        from coordlab.adaptation_trials import summarize
        rows = [dict(update=n, additional_steps=n-114, first_correct=v, soups=v,
                     return_unshaped=20*v, delivery_accuracy=None,
                     first_correct_0=v, first_correct_1=v, no_delivery=0,
                     fixed_opening=1, correction_rate=None, later_accuracy=None)
                for n, v in [(114, 0.), (116, 1.), (122, 1.)]]
        result = summarize(rows)
        self.assertAlmostEqual(result["first_correct_auc"], 7/8)
        self.assertIsNone(result["delivery_accuracy_auc"])
