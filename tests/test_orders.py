"""Regression checks for the two- and three-player order environments."""

import unittest

try:
    import jax
    import jax.numpy as j
    import numpy as np
except ImportError:
    jax = None


@unittest.skipIf(jax is None, "requires JAX")
class OrderTests(unittest.TestCase):
    def test_feasible_single_member_changes(self):
        from coordlab.order_audit import audit

        for n in (2, 3):
            rows = audit(n)
            scores = {(r["order"], r["strategy"]): r["reward"] for r in rows}
            for order in (0, 1):
                for label in ("alpha", "A", "B"):
                    self.assertEqual(scores[order, label], 20)
                self.assertEqual(scores[order, "frozen"], -20)
                self.assertEqual(scores[order, f"always{1-order}"], -20)

    def test_view_and_reward_isolation(self):
        from coordlab.order_kitchen import OrderKitchen
        from coordlab.observations import OBS_SIZE

        for n in (2, 3):
            env = OrderKitchen(n)
            keys = jax.random.split(jax.random.PRNGKey(1), 8)
            states = jax.vmap(env.reset, (None, 0))(False, keys)
            view = jax.vmap(env.obs, (None, 0))
            alpha, beta = view(False, states), view(True, states)
            self.assertEqual(alpha.shape, (8, n, OBS_SIZE if n == 3 else 975))
            np.testing.assert_array_equal(alpha[:, 1:], beta[:, 1:])
            self.assertTrue(np.any(np.asarray(alpha[:, 0]) != np.asarray(beta[:, 0])))
            move = jax.jit(env.step)
            state = env.reset(False, keys[0])
            act = j.full((n,), 5)
            for x, y in zip(jax.tree.leaves(move(False, state, act)),
                            jax.tree.leaves(move(True, state, act)), strict=True):
                np.testing.assert_array_equal(x, y)

    def test_wrong_and_missing_orders_count(self):
        from coordlab.order_kitchen import FIELDS
        from coordlab.order_runner import summarize

        events = np.zeros((3, 4, len(FIELDS)), np.int8)
        events[:, :, FIELDS.index("dish")] = -1
        events[0, 2, FIELDS.index("correct")] = 1
        events[1, 1, FIELDS.index("wrong")] = 1
        events[1, 3, FIELDS.index("correct")] = 1
        events[2, :, FIELDS.index("recipe")] = 1
        result = summarize(events)
        self.assertAlmostEqual(result["first_correct"], 1/3)
        self.assertEqual(result["first_correct_0"], .5)
        self.assertEqual(result["first_correct_1"], 0.)
        self.assertAlmostEqual(result["no_delivery"], 1/3)
        self.assertAlmostEqual(result["return_unshaped"], 20/3)
