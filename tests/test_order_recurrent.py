"""Specific regression checks for the paper-style recurrent order trainer."""

from dataclasses import replace
import unittest

try:
    import jax
    import jax.numpy as j
    import numpy as np
except ImportError:
    jax = None


@unittest.skipIf(jax is None, "requires JAX")
class RecurrentOrderTests(unittest.TestCase):
    def test_recurrent_observation_and_individual_shaping(self):
        from coordlab.order_kitchen import OrderKitchen, RECIPES
        for n in (2, 3):
            env = OrderKitchen(n, recurrent=True)
            state = env.reset(False, jax.random.PRNGKey(0))
            original = env.obs(False, state)
            flipped = env.obs(True, state)
            self.assertEqual(original.shape, (n, 5, 5, 39))
            np.testing.assert_array_equal(original[1:], flipped[1:])
            self.assertFalse(np.array_equal(original[0], flipped[0]))
            # Force a single correct ingredient deposit to check its credit.
            # B stands to the right of the pot in the two-player map and left
            # of the pot in the three-player map, facing it.
            s = state.kitchen
            positions = s.agents.pos.replace(
                x=s.agents.pos.x.at[1].set(5 if n == 2 else 3),
                y=s.agents.pos.y.at[1].set(env.pot[0]))
            agents = s.agents.replace(
                pos=positions, dir=s.agents.dir.at[1].set(3 if n == 2 else 2),
                inventory=s.agents.inventory.at[1].set(4))
            state = state._replace(kitchen=s.replace(agents=agents, recipe=j.int32(RECIPES[0])))
            _, ds, bonus, _ = env.step(False, state, j.full(n, 4).at[1].set(5))
            np.testing.assert_array_equal(ds, 0)
            np.testing.assert_array_equal(bonus, [0, 3] if n == 2 else [0, 3, 0])

    def test_memory_reset_and_learning_rate(self):
        from coordlab.order_recurrent import RecurrentConfig, RecurrentEngine, learning_rate
        from coordlab.order_kitchen import OrderKitchen
        c = RecurrentConfig.load("configs/orders_rnn_smoke.json")
        e = RecurrentEngine(c, OrderKitchen(2, recurrent=True), shared=True)
        w = e.initialize(jax.random.PRNGKey(0)).weights
        obs = j.zeros((1, 2, 5, 5, 39))
        h0 = j.zeros((1, 2, c.hidden))
        h1 = j.ones_like(h0)
        a = e.infer(w, h0, obs, j.array([True]))
        b = e.infer(w, h1, obs, j.array([True]))
        for first, second in zip(a, b):
            np.testing.assert_array_equal(first, second)
        retained = e.infer(w, h1, obs, j.array([False]))
        self.assertFalse(np.array_equal(a[0], retained[0]))
        c = replace(c, lr=.00025)
        self.assertAlmostEqual(float(learning_rate(c, 0, 100)), 0.)
        self.assertAlmostEqual(float(learning_rate(c, 5, 100)), c.lr)
        self.assertAlmostEqual(float(learning_rate(c, 100, 100)), 0.)

    def test_native_history_shape_matches(self):
        from coordlab.order_history import RecurrentHistory
        from coordlab.history_layouts import history_layouts
        env = RecurrentHistory(400)
        for spec in history_layouts().values():
            board = env.board(spec)
            s = env.reset(board, jax.random.PRNGKey(0))
            self.assertEqual(env.obs(board, s).shape, (3, 5, 5, 39))

