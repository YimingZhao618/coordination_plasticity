
import unittest

from coordlab.v2_protocol import HISTORIES, ROUTES, V2Config

try:
    import jax
    import jax.numpy as j
    import numpy as np
except ImportError:
    jax = None

if jax is not None:
    from coordlab.v2_kitchen import CLEAN, LOAD, TRANSFER, V2Kitchen
    from coordlab.v2_runner import Evaluator, records, summarize


class V2ProtocolTest(unittest.TestCase):
    def test_histories_and_routes(self):
        self.assertEqual(len(HISTORIES["short"]), 1)
        self.assertEqual(HISTORIES["repeat"], ("alpha",) * 20)
        for h in ("blocked", "alternating"):
            self.assertEqual(HISTORIES[h].count("beta"), 10)
            self.assertEqual(HISTORIES[h][-4:], ("beta", "beta", "alpha", "alpha"))
        self.assertEqual(ROUTES["AB"], (True, True, False))
        self.assertEqual(V2Config().budget(("short",), (0,))["updates"], 2304)


@unittest.skipIf(jax is None, "requires JAX")
class V2KitchenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = V2Kitchen()
        cls.key = jax.random.PRNGKey(12)
        cls.alpha = j.array([8, 2])
        cls.beta = j.array([2, 8])
        cls.evaluator = Evaluator(V2Config(), cls.env)

    def test_private_observations_and_simultaneous_first_step(self):
        env = self.env
        start = env.standard(self.alpha, self.key, j.array([0, 1]))
        flipped_b = start._replace(ready=j.array([0, 0]))
        x = np.asarray(env.obs(self.alpha, start))
        self.assertEqual(x.shape, (3, env.obs_size))
        np.testing.assert_array_equal(x, np.asarray(env.obs(self.beta, start)))
        np.testing.assert_array_equal(x[[0, 2]], np.asarray(env.obs(self.alpha, flipped_b))[[0, 2]])
        self.assertFalse(np.array_equal(x[1], np.asarray(env.obs(self.alpha, flipped_b))[1]))
        self.assertFalse(np.asarray(env.forced_wait(start)).any())
        nxt = env.step(self.alpha, start, j.array([0, 1, 4]))[0]
        np.testing.assert_array_equal(np.asarray(nxt.row[:2]), [3, 5])

    def test_conflict_handoff_timing_and_standard_count(self):
        for board, regime, lead, expected in (
            (self.alpha, "alpha", 4, 13), (self.beta, "beta", 4, 19),
            (self.alpha, "alpha", 5, 19), (self.beta, "beta", 5, 13),
        ):
            served, trace = map(np.asarray, self.evaluator.script_rollout(
                board, self.key, lead, True
            ))
            rows = list(records(trace, True))
            self.assertEqual(len(rows), 100)
            self.assertTrue(all(r["loaded"] for r in rows))
            self.assertTrue(all(r["age"] == expected for r in rows[25:50]))
            summary, _ = summarize(served, trace, True, regime, 2)
            self.assertEqual(summary["conflicts"], 50)

    def test_locked_mismatch_waits_six_steps(self):
        env = self.env
        start = env.standard(self.alpha, self.key, j.array([0, 1]))
        action = j.array([0, 1, 4])
        for _ in range(3):
            start = env.step(self.alpha, start, action)[0]
        self.assertEqual(int(start.phase), TRANSFER)
        np.testing.assert_array_equal(start.lock, [6, 6])
        for _ in range(6):
            start = env.step(self.alpha, start, j.array([1, 0, 4]))[0]
            np.testing.assert_array_equal(start.row[:2], [1, 7])
        start = env.step(self.alpha, start, j.array([1, 0, 4]))[0]
        np.testing.assert_array_equal(start.row[:2], [2, 6])

    def test_pickup_completes_after_exact_delay(self):
        env = self.env
        state = env.standard(self.beta, self.key, j.array([0, 1]))
        for _ in range(3):
            state = env.step(self.beta, state, j.array([1, 1, 4]))[0]
        state = env.step(self.beta, state, j.array([2, 3, 4]))[0]
        state = env.step(self.beta, state, j.array([5, 5, 4]))[0]
        self.assertEqual(int(state.phase), CLEAN)
        self.assertEqual(int(state.clean_left), 2)
        state = env.step(self.beta, state, j.array([4, 4, 4]))[0]
        self.assertEqual(int(state.holding[1]), 0)
        state = env.step(self.beta, state, j.array([4, 4, 4]))[0]
        self.assertEqual(int(state.holding[1]), 1)
        self.assertEqual(int(state.phase), LOAD)
