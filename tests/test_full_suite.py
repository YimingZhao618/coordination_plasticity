
import unittest

from coordlab.history_layouts import FAMILIES, history_layouts, schedule
from coordlab.v2_protocol import V2Config

try:
    import jax
    import jax.numpy as j
    import numpy as np
except ImportError:
    jax = None

if jax is not None:
    from coordlab.history_kitchen import HistoryKitchen
    from coordlab.ippo import Engine, actors
    from coordlab.personal_kitchen import PersonalKitchen
    from coordlab.storage import hashes
    from coordlab.v2_kitchen import V2Kitchen
    from coordlab.v2_protocol import kitchen_board


class HistoryScheduleTest(unittest.TestCase):
    def test_maps_and_paired_histories(self):
        maps = history_layouts()
        self.assertEqual(len(maps), 19)
        self.assertEqual([sum(m.family == f for m in maps.values()) for f in FAMILIES],
                         [5, 5, 5, 4])
        for seed in range(100, 120):
            plan = schedule(seed, "L")
            blocks = schedule(seed, "L_blocked")
            self.assertEqual(set(plan), set(maps))
            self.assertEqual(plan[-4:], blocks[-4:])
            self.assertEqual(plan[-4:], schedule(seed, "M"))
            self.assertEqual(schedule(seed, "R"), (plan[-1],) * 19)
            self.assertEqual(maps[plan[-1]].family, FAMILIES[seed % 4])


@unittest.skipIf(jax is None, "requires JAX")
class FullSuiteTest(unittest.TestCase):
    def test_shared_network_survives_update_and_switch(self):
        c = V2Config.load("configs/full_smoke.json")
        hist = HistoryKitchen(c.horizon)
        a, b = Engine(c, hist), Engine(c, V2Kitchen())
        board = hist.board(history_layouts()["shared_2"])
        v2 = kitchen_board("alpha")
        rng = jax.random.PRNGKey(222)
        start = b.initialize(rng)
        state = a.start(board, rng)
        model, _, _ = a.update(start, state, board, j.ones(3, bool), j.float32(0.0))
        self.assertNotEqual(hashes(start), hashes(model))
        copy = hashes(model)
        new_state = b.start(v2, rng)
        logits, _, _ = actors(model.weights, b.view(v2, new_state.state))
        self.assertEqual(logits.shape, (c.envs, 3, 6))
        self.assertEqual(copy, hashes(model))

    def test_linked_counter_uses_actual_ends(self):
        e = V2Kitchen()
        strong, weak = kitchen_board("alpha"), kitchen_board("alpha", True)
        r = jax.random.PRNGKey(0)
        start = e.standard(strong, r, j.array([0, 1]))._replace(
            row=j.array([1, 7, 4]), direction=j.array([2, 3, 3])
        )
        s, *_ = e.step(strong, start, j.array([5, 5, 4]))
        w, *_ = e.step(weak, start, j.array([5, 5, 4]))
        self.assertEqual(int(s.pickup_side), -1)
        self.assertEqual(int(w.first_drop), 0)
        self.assertEqual(int(w.pickup_side), 1)
        self.assertEqual(int(w.holding[1]), 1)
        self.assertEqual(int(w.cleaning), 0)

    def test_personal_probe_separates_wrong_from_success(self):
        env = PersonalKitchen()
        rng = jax.random.PRNGKey(0)
        board = j.array([0, 0])
        state = env.start_case(board, rng, j.int32(0))
        self.assertEqual(env.obs(board, state).shape[-1], env.obs_size)
        s = state._replace(base=state.base._replace(row=j.array([1, 4, 4])))
        w = env.step(board, s, j.array([5, 4, 4]))[0]
        self.assertTrue(bool(w.ended))
        self.assertTrue(bool(w.wrong))
        s = state._replace(base=state.base._replace(row=j.array([7, 4, 4])))
        v = env.step(board, s, j.array([5, 4, 4]))[0]
        self.assertTrue(bool(v.success))
        self.assertFalse(bool(v.wrong))
