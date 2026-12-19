"""Checks for the standalone kitchen pilot and process rewards."""
import unittest
from dataclasses import replace

from coordlab.v2_protocol import V2Config

try:
    import jax
    import jax.numpy as j
    import numpy as np
except ImportError:
    jax = None

if jax is not None:
    from coordlab.runner import key, schedule_scales
    from coordlab.v2_kitchen import V2Kitchen, EAST, WEST, INTERACT, WAIT, LOAD, TRACE_FIELDS
    from coordlab.v2_runner import Evaluator, summarize


class PilotTest(unittest.TestCase):
    def test_pilot_is_one_stage(self):
        c = V2Config.load("configs/v2_pilot.json")
        plan = c.budget(("short",), (0,), pilot_only=True)
        self.assertEqual(c.reward_mode, "meal")
        self.assertEqual(V2Config().reward_mode, "meal")
        self.assertEqual(plan["joint_steps"], 9994240)
        self.assertEqual(plan["learning_branches"], 0)
        self.assertEqual(plan["eval_steps_per_seed"][1], 524288)
        self.assertEqual(plan["eval_steps_per_seed"][-1], plan["joint_steps"])
        with self.assertRaises(ValueError):
            c.budget(("repeat",), (0,), pilot_only=True)


@unittest.skipIf(jax is None, "requires JAX")
class ProcessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = V2Config.load("configs/v2_pilot.json")
        cls.env = V2Kitchen()
        cls.board = cls.c.board("alpha")
        cls.rng = key(41)

    def test_anneal_on_task_steps(self):
        self.assertEqual(schedule_scales(self.c, 1, 610), (1., 1.))
        self.assertGreater(schedule_scales(self.c, 306, 610)[0], 0.)
        self.assertEqual(schedule_scales(self.c, 307, 610)[0], 0.)
        self.assertAlmostEqual(float(schedule_scales(self.c, 610, 610)[1]), 1/610)
        self.assertEqual(schedule_scales(replace(self.c, shaping=0), 1, 610)[0], 0.)

    def test_dispenser_visible_only_to_a(self):
        start = self.env.reset(self.board, self.rng)
        views = [np.asarray(self.env.obs(self.board, start._replace(source=j.int32(side))))
                 for side in (0, 1)]
        np.testing.assert_array_equal(views[0][1:], views[1][1:])
        self.assertFalse(np.array_equal(views[0][0], views[1][0]))

    def test_plate_requires_food_and_counts_same_step_load(self):
        for regime in ("alpha", "beta"):
            board = self.c.board(regime)
            empty = self.env.reset(board, self.rng)._replace(
                row=j.array([4, 4, 1]), direction=j.array([EAST, EAST, EAST]))
            for onions, cooking in ((0, 0), (1, 0), (2, 0), (3, 10), (3, 0)):
                state = empty._replace(onions=j.int32(onions), cooking=j.int32(cooking))
                actions = j.array([WAIT, WAIT, INTERACT])
                after, _, reward, events = self.env.step(board, state, actions)
                self.assertEqual(int(events[TRACE_FIELDS.index("plate_taken")]), 1)
                self.assertEqual(int(events[TRACE_FIELDS.index("useful_plate")]), int(onions > 0))
                self.assertEqual(float(reward), 3. if onions else 0.)
                self.assertEqual(float(self.env.step(board, after, actions)[2]), 0.)
            first = empty._replace(phase=j.int32(LOAD), holding=j.array([0, 1, 0]))
            _, _, reward, _ = self.env.step(board, first, j.array([WAIT, INTERACT, INTERACT]))
            self.assertEqual(float(reward), 6.)

    def test_no_bonus_for_repeating_placement_or_waiting(self):
        board = replace(self.c, reward_mode="progress").board("alpha")
        s = self.env.standard(self.board, self.rng, j.array([0, 1]))._replace(
            row=j.array([1, 1, 4]), direction=j.array([EAST, WEST, WEST]))
        for action, expected in (
            ((INTERACT, WAIT, WAIT), 1), ((INTERACT, WAIT, WAIT), 0),
            ((INTERACT, WAIT, WAIT), 0), ((WAIT, INTERACT, WAIT), 1),
            ((WAIT, WAIT, WAIT), 0), ((WAIT, WAIT, WAIT), 0),
        ):
            s, ds, bonus, _ = self.env.step(board, s, j.array(action))
            self.assertEqual(int(ds.sum()), 0)
            self.assertEqual(float(bonus), expected)

    def test_reward_switch_preserves_transitions_and_scoring(self):
        def rollout(board):
            def tick(s, _):
                ns, ds, bonus, ev = self.env.step(board, s, self.env.script(s, 0, board))
                return ns, (ds.sum(), bonus, ev)
            return jax.lax.scan(tick, self.env.reset(board, self.rng), None, length=400)[1]

        replay = jax.jit(rollout)
        ds, bonuses, events = map(np.asarray, replay(self.board))
        basic = replace(self.c, progress_rewards=False)
        progress = replace(self.c, progress_rewards=True)
        ds0, bonuses0, events0 = map(np.asarray, replay(basic.board("alpha")))
        ds1, bonuses1, events1 = map(np.asarray, replay(progress.board("alpha")))
        np.testing.assert_array_equal(events, events1)
        np.testing.assert_array_equal(ds, ds1)
        np.testing.assert_array_equal(events, events0)
        np.testing.assert_array_equal(ds, ds0)
        self.assertGreater(ds.sum(), 0)
        counts = dict(zip(self.env.event_names, events[:, self.env.event_indices].sum(0)))
        self.assertEqual(bonuses0.sum(), 3*counts["loaded"] + 5*counts["scooped"])
        expected = sum(events[:, TRACE_FIELDS.index(name)] * weight for name, weight in
                       (("loaded", 3), ("useful_plate", 3), ("scooped", 5)))
        np.testing.assert_array_equal(bonuses, expected)
        self.assertEqual((bonuses1-bonuses0).sum(), sum(counts[k] for k in
                         ("onion_taken", "started", "first_placed", "accepted", "plate_taken")))
        stats, _ = summarize(ds[None, :], events[None, :, :], False, "alpha", 2)
        self.assertEqual(stats["return_unshaped"], 20*ds.sum())
        self.assertEqual(stats["loaded"], counts["loaded"])

    def test_counter_tradeoff_and_fixed_strategy(self):
        ev = Evaluator(self.c, self.env)
        for regime, prefer, other in (("alpha", 4, 5), ("beta", 5, 4)):
            board = self.c.board(regime)
            def evaluate(script, standard):
                result = ev.script_rollout(board, self.rng, script, standard)
                return summarize(*map(np.asarray, result), standard, regime, 2)[0]

            good = evaluate(prefer, True)
            slow = evaluate(other, True)
            self.assertEqual(good["conflicts"], 50)
            self.assertEqual(good["conflict_fast_rate"], 1)
            self.assertEqual(slow["conflict_fast_rate"], 0)
            self.assertEqual(slow["loaded"], 100)
            ref = evaluate(prefer, False)
            fixed = evaluate(0, False)
            self.assertGreater(ref["soups"], fixed["soups"])
            self.assertGreater(fixed["soups"], 0)
            self.assertGreater(ref["soups"], evaluate(other, False)["soups"])
