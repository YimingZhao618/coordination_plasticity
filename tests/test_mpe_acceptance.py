"""Deterministic array fixtures only. No MPE/JAX import or training."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from coordlab.mpe_metrics import analyze, auc, groups, matching_size, paired
from coordlab.mpe_probes import PEER, order_rows, peer_rows, peer_starts
from coordlab.mpe_protocol import jobs, marks, routes, schedule, folder, probe_marks
from coordlab.mpe_report import _summaries, report, records
from coordlab.storage import csv_file, dump


def specification():
    return dict(seed=1, common_map=300, targets=[1000, 1001, 1002, 1003], updates=9,
                eval_every=4, envs=4, episodes=3, anchor_updates=3, scratch_updates=11,
                peer_repeats=1, horizon=10)


def fixture():
    g = np.array([[-.7, 0.], [.7, 0.], [0., .7]])
    start = np.array([
        [[-.7, -.6], [.7, -.6], [0., .3]],
        [[-.6, -.5], [-.6, .3], [0., .3]],
        [[-.9, -.5], [-.9, .1], [-.5, .2]],
    ])
    pos = np.broadcast_to(g, (3, 10, 3, 2)).copy()
    pos[:, :3] = start[:, None]
    return dict(initial=start, agents=pos, goals=np.tile(g, (3, 1, 1)),
                obstacles=np.full((4, 2), 3.), radii=np.array([.1] * 4),
                done=np.tile(np.arange(10) == 9, (3, 1)), coverage=np.zeros((3, 10)),
                rewards=np.zeros((3, 10, 3)), initial_policy=np.full((3, 3, 5), .2))


def measure(x):
    d = x["agents"][:, :, :, None] - x["goals"][:, None, None]
    x["coverage"] = (np.linalg.norm(d, axis=-1) < .2).any(2).mean(-1)
    return analyze(x)


class ProtocolTests(unittest.TestCase):
    def test_sequence_has_common_alignment_and_eight_masks(self):
        for hist, length in [("S", 1), ("L", 20), ("R", 20)]:
            maps, n = schedule(hist, 20, 100, [1000, 1001])
            self.assertEqual(length, n)
            self.assertEqual(maps[n-1:], [300, 1000, 1001])
            self.assertEqual(len(set(maps[:n-1])), {"S": 0, "L": 19, "R": 1}[hist])
        self.assertEqual(routes(), ["frozen","A","B","C","AB","AC","BC","ABC"])
        self.assertEqual(routes(True)[-1], "ABC")

    def test_paired_acceptance_budget_and_pretraining(self):
        for history, count, steps in (("L", 29, 39845888), ("S", 10, 19922944)):
            spec = dict(specification(), history=history, anchor_updates=256, updates=512,
                        scratch_updates=512, envs=128, episodes=144)
            plan = list(jobs(spec))
            self.assertEqual(len(plan), count)
            self.assertEqual(sum(j.updates for j in plan) * 4096, steps)
            self.assertEqual([j.train_map for j in plan if j.is_pretraining],
                             (list(range(100, 119)) if history == "L" else []) + [300])
            self.assertEqual([j.name for j in plan if j.from_anchor],
                             ["old", "new_1000", "new_1001", "new_1002", "new_1003"])
            for job in plan:
                expected = set() if job.is_pretraining else {0, 256, 512}
                self.assertEqual(probe_marks(spec, job), expected)
                self.assertEqual(marks(spec, job)[-1], job.updates)
        for invalid in (dict(history="R"), dict(history="L", targets=[118]),
                        dict(history="L", common_map=100)):
            with self.assertRaises(ValueError):
                list(jobs(dict(specification(), **invalid)))

    def test_checkpoint_replays_only_unwritten_intervals(self):
        # Replace the entire learner with counters. No simulator, model or JAX runtime.
        from unittest.mock import patch
        from types import SimpleNamespace
        import sys
        from coordlab import mpe_acceptance as entry

        spec = dict(specification(), history="L", anchor_updates=9, log_every=16)
        job = next(jobs(spec))
        fake = SimpleNamespace(numpy=np, device_get=lambda x: x, tree=SimpleNamespace(
            structure=lambda x: len(x)))
        runner = SimpleNamespace(key=lambda *parts: 0)
        store = {}
        def write(path, data):
            store[path] = data
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

        def state(counter):
            return SimpleNamespace(weights=counter)
        interrupted = [True]
        def update(model, stream, *args):
            self.assertEqual(model.weights, stream)
            return state(stream + 1), stream + 1, None
        def measure_counter(weights, dest, probe):
            if weights == 8 and interrupted[0]:
                interrupted[0] = False
                raise InterruptedError("simulated break before commit")
            stats = dict(coverage=weights/10, full_time=0., duplicate_with_gap=0.)
            dump(dest / "summary.json", stats)
            return stats

        fake.tree.leaves = lambda x: ([x[0], np.asarray(x[1].weights), np.asarray(x[2])]
                                      if isinstance(x, tuple) else [np.asarray(x.weights)])
        engines = {job.train_map: SimpleNamespace(enter=state, start=lambda *_: 0, update=update)}
        evals = {job.train_map: SimpleNamespace(measure=measure_counter)}
        with TemporaryDirectory() as name, redirect_stdout(StringIO()), patch.dict(
                sys.modules, {"jax": fake, "jax.numpy": np, "coordlab.runner": runner}), patch.multiple(
                entry, hashes=lambda x: [x.weights], save_state=write, read_state=lambda p, t: store[p]):
            root = Path(name)
            def advance():
                progress = SimpleNamespace(done=0, skipped=0, print=lambda *_: None)
                entry._run_job(root, spec, job, engines, evals, 0, progress)
                return progress.done, progress.skipped
            with self.assertRaises(InterruptedError):
                advance()
            self.assertEqual(int(store[root / job.name / "resume.msgpack"][0]), 4)
            self.assertEqual(advance(), (5, 4))
            self.assertEqual(advance(), (0, 9))
            self.assertEqual(store[root / job.name / "weights.msgpack"], 9)
            rows = records(root / job.name / "curve.csv")
            self.assertEqual([int(r["update"]) for r in rows], [0, 4, 8, 9])

    def test_only_one_old_branch_and_unequal_endpoint_spacing(self):
        spec = specification()
        plan = list(jobs(spec))
        self.assertEqual(len(plan), 10)
        self.assertEqual(plan[1].test_maps, tuple(spec["targets"]))
        self.assertEqual(sum(job.from_anchor for job in plan), 5)
        self.assertEqual(marks(spec, plan[2]), [0, 4, 8, 9])
        self.assertEqual(marks(spec, plan[3]), [0, 4, 8, 9, 11])
        self.assertAlmostEqual(auc([0, 4, 8, 9], [0, .5, .5, 1]), 3.75 / 9)
        with self.assertRaises(ValueError):
            list(jobs(dict(spec, targets=[300])))
        with self.assertRaises(ValueError):
            auc([0, 3, 3], [0, 1, 1])

    def test_matching_no_double_credit_and_non_greedy(self):
        edges = np.array([[[1, 1, 0], [0, 0, 0], [0, 0, 1]],
                          [[1, 1, 0], [1, 0, 0], [0, 0, 1]]], dtype=bool)
        np.testing.assert_equal(matching_size(edges), [2, 3])
        x = fixture()
        x["goals"][0, 1] = [-.69, 0.]
        m = measure(x)
        self.assertGreater(m["coverage"][0], m["distinct_coverage"][0])
        self.assertEqual(m["full_time"][0], 0)
        self.assertFalse(m["stable_assignment"][0])
        self.assertEqual(m["first_full_capped"][0], 11)

    def test_early_done_is_not_accepted(self):
        x = fixture()
        x["done"][0, 3] = True
        with self.assertRaises(ValueError):
            measure(x)

    def test_paths_and_conflict_groups(self):
        a = measure(fixture())
        np.testing.assert_equal(a["nearest_count"], [3, 2, 1])
        np.testing.assert_equal(a["arrival_A"], [4, 4, 4])
        self.assertEqual(a["first_full_capped"][0], 4)
        self.assertAlmostEqual(a["full_time"][0], .7)
        self.assertEqual(a["longest_vacancy"][0], 3)
        self.assertAlmostEqual(a["efficiency_A"][0], .4 / .6)
        self.assertEqual(dict(groups(a))["shared"].sum(), 2)

    def test_same_changed_unresolved_are_exhaustive(self):
        a = measure(fixture())
        x = fixture()
        x["agents"][0, 1:3] = x["goals"][0]
        x["agents"][1, 3:] = x["goals"][1, [1, 0, 2]]
        x["agents"][2, 3:, 1] = x["goals"][2, 0]
        b = measure(x)
        r = paired(a, b, np.ones(3, bool))
        self.assertEqual((r["same_n"], r["changed_n"], r["lost_stable_n"]), (1, 1, 1))
        self.assertAlmostEqual(r["same_arrival_delta"], -2.)
        self.assertEqual(r["changed_rate"], .5)
        for k in ("coverage", "full_time"):
            self.assertAlmostEqual(sum(r[f"{v}_{k}_weighted"] for v in
                                       ("same", "changed", "unresolved")), r[k + "_delta"])

    def test_physical_goal_and_slot_are_different(self):
        m = measure(fixture())
        x = fixture()
        x["agents"][:, 3:] = x["goals"][:, None, [1, 2, 0]]
        rows = list(order_rows(m, measure(x), [1, 2, 0]))
        self.assertTrue(all(r["physical_same"] == 0 and r["slot_same"] == 1 for r in rows))

    def test_peer_changes_one_member_only(self):
        cases = peer_starts(12, 2, np.full((4, 2), .8), np.full(4, .08), 1)
        i = np.arange(6)
        f, b, target = cases["focal"], cases["peer"], cases["goal"]
        self.assertEqual(len(set(zip(f, b))), 6)
        d = {}
        for arm in PEER:
            np.testing.assert_equal(cases["far"][i, f], cases[arm][i, f])
            np.testing.assert_equal(cases["far"][i, cases["other"]], cases[arm][i, cases["other"]])
            dist = np.linalg.norm(cases[arm][i, b][:, None] - cases["goals"], axis=-1)
            self.assertTrue(((dist.argmin(1) == target) == (arm == "near")).all())
            d[arm] = np.linalg.norm(cases[arm] - cases["far"], axis=-1)
        np.testing.assert_allclose(d["near"], d["sham"], atol=1e-6)
        metrics = {}
        for arm in PEER:
            x = fixture()
            x["goals"] = cases["goals"]
            x["initial"] = cases[arm]
            for k in ("agents", "done", "rewards", "initial_policy"):
                x[k] = np.concatenate((x[k], x[k]))
            metrics[arm] = measure(x)
        for row in peer_rows(cases, metrics):
            if row["n"]:
                self.assertEqual(row["first_tv_excess"], 0)

    def test_report_compares_equal_budgets(self):
        a = measure(fixture())
        x = fixture()
        x["agents"][:, :3] = x["goals"][:, None]
        b = measure(x)
        spec = specification()
        old = dict.fromkeys([0, 4, 8, 9], a)
        curves = dict(old=old, new={**old, 9: b}, scratch={**old, 11: b})
        scores, contrasts, pairs = [], [], []
        _summaries(spec, 1000, curves, scores, contrasts, pairs)
        self.assertAlmostEqual(contrasts[0]["new_minus_old_coverage_end"], .3)
        self.assertAlmostEqual(contrasts[0]["new_minus_old_coverage_auc"], .15 / 9)
        self.assertAlmostEqual(contrasts[0]["new_minus_scratch_coverage_end"], .3)
        self.assertEqual(len([r for r in scores if r["stratum"] == "all"]), 4)
        self.assertTrue(any(r["n"] == 0 for r in contrasts))

    def test_offline_archive_and_report(self):
        # Precomputed arrays only. Check empty denominators survive CSV round trips.
        spec = dict(specification(), targets=[1000], history="L")
        m = measure(fixture())
        probe = dict(focal=np.arange(3), peer=np.array([1, 2, 0]),
                     far=fixture()["initial"], goals=fixture()["goals"], goal=np.array([1, 2, 0]))
        with TemporaryDirectory() as folder_name:
            root = Path(folder_name)
            dump(root / "inputs.json", spec)
            for job in jobs(spec):
                dump(root / job.name / "complete.json", {"updates": job.updates})
                for u in marks(spec, job):
                    loc = folder(root, job, job.test_maps[0], u)
                    dump(loc / "summary.json", dict(initial_sha256="abc", horizon=10,
                         coverage=.7, full_time=.7, duplicate_with_gap=0., mean_member_return=0.))
                    np.savez(loc / "stats.npz", **m)
                    if u in probe_marks(spec, job):
                        csv_file(loc / "permutations.csv", list(order_rows(m, m, [1,2,0])))
                        csv_file(loc / "peer_response.csv", list(peer_rows(probe, dict.fromkeys(PEER, m))))
            with redirect_stdout(StringIO()):
                report(root)
            out = root / "report"
            self.assertIn("1000", (out / "overview.md").read_text(encoding="utf-8"))
            self.assertEqual([int(r["layout"]) for r in records(out / "history.csv")],
                             [*range(100, 119), 300])
            self.assertEqual(records(out / "contrasts.csv")[0]["new_minus_old_coverage_auc"], "0.0")
            self.assertTrue(any(r["arm"] == "frozen" for r in records(out / "scores.csv")))
