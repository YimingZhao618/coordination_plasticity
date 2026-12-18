
"""The seven-experiment protocol with a shared 20-stage training history."""

import itertools
import os
import platform
from dataclasses import asdict

import jax
import jax.numpy as j
import numpy as np

from .history_kitchen import HistoryKitchen
from .history_layouts import history_layouts, schedule
from .ippo import Engine
from .metrics import interactions
from .personal_kitchen import PersonalKitchen
from .runner import Progress, advance, key
from .storage import csv_file, dump, fingerprint, hashes, load, read_state, save_state
from .v2_kitchen import V2Kitchen
from .v2_protocol import ARENAS, ROUTES, kitchen_board
from .v2_runner import Evaluator, adapt, measure

SCRIPT_ROUTES = {
    "I-A": (True, False, False),
    "I-B": (False, True, False),
    "I-C": (False, False, True),
    "AB-script-C": (True, True, False),
}
SETUPS = {
    "main": ("main", "alpha", "beta"),
    "pot_up": ("pot_up", "alpha", "beta"),
    "pot_down_swap": ("pot_down_swap", "alpha", "beta"),
    "reverse": ("main", "beta", "alpha"),
}


def budget(c, groups, seeds, setups, real_helpers):
    histories = sum(1 + len(schedule(0, group)) for group in groups)
    extra = len(groups) * (2 * len(setups) - 1)  # weak main + two conditions per extra setup
    branches = len(groups) * (len(setups) * (6 + 2 * len(SCRIPT_ROUTES)) +
                              (12 * len(setups) if real_helpers else 0)) + len(setups)
    updates = (histories + extra) * c.history_updates + branches * c.marks[-1]
    updates += len(groups) * len(setups) * 6 * c.skill_marks[-1]
    return dict(seeds=list(seeds), groups=list(groups), setups=list(setups),
                updates=updates * len(seeds), joint_steps=updates * len(seeds) * c.envs * c.rollout)


class HistoryEvaluation:
    def __init__(self, c, env):
        self.c = c
        self.env = env
        self.evaluate = jax.jit(self._evaluate, static_argnames=("scripted",))

    def _evaluate(self, board, rng, weights, active, scripted):
        from .ippo import actors

        env = self.env
        c = self.c
        reset_key, action_key = jax.random.split(rng)
        states = jax.vmap(env.reset, (None, 0))(board, jax.random.split(reset_key, c.episodes))

        def tick(s, k):
            if scripted:
                action = jax.vmap(env.script, (None, 0, None))(board, s, active)
            else:
                obs = jax.vmap(env.obs, (None, 0))(board, s)
                logits, _, _ = actors(weights, obs)
                action = jax.random.categorical(k, logits)
            ns, served, _, _ = jax.vmap(env.step, (None, 0, 0))(board, s, action)
            return ns, served

        _, deliveries = jax.lax.scan(tick, states, jax.random.split(action_key, c.horizon))
        return deliveries.sum(0)

    def measure(self, weights, board, seed, name, path, active=(True, True, True), scripted=False):
        # Map-specific paired seeds stay fixed across history and evaluation time.
        ids = list(history_layouts())
        data = np.asarray(self.evaluate(board, key(seed, 61, ids.index(name)), weights,
                                        j.array(active), scripted))
        counts = data.sum(-1)
        result = dict(soups=float(counts.mean()),
                      orders_met_rate=float((counts >= self.c.orders).mean()),
                      deliveries_by_member=data.mean(0).tolist(), episode_soups=counts.tolist())
        dump(path, result)
        return result


def audit_history(c, root):
    env = HistoryKitchen(c.horizon)
    evaluator = HistoryEvaluation(c, env)
    reports = []
    for spec in history_layouts().values():
        board = env.board(spec)
        cases = {"all": (True, True, True)}
        if spec.family in ("single", "relay"):
            cases.update({f"without_{i}": tuple(k != i for k in range(3)) for i in range(3)})
        elif spec.family == "independent":
            cases.update({f"only_{i}": tuple(k == i for k in range(3)) for i in range(3)})
        for label, active in cases.items():
            stats = evaluator.measure(None, board, 41, spec.name,
                                      root / "history_audit" / spec.name / f"{label}.json",
                                      active, scripted=True)
            expected_success = not label.startswith("without")
            if (stats["soups"] > 0) != expected_success:
                raise RuntimeError(f"History map failed its scripted check: {spec.name}, {label}")
            reports.append(dict(map=spec.name, case=label, soups=stats["soups"]))
        print(f"[history check] {spec.name} passed", flush=True)
    csv_file(root / "history_audit" / "summary.csv", reports)


def fresh_stage(engine, board, entry, rng, path, progress, label):
    """Reset the environment stream at a stage boundary and carry learner state."""
    updates = engine.c.history_updates
    stream = engine.start(board, rng)
    ckpt = path / "state.msgpack"
    origin = hashes(entry)
    if ckpt.exists():
        if load(path / "boundary.json")["incoming"] != origin:
            raise RuntimeError(f"History checkpoint belongs to a different predecessor: {path}")
        result, _ = read_state(ckpt, (entry, stream))
        progress.skipped += updates
        return result
    result, stream = advance(engine, board, entry, stream, 0, updates, updates,
                             "J", progress, label, path / "log")
    dump(path / "boundary.json", dict(incoming=origin, outgoing=hashes(result)))
    save_state(ckpt, (result, stream))
    return result


class PersonalEvaluation:
    def __init__(self, env, c):
        self.env, self.c = env, c
        self.run = jax.jit(self._run)

    def _run(self, board, rng, weights):
        from .ippo import actors

        n = self.c.skill_episodes
        env = self.env
        k1, k2 = jax.random.split(rng)
        state = jax.vmap(env.start_case, (None, 0, 0))(
            board, jax.random.split(k1, n), j.repeat(j.arange(2), n // 2),
        )

        def tick(batch, k):
            logits, _, _ = actors(weights, jax.vmap(env.obs, (None, 0))(board, batch))
            actions = jax.random.categorical(k, logits)
            return jax.vmap(env.step, (None, 0, 0))(board, batch, actions)[0], None

        final, _ = jax.lax.scan(tick, state, jax.random.split(k2, 32))
        return final.success, final.wrong, final.base.time

    def measure(self, board, rng, weights, path):
        hit, wrong, elapsed = map(np.asarray, self.run(board, rng, weights))
        stats = dict(rate=float(hit.mean()), wrong_rate=float(wrong.mean()),
                     time_if_success=float(elapsed[hit].mean()) if hit.any() else None,
                     success=hit.tolist(), steps=elapsed.tolist())
        dump(path, stats)
        return stats


def personal_tests(engine, evaluation, entry, c, seed, path, progress, layout):
    for i, who in enumerate("ABC"):
        evaluation.measure(j.array([i, 2, *ARENAS[layout]]), key(seed, 62, i), entry.weights,
                           path / who / "basic.json")
        for variant in (0, 1):
            board = j.array([i, variant, *ARENAS[layout]])
            parent = path / who / str(variant)
            model = engine.enter(entry)
            stream = engine.start(board, key(seed, 63, i, variant))
            original = hashes(model)
            mask = j.arange(3) == i
            last = 0
            for mark in c.skill_marks:
                ckpt = parent / f"u{mark:05}" / "state.msgpack"
                if ckpt.exists():
                    model, stream = read_state(ckpt, (model, stream))
                    progress.skipped += mark - last
                else:
                    model, stream = advance(
                        engine, board, model, stream, last, mark, c.skill_marks[-1],
                        "J", progress, f"seed {seed} skill {who}/{variant}",
                        parent / "log", update_mask=mask,
                    )
                    evaluation.measure(board, key(seed, 64, i, variant), model.weights,
                                       ckpt.parent / "test.json")
                    save_state(ckpt, (model, stream))
                if any(a != b for k, (a, b) in enumerate(zip(original, hashes(model))) if k != i):
                    raise RuntimeError("A frozen member changed in a personal probe")
                last = mark


def get_branch(engine, entry, seed, root, n, regime, linked=False, layout="main"):
    template = (entry, engine.start(kitchen_board(regime, linked, layout), key(seed, 3)))
    return read_state(root / f"u{n:05}" / "state.msgpack", template)[0]


def combine(models):
    return jax.tree.map(lambda *parts: j.stack([part[i] for i, part in enumerate(parts)]),
                        *[m.weights for m in models])


def recombine(engine, evaluator, entry, seed, path, target, linked, layout):
    for n in engine.c.marks:
        frames = [get_branch(engine, entry, seed, path / f"I-{a}", n, target, linked, layout)
                  for a in "ABC"]
        if n == 0 and any(hashes(frame) != hashes(entry) for frame in frames):
            raise RuntimeError("The three solo branches did not start from the same learner")
        weights = combine(frames)
        result = measure(evaluator, weights, target, key(seed, 4),
                         path / "F" / f"u{n:05}" / target, False,
                         board=kitchen_board(target, linked, layout))
        if n == 0:
            original = load(path / "ABC" / "u00000" / target / "summary.json")
            if (result["soups"], result["orders_met_rate"]) != (
                    original["soups"], original["orders_met_rate"]):
                raise RuntimeError("Recombined initial network differs from initial joint policy")


def synergy(engine, evaluator, entry, seed, path, regime, linked, layout):
    marks = engine.c.marks
    middle = marks[len(marks)//2]
    for lo, hi in dict.fromkeys(((0, middle), (middle, marks[-1]))):
        if hi <= lo:
            continue
        old, new = (get_branch(engine, entry, seed, path / "ABC", n, regime, linked, layout)
                    for n in (lo, hi))
        values = {}
        for swap in itertools.product((0, 1), repeat=3):
            label = "".join(a for a, chosen in zip("ABC", swap) if chosen) or "none"
            weights = combine([new if x else old for x in swap])
            data = measure(evaluator, weights, regime, key(seed, 4),
                           path / "synergy" / f"{lo}_{hi}" / label, False,
                           board=kitchen_board(regime, linked, layout))
            values[label] = data["soups"]
        dump(path / "synergy" / f"{lo}_{hi}" / "summary.json",
             dict(scores=values, **interactions(values)))


def load_donors(c, engine, root, layout, regime, linked):
    out = []
    board = kitchen_board(regime, linked, layout)
    setup = f"{layout}_{regime}_{int(linked)}"
    for seed in c.calibration_seeds[:2]:
        parent = root / "calibration" / setup / f"seed{seed}" / "ABC"
        folder = parent / f"u{c.marks[-1]:05}"
        if not (folder / "state.msgpack").exists():
            raise ValueError(f"Missing frozen calibration teammate: {folder}")
        score = load(folder / regime / "summary.json")
        if score["orders_met_rate"] < 0.5:
            raise ValueError(f"Calibration team below the planned target: {folder}")
        start = engine.initialize(key(seed, 0))
        model, _ = read_state(folder / "state.msgpack", (start, engine.start(board, key(seed, 3))))
        out.append((seed, model.weights))
    return out


def calibrate(c, root, setups):
    engine = Engine(c, V2Kitchen())
    evaluation = Evaluator(c, engine.env)
    progress = Progress(len(setups) * 2 * len(c.calibration_seeds[:2]) * c.marks[-1], c)
    for cfg in setups:
        layout, _, regime = SETUPS[cfg]
        for linked in (False, True):
            name = f"{layout}_{regime}_{int(linked)}"
            for seed in c.calibration_seeds[:2]:
                initial = engine.initialize(key(seed, 0))
                adapt(engine, evaluation, engine.enter(initial), seed,
                      root / "calibration" / name / f"seed{seed}" / "ABC",
                      "ABC", progress, regime=regime, linked=linked, layout=layout,
                      previous=regime, standard=False)


def fit(c, root, seeds, groups, setups, real_helpers=False):
    root.mkdir(parents=True, exist_ok=True)
    dump(root / "config.json", asdict(c))
    hist_env = HistoryKitchen(c.horizon)
    history_engine = Engine(c, hist_env)
    history_eval = HistoryEvaluation(c, hist_env)
    layouts = history_layouts()
    dump(root / 'history_layouts.json', {name: asdict(spec) for name, spec in layouts.items()})
    boards = {name: hist_env.board(spec) for name, spec in layouts.items()}
    team_engine = Engine(c, V2Kitchen())
    evaluation = Evaluator(c, team_engine.env)
    skill_engine = Engine(c, PersonalKitchen())
    skill_eval = PersonalEvaluation(skill_engine.env, c)
    progress = Progress(budget(c, groups, seeds, setups, real_helpers)["updates"], c)
    for seed in seeds:
        folder = root / "multi" / f"seed{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        lock = folder / ".running"
        with lock.open("x", encoding="utf-8") as f:
            f.write(f"host={platform.node()} pid={os.getpid()}\n")
        try:
            initial = team_engine.initialize(key(seed, 0))
            for label in setups:
                layout, previous, target = SETUPS[label]
                adapt(team_engine, evaluation, team_engine.enter(initial), seed,
                      folder / "scratch" / label, "ABC", progress,
                      regime=target, layout=layout, previous=target, standard=False)
            for group in groups:
                location = folder / group
                stages = schedule(seed, group)
                dump(location / "manifest.json", dict(
                    seed=seed, history=group, kitchens=(*stages, "H20"),
                    fingerprint=fingerprint(c), initial_hashes=hashes(initial),
                ))
                model = initial
                trained_scores = {}
                for i, name in enumerate(stages, 20 - len(stages)):
                    stage = location / "history" / f"H{i:02}_{name}"
                    board = boards[name]
                    if not (stage / "before.json").exists():
                        history_eval.measure(model.weights, board, seed, name, stage / "before.json")
                    model = fresh_stage(history_engine, board, model, key(seed, 65, i),
                                        stage, progress, f"seed {seed} {group} H{i:02} {name}")
                    if not (stage / "after.json").exists():
                        history_eval.measure(model.weights, board, seed, name, stage / "after.json")
                    trained_scores.setdefault(name, []).append(load(stage / "after.json"))
                origin = hashes(model)
                for cfg in setups:
                    layout, previous, target = SETUPS[cfg]
                    for linked in (False, True):
                        path = location / cfg / ("weak" if linked else "strong")
                        board = kitchen_board(previous, linked, layout)
                        if not (path / "H20" / "before" / "summary.json").exists():
                            measure(evaluation, model.weights, previous, key(seed, 2),
                                    path / "H20" / "before", False, board=board)
                        learned = fresh_stage(team_engine, board, model, key(seed, 65, 20),
                                              path / "H20", progress, f"seed {seed} {group} {cfg} H20")
                        if load(path / "H20" / "boundary.json")["incoming"] != origin:
                            raise RuntimeError("H20 did not preserve its pre-H20 learner")
                        measure(evaluation, learned.weights, previous, key(seed, 2),
                                path / "H20" / "after", False, board=board)
                        entry = team_engine.enter(learned)
                        for route in (("frozen", "ABC") if linked else ROUTES):
                            adapt(team_engine, evaluation, entry, seed, path / route, route,
                                  progress, regime=target, linked=linked, layout=layout,
                                  previous=previous)
                        for route, mask in SCRIPT_ROUTES.items():
                            adapt(team_engine, evaluation, entry, seed, path / route, route,
                                  progress, regime=target, linked=linked, layout=layout,
                                  previous=previous, active=mask,
                                  helper=j.int32(3 if linked else (5 if target == "beta" else 4)),
                                  standard=False)
                        recombine(team_engine, evaluation, entry, seed, path, target, linked, layout)
                        synergy(team_engine, evaluation, entry, seed, path, target, linked, layout)
                        if real_helpers:
                            for donor_seed, weights in load_donors(c, team_engine, root, layout,
                                                                  target, linked):
                                for route in ("I-A", "I-B", "I-C"):
                                    adapt(team_engine, evaluation, entry, seed,
                                          path / f"donor_{donor_seed}" / route, route, progress,
                                          regime=target, linked=linked, layout=layout,
                                          active=SCRIPT_ROUTES[route], donor=weights,
                                          previous=previous, standard=False)
                        if not linked:
                            for mark in c.marks:
                                frame = get_branch(team_engine, entry, seed, path / "ABC",
                                                   mark, target, False, layout)
                                measure(evaluation, frame.weights, target, key(seed, 4),
                                        path / "release_same_counter" / f"u{mark:05}", True,
                                        board=kitchen_board(target, True, layout))
                            adapt(team_engine, evaluation, entry, seed, path / "stay", "ABC",
                                  progress, regime=previous, layout=layout,
                                  previous=previous, standard=False)
                            personal_tests(skill_engine, skill_eval, entry, c, seed,
                                           path / "personal", progress, layout)
                            final = get_branch(team_engine, entry, seed, path / "ABC",
                                               c.marks[-1], target, False, layout)
                            revisits = []
                            for name, scores in trained_scores.items():
                                before = history_eval.measure(learned.weights, boards[name], seed,
                                                              name, path / "revisit" / name / "H20.json")
                                after = history_eval.measure(final.weights, boards[name], seed,
                                                             name, path / "revisit" / name / "final.json")
                                revisits.append(dict(map=name, first=scores[0]["soups"],
                                                     last=scores[-1]["soups"],
                                                     after_H20=before["soups"], after_target=after["soups"],
                                                     prior_drop=scores[-1]["soups"] - before["soups"],
                                                     added_drop=before["soups"] - after["soups"]))
                            if revisits:
                                csv_file(path / "revisit.csv", revisits)
                        dump(path / "complete.json", dict(seed=seed, group=group, setup=cfg))
        finally:
            lock.unlink()
    progress.print("finished suite")
