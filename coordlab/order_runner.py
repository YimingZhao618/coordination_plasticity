"""Two/three-cook validation, same-team switches, and optional historical warm-up."""

from contextlib import ExitStack
from dataclasses import asdict
import sys

import jax
import jax.numpy as j
import numpy as np

from .ippo import Engine, actors
from .order_kitchen import FIELDS, OrderKitchen
from .runner import Progress, advance, key
from .storage import csv_file, dump, hashes, load, put, read_state, save_state
from .v2_protocol import ROUTES


def evaluate(env, c, recurrent_engine=None):
    @jax.jit
    def rollout(weights, board, rng):
        reset_key, policy_key = jax.random.split(rng)
        states = jax.vmap(env.reset, (None, 0))(board, jax.random.split(reset_key, c.episodes))

        def tick(carry, k):
            s, hidden = carry
            obs = jax.vmap(env.obs, (None, 0))(board, s)
            if recurrent_engine is None:
                logits, _, _ = actors(weights, obs)
            else:
                hidden, logits, _ = recurrent_engine.infer(weights, hidden, obs, s.time == 0)
            actions = jax.random.categorical(k, logits)
            ns, _, _, events = jax.vmap(env.step, (None, 0, 0))(board, s, actions)
            return (ns, hidden), (events.astype(j.int8), actions.astype(j.int8))

        hidden = j.zeros((c.episodes, env.num_agents, c.hidden)) if recurrent_engine else None
        _, (events, actions) = jax.lax.scan(tick, (states, hidden), jax.random.split(policy_key, c.horizon))
        return events.swapaxes(0, 1), actions.swapaxes(0, 1)
    return rollout


def summarize(events):
    data = dict(zip(FIELDS, np.moveaxis(events, -1, 0), strict=True))
    ok, bad = data["correct"], data["wrong"]
    attempts = ok + bad
    first = attempts.argmax(axis=1)
    right = ok[np.arange(len(first)), first]
    active = attempts.any(axis=1)
    correct = ok.sum(axis=1)
    wrong = bad.sum(axis=1)
    result = dict(
        episodes=len(correct), soups=float(correct.mean()), wrong=float(wrong.mean()),
        return_unshaped=float(20*(correct-wrong).mean()),
        no_delivery=float((~active).mean()), first_correct=float(right.mean()),
        ingredient_taken=int(data["ingredient_taken"].sum()), loaded=int(data["loaded"].sum()),
        plated=int(data["scoop"].sum()),
    )
    for recipe in (0, 1):
        selected = data["recipe"][:, 0] == recipe
        result[f"initial_{recipe}"] = int(selected.sum())
        # Denominator includes episodes in which no dish was served.
        result[f"first_correct_{recipe}"] = float(right[selected].mean()) if selected.any() else None
        result[f"served_{recipe}"] = int((data["dish"] == recipe).sum())
    result["mixed_dishes"] = int((data["dish"] == 2).sum())
    return result


def checkpoint_eval(evaluator, c, seed, name, n, path, weights):
    dest = path / "summary.json"
    if dest.exists():
        return load(dest)
    events, actions = map(np.asarray, evaluator(weights, name == "beta", key(seed, 72)))
    result = dict(seed=seed, task=name, update=n, joint_steps=n*c.envs*c.rollout, **summarize(events))
    put(path / "episodes.npz", lambda f: np.savez_compressed(
        f, fields=FIELDS, events=events, actions=actions))
    dump(dest, result)
    print(f"[order] seed={seed} {path.parent.name}/{name} u{n} "
          f"correct={result['soups']:.3f} wrong={result['wrong']:.3f} "
          f"net={result['return_unshaped']:.2f} first={result['first_correct']:.1%} "
          f"no_delivery={result['no_delivery']:.1%} loaded={result['loaded']}", flush=True)
    return result


def stage(engine, evaluator, initial, seed, task, path, progress, route, rng):
    c = engine.c
    n_agents = engine.n_agents
    recurrent = hasattr(engine, 'n_policies')
    member_mask = ROUTES[route][:n_agents]
    if recurrent and engine.shared:
        if not all(member_mask):
            raise ValueError('Shared-policy updates require joint training')
        mask = j.ones(1, bool)
    else:
        mask = j.array(member_mask)
    history = path.name.startswith("stage_")
    marks = c.pilot_points() if history else c.marks if route != "frozen" else (0,)
    board = task == "beta"
    stream = engine.start(board, rng)
    model = initial
    origin = hashes(initial)
    metadata = dict(task=task, incoming=origin, route=route, seed=seed)
    manifest = path / "start.json"
    if manifest.exists() and load(manifest) != metadata:
        raise RuntimeError(f"Incompatible predecessor in {path}")
    dump(manifest, metadata)
    rows = []
    last = 0
    for n in marks:
        point = path / f"u{n:05}"
        ck = point / "state.msgpack"
        if n > 0:
            if ck.exists():
                # Upstream Chex dataclasses are PyTrees but not Flax serializers.
                leaves, structure = jax.tree.flatten((model, stream))
                model, stream = jax.tree.unflatten(structure, read_state(ck, leaves))
                progress.skipped += n - last
            else:
                label = f"order{n_agents} seed{seed} {path.parent.name}/{path.name} {task}"
                if recurrent:
                    from .order_recurrent import advance_recurrent
                    model, stream = advance_recurrent(engine, board, model, stream, last, n,
                                                       marks[-1], progress, label, path / 'log', mask)
                else:
                    model, stream = advance(engine, board, model, stream, last, n, marks[-1],
                                            route, progress, label, path / 'log', update_mask=mask)
                save_state(ck, jax.tree.leaves((model, stream)))
        rows.append(checkpoint_eval(evaluator, c, seed, task, n, point, model.weights))
        csv_file(path / "curve.csv", rows)
        last = n
    outgoing = hashes(model)
    if any(a != b and not update for a, b, update in zip(origin, outgoing, ROUTES[route])):
        raise AssertionError(f"Frozen learner changed in {path}")
    dump(path / "end.json", dict(outgoing=outgoing, updates=last))
    return model


def recurrent_history_stage(engine, board, model, rng, path, progress, label):
    from .order_recurrent import advance_recurrent

    incoming = hashes(model)
    stream = engine.start(board, rng)
    ck = path / "state.msgpack"
    leaves, tree = jax.tree.flatten((model, stream))
    if ck.exists():
        if load(path / "boundary.json")["incoming"] != incoming:
            raise RuntimeError(f"Incompatible history checkpoint {path}")
        progress.skipped += engine.c.history_updates
        return jax.tree.unflatten(tree, read_state(ck, leaves))[0]
    mask = j.ones(engine.n_policies, bool)
    model, stream = advance_recurrent(engine, board, model, stream, 0,
                                       engine.c.history_updates, engine.c.history_updates,
                                       progress, label, path / "log", mask)
    dump(path / "boundary.json", dict(incoming=incoming, outgoing=hashes(model)))
    save_state(ck, jax.tree.leaves((model, stream)))
    return model


def train(c, members, root, jobs, total):
    recurrent = hasattr(c, 'shared_policy')
    if recurrent:
        from .order_recurrent import RecurrentEngine
        engine = RecurrentEngine(c, OrderKitchen(members, recurrent=True), shared=c.shared_policy)
        branch_engine = RecurrentEngine(c, engine.env, shared=False) if engine.shared and any(
            job['routes'] for job in jobs) else engine
    else:
        engine = branch_engine = Engine(c, OrderKitchen(members))
    evaluator = evaluate(engine.env, c, engine if recurrent else None)
    branch_evaluator = evaluate(engine.env, c, branch_engine) if branch_engine is not engine else evaluator
    progress = Progress(total, c)
    print("Devices", jax.devices(), "members", members, flush=True)
    dump(root / "config.json", dict(members=members, config=asdict(c)))
    if any(job["maps"] for job in jobs):
        from .full_runner import fresh_stage
        from .history_kitchen import HistoryKitchen
        from .history_layouts import history_layouts
        if recurrent:
            from .order_history import RecurrentHistory
            historical = RecurrentEngine(c, RecurrentHistory(c.horizon), shared=c.shared_policy)
        else:
            historical = Engine(c, HistoryKitchen(c.horizon))
        layouts = history_layouts()
    for job in jobs:
        seed = job["seed"]
        base = root / f"seed{seed}" / job["name"]
        base.mkdir(parents=True, exist_ok=True)
        # A process lock is released by the OS even after interruption on Linux.
        with ExitStack() as stack:
            if sys.platform != "win32":
                import fcntl
                lock = stack.enter_context((base / "run.lock").open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            model = engine.initialize(key(seed, 0))
            for i, name in enumerate(job["maps"], 20-len(job["maps"])):
                board = historical.env.board(layouts[name])
                path = base / 'history' / f'H{i:02}_{name}'
                label = f'seed{seed} H{i:02} {name}'
                if recurrent:
                    model = recurrent_history_stage(historical, board, model, key(seed, 65, i),
                                                    path, progress, label)
                else:
                    model = fresh_stage(historical, board, model, key(seed, 65, i),
                                        path, progress, label)
            for i, task in enumerate(job["sequence"], 21-len(job["sequence"])):
                path = base / f"stage_{i:02}_{task}"
                model = stage(engine, evaluator, model, seed, task, path, progress, "ABC"[:members],
                              key(seed, 65, i))
            # Same resets and action keys as the final evaluation, no gradient steps.
            checkpoint_eval(evaluator, c, seed, job["target"], 0,
                            base / "flip", model.weights)
            if job["routes"]:
                entry = branch_engine.enter(model)
                for route in job["routes"]:
                    adapted = stage(branch_engine, branch_evaluator, entry, seed, job["target"], base / route,
                                    progress, route, key(seed, 73))
                    checkpoint_eval(branch_evaluator, c, seed, task, 0 if route == "frozen" else c.marks[-1],
                                    base / route / "revisit", adapted.weights)
            dump(base / ("switch_complete.json" if job["routes"] else "pilot_complete.json"), job)
    progress.print("finished orders")


def report(c, root, jobs):
    rows, missing = [], []
    for job in jobs:
        base = root / f"seed{job['seed']}" / job["name"]
        paths = [f"stage_{i:02}_{name}" for i, name in
                 enumerate(job["sequence"], 21-len(job["sequence"]))]
        for name in paths + job["routes"]:
            path = base / name
            n = (c.history_updates if name.startswith("stage_") else
                 0 if name == "frozen" else c.marks[-1])
            summary = path / f"u{n:05}" / "summary.json"
            if not (path / "end.json").exists() or not summary.exists():
                missing.append(str(path))
                continue
            r = load(summary)
            revisit = path / "revisit" / "summary.json"
            old_score = load(revisit)["return_unshaped"] if revisit.exists() else None
            flip = None
            if name == paths[-1]:
                flip = load(base / "flip" / "summary.json")
            rows.append(dict(history=job["name"], branch=name, old_task_net=old_score,
                             flip_net=flip["return_unshaped"] if flip else None,
                             flip_first=flip["first_correct"] if flip else None, **r))
            if flip:
                print(f"seed{job['seed']} {job['name']} frozen icon flip: "
                      f"net {r['return_unshaped']:.2f} -> {flip['return_unshaped']:.2f}, "
                      f"first {r['first_correct']:.1%} -> {flip['first_correct']:.1%}")
            print(f"seed{r['seed']} {job['name']}/{name} {r['task']} "
                  f"correct={r['soups']:.3f} wrong={r['wrong']:.3f} "
                  f"net={r['return_unshaped']:.2f} first={r['first_correct']:.1%} "
                  f"no_delivery={r['no_delivery']:.1%}")
    if missing:
        raise RuntimeError("Incomplete branches: " + ", ".join(missing))
    label = "_".join(dict.fromkeys(j["name"] for j in jobs))
    label += "_switch" if jobs[0]["routes"] else "_pilot"
    label += "_s" + "-".join(str(s) for s in dict.fromkeys(j["seed"] for j in jobs))
    dest = root / f"{label}.csv"
    csv_file(dest, rows)
    print("Report", dest)
