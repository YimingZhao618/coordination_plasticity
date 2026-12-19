
"""Run paired V2 evaluations and train selected members of the original team."""

import os
from collections import deque
import platform
from dataclasses import asdict, replace

import jax
import jax.numpy as j
import numpy as np

from .ippo import Engine, actors
from .metrics import network_rows, threshold
from .runner import Progress, advance, key
from .storage import csv_file, dump, fingerprint, hashes, load, put, read_state, save_state
from .v2_kitchen import SCRIPT_NAMES, TRACE_FIELDS, V2Kitchen
from .v2_protocol import HISTORIES, ROUTES

WINDOWS = (16, 18, 20, 24, 32, 40)
STANDARD_STEPS = 40


class Evaluator:
    def __init__(self, c, env):
        self.c = c
        self.env = env
        self.step = jax.vmap(env.step, (None, 0, 0))
        self.reset = jax.vmap(env.reset, (None, 0))
        self.standard = jax.vmap(env.standard, (None, 0, 0))
        self.view = jax.vmap(env.obs, (None, 0))

        self.policy_rollout = jax.jit(self._policy, static_argnames=("standard",))
        self.script_rollout = jax.jit(self._script, static_argnames=("standard",))
        self.response_rollout = jax.jit(self._response)
        self.activations = jax.jit(self._activations)
        self.habit_rollout = jax.jit(self._habit)

    def _activations(self, board, weights):
        ids = j.arange(16)
        states = self.standard(board, jax.random.split(key(9461), 16),
                               j.stack((ids % 2, (ids // 2) % 2), axis=1))

        def tick(batch, _):
            x = self.view(board, batch)
            a = jax.vmap(self.env.script, (0, None, None))(batch, 4, board)
            return self.step(board, batch, a)[0], x

        _, inputs = jax.lax.scan(tick, states, None, length=16)
        x = inputs.reshape(256, 3, -1).transpose(1, 0, 2)
        values = []
        for name in ("actor", "critic"):
            h = x
            layers = []
            for w, b in weights[name][:2]:
                h = jax.nn.relu(j.einsum("and,adh->anh", h, w) + b[:, None])
                layers.append((h > 0).mean((1, 2)))
            values.append(j.stack(layers, axis=1))
        return j.stack(values, axis=1)

    def _rollout(self, board, rng, choose, standard, repeats=25):
        n = 4 * repeats if standard else self.c.episodes
        init_key, policy_key = jax.random.split(rng)
        keys = jax.random.split(init_key, n)
        cases = j.repeat(j.arange(4, dtype=j.int32), repeats)
        ready = j.stack((cases // 2, cases % 2), axis=1)
        initial = self.standard(board, keys, ready) if standard else self.reset(board, keys)

        def tick(state, step_key):
            action = choose(state, step_key)
            ns, served, _, trace = self.step(board, state, action)
            return ns, (served.sum(axis=-1), trace)

        _, (served, trace) = jax.lax.scan(
            tick, initial, jax.random.split(policy_key, STANDARD_STEPS if standard else self.c.horizon)
        )
        return served.T, trace.transpose(1, 0, 2)

    def _script(self, board, rng, mode, standard):
        def choose(state, _):
            return jax.vmap(self.env.script, (0, None, None))(state, mode, board)
        return self._rollout(board, rng, choose, standard)

    def _response(self, board, rng, weights, partner, direction):
        def choose(state, subkey):
            logits, _, _ = actors(weights, self.view(board, state))
            actions = jax.random.categorical(subkey, logits)
            # A scripted partner leads according to its own visible tray after
            # the forced first move. The learner can act from the first tick.
            scripted = jax.vmap(self.env.script, (0, None, None))(state, 4 + partner, board)
            first = (state.round_id == 0) & (state.time == 0)
            return actions.at[:, partner].set(j.where(first, direction, scripted[:, partner]))
        return self._rollout(board, rng, choose, True)

    def _habit(self, board, rng, weights):
        def choose(state, subkey):
            logits, _, _ = actors(weights, self.view(board, state))
            return jax.random.categorical(subkey, logits)
        return self._rollout(board, rng, choose, True, repeats=100)

    def _policy(self, board, rng, weights, standard, mask=None, script_mode=None, donor=None):
        def choose(state, subkey):
            logits, _, _ = actors(weights, self.view(board, state))
            actions = jax.random.categorical(subkey, logits)
            if script_mode is not None:
                actions = j.where(mask, actions, jax.vmap(self.env.script, (0, None, None))(
                    state, script_mode, board
                ))
            if donor is not None:
                other, _, _ = actors(donor, self.view(board, state))
                actions = j.where(mask, actions, jax.random.categorical(
                    jax.random.fold_in(subkey, 1), other
                ))
            return actions
        return self._rollout(board, rng, choose, standard)


def records(trace, standard):
    """One row per onion. An episode can end with a right-censored transfer."""
    start_col, load_col = map(TRACE_FIELDS.index, ("started", "loaded"))
    for episode, ticks in enumerate(trace):
        starts = ([-1] if standard else []) + np.flatnonzero(ticks[:, start_col]).tolist()
        windows = list(zip(starts, starts[1:] + [len(ticks)]))
        for start, end in windows[:1] if standard else windows:
            ends = np.flatnonzero(ticks[start + 1:end, load_col])
            last = start + 1 + ends[0] if ends.size else end - 1
            yield {
                "episode": episode,
                "start_step": start + 1,
                **dict(zip(TRACE_FIELDS, map(int, ticks[last]))),
            }


def summarize(served, trace, standard, regime, orders):
    onions = list(records(trace, standard))
    soup_counts = served.sum(axis=1)
    events = {k: int(trace[:, :, TRACE_FIELDS.index(k)].sum()) for k in V2Kitchen.event_names}
    plating_wait, serving_wait = [], []
    for episode, ticks in enumerate(trace):
        ready = np.flatnonzero(ticks[:, TRACE_FIELDS.index("soup_ready")])
        plates = np.flatnonzero(ticks[:, TRACE_FIELDS.index("scooped")])
        deliveries = np.flatnonzero(served[episode])
        plating_wait.extend((plates - ready[:len(plates)]).tolist())
        serving_wait.extend((deliveries - plates[:len(deliveries)]).tolist())
    hits = served.cumsum(axis=1) >= orders
    completed = [r for r in onions if r["loaded"]]
    conflicts = [r for r in onions if r["ready_a"] != r["ready_b"]]
    fast_side = "ready_a" if regime == "alpha" else "ready_b"
    first = {}
    for row in onions:
        first.setdefault(row["episode"], row)
    eligible = {
        str(n): [r for r in onions if r["age"] >= n or r["loaded"]] for n in WINDOWS
    }
    fast = sum(r["pickup_side"] == r[fast_side] for r in conflicts)
    return {
        **events,
        "episodes": len(served),
        "soups": float(soup_counts.mean()),
        "return_unshaped": float(20 * soup_counts.mean()),
        "any_soup_rate": float((soup_counts > 0).mean()),
        "start_rate": float((trace[:, :, TRACE_FIELDS.index("started")].any(1)).mean())
                      if not standard else 1.0,
        "orders_met_rate": float(hits[:, -1].mean()),
        "first_order_threshold_step": [
            int(r.argmax() + 1) if r[-1] else None for r in hits
        ],
        "started": len(onions),
        "loaded": len(completed),
        "unfinished": len(onions) - len(completed),
        "pots_ready": sum(int(ticks[:, TRACE_FIELDS.index("soup_ready")].sum()) for ticks in trace),
        "pots_plated": len(plating_wait),
        "mean_ready_to_plate_steps": float(np.mean(plating_wait)) if plating_wait else None,
        "mean_plate_to_serve_steps": float(np.mean(serving_wait)) if serving_wait else None,
        "mean_completed_steps": float(np.mean([r["age"] for r in completed])) if completed else None,
        "mean_cleaning_steps": (
            float(np.mean([r["cleaning"] for r in onions if r["pickup_side"] >= 0]))
            if any(r["pickup_side"] >= 0 for r in onions) else None
        ),
        "conflicts": len(conflicts),
        "conflict_fast": fast,
        "conflict_fast_rate": fast / len(conflicts) if conflicts else None,
        "conflict_loaded": sum(r["loaded"] for r in conflicts),
        "conflict_slow": sum(
            r["pickup_side"] >= 0 and r["pickup_side"] != r[fast_side] for r in conflicts
        ),
        "conflict_not_picked_up": sum(r["pickup_side"] < 0 for r in conflicts),
        "first_onion_loaded_rate": sum(row["loaded"] for row in first.values()) / len(served),
        "by_deadline": {
            n: {"done": sum(r["loaded"] and r["age"] <= int(n) for r in samples),
                "observed": len(samples)}
            for n, samples in eligible.items()
        },
    }, onions


def save_evaluation(folder, data, standard, regime, orders):
    served, trace = map(np.asarray, jax.device_get(data))
    summary, onions = summarize(served, trace, standard, regime, orders)
    folder.mkdir(parents=True, exist_ok=True)
    if onions:
        csv_file(folder / "handoffs.csv", onions)
    put(folder / "episodes.npz", lambda f: np.savez_compressed(f, served=served, trace=trace,
                                                             trace_fields=TRACE_FIELDS))
    dump(folder / "summary.json", summary)
    return summary


def measure(evaluator, weights, regime, rng, path, with_standard=True, *,
            board=None, mask=None, script_mode=None, donor=None):
    if not all(np.isfinite(x).all() for x in jax.device_get(jax.tree.leaves(weights))):
        raise FloatingPointError("Nonfinite policy parameters")
    c = evaluator.c
    board = c.board(regime) if board is None else board
    result = save_evaluation(
        path, evaluator.policy_rollout(board, rng, weights, False, mask, script_mode, donor), False, regime, c.orders
    )
    if with_standard:
        save_evaluation(path / "standard", evaluator.policy_rollout(board, rng, weights, True, mask, script_mode, donor),
                        True, regime, c.orders)
        if script_mode is not None or donor is not None:
            return result
        probe = {}
        for learner, partner, field in (("A", 1, "first_drop"), ("B", 0, "first_side_b")):
            by_direction = {}
            for direction, name in enumerate(("upper", "lower")):
                _, trace = jax.device_get(
                    evaluator.response_rollout(board, rng, weights, partner, direction)
                )
                rows = list(records(trace, True))
                by_direction[name] = {
                    "upper": sum(r[field] == 0 for r in rows),
                    "lower": sum(r[field] == 1 for r in rows),
                    "no_choice": sum(r[field] < 0 for r in rows),
                    "opportunities": len(rows),
                }
            by_direction["upper_choice_difference_pp"] = 100 * (
                by_direction["upper"]["upper"] / by_direction["upper"]["opportunities"]
                - by_direction["lower"]["upper"] / by_direction["lower"]["opportunities"]
            )
            probe[learner] = by_direction
        dump(path / "response.json", probe)
    return result


def audit(c, root):
    """Scripted mechanism and throughput checks on the same V2 environment."""
    # The design uses 128 matched full episodes regardless of training eval size.
    evaluator = Evaluator(replace(c, episodes=128), V2Kitchen())
    scores = []
    for regime in ("alpha", "beta"):
        board = c.board(regime)
        for i, name in enumerate(SCRIPT_NAMES):
            folder = root / "audit" / regime / name
            rng = key(41)
            stats = save_evaluation(
                folder, evaluator.script_rollout(board, rng, i, False), False, regime, c.orders
            )
            standard = save_evaluation(folder / "standard", evaluator.script_rollout(board, rng, i, True),
                                       True, regime, c.orders)
            row = {k: stats[k] for k in ("soups", "orders_met_rate", "mean_completed_steps",
                                         "mean_cleaning_steps", "unfinished")}
            row["standard_conflict_fast_rate"] = standard["conflict_fast_rate"]
            row["standard_loaded"] = standard["loaded"]
            scores.append(dict(regime=regime, script=name, **row))
            print(regime, name, row, flush=True)
    csv_file(root / "audit" / "summary.csv", scores)
    contrasts = []
    for regime, preferred, other in (("alpha", "follow_a", "follow_b"),
                                     ("beta", "follow_b", "follow_a")):
        table = {r["script"]: r for r in scores if r["regime"] == regime}
        ref = table[preferred]
        if ref["standard_loaded"] != 100 or ref["soups"] <= 0 or table["both_wait"]["soups"]:
            raise RuntimeError(f"{regime}: check scripted handoff and delivery")
        for baseline in ("fixed_upper", "fixed_lower", "alternate", "own_ready", "follow_first", other):
            diff = ref["soups"] - table[baseline]["soups"]
            contrasts.append(dict(regime=regime, reference=preferred, baseline=baseline,
                                  soup_difference=diff, strictly_higher=diff > 0))
            if diff <= 0:
                print(f"[audit] {regime}: {preferred} does not beat {baseline} on soups")
    csv_file(root / "audit" / "contrasts.csv", contrasts)


def pilot_stage(e, evaluator, model, stream, seed, regime, path, progress):
    """One uninterrupted schedule; each checkpoint can resume with the same RNG and Adam state."""
    c = e.c
    board = c.board(regime)
    rows = []
    last = 0
    for n in c.pilot_points():
        point = path / f"u{n:05}"
        checkpoint = point / "state.msgpack"
        if checkpoint.exists():
            model, stream = read_state(checkpoint, (model, stream))
            progress.skipped += n - last
        else:
            model, stream = advance(e, board, model, stream, last, n, c.history_updates,
                                    "J", progress, f"pilot seed{seed} {regime}", path / "log")
            save_state(checkpoint, (model, stream))
        summary = point / "eval" / "summary.json"
        if summary.exists():
            data = load(summary)
        else:
            data = measure(evaluator, model.weights, regime, key(seed, 2), point / "eval",
                           False, board=board)
        rows.append(dict(seed=seed, regime=regime, update=n, joint_steps=n*c.envs*c.rollout,
                         soups=data["soups"], orders_met_rate=data["orders_met_rate"],
                         **process_fields(data)))
        csv_file(path / "pilot.csv", rows)
        print(f"[pilot] {regime} u{n} steps={rows[-1]['joint_steps']:,} "
              f"soups={data['soups']:.3f} any={data['any_soup_rate']:.1%} "
              f"target={data['orders_met_rate']:.1%} take={data['onion_taken']} "
              f"start={data['started']} put={data['first_placed']} recv={data['accepted']} "
              f"load={data['loaded']} ready={data['pots_ready']} "
              f"plate={data['plate_taken']} useful={data['useful_plate']} scoop={data['pots_plated']}", flush=True)
        last = n
    return model, stream


def train_history(e, evaluator, initial, seed, history, folder, progress, swap_roles=False):
    model = initial
    c = e.c
    schedule = tuple(('alpha' if x == 'beta' else 'beta') if swap_roles else x
                     for x in HISTORIES[history])
    for stage, regime in enumerate(schedule, 1):
        path = folder / "history" / f"{stage:02d}_{regime}"
        stream = e.start(c.board(regime), key(seed, 1, 20 - len(schedule) + stage))
        checkpoint = path / "state.msgpack"
        if checkpoint.exists():
            model, _ = read_state(checkpoint, (model, stream))
            progress.skipped += c.history_updates
            continue
        if history == "short":
            model, stream = pilot_stage(e, evaluator, model, stream, seed, regime, path, progress)
        else:
            model, stream = advance(
                e, c.board(regime), model, stream, 0, c.history_updates,
                c.history_updates, "J", progress, f"seed {seed} {history} {stage}/{len(schedule)} {regime}",
                path / "log",
            )
        save_state(checkpoint, (model, stream))
    previous = schedule[-1]
    measure(evaluator, model.weights, previous, key(seed, 2), folder / f"before_{previous}", False)
    return e.enter(model)


def adapt(e, evaluator, entry, seed, path, name, progress, *, regime="beta",
          linked=False, layout="main", active=None, helper=None, donor=None,
          previous="alpha", standard=True):
    c = e.c
    board = c.board(regime, linked, layout)
    original = hashes(entry)
    mask = ROUTES[name] if active is None else active
    stream = e.start(board, key(seed, 3))
    model = entry
    last = 0
    marks = c.marks if any(mask) else (0,)
    for n in marks:
        point = path / f"u{n:05}"
        checkpoint = point / "state.msgpack"
        if checkpoint.exists():
            model, stream = read_state(checkpoint, (entry, stream))
            progress.skipped += n - last
        else:
            window = deque(maxlen=c.sr_window)
            if n:
                model, stream = advance(
                    e, board, model, stream, last, n, c.marks[-1], "J", progress,
                    f"{path.parent.parent.name} {path.parent.name}/{name}", path / "log",
                    update_mask=j.array(mask), script_mode=helper, donor=donor, activity_window=window,
                )
            score = measure(
                evaluator, model.weights, regime, key(seed, 4), point / regime, standard,
                board=board, mask=j.array(mask), script_mode=helper, donor=donor,
            )
            print(f"[eval] {path.parent.parent.name} {path.parent.name}/{name} u{n} "
                  f"soups={score['soups']:.2f} rate={score['orders_met_rate']:.3f}", flush=True)
            if any(mask):
                fau = np.asarray(evaluator.activations(c.board('alpha'), model.weights))
                ua = np.mean(window, axis=0) if window else None
                rows = network_rows(fau, ua, mask, replace(c, sr_window=len(window) or c.sr_window), n)
                csv_file(point / "network.csv", rows)
            if previous != regime and n in {0, c.marks[len(c.marks) // 2], c.marks[-1]}:
                measure(evaluator, model.weights, previous, key(seed, 2), point / previous, False,
                        board=c.board(previous, linked, layout))
        current = hashes(model)
        if (n == 0 and original != current) or any(
            not train and before != after for train, before, after in zip(mask, original, current)
        ):
            raise RuntimeError(f"Unexpected change to original policy or optimizer: {point}")
        dump(point / "hashes.json", current)
        if not checkpoint.exists():
            save_state(checkpoint, (model, stream))
        last = n
    return model

def habit_records(e, evaluator, entry, seed, path, previous, target):
    c = e.c
    before = jax.device_get(evaluator.habit_rollout(c.board(previous), key(seed, 73),
                                                   entry.weights))[1]
    fields = ("first_drop", "first_side_b")
    old = list(records(before, True))
    rows = []
    for route in ROUTES:
        marks = (0,) if route == "frozen" else e.c.marks
        for n in marks:
            point = path / route / f"u{n:05}"
            template = (entry, e.start(c.board(target), key(seed, 3)))
            model, _ = read_state(point / "state.msgpack", template)
            trace = jax.device_get(evaluator.habit_rollout(c.board(target), key(seed, 73),
                                                          model.weights))[1]
            current = list(records(trace, True))
            for ready_a, ready_b in ((0, 1), (1, 0)):
                old_case = [r for r in old if (r["ready_a"], r["ready_b"]) == (ready_a, ready_b)]
                new_case = [r for r in current if (r["ready_a"], r["ready_b"]) == (ready_a, ready_b)]
                for who, field in zip("AB", fields):
                    choices = [sum(r[field] == side for r in old_case) for side in (0, 1)]
                    side = int(np.argmax(choices))
                    clear = choices[side] / len(old_case) >= 0.8
                    rows.append(dict(
                        route=route, update=n, member=who, ready_a=ready_a, ready_b=ready_b,
                        old_upper=choices[0], old_lower=choices[1],
                        old_preference=side if clear else None, opportunities=len(new_case),
                        retained=sum(r[field] == side for r in new_case) if clear else None,
                        switched=sum(r[field] == 1-side for r in new_case) if clear else None,
                        no_choice=sum(r[field] < 0 for r in new_case),
                    ))
    csv_file(path / "habit.csv", rows)


def process_fields(data):
    fields = {k: data[k] for k in (
        "episodes", "any_soup_rate", "onion_taken", "start_rate", "started",
        "first_placed", "accepted", "loaded", "pots_ready", "plate_taken", "pots_plated",
        "mean_completed_steps", "mean_cleaning_steps", "conflicts", "conflict_fast_rate",
        "conflict_not_picked_up",
    )}
    fields["useful_plate"] = data.get("useful_plate")  # absent from earlier pilot summaries
    return fields


def run(c, root, seeds, histories, swap_roles=False, *, pilot_only=False):
    print("JAX", jax.__version__, jax.devices(), "reward_mode", c.reward_mode, flush=True)
    root.mkdir(parents=True, exist_ok=True)
    dump(root / "config.json", asdict(c))
    e = Engine(c, V2Kitchen())
    evaluator = Evaluator(c, e.env)
    progress = Progress(c.budget(histories, seeds, pilot_only=pilot_only)["updates"], c)
    previous, target = ('beta', 'alpha') if swap_roles else ('alpha', 'beta')
    for seed in seeds:
        folder = root / f"seed{seed}"
        folder.mkdir(exist_ok=True)
        lock = folder / ".running"
        with lock.open("x", encoding="utf-8") as handle:
            handle.write(f"host={platform.node()} pid={os.getpid()}\n")
        try:
            initial = e.initialize(key(seed, 0))
            for history in histories:
                schedule = HISTORIES[history]
                path = folder / history
                if (path / "complete.json").exists():
                    progress.skipped += len(schedule) * c.history_updates + (0 if pilot_only else 4 * c.marks[-1])
                    continue
                dump(path / "manifest.json", {"schedule": [("alpha" if x == "beta" else "beta")
                        if swap_roles else x for x in schedule], "routes": ROUTES,
                                             "fingerprint": fingerprint(c), "seed": seed})
                model = train_history(e, evaluator, initial, seed, history, path, progress, swap_roles)
                if pilot_only:
                    print("Pilot CSV", path / "history" / f"01_{previous}" / "pilot.csv", flush=True)
                    continue
                for name in ROUTES:
                    adapt(e, evaluator, model, seed, path / name, name, progress,
                          regime=target, previous=previous)
                habit_records(e, evaluator, model, seed, path, previous, target)
                dump(path / "complete.json", {"seed": seed, "history": history})
        finally:
            lock.unlink()
    progress.print("finished pilot" if pilot_only else "finished")


def report(c, root, seeds, histories, swap_roles=False):
    from .report import area, block_summary

    rows, curves, comparisons = [], [], []
    previous, target = ('beta', 'alpha') if swap_roles else ('alpha', 'beta')
    for seed in seeds:
        for history in histories:
            base = root / f"seed{seed}" / history
            if not (base / "complete.json").exists():
                continue
            alpha = load(base / f"before_{previous}" / "summary.json")["soups"]
            scores, rate_auc = {}, {}
            for route in ROUTES:
                marks = (0,) if route == "frozen" else c.marks
                soups, rates = [], []
                for n in marks:
                    point = base / route / f"u{n:05}"
                    data = load(point / target / "summary.json")
                    row = dict(seed=seed, history=history, route=route, update=n, train_regime=previous, test_regime=target,
                               joint_steps=n * c.envs * c.rollout, beta_soups=data["soups"],
                               beta_rate=data["orders_met_rate"], **process_fields(data))
                    if (point / previous / "summary.json").exists():
                        row["alpha_soups"] = load(point / previous / "summary.json")["soups"]
                    else:
                        row["alpha_soups"] = None
                    curves.append(row)
                    soups.append(data["soups"])
                    rates.append(data["orders_met_rate"])
                scores[route] = area(marks, soups) if len(marks) > 1 else soups[0]
                rate_auc[route] = area(marks, rates) if len(marks) > 1 else rates[0]
                rows.append(dict(seed=seed, history=history, route=route, train_regime=previous, test_regime=target,
                                 start_beta_soups=soups[0], final_beta_soups=soups[-1],
                                 beta_soups_auc=scores[route],
                                 beta_rate_auc=rate_auc[route],
                                 alpha_forgetting=alpha - row["alpha_soups"],
                                 **threshold(marks, rates, 0.5, c.envs*c.rollout)))
            comparisons.append(dict(seed=seed, history=history,
                                    A_minus_AB=scores["A"] - scores["AB"],
                                    B_minus_AB=scores["B"] - scores["AB"],
                                    ABC_minus_AB=scores["ABC"] - scores["AB"],
                                    A_minus_AB_rate_auc=rate_auc["A"] - rate_auc["AB"],
                                    B_minus_AB_rate_auc=rate_auc["B"] - rate_auc["AB"]))
    if not rows:
        raise ValueError(f"No completed V2 results under {root}")
    csv_file(root / "curves.csv", curves)
    csv_file(root / "scores.csv", rows)
    csv_file(root / "within_history.csv", comparisons)
    changes = []
    lookup = {(r["seed"], r["history"]): r for r in comparisons}
    for first, second in (("short", "repeat"), ("alternating", "blocked")):
        for seed in seeds:
            a, b = lookup.get((seed, first)), lookup.get((seed, second))
            if a is not None and b is not None:
                changes.append(dict(
                    seed=seed, comparison=f"{second}_minus_{first}",
                    A_gap_increase=b["A_minus_AB"] - a["A_minus_AB"],
                    B_gap_increase=b["B_minus_AB"] - a["B_minus_AB"],
                    A_rate_auc_gap_increase=b["A_minus_AB_rate_auc"] - a["A_minus_AB_rate_auc"],
                    B_rate_auc_gap_increase=b["B_minus_AB_rate_auc"] - a["B_minus_AB_rate_auc"],
                ))
    within = []
    for history in histories:
        samples = [{k: v for k, v in r.items() if k != "history"}
                   for r in comparisons if r["history"] == history]
        if samples:
            within.extend(dict(history=history, **r) for r in block_summary(samples))
    csv_file(root / "within_history_intervals.csv", within)
    if changes:
        csv_file(root / "history_contrasts.csv", changes)
        intervals = []
        for comparison in dict.fromkeys(row["comparison"] for row in changes):
            samples = [{k: v for k, v in row.items() if k != "comparison"}
                       for row in changes if row["comparison"] == comparison]
            intervals.extend(dict(comparison=comparison, **r) for r in block_summary(samples))
        csv_file(root / "history_intervals.csv", intervals)
    print(f"Summarized {len(comparisons)} completed seed/history blocks in {root}", flush=True)
