"""Evaluate a four-order H20 with fresh policies or a saved H19 learner."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import sys

import jax
import jax.numpy as j
import numpy as np

from ._ocv2.layouts import Layout
from ._ocv2.overcooked import OvercookedV2
from .four_recipes import DISPLAY, ENCODINGS, RECIPES, FourRecipeKitchen, marker_actions
from .h19_transfer import ensure_manifest, history_origin, restore_h19, source_config
from .history_comparison import mean_auc, delivery_accuracy
from .order_audit import WAIT, cook, serve
from .order_history import RecurrentHistory
from .order_kitchen import FIELDS, MOVES
from .order_recurrent import RecurrentConfig, RecurrentEngine
from .order_runner import evaluate
from .recipe_trials import measure, stage
from .runner import Progress, key
from .storage import csv_file, dump, load, result_root
from .v2_protocol import ROUTES

# Matching order boards on A's west wall at y=2 and y=6, instead of y=4.
# They are in view throughout A's lane. Pot, plates, deliveries and aisles stay put.
TWO_SIGNS = """
WWWWWWW
W2W0WWW
R W W B
W W W W
WAWAPAW
W W W W
R W W X
W2W1WWW
WWWWWWW
"""


class TwoSignKitchen(FourRecipeKitchen):
    def __init__(self, change, *, random_positions=True):
        super().__init__(change, random_positions=random_positions)
        layout = Layout.from_string(TWO_SIGNS, possible_recipes=[list(r) for r in RECIPES])
        self.kernel = OvercookedV2(layout, max_steps=400, agent_view_size=2,
                                   random_agent_positions=random_positions,
                                   negative_rewards=True, sample_recipe_on_delivery=True,
                                   indicate_successful_delivery=True)
        self.obs_shape = self.kernel.obs_shape


def audit(env):
    """Play a full first delivery under each rule using the physical action interface."""
    state = env.reset(False, key(0, 1))
    step = jax.jit(env.step)
    view = jax.jit(env.obs)

    def play(s, board, member, moves):
        trace = []
        for act in moves:
            actions = j.full(3, int(MOVES[WAIT])).at[member].set(int(MOVES[act]))
            s, _, _, events = step(board, s, actions)
            trace.append(np.asarray(events))
        return s, np.array(trace)

    states = [state._replace(kitchen=state.kitchen.replace(recipe=j.int32(code)))
              for code in ENCODINGS]
    signs = [np.asarray(view(False, s))[0].tobytes() for s in states]
    cues = [np.asarray(view(False, play(state, False, 0, marker_actions(i))[0]))[1].tobytes()
            for i in range(4)]
    assert len(set(signs)) == len(set(cues)) == 4
    rows = []
    for order, initial in enumerate(states):
        for board in (False, True):
            for route in ("old", "A", "B", "recombined", "fixed0", "fixed1", "fixed2", "fixed3"):
                obs = np.asarray(view(board, initial))
                np.testing.assert_array_equal(obs[1:], np.asarray(view(False, states[0]))[1:])
                icon = signs.index(obs[0].tobytes())
                mapping = DISPLAY[env.change] if board else tuple(range(4))
                assert icon == mapping[order]
                signal = mapping.index(icon) if route in ("A", "recombined") else icon
                s, _ = play(initial, board, 0, marker_actions(signal))
                read = cues.index(np.asarray(view(board, s))[1].tobytes())
                dish = mapping.index(read) if route in ("B", "recombined") else read
                if route.startswith("fixed"):
                    dish = int(route[-1])
                s, events = play(s, board, 1, [a for i in RECIPES[dish] for a in cook(3, i)[:8]])
                assert events[:, FIELDS.index("loaded")].sum() == 3
                _, events = play(s, board, 2, [WAIT]*20 + serve(3))
                ok, bad = (int(events[:, FIELDS.index(k)].sum()) for k in ("correct", "wrong"))
                assert (ok, bad) == (int(dish == order), int(dish != order))
                rows.append(dict(order=order, beta=board, icon=icon, strategy=route,
                                 dish=dish, correct=ok, wrong=bad))
    return rows


def report(base, old, c, routes):
    curves, confusion = [], []
    for label, folder, marks in [(old, base/f"stage_20_{old}", c.pilot_points()),
                                 ("flip", base/"flip", (0,)),
                                 *((r, base/r, (0,) if r == "frozen" else c.marks) for r in routes)]:
        rows = []
        for mark in marks:
            point = folder if label == "flip" else folder/f"u{mark:05}"
            row = load(point/"summary.json")
            with np.load(point/"episodes.npz", allow_pickle=False) as z:
                ev, fields = z["events"], z["fields"].tolist()
                dishes = ev[:, :, fields.index("dish")]
                served = dishes >= 0
                first = np.where(served.any(1), dishes[np.arange(len(ev)), served.argmax(1)], -1)
                orders = ev[:, 0, fields.index("recipe")]
                for i in range(4):
                    sub = first[orders == i]
                    confusion.append(dict(stage=label, update=mark, order=i, episodes=len(sub),
                                          no_delivery=int((sub == -1).sum()),
                                          **{f"dish_{k}": int((sub == k).sum()) for k in range(5)}))
            rows.append({**row, "delivery_accuracy": delivery_accuracy(row)})
        fields = ("first_correct", "soups", "return_unshaped", "delivery_accuracy")
        curves.append(dict(stage=label, **{k+"_final": rows[-1][k] for k in fields},
                           **{k+"_auc": mean_auc(marks, [r[k] for r in rows]) if len(marks)>1
                              else None for k in fields}))
    csv_file(base/"first_dish_by_order.csv", confusion)
    csv_file(base/"scores.csv", curves)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("audit", "check", "run", "report"))
    p.add_argument("--source", type=Path, help="L group team3 directory; omit for fresh short control")
    p.add_argument("--config", help="Fresh control only; H19 runs inherit the source config")
    p.add_argument("--layout", choices=("original", "two_signs"), default="two_signs")
    p.add_argument("--change", choices=tuple(DISPLAY), default="cycle")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--task", choices=("alpha", "beta"), default="alpha")
    p.add_argument("--switch", action="store_true")
    p.add_argument("--require-gpu", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/four_order_h20"))
    a = p.parse_args()
    if a.require_gpu and jax.default_backend() != "gpu":
        p.error("GPU not detected")
    if a.source and a.config:
        p.error("H19 runs inherit the recorded training settings")
    factory = TwoSignKitchen if a.layout == "two_signs" else FourRecipeKitchen
    if a.action == "audit":
        rows = audit(factory(a.change, random_positions=False))
        print(f"Passed {len(rows)} scripted first deliveries on {a.layout}, {a.change}")
        return
    c = source_config(a.source) if a.source else RecurrentConfig.load(a.config or "configs/orders_rnn.json")
    if a.seed not in c.seeds:
        p.error("Seed outside source configuration")
    env = factory(a.change)
    assert tuple(env.obs_shape) == (5, 5, 39)
    hist = RecurrentEngine(c, env, shared=c.shared_policy)
    old, target = a.task, ("beta" if a.task == "alpha" else "alpha")
    seed = a.seed
    origin = history_origin(a.source, seed, old) if a.source else {"fresh_seed": seed}
    if a.action != "report":
        model = (restore_h19(RecurrentEngine(c, RecurrentHistory(c.horizon), shared=c.shared_policy),
                             hist, origin) if a.source else hist.initialize(key(seed, 0)))
    if a.action == "check":
        print("Verified initial learner", origin, "target observation", env.obs_shape)
        return
    here = Path(__file__).parent
    digest = sha256()
    for src in [Path(__file__), here/"four_recipes.py", here/"recipe_trials.py", here/"h19_transfer.py",
                *sorted(here.glob("order*.py")), *sorted((here/"_ocv2").glob("*.py"))]:
        digest.update(src.read_bytes().replace(b"\r\n", b"\n"))
    group = "L" if a.source else "S"
    base = result_root(c, a.out)/digest.hexdigest()[:12]/a.layout/a.change/f"seed{seed}"/f"{group}_{old}"
    if a.source and base.resolve().is_relative_to(a.source.resolve()):
        p.error("Use an output directory outside the source run")
    print("Output", base.resolve(), flush=True)
    routes = list(ROUTES) if a.switch else []
    if a.action == "report":
        if load(base/"origin.json") != origin:
            raise ValueError("Source differs from the recorded run")
        report(base, old, c, routes)
        return
    base.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        if sys.platform != "win32":
            import fcntl
            lock = stack.enter_context((base/"run.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ensure_manifest(base/"origin.json", origin)
        dump(base/"setup.json", dict(group=group, layout=a.layout, change=a.change, recipes=RECIPES,
                                    beta_display=DISPLAY[a.change], learner_config=asdict(c)))
        progress = Progress(c.history_updates + (4*c.marks[-1] if routes else 0), c)
        ev = evaluate(env, c, hist)
        model = stage(hist, ev, model, seed, old, base/f"stage_20_{old}", progress,
                      "ABC", key(seed, 65, 20), c.pilot_points())
        measure(ev, c, seed, target, 0, base/"flip", model.weights)
        if routes:
            branch = RecurrentEngine(c, env, shared=False)
            evaluator = evaluate(env, c, branch)
            entry = branch.enter(model)
            for route in routes:
                marks = (0,) if route == "frozen" else c.marks
                adapted = stage(branch, evaluator, entry, seed, target, base/route, progress,
                                route, key(seed, 73), marks)
                measure(evaluator, c, seed, old, marks[-1], base/route/"revisit", adapted.weights)
        report(base, old, c, routes)
        progress.print("finished four-order H20")


if __name__ == "__main__":
    main()
