"""Four orders on the existing three-cook OvercookedV2 map."""

import jax
import jax.numpy as j
import numpy as np

from ._ocv2.common import DynamicObject
from ._ocv2.layouts import Layout
from ._ocv2.overcooked import OvercookedV2
from .order_audit import UP, DOWN, RIGHT, WAIT, USE, cook, serve
from .order_kitchen import FIELDS, MOVES, THREE, OrderKitchen


RECIPES = ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1))
ENCODINGS = tuple(sum(int(DynamicObject.ingredient(i)) for i in recipe)
                  for recipe in RECIPES)
# The mapping gives the displayed icon index for each true recipe.
DISPLAY = {
    "cycle": (3, 0, 1, 2),
    "partial": (3, 1, 2, 0),
}


class FourRecipeKitchen(OrderKitchen):
    def __init__(self, change, *, random_positions=True):
        if change not in DISPLAY:
            raise ValueError(f"Unknown recipe change: {change}")
        super().__init__(3, random_positions=random_positions, recurrent=True)
        layout = Layout.from_string(THREE, possible_recipes=[list(r) for r in RECIPES])
        self.kernel = OvercookedV2(
            layout, max_steps=400, agent_view_size=2, random_agent_positions=random_positions,
            negative_rewards=True, sample_recipe_on_delivery=True, indicate_successful_delivery=True,
        )
        self.obs_shape = self.kernel.obs_shape
        self.change = change
        self.display = j.array(DISPLAY[change], j.int32)
        self.encodings = j.array(ENCODINGS, j.int32)

    def obs(self, board, state):
        s = state.kitchen
        true_index = j.argmax(self.encodings == s.recipe)
        icon = self.encodings[j.where(board, self.display[true_index], true_index)]
        views = self.kernel.get_obs(s.replace(recipe=icon))
        return j.stack([views[a] for a in self.kernel.agents]).astype(j.uint8)

    def step(self, board, state, actions):
        after, net, shaped, events = super().step(board, state, actions)
        true_index = j.argmax(self.encodings == state.kitchen.recipe)
        dish = state.kitchen.agents.inventory[-1] & ~3
        matches = self.encodings == dish
        dish_index = j.where(matches.any(), j.argmax(matches), len(RECIPES))
        delivered = events[FIELDS.index("correct")] + events[FIELDS.index("wrong")]
        events = events.at[FIELDS.index("recipe")].set(true_index)
        events = events.at[FIELDS.index("dish")].set(j.where(delivered, dish_index, -1))
        return after, net, shaped, events


def marker_actions(signal):
    # From the central spawn at row four, use one auxiliary item at rows 2, 3, 5, 6.
    # Every marker is inside B's original radius-two observation at the central spawn.
    paths = (
        [UP, UP, USE],
        [UP, UP, USE, DOWN],
        [DOWN, DOWN, USE, UP],
        [DOWN, DOWN, USE],
    )
    return paths[signal] + [RIGHT, USE]


def audit(change):
    """Check all four orders by actual environment interactions, without training."""
    env = FourRecipeKitchen(change, random_positions=False)
    start = env.reset(False, jax.random.PRNGKey(1))
    move = jax.jit(env.step)
    view = jax.jit(env.obs)

    def play(state, member, actions):
        trace = []
        for action in actions:
            # The script helpers use the older north/south/east/west ordering.
            joint = j.full(3, int(MOVES[WAIT]), j.int32).at[member].set(int(MOVES[action]))
            state, _, _, event = move(False, state, joint)
            trace.append(event)
        return state, np.asarray(trace)

    initial = [start._replace(kitchen=start.kitchen.replace(recipe=j.int32(code)))
               for code in ENCODINGS]
    icons = [np.asarray(view(False, s)) for s in initial]
    for i, observations in enumerate(icons):
        np.testing.assert_array_equal(observations[1:], icons[0][1:])
        for previous in icons[:i]:
            if np.array_equal(observations[0], previous[0]):
                raise AssertionError("Order icons are indistinguishable to A")
    cues = [np.asarray(view(False, play(start, 0, marker_actions(i))[0]))[1]
            for i in range(len(RECIPES))]
    if len({cue.tobytes() for cue in cues}) != len(RECIPES):
        raise AssertionError("Marker signals are indistinguishable to B")
    decode = tuple(DISPLAY[change].index(i) for i in range(len(RECIPES)))
    rows = []
    for true_order, s in enumerate(initial):
        variants = [(False, "alpha"), (True, "frozen"), (True, "A"),
                    (True, "B"), (True, "recombined")]
        variants.extend((False, f"always{i}") for i in range(len(RECIPES)))
        for beta, route in variants:
            observed = np.asarray(view(beta, s))
            icon = DISPLAY[change][true_order] if beta else true_order
            np.testing.assert_array_equal(observed[0], icons[icon][0])
            np.testing.assert_array_equal(observed[1:], icons[true_order][1:])
            displayed = next(i for i, x in enumerate(icons) if np.array_equal(x[0], observed[0]))
            signal = decode[displayed] if route in ("A", "recombined") else displayed
            state, _ = play(s, 0, marker_actions(signal))
            cue = np.asarray(view(beta, state))[1]
            received = next(i for i, x in enumerate(cues) if np.array_equal(cue, x))
            recipe = decode[received] if route in ("B", "recombined") else received
            if route.startswith("always"):
                recipe = int(route[-1])
            actions = [action for ingredient in RECIPES[recipe]
                       for action in cook(3, ingredient)[:8]]
            state, cooked = play(state, 1, actions)
            state, served = play(state, 2, [WAIT]*20 + serve(3))
            correct = int(served[:, FIELDS.index("correct")].sum())
            wrong = int(served[:, FIELDS.index("wrong")].sum())
            if (correct, wrong) != (int(recipe == true_order), int(recipe != true_order)):
                raise AssertionError((change, route, true_order, recipe, correct, wrong))
            if cooked[:, FIELDS.index("loaded")].sum() != 3:
                raise AssertionError("Expected three successful ingredient deposits")
            if wrong and int(state.kitchen.recipe) != ENCODINGS[true_order]:
                raise AssertionError("Wrong delivery changed the true order")
            rows.append(dict(change=change, task="beta" if beta else "alpha", strategy=route,
                             order=true_order, displayed=icon, signal=signal, dish=recipe,
                             correct=correct, wrong=wrong, reward=20*(correct-wrong)))
    return rows
