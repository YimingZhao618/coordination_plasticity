"""Deterministic one-order checks using only in-game actions, independent of PPO."""

import jax
import jax.numpy as j
import numpy as np

from .order_kitchen import FIELDS, OrderKitchen, RECIPES

UP, DOWN, RIGHT, LEFT, WAIT, USE = range(6)


def prepare(n, side):
    direction = UP if side == 0 else DOWN
    return [direction] * n + [USE, RIGHT, USE]


def cook(n, ingredient):
    go, back = (UP, DOWN) if ingredient == 0 else (DOWN, UP)
    if n == 2:
        cycle = [RIGHT, go, RIGHT, USE, LEFT, back, LEFT, USE]
    else:
        cycle = [go, go, go, USE, back, back, RIGHT, USE]
    return cycle * 3


def serve(n):
    if n == 2:
        return [UP, LEFT, USE, DOWN, LEFT, USE, RIGHT, RIGHT, USE]
    return [UP, UP, RIGHT, USE, DOWN, DOWN, LEFT, USE, DOWN, DOWN, RIGHT, USE]


def audit(n):
    env = OrderKitchen(n, random_positions=False)
    start = env.reset(False, jax.random.PRNGKey(1))
    move = jax.jit(env.step)
    view = jax.jit(env.obs)
    rows = []

    def play(state, member, actions):
        trace = []
        for action in actions:
            joint = j.full(n, WAIT, j.int32).at[member].set(action)
            state, _, _, events = move(False, state, joint)
            trace.append(events)
        return state, np.asarray(trace)

    # Determine which of two visible patterns the actor sees. Never pass the
    # hidden order to the receiver. The two markers are both in B's window.
    initial = [start._replace(kitchen=start.kitchen.replace(recipe=j.int32(x))) for x in RECIPES]
    icons = [np.asarray(view(False, s)) for s in initial]
    if np.array_equal(icons[0][0], icons[1][0]) or not np.array_equal(icons[0][1:], icons[1][1:]):
        raise AssertionError("Bad order visibility")
    markers = [play(start, 0, prepare(n, bit))[0] for bit in (0, 1)]
    cues = [np.asarray(view(False, s))[1] for s in markers]
    if np.array_equal(*cues):
        raise AssertionError("The cook cannot see the signals")

    for recipe, s in enumerate(initial):
        for beta, route in [(False, "alpha"), (True, "frozen"), (True, "A"),
                            (True, "B"), (False, "always0"), (False, "always1")]:
            obs = np.asarray(view(beta, s))
            icon = recipe ^ int(beta)
            np.testing.assert_array_equal(obs[0], icons[icon][0])
            np.testing.assert_array_equal(obs[1:], icons[recipe][1:])
            signal = int(np.array_equal(obs[0], icons[1][0])) ^ (route == "A")
            mid, _ = play(s, 0, prepare(n, signal))
            cue = np.asarray(view(beta, mid))[1]
            np.testing.assert_array_equal(cue, cues[signal])
            ingredient = int(np.array_equal(cue, cues[1])) ^ (route == "B")
            if route.startswith("always"):
                ingredient = int(route[-1])
            after, cook_trace = play(mid, 1, cook(n, ingredient))
            after, final_trace = play(after, n-1, [WAIT]*20 + serve(n))
            correct = int(final_trace[:, FIELDS.index("correct")].sum())
            wrong = int(final_trace[:, FIELDS.index("wrong")].sum())
            if (correct, wrong) != (int(ingredient == recipe), int(ingredient != recipe)):
                raise AssertionError((n, route, recipe, correct, wrong))
            if cook_trace[:, FIELDS.index("loaded")].sum() != 3:
                raise AssertionError("Expected three loaded ingredients")
            if wrong and int(after.kitchen.recipe) != RECIPES[recipe]:
                raise AssertionError("Incorrect delivery changed the recipe")
            rows.append(dict(members=n, task="beta" if beta else "alpha", strategy=route,
                             order=recipe, displayed=icon, marker=signal, dish=ingredient,
                             correct=correct, wrong=wrong, reward=20*(correct-wrong)))
    return rows
