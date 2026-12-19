"""OvercookedV2 order displays: original two-player map and a three-role variant."""

from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

from ._ocv2.common import Actions, DynamicObject, StaticObject
from ._ocv2.layouts import Layout
from ._ocv2.overcooked import OvercookedV2, State
from ._ocv2.settings import DELIVERY_REWARD, POT_COOK_TIME
from .observations import HEIGHT, OBS_SIZE, WIDTH, encode

# OvercookedV2 notation: A is a spawn, B a bowl, X the serving station.
# Agent slots are determined by the left-to-right order of the three spawns.
THREE = """
WWWWWWW
W2W0WWW
W W W B
W W W W
RAWAPAW
W W W W
W W W X
W2W1WWW
WWWWWWW
"""
RECIPES = (3 * DynamicObject.ingredient(0), 3 * DynamicObject.ingredient(1))
# Engine action order is north, south, east, west, wait, interact.
MOVES = (Actions.up, Actions.down, Actions.right, Actions.left, Actions.stay, Actions.interact)
FIELDS = ("recipe", "correct", "wrong", "dish", "loaded", "first_ingredient",
          "scoop", "signal_row", "marker", "ingredient_taken")


class OrderState(NamedTuple):
    time: j.ndarray
    kitchen: State
    key: j.ndarray


class OrderKitchen:
    delivery_reward = float(DELIVERY_REWARD)

    def __init__(self, members, random_positions=True, *, recurrent=False):
        if members not in (2, 3):
            raise ValueError("Expected two or three agents")
        self.num_agents = members
        self.recurrent = recurrent
        layout = "test_time_simple" if members == 2 else Layout.from_string(
            THREE, possible_recipes=[[0, 0, 0], [1, 1, 1]])
        self.kernel = OvercookedV2(
            layout, max_steps=400, agent_view_size=2, random_agent_positions=random_positions,
            negative_rewards=True, sample_recipe_on_delivery=True, indicate_successful_delivery=True,
        )
        self.obs_shape = self.kernel.obs_shape
        self.obs_size = int(np.prod(self.kernel.obs_shape)) if members == 2 else OBS_SIZE
        self.pot = (2, 4) if members == 2 else (4, 4)
        self.marker = (1, 3) if members == 2 else (2, 2)

    def reset(self, board, key):
        start, stream = jax.random.split(key)
        _, s = self.kernel.reset(start)
        return OrderState(j.int32(0), s, stream)

    def forced_wait(self, state):
        return j.zeros(self.num_agents, bool)

    def obs(self, board, state):
        # Reverse only the indicator in beta. The physical order, pot, scoring
        # and resampling all use the true recipe in step_agents.
        s = state.kitchen
        icon = j.where(board, sum(RECIPES) - s.recipe, s.recipe)
        if self.num_agents == 2 or self.recurrent:
            views = self.kernel.get_obs(s.replace(recipe=icon))
            obs = j.stack([views[a] for a in self.kernel.agents])
            if self.recurrent:
                return obs.astype(j.uint8)
            return obs.reshape(self.num_agents, -1).astype(j.float32)
        return self._three_obs(s, icon)

    @staticmethod
    def _three_obs(s, icon):
        # Keep the history kitchen's global pixel coordinates and 19+10 channel
        # format. Apply a radius-two field of view separately for each cook.
        fixtures, contents, timer = j.moveaxis(s.grid, -1, 0)
        walls = fixtures == StaticObject.WALL
        pot = fixtures == StaticObject.POT
        goal = fixtures == StaticObject.GOAL
        sign = fixtures == StaticObject.RECIPE_INDICATOR
        pile = fixtures >= StaticObject.INGREDIENT_PILE_BASE
        bowl = fixtures == StaticObject.PLATE_PILE
        on_wall = walls & (contents != 0)
        tile = j.select([on_wall, pile, bowl, goal, pot, sign], [3, 4, 6, 7, 8, 9], 0)
        x, y = s.agents.pos.x, s.agents.pos.y
        pos = j.stack((x, y), axis=1)
        inv = s.agents.inventory
        held = j.select([inv == 0, inv == 1, (inv & 2) != 0], [0, 2, 3], 1)
        # Separate ingredient identities on piles, counters, in hands and in the pot.
        types = j.where(pile, fixtures - StaticObject.INGREDIENT_PILE_BASE + 1, 0)
        progress = j.where(pot, j.where(timer > 0, timer / POT_COOK_TIME, 0.), 0.)
        progress = j.where(goal, s.new_correct_delivery, progress)
        progress = j.where(sign, j.where(icon == RECIPES[0], 0.5, 1.), progress)
        progress = j.where(pile, types / 3., progress)
        objects = contents.at[y, x].set(inv)
        codes = ((objects >> 2) & 3) + 4*((objects >> 4) & 3) + 16*((objects >> 6) & 3)
        # The access channel contains visible items here, including partially loaded pots.
        items = j.where(objects == 1, -1., j.where((objects & 2) != 0, -0.5, codes / 12.))
        zeros = j.zeros(3, j.float32)
        raw = encode(tile, fixtures != StaticObject.EMPTY, walls, progress, pos, s.agents.dir,
                     held, j.broadcast_to(items, (3, HEIGHT, WIDTH)), j.full(3, -1),
                     zeros, zeros, zeros)
        yy, xx = j.indices((HEIGHT, WIDTH))
        visible = ((j.abs(xx - x[:, None, None]) <= 2) & (j.abs(yy - y[:, None, None]) <= 2))
        pixels = raw[:, :-10].reshape(3, HEIGHT, WIDTH, 19)
        pixels = j.where(visible[..., None], pixels, 0.)
        return j.concatenate((pixels.reshape(3, -1), raw[:, -10:]), axis=-1)

    def step(self, board, state, actions):
        s = state.kitchen
        nxt, rng = jax.random.split(state.key)
        native_actions = self.kernel.action_set[actions] if self.recurrent else j.array(MOVES)[actions]
        after, reward, shaped = self.kernel.step_agents(rng, s, native_actions)
        time = state.time + 1
        after = after.replace(time=time, terminal=time >= self.kernel.max_steps)
        # Signed net deliveries are used only by the IPPO training reward.
        net = j.zeros(self.num_agents, j.int32).at[-1].set(j.sign(reward).astype(j.int32))
        old_pot = s.grid[self.pot][1]
        new_pot = after.grid[self.pot][1]
        brought = s.agents.inventory[1]
        loaded = (new_pot >> 2) > (old_pot >> 2)
        first = loaded & (old_pot == 0)
        dish = s.agents.inventory[-1] & ~3
        dish_id = j.where(dish == RECIPES[0], 0, j.where(dish == RECIPES[1], 1, 2))
        taken = (brought == 0) & DynamicObject.is_ingredient(after.agents.inventory[1])
        events = j.array([
            s.recipe == RECIPES[1], reward > 0, reward < 0,
            j.where(reward != 0, dish_id, -1), loaded,
            j.where(first, j.where(brought == 4, 0, j.where(brought == 16, 1, 2)), -1),
            (old_pot & 2 != 0) & (new_pot == 0), s.agents.pos.y[0],
            s.grid[self.marker][1] != 0, taken,
        ], j.int32)
        return OrderState(time, after, nxt), net, shaped if self.recurrent else shaped.sum(), events
