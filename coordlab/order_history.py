"""Expose the existing 19 MEAL kitchens in OvercookedV2 recurrent observation channels."""

import jax.numpy as j

from ._ocv2.common import Agent, DynamicObject, Position, StaticObject
from ._ocv2.overcooked import State
from .history_kitchen import HistoryKitchen
from .order_kitchen import OrderKitchen, RECIPES


def inventory_bits(items):
    return j.select([items == 3, items == 5, items == 9],
                    [DynamicObject.ingredient(0), DynamicObject.PLATE,
                     RECIPES[0] | DynamicObject.COOKED | DynamicObject.PLATE], 0)


class RecurrentHistory(HistoryKitchen):
    num_agents = 3
    delivery_reward = 20.

    def __init__(self, horizon):
        super().__init__(horizon)
        self.observer = OrderKitchen(3, recurrent=True)
        self.obs_shape = self.observer.obs_shape

    def obs(self, board, s):
        # Translate the original MEAL state (including pot readiness) without
        # changing its transition rules or giving any agent a global view.
        tile, _, timer = j.moveaxis(s.maze_map, -1, 0)
        fixtures = board.fixtures
        static = j.where(s.wall_map, StaticObject.WALL, StaticObject.EMPTY)
        for old, new in ((4, StaticObject.INGREDIENT_PILE_BASE),
                         (6, StaticObject.PLATE_PILE), (7, StaticObject.GOAL),
                         (8, StaticObject.POT)):
            static = j.where(fixtures == old, new, static)
        pot = fixtures == 8
        contents = j.where(pot, j.minimum(3, j.maximum(0, 23-timer.astype(j.int32))) * 4,
                           inventory_bits(tile))
        contents = j.where(pot & (timer == 0), contents | DynamicObject.COOKED, contents)
        cooking = j.where(pot & (timer <= 20), timer, 0)
        # Native observations have separate egocentric layers for self/others,
        # ingredients, fixtures, and recipe. Historical maps use only onion.
        x, y = s.agent_pos.T
        agents = Agent(pos=Position(x=x.astype(j.int32), y=y.astype(j.int32)),
                       dir=s.agent_dir_idx, inventory=inventory_bits(s.agent_inv))
        state = State(agents=agents, grid=j.stack((static, contents, cooking), axis=-1),
                      time=s.time, terminal=s.terminal, recipe=j.int32(RECIPES[0]),
                      new_correct_delivery=j.array(False), ingredient_permutations=None)
        views = self.observer.kernel.get_obs(state)
        return j.stack([views[a] for a in self.observer.kernel.agents]).astype(j.uint8)

    def step(self, board, s, action):
        # The recurrent policy uses the original OvercookedV2 action order.
        action = j.array([2, 1, 3, 0, 4, 5])[action]
        after, ds, _, events = super().step(board, s, action)
        target = s.agent_pos.astype(j.int32) + s.agent_dir
        x, y = target.T
        at_pot = board.fixtures[y, x] == 8
        # Preserve the historical kitchen's shaping terms, now credited to the
        # individual learner performing the operation.
        loaded = (s.agent_inv == 3) & (after.agent_inv == 1) & at_pot
        plated = (s.agent_inv == 5) & (after.agent_inv == 9)
        return after, ds, 3.*loaded + 5.*plated, events

