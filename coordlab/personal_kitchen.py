
"""The six single-member tests reuse the team network and observation channels."""

from typing import NamedTuple

import jax
import jax.numpy as j

from .observations import OBS_SIZE
from .v2_kitchen import EAST, INTERACT, LOWER, UPPER, WAIT, WEST, V2Kitchen, panel_side


class SkillState(NamedTuple):
    base: object
    member: j.ndarray
    target: j.ndarray
    variant: j.ndarray
    ended: j.ndarray
    success: j.ndarray
    wrong: j.ndarray

    @property
    def time(self):
        return self.base.time


class PersonalKitchen:
    obs_size = OBS_SIZE
    delivery_reward = 1.0

    def __init__(self):
        self.team = V2Kitchen()

    @staticmethod
    def arena(board):
        return j.array([0, 0, 1, board[2], board[3]]) if board.shape[0] == 4 else j.array([0, 0, 1])

    def reset(self, board, key):
        return self.start_case(board, key, jax.random.randint(key, (), 0, 2))

    def start_case(self, board, key, case):
        member, variant = board[:2]
        base = self.team.reset(board, key)
        # The episode cue uses the same feature slot in either mirrored case.
        target = j.where(variant == 0, 1 - case, case)
        base = base._replace(
            row=base.row.at[member].set(j.where(
                member == 2, self.team.geometry(self.arena(board))[0], 2 + 4 * case
            )),
            holding=base.holding.at[0].set((member == 0).astype(j.int32)),
            cooking=j.where(member == 2, 4 + 4 * case, 0),
            onions=j.where(member == 2, 3, 0),
        )
        zero = j.array(False)
        return SkillState(base, member, target, variant, zero, zero, zero)

    def obs(self, board, s):
        # Both counters contain an onion for B; A starts with one onion in hand.
        base = s.base._replace(
            phase=j.int32(3), ingredient=j.where(s.member == 1, 0, -1),
            ready=j.full(2, -1),
        )
        x = self.team.obs(self.arena(board), base)
        cue = j.where(s.member == 2, j.where(s.variant == 0, 1.0, -1.0),
                      j.where(s.target == 0, -0.5, 0.5))
        return x.at[s.member, -1].set(j.where(s.variant == 2, 0, cue))

    @staticmethod
    def done(s):
        return s.ended

    @staticmethod
    def forced_wait(s):
        return (j.arange(3) != s.member) | s.ended

    def step(self, board, s, action):
        base = s.base
        pot, plate_row, goal = self.team.geometry(self.arena(board))
        i = s.member
        act = j.where(s.ended, WAIT, action[i])
        direction = j.where(act < 4, act, base.direction[i])
        y = j.clip(base.row[i] + (act == 1) - (act == 0), UPPER, LOWER)
        side = panel_side(y)
        interact = act == INTERACT
        inv = base.holding[i]
        put = (i == 0) & interact & (direction == EAST) & (side >= 0)
        collect = (i == 1) & interact & (direction == WEST) & (side >= 0) & (inv == 0)
        load = (i == 1) & interact & (direction == EAST) & (y == pot) & (inv == 1)
        plate = (i == 2) & interact & (direction == EAST) & (y == plate_row) & (inv == 0)
        plate_ok = (s.variant == 2) | ((base.cooking == 0) == (s.variant == 0))
        scoop = ((i == 2) & interact & (direction == WEST) & (y == pot)
                 & (inv == 2) & (base.cooking == 0))
        serve = (i == 2) & interact & (direction == EAST) & (y == goal) & (inv == 3)
        wrong = ((put | collect) & (side != s.target) & (s.variant != 2)) | (plate & ~plate_ok)
        success = (put & ((side == s.target) | (s.variant == 2))) | load | serve
        holding = j.where(collect, 1, j.where(plate, 2, j.where(scoop, 3, inv)))
        now = base.time + 1
        ended = success | wrong | (now >= j.where(i == 2, 32, 16))
        nxt = base._replace(
            row=base.row.at[i].set(y), direction=base.direction.at[i].set(direction),
            holding=base.holding.at[i].set(holding), time=now,
            cooking=j.maximum(base.cooking - 1, 0),
        )
        ns = SkillState(nxt, i, s.target, s.variant, ended, success, wrong)
        ns = jax.lax.cond(s.ended, lambda: s, lambda: ns)
        return ns, j.zeros(3, j.int32).at[i].set(success), j.float32(0), j.zeros(1, j.int32)
