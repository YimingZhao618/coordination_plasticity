
"""V2: simultaneous transfers with private preparation conditions."""

from typing import NamedTuple

import jax
import jax.numpy as j

from .observations import OBS_SIZE, encode
from .v2_protocol import REWARD_MODES

UP, DOWN, EAST, WEST, WAIT, INTERACT = range(6)
PREPARE, TRANSFER, CLEAN, LOAD = range(4)
UPPER, LOWER = 1, 7
CENTER = 4
LANES = (1, 3, 5)
HORIZON = 400

DRAWING = (
    "#######",
    "#.T.#.L",
    "O.#.#.#",
    "#.#.#.#",
    "#A#BPC#",
    "#.#.#.#",
    "O.#.#.#",
    "#.T.#.G",
    "#######",
)

# A transfer record is emitted on every tick, including the tick that loads the pot.
TRACE_FIELDS = (
    "started", "loaded", "age", "ready_a", "ready_b",
    "first_move_a", "first_move_b", "first_arrival_a", "first_arrival_b",
    "first_side_a", "first_side_b", "pickup_side", "cleaning",
    "reroute_a", "reroute_b", "replaced_onion", "first_drop", "soup_ready", "scooped",
    "onion_taken", "first_placed", "accepted", "plate_taken", "useful_plate",
)

SCRIPT_NAMES = (
    "fixed_upper", "fixed_lower", "alternate", "own_ready",
    "follow_a", "follow_b", "follow_first", "both_wait",
)


class State(NamedTuple):
    time: j.ndarray
    row: j.ndarray
    direction: j.ndarray
    holding: j.ndarray
    onions: j.ndarray
    cooking: j.ndarray
    phase: j.ndarray
    source: j.ndarray
    ready: j.ndarray
    ingredient: j.ndarray
    key: j.ndarray
    round_id: j.ndarray
    began: j.ndarray
    lock: j.ndarray
    clean_left: j.ndarray
    cleaning: j.ndarray
    first_move: j.ndarray
    first_arrival: j.ndarray
    first_side: j.ndarray
    last_side: j.ndarray
    pickup_side: j.ndarray
    reroute: j.ndarray
    replaced_onion: j.ndarray
    first_drop: j.ndarray


def side_row(side):
    return j.where(side == 0, UPPER, LOWER)


def panel_side(row):
    return j.where(row == UPPER, 0, j.where(row == LOWER, 1, -1))


def navigate(row, direction, goal, facing):
    return j.where(
        row < goal, DOWN,
        j.where(row > goal, UP, j.where(direction == facing, INTERACT, facing)),
    )


class V2Kitchen:
    obs_size = OBS_SIZE
    # All are single-tick events, not state flags or cumulative counters.
    event_names = ("onion_taken", "started", "first_placed", "accepted", "loaded",
                   "soup_ready", "plate_taken", "useful_plate", "scooped")
    event_indices = tuple(TRACE_FIELDS.index(name) for name in event_names)

    def reset(self, board, key):
        del board
        key, source_key = jax.random.split(key)
        pair = j.zeros(2, j.int32)
        unset = pair - 1
        return State(
            j.int32(0), j.full(3, CENTER, j.int32), j.array([EAST, WEST, WEST]),
            j.zeros(3, j.int32), j.int32(0), j.int32(0), j.int32(PREPARE),
            jax.random.randint(source_key, (), 0, 2), unset, j.int32(-1), key,
            j.int32(-1), j.int32(0), pair, j.int32(0), j.int32(0),
            unset, unset, unset, unset, j.int32(-1), pair, j.int32(0), j.int32(-1),
        )

    def _begin(self, s, ready):
        pair = j.zeros(2, j.int32)
        unset = pair - 1
        return s._replace(
            phase=j.int32(TRANSFER), ready=ready, round_id=s.round_id + 1,
            began=s.time, lock=pair, first_move=unset, first_arrival=unset,
            first_side=unset, last_side=unset, pickup_side=j.int32(-1),
            cleaning=j.int32(0), reroute=pair, replaced_onion=j.int32(0), first_drop=j.int32(-1),
        )

    def standard(self, board, key, ready):
        return self._begin(self.reset(board, key)._replace(
            holding=j.array([1, 0, 0], j.int32)
        ), ready)

    @staticmethod
    def geometry(board):
        return (board[3], j.where(board[4], LOWER, UPPER),
                j.where(board[4], UPPER, LOWER)) if board.shape[0] >= 5 else (
                    CENTER, UPPER, LOWER
                )

    def obs(self, board, s):
        pot, plate, goal = self.geometry(board)
        prep = s.phase == PREPARE
        first_tick = (s.phase == TRANSFER) & (s.time == s.began)
        rows = s.row.at[0].set(j.where(prep, CENTER, s.row[0]))
        dirs = s.direction.at[0].set(j.where(prep | first_tick, EAST, s.direction[0]))
        dirs = dirs.at[1].set(j.where(first_tick, WEST, s.direction[1]))
        walls = j.ones((9, 7), bool).at[1:8, j.array(LANES)].set(False)
        counter = j.zeros((9, 7), bool).at[j.array([1, 7]), 2].set(True)
        tiles = j.where(walls, 2, 1).at[j.array([2, 6]), 0].set(4)
        tiles = tiles.at[pot, 4].set(8).at[plate, 6].set(6).at[goal, 6].set(7)
        # In the linked condition, either counter exposes the same item.
        linked = board[2] if board.shape[0] >= 3 else False
        upper = (s.ingredient == 0) | (linked & (s.ingredient >= 0))
        lower = (s.ingredient == 1) | (linked & (s.ingredient >= 0))
        tiles = tiles.at[UPPER, 2].set(j.where(upper, 3, 2))
        tiles = tiles.at[LOWER, 2].set(j.where(lower, 3, 2))
        progress = j.zeros((9, 7)).at[pot, 4].set(
            j.where(s.onions == 3, s.cooking, 23 - s.onions) / 23.0
        )
        allowed = j.zeros((3, 9, 7), bool)
        # Only A sees the currently dispensing tile. Keep B and C blind to
        # the source and to A's pre-transfer route. No suggested counter.
        allowed = allowed.at[0, j.array([2, 6]), 0].set(
            prep & (s.holding[0] == 0) & (j.arange(2) == s.source)
        )
        allowed = allowed.at[:2, j.array([1, 7]), 2].set(True)
        allowed = allowed.at[1:, pot, 4].set(True)
        allowed = allowed.at[2, plate, 6].set(True).at[2, goal, 6].set(True)
        position = j.stack((j.array(LANES), rows), axis=-1)
        return encode(
            tiles, walls, counter, progress, position, dirs, s.holding, allowed,
            j.array([s.ready[0], s.ready[1], -1]),
            j.array([s.lock[0] / 6, (s.lock[1] + s.clean_left) / 28, 0.0]),
            j.array([j.where(prep, (s.source + 1) / 2.0, 0), 0, 0]),
            j.zeros(3), own_positions=j.stack((j.array(LANES), s.row), axis=-1),
            own_dirs=s.direction,
        )

    def forced_wait(self, s):
        prep = s.phase == PREPARE
        return j.array([
            ((prep & (s.row[0] == CENTER) & (s.holding[0] == 1))
             | (s.phase == CLEAN) | (s.phase == LOAD)),
            (prep & (s.row[1] == CENTER)) | (s.phase == CLEAN),
            False,
        ])

    def step(self, board, s, action):
        pot, plate, goal = self.geometry(board)
        linked = board[2] if board.shape[0] >= 3 else False
        forced = self.forced_wait(s)
        action = j.where(forced, WAIT, action)
        direction = j.where(action < WAIT, action, s.direction)
        intended = j.clip(s.row + (action == DOWN) - (action == UP), UPPER, LOWER)
        row = intended.at[:2].set(j.where(s.lock > 0, s.row[:2], intended[:2]))
        phase = s.phase
        now = s.time + 1
        elapsed = now - s.began
        holding = s.holding

        take = ((phase == PREPARE) & (action[0] == INTERACT) & (direction[0] == WEST)
                & (row[0] == 2 + 4 * s.source) & (holding[0] == 0))
        a_side, b_side = panel_side(row[:2])
        at_a = ((phase == TRANSFER) & (action[0] == INTERACT)
                & (direction[0] == EAST) & (a_side >= 0))
        put = at_a & (holding[0] == 1) & (s.ingredient < 0)
        take_back = at_a & (holding[0] == 0) & (a_side == s.ingredient)
        ingredient = j.where(put, a_side, j.where(take_back, -1, s.ingredient))
        holding = holding.at[0].set(j.where(take | take_back, 1, j.where(put, 0, holding[0])))
        pickup = ((phase == TRANSFER) & (action[1] == INTERACT)
                  & (direction[1] == WEST) & (b_side >= 0)
                  & (ingredient >= 0) & ((ingredient == b_side) | linked))
        clean = ((s.ready[0] != ingredient) * board[0] +
                 (s.ready[1] != b_side) * board[1])
        gained = (pickup & (clean == 0)) | ((phase == CLEAN) & (s.clean_left == 1))
        clean_left = j.where(pickup, clean, j.maximum(s.clean_left - 1, 0))
        holding = holding.at[1].set(j.where(gained, 1, holding[1]))
        ingredient = j.where(pickup, -1, ingredient)
        loaded = ((phase == LOAD) & (action[1] == INTERACT) & (direction[1] == EAST)
                  & (row[1] == pot) & (s.onions < 3))
        holding = holding.at[1].set(j.where(loaded, 0, holding[1]))
        get_plate = ((action[2] == INTERACT) & (direction[2] == EAST)
                     & (row[2] == plate) & (s.holding[2] == 0))
        scoop = ((action[2] == INTERACT) & (direction[2] == WEST) & (row[2] == pot)
                 & (s.holding[2] == 2) & (s.onions == 3) & (s.cooking == 0))
        serve = ((action[2] == INTERACT) & (direction[2] == EAST)
                 & (row[2] == goal) & (s.holding[2] == 3))
        holding = holding.at[2].set(j.where(
            serve, 0, j.where(scoop, 3, j.where(get_plate, 2, holding[2]))
        ))
        onions = j.where(scoop, 0, s.onions + loaded)
        cooking = j.where(loaded & (onions == 3), 20, j.maximum(s.cooking - 1, 0))

        side = panel_side(row[:2])
        previous_side = panel_side(s.row[:2])
        arrival = (phase == TRANSFER) & (side >= 0) & (previous_side != side)
        first = arrival & (s.first_arrival < 0)
        reroute = s.reroute + (arrival & (s.last_side >= 0) & (s.last_side != side))
        # The earlier arrival locks. A later arrival while the other is at the same
        # counter can interact immediately. Both lock when arriving at opposite ends.
        first_lock = first & ((s.first_arrival[::-1] < 0) | (side != side[::-1]))
        lock = j.where(first_lock, 6, j.maximum(s.lock - 1, 0))
        lock = j.where(gained, 0, lock)
        phase_next = j.where(loaded, PREPARE, j.where(
            gained, LOAD, j.where(pickup, CLEAN, phase)
        ))
        next_key, draw_key = jax.random.split(s.key)
        starts = ((phase_next == PREPARE) & (holding[0] == 1)
                  & (row[0] == CENTER) & (row[1] == CENTER) & (onions < 3))
        source = jax.random.randint(draw_key, (), 0, 2)
        # Draw from an episode-local stream independent of policy sampling and timing.
        tray_key = jax.random.fold_in(s.key, 1)
        ready = jax.random.randint(tray_key, (2,), 0, 2)

        ns = s._replace(
            time=now, row=row, direction=direction, holding=holding, onions=onions,
            cooking=cooking, phase=phase_next, ingredient=ingredient, lock=lock,
            clean_left=clean_left, cleaning=j.where(pickup, clean, s.cleaning),
            first_move=j.where(
                (phase == TRANSFER) & (s.first_move < 0) & (row[:2] != s.row[:2]),
                elapsed, s.first_move,
            ),
            first_arrival=j.where(first, elapsed, s.first_arrival),
            first_side=j.where(first, side, s.first_side),
            last_side=j.where(arrival, side, s.last_side),
            pickup_side=j.where(pickup, b_side, s.pickup_side),
            reroute=reroute, replaced_onion=s.replaced_onion + take_back,
            first_drop=j.where(put & (s.first_drop < 0), a_side, s.first_drop),
            source=j.where(loaded, source, s.source),
            key=j.where(loaded, next_key, s.key),
        )
        ns = jax.lax.cond(starts, lambda st: self._begin(st, ready), lambda st: st, ns)
        # MEAL processes B before C. In V2 only C can carry a plate and
        # counters only accept onions, so usefulness reduces to a nonempty pot.
        useful_plate = get_plate & (onions > 0)
        first_put = put & (s.first_drop < 0)
        mode = board[5] if board.shape[0] >= 6 else REWARD_MODES["meal"]
        bonus = 3.0 * loaded + 5.0 * scoop
        bonus += j.where(mode == REWARD_MODES["meal"], 3.0 * useful_plate, 0.0)
        # The earlier pilot credited only the first placement of each onion.
        progress = take.astype(j.float32) + starts + first_put + pickup + get_plate
        bonus += j.where(mode == REWARD_MODES["progress"], progress, 0.0)
        data = j.concatenate((
            j.array([starts, loaded, j.where(starts, 0, elapsed)], j.int32), ns.ready,
            ns.first_move, ns.first_arrival, ns.first_side,
            j.array([ns.pickup_side, ns.cleaning]), ns.reroute,
            j.array([ns.replaced_onion, ns.first_drop, (s.cooking == 1), scoop]),
            j.array([take, first_put, pickup, get_plate, useful_plate], j.int32),
        ))
        return ns, j.array([0, 0, serve], j.int32), bonus, data

    def script(self, s, mode, board=None):
        """Each scripted member uses its own tray and public positions."""
        pot, plate, goal = self.geometry(board) if board is not None else (CENTER, UPPER, LOWER)
        a, b, c = s.row
        inv_a, inv_b, inv_c = s.holding
        y = s.row[:2]
        own = s.ready
        other_y = y[::-1]
        other = j.where(other_y < CENTER, 0, j.where(other_y > CENTER, 1, -1))
        # If two arrival targets disagree, recover after the lock using either
        # the leader's route or the visible item, depending on the script.
        item = s.ingredient
        follow_a = j.array([own[0], other[1]])
        follow_b = j.array([other[0], own[1]])
        follow_first = j.where(
            (y == CENTER) & (other >= 0), other,
            j.where(y == CENTER, own, (y > CENTER).astype(j.int32)),
        )
        # Deterministic tie break: A sets direction on the first tick.
        follow_first = follow_first.at[1].set(j.where(
            (s.time == s.began) & (y[1] == CENTER), -1, follow_first[1]
        ))
        goals = j.stack((
            j.zeros(2, j.int32), j.ones(2, j.int32),
            j.full(2, s.round_id % 2, j.int32), own,
            follow_a, follow_b, follow_first,
            j.where(other >= 0, other, -1),
        ))[mode]
        # Retain one's side after first walking off center. Recovery by B can
        # use a visible placed onion if it could not complete the first attempt.
        linked = board[2] if board is not None and board.shape[0] >= 3 else False
        recover = (~j.asarray(linked)) & ((mode == 3) | (mode == 6) | (mode == 7))
        goals = goals.at[1].set(j.where(
            recover & (item >= 0) & (s.lock[1] == 0), item, goals[1]
        ))
        actions = j.where(
            goals >= 0, navigate(y, s.direction[:2], side_row(goals), j.array([EAST, WEST])),
            WAIT,
        )
        actions = actions.at[0].set(j.where(
            s.phase == PREPARE,
            j.where(inv_a == 0, navigate(a, s.direction[0], 2 + 4 * s.source, WEST),
                    j.where(a == CENTER, WAIT, j.where(a > CENTER, UP, DOWN))),
            j.where((s.phase == TRANSFER) & (inv_a == 1), actions[0], WAIT),
        ))
        actions = actions.at[1].set(j.where(
            inv_b == 1, navigate(b, s.direction[1], pot, EAST),
            j.where(s.phase == TRANSFER, actions[1], j.where(
                (s.phase == PREPARE) & (b != CENTER), j.where(b < CENTER, DOWN, UP), WAIT
            )),
        ))
        c_action = navigate(
            c, s.direction[2], j.where(inv_c == 0, plate, j.where(inv_c == 2, pot, goal)),
            j.where(inv_c == 2, WEST, EAST),
        )
        return j.concatenate((actions, c_action[None]))
