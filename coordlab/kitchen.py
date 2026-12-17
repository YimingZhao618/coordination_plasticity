"""Custom three-lane experiment on the vendored MEAL transition kernel."""

from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

from ._meal.env.overcooked.common import DIR_TO_VEC
from ._meal.env.overcooked.overcooked_env import Overcooked, State
from .protocol import target

FIELDS = (
    "onion",
    "pass",
    "receive",
    "load",
    "plate",
    "scoop",
    "deliver",
    "stay",
    "immobile",
    "blocked",
    "interact",
)


class Board(NamedTuple):
    initial: State
    spec: j.ndarray
    hatch: j.ndarray


def layout(m):
    grid = "".join(m.drawing())

    def indices(chars):
        return j.array([i for i, x in enumerate(grid) if x in chars], j.int32)

    return {
        "wall_idx": indices("#TOPLG"),
        "agent_idx": indices("ABC"),
        "onion_pile_idx": indices("O"),
        "goal_idx": indices("G"),
        "pot_idx": indices("P"),
        "plate_pile_idx": indices("L"),
    }


def front(s):
    f = s.agent_pos.astype(j.int32) + s.agent_dir
    return f[:, 1], f[:, 0]


def reference(board, s, style):
    """From the live state, choose a destination row and direction, then interact."""
    high, o, g, t, p, end = board.spec
    inv = s.agent_inv
    y = s.agent_pos[:, 1].astype(j.int32)
    plate_row = j.where(end == 0, 1, 3)
    plate_dir = j.where(end == 0, 0, 1)
    # A passes ingredients, B loads the shared pot, C collects and delivers.
    a_empty, b_empty, c_empty = inv == 1
    rows = j.array(
        [
            j.where(a_empty, o, t),
            j.where(b_empty, t, p),
            j.where(c_empty, plate_row, j.where(inv[2] == 5, p, g)),
        ]
    )
    dirs = j.array(
        [
            j.where(a_empty, 3, 2),
            j.where(b_empty, 3, 2),
            j.where(c_empty, plate_dir, j.where(inv[2] == 5, 3, 2)),
        ]
    )
    # In parallel lanes everyone has independent resources.
    lane_x = j.array([1, 3, 5])
    plate_dir = (s.maze_map[0, lane_x, 0] != 6).astype(j.int32)
    plate_row = 1 + 2 * plate_dir
    pot_status = s.maze_map[4 - plate_dir * 4, lane_x, 2]
    get_plate = (inv == 1) & (pot_status <= s.pot_full_status)
    weak_y = j.where(
        inv == 1, j.where(get_plate, plate_row, o), j.where(inv == 9, g, 4 - plate_row)
    )
    weak_dir = j.where(
        inv == 1, j.where(get_plate, plate_dir, 3), j.where(inv == 9, 2, 1 - plate_dir)
    )
    row = j.where(high, rows, weak_y)
    direction = j.where(high, dirs, weak_dir)
    act = j.where(
        y != row,
        j.where(y > row, 0, 1),
        j.where(s.agent_dir_idx == direction, 5, direction),
    )
    # Second reference waits for full pot before fetching plate; cadence differs.
    wait2 = (
        (high == 1)
        & (j.arange(3) == 2)
        & c_empty
        & (s.maze_map[p, 4, 2] > s.pot_full_status)
    )
    pause = j.where(
        style == 1,
        (s.time + j.arange(3)) % 3 == 0,
        wait2 | ((s.time + 2 * j.arange(3)) % 4 < 2),
    )
    return j.where(pause, 4, act)


def actions_for(board, s, proposal, live, delivered, style, cap):
    fixed = reference(board, s, style)
    # Low solo: both helpers work until they reach a serving opportunity after
    # exhausting their joint allowance. Enforce the cap even on simultaneous actions.
    fy, fx = front(s)
    goal = s.maze_map[fy, fx, 0] == 7
    attempts = (~live) & goal & (s.agent_inv == 9) & (fixed == 5)
    used = j.sum(j.where(live, 0, delivered))
    deny = (board.spec[0] == 0) & attempts & (used + j.cumsum(attempts) > cap)
    return j.where(live, proposal, j.where(deny, 4, fixed))


class Kitchen:
    def __init__(self, horizon):
        self.horizon = horizon

        def make(data):
            return Overcooked(
                layout=dict(data, height=5, width=7),
                num_agents=3,
                max_pots=3,
                max_goals=3,
                max_steps=horizon,
            )

        self.env = make(layout(target(0, "high")))
        self._template = jax.jit(
            lambda data: make(data).reset(jax.random.PRNGKey(0))[1]
        )

        self.board = lru_cache(maxsize=128)(self._board)

    def _board(self, m):
        t = self._template(layout(m))
        # Preserve concrete scalar dtypes across a Flax checkpoint round-trip.
        t = t.replace(
            pot_empty_status=j.asarray(t.pot_empty_status, j.uint8),
            pot_full_status=j.asarray(t.pot_full_status, j.uint8),
            max_onions_in_pot=j.asarray(t.max_onions_in_pot, j.uint8),
            time=j.asarray(t.time, j.int32),
            task_id=j.asarray(t.task_id, j.int32),
        )
        hatch = j.array([[c == "T" for c in line] for line in m.drawing()])
        return Board(
            t,
            j.array(
                [m.level == "high", m.onion, m.goal, m.hatch, m.pot, m.plate], j.int32
            ),
            hatch,
        )

    def reset(self, board, key):
        return self.orient(board, jax.random.randint(key, (3,), 0, 4))

    @staticmethod
    def orient(board, d):
        s = board.initial
        x, y = s.agent_pos.T
        return s.replace(
            agent_dir_idx=d,
            agent_dir=DIR_TO_VEC[d],
            maze_map=s.maze_map.at[y, x, 2].set(d.astype(j.uint8)),
        )

    def obs(self, board, s):
        v = j.stack(list(self.env.get_obs(s).values()))
        ht = j.broadcast_to(board.hatch[None, :, :, None], (3, 5, 7, 1))
        return j.concatenate([v, ht], axis=-1).reshape(3, -1).astype(j.float32)

    def step(self, board, s, a):
        y, x = front(s)
        obj = s.maze_map[y, x, 0]
        # Disable ordinary countertops. Only the visible T can exchange objects.
        a_eff = j.where((a == 5) & (obj == 2) & (~board.hatch[y, x]), 4, a)
        ns, _, _, served = self.env.step_agents(jax.random.PRNGKey(0), s, a_eff)
        # Return unused items to the pile so an early plate cannot deadlock a lane.
        give_back = (a_eff == 5) & (
            ((s.agent_inv == 5) & (obj == 6)) | ((s.agent_inv == 3) & (obj == 4))
        )
        ns = ns.replace(time=s.time + 1, agent_inv=j.where(give_back, 1, ns.agent_inv))
        i, k = s.agent_inv, ns.agent_inv
        stationary = (s.agent_pos == ns.agent_pos).all(-1)
        events = j.stack(
            [
                (k == 3) & (obj == 4) & (i == 1),
                (i == 3) & (k == 1) & (obj == 2),
                (i == 1) & (k == 3) & (obj == 3),
                (i == 3) & (k == 1) & (obj == 8),
                (i == 1) & (k == 5),
                (i == 5) & (k == 9),
                served > 0,
                a == 4,
                stationary,
                stationary & (a < 4) & (s.agent_dir_idx == a),
                a == 5,
            ],
            axis=-1,
        )
        # A may place and B may collect within a single tick (A,B,C order).
        events = events.at[:, 2].set((i == 1) & (k == 3) & board.hatch[y, x])
        bonus = 3.0 * events[:, 3].sum() + 5.0 * events[:, 5].sum()
        return ns, served.astype(j.int32), bonus, events.astype(j.int32)

    def replay(self, board, dirs, actions):
        def tick(s, a):
            nxt, delivered, _, ev = self.step(board, s, a)
            return nxt, (nxt.agent_pos, nxt.agent_inv, nxt.maze_map, delivered, ev)

        return jax.lax.scan(tick, self.orient(board, dirs), actions)[1]

    def scripted(self, board, active, style, controlled, cap):
        def tick(carry, _):
            s, delivered = carry
            script = reference(board, s, style)
            helper = actions_for(
                board, s, j.full((3,), 4), active, delivered, style, cap
            )
            act = j.where(controlled, helper, j.where(active, script, 4))
            ns, ds, _, ev = self.step(board, s, act)
            return (ns, delivered + ds), (act, ev)

        initial = self.reset(board, jax.random.PRNGKey(41))
        (_, ds), (acts, events) = jax.lax.scan(
            tick, (initial, j.zeros(3, j.int32)), None, length=self.horizon
        )
        return ds, acts, events.sum(0), initial.agent_dir_idx


def audit(c, directory):
    """Deterministic protocol checks. No model training or scientific estimates."""
    directory.mkdir(parents=True, exist_ok=True)
    env = Kitchen(c.horizon)
    run = jax.jit(env.scripted)
    replay = jax.jit(env.replay)
    out = {}
    for pair in c.pairs:
        for kind in ("high", "low"):
            m = target(pair, kind)
            b = env.board(m)
            cases = {"all": (np.ones(3, bool), False)}
            for i, agent in enumerate("ABC"):
                cases["stop_" + agent] = (np.arange(3) != i, False)
                if kind == "low":
                    cases["only_" + agent] = (np.arange(3) == i, False)
                    cases["cap_" + agent] = (np.arange(3) == i, True)
            counts = {}
            for name, (active, controlled) in cases.items():
                ds, acts, ev, dirs = map(
                    np.asarray, run(b, active, c.reference, controlled, c.low_ref_cap)
                )
                n = int(ds.sum())
                counts[name] = n
                if controlled:
                    good = n <= c.low_ref_cap and ds[active].sum() == 0
                elif kind == "high" and name.startswith("stop"):
                    good = n == 0
                else:
                    good = n >= c.orders
                if not good:
                    raise RuntimeError(f"Map check failed {pair}/{kind}/{name}: {ds}")
                if name == "all":
                    pos, inv, maze, d2, ev2 = map(np.asarray, replay(b, dirs, acts))
                    np.testing.assert_array_equal(d2.sum(0), ds)
                    np.testing.assert_array_equal(ev2.sum(0), ev)
                    np.savez_compressed(
                        directory / f"map{pair}_{kind}.npz",
                        actions=acts,
                        dirs=dirs,
                        positions=pos,
                        inventories=inv,
                        maze=maze,
                        delivered=d2,
                    )
            out[f"{pair}_{kind}"] = {"layout": m.json(), "orders": counts}
            print(kind, *m.drawing(), counts, sep="\n", flush=True)
    return out
