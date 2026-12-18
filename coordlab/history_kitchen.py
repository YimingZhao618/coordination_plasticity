
"""History maps use the MEAL transition kernel and the shared V2 observation."""

from collections import deque
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

from ._meal.env.overcooked.common import DIR_TO_VEC
from ._meal.env.overcooked.overcooked_env import Overcooked
from .observations import HEIGHT, WIDTH, OBS_SIZE, encode

ITEMS = {"O": 4, "P": 8, "L": 6, "G": 7, "T": 2}
DIRECTIONS = ((0, -1), (0, 1), (1, 0), (-1, 0))


class HistoryBoard(NamedTuple):
    initial: object
    fixtures: j.ndarray
    accessible: j.ndarray
    script: j.ndarray
    family: j.ndarray


def path_table(floor, devices):
    """For each floor position, find a legal first move toward a device."""
    out = np.full((HEIGHT, WIDTH, 4), 4, np.int32)
    goals = {}
    for tx, ty in devices:
        for d, (dx, dy) in enumerate(DIRECTIONS):
            pos = (tx - dx, ty - dy)
            if pos in floor:
                goals[pos] = d
    if not goals:
        return out
    dist = dict.fromkeys(goals, 0)
    queue = deque(goals)
    while queue:
        x, y = queue.popleft()
        for dx, dy in DIRECTIONS:
            other = (x + dx, y + dy)
            if other in floor and other not in dist:
                dist[other] = dist[x, y] + 1
                queue.append(other)
    for (x, y), n in dist.items():
        if n == 0:
            d = goals[x, y]
            out[y, x] = d
            out[y, x, d] = 5
        else:
            for d, (dx, dy) in enumerate(DIRECTIONS):
                if dist.get((x + dx, y + dy)) == n - 1:
                    out[y, x] = d
                    break
    return out


class HistoryKitchen:
    obs_size = OBS_SIZE

    def __init__(self, horizon):
        self.horizon = horizon
        self.kernel = self._kernel({
            "wall_idx": j.array([0]), "agent_idx": j.array([8, 10, 12]),
            **{key: j.array([], j.int32) for key in (
                "goal_idx", "onion_pile_idx", "pot_idx", "plate_pile_idx"
            )},
        })

    def _kernel(self, layout):
        return Overcooked(
            layout=dict(layout, height=HEIGHT, width=WIDTH), num_agents=3,
            max_pots=3, max_goals=3, max_steps=self.horizon,
        )

    def board(self, spec):
        ground = set(spec.floor)
        fixtures = np.zeros((HEIGHT, WIDTH), np.int32)
        access = np.zeros((3, HEIGHT, WIDTH), bool)
        for x, y, code, members in spec.devices:
            if (x, y) in ground or fixtures[y, x]:
                raise ValueError(f"Overlapping objects in {spec.name}: {(x, y)}")
            fixtures[y, x] = ITEMS[code]
            access[list(members), y, x] = True
        data = {
            "wall_idx": j.array([y * WIDTH + x for y in range(HEIGHT) for x in range(WIDTH)
                                 if (x, y) not in ground]),
            "agent_idx": j.array([y * WIDTH + x for x, y in spec.actors]),
        }
        for char, name in (("O", "onion_pile"), ("L", "plate_pile"), ("P", "pot"), ("G", "goal")):
            data[name + "_idx"] = j.array([y * WIDTH + x for x, y, code, _ in spec.devices
                                          if char == code], j.int32)
        initial = self._kernel(data).reset(jax.random.PRNGKey(0))[1]
        initial = initial.replace(
            time=j.int32(0), task_id=j.int32(0), terminal=j.array(False),
            pot_empty_status=j.uint8(23), pot_full_status=j.uint8(20),
            max_onions_in_pot=j.uint8(3),
            agent_pos=initial.agent_pos.astype(j.uint32),
        )
        tables = []
        for member in range(3):
            reachable = ground if spec.family != "shared" else ground - set(
                pos for i, pos in enumerate(spec.actors) if i != member
            )
            targets = [[(x, y) for x, y, k, who in spec.devices if k == code and member in who]
                       for code in "OPLGT"]
            # Relay B receives only at the left counter and delivers soup at the right.
            right = targets[4]
            if spec.family == "relay" and member == 1:
                targets[4] = [pos for pos in right if pos[0] == 2]
                right = [pos for pos in right if pos[0] == 4]
            tables.append(np.stack([path_table(reachable, ends) for ends in (*targets, right)]))
        return HistoryBoard(initial, j.array(fixtures), j.array(access), j.array(tables),
                            j.int32(("independent", "shared", "single", "relay").index(spec.family)))

    def reset(self, board, key):
        direction = jax.random.randint(key, (3,), 0, 4)
        s = board.initial
        x, y = s.agent_pos.T
        return s.replace(agent_dir_idx=direction, agent_dir=DIR_TO_VEC[direction],
                         maze_map=s.maze_map.at[y, x, 2].set(direction.astype(j.uint8)))

    @staticmethod
    def forced_wait(s):
        return j.zeros(3, bool)

    def obs(self, board, s):
        tile = s.maze_map[..., 0]
        tile = j.where(tile == 10, 1, tile)
        progress = j.where(tile == 8, s.maze_map[..., 2] / 23.0, 0.0)
        inventory = j.where(s.agent_inv == 1, 0, j.where(s.agent_inv == 3, 1,
                            j.where(s.agent_inv == 5, 2, 3)))
        zeros = j.zeros(3, j.float32)
        return encode(tile, s.wall_map, board.fixtures == 2, progress,
                      s.agent_pos, s.agent_dir_idx, inventory, board.accessible,
                      j.full(3, -1), zeros, zeros, zeros)

    def step(self, board, s, action):
        pos = s.agent_pos.astype(j.int32) + s.agent_dir
        x, y = pos.T
        obj = board.fixtures[y, x]
        allow = board.accessible[j.arange(3), y, x]
        item = s.agent_inv
        fitting = (
            ((obj == 4) | (obj == 6)) & (item == 1)
            | (obj == 8) & ((item == 3) | (item == 5))
            | (obj == 7) & (item == 9)
            | (obj == 2) & ((item == 1) | (item == 3) | (item == 9))
        )
        # The relay counters are distinct stations. The inlet carries onions
        # and the outlet carries plated soup.
        relay = board.family == 3
        correct_item = j.where(x == 2, item == 3, item == 9)
        fitting &= ~relay | (obj != 2) | (item == 1) | correct_item
        action = j.where((action == 5) & ~(allow & fitting), 4, action)
        nxt, _, _, deliveries = self.kernel.step_agents(jax.random.PRNGKey(0), s, action)
        inv = nxt.agent_inv
        loaded = ((item == 3) & (inv == 1) & (obj == 8)).sum()
        plated = ((item == 5) & (inv == 9)).sum()
        # The MEAL kernel ticks on insertion. Match V2's 20 subsequent steps.
        pot_fill = (item == 3) & (inv == 1) & (obj == 8)
        m = nxt.maze_map

        def repair(i, maze):
            return jax.lax.cond(
                pot_fill[i] & (maze[y[i], x[i], 2] == 19),
                lambda z: z.at[y[i], x[i], 2].set(j.uint8(20)), lambda z: z, maze
            )

        m = jax.lax.fori_loop(0, 3, repair, m)
        return nxt.replace(time=s.time + 1, maze_map=m), deliveries.astype(j.int32), (
            3.0 * loaded + 5.0 * plated
        ), j.zeros(1, j.int32)

    def script(self, board, s, active):
        x, y = s.agent_pos.T
        inv = s.agent_inv
        pots = s.maze_map[..., 0] == 8
        rows = j.arange(3)
        own_pot = board.accessible & pots[None]
        full = (own_pot & (s.maze_map[..., 2] <= 20)).any((1, 2))
        normal = j.where(inv == 1, j.where(full, 2, 0), j.where(inv == 9, 3, 1))
        single = j.array([j.where(inv[0] == 1, 0, 4),
                          j.where(inv[1] == 1, 4, 1),
                          j.where(inv[2] == 1, 2, j.where(inv[2] == 9, 3, 1))])
        relay = j.array([single[0], j.where(inv[1] == 1, j.where(full[1], 2, 4),
                                           j.where(inv[1] == 9, 5, 1)),
                         j.where(inv[2] == 1, 4, 3)])
        targets = j.where(board.family == 2, single, j.where(board.family == 3, relay, normal))
        action = board.script[rows, targets, y, x, s.agent_dir_idx]
        return j.where(active & ((board.family != 1) | (rows == 0)), action, 4)
