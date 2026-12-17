"""Optional local assessment. Loads a copy of each history endpoint, never writes the main learner."""

from dataclasses import replace

import jax
import jax.numpy as j
import numpy as np

from .ippo import Engine, mask_for
from .protocol import target
from .report import area
from .runner import key
from .storage import csv_file, put, read_state


class Skills(Engine):
    def __init__(self, c):
        super().__init__(
            replace(c, horizon=16, rollout=16, envs=12, episodes=48, minibatches=4)
        )
        self.reset_batch = self._bank
        self.move = jax.vmap(self._step, (None, 0, 0))
        self.view = jax.vmap(self._local, (None, 0))

    def _local(self, b, s):
        # No cross-lane signals. Pot is visible to B only. C sees just its lane and goal.
        image = self.env.obs(b, s).reshape(3, 5, 7, 31)
        x = j.arange(7)
        ok = j.stack([x <= 1, (x >= 3) & (x <= 4), x >= 5])
        return (image * ok[:, None, :, None]).reshape(3, -1)

    def _bank(self, b, keys):
        # Identical 3 positions x 4 orientations in every history.
        def initial(i):
            d = j.full((3,), i % 4, j.int32)
            s = self.env.orient(b, d)
            x, y = s.agent_pos.T
            row = j.full((3,), i // 4 % 3 + 1, j.uint32)
            maze = s.maze_map.at[y, x].set(j.array([1, 0, 0], j.uint8))
            maze = maze.at[row, x].set(s.maze_map[y, x])
            return s.replace(
                agent_pos=j.stack((x, row), axis=1),
                maze_map=maze,
                agent_inv=j.array([1, 3, 9], s.agent_inv.dtype),
            )

        return jax.vmap(initial)(j.arange(len(keys)))

    def _step(self, b, s, a):
        ns, _, bonus, events = self.env.step(b, s, a)
        # A: acquire an onion. B: add one onion. C: deliver a ready dish.
        hit = events[j.arange(3), j.array([0, 3, 6])]
        return ns, hit, bonus, events

    @staticmethod
    def _reward(ds, bonus, previous, shaping):
        return (ds * (previous == 0)).astype(j.float32)


def skills(c, root, seeds):
    main = Engine(c)
    skill = Skills(c)
    marks = (0, 1, 2) if c.phase == "smoke" else (0, 4, 8, 16, 32, 64)
    for seed in seeds:
        base = root / f"seed{seed}"
        if not (base / "complete.json").exists():
            raise ValueError("Finish the primary run before starting local probes")
        rows, summary = [], []
        for pair in c.pairs:
            m = target(pair, "high")
            initial = skill.env.board(m)
            b = initial._replace(hatch=j.zeros_like(initial.hatch))
            template = (main.initialize(key(0)), main.start(main.env.board(m), key(0)))
            for h in c.histories:
                path = base / h / f"D{pair}" / "high" / "J" / "u00000" / "state.msgpack"
                model, _ = read_state(path, template)
                stream = skill.start(b, key(seed, 71, pair))
                rates = []
                for t in range(marks[-1] + 1):
                    if t:
                        model, stream, _ = skill.update(
                            model, stream, b, mask_for("J"), np.float32(0)
                        )
                    if t not in marks:
                        continue
                    counts = np.asarray(
                        skill.evaluate(
                            model.weights, b, key(seed, 72, pair, t), mask_for("J")
                        )["delivered"]
                    )
                    put(
                        base / h / f"D{pair}" / "skills" / f"u{t:05}.npz",
                        lambda f, events=counts: np.savez_compressed(f, hit=events > 0),
                    )
                    r = (counts > 0).mean(0)
                    rows.append(
                        {
                            "history": h,
                            "pair": pair,
                            "update": t,
                            "A": r[0],
                            "B": r[1],
                            "C": r[2],
                        }
                    )
                    rates.append(r)
                d = {r: area(marks, np.array(rates)[:, i]) for i, r in enumerate("ABC")}
                summary.append(dict(history=h, pair=pair, **d))
                print("Local skill AUC", seed, h, pair, d, flush=True)
        csv_file(base / "skills.csv", rows)
        csv_file(base / "skill_auc.csv", summary)
