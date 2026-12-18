
"""Single-map history, branching, and equal-budget comparisons for V2."""

import json
from dataclasses import dataclass
from pathlib import Path

ROUTES = {
    "frozen": (False, False, False),
    "A": (True, False, False),
    "B": (False, True, False),
    "AB": (True, True, False),
    "ABC": (True, True, True),
}
CLEANING = {"alpha": (8, 2), "beta": (2, 8)}
ARENAS = {"main": (4, 0), "pot_up": (3, 0), "pot_down_swap": (5, 1)}


def kitchen_board(regime, linked=False, layout="main"):
    import jax.numpy as j

    return j.array((*CLEANING[regime], linked, *ARENAS[layout]), j.int32)
HISTORIES = {
    "short": ("alpha",),
    "repeat": ("alpha",) * 20,
    "blocked": ("beta",) * 8 + ("alpha",) * 8 + ("beta", "beta", "alpha", "alpha"),
    "alternating": ("beta", "alpha") * 8 + ("beta", "beta", "alpha", "alpha"),
}


@dataclass(frozen=True)
class V2Config:
    phase: str = "v2"
    seeds: tuple = (0, 1, 2)
    history_updates: int = 256
    marks: tuple = (0, 16, 32, 64, 128, 256, 384, 512)
    envs: int = 16
    rollout: int = 128
    episodes: int = 128
    orders: int = 2
    horizon: int = 400
    epochs: int = 4
    minibatches: int = 4
    hidden: int = 64
    lr: float = 0.0003
    entropy: float = 0.01
    shaping: float = 1.0
    gamma: float = 0.99
    gae: float = 0.95
    clip: float = 0.2
    log_every: int = 16
    keep_optimizer: bool = False
    skill_marks: tuple = (0, 4, 8, 16, 32, 64)
    skill_episodes: int = 128
    sr_window: int = 16
    rua_threshold: float = 0.25
    calibration_seeds: tuple = (31, 32)

    @classmethod
    def load(cls, path):
        if path is None:
            return cls()
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        c = cls(**{key: tuple(value) if isinstance(value, list) else value
                   for key, value in data.items()})
        if not c.seeds or any(type(x) is not int or x < 0 for x in c.seeds):
            raise ValueError("Expected nonnegative integer seeds")
        if len(set(c.seeds)) != len(c.seeds):
            raise ValueError("Duplicate seed")
        if (
            len(c.marks) < 2 or c.marks[0] != 0
            or any(type(x) is not int for x in c.marks)
            or tuple(sorted(set(c.marks))) != c.marks
        ):
            raise ValueError("Checkpoints must increase from zero")
        counts = (c.history_updates, c.envs, c.rollout, c.episodes, c.orders,
                  c.epochs, c.minibatches, c.hidden, c.log_every)
        if (
            not c.phase.startswith("v2") or not c.phase.replace("_", "").isalnum()
            or c.horizon != 400 or any(type(n) is not int or n < 1 for n in counts)
            or c.envs * c.rollout % c.minibatches or c.lr <= 0 or c.shaping < 0
        ):
            raise ValueError("Invalid V2 settings or rollout/minibatch sizes")
        if (len(c.skill_marks) < 2 or c.skill_marks[0] != 0
            or tuple(sorted(set(c.skill_marks))) != c.skill_marks
            or any(type(t) is not int for t in c.skill_marks)
            or c.skill_episodes < 2 or c.skill_episodes % 2 or c.sr_window < 1
            or not 0 < c.rua_threshold <= 1 or len(c.calibration_seeds) < 2
            or len(set(c.calibration_seeds)) != len(c.calibration_seeds)
            or set(c.calibration_seeds) & set(c.seeds)):
            raise ValueError("Invalid skill marks, diagnostic window, or calibration seeds")
        return c

    def budget(self, histories, seeds):
        history = sum(len(HISTORIES[h]) for h in histories) * self.history_updates
        adaptation = len(histories) * (len(ROUTES) - 1) * self.marks[-1]
        updates = (history + adaptation) * len(seeds)
        return {
            "seeds": list(seeds), "histories": list(histories), "updates": updates,
            "joint_steps": updates * self.envs * self.rollout,
            "learning_branches": len(histories) * len(seeds) * (len(ROUTES) - 1),
            "frozen_baselines": len(histories) * len(seeds),
        }
