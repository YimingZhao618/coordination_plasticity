
"""Single-map history, branching, and equal-budget comparisons for V2."""

import json
import math
from dataclasses import InitVar, dataclass
from pathlib import Path

ROUTES = {
    "frozen": (False, False, False),
    "A": (True, False, False),
    "B": (False, True, False),
    "AB": (True, True, False),
    "ABC": (True, True, True),
}
# Board slot 5 used to carry the boolean progress_rewards flag.
REWARD_MODES = {"basic": 0, "progress": 1, "meal": 2}


def resolve_reward_mode(reward_mode, progress_rewards):
    if progress_rewards is not None:
        if type(progress_rewards) is not bool:
            raise ValueError("Legacy progress_rewards must be boolean")
        return "progress" if progress_rewards else "basic"
    if reward_mode not in REWARD_MODES:
        raise ValueError(f"Unknown reward_mode: {reward_mode}")
    return reward_mode


FAST_CLEAN = 2
DEFAULT_SLOW_CLEAN = 16
ARENAS = {"main": (4, 0), "pot_up": (3, 0), "pot_down_swap": (5, 1)}


def kitchen_board(regime, linked=False, layout="main", *, slow_clean=DEFAULT_SLOW_CLEAN,
                  reward_mode="meal", progress_rewards=None):
    import jax.numpy as j

    costs = {"alpha": (slow_clean, FAST_CLEAN), "beta": (FAST_CLEAN, slow_clean)}
    mode = resolve_reward_mode(reward_mode, progress_rewards)
    return j.array((*costs[regime], linked, *ARENAS[layout], REWARD_MODES[mode]), j.int32)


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
    slow_clean: int = DEFAULT_SLOW_CLEAN
    reward_mode: str = "meal"
    progress_rewards: InitVar[bool | None] = None
    shaping_steps: int | None = None
    anneal_lr: bool = False
    pilot_marks: tuple = ()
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

    def __post_init__(self, progress_rewards):
        mode = resolve_reward_mode(self.reward_mode, progress_rewards)
        object.__setattr__(self, "reward_mode", mode)

    def board(self, regime, linked=False, layout="main"):
        return kitchen_board(regime, linked, layout, slow_clean=self.slow_clean,
                             reward_mode=self.reward_mode)

    def pilot_points(self):
        # Always measure the starting policy and the actual last update.
        return (0, *self.pilot_marks, self.history_updates)

    @classmethod
    def load(cls, path):
        if path is None:
            return cls()
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if "progress_rewards" in data and "reward_mode" in data:
            raise ValueError("Use only one of reward_mode or legacy progress_rewards")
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
        if (type(c.slow_clean) is not int or not FAST_CLEAN < c.slow_clean <= 20
                or type(c.anneal_lr) is not bool
                or (c.shaping_steps is not None and
                    (type(c.shaping_steps) is not int or c.shaping_steps < 1))
                or not math.isfinite(c.lr) or not math.isfinite(c.shaping)):
            raise ValueError("Invalid V2 cleaning time (3..20), reward or annealing setting")
        if (any(type(n) is not int for n in c.pilot_marks)
                or tuple(sorted(set(c.pilot_points()))) != c.pilot_points()):
            raise ValueError("pilot_marks must increase strictly between 0 and history_updates")
        return c

    def budget(self, histories, seeds, *, pilot_only=False):
        if pilot_only:
            if tuple(histories) != ("short",):
                raise ValueError("Pilot requires only the short history")
            batch = self.envs * self.rollout
            return dict(seeds=list(seeds), histories=["short"], pilot_only=True,
                        updates=self.history_updates * len(seeds),
                        joint_steps=self.history_updates * len(seeds) * batch,
                        eval_steps_per_seed=[n * batch for n in self.pilot_points()],
                        learning_branches=0, frozen_baselines=0)
        history = sum(len(HISTORIES[h]) for h in histories) * self.history_updates
        adaptation = len(histories) * (len(ROUTES) - 1) * self.marks[-1]
        updates = (history + adaptation) * len(seeds)
        return {
            "seeds": list(seeds), "histories": list(histories), "updates": updates,
            "joint_steps": updates * self.envs * self.rollout,
            "learning_branches": len(histories) * len(seeds) * (len(ROUTES) - 1),
            "frozen_baselines": len(histories) * len(seeds),
        }
