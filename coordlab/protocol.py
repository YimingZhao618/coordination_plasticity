"""Protocol construction is independent of JAX and the training device."""

import itertools
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

ROUTES = {"J": (1, 1, 1), "A": (1, 0, 0), "B": (0, 1, 0), "C": (0, 0, 1)}
HISTORY = {"S": [20], "M": list(range(16, 21)), "L": list(range(1, 21)), "R": [20] * 20}
# onion row, serving row, transfer row, shared pot row, plate end
TARGETS = [(1, 3, 2, 1, 0), (2, 1, 3, 2, 0), (3, 2, 1, 3, 0)]
BASELINE = (1, 2, 3, 3, 4)  # held-out anchor, never trained
LEVELS = ("high", "low")


@dataclass(frozen=True)
class Config:
    phase: str = "pilot"
    seeds: tuple = (0, 1, 2)
    histories: tuple = ("S", "L")
    pairs: tuple = (0,)
    history_updates: int = 256
    marks: tuple = (0, 16, 32, 64, 128, 256, 384, 512)
    envs: int = 16
    rollout: int = 128
    episodes: int = 32
    horizon: int = 400
    orders: int = 2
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
    reference: int = 1
    keep_optimizer: bool = False
    shuffle_early: bool = False
    target_rate: float = 0.5
    low_ref_cap: int = 1
    sr_window: int = 16
    rua_threshold: float = 0.25
    ua_epsilon: float = 1e-8
    pass_steps: int = 24
    load_steps: int = 12
    scoop_steps: int = 12

    @property
    def mix_marks(self):
        mid = 128 if 128 in self.marks[1:-1] else self.marks[len(self.marks) // 2]
        return (0, mid, self.marks[-1])

    @property
    def steps_per_update(self):
        return self.envs * self.rollout

    @classmethod
    def load(cls, path):
        vals = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        c = cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in vals.items()})
        for seq in (c.histories, c.seeds, c.pairs, c.marks):
            if not seq or len(set(seq)) != len(seq):
                raise ValueError("Missing or duplicated protocol entries")
        if not {"S", "L"} <= set(c.histories) <= HISTORY.keys():
            raise ValueError("Include S and L. Optional histories are M and R.")
        if c.marks[0] != 0 or len(c.marks) < 3 or tuple(sorted(c.marks)) != c.marks:
            raise ValueError("Need >=3 increasing marks from zero for two synergy windows")
        if any(type(x) is not int or x < 1 for x in (
            *c.marks[1:], c.sr_window, c.pass_steps, c.load_steps, c.scoop_steps
        )):
            raise ValueError("Invalid mark or diagnostic window")
        if c.sr_window > min(b-a for a,b in itertools.pairwise(c.marks)):
            raise ValueError("sr_window must fit between successive checkpoints")
        if not (0 < c.rua_threshold <= 1 and 0 < c.ua_epsilon < 1):
            raise ValueError("Invalid RUA threshold or UA epsilon")
        if max(c.pass_steps, c.load_steps + 20 - 1 + c.scoop_steps) >= c.horizon:
            raise ValueError("Leave room for the handoff windows and the scripted prefix")
        if not set(c.pairs) <= set(range(len(TARGETS))) or min(c.seeds) < 0:
            raise ValueError("Unknown pair or invalid seed")
        if (
            min(
                c.history_updates,
                c.epochs,
                c.minibatches,
                c.hidden,
                c.rollout,
                c.episodes,
                c.horizon,
                c.log_every,
                c.envs,
                c.lr,
            )
            <= 0
            or c.envs * c.rollout % c.minibatches
        ):
            raise ValueError("Invalid budget or unequal minibatches")
        if (
            c.phase not in ("smoke", "pilot", "confirmation", "control")
            or c.horizon < 40
        ):
            raise ValueError("Unknown phase or episode too short")
        if (
            not 0 <= c.low_ref_cap < c.orders
            or c.reference not in (1, 2)
            or not 0 < c.target_rate <= 1
        ):
            raise ValueError("Invalid reference settings or target rate")
        if c.phase == "confirmation" and (
            len(c.pairs) < 2
            or set(c.pairs) & {0}
            or set(c.seeds) & {0, 1, 2, 9001}
            or len(c.histories) != 4
            or c.episodes < 64
        ):
            raise ValueError(
                "Confirmation requires fresh seeds/maps, all histories and >=64 episodes"
            )
        return c

    def budget(self):
        h = sum(len(HISTORY[k]) for k in self.histories) * self.history_updates
        n = len(self.histories) * len(self.pairs) * 8
        steps = (h + n * self.marks[-1]) * len(self.seeds)
        return {
            "seeds": list(self.seeds),
            "branches": n * len(self.seeds),
            "updates": steps,
            "joint_steps": steps * self.rollout * self.envs,
            "mix_eval_steps": n // 4 * len(self.seeds) * 16 * self.episodes * self.horizon,
            "standard_handoff_cases": n // 2 * len(self.seeds) * len(self.marks) * self.episodes * 2,
            "target_eval_steps": n
            * len(self.seeds)
            * self.episodes
            * self.horizon
            * len(self.marks),
        }


@dataclass(frozen=True)
class Map:
    level: str
    onion: int
    goal: int
    hatch: int
    pot: int
    plate: int
    flipped: int = 0

    def drawing(self):
        g = [list("#" * 7) for _ in range(5)]
        for i, x in enumerate((1, 3, 5)):
            for y in (1, 2, 3):
                g[y][x] = "ABC"[i] if y == 2 else "."
        if self.level == "high":
            g[self.onion][0] = "O"
            g[self.goal][6] = "G"
            g[self.hatch][2] = "T"
            g[self.pot][4] = "P"
            g[self.plate][5] = "L"
        else:
            for i, x in enumerate((1, 3, 5)):
                g[self.onion][x - 1] = "O"
                g[self.goal][x + 1] = "G"
                end = 4 - self.plate if self.flipped & (1 << i) else self.plate
                g[4 - end][x] = "P"
                g[end][x] = "L"
        return ["".join(row) for row in g]

    def key(self):
        rows = tuple(self.drawing())
        rev = tuple(row[::-1] for row in rows)
        return min(rows, rows[::-1], rev, rev[::-1])

    def json(self):
        return {**asdict(self), "grid": self.drawing()}


def target(pair, level):
    return Map(level, *TARGETS[pair])


def history_maps(seed, shuffle=False):
    rng = random.Random(47921 + seed)
    reserved = {target(i, level).key() for i in range(3) for level in LEVELS}
    reserved.add(Map("high", *BASELINE).key())
    options = []
    for level in LEVELS:
        unique = {}
        for o, g, t, p, end in itertools.product(
            range(1, 4), range(1, 4), range(1, 4), range(1, 4), (0, 4)
        ):
            if o == g:
                continue
            if level == "low" and (t, p) != (1, 1):
                continue
            variants = range(4) if level == "low" else (0,)
            for flip in variants:
                m = Map(level, o, g, t, p, end, flip)
                signature = m.key()
                if signature not in reserved and (
                    signature not in unique or rng.random() < 0.5
                ):
                    unique[signature] = m
        options.extend(rng.sample(list(unique.values()), 10))
    rng.shuffle(options)
    if shuffle:
        early = options[:-1]
        random.Random(70219 + seed).shuffle(early)
        options = early + options[-1:]
    return dict(enumerate(options, 1))
