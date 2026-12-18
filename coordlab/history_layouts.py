
"""The 19 maps and paired schedules in the experiment plan."""

from dataclasses import dataclass
from random import Random

FAMILIES = ("independent", "shared", "single", "relay")
MULTI_HISTORIES = ("S", "M", "L", "R", "L_blocked")


@dataclass(frozen=True)
class Layout:
    name: str
    family: str
    actors: tuple
    floor: tuple
    # Each device has its own inventory and allowed users.
    devices: tuple


def history_layouts():
    maps = {}
    lanes = (1, 3, 5)
    floor = tuple((x, y) for x in lanes for y in range(1, 8))

    def add(family, version, ground, actors, devices):
        name = f"{family}_{version}"
        maps[name] = Layout(name, family, tuple(actors), tuple(ground), tuple(devices))

    for i, (onion, goal) in enumerate(((1, 6), (2, 5), (3, 7), (5, 1), (6, 3)), 1):
        devices = []
        for who, x in enumerate(lanes):
            devices.extend(((x-1, onion, "O", (who,)), (x+1, goal, "G", (who,)),
                            (x, 0, "P", (who,)), (x, 8, "L", (who,))))
        add("independent", i, floor, ((x, 4) for x in lanes), devices)

    islands = ((), ((3, 4),), ((2, 4), (3, 4), (4, 4)),
               ((3, 3), (3, 4), (3, 5)), ((3, 3), (3, 5)))
    for i, island in enumerate(islands, 1):
        add("shared", i, ((x, y) for x in range(1, 6) for y in range(1, 8)
                          if (x, y) not in island), ((1, 4), (3, 2), (5, 5)),
            ((0, 4, "O", (0, 1, 2)), (3, 0, "P", (0, 1, 2)),
             (3, 8, "L", (0, 1, 2)), (6, 4, "G", (0, 1, 2))))

    for i, hatch in enumerate((1, 2, 3, 5, 6), 1):
        add("single", i, floor, ((x, 4) for x in lanes),
            ((0, 2, "O", (0,)), (0, 6, "O", (0,)), (2, hatch, "T", (0, 1)),
             (4, 4, "P", (1, 2)), (6, 1, "L", (2,)), (6, 7, "G", (2,))))

    for i, (left, right) in enumerate(((1, 6), (2, 5), (6, 1), (5, 2)), 1):
        add("relay", i, floor, ((x, 4) for x in lanes),
            ((0, 2, "O", (0,)), (0, 6, "O", (0,)), (2, left, "T", (0, 1)),
             (3, 0, "P", (1,)), (3, 8, "L", (1,)), (4, right, "T", (1, 2)),
             (6, 7, "G", (2,))))
    return maps


def schedule(seed, group):
    rng = Random(47921 + seed)
    maps = history_layouts()
    early, recent = [], []
    for family in FAMILIES:
        pool = [m for m in maps.values() if m.family == family]
        rng.shuffle(pool)
        recent.append(pool.pop())
        early.extend(pool)
    last = recent.pop(seed % 4)
    rng.shuffle(recent)
    rng.shuffle(early)
    if group == "L_blocked":
        early.sort(key=lambda m: FAMILIES.index(m.family))
    seq = tuple(m.name for m in (*early, *recent, last))
    if group == "S":
        return ()
    if group == "M":
        return seq[-4:]
    if group == "R":
        return (seq[-1],) * 19
    if group in ("L", "L_blocked"):
        return seq
    raise ValueError(f"Unknown history group {group}")

