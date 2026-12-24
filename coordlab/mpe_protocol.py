"""Device-independent plan for native MEAL MPE environmental acceptance."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Job:
    name: str
    train_map: int
    test_maps: tuple
    updates: int
    from_anchor: bool

    @property
    def is_history(self):
        return self.name.startswith("history_")

    @property
    def is_pretraining(self):
        return self.is_history or self.name == "anchor"


def jobs(spec):
    common, maps = spec["common_map"], tuple(spec["targets"])
    steps, scratch = spec["updates"], spec["scratch_updates"]
    if not maps or len(set(maps)) != len(maps) or common in maps:
        raise ValueError("Choose distinct held-out layouts outside the common map")
    if any(x < 0 or x >= 2**32 for x in (common, *maps, spec["seed"])):
        raise ValueError("Map and training seeds must be unsigned 32-bit integers")
    if min(steps, spec["anchor_updates"], spec["episodes"], spec["envs"],
           spec["eval_every"], spec["peer_repeats"]) < 1 or scratch < steps:
        raise ValueError("Use positive sizes and scratch budget >= adaptation budget")
    history = spec.get("history", "S")
    if history not in ("S", "L"):
        raise ValueError("Acceptance histories are S or L")
    if history == "L":
        past = range(100, 119)
        if set(past).intersection((common, *maps)):
            raise ValueError("L history layouts 100..118 must not overlap test/anchor layouts")
        for index, layout in enumerate(past, 1):
            yield Job(f"history_{index:02d}_{layout}", layout, (layout,),
                      spec["anchor_updates"], False)
    # The zero-update measurement of 'old' is the immutable frozen arm.
    yield Job("anchor", common, (common,), spec["anchor_updates"], False)
    yield Job("old", common, maps, steps, True)
    for target in maps:
        yield Job(f"new_{target}", target, (target,), steps, True)
        yield Job(f"scratch_{target}", target, (target,), scratch, False)


def marks(spec, job):
    points = set(range(0, job.updates, spec["eval_every"]))
    points.add(job.updates)
    if not job.is_pretraining:
        points.add(spec["updates"])
    return sorted(points)


def probe_marks(spec, job):
    if job.is_pretraining:
        return set()
    end = spec["updates"]
    mid = min(marks(spec, job), key=lambda step: abs(2 * step - end))
    return {0, mid, end, job.updates}


def folder(root, job, target, update):
    return Path(root) / job.name / f"map{target}" / f"u{update:05d}"


def schedule(history,length,map_seed,targets,common=300,repeat=None):
    repeat = map_seed if repeat is None else repeat
    past = {'S':[], 'R':[repeat]*(length-1), 'L':list(range(map_seed,map_seed+length-1))}[history]
    past.append(common)
    return past + list(targets),len(past)


def routes(with_reference=False):
    single_refs = ["ref_A", "ref_B", "ref_C"] if with_reference else []
    return ["frozen", *single_refs, "A", "B", "C", "AB", "AC", "BC", "ABC"]

