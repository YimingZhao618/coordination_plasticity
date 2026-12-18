"""Score a tagged ingredient on the high-dependence board with one hatch and one pot."""
from enum import IntEnum

import numpy as np


class Signal(IntEnum):
    AB_READY = 0
    BC_READY = 1
    A_PASS = 2
    A_RECLAIM = 3
    A_RETURN = 4
    B_TAKE = 5
    B_DROP = 6
    B_LOAD = 7
    C_SCOOP = 8


def windows(c, cook):
    # The filling tick already decrements the timer. Count only ticks
    # where C can interact with a ready pot toward the scoop allowance.
    return {"AB": c.pass_steps, "BC": c.load_steps + cook - 1 + c.scoop_steps}


def attempt(trace, kind, c, cook):
    """Follow the item present before the first decision, including hand-backs."""
    owner = "A" if kind == "AB" else "B"
    initiated = False
    ready = None
    for step, row in enumerate(trace, 1):
        if ready is not None:
            if ready <= step and row[Signal.C_SCOOP]:
                return initiated, True, step
            if step >= ready + c.scoop_steps - 1:
                return initiated, False, step
            continue
        # MEAL resolves simultaneous interactions in A, B, C order.
        if owner == "A":
            if row[Signal.A_RETURN]:
                return initiated, False, step
            if row[Signal.A_PASS]:
                owner = "T"
                if kind == "AB":
                    initiated = True
        elif owner == "T" and row[Signal.A_RECLAIM]:
            owner = "A"
        if owner == "T" and row[Signal.B_TAKE]:
            owner = "B"
        elif owner == "B" and row[Signal.B_DROP]:
            owner = "T"
        if row[Signal.B_LOAD]:
            if owner == "B":
                if kind == "AB":
                    return initiated, True, step
                initiated = True
                ready = step + cook
            elif kind == "BC":
                # A different onion filled the last slot.
                return False, False, step
        if kind == "BC" and not initiated and step >= c.load_steps:
            return False, False, step
        if kind == "AB" and step >= c.pass_steps:
            return initiated, False, step
    return initiated, False, len(trace)


def score(trace, kind, c, cook, *, standard):
    """trace[t,episode,signal]. Natural episodes may contain zero or many trials."""
    width = windows(c,cook)[kind]
    if trace.ndim != 3 or trace.shape[-1] != len(Signal) or len(trace) < width:
        raise ValueError("Bad opportunity trace shape or truncated window")
    eligible = trace[:,:,Signal.AB_READY if kind=="AB" else Signal.BC_READY].astype(bool)
    if standard and not eligible[0].all():
        raise ValueError("Ineligible standard handoff case")
    count = started = completed = truncated = 0
    episodes = trace.shape[1]
    for ep in range(episodes):
        seq = eligible[:,ep]
        # One trial per entry into the condition, no repeated count while waiting.
        entries = [0] if standard else np.flatnonzero(seq & ~np.r_[False, seq[:-1]])
        free = 0
        for t in entries:
            if t < free:
                continue
            if t + width > len(trace):
                truncated += 1
                continue
            start, ok, duration = attempt(trace[t:t+width,ep],kind,c,cook)
            free = t+duration
            count += 1
            started += int(start)
            completed += int(ok)
    return dict(source="standard" if standard else "natural", link=kind, episodes=episodes,
                window_steps=width, cook_steps=cook if kind=="BC" else None,
                opportunities=count, truncated=truncated, per_episode=count/episodes,
                initiated=started, completed=completed, initiation_rate=started/count if count else None,
                success_rate=completed/count if count else None,
                conditional_rate=completed/started if started else None)
