"""Optional diagnostics, excluded from the primary budget."""

from itertools import pairwise, product

import jax.numpy as j

from .ippo import Engine, select_members
from .protocol import LEVELS, target
from .runner import Progress, advance, key, measure
from .storage import csv_file, load, read_state, save_state


def calibrate(c, root, seeds):
    """Train from scratch on pilot maps only. Never read target outcomes to set a confirmatory cutoff."""
    if c.phase == "confirmation" or c.pairs != (0,):
        raise ValueError("Only pilot pair 0 is eligible for calibration.")
    e = Engine(c)
    prog = Progress(len(seeds) * len(LEVELS) * c.marks[-1], c)
    for s in seeds:
        seed = 170000 + s
        initial = e.initialize(key(seed, 0))
        for lev, k in enumerate(LEVELS):
            folder = root / "calibration" / f"seed{seed}" / k
            model = initial
            board = e.env.board(target(0, k))
            stream = e.start(board, key(seed, 3, 0, lev))
            last = 0
            for mark in c.marks:
                path = folder / f"u{mark:05}"
                ck = path / "state.msgpack"
                if ck.exists():
                    model, stream = read_state(ck, (model, stream))
                    prog.skipped += mark - last
                else:
                    if mark:
                        model, stream = advance(
                            e,
                            board,
                            model,
                            stream,
                            last,
                            mark,
                            c.marks[-1],
                            "J",
                            prog,
                            f"calibrate {seed} {k}",
                            folder / "log",
                        )
                    measure(
                        e, model, board, key(seed, 4, 0, lev, mark), "J", path / "eval"
                    )
                    save_state(ck, (model, stream))
                info = load(path / "eval.json")
                print(
                    f"scratch {seed} {k} u{mark} rate={info['rate']:.3f} soups={info['soups']:.2f}",
                    flush=True,
                )
                last = mark


def mix(c, root, seeds):
    """Factorial crossover of joint policies. No optimizer steps."""
    e = Engine(c)
    marks = (
        (0, 128, c.marks[-1])
        if 128 in c.marks[:-1]
        else (0, c.marks[len(c.marks) // 2], c.marks[-1])
    )
    if len(set(marks)) != 3:
        raise ValueError("Need at least 3 marks for mixed-policy diagnostic")
    for seed in seeds:
        base = root / f"seed{seed}"
        if not (base / "complete.json").exists():
            raise RuntimeError(f"Incomplete seed {seed}")
        rows = []
        for h, pair, k in product(c.histories, c.pairs, LEVELS):
            board = e.env.board(target(pair, k))
            path = base / h / f"D{pair}" / k / "J"
            template = e.initialize(key(0)), e.start(board, key(0))
            w = {
                m: read_state(path / f"u{m:05}" / "state.msgpack", template)[0]
                for m in marks
            }
            for early, late in pairwise(marks):
                vals = {}
                folder = path / "mix" / f"{early}_{late}"
                for bits in product((0, 1), repeat=3):
                    name = "".join(a for a, bit in zip("ABC", bits) if bit) or "none"
                    model = select_members(j.array(bits, bool), w[late], w[early])
                    vals[name] = measure(
                        e,
                        model,
                        board,
                        key(seed, 5, pair, LEVELS.index(k), late),
                        "J",
                        folder / name,
                    )["rate"]
                extra = (
                    vals["ABC"]
                    - vals["none"]
                    - sum(vals[r] - vals["none"] for r in "ABC")
                )
                rows.append(
                    dict(
                        history=h,
                        pair=pair,
                        level=k,
                        early=early,
                        late=late,
                        E=extra,
                        **vals,
                    )
                )
        csv_file(base / "mix.csv", rows)
        print(base / "mix.csv")
