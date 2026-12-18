import argparse
import json
import sys

from .protocol import LEVELS, ROUTES, Config, target
from .storage import result_root


def legacy_main():
    p = argparse.ArgumentParser(description="MEAL three-member coordination plasticity")
    p.add_argument(
        "task",
        choices=[
            "plan",
            "check",
            "run",
            "report",
            "replay",
            "calibrate",
            "mix",
            "skills",
        ],
    )
    p.add_argument("--config", default="configs/pilot.json")
    p.add_argument("--out", default="results")
    p.add_argument("--seeds", type=int, nargs="+", help="Subset of configured seeds")
    p.add_argument("--require-gpu", action="store_true")
    p.add_argument("--history", default="S")
    p.add_argument("--pair", type=int)
    p.add_argument("--level", choices=LEVELS, default="high")
    p.add_argument("--route", choices=list(ROUTES), default="J")
    p.add_argument("--mark", type=int)
    p.add_argument("--episode", type=int, default=0)
    a = p.parse_args()
    c = Config.load(a.config)
    seeds = tuple(a.seeds or c.seeds)
    if not set(seeds) <= set(c.seeds) or len(seeds) != len(set(seeds)):
        p.error("Unknown or duplicated seed")
    root = result_root(c, a.out)
    print("Output", root.resolve(), flush=True)
    if a.task == "plan":
        print("Full configuration", json.dumps(c.budget(), indent=2))
        for pair in c.pairs:
            for k in LEVELS:
                print(f"D{pair} {k}", *target(pair, k).drawing(), sep="\n")
        return
    if a.task == "report":
        from .report import report

        report(c, root, seeds)
        return
    if a.require_gpu:
        import jax

        if jax.default_backend() != "gpu":
            raise RuntimeError(
                "JAX GPU required. Check conda environment and CUDA visibility."
            )
    if a.task == "check":
        from .checks import check

        check(c, root / "checks")
    elif a.task == "run":
        from .runner import run

        run(c, root, seeds, a.require_gpu)
    elif a.task == "skills":
        from .skills import skills

        skills(c, root, seeds)
    elif a.task == "replay":
        from .checks import replay

        replay(
            c,
            root,
            seeds[0],
            a.history,
            c.pairs[0] if a.pair is None else a.pair,
            a.level,
            a.route,
            c.marks[-1] if a.mark is None else a.mark,
            a.episode,
        )
    else:
        from .diagnostics import calibrate, mix

        (calibrate if a.task == "calibrate" else mix)(c, root, seeds)


if __name__ == "__main__":
    if sys.argv[1:2] == ["legacy"]:
        del sys.argv[1]
        legacy_main()
    else:
        from .v2_cli import main

        main()
