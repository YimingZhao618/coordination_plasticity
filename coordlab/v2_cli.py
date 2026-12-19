
"""Default command-line interface for the current V2 experiments."""

import argparse
import json

from .history_layouts import MULTI_HISTORIES
from .storage import result_root
from .v2_protocol import HISTORIES, V2Config


def main():
    parser = argparse.ArgumentParser(description="V2 double-counter coordination plasticity")
    parser.add_argument("task", choices=("plan", "check", "run", "report", "calibrate"))
    parser.add_argument("--config", help="V2 JSON overrides, e.g. configs/v2_smoke.json")
    parser.add_argument("--out", default="results")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--history", nargs="+", choices=tuple(HISTORIES))
    parser.add_argument("--pilot-only", action="store_true",
                        help="Train only the initial short kitchen; no adaptation branches")
    parser.add_argument("--experiment-seven", action="store_true",
                        help="Include all four V2 histories")
    parser.add_argument("--suite", action="store_true", help="Run the multi-map protocol and its controls")
    parser.add_argument("--groups", nargs="+", choices=MULTI_HISTORIES)
    parser.add_argument("--setups", nargs="+", choices=("main", "pot_up", "pot_down_swap", "reverse"))
    parser.add_argument("--real-helpers", action="store_true", help="Use independent calibration teammates")
    parser.add_argument("--swap-roles", action="store_true", help="Reverse alpha and beta for experiment seven")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    if args.pilot_only:
        if (args.suite or args.experiment_seven or args.history not in (None, ["short"])
                or args.task not in ("plan", "run")):
            parser.error("--pilot-only works with run/plan on the short history alone")
        args.config = args.config or "configs/v2_pilot.json"
    c = V2Config.load(args.config)
    seeds = tuple(args.seeds or c.seeds)
    if set(seeds) - set(c.seeds) or len(seeds) != len(set(seeds)):
        parser.error("Select distinct seeds from the configuration")
    if args.suite and (args.history or args.swap_roles):
        parser.error("Use --groups for the multi-map suite")
    if not args.suite and (args.groups or args.setups or args.real_helpers or args.task == "calibrate"):
        parser.error("These options apply to --suite")
    groups = tuple(args.groups or MULTI_HISTORIES)
    setups = tuple(args.setups or ("main",))
    if len(set(groups)) != len(groups) or len(set(setups)) != len(setups):
        parser.error("Groups and setups must be distinct")
    if args.history and args.experiment_seven:
        parser.error("Choose either explicit histories or all of experiment seven")
    histories = tuple(args.history or (HISTORIES if args.experiment_seven else ("short",)))
    if len(histories) != len(set(histories)):
        parser.error("History entries must be distinct")
    root = result_root(c, args.out)
    if args.swap_roles:
        root /= "roles_swapped"
    print("Output", root.resolve(), flush=True)
    if args.task == "plan":
        plans = {}
        if args.suite:
            from .full_runner import budget
            plans["multi"] = budget(c, groups, seeds, setups, args.real_helpers)
        if not args.suite or args.experiment_seven:
            plans["single"] = c.budget(histories, seeds, pilot_only=args.pilot_only)
        print(json.dumps(plans, indent=2))
        return

    import jax
    from .v2_runner import audit, report, run

    if args.require_gpu and jax.default_backend() != "gpu":
        raise RuntimeError("JAX GPU required. Check conda environment and CUDA visibility.")
    if args.task == "check":
        if args.suite:
            from .full_runner import audit_history
            audit_history(c, root)
        audit(c, root)
    elif args.task == "calibrate":
        from .full_runner import calibrate
        calibrate(c, root, setups)
    elif args.task == "run":
        if args.suite:
            from .full_runner import fit
            fit(c, root, seeds, groups, setups, args.real_helpers)
        if not args.suite or args.experiment_seven:
            run(c, root, seeds, histories, swap_roles=args.swap_roles, pilot_only=args.pilot_only)
    elif args.task == "report":
        if args.suite:
            from .full_report import report_suite
            report_suite(c, root, seeds, groups, setups)
        if not args.suite or args.experiment_seven:
            report(c, root, seeds, histories, swap_roles=args.swap_roles)
