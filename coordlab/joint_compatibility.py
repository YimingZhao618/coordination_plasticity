"""Cross-evaluate A and B from the same joint-training checkpoint."""

import argparse
from pathlib import Path

import jax

from .order_kitchen import OrderKitchen
from .order_recurrent import RecurrentConfig, RecurrentEngine
from .order_runner import checkpoint_eval, evaluate
from .recombine import combine_weights, member_audit, restore
from .storage import csv_file, dump, hashes, load, put


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Existing team3 result directory")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--history", default="short")
    parser.add_argument("--task", choices=("alpha", "beta", "both"), default="both")
    parser.add_argument("--marks", nargs="+", type=int, help="Subset of saved update numbers")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    if args.require_gpu and jax.default_backend() != "gpu":
        parser.error("A GPU was requested but JAX did not detect one")
    saved = load(args.root / "config.json")
    if saved["members"] != 3 or not saved["config"]["phase"].startswith("v2_orders_rnn"):
        parser.error("Expected an existing three-member recurrent order experiment")
    c = RecurrentConfig(**{k: tuple(v) if isinstance(v, list) else v
                           for k, v in saved["config"].items()})
    marks = sorted(set(args.marks or c.marks))
    if not set(marks) <= set(c.marks):
        parser.error("All marks must be existing checkpoint updates")
    env = OrderKitchen(3, recurrent=True)
    history_engine = RecurrentEngine(c, env, shared=c.shared_policy)
    engine = RecurrentEngine(c, env, shared=False)
    evaluator = evaluate(env, c, engine)
    tasks = ("alpha", "beta") if args.task == "both" else (args.task,)
    rows = []
    comparisons = []
    for seed in args.seeds:
        for old_task in tasks:
            task = "beta" if old_task == "alpha" else "alpha"
            base = args.root / f"seed{seed}" / f"{args.history}_{old_task}"
            joint = base / "AB"
            if not (joint / "start.json").exists():
                print(f"Pending seed{seed} {old_task}: AB has not started", flush=True)
                continue
            stage = base / f"stage_20_{old_task}"
            old = restore(history_engine, stage / f"u{c.history_updates:05}" / "state.msgpack",
                          seed, old_task)
            if hashes(old) != load(stage / "end.json")["outgoing"]:
                raise ValueError(f"Historical checkpoint hash mismatch in {stage}")
            entry = engine.enter(old)
            start = dict(task=task, incoming=hashes(entry), route="AB", seed=seed)
            if load(joint / "start.json") != start:
                raise ValueError(f"Unexpected AB starting policy in {joint}")
            for mark in marks:
                checkpoint = joint / f"u{mark:05}" / "state.msgpack"
                if mark and not checkpoint.exists():
                    print(f"Pending seed{seed} {old_task} u{mark}", flush=True)
                    continue
                current = restore(engine, checkpoint, seed, task) if mark else entry
                c_audit = member_audit(entry, current, 2)
                if not (c_audit["weights_identical"] and c_audit["optimizer_identical"]):
                    raise ValueError(f"C changed during AB training at {checkpoint}")
                if mark == c.marks[-1] and (joint / "end.json").exists():
                    if hashes(current) != load(joint / "end.json")["outgoing"]:
                        raise ValueError(f"Final AB checkpoint hash mismatch in {joint}")
                dest = base / "joint_compatibility" / f"u{mark:05}"
                teams = {
                    "current_A_old_B": combine_weights(current, entry, entry),
                    "old_A_current_B": combine_weights(entry, current, entry),
                    "current_AB": current.weights,
                }
                evidence = dict(seed=seed, old_task=old_task, target=task, source_update=mark,
                                entry_hashes=hashes(entry), joint_hashes=hashes(current),
                                C_audit=c_audit,
                                combinations={name: hashes(weights) for name, weights in teams.items()})
                manifest = dest / "sources.json"
                if manifest.exists() and load(manifest) != evidence:
                    raise ValueError(f"Joint compatibility input changed in {dest}")
                dump(manifest, evidence)
                metrics = {}
                for name, weights in teams.items():
                    if name == "current_AB" and len(c.marks) == 160:
                        # Same joint checkpoint, evaluation key, environment and policy.
                        # Keep the diagnostic episode file for paired trajectory analyses.
                        point = joint / f"u{mark:05}"
                        result = load(point / "summary.json")
                        if (result["seed"], result["task"], result["update"], result["episodes"]) != (
                                seed, task, mark, c.episodes):
                            raise ValueError(f"Joint evaluation mismatch in {point}")
                        if not (dest / name / "episodes.npz").is_file():
                            put(dest / name / "episodes.npz", (point / "episodes.npz").read_bytes())
                        dump(dest / name / "summary.json", result)
                    else:
                        result = checkpoint_eval(evaluator, c, seed, task, mark, dest / name, weights)
                    metrics[name] = result
                    rows.append(dict(history=base.name, source_update=mark, combination=name, **result))
                a, b, ab = (metrics[name] for name in teams)
                # Positive gaps mean the joint policy scores below both mixed pairs.
                comparisons.append(dict(
                    seed=seed, history=base.name, target=task, source_update=mark,
                    A_oldB_first=a["first_correct"], oldA_B_first=b["first_correct"],
                    AB_first=ab["first_correct"],
                    first_gap=min(a["first_correct"], b["first_correct"])-ab["first_correct"],
                    A_oldB_net=a["return_unshaped"], oldA_B_net=b["return_unshaped"],
                    AB_net=ab["return_unshaped"],
                    net_gap=min(a["return_unshaped"], b["return_unshaped"])-ab["return_unshaped"],
                ))
                print(f"seed{seed} {old_task}->{task} u{mark}: "
                      f"first {a['first_correct']:.1%}, {b['first_correct']:.1%}, "
                      f"{ab['first_correct']:.1%}", flush=True)
                label = "-".join(str(s) for s in args.seeds)
                suffix = "_all" if args.marks is None else "_u" + "-".join(str(m) for m in marks)
                prefix = f"joint_compatibility_{args.history}_{args.task}_s{label}{suffix}"
                csv_file(args.root / f"{prefix}.csv", rows)
                csv_file(args.root / f"{prefix}_comparisons.csv", comparisons)
    if rows:
        print("Report", args.root / f"{prefix}_comparisons.csv", flush=True)


if __name__ == "__main__":
    main()
