"""Evaluate independently adapted A and B together, using existing checkpoints."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .order_kitchen import OrderKitchen
from .order_recurrent import RecurrentConfig, RecurrentEngine
from .order_runner import checkpoint_eval, evaluate
from .runner import key
from .storage import csv_file, dump, hashes, load, read_state


def restore(engine, checkpoint, seed, task):
    model = engine.initialize(key(seed, 0))
    stream = engine.start(task == "beta", key(seed, 73))
    leaves, tree = jax.tree.flatten((model, stream))
    model, _ = jax.tree.unflatten(tree, read_state(checkpoint, leaves))
    return model


def member_audit(before, after, member):
    weights_before = jax.tree.leaves(jax.device_get(before.weights))
    weights_after = jax.tree.leaves(jax.device_get(after.weights))
    old_optim = jax.tree.leaves(jax.device_get(before.optim))
    new_optim = jax.tree.leaves(jax.device_get(after.optim))
    pairs = [(a[member], b[member]) for a, b in zip(weights_before, weights_after, strict=True)]
    return dict(
        parameter_count=sum(a.size for a, _ in pairs),
        changed_parameters=sum(int(np.count_nonzero(a != b)) for a, b in pairs),
        max_abs_delta=max(float(np.max(np.abs(a - b))) for a, b in pairs),
        weights_identical=all(a.tobytes() == b.tobytes() for a, b in pairs),
        optimizer_identical=all(
            a[member].tobytes() == b[member].tobytes()
            for a, b in zip(old_optim, new_optim, strict=True)
        ),
    )


def check_branch(base, route, entry, engine, seed, task, mark):
    folder = base / route
    start, end = load(folder / "start.json"), load(folder / "end.json")
    if start != dict(task=task, incoming=hashes(entry), route=route, seed=seed):
        raise ValueError(f"Unexpected starting policy in {folder}")
    if end["updates"] != mark:
        raise ValueError(f"Incomplete branch in {folder}")
    model = restore(engine, folder / f"u{mark:05}" / "state.msgpack", seed, task)
    if hashes(model) != end["outgoing"]:
        raise ValueError(f"Checkpoint hash mismatch in {folder}")
    audit = {name: member_audit(entry, model, i) for i, name in enumerate("ABC")}
    for name, result in audit.items():
        if name != route and not (result["weights_identical"] and result["optimizer_identical"]):
            raise ValueError(f"Frozen member {name} changed in {folder}")
    return model, audit


def combine_weights(a, b, old):
    # Select A from the A-only branch, B from the B-only branch, and the old C.
    return jax.tree.map(lambda x, y, z: jnp.stack((x[0], y[1], z[2])),
                        a.weights, b.weights, old.weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Existing team3 result directory")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--history", default="short")
    parser.add_argument("--task", choices=("alpha", "beta", "both"), default="both")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if args.require_gpu and jax.default_backend() != "gpu":
        parser.error("A GPU was requested but JAX did not detect one")
    saved = load(args.root / "config.json")
    if saved["members"] != 3 or not saved["config"]["phase"].startswith("v2_orders_rnn"):
        parser.error("Expected an existing three-member recurrent order experiment")
    c = RecurrentConfig(**{k: tuple(v) if isinstance(v, list) else v
                           for k, v in saved["config"].items()})
    env = OrderKitchen(3, recurrent=True)
    history_engine = RecurrentEngine(c, env, shared=c.shared_policy)
    engine = RecurrentEngine(c, env, shared=False)
    evaluator = evaluate(env, c, engine)
    tasks = ("alpha", "beta") if args.task == "both" else (args.task,)
    rows = []
    for seed in args.seeds:
        for old_task in tasks:
            task = "beta" if old_task == "alpha" else "alpha"
            base = args.root / f"seed{seed}" / f"{args.history}_{old_task}"
            if not all((base / route / "end.json").exists() for route in ("A", "B")):
                print(f"Pending seed{seed} {old_task}: A or B is unfinished", flush=True)
                continue
            stage = base / f"stage_20_{old_task}"
            old = restore(history_engine, stage / f"u{c.history_updates:05}" / "state.msgpack",
                          seed, old_task)
            if hashes(old) != load(stage / "end.json")["outgoing"]:
                raise ValueError(f"Historical checkpoint hash mismatch in {stage}")
            entry = engine.enter(old)
            a, audit_a = check_branch(base, "A", entry, engine, seed, task, c.marks[-1])
            b, audit_b = check_branch(base, "B", entry, engine, seed, task, c.marks[-1])
            weights = combine_weights(a, b, entry)
            dest = base / "recombined_AB"
            evidence = dict(seed=seed, old_task=old_task, target=task,
                            source_update=c.marks[-1], entry_hashes=hashes(entry),
                            A_hashes=hashes(a), B_hashes=hashes(b),
                            A_audit=audit_a, B_audit=audit_b,
                            combined_weight_hashes=hashes(weights))
            manifest = dest / "sources.json"
            if manifest.exists() and load(manifest) != evidence:
                raise ValueError(f"Recombination input changed in {dest}")
            dump(manifest, evidence)
            print(f"seed{seed} {old_task}->{task}: confirmed frozen weights and optimizer states",
                  flush=True)
            for route, audit in (("A", audit_a), ("B", audit_b)):
                print(route, audit, flush=True)
            if args.audit_only:
                continue
            # Use the original paired evaluation key, unchanged episodes and horizon.
            # No optimization or adaptation is performed on the recombined team.
            for name in (task, old_task):
                result = checkpoint_eval(evaluator, c, seed, name, 0, dest / name, weights)
                rows.append(dict(history=base.name, source_update=c.marks[-1],
                                 evaluation="new" if name == task else "old", **result))
    if rows:
        label = "-".join(str(s) for s in args.seeds)
        output = args.root / f"recombined_{args.history}_{args.task}_s{label}.csv"
        csv_file(output, rows)
        print("Report", output, flush=True)


if __name__ == "__main__":
    main()
