"""Continue a three-cook experiment from its completed H19 learner."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
from importlib import import_module
from inspect import getsourcefile
import json
from pathlib import Path
import sys

import jax
import numpy as np

from ._ocv2.common import Actions
from .history_layouts import history_layouts, schedule
from .order_history import RecurrentHistory
from .order_recurrent import RecurrentConfig, RecurrentEngine
from .order_runner import checkpoint_eval, evaluate, report, stage
from .runner import Progress, key
from .storage import dump, hashes, load, read_state, result_root
from .v2_protocol import ROUTES


DEFAULT_KITCHEN = "coordlab.order_kitchen:OrderKitchen"


def source_config(source):
    saved = load(source / "config.json")
    if (saved["members"] != 3 or saved["config"]["orders"] != 2
            or not saved["config"]["phase"].startswith("v2_orders_rnn")):
        raise ValueError("H19 transfer requires a three-member recurrent two-order experiment")
    return RecurrentConfig(**{k: tuple(v) if isinstance(v, list) else v
                              for k, v in saved["config"].items()})


def history_origin(source, seed, task):
    """Check the full L schedule and the chain of completed stage boundaries."""
    names = schedule(seed, "L")
    base = source / f"seed{seed}" / f"H20_L_{task}" / "history"
    previous = None
    for i, name in enumerate(names, 1):
        folder = base / f"H{i:02}_{name}"
        checkpoint = folder / "state.msgpack"
        boundary = folder / "boundary.json"
        if not checkpoint.is_file() or not boundary.is_file():
            raise ValueError(f"Historical stage is not complete: {folder}")
        end = load(boundary)
        if previous is not None and end["incoming"] != previous:
            raise ValueError(f"Broken historical learner chain: {folder}")
        previous = end["outgoing"]
    return dict(source=str(source.resolve()), seed=seed, task=task, maps=list(names),
                checkpoint=str(checkpoint.resolve()), outgoing=previous,
                sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())


def restore_h19(historical, target, origin):
    """Restore weights and Adam state using the historical stream's structure.

    The new kitchen always starts with its own freshly reset environment and GRU.
    """
    seed = origin["seed"]
    board = historical.env.board(history_layouts()[origin["maps"][-1]])
    model = historical.initialize(key(seed, 0))
    stream = historical.start(board, key(seed, 65, 19))
    leaves, tree = jax.tree.flatten((model, stream))
    checkpoint = Path(origin["checkpoint"])
    restored = read_state(checkpoint, leaves)
    if len(restored) != len(leaves) or any(
        a.shape != b.shape or a.dtype != b.dtype for a, b in zip(restored, leaves)
    ):
        raise ValueError(f"Incompatible checkpoint arrays: {checkpoint}")
    model, _ = jax.tree.unflatten(tree, restored)
    if hashes(model) != origin["outgoing"]:
        raise ValueError(f"H19 learner hash mismatch: {checkpoint}")
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != origin["sha256"]:
        raise ValueError(f"H19 checkpoint changed while reading: {checkpoint}")
    expected = target.initialize(key(seed, 0))
    structure = jax.tree.structure(expected)
    if jax.tree.structure(model) != structure or any(
        a.shape != b.shape or a.dtype != b.dtype
        for a, b in zip(jax.tree.leaves(model), jax.tree.leaves(expected), strict=True)
    ):
        raise ValueError("H20 must use the same learner architecture and optimizer as H19")
    return model


def target_kitchen(spec):
    module, sep, name = spec.partition(":")
    if not sep or not name:
        raise ValueError("--kitchen must specify module:class")
    factory = getattr(import_module(module), name)
    env = factory(3, recurrent=True)
    if env.num_agents != 3 or tuple(env.obs_shape) != (5, 5, 39):
        raise ValueError("H20 must retain the three-cook 5x5x39 observation interface")
    if not np.array_equal(np.asarray(env.kernel.action_set), list(Actions)):
        raise ValueError("H20 must retain the six-action OvercookedV2 interface")
    return env, Path(getsourcefile(factory))


def output_root(c, out, source, kitchen, kitchen_file):
    src = Path(__file__).parent
    digest = hashlib.sha256()
    digest.update(str(source.resolve()).encode())
    digest.update(kitchen.encode())
    files = {Path(__file__), kitchen_file, *src.glob("order*.py"),
             *(src / "_ocv2").glob("*.py")}
    for file in sorted(files):
        digest.update(file.read_bytes().replace(b"\r\n", b"\n"))
    root = (result_root(c, out) / f"team3_h19_{digest.hexdigest()[:12]}").resolve()
    if root == source or root.is_relative_to(source) or source.is_relative_to(root):
        raise ValueError("Select an output directory separate from the historical results")
    return root


def ensure_manifest(path, value):
    if path.exists():
        if load(path) != value:
            raise ValueError(f"Checkpoint provenance or configuration changed: {path}")
    else:
        dump(path, value)


def run(c, env, historical, root, jobs, origins, total):
    engine = RecurrentEngine(c, env, shared=c.shared_policy)
    branch_engine = RecurrentEngine(c, env, shared=False) if c.shared_policy else engine
    evaluator = evaluate(env, c, engine)
    branch_eval = evaluate(env, c, branch_engine) if branch_engine is not engine else evaluator
    progress = Progress(total, c)
    # Validate all selected sources before creating any training results.
    models = [restore_h19(historical, engine, origin) for origin in origins]
    ensure_manifest(root / "config.json", json.loads(json.dumps(dict(members=3, config=asdict(c)))))
    for job, origin, model in zip(jobs, origins, models, strict=True):
        seed = job["seed"]
        task = job["sequence"][0]
        base = root / f"seed{seed}" / job["name"]
        base.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            if sys.platform != "win32":
                import fcntl
                lock = stack.enter_context((base / "run.lock").open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (base / f"stage_20_{task}").exists() and not (base / "history_source.json").is_file():
                raise ValueError(f"Existing H20 is missing its historical source: {base}")
            ensure_manifest(base / "history_source.json", origin)
            print(f"[H19] restored seed{seed} {task}: {origin['checkpoint']}", flush=True)
            model = stage(engine, evaluator, model, seed, task, base / f"stage_20_{task}",
                          progress, "ABC", key(seed, 65, 20))
            target = job["target"]
            checkpoint_eval(evaluator, c, seed, target, 0, base / "flip", model.weights)
            if job["routes"]:
                entry = branch_engine.enter(model)
                for route in job["routes"]:
                    adapted = stage(branch_engine, branch_eval, entry, seed, target, base / route,
                                    progress, route, key(seed, 73))
                    checkpoint_eval(branch_eval, c, seed, task,
                                    0 if route == "frozen" else c.marks[-1],
                                    base / route / "revisit", adapted.weights)
            dump(base / ("switch_complete.json" if job["routes"] else "pilot_complete.json"), job)
    progress.print("finished H19 transfer")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "check", "run", "report"))
    p.add_argument("--source", required=True, type=Path, help="Existing L group team3 result directory")
    p.add_argument("--out", type=Path, default=Path("results/h19_transfer"))
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--task", choices=("alpha", "beta", "both"), default="both")
    p.add_argument("--switch", action="store_true", help="Run the five adaptation branches after H20")
    p.add_argument("--kitchen", default=DEFAULT_KITCHEN,
                   help="Compatible two-order H20 environment class, as module:class")
    p.add_argument("--require-gpu", action="store_true")
    a = p.parse_args()
    source = a.source.resolve(strict=True)
    c = source_config(source)
    if len(set(a.seeds)) != len(a.seeds) or set(a.seeds) - set(c.seeds):
        p.error("Select distinct seeds from the source configuration")
    if a.require_gpu and jax.default_backend() != "gpu":
        p.error("GPU requested, check the meal environment")
    env, file = target_kitchen(a.kitchen)
    root = output_root(c, a.out, source, a.kitchen, file)
    tasks = ("alpha", "beta") if a.task == "both" else (a.task,)
    origins = [history_origin(source, seed, task) for seed in a.seeds for task in tasks]
    jobs = [dict(seed=o["seed"], name=f"H20_L_{o['task']}", maps=o["maps"],
                 sequence=[o["task"]], target="beta" if o["task"] == "alpha" else "alpha",
                 routes=list(ROUTES) if a.switch else []) for o in origins]
    reused = 19*c.history_updates*c.envs*c.rollout
    for job, origin in zip(jobs, origins, strict=True):
        manifest = root / f"seed{job['seed']}" / job["name"] / "history_source.json"
        origin["kitchen"] = a.kitchen
        origin["history_joint_steps"] = reused
        if a.action == "report" and load(manifest) != origin:
            raise ValueError(f"Historical source changed: {manifest}")
    adapt = (len(ROUTES) - 1)*c.marks[-1] if a.switch else 0
    total = len(jobs)*(c.history_updates + adapt)
    print("Output", root, flush=True)
    if a.action == "plan":
        print(json.dumps(dict(origins=origins, updates=total,
                              new_joint_steps=total*c.envs*c.rollout,
                              reused_joint_steps=len(jobs)*reused), indent=2))
        return
    if a.action in ("check", "run"):
        historical = RecurrentEngine(c, RecurrentHistory(c.horizon), shared=c.shared_policy)
        if a.action == "check":
            target = RecurrentEngine(c, env, shared=c.shared_policy)
            for origin in origins:
                model = restore_h19(historical, target, origin)
                print(f"[H19] verified {origin['checkpoint']}: {hashes(model)}", flush=True)
            return
        run(c, env, historical, root, jobs, origins, total)
    report(c, root, jobs)


if __name__ == "__main__":
    main()
