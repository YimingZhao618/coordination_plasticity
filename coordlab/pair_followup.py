"""Extend a paired pilot from its optimizer checkpoint or prepare standalone R anchors."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .continuous_mpe import acceptance_inputs, endpoint, file_hash
from .mpe_acceptance import _sources
from .mpe_metrics import member_matrix
from .mpe_report import arrays
from .spread_layout_pairs import TYPES, Paths, propose_layouts
from .spread_pair_report import behavior_rows
from .spread_pair_study import COMMON, identify, opening_pool, opening_templates, prepare_history, sources
from .storage import csv_file, dump, hashes, load, read_state, save_state


def distinct_paths(root, archive):
    if root.is_relative_to(archive) or archive.is_relative_to(root):
        raise ValueError("Use a separate output directory beside the source archive.")


def checkpoint_files(archive, pair, settings):
    root = archive / pair["pair"]
    seed, start = settings["reference_seed"], settings["updates"]
    layout = load(root / "layout.json")
    files = [archive / "inputs.json", archive / "acceptance.json", archive / "candidate_screen.json",
             archive / "reference" / "anchor" / "weights.msgpack",
             root / "layout.json", root / "validation_openings.npz"]
    for kind in TYPES:
        files.append(root / f"{kind}_validation_reference.npz")
        target = layout["ids"][kind]
        for route in ("ABC", "old"):
            branch = root / kind / f"pilot_seed{seed}" / route
            train = target if route == "ABC" else COMMON
            files.extend((endpoint(branch, start, train), branch / "complete.json", branch / "resume.msgpack"))
            files.extend(branch / f"map{target}" / f"u{update:05d}" / name
                         for update in (0, start) for name in ("stats.npz", "summary.json"))
    return root, layout, {str(path.relative_to(archive)): file_hash(path) for path in files}


def restore_training_pool(archive, args, spec, pair, layout, reference_digest):
    from .mpe_sequence import build_engine
    from .runner import key

    ref_path = archive / "reference" / "anchor" / "weights.msgpack"
    if file_hash(ref_path) != reference_digest:
        raise ValueError("Reference weights changed since the pilot.")
    engine = build_engine(COMMON, spec["envs"], args.episodes)
    model = engine.initialize(key(spec["seed"], 11))
    ref = read_state(ref_path, model.weights)
    radii = np.asarray(layout["radii"], dtype=np.float32)
    old = Paths(np.asarray(layout["centers"]["old"], dtype=np.float32), radii)
    raw = propose_layouts(np.random.default_rng([args.design_seed, 1]), radii, args.candidates)
    i, j = pair["layout_pair"]
    for kind, k in zip(TYPES, (i, j), strict=True):
        np.testing.assert_array_equal(raw[k], np.asarray(layout["centers"][kind], dtype=np.float32))
    proposals = {k: Paths(raw[k], radii) for k in (i, j)}
    templates = opening_templates(args, spec, engine, ref, old, "train")
    (train, _, _), measured = opening_pool(args, spec, engine, ref, (i, j), "train", old, proposals, templates)
    screen = load(archive / "candidate_screen.json")["candidates"]
    expected = next(row["openings"] for row in screen if (row["route"], row["allocation"]) == (i, j))
    if measured != expected or len(train) != pair["train"]:
        raise ValueError(f"Rebuilt training pool differs from the pilot: {measured} versus {expected}")
    return train


def check_checkpoint_goals(engine, stream, train, update, seed):
    """Check rebuilt pool ordering against the last reset remembered by the rollout."""
    import jax
    import jax.numpy as j
    from .runner import key

    horizon, rollout = engine.c.horizon, engine.c.rollout
    total_steps = update * rollout
    last_reset = (total_steps // horizon) * horizon
    start_key, reset_key = jax.random.split(key(seed, 21))

    def step(carry, frame):
        stream_key, last_key = carry
        next_key, _, candidate = jax.random.split(stream_key, 3)
        # The PPO shuffle splits the rollout stream once after each batch.
        next_key = jax.lax.cond(frame % rollout == 0, lambda k: jax.random.split(k)[0],
                                lambda k: k, next_key)
        return (next_key, j.where(frame == last_reset, candidate, last_key)), None

    (final_key, reset_key), _ = jax.lax.scan(step, (start_key, reset_key), j.arange(1, total_steps+1))
    keys = jax.random.split(reset_key, engine.c.envs)
    indices = jax.vmap(lambda k: jax.random.randint(jax.random.fold_in(k, 875), (), 0, len(train)))(keys)
    np.testing.assert_array_equal(final_key, stream.key)
    np.testing.assert_array_equal(stream.state.state.step, np.full(engine.c.envs, total_steps % horizon))
    np.testing.assert_array_equal(stream.state.state.p_pos[:, 3:6], train[np.asarray(indices), 3:])
    print(f"[verified training pool] matching last-reset goals in {engine.c.envs} environments", flush=True)


def destinations(old, at_start, previous, current, eligible, update):
    """Record individual stable endpoint changes, keeping unresolved destinations explicit."""
    for i in range(len(old)):
        for k, member in enumerate("ABC"):
            old_goal, start_goal, previous_goal, current_goal = (
                int(data[i, k]) for data in (old, at_start, previous, current))
            def relation(goal):
                if min(goal, current_goal) < 0:
                    return "unresolved"
                return "same" if goal == current_goal else "switched"
            yield dict(update=update, opening=i, member=member, physical_pair=bool(eligible[i]),
                       old_goal=old_goal, goal_at_resume=start_goal, previous_goal=previous_goal,
                       current_goal=current_goal, versus_old=relation(old_goal),
                       versus_resume=relation(start_goal), versus_previous=relation(previous_goal))


def report_branch(stage, source, target, spec, openings, physical, large_gap, start, last):
    old = openings["old"]
    zero = arrays(source / f"map{target}" / "u00000" / "stats.npz")
    base = arrays(source / f"map{target}" / f"u{start:05d}" / "stats.npz")
    at_start = member_matrix(base, "end")
    previous = at_start
    summary, member_rows = [], []
    for update in range(start, last+1, spec["eval_every"]):
        current = base if update == start else arrays(stage / f"map{target}" / f"u{update:05d}" / "stats.npz")
        finish = member_matrix(current, "end")
        first = member_matrix(current, "first")
        rows = list(destinations(old, at_start, previous, finish, openings["matched"], update))
        for row in rows:
            row["first_goal"] = int(first[row["opening"], "ABC".index(row["member"])])
        member_rows.extend(rows)
        effective = list(behavior_rows(openings["points"], old, openings["old_votes"], zero, current,
                                       physical, large_gap))
        for subset, mask in (("all", np.ones(len(old), dtype=bool)), ("physical_pair", openings["matched"])):
            reports = rows if subset == "all" else [row for row in rows if row["physical_pair"]]
            row = dict(update=update, subset=subset, openings=int(mask.sum()),
                       coverage=float(current["coverage"][mask].mean()) if mask.any() else None,
                       full_time=float(current["full_time"][mask].mean()) if mask.any() else None,
                       stable_teams=int(current["stable_assignment"][mask].sum()),
                       effective_reassignments=sum(row["effective"] and flag
                                                   for row, flag in zip(effective, mask, strict=True)))
            for ref in ("old", "resume", "previous"):
                for member in "ABC":
                    values = [r[f"versus_{ref}"] for r in reports if r["member"] == member]
                    row[f"{member}_switches_vs_{ref}"] = values.count("switched")
                    row[f"{member}_comparable_vs_{ref}"] = len(values) - values.count("unresolved")
            summary.append(row)
        previous = finish
    csv_file(stage / "landmark_changes.csv", member_rows)
    csv_file(stage / "checkpoint_summary.csv", summary)


def continue_branch(stage, original, engine, evaluate, target, spec, train, progress, start, stop):
    import jax
    import jax.numpy as j
    from .runner import key

    model = engine.initialize(key(spec["seed"], 11))
    template = (j.int32(0), model, engine.start(False, key(spec["seed"], 21)))
    step, model, stream = read_state(original / "resume.msgpack", template)
    if int(step) != start or hashes(model) != load(original / "complete.json")["end"]:
        raise ValueError(f"Wrong saved optimizer checkpoint: {original}")
    weights = read_state(original / "weights.msgpack", model.weights)
    for a, b in zip(jax.tree.leaves(model.weights), jax.tree.leaves(weights), strict=True):
        np.testing.assert_array_equal(a, b)
    check_checkpoint_goals(engine, stream, train, start, spec["seed"])
    stage.mkdir(parents=True, exist_ok=True)
    latest = stage / "resume.msgpack"
    last = start
    if latest.exists():
        step, model, stream = read_state(latest, template)
        last = int(step)
        if last not in range(start, stop+1, spec["eval_every"]):
            raise ValueError(f"Invalid continuation checkpoint: {latest}")
        progress.skipped += last - start
    else:
        saved = original / f"map{target}" / f"u{start:05d}"
        loc = stage / f"map{target}" / f"u{start:05d}"
        evaluate.measure(model.weights, loc, False)
        before, after = arrays(saved / "stats.npz"), arrays(loc / "stats.npz")
        if load(saved / "summary.json")["initial_sha256"] != load(loc / "summary.json")["initial_sha256"]:
            raise ValueError("Evaluation starts differ from the pilot.")
        for field in ("coverage", "full_time", "first_A", "first_B", "first_C", "end_A", "end_B", "end_C"):
            np.testing.assert_array_equal(before[field], after[field], err_msg=f"u{start} {field}")
        save_state(latest, (step, model, stream))
    print(f"[{stage.parent.name}/{stage.name}] resume at {last} of {stop}", flush=True)

    mask = j.ones(3, dtype=bool)
    for update in range(last+1, stop+1):
        model, stream, _ = engine.update(model, stream, False, mask, 0.)
        progress.done += 1
        if update % spec["eval_every"]:
            continue
        loc = stage / f"map{target}" / f"u{update:05d}"
        stats = evaluate.measure(model.weights, loc, False)
        if not all(np.isfinite(x).all() for x in jax.tree.leaves(jax.device_get(model))):
            raise FloatingPointError(f"Non-finite parameters at {loc}")
        save_state(stage / "weights" / f"u{update:05d}.msgpack", model.weights)
        save_state(latest, (j.int32(update), model, stream))
        if update % 16 == 0:
            progress.print(f"{stage.parent.name}/{stage.name} u{update} full={stats['full_time']:.3f}")
    save_state(stage / "weights.msgpack", model.weights)
    dump(stage / "complete.json", dict(start=start, updates=stop, end=hashes(model), target=target))


def extend(args, root, archive):
    from .runner import Progress
    from .spread_pair_physics import evaluation, pair_engine

    manifest = load(archive / "inputs.json")
    if manifest["source"] != sources():
        raise ValueError("The generator or trainer differs from the original pilot.")
    settings = SimpleNamespace(**manifest["settings"])
    acceptance = load(archive / "acceptance.json")
    pair = next((p for p in acceptance["pairs"] if p["pair"] == args.pair and p.get("pass_geometry")), None)
    if pair is None or args.seed != settings.reference_seed:
        raise ValueError("Use a physically validated pair and the original reference seed.")
    start = settings.updates
    if start != 512:
        raise ValueError("This follow-up expects a completed 512-update pilot.")
    source, layout, fingerprints = checkpoint_files(archive, pair, vars(settings))
    identify(root, dict(source=str(source), inputs=fingerprints, seed=args.seed,
                        end=args.until, entry=file_hash(Path(__file__))))
    openings = arrays(source / "validation_openings.npz")
    spec = dict(envs=settings.envs, episodes=len(openings["points"]), seed=args.seed,
                repeats=settings.repeats, eval_every=4, peer_repeats=settings.peer_repeats)
    cache = root / "training_openings.npz"
    if cache.exists():
        train = arrays(cache)["train"]
    else:
        from .mpe_evaluation import _archive
        train = restore_training_pool(archive, settings, spec, pair, layout, acceptance["reference_sha256"])
        _archive(cache, train=train)
    engine = {kind: pair_engine(centers, layout["radii"], train, spec)
              for kind, centers in layout["centers"].items()}
    progress = Progress(len(TYPES)*2*(args.until-start), engine["old"].c)
    for kind in TYPES:
        target = layout["ids"][kind]
        evaluate = evaluation(engine[kind], spec, target, openings["points"], 872)
        physical = arrays(source / f"{kind}_validation_reference.npz")
        for route in ("ABC", "old"):
            original = source / kind / f"pilot_seed{args.seed}" / route
            stage = root / kind / route
            train_kind = kind if route == "ABC" else "old"
            continue_branch(stage, original, engine[train_kind], evaluate, target, spec,
                            train, progress, start, args.until)
            report_branch(stage, original, target, spec, openings, physical,
                          settings.large_gap, start, args.until)
    progress.print("finished paired extension")


def r_history(args, root, archive):
    from .mpe_sequence import build_engine
    from .runner import key

    anchors = {}
    plan = []
    for seed in args.seeds:
        settings, existing = acceptance_inputs(archive, seed)
        if settings["eval_every"] != 4:
            raise ValueError(f"S/L20 history configuration differs for seed{seed}.")
        budget = settings["anchor_updates"]
        history_start = existing["L20"].parent.parent / "history_01_100" / "complete.json"
        metadata = load(history_start)
        initialization = load(existing["S"].parent / "complete.json")["start"]
        if metadata["train_map"] != 100 or metadata["updates"] != budget or metadata["start"] != initialization:
            raise ValueError(f"S and L20 do not have matched historical initialization for seed{seed}.")
        engine = build_engine(COMMON, settings["envs"], settings["episodes"])
        if hashes(engine.enter(engine.initialize(key(seed, 11)))) != initialization:
            raise ValueError(f"Current initialization differs from S and L20 for seed{seed}.")
        if settings["source"] != _sources():
            print(f"[R history seed{seed}] legacy source fingerprint differs; initial parameters and "
                  "archived budgets match", flush=True)
        spec = {k: settings[k] for k in ("envs", "episodes", "eval_every", "rollout", "horizon", "log_every",
                                        "peer_repeats", "seed")}
        spec.update(history="paired", updates=1024)
        plan.append((seed, spec, budget, settings["source"]))
    identify(root, dict(archive=str(archive), repeat_map=args.repeat_map, plan=[list(row) for row in plan],
                        source=sources()))
    for seed, spec, budget, legacy_source in plan:
        weight = prepare_history(root / f"seed{seed}", spec, "R", budget, args.repeat_map)
        anchors[str(seed)] = dict(path=str(weight.relative_to(root)), sha256=file_hash(weight),
                                  updates_per_stage=budget, stages=20, legacy_source=legacy_source,
                                  current_source=_sources())
    dump(root / "anchors.json", anchors)
    print(f"R H20 archive: {root / 'anchors.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="mode", required=True)
    extension = actions.add_parser("paired-extend")
    extension.add_argument("--archive", type=Path, default=Path("results/mpe_pair_accept_v3"))
    extension.add_argument("--pair", default="pair03")
    extension.add_argument("--seed", type=int, default=10001)
    extension.add_argument("--until", type=int, default=1024)
    extension.add_argument("--out", type=Path, default=Path("results/mpe_pair03_u1024"))
    history = actions.add_parser("r-h20")
    history.add_argument("--archive", type=Path, default=Path("results/mpe_sl_1224"))
    history.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    history.add_argument("--repeat-map", type=int, choices=range(100, 119), default=100)
    history.add_argument("--out", type=Path, default=Path("results/mpe_r_h20"))
    args = parser.parse_args()
    if args.mode == "paired-extend" and (args.until <= 512 or args.until % 4):
        parser.error("--until must be above 512 and on the 4-update evaluation grid.")
    if args.mode == "r-h20" and len(set(args.seeds)) != len(args.seeds):
        parser.error("Choose distinct seeds.")
    root, archive = args.out.resolve(), args.archive.resolve()
    distinct_paths(root, archive)

    import fcntl
    import jax
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required.")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "paired-extend":
            extend(args, root, archive)
        else:
            r_history(args, root, archive)


if __name__ == "__main__":
    main()
