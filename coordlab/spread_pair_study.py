"""Validate two kinds of MEAL Spread switches, then compare S, R and L20."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from .continuous_mpe import acceptance_inputs, endpoint, file_hash
from .mpe_acceptance import _run_job, _sources
from .mpe_evaluation import Evaluation, _archive
from .mpe_metrics import analyze, member_matrix
from .mpe_pilot import behavior
from .mpe_protocol import Job, folder, marks, routes, schedule
from .mpe_report import arrays, profile
from .spread_layout_pairs import (
    ASSIGNMENTS, TYPES, Paths, assignment_scores, geometry_screen, obstacle_openings,
    paired_assignment_errors, paired_assignment_masks, propose_layouts, refine_openings,
    sample_openings, select_pairs, stable_mode,
)
from .spread_pair_report import behavior_rows, contrasts, interaction_report, route_scores
from .storage import csv_file, dump, hashes, load, put, read_state


COMMON = 300
TEAMS = ("S", "R", "L20")
SEED_MAX = 2**32 - 1


def identify(root, identity):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "inputs.json"
    if path.exists():
        if load(path) != identity:
            raise ValueError(f"Changed inputs in {root}. Choose a separate output directory.")
    else:
        if any(p.name != "run.lock" for p in root.iterdir()):
            raise ValueError(f"Unrecognized contents in {root}")
        dump(path, identity)


def sources():
    return dict(previous=_sources(), paired={p.name: sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                                             for p in sorted(Path(__file__).parent.glob("spread_*.py"))})


def spec_for(args, seed):
    return dict(seed=seed, history="paired", envs=args.envs, episodes=args.episodes,
                horizon=100, rollout=32, log_every=16, eval_every=4, peer_repeats=args.peer_repeats,
                updates=args.updates)


def reference_source(archive, spec, budget):
    previous = archive / "reference"
    manifest = load(previous / "inputs.json")
    meta = load(archive / "acceptance.json")
    props = ("seed", "envs", "horizon", "rollout")
    if (manifest["team"] != "S" or manifest["maps"] != [COMMON] or manifest["budget"] != budget
            or manifest["source"]["previous"] != _sources()
            or any(manifest["spec"][k] != spec[k] for k in props)):
        raise ValueError(f"Incompatible reference training configuration: {previous}")
    path = endpoint(previous / "anchor", budget, COMMON)
    if file_hash(path) != meta["reference_sha256"]:
        raise ValueError(f"Incorrect saved reference weights: {path}")
    return path


def install_reference(root, source, budget):
    original = source.parent.parent
    dest = root / "reference"
    for name in ("inputs.json", "anchor/complete.json", "anchor/weights.msgpack",
                 f"anchor/weights/u{budget:05d}.msgpack"):
        path = original / name
        put(dest / name, path.read_bytes())
    print(f"[reference] reused {source} ({budget} updates)", flush=True)
    return dest / "anchor" / "weights.msgpack"


def prepare_history(root, spec, team, anchor_updates, repeat_map=100):
    from .mpe_sequence import build_engine
    from .runner import Progress, key

    history = "L" if team == "L20" else team
    maps, _ = schedule(history, 20, 100, [], COMMON, repeat_map)
    identify(root, dict(spec=spec, team=team, maps=maps, budget=anchor_updates, source=sources()))
    base = build_engine(COMMON, spec["envs"], spec["episodes"])
    progress = Progress(len(maps)*anchor_updates, base.c)
    initial = base.initialize(key(spec["seed"], 11))
    previous = initial
    for index, layout in enumerate(maps, 1):
        label = "anchor" if index == len(maps) else f"history_{index:02d}_{layout}"
        job = Job(label, layout, (layout,), anchor_updates, False)
        # The R reset uses a fresh phase stream, including when the layout stays the same.
        phase_spec = spec if team != "R" or label == "anchor" or index == 1 else dict(
            spec, seed=int(np.random.SeedSequence([spec["seed"], 18, index]).generate_state(1)[0]))
        if (root / label / "complete.json").exists():
            engines, evaluations = {}, {}
        else:
            engine = base if layout == COMMON else build_engine(layout, spec["envs"], spec["episodes"])
            engines = {layout: engine}
            evaluations = {layout: Evaluation(engine, phase_spec, layout)}
        _run_job(root, phase_spec, job, engines, evaluations, previous, progress)
        if load(root / label / "complete.json")["start"] != hashes(base.enter(previous)):
            raise RuntimeError(f"History does not inherit the preceding segment: {label}")
        path = endpoint(root / label, anchor_updates, layout)
        previous = initial._replace(weights=read_state(path, initial.weights))
    progress.print(f"finished {team} H20")
    return path


def observe_old(engine, weights, openings, seed, repeats):
    import jax
    import jax.numpy as j
    from .runner import key
    from .spread_pair_physics import worlds

    assignments, support = [], []
    for start in range(0, len(openings), 512):
        points = openings[start:start+512]
        states = worlds(engine, points, seed)
        samples = []
        for i in range(repeats):
            trace = jax.device_get(engine.trace(weights, states, key(seed, 861, start, i), j.arange(3)))
            metrics = analyze(trace)
            samples.append(np.where(metrics["stable_assignment"][:, None], member_matrix(metrics, "end"), -1))
        part, votes = stable_mode(np.asarray(samples), repeats // 2 + 1)
        assignments.append(part)
        support.append(votes)
    return np.concatenate(assignments), np.concatenate(support)


def branch(root, label, train, target, spec, engines, evaluators, model, progress, members="ABC", frozen=False):
    job = Job(label, train, (target,), spec["updates"] if not frozen else 0, True)
    previous = hashes(engines[train].enter(model))
    _run_job(root, spec, job, engines, evaluators, model, progress, members)
    complete = load(root / label / "complete.json")
    if complete["start"] != previous or complete["updates"] != job.updates:
        raise RuntimeError(f"Incorrect branch checkpoint: {root / label}")
    for i, member in enumerate("ABC"):
        if member not in members and complete["end"][i] != previous[i]:
            raise RuntimeError(f"Frozen {member} changed at {root / label}")
    return [arrays(folder(root, job, target, u) / "stats.npz") for u in (0, job.updates)]


def reference_behavior(stage, route, target, spec, member, zero):
    job = Job(route, target, (target,), spec["updates"], True)
    fields = (f"reach_{member}", f"time_near_{member}")
    curve = []
    for u in marks(spec, job):
        stats = behavior(folder(stage, job, target, u))
        curve.append(dict(update=u, steps=u*spec["envs"]*32,
                          **{field: float(stats[field].mean()) for field in fields}))
    csv_file(stage / route / "focal_curve.csv", curve)
    others = np.column_stack([zero[f"end_{a}"] for a in "ABC" if a != member])
    ends = (others >= 0).all(1)
    row = dict(focal_member=member, n=len(others), two_reference_destinations=float(ends.mean()),
               same_reference_destination=float((ends & (others[:, 0] == others[:, 1])).mean()))
    for field in fields:
        row.update({f"{field}_{k}": v for k, v in profile([r["steps"] for r in curve],
                                                         [r[field] for r in curve]).items()})
    csv_file(stage / route / "reference_check.csv", [row])


def physical_gate(reference, old, points, args):
    route, alloc = (reference[kind]["full_steps"] for kind in TYPES)
    route_old, route_gap = assignment_scores(route, old)
    alloc_old, alloc_gap = assignment_scores(alloc, old)
    old_score, old_gap = assignment_scores(reference["old"]["full_steps"], old)
    alloc_reward, _ = assignment_scores(reference["allocation"]["reward"], old)
    reward_best = np.where(alloc >= alloc.max(1, keepdims=True) - 1,
                           reference["allocation"]["reward"], -np.inf).max(1)
    known = np.isfinite(route_gap)
    checks = dict(old_assignment_sound=(old_score >= args.min_reference_steps) & (old_gap <= args.small_gap),
                  old_targets_reachable=(route_old >= args.min_reference_steps) & (alloc_old >= args.min_reference_steps),
                  route_gap_small=route_gap <= args.small_gap, allocation_gap_large=alloc_gap >= args.large_gap,
                  best_performance_aligned=abs(route.max(1) - alloc.max(1)) <= args.max_reference_gap,
                  reward_agrees=reward_best > alloc_reward)
    valid = known & np.logical_and.reduce(list(checks.values()))
    diagnostics = {}
    if valid.any():
        distances = np.linalg.norm(points[:, :3, None] - points[:, None, 3:], axis=-1)
        nearest = distances[:, np.arange(3), ASSIGNMENTS].sum(axis=-1).argmin(axis=-1)
        for kind in TYPES:
            scores = reference[kind]["full_steps"]
            benchmark = scores.max(1)[valid].mean()
            fixed = scores[valid].mean(0).max()
            closest = scores[np.arange(len(points)), nearest][valid].mean()
            diagnostics[kind] = dict(best=float(benchmark), best_fixed=float(fixed),
                                     nearest_distinct=float(closest),
                                     best_minus_fixed=float(benchmark-fixed))
    distinct_need = bool(diagnostics and diagnostics["allocation"]["best_minus_fixed"] > args.small_gap)
    return dict(n=len(old), known=int(known.sum()), matched=int(valid.sum()),
                matched_fraction=float(valid.mean()), heuristic_reference=diagnostics,
                checks={name: int((known & value).sum()) for name, value in checks.items()},
                pass_geometry=bool(valid.sum() >= args.min_valid and valid.mean() >= args.min_valid_fraction
                                   and distinct_need)), valid


def opening_templates(args, spec, engine, weights, old_geometry, split):
    tag = dict(train=7, validation=9, test=11)[split]
    points = sample_openings(np.random.default_rng([args.design_seed, tag]), args.openings)
    points = points[old_geometry.valid(points).all(1)]
    if not len(points):
        raise ValueError(f"No native-map template openings for {split}.")
    assignment, _ = observe_old(engine, weights, points, spec["seed"] ^ tag, args.repeats)
    print(f"[{split}] old-map templates: {int((assignment >= 0).all(1).sum())}/{len(points)} "
          "with confirmed assignments", flush=True)
    return points, assignment


def opening_pool(args, spec, engine, weights, pair, split, old_geometry, proposals, templates):
    tags = dict(train=7, validation=9, test=11)
    tag = tags[split]
    i, j = pair
    rng = np.random.default_rng([args.design_seed, tag, i, j])
    points = obstacle_openings(rng, args.directed_openings, proposals[i], proposals[j])
    masks = paired_assignment_masks(points, old_geometry, proposals[i], proposals[j])
    valid = masks.any(axis=1)
    direct = int(valid.sum())
    points, masks = points[valid], masks[valid]
    bases, old = templates
    confirmed = (old >= 0).all(1)
    refined, parents = refine_openings(rng, bases[confirmed], old[confirmed], old_geometry,
                                       proposals[i], proposals[j])
    parent_ids = np.concatenate((np.arange(direct), parents + direct))
    points = np.concatenate((points, refined))
    errors, strength = paired_assignment_errors(points, old_geometry, proposals[i], proposals[j], with_strength=True)
    if len(points):
        rollout_seed = int(np.random.SeedSequence([spec["seed"], tag, i, j]).generate_state(1)[0])
        assignment, votes = observe_old(engine, weights, points, rollout_seed, args.repeats)
        known = (assignment >= 0).all(axis=1)
        allowed = (assignment[:, None] == ASSIGNMENTS).all(axis=-1)
        selected = (allowed & (errors == 0)).any(axis=1)
        priority = strength[np.arange(len(points)), allowed.argmax(axis=1)]
    else:
        assignment = np.empty((0, 3), dtype=int)
        known = votes = selected = np.empty(0, dtype=int)
    matched_count = int(selected.sum())
    order, used = [], {}
    shuffled = rng.permutation(np.flatnonzero(selected))
    ranked = shuffled[np.argsort(-priority[shuffled], kind="stable")] if matched_count else shuffled
    for n in ranked:
        source = int(parent_ids[n])
        previous = used.get(source, [])
        if len(previous) < 4 and all(np.max(np.abs(points[n]-points[k])) >= .04 for k in previous):
            order.append(n)
            used.setdefault(source, []).append(n)
        if len(order) == args.episodes:
            break
    diagnostics = dict(raw=args.directed_openings, separated=len(valid), direct_geometry=direct,
                       confirmed_templates=int(confirmed.sum()), refined_geometry=len(refined),
                       geometry_possible=len(points), stable_old=int(known.sum()), old_assignment_matches=matched_count,
                       retained=len(order), retained_sources=len(used))
    return (points[order], assignment[order], votes[order]), diagnostics


def calibrate(args, spec, root, source):
    from .mpe_sequence import build_engine
    from .runner import Progress, key
    from .spread_pair_physics import evaluation, pair_engine, physical_reference

    ref_path = (install_reference(root, source, args.reference_updates) if source else
                prepare_history(root / "reference", spec, "S", args.reference_updates))
    native = build_engine(COMMON, spec["envs"], spec["episodes"])
    initial = native.initialize(key(spec["seed"], 11))
    reference_model = initial._replace(weights=read_state(ref_path, initial.weights))
    centers = np.asarray(native.env.native._obstacle_positions)
    radii = np.asarray(native.env.native.rad[6:])
    old_geometry = Paths(centers, radii)
    geometry_rng = np.random.default_rng([args.design_seed, 1])
    proposals = propose_layouts(geometry_rng, radii, args.candidates)
    geometry = [Paths(x, radii) for x in proposals]
    train_templates = opening_templates(args, spec, native, reference_model.weights, old_geometry, "train")
    scout, roster = train_templates
    known = (roster >= 0).all(1)
    screen = geometry_screen(scout, old_geometry, roster, geometry)
    shortlisted = select_pairs(screen, known, args.shortlist, distinct=False, per_role=3)
    screened = []
    train_pools = {}
    for pair in shortlisted:
        i, j = pair
        data, diagnostic = opening_pool(args, spec, native, reference_model.weights,
                                        pair, "train", old_geometry, geometry, train_templates)
        train_pools[pair] = data
        pts, known, _ = data
        measured = dict(matched=0, matched_fraction=0., pass_geometry=False)
        if len(pts):
            screening_spec = dict(spec, episodes=len(pts))
            phys = {name: physical_reference(pair_engine(pos, radii, pts, screening_spec), pts, args.design_seed)
                    for name, pos in (("old", centers), ("route", proposals[i]), ("allocation", proposals[j]))}
            measured, _ = physical_gate(phys, known, pts, args)
        row = dict(route=i, allocation=j, openings=diagnostic, **measured)
        screened.append(row)
        print(f"[layout {i}/{j}] {diagnostic['geometry_possible']} geometry proposals, "
              f"{len(pts)} confirmed old assignments, {measured['matched']} physical matches", flush=True)
    screened.sort(key=lambda row: (-row["pass_geometry"], -row["matched"], -row["matched_fraction"],
                                   row["route"], row["allocation"]))
    choices = [(r["route"], r["allocation"]) for r in screened]
    dump(root / "candidate_screen.json", dict(candidates=screened, choices=choices))
    validation_templates = opening_templates(args, spec, native, reference_model.weights, old_geometry, "validation")
    test_templates = None
    results = []
    pilot_layouts = set()
    entered_pilots = 0
    for idx, (i, j) in enumerate(choices, 1):
        if entered_pilots == args.pairs:
            break
        if i in pilot_layouts or j in pilot_layouts:
            continue
        label = f"pair{idx:02d}"
        dest = root / label
        pair_centers = dict(old=centers, route=proposals[i], allocation=proposals[j])
        train, _, _ = train_pools[i, j]
        (validation_pts, old, votes), validation_sampling = opening_pool(
            args, spec, native, reference_model.weights, (i, j), "validation", old_geometry, geometry,
            validation_templates)
        sampling = dict(validation=validation_sampling)
        print(f"[{label} layout {i}/{j}] {len(train)} train and {len(validation_pts)} validation cases", flush=True)
        if min(len(train), len(validation_pts)) < args.min_valid:
            results.append(dict(pair=label, layout_pair=[i, j], train=len(train), validation=len(validation_pts),
                                opening_sampling=sampling, accepted=False,
                                reason="too_few_geometry_cases"))
            continue
        paired_spec = dict(spec, episodes=len(validation_pts))
        ids = dict(old=COMMON, route=2000+idx*2, allocation=2001+idx*2)
        engines = {ids[kind]: pair_engine(c, radii, train, paired_spec) for kind, c in pair_centers.items()}
        physical = {kind: physical_reference(engines[ids[kind]], validation_pts, args.design_seed)
                    for kind in pair_centers}
        validation, matched_mask = physical_gate(physical, old, validation_pts, args)
        dump(dest / "layout.json", dict(centers={k: x.tolist() for k, x in pair_centers.items()},
                                        radii=radii.tolist(), ids=ids))
        _archive(dest / "validation_openings.npz", points=validation_pts, old=old, old_votes=votes, matched=matched_mask)
        for kind, result in physical.items():
            _archive(dest / f"{kind}_validation_reference.npz", **result)
        trial = dict(pair=label, layout_pair=[i, j], train=len(train), **validation,
                     opening_sampling=sampling, accepted=False, pilots=[])
        results.append(trial)
        if not validation["pass_geometry"]:
            trial["reason"] = "physical_matching_failed"
            continue
        entered_pilots += 1
        pilot_layouts.update((i, j))
        pilot_seeds = [args.reference_seed, *args.pilot_seeds]
        progress = Progress(6*spec["updates"]*len(pilot_seeds), engines[COMMON].c)
        for seed in pilot_seeds:
            local = dict(paired_spec, seed=seed)
            pilot_initial = native.initialize(key(seed, 11))
            path = ref_path if seed == args.reference_seed else prepare_history(
                root / f"pilot_history_seed{seed}", dict(spec, seed=seed), "S", args.reference_updates)
            model = pilot_initial._replace(weights=read_state(path, pilot_initial.weights))
            if seed == args.reference_seed:
                roster, support = old, votes
            else:
                roster, support = observe_old(native, model.weights, validation_pts, seed ^ 9, args.repeats)
            _, pilot_mask = physical_gate(physical, roster, validation_pts, args)
            for kind in TYPES:
                target = ids[kind]
                look = {target: evaluation(engines[target], local, target, validation_pts, 872)}
                stage = dest / kind / f"pilot_seed{seed}"
                _, continued = branch(stage, "old", COMMON, target, local, engines, look, model, progress)
                branch(stage, "scratch", target, target, local, engines, look, pilot_initial, progress)
                zero, trained = branch(stage, "ABC", target, target, local, engines, look, model, progress)
                rows = list(behavior_rows(validation_pts, roster, support, zero, trained, physical[kind], args.large_gap))
                csv_file(stage / "transitions.csv", rows)
                csv_file(stage / "scores.csv", route_scores(stage, ("ABC", "old", "scratch"), (spec["updates"],)))
                if kind == "allocation":
                    eligible = sum(row["eligible"] and m for row, m in zip(rows, pilot_mask, strict=True))
                    effective = sum(row["effective"] and m for row, m in zip(rows, pilot_mask, strict=True))
                    gain = float((trained["full_time"] - continued["full_time"])[pilot_mask].mean()) if pilot_mask.any() else None
                    passed = bool(eligible >= args.min_valid and effective >= 2
                                  and effective / eligible >= args.min_effective_fraction
                                  and gain is not None and gain > 0)
                    trial["pilots"].append(dict(seed=seed, eligible=int(eligible), effective=int(effective),
                                                adaptation_gain_over_old=gain, passed=passed))
        trial["accepted"] = sum(x["passed"] for x in trial["pilots"]) >= 2
        trial["reason"] = "passed" if trial["accepted"] else "learned_reassignment_not_established"
        if trial["accepted"]:
            if test_templates is None:
                test_templates = opening_templates(args, spec, native, reference_model.weights, old_geometry, "test")
            (test, final_old, final_votes), test_sampling = opening_pool(
                args, spec, native, reference_model.weights, (i, j), "test", old_geometry, geometry, test_templates)
            sampling["test"] = test_sampling
            trial["test"] = len(test)
            if len(test) < args.min_valid:
                trial.update(accepted=False, reason="too_few_independent_test_cases")
                continue
            final_reference = {kind: physical_reference(engines[ids[kind]], test, args.design_seed)
                               for kind in pair_centers}
            trial["final_geometry"], final_mask = physical_gate(final_reference, final_old, test, args)
            _archive(dest / "openings.npz", train=train, test=test, old=final_old, old_votes=final_votes,
                     matched=final_mask)
            for kind, result in final_reference.items():
                _archive(dest / f"{kind}_reference.npz", **result)
    dump(root / "acceptance.json", dict(pairs=results, reference_sha256=file_hash(ref_path), gates=saved_args(args)))
    print(f"Acceptance report: {root / 'acceptance.json'}", flush=True)


def compare(args, root, archive, accepted):
    import jax.numpy as j
    from .ippo import select_members
    from .runner import Progress, key
    from .spread_pair_physics import evaluation, pair_engine

    geometry = load(archive / "inputs.json")["settings"]
    ref_path = archive / "reference" / "anchor" / "weights.msgpack"
    if file_hash(ref_path) != accepted["reference_sha256"]:
        raise ValueError("The frozen reference changed since acceptance.")
    pair_ids = [r["pair"] for r in accepted["pairs"] if r["accepted"]]
    for result in accepted["pairs"]:
        if result["accepted"] and not result["final_geometry"]["pass_geometry"]:
            print(f"[{result['pair']}] validation passed; independent test geometry did not meet the "
                  "same thresholds. Keep this pair descriptive.", flush=True)
    old_anchors = {}
    if args.legacy_anchors:
        for seed in args.seeds:
            previous, old_anchors[seed] = acceptance_inputs(args.legacy_anchors, seed)
            for name, expected in dict(envs=args.envs, episodes=args.episodes, anchor_updates=args.anchor_updates,
                                       eval_every=4, horizon=100, rollout=32, source=_sources()).items():
                if previous[name] != expected:
                    raise ValueError(f"Legacy anchor budget or code differs for {name}.")
    identify(root, dict(settings=saved_args(args), source=sources(),
                        acceptance=file_hash(archive / "acceptance.json"),
                        pair_inputs={pair: {name: file_hash(archive / pair / name) for name in
                                            ("layout.json", "openings.npz", "route_reference.npz",
                                             "allocation_reference.npz")} for pair in pair_ids},
                        legacy={str(seed): {team: file_hash(path) for team, path in team_paths.items()}
                                for seed, team_paths in old_anchors.items()}))
    for seed in args.seeds:
        print(f"[paired comparison seed {seed}] S, R and L20", flush=True)
        spec = spec_for(args, seed)
        # Rebuilding all histories is the default. Exact legacy anchors can be supplied explicitly.
        anchors = dict(old_anchors.get(seed, {}))
        for team in TEAMS:
            if team not in anchors:
                anchors[team] = prepare_history(root / f"seed{seed}" / team / "history", spec, team,
                                                args.anchor_updates, args.repeat_map)
        for pair in pair_ids:
            metadata = load(archive / pair / "layout.json")
            cases = arrays(archive / pair / "openings.npz")
            pts = cases["test"]
            local = dict(spec, episodes=len(pts))
            ids = metadata["ids"]
            engines = {ids[kind]: pair_engine(centers, metadata["radii"], cases["train"], local)
                       for kind, centers in metadata["centers"].items()}
            common = engines[COMMON]
            initial = common.initialize(key(seed, 11))
            reference = read_state(ref_path, initial.weights)
            progress = Progress(len(TEAMS)*len(TYPES)*10*spec["updates"], common.c)
            old_rosters = {}
            for team in TEAMS:
                anchor = anchors[team]
                start = initial._replace(weights=read_state(anchor, initial.weights))
                old, votes = observe_old(common, start.weights, pts, seed, geometry["repeats"])
                old_rosters[team] = old
                for kind in TYPES:
                    target = ids[kind]
                    stage = root / f"seed{seed}" / team / pair / kind
                    look = {target: evaluation(engines[target], local, target, pts, 872)}
                    physical = arrays(archive / pair / f"{kind}_reference.npz")
                    frozen = None
                    for route in routes(True):
                        members = route.removeprefix("ref_") if route != "frozen" else ""
                        model = start
                        if route.startswith("ref_"):
                            mask = j.asarray([member in members for member in "ABC"])
                            model = start._replace(weights=select_members(mask, start.weights, reference))
                        zero, trained = branch(stage, route, target, target, local, engines, look, model,
                                               progress, members=members, frozen=(route == "frozen"))
                        if not route.startswith("ref_"):
                            if route == "frozen":
                                frozen = zero
                            elif any(not np.array_equal(zero[field], frozen[field], equal_nan=True)
                                     for field in ("coverage", "full_time", "end_A", "end_B", "end_C")):
                                raise RuntimeError(f"Unpaired frozen baseline at {stage / route}")
                            rows = list(behavior_rows(pts, old, votes, zero, trained, physical,
                                                      accepted["gates"]["large_gap"]))
                            csv_file(stage / route / "transitions.csv", rows)
                        else:
                            reference_behavior(stage, route, target, local, members, zero)
                    windows = (512, spec["updates"]) if spec["updates"] > 512 else (spec["updates"],)
                    scores = route_scores(stage, routes(True), windows)
                    csv_file(stage / "scores.csv", scores)
                    csv_file(stage / "contrasts.csv", list(contrasts(scores)))
            references = {k: arrays(archive / pair / f"{k}_reference.npz")["full_steps"] for k in TYPES}
            gaps = {team: {kind: assignment_scores(references[kind], old_rosters[team])[1] for kind in TYPES}
                    for team in TEAMS}
            holdout = []
            for n in range(len(pts)):
                row = dict(opening=n, test_geometry_matched=bool(cases["matched"][n]))
                for team in TEAMS:
                    for kind in TYPES:
                        v = gaps[team][kind][n]
                        row[f"{team}_{kind}_gap"] = float(v) if np.isfinite(v) else None
                row["common_support"] = row["test_geometry_matched"] and all(
                    gaps[t]["route"][n] <= accepted["gates"]["small_gap"] and
                    gaps[t]["allocation"][n] >= accepted["gates"]["large_gap"] for t in TEAMS)
                holdout.append(row)
            csv_file(root / f"seed{seed}" / pair / "common_support.csv", holdout)
            common_mask = np.asarray([r["common_support"] for r in holdout])
            if common_mask.any():
                for team in TEAMS:
                    for kind in TYPES:
                        stage = root / f"seed{seed}" / team / pair / kind
                        scores = route_scores(stage, routes(True), windows, ids[kind], common_mask)
                        csv_file(stage / "common_support_scores.csv", scores)
                        csv_file(stage / "common_support_contrasts.csv", list(contrasts(scores)))
            progress.print(f"finished seed{seed} {pair}")
    interaction_report(root, args.seeds, pair_ids)


def saved_args(args):
    return {name: str(value.resolve()) if isinstance(value, Path) else value
            for name, value in vars(args).items() if name not in ("mode", "out", "require_gpu")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "accept", "compare"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--acceptance", type=Path, default=Path("results/mpe_pair_accept"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--reference-seed", type=int, default=10001)
    parser.add_argument("--pilot-seeds", nargs="+", type=int, default=[10002, 10003])
    parser.add_argument("--design-seed", type=int, default=20261225)
    parser.add_argument("--reference-updates", type=int, default=1024)
    parser.add_argument("--reference-from", type=Path,
                        help="Reuse the frozen reference from a completed paired-accept archive")
    parser.add_argument("--anchor-updates", type=int, default=256)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--repeat-map", type=int, default=100)
    parser.add_argument("--envs", type=int, default=128)
    parser.add_argument("--episodes", type=int, default=144)
    parser.add_argument("--peer-repeats", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--candidates", type=int, default=64)
    parser.add_argument("--openings", type=int, default=131072)
    parser.add_argument("--directed-openings", type=int, default=65536,
                        help="Fresh obstacle-conditioned proposals per layout pair and split")
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--shortlist", type=int, default=12)
    parser.add_argument("--min-valid", type=int, default=12)
    parser.add_argument("--small-gap", type=int, default=3)
    parser.add_argument("--large-gap", type=int, default=7)
    parser.add_argument("--max-reference-gap", type=int, default=10)
    parser.add_argument("--min-reference-steps", type=int, default=8)
    parser.add_argument("--min-valid-fraction", type=float, default=0.35)
    parser.add_argument("--min-effective-fraction", type=float, default=0.10)
    parser.add_argument("--legacy-anchors", type=Path)
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    args.updates = args.updates if args.updates is not None else (512 if args.mode == "accept" else 1024)
    seed_roles = [*args.seeds, args.reference_seed, *args.pilot_seeds]
    if (len(set(seed_roles)) != len(seed_roles) or
            not all(0 <= seed <= SEED_MAX for seed in [*seed_roles, args.design_seed, args.repeat_map]) or
            not 0 <= args.reference_seed <= SEED_MAX - 10 or args.repeat_map == COMMON):
        parser.error("Use unique history seeds, a separate reference seed and a non-anchor repeat map.")
    if (any(n <= 0 or n % 4 for n in (args.updates, args.anchor_updates, args.reference_updates)) or
            min(args.envs, args.peer_repeats, args.pairs, args.openings, args.directed_openings) <= 0 or
            not 2 <= args.min_valid <= args.episodes or args.candidates < 2*args.pairs or args.repeats < 3 or
            args.shortlist < args.pairs or
            not 0 <= args.small_gap < args.large_gap <= 100 or not 0 < args.max_reference_gap <= 100 or
            not 1 <= args.min_reference_steps <= 100 or
            not 0 < args.min_valid_fraction <= 1 or not 0 < args.min_effective_fraction <= 1):
        parser.error("Invalid budgets, sample counts or acceptance thresholds.")
    if args.mode == "plan":
        batch = args.envs*32
        print(f"Pair acceptance: reference seed {args.reference_seed}; {args.candidates} layouts; "
              f"up to {args.pairs} pairs entering learning trials; "
              f"{args.directed_openings:,} directed proposals per pair and split.")
        print(f"Comparison seeds {args.seeds}: S 1, R 20, L20 20 history stages.")
        print(f"Per seed: {(41*args.anchor_updates)*batch:,} historical steps before any reuse; "
              f"{60*args.updates*batch:,} training steps per accepted pair across all three teams "
              "(on each side: eight original branches and three frozen-reference branches).")
        return

    import fcntl
    import jax
    if args.require_gpu and jax.default_backend() != "gpu":
        raise RuntimeError("No GPU backend found.")
    root = args.out or (args.acceptance if args.mode == "accept" else Path("results/mpe_pair_compare"))
    archive = args.acceptance.resolve()
    source = None
    if args.reference_from:
        if args.mode != "accept":
            parser.error("--reference-from is available on paired-accept.")
        reference_root = args.reference_from.resolve()
        if root.resolve().is_relative_to(reference_root) or reference_root.is_relative_to(root.resolve()):
            parser.error("Store the new acceptance beside the reference archive in a separate directory.")
        source = reference_source(reference_root, spec_for(args, args.reference_seed), args.reference_updates)
    if args.mode == "compare":
        if root.resolve().is_relative_to(archive) or archive.is_relative_to(root.resolve()):
            parser.error("Keep comparison and acceptance outputs in separate directories.")
        accepted = load(archive / "acceptance.json")
        if not any(r["accepted"] for r in accepted["pairs"]):
            raise ValueError("No pair passed acceptance. Inspect acceptance.json before running the comparison.")
        if set(args.seeds).intersection([accepted["gates"]["reference_seed"], *accepted["gates"]["pilot_seeds"]]):
            parser.error("Comparison seeds must be independent of reference and pilot training seeds.")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "accept":
            identify(root, dict(settings=saved_args(args), source=sources(),
                                reference_input_sha256=file_hash(source) if source else None))
            calibrate(args, spec_for(args, args.reference_seed), root, source)
        else:
            compare(args, root, archive, accepted)


if __name__ == "__main__":
    main()
