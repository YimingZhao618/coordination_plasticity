"""Paired single-agent navigation probes from the three pre-map-1002 checkpoints."""

import argparse
from pathlib import Path

import numpy as np

from .continuous_mpe import TEAMS, acceptance_inputs, endpoint, file_hash
from .mpe_acceptance import _sources
from .mpe_evaluation import _archive
from .mpe_report import profile, records
from .storage import csv_file, dump, load, read_state, save_state

LAYOUT = 1002
FIRST = (1002, 1000, 1003, 1001)
SWAPPED = (1001, 1000, 1002, 1003)
ORIGINAL = (1000, 1001, 1002, 1003)
METRICS = ("arrival_rate", "first_step_capped", "steps_near")


def sources(archive, first, original, swapped, seed):
    spec, anchors = acceptance_inputs(archive, seed)
    cases = {}
    expected_anchors = {team: file_hash(path) for team, path in anchors.items()}
    for label, root, order in (("first", first, FIRST), ("original", original, ORIGINAL),
                               ("swapped", swapped, SWAPPED)):
        root = root / f"seed{seed}"
        metadata = load(root / "inputs.json")
        if (metadata["config"] != dict(spec, updates=1024, targets=list(order)) or
                metadata["anchors"] != expected_anchors):
            raise ValueError(f"Sequence configuration or H20 weights differ: {root}")
        index = order.index(LAYOUT)
        stage = index + 21
        for team in TEAMS:
            previous = anchors[team]
            if index:
                predecessor = order[index - 1]
                previous = endpoint(root / team / f"H{stage-1}_map{predecessor}" / "ABC",
                                    1024, predecessor)
            path = root / team / f"H{stage}_map{LAYOUT}" / "lineage.json"
            lineage = load(path)
            if lineage["input_sha256"] != file_hash(previous):
                raise ValueError(f"Incorrect map-1002 checkpoint: {path}")
            cases[label, team] = previous
    return spec, cases


def sample_cases(centres, radii, horizon, seed, count):
    """Equal-sized groups with and without a geometric obstruction on the direct path."""
    if count < 2 or count % 2:
        raise ValueError("Need an even number of navigation episodes")
    rng = np.random.default_rng(seed)
    bins = ([], [])
    clear = radii + 0.15
    for _ in range(100):
        pairs = rng.uniform(-1., 1., size=(2, max(256, count), 2))
        starts, goals = pairs
        vector = goals - starts
        lengths = np.linalg.norm(vector, axis=-1)
        span = np.sum(vector * vector, axis=-1)
        offsets = centres[None] - starts[:, None]
        t = np.clip(np.sum(offsets * vector[:, None], axis=-1) /
                    np.maximum(span[:, None], 1e-8), 0., 1.)
        blocked = (np.linalg.norm(offsets - t[..., None] * vector[:, None], axis=-1) < clear).any(-1)
        ends_clear = (np.linalg.norm(pairs[:, :, None] - centres, axis=-1) > clear + 0.05).all((0, 2))
        valid = ends_clear & (lengths >= 0.55) & (lengths <= 1.5)
        for i in (0, 1):
            remaining = count // 2 - sum(map(len, bins[i]))
            if remaining:
                bins[i].append(np.swapaxes(pairs[:, valid & (blocked == bool(i))], 0, 1)[:remaining])
        if all(sum(map(len, group)) == count // 2 for group in bins):
            break
    else:
        raise ValueError("Too few collision-free navigation cases")
    shuffled = rng.permutation(count)
    pairs = np.concatenate(bins[0] + bins[1]).astype(np.float32)[shuffled]
    groups = np.repeat([False, True], count // 2)[shuffled]
    return dict(start=pairs[:, 0], goal=pairs[:, 1], blocked=groups, horizon=horizon)


def measure(near, cases):
    horizon = cases["horizon"]
    blocked = cases["blocked"]
    if near.shape != (len(blocked), horizon) or near.dtype != np.bool_:
        raise ValueError("Navigation rollouts do not match the evaluation cases")
    reached = near.any(axis=1)
    first = np.where(reached, 1 + near.argmax(axis=1), horizon + 1)
    values = (reached, first, near.sum(axis=1))
    report = {}
    for label, mask in (("", np.ones(len(near), bool)), ("_blocked", blocked), ("_clear", ~blocked)):
        report.update({k + label: float(np.mean(v[mask])) for k, v in zip(METRICS, values)})
    return report


def build_engine(spec):
    import jax
    import jax.numpy as jnp
    from ._meal.env.mpe.mpe_env import make_mpe_sequence
    from .ippo import actors
    from .mpe_sequence import Spread, SpreadPPO, World, build_engine as build_team_engine

    class Navigation(Spread):
        num_agents = 1

        def __init__(self):
            self.horizon = spec["horizon"]
            self.native = make_mpe_sequence(1, LAYOUT, num_agents=1, num_landmarks=1,
                                            max_steps=self.horizon)[0]
            self.native.max_steps = self.horizon - 1
            decoder = self.native.action_decoder
            self.native.action_decoder = lambda idx, acts: decoder(idx, acts.reshape(1))
            # The team observation code rolls teammate slots. In a one-member
            # world there are no such slots, so build the equivalent view directly.
            self.native.get_obs = self.solo_view
            self.actions = self.native.action_space().n
            self.obs_size = team_engine.obs_size
            centres = np.asarray(self.native._obstacle_positions)
            radii = np.asarray(self.native.rad[2:])
            training = sample_cases(centres, radii, self.horizon, [spec["seed"], 801], 4096)
            self.test = sample_cases(centres, radii, self.horizon, [spec["seed"], 802], spec["episodes"])
            self.training_positions = jnp.asarray(np.stack((training["start"], training["goal"]), axis=1))

        def solo_view(self, state):
            position = state.p_pos[0]
            obs = jnp.concatenate((state.p_vel[0], position, (state.p_pos[1:] - position).reshape(-1)))
            return {self.native.agents[0]: obs}

        def reset(self, board, rng):
            rng, sample = jax.random.split(rng)
            world = super().reset(board, rng)
            i = jax.random.randint(sample, (), 0, len(self.training_positions))
            return self.place(world, self.training_positions[i])

        def place(self, world, points):
            return world._replace(state=world.state.replace(p_pos=world.state.p_pos.at[:2].set(points)))

        def obs(self, _, world):
            obs = self.native.get_obs(world.state)[self.native.agents[0]]
            # Preserve the team policy's input width. All goal slots point to
            # the same landmark. Absent teammate and communication slots are zero.
            return jnp.concatenate((obs[:4], jnp.tile(obs[4:6], 3),
                                    jnp.zeros(8, dtype=obs.dtype), obs[6:]))[None]

        def step(self, _, world, action):
            first, second = jax.random.split(world.rng)
            name = self.native.agents[0]
            _, state, rewards, _, info = self.native.step_env(first, world.state, {name: action[0]})
            return (World(state, second), jnp.zeros(1, jnp.int32),
                    jnp.stack([rewards[name]]), info["coverage_fraction"])

        def forced_wait(self, world):
            return jnp.zeros(1, bool)

    class NavigationPPO(SpreadPPO):
        def _initialize(self, rng):
            return slice_member(super()._initialize(rng), 0)

        def _trace(self, weights, worlds, action_key):
            def tick(world, key):
                logits, _, _ = actors(weights, self.view(False, world))
                next_world, _, _, covered = self.move(False, world, jax.random.categorical(key, logits))
                return next_world, covered > 0
            _, near = jax.lax.scan(tick, worlds, jax.random.split(action_key, self.env.horizon))
            return near.T

    team_engine = build_team_engine(LAYOUT, spec["envs"], spec["episodes"])
    return NavigationPPO(team_engine.c, Navigation()), team_engine


def slice_member(learner, index):
    import jax

    return jax.tree.map(lambda leaf: leaf[index:index+1], learner)


def train(root, engine, initial, worlds, spec, progress):
    import jax
    import jax.numpy as jnp
    from .runner import key
    from .storage import hashes

    grid = list(range(0, spec["nav_updates"] + 1, spec["eval_every"]))
    latest = root / "resume.msgpack"
    stream = engine.start(False, key(spec["seed"], 803))
    learner = engine.enter(initial)
    original_hash = hashes(learner)
    last = -1
    if latest.exists():
        step, learner, stream = read_state(latest, (jnp.int32(0), learner, stream))
        last = int(step)
        if last not in grid:
            raise ValueError(f"Navigation resume has unexpected update: {root}")
        progress.skipped += last
        print(f"[resume] navigation {root.name} u{last}", flush=True)
    checkpoints = set(grid)
    mask = jnp.ones(1, dtype=bool)
    points = []
    for update in range(grid[-1] + 1):
        if update > last and update:
            learner, stream, _ = engine.update(learner, stream, False, mask, 0.)
            progress.done += 1
        if update not in checkpoints:
            continue
        path = root / f"u{update:05d}.npz"
        if update > last:
            near = np.asarray(engine.trace(learner.weights, worlds, key(spec["seed"], 804)))
            _archive(path, near=near)
        else:
            with np.load(path, allow_pickle=False) as fs:
                near = fs["near"]
        points.append(dict(update=update, steps=update*progress.batch,
                           **measure(near, engine.env.test)))
        if update > last:
            state = (jnp.int32(update), learner, stream)
            save_state(latest, state)
            if update == grid[1]:
                restored = read_state(latest, state)
                if not all(np.array_equal(left, right) for left, right in zip(
                        jax.tree.leaves(state), jax.tree.leaves(restored), strict=True)):
                    raise RuntimeError(f"Navigation checkpoint round trip failed: {root}")
            if update % spec["log_every"] == 0 or update == grid[-1]:
                progress.print(f"navigation {root.name} u{update}/{grid[-1]}")
    if not all(np.isfinite(p).all() for p in jax.tree.leaves(learner)):
        raise FloatingPointError(f"Non-finite navigation learner: {root}")
    csv_file(root / "curve.csv", points)
    dump(root / "complete.json", dict(updates=grid[-1], start=original_hash, end=hashes(learner)))
    return points


def run(root, spec, checkpoints):
    import fcntl
    import jax
    import jax.numpy as jnp
    from .runner import Progress, key

    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = dict(spec=spec, source=_sources(), navigation=file_hash(Path(__file__)),
                        checkpoints={f"{label}_{team}": file_hash(p) for (label, team), p in checkpoints.items()})
        token = root / "inputs.json"
        if token.exists():
            if load(token) != identity:
                raise ValueError("Navigation configuration or source changed. Choose another --out")
        else:
            if any(p.name != "run.lock" for p in root.iterdir()):
                raise ValueError("Missing navigation run configuration")
            dump(token, identity)
        engine, team_engine = build_engine(spec)
        cases = engine.env.test
        _archive(root / "eval_cases.npz", **cases)
        worlds = engine.reset_batch(False, jax.random.split(key(spec["seed"], 805), spec["episodes"]))
        positions = jnp.asarray(np.stack((cases["start"], cases["goal"]), axis=1))
        worlds = jax.vmap(engine.env.place)(worlds, positions)

        archive_template = team_engine.initialize(key(spec["seed"], 11))
        runs = [("scratch", "scratch", "-", engine.initialize(key(spec["seed"], 806)))]
        for (label, team), path in checkpoints.items():
            team_state = archive_template._replace(weights=read_state(path, archive_template.weights))
            runs.extend((label, team, member, slice_member(team_state, index))
                        for index, member in enumerate("ABC"))
        progress = Progress(len(runs) * spec["nav_updates"], engine.c)
        scores = []
        for label, team, member, initial in runs:
            path = root / f"{label}_{team}_{member}"
            if (path / "complete.json").is_file():
                points = records(path / "curve.csv")
                progress.skipped += spec["nav_updates"]
                print(f"[skip] {path.name}", flush=True)
            else:
                points = train(path, engine, initial, worlds, spec, progress)
            row = dict(sequence=label, team=team, member=member)
            for metric in (k for k in points[0] if k not in ("update", "steps")):
                result = profile([float(p["steps"]) for p in points], [float(p[metric]) for p in points])
                row.update({f"{metric}_{k}": v for k, v in result.items()})
            scores.append(row)
            csv_file(root / "scores.csv", scores)
            print(f"[navigation result] {path.name} arrival AUC={row['arrival_rate_auc']:.4f} "
                  f"gain={row['arrival_rate_gain_auc']:+.4f}, "
                  f"steps near gain={row['steps_near_gain_auc']:+.2f}", flush=True)
        progress.print("finished navigation")
        print("Results:", root, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=512)
    parser.add_argument("--input", type=Path, default=Path("results/mpe_sl_1224"))
    parser.add_argument("--first", type=Path, default=Path("results/mpe_order_first_1002"))
    parser.add_argument("--original", type=Path, default=Path("results/mpe_main_h21_h24"))
    parser.add_argument("--swapped", type=Path, default=Path("results/mpe_order_swap_prefix"))
    parser.add_argument("--out", type=Path, default=Path("results/mpe_navigation_1002"))
    args = parser.parse_args()
    output = args.out / f"seed{args.seed}"
    archives = (args.input, args.first, args.original, args.swapped)
    if any(output.resolve().is_relative_to(p.resolve()) for p in archives):
        parser.error("Navigation output must be outside the source archives")
    spec, checkpoints = sources(*archives, args.seed)
    if args.updates < 1 or args.updates % spec["eval_every"]:
        parser.error("--updates must be a positive multiple of the evaluation cadence")
    run(output, dict(spec, nav_updates=args.updates), checkpoints)


if __name__ == "__main__":
    main()
