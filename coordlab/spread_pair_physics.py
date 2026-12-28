"""Fixed-opening Spread and reference rollouts under the native physics."""
from dataclasses import asdict
from types import SimpleNamespace

import jax
import jax.numpy as j
import numpy as np

from .mpe_evaluation import Evaluation
from .mpe_sequence import Spread, SpreadPPO
from .protocol import Config
from .runner import key
from .spread_layout_pairs import ASSIGNMENTS, GOAL_RADIUS, MEMBERS, Paths


def place_opening(world, opening):
    """Replace member and landmark starts while keeping the environment's obstacles."""
    position = world.state.p_pos.at[:6].set(opening)
    return world._replace(state=world.state.replace(p_pos=position))


class PairedSpread(Spread):
    def __init__(self, centers, radii, training):
        super().__init__(300)
        self.native._obstacle_positions = j.asarray(centers, dtype=j.float32)
        self.native.rad = self.native.rad.at[6:].set(j.asarray(radii, dtype=j.float32))
        self.training = j.asarray(training)

    def reset(self, board, rng):
        world = super().reset(board, rng)
        sample = jax.random.randint(jax.random.fold_in(rng, 875), (), 0, len(self.training))
        return place_opening(world, self.training[sample])


def pair_engine(centers, radii, training, spec):
    env = PairedSpread(centers, radii, training)
    config = asdict(Config(envs=spec["envs"], episodes=spec["episodes"], rollout=32, horizon=100))
    config.pop("sr_window")
    return SpreadPPO(SimpleNamespace(**config), env)


def worlds(engine, openings, seed):
    states = engine.reset_batch(False, jax.random.split(key(seed, 870), len(openings)))
    return jax.vmap(place_opening)(states, j.asarray(openings))


def evaluation(engine, spec, label, openings, matched_seed):
    result = Evaluation(engine, spec, label)
    result.natural = worlds(engine, openings, spec["seed"])
    result.actions = key(spec["seed"], matched_seed)
    return result


def physical_reference(engine, openings, seed):
    """Replay each assignment with the same fixed set of waypoint controllers."""
    native = engine.env.native
    geometry = Paths(np.asarray(native._obstacle_positions), np.asarray(native.rad[6:]))
    all_paths = geometry.paths(openings, waypoints=True)
    paths = j.asarray(all_paths[:, MEMBERS, ASSIGNMENTS])
    points = j.asarray(openings)
    # The same speeds and staggered departures are attempted for every assignment.
    speeds = j.asarray([0.70, 1.05, 1.45, 1.05, 1.05, 1.05])
    delays = j.asarray([[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 4, 8], [8, 0, 4], [4, 8, 0]])
    forces = j.asarray([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], dtype=j.float32)
    num_settings = len(speeds)
    base = worlds(engine, np.repeat(openings, len(ASSIGNMENTS) * num_settings, axis=0), seed)
    paths = j.repeat(paths.reshape(-1, 3, paths.shape[-2], 2), num_settings, axis=0)
    goals = points[:, 3:][:, ASSIGNMENTS].reshape(-1, 3, 2)
    goals = j.repeat(goals, num_settings, axis=0)
    speed = j.tile(speeds, len(openings) * len(ASSIGNMENTS))
    delay = j.tile(delays, (len(openings) * len(ASSIGNMENTS), 1))

    @jax.jit
    def replay(initial, waypoints, target, speed, delay):
        def tick(carry, step):
            current, cursor = carry
            pos, vel = current.state.p_pos[:, :3], current.state.p_vel[:, :3]
            waypoint = j.take_along_axis(waypoints, cursor[..., None, None], axis=2).squeeze(2)
            close = j.linalg.norm(waypoint - pos, axis=-1) < 0.115
            cursor = j.minimum(cursor + close.astype(j.int32), waypoints.shape[2] - 1)
            waypoint = j.take_along_axis(waypoints, cursor[..., None, None], axis=2).squeeze(2)
            delta = waypoint - pos - vel * native.dt
            desired = delta * j.minimum(4., speed[:, None, None] /
                                         j.maximum(j.linalg.norm(delta, axis=-1, keepdims=True), 1e-6))
            predicted = vel[..., None, :] * (1 - native.damping) + forces * native.accel[0] * native.dt
            move = ((predicted - desired[..., None, :]) ** 2).sum(-1).argmin(-1)
            nxt, _, reward, coverage = engine.move(False, current, j.where(step >= delay, move, 0))
            hit = (j.linalg.norm(nxt.state.p_pos[:, :3] - target, axis=-1) < GOAL_RADIUS).all(1)
            return (nxt, cursor), (hit, reward.mean(1), coverage)

        _, (hit, reward, coverage) = jax.lax.scan(
            tick, (initial, j.zeros((len(waypoints), 3), j.int32)), j.arange(100))
        first = j.where(hit.any(0), hit.argmax(0) + 1, 101)
        return hit.sum(0), reward.sum(0), coverage.mean(0), first

    data = [np.asarray(v).reshape(len(openings), 6, num_settings)
            for v in replay(base, paths, goals, speed, delay)]
    # Use coverage reward to break occupancy ties, without changing the assignment criterion.
    chosen = np.lexsort((data[1], data[0]), axis=-1)[..., -1, None]
    return {name: np.take_along_axis(values, chosen, axis=-1)[..., 0]
            for name, values in zip(("full_steps", "reward", "coverage", "first_full"), data, strict=True)}
