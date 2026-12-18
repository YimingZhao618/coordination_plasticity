
"""Observation channels shared by all kitchens and personal probes."""

import jax
import jax.numpy as j

WIDTH, HEIGHT = 7, 9
OBS_SIZE = HEIGHT * WIDTH * 19 + 10


def encode(tiles, walls, counters, progress, positions, dirs, inventory, allowed,
           ready, hold, source, requirement, own_positions=None, own_dirs=None):
    # Counter identities remain visible when they hold an item. A separate
    # spatial access channel records which side of each device can be used.
    objects = jax.nn.one_hot(tiles, 10)[..., 2:]
    pos = j.zeros((3, HEIGHT, WIDTH), j.float32).at[
        j.arange(3), positions[:, 1], positions[:, 0]
    ].set(1)
    direction = pos * ((dirs[:, None, None] + 1) / 4)
    common = j.concatenate((
        objects, walls[..., None], counters[..., None], progress[..., None],
        j.moveaxis(pos, 0, -1), j.moveaxis(direction, 0, -1),
    ), axis=-1)
    own_positions = positions if own_positions is None else own_positions
    own_dirs = dirs if own_dirs is None else own_dirs
    local = j.zeros_like(pos).at[j.arange(3), own_positions[:, 1], own_positions[:, 0]].set(1)
    spatial = j.concatenate((
        j.broadcast_to(common, (3, *common.shape)), allowed[..., None], local[..., None],
    ), axis=-1).reshape(3, -1)
    private = j.concatenate((
        jax.nn.one_hot(inventory, 4), jax.nn.one_hot(ready, 2),
        hold[:, None], source[:, None], requirement[:, None], own_dirs[:, None] / 3.0,
    ), axis=1)
    # Time is already represented by the episode process and is omitted from
    # the observation, so no clock or task identifier leaks a rule change.
    return j.concatenate((spatial, private), axis=1).astype(j.float32)

