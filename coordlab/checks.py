import tempfile
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np

from .ippo import Engine, mask_for
from .kitchen import audit
from .protocol import BASELINE, ROUTES, Map, history_maps, target
from .runner import key
from .storage import csv_file, dump, hashes, read_state, save_state


def check(c, folder):
    print("Device", jax.devices(), flush=True)
    maps = audit(c, folder)
    dump(folder / "maps.json", maps)
    # Tiny update test. Horizons, transition kernel, reference style and #agents are unchanged.
    tiny = replace(
        c,
        phase="smoke",
        envs=2,
        rollout=8,
        hidden=16,
        epochs=1,
        minibatches=2,
        episodes=2,
    )
    e = Engine(tiny)
    simulate = jax.jit(e.env.scripted)
    tasks = []
    for seed in c.seeds:
        for i, m in {
            **history_maps(seed, c.shuffle_early),
            21: Map("high", *BASELINE),
        }.items():
            board = e.env.board(m)
            delivered, _, _, _ = simulate(
                board, np.ones(3, bool), c.reference, False, c.low_ref_cap
            )
            if int(delivered.sum()) < c.orders:
                raise RuntimeError(f"Script failed seed {seed}, map {i}")
            tasks.append(
                {
                    "seed": seed,
                    "map": i,
                    "kind": m.level,
                    "served": int(delivered.sum()),
                }
            )
    csv_file(folder / "scripted_history.csv", tasks)
    b = e.env.board(target(tiny.pairs[0], "high"))
    model = e.initialize(key(9001, 0))
    stream = e.start(b, key(9001, 1))
    stream = stream._replace(
        state=stream.state.replace(time=stream.state.time + c.horizon - 3)
    )
    original = hashes(model)
    if len(set(original)) != 3:
        raise RuntimeError("Learners have identical initial weights")
    records = {}
    for route, active in ROUTES.items():
        updated, s, metrics = e.update(model, stream, b, mask_for(route), np.float32(1))
        changed = [x != y for x, y in zip(original, hashes(updated))]
        np.testing.assert_array_equal(changed, active)
        np.testing.assert_array_equal(s.state.time, np.array([5, 5]))
        if not np.all(np.isfinite(metrics["loss"])):
            raise RuntimeError("Invalid update")
        records[route] = {"changed": changed, "hashes": hashes(updated)}
    with tempfile.TemporaryDirectory() as temp:
        f = Path(temp) / "state.msgpack"
        save_state(f, (updated, s))
        m2, s2 = read_state(f, (model, stream))
        r1 = e.update(updated, s, b, mask_for("J"), np.float32(1))
        r2 = e.update(m2, s2, b, mask_for("J"), np.float32(1))
        for x, y in zip(jax.tree.leaves(r1), jax.tree.leaves(r2)):
            np.testing.assert_array_equal(x, y)
    dump(
        folder / "checks.json",
        {
            "start": original,
            "updates": records,
            "restore_same_trace": True,
            "reset_at_horizon": True,
            "script_replay": True,
            "device": str(jax.devices()[0]),
        },
    )
    print(
        "PASS: map, freeze, reset, scripted replay, checkpoint -> identical next rollout and update."
    )


def replay(c, root, seed, history, pair, level, route, mark, episode):
    if (
        history not in c.histories
        or pair not in c.pairs
        or mark not in c.marks
        or not 0 <= episode < c.episodes
    ):
        raise ValueError("Requested trial not configured.")
    f = (
        root
        / f"seed{seed}"
        / history
        / f"D{pair}"
        / level
        / route
        / f"u{mark:05}"
        / "eval.npz"
    )
    with np.load(f) as z:
        dirs = z["directions"][episode]
        acts = z["actions"][:, episode].astype(np.int32)
        ds = z["delivered"][episode]
        events = z["events"][episode]
    env = Engine(c).env
    b = env.board(target(pair, level))
    pos, inv, maze, soups, ev = map(np.asarray, jax.jit(env.replay)(b, dirs, acts))
    np.testing.assert_array_equal(ds, soups.sum(0))
    np.testing.assert_array_equal(ev.sum(0), events)
    names = ["up", "down", "right", "left", "wait", "interact"]
    objects = {1: "empty", 3: "onion", 5: "plate", 9: "soup"}
    rows = []
    for i in range(c.horizon):
        row = {"step": i + 1, "orders": int(soups[: i + 1].sum())}
        for j, a in enumerate("ABC"):
            row[a + "_action"] = names[acts[i, j]]
            row[a + "_xy"] = str(tuple(map(int, pos[i, j])))
            row[a + "_hand"] = objects[int(inv[i, j])]
        row["pot_status"] = str(maze[i, :, :, 2][maze[i, :, :, 0] == 8].tolist())
        rows.append(row)
    output = f.parent / f"replay_{episode}.csv"
    csv_file(output, rows)
    print("Replay matched all deliveries and events.", output)
