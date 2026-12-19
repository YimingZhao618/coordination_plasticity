"""Atomic files. No executable pickle, no implicit checkpoint discovery across experiments."""

import csv
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np


def put(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.part")
    with tmp.open("wb") as f:
        if callable(content):
            content(f)
        else:
            f.write(content)
    tmp.replace(path)


def dump(path, data):
    put(
        path,
        (
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        ).encode(),
    )


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_file(path, rows):
    import io

    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    put(path, s.getvalue().encode("utf-8-sig"))


def fingerprint(c):
    h = hashlib.sha256(json.dumps(asdict(c), sort_keys=True).encode())
    root = Path(__file__).parent
    src = [
        root / k
        for k in ("ippo.py", "kitchen.py", "protocol.py", "runner.py", "storage.py",
                  "metrics.py", "handoffs.py", "diagnostics.py", "v2_cli.py",
                  "v2_protocol.py", "v2_kitchen.py", "v2_runner.py", "observations.py",
                  "history_layouts.py", "history_kitchen.py", "personal_kitchen.py",
                  "full_runner.py", "full_report.py")
    ]
    for f in [*src, *sorted((root / "_meal").rglob("*.py"))]:
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def result_root(c, out):
    return Path(out) / (c.phase + "_" + fingerprint(c)[:12])


def save_state(path, state):
    from flax import serialization

    put(path, serialization.to_bytes(state))


def read_state(path, template):
    import jax
    from flax import serialization

    return jax.tree.map(
        jax.numpy.asarray, serialization.from_bytes(template, path.read_bytes())
    )


def hashes(learner):
    import jax

    results = []
    tree = jax.tree.leaves(jax.device_get(learner))
    for i in range(tree[0].shape[0]):
        h = hashlib.sha256()
        for a in tree:
            h.update(np.asarray(a[i]).tobytes())
        results.append(h.hexdigest())
    return results
