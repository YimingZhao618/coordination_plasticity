"""Reuse completed order-history stages before a denser adaptation rerun."""

import argparse
from dataclasses import asdict, replace
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .order_recurrent import RecurrentConfig
from .orders import jobs_for
from .storage import dump, load, result_root


def prepare(source, out, sparse, dense, members, jobs):
    if replace(sparse, marks=dense.marks) != dense or not (
        set(sparse.marks) < set(dense.marks) and sparse.marks[-1] == dense.marks[-1]
    ):
        raise ValueError("Only additional evaluation marks within the old budget are supported")
    saved = load(source / "config.json")
    config = {k: tuple(v) if isinstance(v, list) else v for k, v in saved["config"].items()}
    if saved["members"] != members or asdict(sparse) != config:
        raise ValueError("Source config or team size mismatch")
    src = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(src.glob("order*.py")) + sorted((src / "_ocv2").glob("*.py")):
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    team = f"team{members}_{digest.hexdigest()[:12]}"
    if source.name != team or source.parent.name != result_root(sparse, out).name:
        raise ValueError("Source checkpoint fingerprint does not match this training code")
    root = result_root(dense, out) / team
    for job in jobs:
        rel = Path(f"seed{job['seed']}") / job["name"]
        old, dest = source / rel, root / rel
        if (old / "switch_complete.json").exists() and load(old / "switch_complete.json") != job:
            raise ValueError(f"Source switch not complete or history mismatch: {old}")
        stages = [f"stage_{i:02}_{task}" for i, task in
                  enumerate(job["sequence"], 21 - len(job["sequence"]))]
        origin = dict(source=str(old.resolve()), final=load(old / stages[-1] / "end.json")["outgoing"])
        if dest.exists():
            if (dest / "history_source.json").exists() and load(dest / "history_source.json") == origin:
                continue
            raise ValueError(f"Destination already exists with a different origin: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as temp:
            staged = Path(temp) / "history_copy"
            for i, name in enumerate(job["maps"], 20 - len(job["maps"])):
                folder = Path("history") / f"H{i:02}_{name}"
                if not all((old / folder / f).is_file() for f in ("boundary.json", "state.msgpack")):
                    raise ValueError(f"Incomplete historical kitchen: {old / folder}")
                shutil.copytree(old / folder, staged / folder)
            for stage in stages:
                if load(old / stage / "end.json")["updates"] != sparse.history_updates:
                    raise ValueError(f"Incomplete historical stage: {old / stage}")
                for n in sparse.pilot_points():
                    point = old / stage / f"u{n:05}"
                    if not (point / "summary.json").is_file() or (n and not (point / "state.msgpack").is_file()):
                        raise ValueError(f"Incomplete historical checkpoint: {point}")
                shutil.copytree(old / stage, staged / stage)
            dump(staged / "history_source.json", origin)
            staged.rename(dest)
    print("Prepared history for dense adaptation in", root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path, help="Original 16-point team directory")
    p.add_argument("--out", type=Path, default=Path("results/orders"))
    p.add_argument("--history", choices=("short", "repeat"), default="short")
    p.add_argument("--group", choices=("S", "L"), default="S")
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--task", choices=("alpha", "beta", "both"), default="both")
    args = p.parse_args()
    if args.group == "L" and args.history != "short":
        p.error("L uses 19 historical kitchens followed by one order stage (--history short)")
    sparse = RecurrentConfig.load("configs/orders_rnn_16.json")
    dense = RecurrentConfig.load("configs/orders_rnn.json")
    tasks = ("alpha", "beta") if args.task == "both" else (args.task,)
    jobs = jobs_for(sparse, 3, args.seeds, tasks, True, args.history, args.group)
    prepare(args.root, args.out, sparse, dense, 3, jobs)


if __name__ == "__main__":
    main()
