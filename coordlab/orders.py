"""Run the OvercookedV2 order experiments via python -m coordlab.orders."""

import argparse
import hashlib
from dataclasses import replace
import json
from pathlib import Path

from .history_layouts import schedule
from .storage import csv_file, result_root
from .v2_protocol import HISTORIES, ROUTES, V2Config


def jobs_for(c, members, seeds, tasks, switch, history, group):
    routes = [r for r in ROUTES if members == 3 or r != "ABC"] if switch else []
    jobs = []
    for seed in seeds:
        for task in tasks:
            other = "beta" if task == "alpha" else "alpha"
            sequence = [task if t == "alpha" else other for t in HISTORIES[history]]
            name = f"{history}_{task}" if group == "S" else f"H20_{group}_{task}"
            jobs.append(dict(seed=seed, name=name, maps=list(schedule(seed, group)),
                             sequence=sequence, target=other, routes=routes))
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "plan", "run", "report"))
    p.add_argument("--members", required=True, type=int, choices=(2, 3))
    p.add_argument("--config", default="configs/orders_rnn.json")
    p.add_argument("--policy", choices=("shared", "independent"), help="Recurrent self-play parameter sharing")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--out", default="results/orders")
    p.add_argument("--task", choices=("alpha", "beta", "both"), default="both")
    p.add_argument("--switch", action="store_true", help="Adapt from the last saved history checkpoint")
    p.add_argument("--history", choices=tuple(HISTORIES), default="short")
    p.add_argument("--group", choices=("S", "M", "L", "R", "L_blocked"), default="S")
    p.add_argument("--require-gpu", action="store_true")
    a = p.parse_args()
    raw = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
    if raw.get("phase", "").startswith("v2_orders_rnn"):
        from .order_recurrent import RecurrentConfig
        c = RecurrentConfig.load(a.config)
        if a.policy:
            c = replace(c, shared_policy=a.policy == "shared")
        if c.shaping_steps is None or c.envs % c.minibatches or not 0 <= c.lr_warmup < 1 or c.max_grad_norm <= 0:
            p.error("Recurrent config requires shaping_steps, sequence minibatches, and a valid LR schedule")
    else:
        if a.policy:
            p.error("--policy only applies to recurrent training")
        c = V2Config.load(a.config)
    if not c.phase.startswith("v2_orders"):
        p.error("Use configs/orders_rnn.json or an orders experiment config")
    seeds = a.seeds or c.seeds
    if len(set(seeds)) != len(seeds) or set(seeds) - set(c.seeds):
        p.error("Select distinct seeds from the configuration")
    if a.group != "S" and (a.members != 3 or a.history != "short"):
        p.error("Previous kitchen maps require three cooks and --history short")
    tasks = ("alpha", "beta") if a.task == "both" else (a.task,)
    jobs = jobs_for(c, a.members, seeds, tasks, a.switch, a.history, a.group)
    total = sum((len(x["sequence"]) + len(x["maps"])) * c.history_updates
                + max(0, len(x["routes"])-1) * c.marks[-1] for x in jobs)
    src = Path(__file__).parent
    digest = hashlib.sha256()
    for f in sorted(src.glob("order*.py")) + sorted((src / "_ocv2").glob("*.py")):
        digest.update(f.read_bytes().replace(b"\r\n", b"\n"))
    root = result_root(c, a.out) / f"team{a.members}_{digest.hexdigest()[:12]}"
    print("Output", root.resolve(), flush=True)
    if a.action == "plan":
        print(json.dumps(dict(jobs=jobs, updates_including_saved=total,
                              steps_including_saved=total*c.envs*c.rollout), indent=2))
        return
    import jax
    if a.require_gpu and jax.default_backend() != "gpu":
        raise RuntimeError("GPU requested, check the meal environment")
    if a.action == "check":
        from .order_audit import audit
        rows = audit(a.members)
        csv_file(root / "audit.csv", rows)
        for row in rows:
            print(row)
        print("Checked", len(rows), "one-order scenarios")
        return
    from .order_runner import train, report
    if a.action == "run":
        train(c, a.members, root, jobs, total)
    report(c, root, jobs)


if __name__ == "__main__":
    main()
