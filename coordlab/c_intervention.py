"""Resume one L-group AB checkpoint under crossed C and reward interventions."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

import jax.numpy as j
import numpy as np

from .adaptation_trials import (entry_from, evaluation_schedule, restore_joint,
                                run_branch, measure)
from .h19_transfer import source_config
from .order_kitchen import OrderKitchen
from .order_recurrent import RecurrentEngine
from .order_runner import evaluate
from .runner import Progress
from .storage import load, dump


class PotEvaluation(OrderKitchen):
    """Additional evaluation events, outside training reward and observation."""
    def step(self, board, state, actions):
        after, deliveries, bonus, events = super().step(board, state, actions)
        pot = after.kitchen.grid[self.pot][1]
        ready = (pot & 2) != 0
        flags = j.array([ready, ready & ((pot & ~3) == state.kitchen.recipe)])
        return after, deliveries, bonus, j.concatenate((events, flags))


def measure_pot(evaluator, c, seed, target, n, point, model):
    # Keep the original ten fields for the existing score/episode schema.
    # Evaluate all twelve fields in one rollout and persist the pot counts.
    cache = point / 'pot.json'
    def standard(*args):
        events, actions = evaluator(*args)
        data = np.asarray(events)
        ready = data[:, :, 10].astype(bool)
        t = ready.argmax(1)
        right = ready.any(1) & data[np.arange(len(t)), t, 11].astype(bool)
        counts = {}
        for i in (0, 1):
            group = data[:, 0, 0] == i
            counts[f'order{i}_episodes'] = int(group.sum())
            counts[f'order{i}_first_pot_ready'] = int(ready[group].any(1).sum())
            counts[f'order{i}_first_pot_correct'] = int(right[group].sum())
        dump(cache, counts)
        return events[:, :, :10], actions
    row = measure(standard, c, seed, target, n, point, model)
    return {**row, **load(cache)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('results/c_intervention'))
    p.add_argument('--task', choices=('alpha','beta'), default='beta', help='Old rule')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--mark', type=int, default=114)
    p.add_argument('--reward', choices=('decay','hold'), required=True)
    p.add_argument('--routes', nargs='+', choices=('AB','ABC','C'), default=['AB','ABC','C'])
    p.add_argument('--audit-only', action='store_true')
    args = p.parse_args()
    args.history = 'H20_L'
    args.mode = 'intervention'
    args.target = 'alpha' if args.task == 'beta' else 'beta'
    c = source_config(args.root)
    if args.mark <= 0 or len(set(args.routes)) != len(args.routes):
        p.error('Choose a positive saved update and distinct routes')
    marks = evaluation_schedule(c, args.mark)
    env = OrderKitchen(3,recurrent=True)
    branch_config = replace(c,marks=marks)
    coefficient = c.shaping * max(0., 1-args.mark*c.envs*c.rollout/c.shaping_steps)
    if args.reward == 'hold':
        # An infinite decay horizon keeps the original schedule constant at the fork value.
        branch_config = replace(branch_config, shaping=coefficient, shaping_steps=float('inf'))
    engine = RecurrentEngine(branch_config,env,shared=False)
    trainer = RecurrentEngine(c,env,shared=c.shared_policy)
    entry = entry_from(args.root,args.history,args.task,args.seed,trainer,engine)
    base = args.root / f'seed{args.seed}' / f'H20_L_{args.task}'
    model, stream, digest = restore_joint(base,entry,engine,args.seed,args.task,args.target,args.mark)
    print(f'Fork u{args.mark}, reward={args.reward}, next coefficient={coefficient:.6f}', flush=True)
    if args.audit_only:
        return
    folder = args.out / f'seed{args.seed}' / args.task / f'u{args.mark:05}' / args.reward
    if folder.resolve().is_relative_to(args.root.resolve()):
        p.error('Use a separate output directory')
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'run.lock').open('a') as lock:
        if sys.platform != 'win32':
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = dict(source=digest, config=load(args.root/'config.json'), task=args.task,
                    seed=args.seed, start=args.mark, reward=args.reward, schema=1)
        manifest = folder/'inputs.json'
        if manifest.exists() and load(manifest)!=info:
            raise ValueError('Output belongs to a different experiment')
        dump(manifest,info)
        evaluator = evaluate(PotEvaluation(3,recurrent=True),engine.c,engine)
        progress = Progress((marks[-1]-marks[0])*len(args.routes),engine.c)
        for route in args.routes:
            run_branch(args,folder/route,engine,evaluator,model,stream,route,progress,measure_pot)


if __name__ == '__main__':
    main()
