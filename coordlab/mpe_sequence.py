"""Three equal-permission agents, continuous MEAL SimpleSpread task switches."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

from ._meal.env.mpe.mpe_env import make_mpe_sequence
from .ippo import Engine, Learner, actors, init_mlp, select_members
from .protocol import Config
from .runner import key
from .storage import csv_file, dump, hashes, load, read_state, save_state


class World(NamedTuple):
    state: object
    rng: object


class Spread:
    num_agents = 3
    def __init__(self, geometry):
        self.native = make_mpe_sequence(1, geometry)[0]
        self.obs_size = self.native.observation_space().shape[0]
        self.actions = self.native.action_space().n
        self.horizon = self.native.max_steps + 1

    def reset(self, _, rng):
        a,b = jax.random.split(rng)
        return World(self.native.reset(a)[1], b)

    def obs(self, _, world):
        obs = self.native.get_obs(world.state)
        return j.stack([obs[name] for name in self.native.agents])

    def step(self, _, world, action):
        a,b = jax.random.split(world.rng)
        _, state, rewards, _, info = self.native.step_env(
            a,world.state,dict(zip(self.native.agents,action,strict=True)))
        return (World(state,b), j.zeros(3,j.int32),
                j.stack([rewards[name] for name in self.native.agents]), info['coverage_fraction'])

    def done(self, world):
        return world.state.done.all()

    def forced_wait(self, world):
        return j.zeros(3,bool)


class SpreadPPO(Engine):
    def _initialize(self, rng):
        def build(k):
            a,v = jax.random.split(k)
            return dict(actor=init_mlp(a,self.obs_size,self.c.hidden,self.env.actions,.01),
                        critic=init_mlp(v,self.obs_size,self.c.hidden,1,1.))
        w = jax.vmap(build)(jax.random.split(rng,3))
        return Learner(w,jax.vmap(self.tx.init)(w))

    def _reward(self, ds, bonus, previous, shaping):
        return bonus

    def _eval(self, weights, board, rng, mask):
        reset, actions = jax.random.split(rng)
        worlds = self.reset_batch(board,jax.random.split(reset,self.c.episodes))
        def tick(s,k):
            logits,_,_ = actors(weights,self.view(board,s))
            new,_,reward,coverage = self.move(board,s,jax.random.categorical(k,logits))
            return new,(coverage.mean(),reward.mean())
        _,(coverage,reward) = jax.lax.scan(tick,worlds,jax.random.split(actions,self.env.horizon))
        return coverage.mean(),reward.sum()


def schedule(history,length,map_seed,targets):
    last = map_seed+length-1
    past = {'S':[last], 'R':[last]*length, 'L':list(range(map_seed,last+1))}[history]
    return past + list(targets),len(past)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--history',choices=['S','R','L'],required=True)
    p.add_argument('--history-length',type=int,default=20)
    p.add_argument('--map-seed',type=int,default=100)
    p.add_argument('--targets',nargs='+',type=int,default=[1000,1001,1002,1003])
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--updates',type=int,required=True,help='IPPO updates per stage')
    p.add_argument('--envs',type=int,default=32)
    p.add_argument('--episodes',type=int,default=64)
    p.add_argument('--eval-every',type=int,default=8)
    p.add_argument('--reference',type=Path,help='Independent frozen reference team weights')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if min(a.history_length,a.updates,a.envs,a.episodes,a.eval_every)<1:
        p.error('Budgets must be positive')
    targets=set(a.targets)
    if len(targets)!=len(a.targets) or targets.intersection(range(a.map_seed,a.map_seed+a.history_length)):
        p.error('Use distinct held-out target layouts')
    maps,n = schedule(a.history,a.history_length,a.map_seed,a.targets)
    spec = dict(vars(a),out=str(a.out),reference=str(a.reference) if a.reference else None,
                reference_sha256=sha256(a.reference.read_bytes()).hexdigest() if a.reference else None,
                maps=maps,schema=1)
    a.out.mkdir(exist_ok=True,parents=True)
    manifest=a.out/'inputs.json'
    if manifest.exists() and load(manifest)!=spec:
        raise ValueError('Choose separate output for a changed run')
    if not manifest.exists() and any(a.out.iterdir()):
        raise ValueError('Use a dedicated output directory')
    dump(manifest,spec)
    model=None
    engines={}
    for i,geometry in enumerate(maps):
        if geometry not in engines:
            env=Spread(geometry)
            opts=asdict(Config(envs=a.envs,episodes=a.episodes,rollout=32,horizon=env.horizon))
            opts.pop('sr_window')
            engines[geometry]=SpreadPPO(SimpleNamespace(**opts),env)
        eng=engines[geometry]
        if model is None:
            model=eng.initialize(key(a.seed,11))
            ref=read_state(a.reference,model.weights) if a.reference else None
        stage=a.out/f'{i+1:02}_map{geometry}'
        end=stage/'joint.msgpack'
        if end.exists():
            model=read_state(end,model)
            continue
        tag = (21,i-n) if i>=n else (20,i)
        routes=['ABC'] if i<n else ['A','B','C','ABC']
        for route in routes:
            mask=j.array([r in route for r in 'ABC'])
            start=model
            if ref is not None and route!='ABC':
                start=Learner(select_members(mask,model.weights,ref),model.optim)
            # Every branch, including the continuing team, resets Adam at each task boundary.
            branch=eng.enter(start)
            initial=hashes(branch)
            stream=eng.start(False,key(a.seed,*tag))
            rows=[]
            for u in range(a.updates+1):
                if u:
                    branch,stream,_=eng.update(branch,stream,False,mask,0.)
                if u%a.eval_every==0 or u==a.updates:
                    coverage,reward=eng.evaluate(branch.weights,False,key(a.seed,31,geometry),mask)
                    rows.append(dict(update=u,steps=u*a.envs*eng.c.rollout,coverage=float(coverage),
                                     mean_member_return=float(reward)))
                    csv_file(stage/route/'curve.csv',rows)
            outgoing=hashes(branch)
            if any(initial[j]!=outgoing[j] for j in range(3) if not bool(mask[j])):
                raise AssertionError('Frozen member changed')
            score=np.array([r['coverage'] for r in rows])
            area=float(np.trapezoid(score,[r['update'] for r in rows])/a.updates) if hasattr(np,'trapezoid') else float(np.trapz(score,[r['update'] for r in rows])/a.updates)
            dump(stage/route/'scores.json',dict(incoming=initial,outgoing=outgoing,
                 coverage_start=float(score[0]),coverage_auc=area,gain_auc=area-float(score[0]),
                 coverage_end=float(score[-1]),horizon=eng.env.horizon))
            print(f'{i+1}/{len(maps)} map={geometry} {route} coverage AUC={area:.4f}',flush=True)
            if route=='ABC':
                model=branch
                save_state(stage/'weights.msgpack',model.weights)
                save_state(end,model)


if __name__=='__main__':
    main()
