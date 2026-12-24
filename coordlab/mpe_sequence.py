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
from .mpe_evaluation import Evaluation
from .mpe_metrics import OUTCOMES, auc, groups, paired
from .mpe_protocol import schedule, routes
from .mpe_report import arrays
from .protocol import Config
from .runner import key
from .storage import csv_file, dump, hashes, load, read_state, save_state


class World(NamedTuple):
    state: object
    rng: object


class Spread:
    num_agents = 3
    def __init__(self, geometry, horizon=100):
        self.native = make_mpe_sequence(1, geometry, max_steps=horizon)[0]
        # The vendored constructor drops max_steps; step_env tests the pre-step
        # counter starting at zero. Set it before any JIT sees this instance.
        self.native.max_steps = horizon - 1
        # MEAL's discrete lax.select expects a scalar per agent. set_actions
        # supplies a singleton column, so flatten just that axis before vmap.
        decode = self.native.action_decoder
        self.native.action_decoder = lambda idx, acts: decode(idx, acts.reshape((3,)))
        self.horizon = horizon
        self.obs_size = self.native.observation_space().shape[0]
        self.actions = self.native.action_space().n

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
    def __init__(self, config, environment):
        super().__init__(config, environment)
        self.trace = jax.jit(self._trace)

    def _trace(self, weights, worlds, action_key, order):
        """One frozen rollout. Reorder observation slots only, never world coordinates."""
        def policy(s):
            x = self.view(False, s)
            slots = x[..., 4:10].reshape((*x.shape[:-1], 3, 2))
            x = x.at[..., 4:10].set(j.take(slots, order, axis=-2).reshape(x[..., 4:10].shape))
            return actors(weights, x)[0]

        def tick(s, k):
            a = jax.random.categorical(k, policy(s))
            nxt, _, r, cov = self.move(False, s, a)
            return nxt, dict(agents=nxt.state.p_pos[:, :3], actions=a.astype(j.int8),
                             rewards=r, coverage=cov, done=nxt.state.done.all(-1))

        _, data = jax.lax.scan(tick, worlds, jax.random.split(action_key, self.env.horizon))
        data = jax.tree.map(lambda x: j.swapaxes(x, 0, 1), data)
        return dict(**data, initial_policy=jax.nn.softmax(policy(worlds), axis=-1),
                    initial=worlds.state.p_pos[:, :3],
                    goals=worlds.state.p_pos[:, 3:6], obstacles=worlds.state.p_pos[0, 6:],
                    radii=self.env.native.rad[6:], order=order)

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


def build_engine(geometry, envs, episodes):
    env = Spread(geometry)
    opts = asdict(Config(envs=envs, episodes=episodes, rollout=32, horizon=env.horizon))
    opts.pop('sr_window')
    return SpreadPPO(SimpleNamespace(**opts), env)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--history',choices=['S','R','L'],required=True)
    p.add_argument('--history-length',type=int,default=20)
    p.add_argument('--map-seed',type=int,default=100)
    p.add_argument('--common-map',type=int,default=300)
    p.add_argument('--repeat-map',type=int)
    p.add_argument('--targets',nargs='+',type=int,default=[1000,1001,1002,1003])
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--updates',type=int,required=True,help='IPPO updates per stage')
    p.add_argument('--envs',type=int,default=32)
    p.add_argument('--episodes',type=int,default=64)
    p.add_argument('--eval-every',type=int,default=4)
    p.add_argument('--peer-repeats',type=int,default=24)
    p.add_argument('--reference',type=Path,help='Independent frozen reference team weights')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--require-gpu',action='store_true')
    a=p.parse_args()
    if a.require_gpu and jax.default_backend() != 'gpu':
        raise RuntimeError('No GPU backend. Refusing a silent CPU training run.')
    if min(a.history_length,a.updates,a.envs,a.episodes,a.eval_every,a.peer_repeats)<1:
        p.error('Budgets must be positive')
    targets=set(a.targets)
    layouts = set(range(a.map_seed,a.map_seed+a.history_length-1))
    layouts.add(a.map_seed if a.repeat_map is None else a.repeat_map)
    if min(a.seed, *layouts, *targets, a.common_map) < 0 or a.common_map in layouts:
        p.error('Use nonnegative seeds and a separate common map')
    if len(targets)!=len(a.targets) or targets.intersection(layouts | {a.common_map}):
        p.error('Use distinct held-out target layouts')
    maps,n = schedule(a.history,a.history_length,a.map_seed,a.targets,a.common_map,a.repeat_map)
    spec = dict(vars(a),out=str(a.out),reference=str(a.reference) if a.reference else None,
                reference_sha256=sha256(a.reference.read_bytes()).hexdigest() if a.reference else None,
                maps=maps,schema=2)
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
            engines[geometry]=build_engine(geometry, a.envs, a.episodes)
        eng=engines[geometry]
        if model is None:
            model=eng.initialize(key(a.seed,11))
            ref=read_state(a.reference,model.weights) if a.reference else None
        stage=a.out/f'{i+1:02}_map{geometry}'
        end=stage/'joint.msgpack'
        if end.exists():
            model=read_state(end,model)
            continue
        tag = (21,geometry) if i>=n else ((22,0) if i==n-1 else (20,i))
        evaluate = Evaluation(eng, spec, geometry) if i>=n else None
        checkpoints = sorted(set(range(0, a.updates, a.eval_every)) | {a.updates})
        diagnostic = {0, min(checkpoints, key=lambda u: abs(2*u-a.updates)), a.updates}
        frozen_data = None
        for route in (routes(ref is not None) if i>=n else ['ABC']):
            mask=j.array([r in route.removeprefix('ref_') for r in 'ABC'])
            start=model
            if route.startswith('ref_'):
                start=Learner(select_members(mask,model.weights,ref),model.optim)
            # Every branch, including the continuing team, resets Adam at each task boundary.
            branch=eng.enter(start)
            initial=hashes(branch)
            stream=eng.start(False,key(a.seed,*tag))
            rows=[]
            for u in range(1 if route=='frozen' else a.updates+1):
                if u:
                    branch,stream,_=eng.update(branch,stream,False,mask,0.)
                if u%a.eval_every==0 or u==a.updates:
                    if evaluate is None:
                        coverage,reward=eng.evaluate(branch.weights,False,key(a.seed,31,geometry),mask)
                        stats=dict(coverage=float(coverage),mean_member_return=float(reward))
                    else:
                        dest = stage / route / f"u{u:05d}"
                        stats = evaluate.measure(branch.weights, dest, u in diagnostic)
                        save_state(dest / "weights.msgpack", branch.weights)
                        if u == 0 or u == a.updates:
                            metrics = arrays(dest / "stats.npz")
                            if route == 'frozen':
                                frozen_data = metrics
                            elif u == 0 and not route.startswith('ref_'):
                                if not np.array_equal(metrics["coverage"], frozen_data["coverage"]):
                                    raise AssertionError("Branch started with a different team or evaluation")
                            elif u == a.updates and not route.startswith('ref_'):
                                csv_file(stage / route / "assignment_pairs.csv", [
                                    dict(stratum=name, **paired(frozen_data, metrics, selected))
                                    for name, selected in groups(frozen_data)
                                ])
                    rows.append(dict(update=u,steps=u*a.envs*eng.c.rollout,**stats))
                    csv_file(stage/route/'curve.csv',rows)
            outgoing=hashes(branch)
            if any(initial[j]!=outgoing[j] for j in range(3) if not bool(mask[j])):
                raise AssertionError('Frozen member changed')
            score=np.array([r['coverage'] for r in rows])
            fields = OUTCOMES if evaluate is not None else ('coverage','mean_member_return')
            areas = {k+'_auc': (auc([r['steps'] for r in rows], [r[k] for r in rows])
                                 if len(rows)>1 else rows[0][k]) for k in fields}
            area = areas["coverage_auc"]
            dump(stage/route/'scores.json',dict(incoming=initial,outgoing=outgoing,
                 coverage_start=float(score[0]),gain_auc=area-float(score[0]),
                 coverage_end=float(score[-1]),horizon=eng.env.horizon,**areas))
            print(f'{i+1}/{len(maps)} map={geometry} {route} coverage AUC={area:.4f}',flush=True)
            save_state(stage/route/'weights.msgpack',branch.weights)
            if route=='ABC':
                model=branch
                save_state(stage/'weights.msgpack',model.weights)
                save_state(end,model)


if __name__=='__main__':
    main()
