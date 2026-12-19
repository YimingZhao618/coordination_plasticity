"""Recurrent IPPO adapted from OvercookedV2 Self-Play (ICLR 2025).

Use its CNN/GRU and sequence PPO, with shared parameters during self-play.
Independent copies make it possible to freeze individual original teammates.
"""

from dataclasses import dataclass
from typing import NamedTuple
import math
from .storage import dump
from functools import partial

import flax.linen as nn
import jax
import jax.numpy as j
import numpy as np
import optax

from .ippo import Learner, norm, select_members, stats
from .v2_protocol import V2Config


@dataclass(frozen=True)
class RecurrentConfig(V2Config):
    shared_policy: bool = True
    lr_warmup: float = 0.05
    max_grad_norm: float = 0.25


class Stream(NamedTuple):
    key: j.ndarray
    state: object
    hidden: j.ndarray


class ScannedGRU(nn.Module):
    features: int

    @partial(nn.scan, variable_broadcast="params", in_axes=0, out_axes=0,
             split_rngs={"params": False})
    @nn.compact
    def __call__(self, carry, inputs):
        x, reset = inputs
        carry = j.where(reset[..., None], 0., carry)
        return nn.GRUCell(self.features)(carry, x)


class ActorCritic(nn.Module):
    # Layer widths, initializers, LayerNorm, and shared actor/critic trunk
    # follow experiments/overcooked_v2_experiments/ppo/models/{common,rnn}.py.
    hidden: int = 128

    @nn.compact
    def __call__(self, carry, inputs):
        obs, reset = inputs  # [time, actors, height, width, channels]
        t, b = obs.shape[:2]
        x = obs.reshape((t*b, *obs.shape[2:])).astype(j.float32)
        for width, kernel in ((128, 1), (128, 1), (8, 1),
                              (16, 3), (32, 3), (32, 3)):
            x = nn.Conv(width, (kernel, kernel),
                        kernel_init=nn.initializers.orthogonal(math.sqrt(2)),
                        bias_init=nn.initializers.zeros)(x)
            x = nn.relu(x)
        x = x.reshape((t, b, -1))
        x = nn.relu(nn.Dense(self.hidden,
                             kernel_init=nn.initializers.orthogonal(math.sqrt(2)))(x))
        x = nn.LayerNorm()(x)
        carry, x = ScannedGRU(self.hidden)(carry, (x, reset))
        actor = nn.relu(nn.Dense(self.hidden,
                                 kernel_init=nn.initializers.orthogonal(math.sqrt(2)))(x))
        logits = nn.Dense(6, kernel_init=nn.initializers.orthogonal(.01))(actor)
        critic = nn.relu(nn.Dense(self.hidden,
                                  kernel_init=nn.initializers.orthogonal(math.sqrt(2)))(x))
        value = nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.))(critic)[..., 0]
        return carry, logits, value


def learning_rate(c, update, total, minibatch=0):
    # The author's schedule indexes Adam steps, including all four epochs.
    steps_per_update = c.epochs * c.minibatches
    warmup = j.floor(c.lr_warmup * total).astype(j.int32) * steps_per_update
    count = update * steps_per_update + minibatch
    decay = j.maximum(total * steps_per_update - warmup, 1)
    cosine = .5 * (1 + j.cos(j.pi * j.clip((count - warmup) / decay, 0., 1.)))
    return c.lr * j.where(count < warmup, count / j.maximum(warmup, 1), cosine)


def ppo_loss(logits, value, action, old_lp, old_v, adv, target, clip, entropy_coef):
    # Normalize over this minibatch, as in the published implementation.
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    lp, entropy = stats(logits, action)
    ratio = j.exp(lp - old_lp)
    actor_loss = -j.minimum(ratio * adv, j.clip(ratio, 1-clip, 1+clip) * adv).mean()
    clipped = old_v + j.clip(value-old_v, -clip, clip)
    value_loss = .5 * j.maximum(j.square(value-target), j.square(clipped-target)).mean()
    return actor_loss + .5 * value_loss - entropy_coef * entropy.mean()


class RecurrentEngine:
    def __init__(self, c, environment, *, shared):
        self.c = c
        self.env = environment
        self.n_agents = environment.num_agents
        self.shared = shared
        self.n_policies = 1 if shared else self.n_agents
        self.obs_shape = environment.obs_shape
        if c.envs * self.n_agents // self.n_policies % c.minibatches:
            raise ValueError("Recurrent minibatches must split the actor trajectories evenly")
        self.network = ActorCritic(c.hidden)
        self.tx = optax.chain(optax.clip_by_global_norm(c.max_grad_norm),
                              optax.adam(1., eps=1e-5))
        self.reset_batch = jax.vmap(environment.reset, (None, 0))
        self.view = jax.vmap(environment.obs, (None, 0))
        self.move = jax.vmap(environment.step, (None, 0, 0))
        self.initialize = jax.jit(self._initialize)
        self.start = jax.jit(self._start)
        self.update = jax.jit(self._update)
        self.infer = jax.jit(self._infer)

    def _initialize(self, key):
        c = self.c
        h = j.zeros((1, c.hidden))
        obs = j.zeros((1, 1, *self.obs_shape))
        resets = j.zeros((1, 1), bool)
        w = jax.vmap(lambda k: self.network.init(k, h, (obs, resets)))(
            jax.random.split(key, self.n_policies))
        return Learner(w, jax.vmap(self.tx.init)(w))

    def enter(self, learner):
        # Shared self-play has one policy. Copy the exact same parameters into
        # all member slots before branching, with independent Adam states.
        count = jax.tree.leaves(learner.weights)[0].shape[0]
        if count == 1 and self.n_policies > 1:
            w = jax.tree.map(lambda x: j.repeat(x, self.n_policies, axis=0), learner.weights)
            if self.c.keep_optimizer:
                return Learner(w, jax.tree.map(
                    lambda x: j.repeat(x, self.n_policies, axis=0), learner.optim))
            return Learner(w, jax.vmap(self.tx.init)(w))
        if count != self.n_policies:
            raise ValueError("Incompatible learner sharing")
        return learner if self.c.keep_optimizer else Learner(
            learner.weights, jax.vmap(self.tx.init)(learner.weights))

    def _start(self, board, key):
        key, start = jax.random.split(key)
        state = self.reset_batch(board, jax.random.split(start, self.c.envs))
        return Stream(key, state, j.zeros((self.c.envs, self.n_agents, self.c.hidden)))

    def _pack(self, x):
        # [T,E,N,...] -> [P,T,actors_per_policy,...]. Actor order matches
        # the upstream agent-major batching. Preserve whole temporal sequences.
        t = x.shape[0]
        return x.swapaxes(1, 2).reshape(
            (t, self.n_policies, -1, *x.shape[3:])).swapaxes(0, 1)

    def _unpack(self, x, envs):
        # [P,T,actors_per_policy,...] -> [T,E,N,...].
        t = x.shape[1]
        return x.swapaxes(0, 1).reshape(
            (t, self.n_agents, envs, *x.shape[3:])).swapaxes(1, 2)

    def _infer(self, weights, hidden, obs, reset):
        envs = obs.shape[0]
        h = self._pack(hidden[None])[:, 0]
        r = j.broadcast_to(reset[:, None], obs.shape[:2])
        h, logits, value = jax.vmap(self.network.apply)(
            weights, h, (self._pack(obs[None]), self._pack(r[None])))
        return (self._unpack(h[:, None], envs)[0],
                self._unpack(logits, envs)[0], self._unpack(value, envs)[0])

    def _update(self, learner, stream, board, mask, update, total):
        c = self.c
        shape = c.shaping * j.maximum(0., 1-update*c.envs*c.rollout/c.shaping_steps)
        initial_hidden = self._pack(stream.hidden[None])[:, 0]

        def tick(s, _):
            next_key, action_key, reset_key = jax.random.split(s.key, 3)
            x = self.view(board, s.state)
            reset = s.state.time == 0
            h, logits, value = self._infer(learner.weights, s.hidden, x, reset)
            actions = jax.random.categorical(action_key, logits)
            lp, _ = stats(logits, actions)
            ns, ds, bonus, events = self.move(board, s.state, actions)
            rewards = ds.sum(-1, keepdims=True) * self.env.delivery_reward + shape * bonus
            done = ns.time >= c.horizon
            ns = jax.lax.cond(done[0],
                lambda _: self.reset_batch(board, jax.random.split(reset_key, c.envs)),
                lambda _: ns, operand=None)
            return Stream(next_key, ns, h), (x, actions, lp, value, rewards, done, reset, ds)

        stream, (obs, action, lp, old_v, rew, done, reset, ds) = jax.lax.scan(
            tick, stream, None, length=c.rollout)
        _, _, last_v = self._infer(learner.weights, stream.hidden,
                                   self.view(board, stream.state), stream.state.time == 0)

        def backward(carry, data):
            gae, next_value = carry
            r, finished, value = data
            discount = c.gamma * (~finished[:, None])
            gae = r + discount * next_value - value + discount*c.gae*gae
            return (gae, value), gae

        _, adv = jax.lax.scan(backward, (j.zeros_like(last_v), last_v),
                              (rew, done, old_v), reverse=True)
        targets = adv + old_v
        reset = j.broadcast_to(reset[..., None], action.shape)
        data = tuple(self._pack(t) for t in (obs, reset, action, lp, old_v, adv, targets))
        actors = c.envs*self.n_agents//self.n_policies

        def objective(w, hidden, batch):
            x, resets, a, old_lp, v, advantages, target = batch
            _, logits, value = self.network.apply(w, hidden, (x, resets))
            return ppo_loss(logits, value, a, old_lp, v, advantages, target,
                            c.clip, c.entropy)

        def optimize(carry, epoch):
            ls, rng = carry
            rng, permutation_key = jax.random.split(rng)
            permutations = jax.vmap(lambda k: jax.random.permutation(k, actors))(
                jax.random.split(permutation_key, self.n_policies))
            indices = permutations.reshape(self.n_policies, c.minibatches, -1).swapaxes(0, 1)

            def batch_step(model, inputs):
                i, idx = inputs
                h = jax.vmap(lambda h, k: h[k])(initial_hidden, idx)
                batch = tuple(jax.vmap(lambda x, k: x[:, k])(x, idx) for x in data)
                losses, grads = jax.vmap(jax.value_and_grad(objective))(
                    model.weights, h, batch)
                changes, optim = jax.vmap(self.tx.update)(grads, model.optim, model.weights)
                rate = learning_rate(c, update, total, epoch*c.minibatches+i)
                changes = jax.tree.map(lambda u: rate*u, changes)
                candidate = Learner(optax.apply_updates(model.weights, changes), optim)
                chosen = select_members(mask, candidate, model)
                return chosen, (losses, jax.vmap(norm)(grads))

            ls, diagnostics = jax.lax.scan(batch_step, ls, (j.arange(c.minibatches), indices))
            return (ls, rng), diagnostics

        (learner, rng), (loss, grad) = jax.lax.scan(
            optimize, (learner, stream.key), j.arange(c.epochs))
        return learner, stream._replace(key=rng), dict(
            loss=loss.mean((0, 1)), grad=grad.mean((0, 1))*mask,
            orders=ds.sum(), correct=j.maximum(ds, 0).sum(), wrong=-j.minimum(ds, 0).sum(),
            reward=rew.mean(axis=(0, 1)))



def advance_recurrent(engine, board, model, stream, start, stop, end, progress, label, folder, mask):
    c = engine.c
    for n in range(start+1, stop+1):
        model, stream, metrics = engine.update(model, stream, board, mask, n-1, end)
        progress.done += 1
        if n == 1 or n % c.log_every == 0 or n == stop:
            m = jax.device_get(metrics)
            if not all(np.isfinite(x).all() for x in m.values()):
                raise FloatingPointError(f"Nonfinite recurrent update {label} {n}")
            rate = float(learning_rate(c, n-1, end))
            scale = max(0., 1-(n-1)*c.envs*c.rollout/c.shaping_steps)*c.shaping
            dump(folder / f"u{n:05}.json",
                 dict(update=n, lr=rate, shaping=scale, **{k: v.tolist() for k,v in m.items()}))
            progress.print(f"{label} {n}/{end} correct={int(m['correct'])} "
                           f"wrong={int(m['wrong'])} shape={scale:.3f} lr={rate:.2g}")
    return model, stream
