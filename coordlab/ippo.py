"""Independent PPO. The leading dimension indexes independent learners."""

from typing import NamedTuple

import jax
import jax.numpy as j
import optax

from .kitchen import Kitchen, actions_for
from .protocol import ROUTES


class Learner(NamedTuple):
    weights: dict
    optim: tuple


class Stream(NamedTuple):
    key: j.ndarray
    state: object
    delivered: j.ndarray


def init_mlp(key, d, h, n, out_scale):
    def layer(k, m, r, gain):
        return jax.nn.initializers.orthogonal(gain)(k, (m, r)), j.zeros(r)

    keys = jax.random.split(key, 3)
    return (
        layer(keys[0], d, h, 1.414),
        layer(keys[1], h, h, 1.414),
        layer(keys[2], h, n, out_scale),
    )


def forward(net, x):
    for w, b in net[:-1]:
        x = jax.nn.relu(x @ w + b)
    w, b = net[-1]
    return x @ w + b, x


def output(w, x):
    logits, h = forward(w["actor"], x)
    v, _ = forward(w["critic"], x)
    return logits, v[..., 0], h


actors = jax.vmap(output, in_axes=(0, 1), out_axes=1)


def stats(logits, a):
    lp = jax.nn.log_softmax(logits)
    return j.take_along_axis(lp, a[..., None], -1)[..., 0], -(lp * j.exp(lp)).sum(-1)


def mask_for(route):
    return j.array(ROUTES[route], bool)


def select_members(mask, new, old):
    return jax.tree.map(
        lambda n, o: j.where(mask.reshape((mask.shape[0],) + (1,) * (n.ndim - 1)), n, o), new, old
    )


def norm(w):
    return j.sqrt(sum(j.sum(z * z) for z in jax.tree.leaves(w)))


class Engine:
    def __init__(self, c, environment=None):
        self.c = c
        self.env = Kitchen(c.horizon) if environment is None else environment
        self.n_agents = getattr(self.env, "num_agents", 3)
        self.use_original_policies = environment is not None
        self.delivery_reward = getattr(self.env, 'delivery_reward', 20.0)
        self.obs_size = getattr(self.env, "obs_size", 5 * 7 * 31)
        self.tx = optax.chain(
            optax.clip_by_global_norm(0.5), optax.adam(c.lr, eps=1e-5)
        )
        self.reset_batch = jax.vmap(self.env.reset, (None, 0))
        self.view = jax.vmap(self.env.obs, (None, 0))
        self.move = jax.vmap(self.env.step, (None, 0, 0))
        self.control = jax.vmap(actions_for, (None, 0, 0, None, 0, None, None))
        self.update = jax.jit(self._update)
        self.evaluate = jax.jit(self._eval)
        self.start = jax.jit(self._start)
        self.initialize = jax.jit(self._initialize)

    def _initialize(self, key):
        def build(k):
            a, v = jax.random.split(k)
            d = self.obs_size
            return {
                "actor": init_mlp(a, d, self.c.hidden, 6, 0.01),
                "critic": init_mlp(v, d, self.c.hidden, 1, 1.0),
            }

        w = jax.vmap(build)(jax.random.split(key, self.n_agents))
        return Learner(w, jax.vmap(self.tx.init)(w))

    def enter(self, learner):
        if self.c.keep_optimizer:
            return learner
        return Learner(learner.weights, jax.vmap(self.tx.init)(learner.weights))

    def _start(self, board, key):
        key, sub = jax.random.split(key)
        states = self.reset_batch(board, jax.random.split(sub, self.c.envs))
        return Stream(key, states, j.zeros((self.c.envs, self.n_agents), j.int32))

    def _act(self, w, board, s, counts, key, mask, script_mode=None, donor=None):
        x = self.view(board, s)
        logits, v, h = actors(w, x)
        a = jax.random.categorical(key, logits)
        if not self.use_original_policies:
            a = self.control(
                board, s, a, mask, counts, self.c.reference, self.c.low_ref_cap
            )
        if script_mode is not None:
            helpers = jax.vmap(self.env.script, (0, None, None))(s, script_mode, board)
            a = j.where(mask, a, helpers)
        if donor is not None:
            donor_logits, _, _ = actors(donor, x)
            helpers = jax.random.categorical(jax.random.fold_in(key, 1), donor_logits)
            a = j.where(mask, a, helpers)
        lp, ent = stats(logits, a)
        return x, a, lp, v, ent, h

    def _eval(self, w, board, key, mask):
        c = self.c
        k1, k2 = jax.random.split(key)
        s0 = self.reset_batch(board, jax.random.split(k1, c.episodes))

        def tick(carry, k):
            s, counts = carry
            _, a, _, _, ent, h = self._act(w, board, s, counts, k, mask)
            ns, ds, _, ev = self.move(board, s, a)
            return (ns, counts + ds), (a, ds, ev, ent, h.sum(0))

        init = (s0, j.zeros((c.episodes, self.n_agents), j.int32))
        _, (a, ds, events, entropy, activation) = jax.lax.scan(
            tick, init, jax.random.split(k2, c.horizon)
        )
        per_step = ds.sum(-1)
        hit = j.cumsum(per_step, axis=0) >= c.orders
        first = j.where(hit.any(0), j.argmax(hit, axis=0) + 1, -1)
        return {
            "actions": a.astype(j.int8),
            "directions": s0.agent_dir_idx,
            "delivered": ds.sum(0),
            "events": events.sum(0),
            "first": first,
            "entropy": entropy.mean(0),
            "inactive": (activation.sum(0) == 0).mean(-1),
            "norm": jax.vmap(norm)(w),
            "hits": hit[-1],
        }

    def _objective(self, w, x, a, old_lp, old_v, adv, ret, acted):
        logits, v, _ = output(w, x)
        lp, entropy = stats(logits, a)
        ratio = j.exp(lp - old_lp)
        clip = self.c.clip
        policy_loss = j.minimum(ratio * adv, j.clip(ratio, 1 - clip, 1 + clip) * adv)
        policy = j.where(acted, policy_loss + self.c.entropy * entropy, 0).sum()
        policy /= j.maximum(acted.sum(), 1)
        v_clip = old_v + j.clip(v - old_v, -clip, clip)
        v_loss = 0.5 * j.maximum(j.square(v - ret), j.square(v_clip - ret)).mean()
        return -policy + 0.5 * v_loss

    def _reward(self, ds, bonus, previous, shaping):
        return (ds.sum(-1) * self.delivery_reward + shaping * bonus)[:, None]

    def _update(self, learner, stream, board, mask, shaping, script_mode=None, donor=None, lr_scale=1.0):
        c = self.c

        def step(r, _):
            nxt, action_key, reset_key = jax.random.split(r.key, 3)
            x, a, lp, v, _, _ = self._act(
                learner.weights, board, r.state, r.delivered, action_key, mask, script_mode, donor
            )
            ns, ds, bonus, events = self.move(board, r.state, a)
            counts_step = None
            if hasattr(self.env, "event_indices"):
                counts_step = events[:, j.array(self.env.event_indices)].sum(axis=0)
            reward = self._reward(ds, bonus, r.delivered, shaping)
            reset_keys = jax.random.split(reset_key, c.envs)
            if hasattr(self.env, "done"):
                done = jax.vmap(self.env.done)(ns)
                s = jax.vmap(lambda d, state, k: jax.lax.cond(
                    d, lambda _: self.env.reset(board, k), lambda _: state, None
                ))(done, ns, reset_keys)
            else:
                done = ns.time >= c.horizon
                s = jax.lax.cond(
                    done[0], lambda _: self.reset_batch(board, reset_keys), lambda _: ns, None,
                )
            counts = j.where(done[:, None], 0, r.delivered + ds)
            acted = (
                ~jax.vmap(self.env.forced_wait)(r.state)
                if self.use_original_policies else j.ones_like(a, dtype=bool)
            )
            return Stream(nxt, s, counts), (x, a, lp, v, reward, done, ds, acted, counts_step)

        stream, (x, a, lp, v, rew, done, ds, acted, events) = jax.lax.scan(
            step, stream, None, length=c.rollout
        )
        _, last_v, _ = actors(learner.weights, self.view(board, stream.state))

        def backward(carry, sample):
            gae, next_v = carry
            r, d, values = sample
            discount = c.gamma * (~d[:, None])
            delta = r + discount * next_v - values
            gae = delta + discount * c.gae * gae
            return (gae, values), gae

        _, adv = jax.lax.scan(
            backward, (j.zeros_like(last_v), last_v), (rew, done, v), reverse=True
        )
        ret = adv + v
        n_acted = j.maximum(acted.sum((0, 1), keepdims=True), 1)
        mean = j.where(acted, adv, 0).sum((0, 1), keepdims=True) / n_acted
        centered = j.where(acted, adv - mean, 0)
        var = j.square(centered).sum((0, 1), keepdims=True) / n_acted
        adv = centered / (j.sqrt(var) + 1e-8)
        size = c.rollout * c.envs
        data = [t.reshape((size,) + t.shape[2:]) for t in (x, a, lp, v, adv, ret, acted)]

        def optimize(ls, idx):
            batch = [j.swapaxes(t[idx], 0, 1) for t in data]
            # No reduction across members in gradients, clipping, Adam or normalization.
            losses, g = jax.vmap(jax.value_and_grad(self._objective))(
                ls.weights, *batch
            )
            changes, opt = jax.vmap(self.tx.update)(g, ls.optim, ls.weights)
            # Scale Adam's parameter step, not its moments. The schedule is
            # indexed by the rollout number within this task, even on resume.
            changes = jax.tree.map(lambda u: u * lr_scale, changes)
            proposal = Learner(optax.apply_updates(ls.weights, changes), opt)
            diagnostics = (losses, jax.vmap(norm)(g))
            if hasattr(c, "sr_window"):
                units = j.stack([
                    j.stack([
                        j.linalg.norm(g[name][layer][0], axis=1) / (
                            j.linalg.norm(ls.weights[name][layer][0], axis=1) + 1e-8
                        ) for layer in range(2)
                    ], axis=1) for name in ("actor", "critic")
                ], axis=1)
                diagnostics += (units,)
            return select_members(mask, proposal, ls), diagnostics

        key, perm = jax.random.split(stream.key)
        indices = jax.vmap(lambda k: jax.random.permutation(k, size))(
            jax.random.split(perm, c.epochs)
        )
        model, diagnostics = jax.lax.scan(
            optimize, learner, indices.reshape((c.epochs * c.minibatches, -1))
        )
        loss, grad = diagnostics[:2]
        metrics = {
            "loss": loss.mean(0),
            "grad": grad.mean(0) * mask,
            "orders": ds.sum(),
            "reward": rew.mean(),
        }
        if events is not None:
            metrics.update(dict(zip(self.env.event_names, events.sum(0), strict=True)))
        if len(diagnostics) == 3:
            metrics["unit_activity"] = diagnostics[2].mean(axis=0)
        if c.phase == "smoke":
            metrics["trace"] = a
        return model, stream._replace(key=key), metrics
