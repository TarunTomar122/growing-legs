"""Compile-once PPO: one XLA compilation per body, any number of specialists.

``brax.training.agents.ppo.train`` closes over the environment, so every call (and every
reward program, which the environment holds) re-traces and re-compiles. Here the reward
program pytree, the PRNG seed and every parameter are *arguments* of three jitted
functions built once per (body, PPO config):

  ``init(key, prog) -> (TrainState, env_state)``
  ``epoch(TrainState, env_state, prog, key) -> (TrainState, env_state, loss metrics)``

so training K specialists with different programs and seeds on one body costs one
compilation. The update rule is Brax PPO's (same networks, ``compute_ppo_loss``, GAE,
normalizer-before-SGD, minibatch shuffling, Adam), with Brax's default hyperparameters
for everything ``train_specialist.py`` does not set.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import flax
import jax
import jax.numpy as jnp
import optax
from brax.training import acting
from brax.training.acme import running_statistics
from brax.training.agents.ppo import losses as ppo_losses
from brax.training.agents.ppo import networks as ppo_networks

from .brax_export import make_network_factory
from .envs.locomotion import LocomotionEnv, wrap_for_training


@dataclass(frozen=True)
class PPOConfig:
    width: int = 64
    num_envs: int = 1024
    num_timesteps: int = 10_000_000
    num_evals: int = 6
    episode_length: int = 1000
    unroll_length: int = 10
    batch_size: int = 512
    num_minibatches: int = 16
    updates_per_batch: int = 4
    learning_rate: float = 3e-4
    entropy_cost: float = 1e-2
    discounting: float = 0.97
    reward_scaling: float = 1.0
    gae_lambda: float = 0.95
    clipping_epsilon: float = 0.3

    @property
    def env_steps_per_training_step(self) -> int:
        return self.batch_size * self.unroll_length * self.num_minibatches

    @property
    def num_epochs(self) -> int:
        return max(self.num_evals - 1, 1)

    @property
    def training_steps_per_epoch(self) -> int:
        return int(math.ceil(self.num_timesteps / (self.num_epochs * self.env_steps_per_training_step)))

    @property
    def env_steps_per_epoch(self) -> int:
        return self.training_steps_per_epoch * self.env_steps_per_training_step

    def __post_init__(self):
        if (self.batch_size * self.num_minibatches) % self.num_envs:
            raise ValueError("batch_size * num_minibatches must be a multiple of num_envs")


@flax.struct.dataclass
class TrainState:
    optimizer_state: optax.OptState
    params: ppo_losses.PPONetworkParams
    normalizer_params: running_statistics.RunningStatisticsState


class CompiledPPO:
    """PPO for one body. Programs and seeds are runtime arguments (no recompilation)."""

    def __init__(self, env: LocomotionEnv, cfg: PPOConfig):
        self.env, self.cfg = env, cfg
        o, a = env.observation_size, env.action_size
        self.nets = make_network_factory(cfg.width)(
            o, a, preprocess_observations_fn=running_statistics.normalize)
        self.make_policy = ppo_networks.make_inference_fn(self.nets)
        self.optimizer = optax.adam(learning_rate=cfg.learning_rate)
        loss_fn = functools.partial(
            ppo_losses.compute_ppo_loss, ppo_network=self.nets, entropy_cost=cfg.entropy_cost,
            discounting=cfg.discounting, reward_scaling=cfg.reward_scaling,
            gae_lambda=cfg.gae_lambda, clipping_epsilon=cfg.clipping_epsilon,
            normalize_advantage=True)
        self._grad = jax.value_and_grad(loss_fn, has_aux=True)
        self.init = jax.jit(self._init)
        self.epoch = jax.jit(self._epoch, donate_argnums=(0, 1))

    # -- traced bodies -----------------------------------------------------------
    def _wrapped(self, prog):
        return wrap_for_training(self.env.bind(prog), episode_length=self.cfg.episode_length)

    def _init(self, key, prog):
        key_policy, key_value, key_env = jax.random.split(key, 3)
        params = ppo_losses.PPONetworkParams(policy=self.nets.policy_network.init(key_policy),
                                             value=self.nets.value_network.init(key_value))
        norm = running_statistics.init_state(
            jax.ShapeDtypeStruct((self.env.observation_size,), jnp.float32))
        ts = TrainState(optimizer_state=self.optimizer.init(params), params=params, normalizer_params=norm)
        env_state = self._wrapped(prog).reset(jax.random.split(key_env, self.cfg.num_envs))
        return ts, env_state

    def _epoch(self, ts: TrainState, env_state, prog, key):
        cfg = self.cfg
        env = self._wrapped(prog)

        def minibatch_step(carry, data, normalizer_params):
            opt_state, params, key = carry
            key, key_loss = jax.random.split(key)
            (_, metrics), grads = self._grad(params, normalizer_params, data, key_loss)
            updates, opt_state = self.optimizer.update(grads, opt_state)
            return (opt_state, optax.apply_updates(params, updates), key), metrics

        def sgd_step(carry, _, data, normalizer_params):
            opt_state, params, key = carry
            key, key_perm, key_grad = jax.random.split(key, 3)
            shuffled = jax.tree.map(
                lambda x: jnp.reshape(jax.random.permutation(key_perm, x),
                                      (cfg.num_minibatches, -1) + x.shape[1:]), data)
            (opt_state, params, _), metrics = jax.lax.scan(
                functools.partial(minibatch_step, normalizer_params=normalizer_params),
                (opt_state, params, key_grad), shuffled, length=cfg.num_minibatches)
            return (opt_state, params, key), metrics

        def training_step(carry, _):
            ts, state, key = carry
            key_sgd, key_unroll, new_key = jax.random.split(key, 3)
            policy = self.make_policy((ts.normalizer_params, ts.params.policy, ts.params.value))

            def unroll(c, _):
                s, k = c
                k, nk = jax.random.split(k)
                ns, data = acting.generate_unroll(env, s, policy, k, cfg.unroll_length,
                                                  extra_fields=("truncation",))
                return (ns, nk), data

            (state, _), data = jax.lax.scan(unroll, (state, key_unroll), (),
                                            length=cfg.batch_size * cfg.num_minibatches // cfg.num_envs)
            data = jax.tree.map(lambda x: jnp.swapaxes(x, 1, 2), data)
            data = jax.tree.map(lambda x: jnp.reshape(x, (-1,) + x.shape[2:]), data)
            normalizer_params = running_statistics.update(ts.normalizer_params, data.observation)
            (opt_state, params, _), metrics = jax.lax.scan(
                functools.partial(sgd_step, data=data, normalizer_params=normalizer_params),
                (ts.optimizer_state, ts.params, key_sgd), (), length=cfg.updates_per_batch)
            return (TrainState(opt_state, params, normalizer_params), state, new_key), metrics

        (ts, env_state, _), metrics = jax.lax.scan(training_step, (ts, env_state, key), (),
                                                   length=cfg.training_steps_per_epoch)
        return ts, env_state, jax.tree.map(jnp.mean, metrics)

    # -- host loop -------------------------------------------------------------------
    def compiled_counts(self) -> dict:
        """Number of compiled executables per jitted entry point (1 = compiled once)."""
        return {"init": self.init._cache_size(), "epoch": self.epoch._cache_size()}

    def train(self, prog_tree, seed: int, on_epoch=None):
        """Train one specialist. ``on_epoch(epoch, env_steps, params, loss_metrics)`` runs
        after every epoch with inference params ``(normalizer, policy, value)``."""
        key = jax.random.PRNGKey(seed)
        key_init, key = jax.random.split(key)
        prog_tree = jax.tree.map(jnp.asarray, prog_tree)
        ts, env_state = self.init(key_init, prog_tree)
        steps = 0
        for e in range(self.cfg.num_epochs):
            key, key_epoch = jax.random.split(key)
            ts, env_state, metrics = self.epoch(ts, env_state, prog_tree, key_epoch)
            jax.block_until_ready(metrics)
            steps += self.cfg.env_steps_per_epoch
            if on_epoch is not None:
                on_epoch(e + 1, steps, (ts.normalizer_params, ts.params.policy, ts.params.value), metrics)
        return (ts.normalizer_params, ts.params.policy, ts.params.value), steps
