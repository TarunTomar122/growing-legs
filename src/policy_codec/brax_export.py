"""Brax PPO actor -> PolicyArtifact, deterministic JAX rollouts, outcome descriptors, buffers."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from brax.training.agents.ppo import networks as ppo_networks
from flax import linen

from .schema import ObsNormalizer, OutcomeDescriptors, PolicyArtifact, RolloutBuffer


def make_network_factory(width: int):
    return functools.partial(ppo_networks.make_ppo_networks, policy_hidden_layer_sizes=(width, width),
                             value_hidden_layer_sizes=(256, 256), activation=linen.tanh)


def artifact_from_brax(params, graph, meta: dict | None = None) -> PolicyArtifact:
    """params = (normalizer_params, policy_params, ...) as returned by brax ppo.train.

    Brax tanh_normal policy head emits [loc, raw_scale]; the deterministic action is
    tanh(loc). The loc rows form W3/b3; the scale rows go to ``dist_head``.
    """
    norm_p, pol_p = params[0], params[1]
    layers = pol_p["params"]
    names = sorted(layers, key=lambda k: int(k.split("_")[-1]))
    if len(names) != 3:
        raise ValueError(f"expected 2 hidden layers + head, got {names}")
    Ws = [np.asarray(layers[n]["kernel"], np.float32).T for n in names]
    bs = [np.asarray(layers[n]["bias"], np.float32) for n in names]
    a = graph.act_dim
    if Ws[2].shape[0] != 2 * a:
        raise ValueError(f"head has {Ws[2].shape[0]} rows, expected 2*act_dim={2 * a}")
    dist = {"W": Ws[2][a:].copy(), "b": bs[2][a:].copy(),
            "transform": "scale = softplus(W h + b) + 0.001; action = tanh(loc + scale * eps)"}
    norm = None
    if norm_p is not None and hasattr(norm_p, "mean"):
        norm = ObsNormalizer(mean=np.asarray(norm_p.mean, np.float32),
                             denom=np.asarray(norm_p.std, np.float32), clip=None,
                             eps=float(norm_p.std_eps), eps_placement="inside_sqrt")
    return PolicyArtifact(weights=[Ws[0], Ws[1], Ws[2][:a].copy()],
                          biases=[bs[0], bs[1], bs[2][:a].copy()], graph=graph, normalizer=norm,
                          dist_head=dist, meta=dict(meta or {}))


def brax_deterministic_fn(width: int, obs_dim: int, act_dim: int, params, normalize: bool = True):
    """The exact Brax inference path (make_inference_fn, deterministic=True)."""
    from brax.training.acme import running_statistics

    pre = running_statistics.normalize if normalize else (lambda x, y: x)
    nets = make_network_factory(width)(obs_dim, act_dim, preprocess_observations_fn=pre)
    policy = ppo_networks.make_inference_fn(nets)(params, deterministic=True)
    return lambda obs: policy(obs, jax.random.PRNGKey(0))[0]


# ---------------------------------------------------------------- rollouts

def jit_rollout(env, policy_fn, num_envs: int, horizon: int, push_t: int = -1,
                push_speed: float = 0.0):
    """Jitted ``key -> trajectory`` for a deterministic batched rollout without auto-reset.

    ``obs[t]`` is the observation the action at step t was computed from. A push adds
    ``push_speed`` m/s (random horizontal direction) to the root before step ``push_t``.
    """
    return jax.jit(lambda key: _rollout_arrays(env, policy_fn, key, num_envs, horizon, push_t,
                                               push_speed))


def rollout(env, policy_fn, key, num_envs: int, horizon: int, push_t: int = -1,
            push_speed: float = 0.0) -> dict:
    return to_numpy_traj(jit_rollout(env, policy_fn, num_envs, horizon, push_t, push_speed)(key))


def _rollout_arrays(env, policy_fn, key, num_envs, horizon, push_t, push_speed):
    k_init, k_push = jax.random.split(key)
    qpos, qvel = jax.vmap(env.initial_qpos_qvel)(jax.random.split(k_init, num_envs))
    ang = jax.random.uniform(k_push, (num_envs,), minval=-np.pi, maxval=np.pi)
    dv = push_speed * jax.vmap(lambda a: env.kin.push_basis(a, jnp))(ang)
    state = jax.vmap(env.reset_to)(qpos, qvel, jnp.full((num_envs,), push_t, jnp.float32), dv)

    def body(s, _):
        a = policy_fn(s.obs)
        ns = jax.vmap(env.step)(s, a)
        return ns, (s.obs, a, ns.done, ns.metrics)

    _, out = jax.lax.scan(body, state, None, length=horizon)
    return out


def make_policy_apply(width: int, obs_dim: int, act_dim: int):
    """``(params, obs) -> action``: the Brax deterministic inference path with params as an
    argument, so one compiled function serves every specialist of a body."""
    from brax.training.acme import running_statistics

    nets = make_network_factory(width)(obs_dim, act_dim,
                                       preprocess_observations_fn=running_statistics.normalize)
    make = ppo_networks.make_inference_fn(nets)
    return lambda params, obs: make(params, deterministic=True)(obs, jax.random.PRNGKey(0))[0]


def jit_rollout_programmable(env, policy_apply, num_envs: int, horizon: int):
    """Jitted ``(params, prog_tree, key, push_t, push_speed) -> trajectory``. Program, policy
    parameters and the push are traced arguments: no recompilation across specialists."""

    def f(params, prog, key, push_t, push_speed):
        return _rollout_arrays(env.bind(prog), lambda o: policy_apply(params, o), key, num_envs,
                               horizon, push_t, push_speed)

    return jax.jit(f)


def to_numpy_traj(out) -> dict:
    """``alive[t]``: no termination before step t."""
    obs, act, done, metrics = out
    done = np.asarray(done) > 0
    n = done.shape[1]
    alive = np.concatenate([np.ones((1, n), bool), ~(np.cumsum(done, 0)[:-1] > 0)], 0)
    return {"obs": np.asarray(obs), "act": np.asarray(act), "done": done, "alive": alive,
            "metrics": {k: np.asarray(v) for k, v in metrics.items()}}


# ---------------------------------------------------------------- outcome descriptors

def outcome_descriptors(traj: dict, dt: float, has_yaw: bool, push_traj: dict | None = None,
                        push_t: int | None = None, invalid: tuple[str, ...] = ()) -> OutcomeDescriptors:
    """Body-independent behavior summary; every average uses only alive steps.

    ``invalid`` names descriptors that are undefined for the body (``env.invalid_outcomes``,
    e.g. contact duty of a swimmer); they are masked out whatever their value."""
    al = traj["alive"] & ~traj["done"]          # steps whose post-state is healthy
    m = traj["metrics"]
    T, N = al.shape
    w = al.astype(np.float64)
    n_alive = max(w.sum(), 1.0)
    mean = lambda x: float((np.nan_to_num(x) * w).sum() / n_alive)  # noqa: E731
    dist = float((np.nan_to_num(m["speed"]) * w).sum() * dt)
    energy = float((np.nan_to_num(m["power"]) * w).sum() * dt)
    vals = {
        "mean_speed": mean(m["speed"]),
        "energy_per_meter": energy / dist if dist > 1e-3 else np.nan,
        "mean_torso_height": mean(m["z"]),
        "contact_duty": mean(m["contact"]),
        "survival_frac": float((traj["alive"][-1] & ~traj["done"][-1]).mean()),
        "task_return": float((np.nan_to_num(m["reward_task"]) * traj["alive"]).sum(0).mean()),
    }
    valid = {k: True for k in vals}
    valid["energy_per_meter"] = bool(np.isfinite(vals["energy_per_meter"]))
    if has_yaw:
        vx, vy = (np.nan_to_num(m["vx"]) * w).sum(), (np.nan_to_num(m["vy"]) * w).sum()
        vals["heading_rad"] = float(np.arctan2(vy, vx))
        dyaw = np.diff(np.unwrap(np.nan_to_num(m["yaw"]), axis=0), axis=0) / dt
        w2 = w[1:] * w[:-1]
        vals["turn_rate"] = float((dyaw * w2).sum() / max(w2.sum(), 1.0))
        valid["turn_rate"] = True
        valid["heading_rad"] = vals["mean_speed"] > 0.05   # direction of a near-zero velocity is noise
    else:
        vals["heading_rad"] = vals["turn_rate"] = np.nan
        valid["heading_rad"] = valid["turn_rate"] = False
    if push_traj is not None and push_t is not None:
        surv_push = push_traj["alive"][-1] & ~push_traj["done"][-1]
        post = slice(push_t + 1, None)
        rate = lambda tr: (np.nan_to_num(tr["metrics"]["reward_task"][post]) * tr["alive"][post]).sum(0).mean()  # noqa: E731
        base = rate(traj)
        ratio = float(np.clip(rate(push_traj) / base, 0.0, 1.0)) if base > 1e-6 else np.nan
        vals["disturbance_recovery"] = float(surv_push.mean()) * ratio
        valid["disturbance_recovery"] = bool(np.isfinite(vals["disturbance_recovery"]))
    if "target_err" in m:
        vals["target_error"] = mean(m["target_err"])
        valid["target_error"] = True
    for k in invalid:
        valid[k] = False
    return OutcomeDescriptors(vals, valid, n_episodes=N, n_steps=int(traj["alive"].sum()))


def rollout_buffer(traj: dict, n: int, policy_id: str, lineage_id: str, checkpoint_tag: str,
                   seed: int = 0, episode_offset: int = 0) -> RolloutBuffer:
    """Uniformly thin alive teacher-occupancy states to ``n`` (keeps all if fewer)."""
    T, N = traj["alive"].shape
    tt, ee = np.nonzero(traj["alive"])
    idx = np.arange(len(tt))
    if len(idx) > n:
        idx = np.sort(np.random.default_rng(seed).choice(len(idx), n, replace=False))
    tt, ee = tt[idx], ee[idx]
    return RolloutBuffer(obs=traj["obs"][tt, ee].astype(np.float32),
                         act_mean=traj["act"][tt, ee].astype(np.float32),
                         episode_id=(ee + episode_offset).astype(np.int32), t=tt.astype(np.int32),
                         policy_id=policy_id, lineage_id=lineage_id, checkpoint_tag=checkpoint_tag)
