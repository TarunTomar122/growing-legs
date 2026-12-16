"""Wall #2 on three bodies: ONE foldable, morphology-conditioned graph actor ``D(z, G_B) -> theta_B`` trained by
synchronized PPO on Ant, Walker and HalfCheetah (Milestone 1B; every 2-body module is unchanged).

Actor (``GraphActor`` -> ``actor_logits`` / ``fold_templates``)
---------------------------------------------------------------
The Flax module reads ONLY the target graph (``codec.features.graph_tensors``) and returns that body's templates:
* 64-D node tokens, ``num_mp_steps`` rounds of parent + mean-of-children messages. The default 5 is the depth of the
  deepest actuator node below the world on all three graphs (3 below its leg's first body); fewer is refused;
* ``g``: the per-type (world / body / joint) mean of the node tokens, projected;
* port tokens from [attached node, ``port_features``, sibling-branch tag], centred over the body's ports and normalized
  (the tag is the only thing that separates Walker's left and right legs; ``check_graph_port_identifiability``);
* ``W1[i] = phi_obs(token_i, g) / sqrt(O)``; ``phi_act(token_a, g, kind)`` -> column of W3, b3, V3, Bm3 for kind = loc,
  raw_scale (one output layer per kind; A loc columns, then A raw_scale columns);
* both heads are one tanh layer on token + g (g's weights start at 0) and a linear output. Centring and the zero start keep
  the ports' weight vectors uncorrelated on average at init; without them W1 and W3 start at rank ~1;
* gate ``1 + tanh(A g)`` with A = 0 at init, and the shared core b10, B1, W20, U2, V2, C2, b20, Bm2, U3, C3.
With u = prep(z) and q = u * gate:
    h1 = tanh(x W1 + b10 + q B1)
    h2 = tanh(h1 W20 + b20 + ((h1 U2) * (q C2)) V2 + q Bm2)
    [loc, raw_scale] = h2 W3 + b3 + ((h2 U3) * (q C3)) V3 + q Bm3
B1, C2, Bm2, C3 and Bm3 are zero at init, so every arm starts as the u = 0 actor; u = 0 gives q = 0 for any A. The
templates are computed once per body and parameter version; rollouts use the factored form above (no per-environment
matrix). ``fold_templates`` multiplies it out into a plain (W1, b1, W2, b2, W3, b3).

Conditioning (``CondPrep3Body``): u = clip((z - mean) / sqrt(var + eps), +-clip), mean and variance over the unique
training (source body, profile, root) codes with weight exactly 1/3 per source body. Fitted once, stored in the
checkpoint, never touched by the observation statistics.

Data: one pinned Wall #1 3-body release (``wall1_v7_3body.load_release``): codes, and what each SOURCE actor was measured
to do, (speed m/s, height / h0, live) on the 64 public clock points. ``achieved_tables`` samples that curve at the control
steps of the TARGET clock (``target_clock_times_3body(target, steps per cycle)``) and scales the height by the TARGET h0.
Streams are (source, profile, root), sources interleaved, identical for every arm, mode and target. The actor sees the
public observation and u; stream id, reward table, source body and profile id are never inputs.

Arms: ``z_transfer``; ``mean_target`` (u = 0, the same achieved tables); ``label_oracle`` (u = the profile's intended knots,
intended tables; positive control).

Training (``Learner`` / ``Collector``)
--------------------------------------
Each target has its own environments, critic + Adam, running observation statistics, GAE, advantage normalization and
random stream, with gamma / unroll / reward scaling from ``get_family_spec`` (Walker 0.997 / 40 / 0.1). One iteration:
every body collects with the same actor; then, for every minibatch, each body's mean actor gradient is taken at the same
current parameters, the gradients are averaged with equal weight, and ONE Adam step is applied. The PPO update normalizes
observations with the statistics the rollout used (they are updated after the update), so importance ratios are 1 at the
first minibatch up to float32 rounding; every iteration logs the measured deviation.
``shared`` trains one actor on all three targets; ``independent`` trains the same architecture on one ``--target-body`` with
the same initial parameters, streams, random streams, number of iterations and per-target transitions, so the only
difference is parameter sharing across target bodies. Walker's unroll is 4x longer, so it gets 4x the transitions (and
0.64x the simulated seconds) of Ant or HalfCheetah per iteration, in both modes.

Resume: every ``checkpoint_every`` iterations the whole training state (parameters, optimizers, statistics, environments,
counters, history) replaces ``resume_state_<tag>.pkl`` atomically. ``resume`` continues from it only if release, mode,
target, arm, seed, both configs and the conditioning are identical (``open_resume_state``). Every random stream is a
function of (seed, iteration, body), so a resumed run repeats the uninterrupted one, up to the backend's own determinism.

Admission: only a release made from the HalfCheetah "scale" cohort trains a production checkpoint; a pilot release needs
``allow_pilot_release`` or ``smoke``. The release's gate decisions are stored as ``admission_summary``.

Export parity (``verify_3body_export_parity``): saved and reloaded artifacts against the factored Flax actor, both
evaluated in float64, on loc, raw_scale, deterministic and fixed-noise actions, for the zero code and codes of every
source, on normal and large observations: max |diff| <= 1e-6 per body (the release gate). The float32 actor that PPO ran
is compared as well; that difference is float32 rounding (above 1e-6, more on large observations) and is recorded, not gated.
Two more ungated numbers split it: ``f32_same_template_max_abs`` (factored against folded, both in float32 from the same
float32 templates: the fold's reassociation) and ``f32_template_gen_max_abs`` (templates generated in float32 against float64).

Evaluation (``evaluate_9dir``): all 9 (source, target) cells on the release's held profiles, native MuJoCo, standalone
artifacts only. The 4 cross-body cells with HalfCheetah are the pre-registered primary cells. ``z_shuffled`` scores the
actor decoded from another profile's code of the SAME source body and root, under fixed permutation seeds that do not
depend on the model. One whole-profile resample per bootstrap draw is applied to every cell, root, replicate and model.
Train-split profiles only: ``v3_val`` / test are refused.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import pickle
import re
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from . import matched_v3 as V3
from . import matched_v3_3body as TB
from . import matched_v3_halfcheetah as HC

VERSION = "wall2-rl-3body-v1"
SALT = "wall2-rl-3body-v1-20261215"
CKPT_FORMAT = "policy-codec/wall2-rl-3body-ckpt-v1"
RESUME_FORMAT = "policy-codec/wall2-rl-3body-resume-v1"
FAMILIES, ROOTS = TB.FAMILIES_3BODY, TB.ROOTS
MODES = ("shared", "independent")
ARMS = ("z_transfer", "mean_target", "label_oracle")
PRIMARY_CELLS = (("ant", "halfcheetah"), ("halfcheetah", "ant"), ("walker", "halfcheetah"), ("halfcheetah", "walker"))
CELLS = PRIMARY_CELLS + (("ant", "walker"), ("walker", "ant")) + tuple((f, f) for f in FAMILIES)
CELL_GROUPS = {"primary4": PRIMARY_CELLS, "cross6": CELLS[:6], "same3": CELLS[6:], "all9": CELLS}
KINDS = ("loc", "raw_scale")
NUM_MP_STEPS = 5
PARITY_TOL = 1e-6
RATIO_TOL = 1e-5
RATIO_STOP = {"mean": 1e-4, "max": 1e-2}   # a run stops above these; see ``epoch0_ratio_deviation``
COLLISION_TOL = 1e-4
REF_UNROLL = 10                        # ``timesteps`` counts the transitions of an unroll-10 target
BUDGETS = {"fit-inner": 10_000_000, "fit-dev": 30_000_000}        # fit-dev: 30M Ant / 120M Walker / 30M HalfCheetah
CHECKPOINT_EVERY = 25                  # iterations between resume states; 0 = none
GENERATED = ("W1", "W3", "b3", "V3", "Bm3", "gate")    # the templates that the graph encoder computes
PERM_SEEDS = (0, 1, 2, 3, 4)
PLAN_NAME, LOG_NAME = "plan.json", "log.jsonl"
PROVENANCE_NAME, EVAL_NAME, SUMMARY_NAME = "provenance_9dir.json", "eval_9dir.json", "summary_9dir.txt"


class Wall2ThreeBodyError(ValueError):
    """Fail-closed refusal."""


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256("/".join(map(str, parts)).encode()).digest()[:4], "little") % (2**31)


def _sha_arrays(*arrs) -> str:
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    return h.hexdigest()


# ====================================================================== configuration

@dataclass(frozen=True)
class ActorConfig:
    d_cond: int = 16
    d_model: int = 64
    num_mp_steps: int = NUM_MP_STEPS
    head_hidden: int = 128
    width: int = 256
    rank: int = 8

    def __post_init__(self):
        if min(asdict(self).values()) < 1:
            raise Wall2ThreeBodyError(f"actor config {self}: every entry >= 1")


@dataclass(frozen=True)
class PPOConfig3Body:
    timesteps: int = 30_000_000          # per unroll-10 target; Walker (unroll 40) gets 4x
    env_mult: int = 1                    # parallel copies of every stream, per target
    unrolls_per_env: int = 16            # per iteration
    num_minibatches: int = 16
    updates_per_batch: int = 4
    learning_rate: float = 3e-4
    entropy_cost: float = 1e-2
    gae_lambda: float = 0.95
    clipping_epsilon: float = 0.3
    episode_length: int = 1000

    def iterations(self, n_streams: int) -> int:
        """Identical for every target and mode (it depends only on the stream count)."""
        return max(1, math.ceil(self.timesteps / (n_streams * self.env_mult * self.unrolls_per_env * REF_UNROLL)))


@dataclass(frozen=True)
class TargetPPO:
    family: str
    obs_dim: int
    act_dim: int
    control_dt: float
    gamma: float
    unroll_length: int
    reward_scaling: float
    num_envs: int

    @staticmethod
    def make(family: str, n_streams: int, pcfg: PPOConfig3Body) -> "TargetPPO":
        s = TB.get_family_spec(family)
        n = int(n_streams) * pcfg.env_mult
        if n < 1 or (n * pcfg.unrolls_per_env) % pcfg.num_minibatches:
            raise Wall2ThreeBodyError(f"{n} envs x {pcfg.unrolls_per_env} unrolls do not split into "
                                      f"{pcfg.num_minibatches} minibatches")
        return TargetPPO(family, s.obs_dim, s.act_dim, s.control_dt, s.gamma, s.unroll_length, s.reward_scaling, n)


# ====================================================================== static graph arrays

def _graph_cache():
    from .codec.features import _DEFAULT_CACHE

    return _DEFAULT_CACHE


def graph_arrays(graph, dtype=np.float32) -> dict:
    """The static inputs of ``GraphActor`` (``graph_tensors`` is cached per graph object)."""
    t = _graph_cache().get(graph)
    f = lambda a: np.asarray(a, dtype)  # noqa: E731
    return {"node_feat": f(t.node_feat), "parent": np.maximum(t.parent, 0).astype(np.int32),
            "has_parent": f(t.parent >= 0), "in_feat": f(t.in_feat), "in_attach": t.in_attach.astype(np.int32),
            "in_tag": f(t.in_tag), "out_feat": f(t.out_feat), "out_attach": t.out_attach.astype(np.int32),
            "out_tag": f(t.out_tag)}


def depth_report(graph) -> dict:
    """Edges from the deepest actuator node up to the world, and up to the first body of its branch (the child of the
    nearest ancestor with several child bodies)."""
    t = _graph_cache().get(graph)
    nb = len(graph.bodies)
    kids = np.bincount(t.parent[2:1 + nb], minlength=len(t.parent)) if nb > 1 else np.zeros(len(t.parent), int)
    root, branch = 0, 0
    for k in t.out_attach:
        n, b = 0, None
        while t.parent[k] >= 0:
            if b is None and kids[t.parent[k]] > 1:
                b = n
            k, n = t.parent[k], n + 1
        root, branch = max(root, n), max(branch, n if b is None else b)
    return {"actuator_to_world": int(root), "actuator_to_branch_origin": int(branch)}


# ====================================================================== actor (Flax) -> templates

@functools.lru_cache(maxsize=None)
def _graph_actor_class():
    import jax
    import jax.numpy as jnp
    from flax import linen as nn

    zeros = nn.initializers.zeros

    def fan_in_uniform(fan_in):
        lim = math.sqrt(3.0 / fan_in)                          # the Wall #2 actor's init

        def init(key, shape, dtype=jnp.float32):
            return jax.random.uniform(key, shape, dtype, -lim, lim)
        return init

    def mlp(d, name):
        return nn.Sequential([nn.Dense(d), nn.gelu, nn.Dense(d)], name=name)

    class GraphActor(nn.Module):
        cfg: ActorConfig

        @nn.compact
        def __call__(self, G, tokens: bool = False):
            c = self.cfg
            d, H, r, dz = c.d_model, c.width, c.rank, c.d_cond
            # ---- rooted message passing
            h = mlp(d, "node_embed")(G["node_feat"])
            N, par, hp = h.shape[0], G["parent"], G["has_parent"][:, None]
            n_child = jnp.maximum(jax.ops.segment_sum(hp, par, N), 1.0)
            for k in range(c.num_mp_steps):
                down = nn.Dense(d, name=f"msg_parent_{k}")(h)[par] * hp
                up = jax.ops.segment_sum(nn.Dense(d, name=f"msg_child_{k}")(h) * hp, par, N) / n_child
                m = nn.LayerNorm(name=f"update_norm_{k}")(jnp.concatenate([h, down, up], -1))
                h = h + mlp(d, f"update_{k}")(m)
            ty = G["node_feat"][:, :3]                          # one-hot (world, body, joint)
            g = nn.Dense(d, name="pool")(((ty.T @ h) / jnp.maximum(ty.sum(0), 1.0)[:, None]).reshape(-1))
            # ---- port tokens
            port = mlp(d, "port_embed")

            def port_tokens(way):
                # centred over the body's ports: what all ports share is g's job. Left in, it makes the generated rows of W1
                # and columns of W3 near-copies of one vector at init (correlation 0.9 .. 0.99, rank ~1)
                x = port(jnp.concatenate([h[G[f"{way}_attach"]], G[f"{way}_feat"], G[f"{way}_tag"]], -1))
                return nn.LayerNorm(name=f"port_norm_{way}")(x - x.mean(0))

            ti, to = port_tokens("in"), port_tokens("out")

            zd = functools.partial(nn.Dense, kernel_init=zeros)

            def trunk(x, name):                                 # phi(token, g); unit-variance features for the output init
                y = nn.Dense(c.head_hidden, name=f"{name}_token")(x) + \
                    zd(c.head_hidden, use_bias=False, name=f"{name}_g")(nn.LayerNorm(name=f"{name}_norm_g")(g))
                return nn.LayerNorm(name=f"{name}_norm")(jnp.tanh(y))

            W1 = nn.Dense(H, name="phi_obs_W1")(trunk(ti, "phi_obs")) / math.sqrt(ti.shape[0])
            ha = trunk(to, "phi_act")

            def per_kind(dense, n, name):                       # (n, 2 A): one output layer per kind, loc columns first
                return jnp.concatenate([dense(n, name=f"phi_act_{name}_{k}")(ha) for k in KINDS]).T

            p = self.param
            T = {"W1": W1, "W3": per_kind(nn.Dense, H, "W3") / math.sqrt(H), "b3": per_kind(zd, 1, "b3")[0],
                 "V3": per_kind(nn.Dense, r, "V3") / math.sqrt(r), "Bm3": per_kind(zd, dz, "Bm3"),
                 "gate": 1.0 + jnp.tanh(zd(dz, use_bias=False, name="A")(g)),
                 "b1": p("b10", zeros, (H,)), "B1": p("B1", zeros, (dz, H)),
                 "W2": p("W20", fan_in_uniform(H), (H, H)), "b2": p("b20", zeros, (H,)),
                 "U2": p("U2", fan_in_uniform(H), (H, r)), "V2": p("V2", fan_in_uniform(r), (r, H)),
                 "C2": p("C2", zeros, (dz, r)), "Bm2": p("Bm2", zeros, (dz, H)),
                 "U3": p("U3", fan_in_uniform(H), (H, r)), "C3": p("C3", zeros, (dz, r))}
            return (T, {"node": h, "g": g, "obs_token": ti, "act_token": to}) if tokens else T

    return GraphActor


def make_actor(acfg: ActorConfig):
    return _graph_actor_class()(acfg)


def init_actor(acfg: ActorConfig, key) -> dict:
    """Parameters are body-independent; any graph initialises them."""
    return _jitted(acfg)["init"](key, graph_arrays(TB.build_graph_3body(FAMILIES[0])))["params"]


def actor_logits(T: dict, x, u, xp=None):
    """Factored forward on normalized observations: [loc, raw_scale] (..., 2 A). No per-row weight matrix is formed."""
    if xp is None:
        import jax.numpy as xp
    q = u * T["gate"]
    h = xp.tanh(x @ T["W1"] + T["b1"] + q @ T["B1"])
    h = xp.tanh(h @ T["W2"] + T["b2"] + ((h @ T["U2"]) * (q @ T["C2"])) @ T["V2"] + q @ T["Bm2"])
    return h @ T["W3"] + T["b3"] + ((h @ T["U3"]) * (q @ T["C3"])) @ T["V3"] + q @ T["Bm3"]


def fold_templates(T: dict, u) -> tuple:
    """(W1, b1, W2, b2, W3, b3), kernel (in, out) layout, float64: ``actor_logits`` at fixed ``u`` multiplied out."""
    T = {k: np.asarray(v, np.float64) for k, v in T.items()}
    q = np.asarray(u, np.float64) * T["gate"]
    return (T["W1"], T["b1"] + q @ T["B1"],
            T["W2"] + (T["U2"] * (q @ T["C2"])) @ T["V2"], T["b2"] + q @ T["Bm2"],
            T["W3"] + (T["U3"] * (q @ T["C3"])) @ T["V3"], T["b3"] + q @ T["Bm3"])


@functools.lru_cache(maxsize=None)
def _jitted(acfg: ActorConfig):
    import jax
    import jax.numpy as jnp

    mod = make_actor(acfg)

    def logits(params, G, mean, std, obs, u):
        return actor_logits(mod.apply({"params": params}, G), (obs - mean) / std, u)

    def folded(W, b, x):
        return jnp.tanh(jnp.tanh(x @ W[0].T + b[0]) @ W[1].T + b[1]) @ W[2].T + b[2]

    return {"init": jax.jit(mod.init), "logits": jax.jit(logits), "folded": jax.jit(folded),
            "factored": jax.jit(lambda T, x, u: actor_logits(T, x, u)),
            "templates": jax.jit(lambda p, G: mod.apply({"params": p}, G)),
            "tokens": jax.jit(lambda p, G: mod.apply({"params": p}, G, True)[1])}


def _cast(tree, dtype):
    import jax

    return jax.tree.map(lambda a: np.asarray(a, dtype), tree)


def body_templates(actor_params: dict, acfg: ActorConfig, graph) -> dict:
    """One body's templates from the Flax encoder in float64 (numpy)."""
    import jax

    with jax.enable_x64(True):
        T = _jitted(acfg)["templates"](_cast(actor_params, np.float64), graph_arrays(graph, np.float64))
        T = {k: np.asarray(v) for k, v in T.items()}
    if any(v.dtype != np.float64 or not np.isfinite(v).all() for v in T.values()):
        raise Wall2ThreeBodyError("templates are not finite float64")
    return T


# ====================================================================== identifiability

_LEG = {"ant": (r"^(fl|fr|bl|br)(?=_)",), "walker": (r"_(right|left)(?=[._])",),
        "halfcheetah": (r"^([bf])(?=thigh|shin|foot)",)}


def interchangeable_ports(graph, direction: str) -> list[tuple[int, int]]:
    """Port pairs of one direction whose names differ only in the leg (Walker right / left, HalfCheetah hind / fore,
    Ant's four legs)."""
    ports = graph.obs_ports if direction == "obs" else graph.act_ports
    groups: dict[str, list[int]] = {}
    for i, p in enumerate(ports):
        s = p.name
        for pat in _LEG[graph.family]:
            s = re.sub(pat, "*", s)
        if s != p.name:
            groups.setdefault(s, []).append(i)
    return [(a, b) for v in groups.values() for i, a in enumerate(v) for b in v[i + 1:]]


def _structural_ids(graph, depth: int, tags: bool = True) -> dict[str, list[str]]:
    """Exact descriptors after ``depth`` rounds (parent + multiset of children): ports with equal ids are equal for EVERY
    choice of encoder parameters."""
    t = _graph_cache().get(graph)
    sha = lambda *b: hashlib.sha256(b"|".join(b)).digest()  # noqa: E731
    q = lambda x: (np.round(np.asarray(x, np.float64), 9) + 0.0).tobytes()  # noqa: E731
    h = [sha(q(x)) for x in t.node_feat]
    for _ in range(depth):
        h = [sha(h[i], h[t.parent[i]] if t.parent[i] >= 0 else b"-",
                 *sorted(h[j] for j in np.flatnonzero(t.parent == i))) for i in range(len(h))]
    return {d: [sha(h[a], q(f), q(tg) if tags else b"").hex() for a, f, tg in zip(at, ft, tag)]
            for d, at, ft, tag in (("obs", t.in_attach, t.in_feat, t.in_tag), ("act", t.out_attach, t.out_feat, t.out_tag))}


def check_graph_port_identifiability(graphs_by_family: dict, mp_depth: int, acfg: ActorConfig | None = None,
                                     actor_params: dict | None = None, use_tags: bool = True) -> dict:
    """ZERO collisions between any two observation ports or any two action ports of a body, or ``Wall2ThreeBodyError``.

    Checked twice: exact structural descriptors (``_structural_ids``) and the tokens of the actual Flax encoder with
    ``mp_depth`` rounds (relative distance > ``COLLISION_TOL``; fresh parameters unless given). Also refuses an
    ``mp_depth`` that cannot carry the branch origin to the deepest actuator. ``use_tags=False`` removes the sibling tags
    (a negative control: Walker's legs then collide)."""
    import jax

    acfg = replace(acfg or ActorConfig(), num_mp_steps=int(mp_depth))
    depth = {f: depth_report(g) for f, g in graphs_by_family.items()}
    short = [f"{f}: {mp_depth} rounds < {d['actuator_to_branch_origin']} edges from the deepest actuator to its branch origin"
             for f, d in depth.items() if mp_depth < d["actuator_to_branch_origin"]]
    if short:
        raise Wall2ThreeBodyError("too few message-passing rounds: " + "; ".join(short))
    params = actor_params if actor_params is not None else init_actor(acfg, jax.random.PRNGKey(0))
    rep, bad = {"mp_depth": int(mp_depth), "tags": bool(use_tags), "bodies": {}}, []
    for f, graph in graphs_by_family.items():
        G = graph_arrays(graph)
        if not use_tags:
            G = dict(G, in_tag=0 * G["in_tag"], out_tag=0 * G["out_tag"])
        tok = _jitted(acfg)["tokens"](params, G)
        ids = _structural_ids(graph, int(mp_depth), use_tags)
        out = dict(depth[f], collisions=[], leg_pairs={})
        for d, ports, X in (("obs", graph.obs_ports, tok["obs_token"]), ("act", graph.act_ports, tok["act_token"])):
            X = np.asarray(X, np.float64)
            D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)) / np.linalg.norm(X, axis=-1).mean()
            names = [p.name for p in ports]
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    exact = ids[d][i] == ids[d][j]
                    if exact or not D[i, j] > COLLISION_TOL:
                        out["collisions"].append([d, names[i], names[j], "structural" if exact else "token",
                                                  float(D[i, j])])
            out[f"{d}_min_rel_distance"] = float(D[np.triu_indices(len(names), 1)].min())
            for i, j in interchangeable_ports(graph, d):
                out["leg_pairs"][f"{d}:{names[i]}|{names[j]}"] = float(D[i, j])
        bad += [f"{f} {c[0]}: {c[1]} == {c[2]} ({c[3]}, rel. distance {c[4]:.2e})" for c in out["collisions"]]
        rep["bodies"][f] = out
    rep["ok"] = not bad
    if bad:
        raise Wall2ThreeBodyError(f"graph ports are not identifiable ({len(bad)}):\n  " + "\n  ".join(bad[:40]))
    return rep


# ====================================================================== conditioning

@dataclass(frozen=True)
class CondPrep3Body:
    """u = clip((c - mean) / denom, +-clip), or u = 0 for ``kind`` "zero"."""
    kind: str                            # z | label | zero
    mean: np.ndarray
    denom: np.ndarray
    clip: float = 5.0
    eps: float = 1e-8
    n_fit: int = 0
    fit_sha256: str = ""

    @property
    def dim(self) -> int:
        return len(self.mean)

    @staticmethod
    def fit(kind: str, codes: dict, clip: float = 5.0, eps: float = 1e-8) -> "CondPrep3Body":
        """``codes``: {(source body, profile, root): vector} of the unique training codes; each body weighs exactly 1/3."""
        keys = sorted(codes)
        if {k[0] for k in keys} != set(FAMILIES) or kind not in ("z", "label", "zero") or not clip > 0:
            raise Wall2ThreeBodyError(f"CondPrep needs codes of all of {FAMILIES}, kind z | label | zero and clip > 0")
        X = {f: np.stack([np.asarray(codes[k], np.float64) for k in keys if k[0] == f]) for f in FAMILIES}
        sha = _sha_arrays(np.array(json.dumps(keys)), *X.values())
        n, d = len(keys), X[FAMILIES[0]].shape[1]
        if kind == "zero":
            return CondPrep3Body("zero", np.zeros(d), np.ones(d), float(clip), eps, n, sha)
        if not all(np.isfinite(x).all() for x in X.values()):
            raise Wall2ThreeBodyError("non-finite training codes")
        mean = np.mean([x.mean(0) for x in X.values()], 0)
        var = np.mean([((x - mean) ** 2).mean(0) for x in X.values()], 0)
        return CondPrep3Body(kind, mean, np.sqrt(var + eps), float(clip), eps, n, sha)

    def __call__(self, c) -> np.ndarray:
        c = np.asarray(c, np.float64)
        if c.shape[-1] != self.dim or not np.isfinite(c).all():
            raise Wall2ThreeBodyError(f"code shape {c.shape} / finiteness does not fit dim {self.dim}")
        if self.kind == "zero":
            return np.zeros_like(c)
        return np.clip((c - self.mean) / self.denom, -self.clip, self.clip)

    def to_json(self) -> dict:
        return dict(asdict(self), mean=self.mean.tolist(), denom=self.denom.tolist(),
                    rule="u = clip((c - mean) / sqrt(var + eps), +-clip); each source body weighs 1/3")

    @staticmethod
    def from_json(d: dict) -> "CondPrep3Body":
        return CondPrep3Body(d["kind"], np.asarray(d["mean"], np.float64), np.asarray(d["denom"], np.float64),
                             float(d["clip"]), float(d["eps"]), int(d["n_fit"]), d["fit_sha256"])


def intended_label(profile: int, man: dict | None = None) -> np.ndarray:
    """The profile's private knots / spread (speed, then height). The target body is the graph's job, so no body one-hot.
    Train-split profiles only."""
    if V3.profile_split(int(profile)) != "train":
        raise Wall2ThreeBodyError(f"profile {profile} is {V3.profile_split(int(profile))}; train only")
    return (V3.profile_knots(int(profile), man=man) / V3.DEFAULT.spreads()[:, None]).ravel()


# ====================================================================== streams + reward tables

def stream_plan_3body(profiles) -> list[tuple[str, int, int]]:
    """(source body, profile, root) of every training stream; stream k comes from source body ``k % 3``."""
    return [(f, p, r) for p in sorted({int(p) for p in profiles}) for r in ROOTS for f in FAMILIES]


def steps_per_cycle(target: str) -> int:
    dt = TB.expected_dt_3body(target)
    n = int(round(TB.CYCLE_S / dt))
    if not math.isclose(n * dt, TB.CYCLE_S, rel_tol=1e-9):
        raise Wall2ThreeBodyError(f"{target}: {TB.CYCLE_S} s is not a whole number of control steps")
    return n


def achieved_tables(target: str, speed, height_frac, live) -> dict:
    """A source actor's measured curve on the uniform public clock points -> per control step of the TARGET cycle: speed
    offset (m/s), height offset (m, target h0) and mask. Periodic linear interpolation; a step is live only if every clock
    point it uses is live."""
    from .wall1_fable_screen import clock_u

    s, h, m = np.asarray(speed, np.float64), np.asarray(height_frac, np.float64), np.asarray(live, bool)
    n = len(m)
    if s.shape != (n,) or h.shape != (n,) or not np.allclose(clock_u(), (np.arange(n) + 0.5) / n, atol=1e-12):
        raise Wall2ThreeBodyError("achieved curve is not on the uniform public clock")
    t = TB.target_clock_times_3body(target, steps_per_cycle(target))             # one "bin" per step: the step times k dt
    pos = np.round(t / TB.CYCLE_S * n - 0.5, 9)
    lo = np.floor(pos).astype(int)
    w = pos - lo
    lo, hi = lo % n, (lo + 1) % n
    ok = m[lo] & (m[hi] | (w == 0))
    f = lambda y: np.where(ok, (1 - w) * np.where(m, y, 0.0)[lo] + w * np.where(m, y, 0.0)[hi], 0.0)  # noqa: E731
    return {"speed": f(s).astype(np.float32), "height": (TB.nominal_height_3body(target) * f(h)).astype(np.float32),
            "mask": ok.astype(np.float32)}


def intended_tables(target: str, profile: int, man: dict | None = None) -> dict:
    """``matched_program``'s private tables of ``profile`` on the target body; every step live."""
    n = steps_per_cycle(target)
    s, h = V3.profile_tables(int(profile), n, TB.nominal_height_3body(target), man=man)
    return {"speed": s, "height": h, "mask": np.ones(n, np.float32)}


@dataclass
class Plan3Body:
    arm: str
    streams: list
    codes: dict                          # {(source, profile, root): raw conditioning vector}
    prep: CondPrep3Body
    U: np.ndarray                        # (streams, d_cond) float32
    tables: dict                         # {target: {"speed" | "height" | "mask": (streams, steps)}}
    fit_profiles: list
    release: dict

    def record(self) -> dict:
        return {"arm": self.arm, "n_streams": len(self.streams), "fit_profiles": self.fit_profiles,
                "streams_sha256": _sha_arrays(np.array(json.dumps(self.streams))), "u_sha256": _sha_arrays(self.U),
                "tables_sha256": {f: _sha_arrays(*(t[k] for k in ("speed", "height", "mask")))
                                  for f, t in self.tables.items()},
                "cond_prep": self.prep.to_json(), "release": self.release}


def check_train_profiles(profiles) -> None:
    bad = [p for p in profiles if V3.profile_split(int(p)) != "train"]
    if bad:
        raise Wall2ThreeBodyError(f"profiles {bad[:8]} are not on the v3 train split (v3_val / test are never read here)")


def build_plan(table: dict, fit_profiles, arm: str, targets=FAMILIES, release: dict | None = None,
               man: dict | None = None, clip: float = 5.0) -> Plan3Body:
    """``table``: ``wall1_v7_3body.load_latent_table`` of the training profiles. The plan of one target does not depend on
    which other targets are trained."""
    if arm not in ARMS:
        raise Wall2ThreeBodyError(f"arm {arm!r}: one of {ARMS}")
    fit = sorted({int(p) for p in fit_profiles})
    check_train_profiles(fit)
    streams = stream_plan_3body(fit)
    if set(table["latents"]) != set(streams):
        raise Wall2ThreeBodyError("latent table rows are not exactly the training (source body, profile, root) triplets")
    if arm == "label_oracle":
        codes = {k: intended_label(k[1], man) for k in streams}
    elif arm == "mean_target":
        codes = {k: np.zeros(int(table["latent_dim"])) for k in streams}
    else:
        codes = {k: np.asarray(table["latents"][k], np.float64) for k in streams}
    prep = CondPrep3Body.fit({"z_transfer": "z", "mean_target": "zero", "label_oracle": "label"}[arm], codes, clip)
    tabs = {}
    for f in targets:
        if arm == "label_oracle":
            per = {p: intended_tables(f, p, man) for p in fit}
            rows = [per[k[1]] for k in streams]
        else:
            rows = [achieved_tables(f, *(table["achieved"][k][n] for n in ("speed", "height_frac", "live_mask")))
                    for k in streams]
        tabs[f] = {k: np.stack([r[k] for r in rows]) for k in ("speed", "height", "mask")}
    U = np.stack([prep(codes[k]) for k in streams]).astype(np.float32)
    return Plan3Body(arm, streams, codes, prep, U, tabs, fit, dict(release or {}))


def load_wall1_release(path, release_sha256: str) -> dict:
    """The pinned Wall #1 release; returns its manifest."""
    from . import wall1_v7_3body as E

    m = E.load_release(path)["manifest"]
    if m["release_sha256"] != release_sha256:
        raise Wall2ThreeBodyError(f"{path}: release_sha256 {m['release_sha256']} != the pinned {release_sha256}")
    check_train_profiles([*m["fit_profiles"], *m["eval_profiles"]])
    return m


def release_record(m: dict, path) -> dict:
    return {"path": str(path), "release_sha256": m["release_sha256"], "encoder_sha256": m["encoder_sha256"],
            "mode": m["mode"], "latent_dim": m["latent_dim"], "latent_geometry": m["latent_geometry"],
            "diagnostic": m.get("diagnostic"), "standard_split": m.get("standard_split"), "gate_sha256": m["gate_sha256"]}


def admission_summary(m: dict, path) -> dict:
    """What the two gates said about the rows behind a release. The manifest has no list of dropped profiles; it is read from
    the release's report when that report names this ``release_sha256`` (else None: not recorded)."""
    from . import wall1_v7_3body as E

    adm, dropped = m.get("admission") or {}, None
    v3, hc = adm.get("v3_scale") or {}, adm.get("halfcheetah") or {}
    rp = Path(path) / E.REPORT_NAME
    if rp.is_file():
        rep = json.loads(rp.read_text())
        if rep.get("release_sha256") == m["release_sha256"]:
            dropped = (rep.get("cohort") or {}).get("dropped_incomplete_profiles")
    return {"v3_scale_decision": v3.get("decision"), "hc_decision": hc.get("decision"), "hc_cohort": hc.get("cohort"),
            "standard_split": m.get("standard_split"), "n_fit_profiles": len(m["fit_profiles"]),
            "n_eval_profiles": len(m["eval_profiles"]), "dropped_profiles": dropped}


# ====================================================================== PPO learner

def _register_state():
    import flax

    @flax.struct.dataclass
    class LearnerState:
        actor: dict                      # shared parameters
        actor_opt: object
        critics: dict                    # {target: value parameters}
        critic_opts: dict
        obs_stats: dict                  # {target: running statistics of the PUBLIC observation only}

    return LearnerState


@functools.lru_cache(maxsize=None)
def _state_class():
    return _register_state()


class Learner:
    """The synchronized update. ``targets`` with one entry is the independent mode of the same actor."""

    def __init__(self, targets: dict, graphs: dict, acfg: ActorConfig, pcfg: PPOConfig3Body):
        import jax
        import optax
        from brax.training import distribution, networks
        from flax import linen

        self.order = tuple(f for f in FAMILIES if f in targets)
        if not self.order or set(targets) != set(self.order):
            raise Wall2ThreeBodyError(f"targets {sorted(targets)}: a non-empty subset of {FAMILIES}")
        self.targets, self.acfg, self.pcfg, self.graphs = targets, acfg, pcfg, {f: graphs[f] for f in self.order}
        for f in self.order:
            bad = TB.graph_problems(graphs[f], TB.get_family_spec(f))
            if acfg.num_mp_steps < depth_report(graphs[f])["actuator_to_world"]:
                bad.append(f"{acfg.num_mp_steps} message-passing steps < the actuator depth {depth_report(graphs[f])}")
            if bad:
                raise Wall2ThreeBodyError(f"{f}: " + "; ".join(bad))
        self.G = {f: graph_arrays(graphs[f]) for f in self.order}
        self.module = make_actor(acfg)
        self.dist = {f: distribution.NormalTanhDistribution(event_size=targets[f].act_dim) for f in self.order}
        self.value = {f: networks.make_value_network(targets[f].obs_dim + acfg.d_cond, hidden_layer_sizes=(256, 256),
                                                     activation=linen.tanh) for f in self.order}
        self.opt = optax.adam(pcfg.learning_rate)
        self.learn = jax.jit(self._learn)
        self._ratio = {f: jax.jit(functools.partial(self._ratio_deviation, f)) for f in self.order}

    def templates(self, actor, f: str) -> dict:
        return self.module.apply({"params": actor}, self.G[f])

    def body_key(self, key, f: str):
        """A body's random stream depends on the body, not on which other bodies are trained."""
        import jax

        return jax.random.fold_in(key, FAMILIES.index(f))

    def init(self, key):
        import jax
        import jax.numpy as jnp
        from brax.training.acme import running_statistics

        ka, kc = jax.random.split(key)
        actor = init_actor(self.acfg, ka)
        critics = {f: self.value[f].init(self.body_key(kc, f)) for f in self.order}
        return _state_class()(
            actor=actor, actor_opt=self.opt.init(actor), critics=critics,
            critic_opts={f: self.opt.init(critics[f]) for f in self.order},
            obs_stats={f: running_statistics.init_state(jax.ShapeDtypeStruct((self.targets[f].obs_dim,), jnp.float32))
                       for f in self.order})

    def split_obs(self, f: str, stats, obs):
        """(normalized public observation, u) of [obs, u] rows; u is never normalized here."""
        o = self.targets[f].obs_dim
        if obs.shape[-1] != o + self.acfg.d_cond:
            raise Wall2ThreeBodyError(f"{f}: actor input width {obs.shape[-1]} != obs {o} + code {self.acfg.d_cond}")
        return (obs[..., :o] - stats.mean) / stats.std, obs[..., o:]

    def body_loss(self, actor, critic, f: str, stats, mb: dict, key):
        """Brax's ``compute_ppo_loss`` (policy + 0.25 value MSE + entropy) with this body's gamma and reward scaling. The
        actor and the critic share no parameters, so one backward pass gives both gradients."""
        import jax
        import jax.numpy as jnp
        from brax.training.agents.ppo.losses import compute_gae

        t, p, dist = self.targets[f], self.pcfg, self.dist[f]
        last = mb["last_next_obs"]
        mb = {k: jnp.swapaxes(v, 0, 1) for k, v in mb.items() if k != "last_next_obs"}        # time first
        x, u = self.split_obs(f, stats, mb["obs"])
        logits = actor_logits(self.templates(actor, f), x, u)
        value = lambda a, b: self.value[f].apply(None, critic, jnp.concatenate([a, b], -1))  # noqa: E731
        baseline, boot = value(x, u), value(*self.split_obs(f, stats, last))
        vs, adv = compute_gae(truncation=mb["truncation"],
                              termination=(1 - mb["discount"]) * (1 - mb["truncation"]),
                              rewards=mb["reward"] * t.reward_scaling, values=baseline, bootstrap_value=boot,
                              lambda_=p.gae_lambda, discount=t.gamma)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ratio = jnp.exp(dist.log_prob(logits, mb["raw_action"]) - mb["log_prob"])
        eps = p.clipping_epsilon
        policy_loss = -jnp.mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - eps, 1 + eps) * adv))
        v_loss = 0.25 * jnp.mean((vs - baseline) ** 2)
        entropy = jnp.mean(dist.entropy(logits, key))
        total = policy_loss + v_loss - p.entropy_cost * entropy
        new, old = dist.create_dist(logits), dist.create_dist(mb["logits"])
        return total, jax.lax.stop_gradient(
            {"total_loss": total, "policy_loss": policy_loss, "v_loss": v_loss, "entropy": entropy,
             "kl": jnp.mean(new.kl_divergence(old)), "clip_fraction": jnp.mean(jnp.abs(ratio - 1) > eps),
             "ratio_dev": jnp.max(jnp.abs(ratio - 1)), "policy_std": jnp.mean(new.scale)})

    def minibatch_gradients(self, actor, critics: dict, obs_stats: dict, mbs: dict, keys: dict):
        """({target: actor gradient}, {target: critic gradient}, {target: metrics}), all at the same ``actor``."""
        import jax

        ga, gc, met = {}, {}, {}
        for f in self.order:
            (_, met[f]), (ga[f], gc[f]) = jax.value_and_grad(self.body_loss, argnums=(0, 1), has_aux=True)(
                actor, critics[f], f, obs_stats[f], mbs[f], keys[f])
        return ga, gc, met

    def average(self, ga: dict):
        """Equal weight per target body (1/3 in shared mode)."""
        import jax

        w = 1.0 / len(self.order)
        return jax.tree.map(lambda *g: sum(g) * w, *(ga[f] for f in self.order))

    def _shuffle(self, f: str, batch: dict, key):
        import jax

        n = batch["reward"].shape[0]
        perm = jax.random.permutation(key, n)
        M = self.pcfg.num_minibatches
        return jax.tree.map(lambda x: x[perm].reshape((M, n // M) + x.shape[1:]), batch)

    def _learn(self, st, batches: dict, key):
        """updates_per_batch x num_minibatches synchronized steps; then the observation statistics take in the batch."""
        import jax
        import jax.numpy as jnp
        import optax
        from brax.training.acme import running_statistics

        def step(carry, mbs):
            actor, aopt, critics, copts, keys = carry
            ks = {f: jax.random.split(keys[f]) for f in self.order}
            ga, gc, met = self.minibatch_gradients(actor, critics, st.obs_stats, mbs, {f: ks[f][1] for f in self.order})
            upd, aopt = self.opt.update(self.average(ga), aopt)
            actor = optax.apply_updates(actor, upd)
            critics, copts = dict(critics), dict(copts)
            for f in self.order:
                upd, copts[f] = self.opt.update(gc[f], copts[f])
                critics[f] = optax.apply_updates(critics[f], upd)
                met[f]["actor_grad_norm"] = optax.global_norm(ga[f])
            return (actor, aopt, critics, copts, {f: ks[f][0] for f in self.order}), met

        def epoch(carry, _):
            keys = carry[-1]
            ks = {f: jax.random.split(keys[f]) for f in self.order}
            data = {f: self._shuffle(f, batches[f], ks[f][1]) for f in self.order}
            return jax.lax.scan(step, carry[:-1] + ({f: ks[f][0] for f in self.order},), data)

        keys = {f: self.body_key(key, f) for f in self.order}
        (actor, aopt, critics, copts, _), met = jax.lax.scan(
            epoch, (st.actor, st.actor_opt, st.critics, st.critic_opts, keys), (), length=self.pcfg.updates_per_batch)
        out = {f: {k: jnp.mean(v) for k, v in met[f].items() if k != "ratio_dev"} for f in self.order}
        for f in self.order:
            out[f]["epoch0_step0_ratio_dev"] = met[f]["ratio_dev"][0, 0]
            out[f]["max_ratio_dev"] = jnp.max(met[f]["ratio_dev"])
        stats = {f: running_statistics.update(st.obs_stats[f], batches[f]["obs"][..., :self.targets[f].obs_dim])
                 for f in self.order}
        return st.replace(actor=actor, actor_opt=aopt, critics=critics, critic_opts=copts, obs_stats=stats), out

    def _ratio_deviation(self, f: str, actor, stats, batch: dict):
        import jax.numpy as jnp

        logits = actor_logits(self.templates(actor, f), *self.split_obs(f, stats, batch["obs"]))
        dev = jnp.abs(jnp.exp(self.dist[f].log_prob(logits, batch["raw_action"]) - batch["log_prob"]) - 1)
        return {"mean": jnp.mean(dev), "max": jnp.max(dev)}


def epoch0_ratio_deviation(learner: Learner, state, batches: dict) -> dict:
    """{target: {"mean", "max"} of |importance ratio - 1|} over whole fresh batches, before any update.

    Equal parameters and statistics give exactly 1 when the rollout and this check compute the templates with the same
    instructions, and at most ``RATIO_TOL`` is expected. If a backend compiles the two differently, float32 rounding of the
    generated weights alone gives a mean of ~1e-5 and, over 2e5 transitions, a maximum of ~1e-4 (the rarest actions). So a run
    stops only above ``RATIO_STOP``; a genuine mismatch (other parameters or normalizer statistics) is far larger."""
    return {f: {k: float(x) for k, x in learner._ratio[f](state.actor, state.obs_stats[f], batches[f]).items()}
            for f in learner.order}


def policy_fn(learner: Learner, f: str, actor, stats):
    """The rollout policy; the body's templates are computed here, once, outside the rollout loop."""
    T, dist = learner.templates(actor, f), learner.dist[f]

    def policy(obs, key):
        logits = actor_logits(T, *learner.split_obs(f, stats, obs))
        raw = dist.sample_no_postprocessing(logits, key)
        return dist.postprocess(raw), {"log_prob": dist.log_prob(logits, raw), "raw_action": raw, "logits": logits}

    return policy


def to_batch(data) -> dict:
    """Brax transitions (unrolls, time, envs, ...) -> trajectories (envs x unrolls, time, ...)."""
    import jax
    import jax.numpy as jnp

    data = jax.tree.map(lambda x: jnp.swapaxes(x, 1, 2).reshape((-1, x.shape[1]) + x.shape[3:]), data)
    return {"obs": data.observation, "last_next_obs": data.next_observation[:, -1], "reward": data.reward,
            "discount": data.discount, "truncation": data.extras["state_extras"]["truncation"],
            **data.extras["policy_extras"]}


class Collector:
    """One target body's native-shape environments and rollout."""

    def __init__(self, learner: Learner, f: str, base_env, tables: dict, U):
        import jax
        from . import wall2_rl_decoder as R

        t = learner.targets[f]
        if (base_env.observation_size, base_env.action_size) != (t.obs_dim, t.act_dim) or len(U) != len(tables["speed"]) \
                or t.num_envs % len(U):
            raise Wall2ThreeBodyError(f"{f}: environment, tables, codes and stream count do not fit together")
        self.learner, self.f, self.t = learner, f, t
        self.env = R.make_training_env(base_env, tables, U, learner.pcfg.episode_length)
        self.reset = jax.jit(lambda key: self.env.reset(jax.random.split(key, t.num_envs)))
        self.collect = jax.jit(self._collect)

    def _collect(self, actor, stats, env_state, key):
        import jax
        import jax.numpy as jnp
        from brax.training import acting

        policy = policy_fn(self.learner, self.f, actor, stats)

        def unroll(s, k):
            return acting.generate_unroll(self.env, s, policy, k, self.t.unroll_length,
                                          extra_fields=("truncation", "src"))

        env_state, data = jax.lax.scan(unroll, env_state, jax.random.split(key, self.learner.pcfg.unrolls_per_env))
        src = data.extras["state_extras"]["src"].reshape(-1) % len(FAMILIES)          # the stream plan's source order
        ended = 1 - data.discount
        trunc = data.extras["state_extras"]["truncation"]
        m = {"transitions": jnp.asarray(data.reward.size, jnp.int32), "falls": jnp.sum(ended * (1 - trunc)),
             "episodes_ended": jnp.sum(ended), "reward_per_step": jnp.mean(data.reward),
             "reward_per_step_by_source": jax.ops.segment_sum(data.reward.reshape(-1), src, len(FAMILIES))
             / jnp.maximum(jax.ops.segment_sum(jnp.ones_like(src, jnp.float32), src, len(FAMILIES)), 1)}
        return env_state, to_batch(data), m


# ====================================================================== export + parity

def obs_stats_numpy(stats) -> dict:
    return {"mean": np.asarray(stats.mean, np.float64), "std": np.asarray(stats.std, np.float64),
            "std_eps": float(np.asarray(stats.std_eps))}


def fold_graph_actor_to_policy_artifact(actor_params: dict, graph, obs_stats: dict, cond_prep: CondPrep3Body, z,
                                        acfg: ActorConfig, meta: dict | None = None, templates: dict | None = None):
    """Standalone float64 ``PolicyArtifact`` for raw conditioning ``z`` (``wall2_rl_decoder.export_artifact``'s layout: loc in
    W3 / b3, raw_scale in ``dist_head``). No graph encoder and no code at rollout. ``templates``: ``body_templates`` of the same
    parameters and graph, to fold many codes."""
    from .schema import ObsNormalizer, PolicyArtifact

    T = templates if templates is not None else body_templates(actor_params, acfg, graph)
    W1, b1, W2, b2, W3, b3 = fold_templates(T, cond_prep(z))
    a = graph.act_dim
    if W1.shape[0] != graph.obs_dim or W3.shape[1] != 2 * a:
        raise Wall2ThreeBodyError("templates belong to another graph")
    norm = ObsNormalizer(mean=np.asarray(obs_stats["mean"], np.float64), denom=np.asarray(obs_stats["std"], np.float64),
                         clip=None, eps=float(obs_stats["std_eps"]), eps_placement="inside_sqrt")
    dist = {"W": W3[:, a:].T.copy(), "b": b3[a:].copy(),
            "transform": "scale = softplus(W h + b) + 0.001; action = tanh(loc + scale * eps)"}
    m = dict(meta or {}, wall2_rl_3body={"version": VERSION, "target": graph.family,
                                         "cond_sha256": _sha_arrays(np.asarray(z, np.float64))})
    return PolicyArtifact(weights=[W1.T.copy(), W2.T.copy(), W3[:, :a].T.copy()],
                          biases=[b1.copy(), b2.copy(), b3[:a].copy()], graph=graph, normalizer=norm, dist_head=dist,
                          meta=m)


def _heads(loc, raw, noise) -> dict:
    """Brax ``NormalTanhDistribution``: the four compared outputs."""
    scale = np.logaddexp(0.0, raw) + 0.001
    return {"loc": loc, "raw_scale": raw, "det_action": np.tanh(loc), "noise_action": np.tanh(loc + scale * noise)}


def artifact_heads(art, graph, obs, noise) -> dict:
    """The reloaded artifact alone, through the native evaluator's ``NumpyActor``."""
    from .source_swap import NumpyActor

    actor = NumpyActor(art, graph)
    x = (np.asarray(obs, np.float64) - actor.mean) / actor.denom
    h = np.tanh(np.tanh(x @ actor.W[0].T + actor.b[0]) @ actor.W[1].T + actor.b[1])
    out = _heads(h @ actor.W[2].T + actor.b[2], h @ art.dist_head["W"].T + art.dist_head["b"], noise)
    return dict(out, det_action=np.stack([actor(o) for o in obs]))


def float32_breakdown(actor_params: dict, acfg: ActorConfig, graph, T: dict, cases) -> dict:
    """The two sources of the float32 difference, measured apart (diagnostics; not gated). ``T``: float64 templates.
    ``cases``: (artifact folded from ``T32``, normalized observations, u, noise), ``T32`` being ``T`` cast to float32."""
    import jax

    fns, f4, T32 = _jitted(acfg), np.float32, _cast(T, np.float32)
    with jax.enable_x64(False):
        gen = fns["templates"](_cast(actor_params, f4), graph_arrays(graph, f4))
        same = 0.0
        for art, x, u, noise in cases:
            x, d = np.asarray(x, f4), art.dist_head
            W = [np.asarray(w, f4) for w in (*art.weights[:2], np.concatenate([art.weights[2], d["W"]]))]
            b = [np.asarray(v, f4) for v in (*art.biases[:2], np.concatenate([art.biases[2], d["b"]]))]
            ys = fns["factored"](T32, x, np.asarray(u, f4)), fns["folded"](W, b, x)
            if any(y.dtype != f4 for y in ys):
                raise Wall2ThreeBodyError("the float32 breakdown did not run in float32")
            p, q = (_heads(y[:, :graph.act_dim], y[:, graph.act_dim:], noise) for y in (np.asarray(y, np.float64) for y in ys))
            same = max(same, *(float(np.abs(p[h] - q[h]).max()) for h in p))
    return {"f32_same_template_max_abs": same,
            "f32_template_gen_max_abs": max(float(np.abs(np.asarray(gen[k], np.float64) - T32[k]).max()) for k in GENERATED)}


def verify_3body_export_parity(actor_params: dict, acfg: ActorConfig, graphs: dict, obs_stats: dict,
                               cond_prep: CondPrep3Body, codes: dict, obs: dict | None = None, n_obs: int = 32,
                               large: float = 100.0, seed: int = 0) -> dict:
    """``codes``: {source body: (n, d) raw codes}. ``obs``: {target: real observations} (default: draws from the running
    statistics); "large" observations lie ``large`` standard deviations out. Returns the worst discrepancy per body with
    its code, observation set, head and dtype; ``ok``: every float64 discrepancy <= ``PARITY_TOL`` (nothing is raised)."""
    import jax

    from .schema import PolicyArtifact

    named = {"zero": cond_prep.mean.copy(), **{f"{s}/{i}": np.asarray(c, np.float64)
                                               for s, cs in codes.items() for i, c in enumerate(cs)}}
    if set(codes) != set(FAMILIES) or (cond_prep.kind != "zero" and not all(
            np.abs(cond_prep(c)).max() > 0 for n, c in named.items() if n != "zero")):
        raise Wall2ThreeBodyError("parity needs non-zero codes of every source body")
    fn = _jitted(acfg)["logits"]
    rows, bodies = [], {}
    with tempfile.TemporaryDirectory() as td:
        for f, g in graphs.items():
            rng = np.random.default_rng(_seed(SALT, "parity", f, seed))
            st, T = obs_stats[f], body_templates(actor_params, acfg, g)
            near = st["mean"] + st["std"] * rng.normal(size=(n_obs, g.obs_dim)) if obs is None else \
                np.asarray(obs[f], np.float64)[:n_obs]
            sets = {"normal": near, "large": st["mean"] + large * st["std"] * rng.normal(size=(n_obs, g.obs_dim))}
            T32, cases = _cast(T, np.float32), []
            for name, c in named.items():
                art32 = fold_graph_actor_to_policy_artifact(actor_params, g, st, cond_prep, c, acfg, templates=T32)
                art = fold_graph_actor_to_policy_artifact(actor_params, g, st, cond_prep, c, acfg, templates=T)
                art2 = PolicyArtifact.load(art.save(Path(td) / f"{f}_{name.replace('/', '_')}.pt"))
                if art2.identity() != art.identity():
                    raise Wall2ThreeBodyError(f"{f}: artifact identity changed on save / reload")
                for kind, o in sets.items():
                    noise = rng.normal(size=(len(o), g.act_dim))
                    got = artifact_heads(art2, g, o, noise)
                    cases.append((art32, (o - st["mean"]) / st["std"], cond_prep(c), noise))
                    for dt in (np.float64, np.float32):
                        with jax.enable_x64(dt is np.float64):
                            y = fn(_cast(actor_params, dt), graph_arrays(g, dt), st["mean"].astype(dt),
                                   st["std"].astype(dt), o.astype(dt), cond_prep(c).astype(dt))
                            if y.dtype != dt:
                                raise Wall2ThreeBodyError(f"reference ran in {y.dtype}, not {np.dtype(dt)}")
                            y = np.asarray(y, np.float64)
                        want = _heads(y[:, :g.act_dim], y[:, g.act_dim:], noise)
                        rows += [{"body": f, "code": name, "obs": kind, "head": h, "dtype": np.dtype(dt).name,
                                  "max_abs_diff": float(np.abs(got[h] - want[h]).max())} for h in want]
            mine = [r for r in rows if r["body"] == f]
            worst = lambda **q: max((r for r in mine if all(r[k] == v for k, v in q.items())),  # noqa: E731
                                    key=lambda r: r["max_abs_diff"])
            w64 = worst(dtype="float64")
            bodies[f] = {"worst_float64": w64, "worst_float32_normal": worst(dtype="float32", obs="normal"),
                         "worst_float32_normal_det_action": worst(dtype="float32", obs="normal", head="det_action"),
                         "worst_float32_large": worst(dtype="float32", obs="large"),
                         **float32_breakdown(actor_params, acfg, g, T, cases),
                         "ok": bool(w64["max_abs_diff"] <= PARITY_TOL)}
    return {"tolerance": PARITY_TOL, "gated_dtype": "float64", "n_obs": n_obs, "large_sd": large, "codes": list(named),
            "bodies": bodies, "ok": all(b["ok"] for b in bodies.values()),
            "max_abs_diff_float64": max(b["worst_float64"]["max_abs_diff"] for b in bodies.values())}


# ====================================================================== checkpoint

def run_tag(mode: str, arm: str, seed: int, target: str | None = None) -> str:
    return f"{mode}{'' if target is None else '-' + target}_{arm}_s{int(seed)}"


def check_mode(mode: str, target: str | None) -> tuple:
    if mode not in MODES or (mode == "independent") != (target is not None) or target not in (None, *FAMILIES):
        raise Wall2ThreeBodyError(f"mode {mode!r} / target body {target!r}: shared takes no target body, independent takes one")
    return FAMILIES if mode == "shared" else (target,)


@dataclass
class Checkpoint3Body:
    meta: dict
    actor: dict
    acfg: ActorConfig
    obs_stats: dict
    prep: CondPrep3Body
    graphs: dict
    parity_codes: dict
    path: str
    json_sha256: str


def save_checkpoint(out, tag: str, actor: dict, acfg: ActorConfig, obs_stats: dict, prep: CondPrep3Body, graphs: dict,
                    parity_codes: dict, meta: dict) -> Path:
    """``ckpt_<tag>.npz`` (parameters, per-body observation statistics) + ``.json`` (everything else). Write-once."""
    from flax.traverse_util import flatten_dict

    from .label_decoder import _jsonable, sha256_file
    from .schema import atomic_write_json

    js = Path(out) / f"ckpt_{tag}.json"
    npz = js.with_suffix(".npz")
    if js.exists() or npz.exists():
        raise FileExistsError(f"{js}: checkpoints are write-once")
    arrs = {f"actor/{k}": np.asarray(v, np.float32) for k, v in flatten_dict(actor, sep="/").items()}
    for f, s in obs_stats.items():
        arrs.update({f"obs/{f}/mean": s["mean"], f"obs/{f}/std": s["std"]})
    arrs.update({f"parity_codes/{s}": np.asarray(c, np.float64) for s, c in parity_codes.items()})
    np.savez(npz, **arrs)
    atomic_write_json(js, _jsonable(dict(
        meta, format=CKPT_FORMAT, version=VERSION, tag=tag, actor_config=asdict(acfg), cond_prep=prep.to_json(),
        graphs={f: g.to_json() for f, g in graphs.items()}, graph_identity={f: g.identity() for f, g in graphs.items()},
        obs_std_eps={f: s["std_eps"] for f, s in obs_stats.items()}, npz_sha256=sha256_file(npz))))
    return js


def load_checkpoint(path, require_parity: bool = True) -> Checkpoint3Body:
    from flax.traverse_util import unflatten_dict

    from .label_decoder import sha256_file
    from .schema import MorphologyGraph

    js = Path(path)
    meta = json.loads(js.read_text())
    if meta.get("format") != CKPT_FORMAT or sha256_file(js.with_suffix(".npz")) != meta["npz_sha256"]:
        raise Wall2ThreeBodyError(f"{js}: not a {CKPT_FORMAT} checkpoint, or its npz changed")
    if require_parity and not (meta.get("parity") or {}).get("ok"):
        raise Wall2ThreeBodyError(f"{js}: export parity not passed")
    a = np.load(js.with_suffix(".npz"))
    graphs = {f: MorphologyGraph.from_json(g) for f, g in meta["graphs"].items()}
    if {f: g.identity() for f, g in graphs.items()} != meta["graph_identity"] \
            or not all(np.isfinite(a[k]).all() for k in a.files):
        raise Wall2ThreeBodyError(f"{js}: graph identity mismatch or non-finite arrays")
    for f, g in graphs.items():
        bad = TB.graph_problems(g, TB.get_family_spec(f))
        if bad:
            raise Wall2ThreeBodyError(f"{js}: {bad}")
    sub = lambda pre: {k[len(pre):]: a[k] for k in a.files if k.startswith(pre)}  # noqa: E731
    return Checkpoint3Body(meta, unflatten_dict(sub("actor/"), sep="/"), ActorConfig(**meta["actor_config"]),
                           {f: {"mean": a[f"obs/{f}/mean"], "std": a[f"obs/{f}/std"], "std_eps": meta["obs_std_eps"][f]}
                            for f in graphs}, CondPrep3Body.from_json(meta["cond_prep"]), graphs, sub("parity_codes/"),
                           str(js), sha256_file(js))


def verify_checkpoint_parity(path, **kw) -> dict:
    ck = load_checkpoint(path, require_parity=False)
    return verify_3body_export_parity(ck.actor, ck.acfg, ck.graphs, ck.obs_stats, ck.prep, ck.parity_codes, **kw)


# ====================================================================== training run

def prepare_out(out, allow_overwrite: bool, names) -> Path:
    """A new (or empty) directory; with ``allow_overwrite`` only this run's own files are removed from an old one."""
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        if not allow_overwrite or not out.is_dir():
            raise FileExistsError(f"{out} exists; refusing to overwrite (choose a new directory or allow it explicitly)")
        for n in names:
            for p in out.glob(n):
                p.unlink()
    out.mkdir(parents=True, exist_ok=True)
    return out


def resume_name(tag: str) -> str:
    return f"resume_state_{tag}.pkl"


def resume_identity(release_sha256: str, mode: str, target: str | None, arm: str, seed: int, acfg: ActorConfig,
                    pcfg: PPOConfig3Body, prep: CondPrep3Body) -> dict:
    from .schema import stable_hash

    return {"release_sha256": release_sha256, "mode": mode, "target": target, "arm": arm, "seed": int(seed),
            "acfg": asdict(acfg), "pcfg": asdict(pcfg), "cond_prep_sha256": stable_hash(prep.to_json())}


def _pack(tree) -> dict:
    """{path: numpy array} of a pytree: the state file holds no Flax, Optax or MJX class."""
    import jax

    flat = jax.tree_util.tree_leaves_with_path(tree)
    out = {jax.tree_util.keystr(k): np.asarray(v) for k, v in flat}
    if len(out) != len(flat):
        raise Wall2ThreeBodyError("training state has two leaves with one path")
    return out


def _unpack(d: dict, like, what: str):
    """``d`` in the structure of ``like`` (arrays or shapes); any other path, shape or dtype is refused."""
    import jax
    import jax.numpy as jnp

    flat, tree = jax.tree_util.tree_flatten_with_path(like)
    want = {jax.tree_util.keystr(k): (tuple(v.shape), np.dtype(v.dtype)) for k, v in flat}
    got = {k: (v.shape, v.dtype) for k, v in d.items()}
    if got != want:
        odd = sorted(k for k in {*got, *want} if got.get(k) != want.get(k))
        raise Wall2ThreeBodyError(f"resume state: {what} does not fit this code ({len(odd)} leaves, e.g. {odd[:4]})")
    # a weakly typed scalar (``std_eps``) stays one, so a resumed run compiles the same program as an uninterrupted one
    as_like = lambda x, v: jnp.asarray(x.item() if x.ndim == 0 and getattr(v, "weak_type", False) else x)  # noqa: E731
    return jax.tree_util.tree_unflatten(tree, [as_like(d[jax.tree_util.keystr(k)], v) for k, v in flat])


def write_resume_state(path, state: dict) -> None:
    """Atomic: a kill during the write leaves the previous state in place."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(state, fh, protocol=pickle.HIGHEST_PROTOCOL)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def open_resume_state(out, tag: str, identity: dict, allow_overwrite: bool = False) -> dict:
    """The state in ``out`` of exactly this run. Refuses a missing state, any identity difference, and a finished checkpoint
    unless ``allow_overwrite`` (which then removes that checkpoint)."""
    out = Path(out)
    own = out / resume_name(tag)
    found = [own] if own.is_file() else sorted(out.glob(resume_name("*")))       # another run's state: names the difference
    if not found:
        raise Wall2ThreeBodyError(f"{out}: no {own.name}, nothing to resume (start again without resume)")
    with open(found[0], "rb") as fh:
        s = pickle.load(fh)                                                      # written by this script in this directory
    if s.get("format") != RESUME_FORMAT:
        raise Wall2ThreeBodyError(f"{found[0]}: not a {RESUME_FORMAT} file")
    bad = [f"{k}: {s['identity'].get(k)!r} != {identity.get(k)!r}" for k in sorted({*s["identity"], *identity})
           if s["identity"].get(k) != identity.get(k)]
    if bad:
        raise Wall2ThreeBodyError(f"{found[0]}: state of another run (saved != requested):\n  " + "\n  ".join(bad))
    js = out / f"ckpt_{tag}.json"
    if js.exists() and not allow_overwrite:
        raise FileExistsError(f"{js}: this run is finished; refusing to resume over it")
    for p in (js, js.with_suffix(".npz"), own.with_name(own.name + ".tmp")):     # also an npz whose json was never written
        p.unlink(missing_ok=True)
    return s


def survival_estimate(falls: float, transitions: int, dt: float, seconds: float = 8.0) -> float:
    """P(no fall in 8 s) of the exploring policy at its mean fall rate (a training diagnostic, not the evaluator's)."""
    return float((1.0 - min(falls / max(transitions, 1), 1.0)) ** (seconds / dt))


def run_training(learner: Learner, collectors: dict, n_iter: int, seed_key, log_path: Path, log=print,
                 save_state=None, checkpoint_every: int = 0, resume: dict | None = None) -> tuple:
    """(final learner state, last observations per target, budget). No evaluation and no selection. ``save_state(dict)`` gets
    the full training state every ``checkpoint_every`` iterations; ``resume`` is such a dict."""
    import jax

    from .schema import atomic_write_bytes

    k_init, k_env, k_run = jax.random.split(seed_key, 3)
    order, T = learner.order, learner.targets
    per_iter = {f: T[f].num_envs * learner.pcfg.unrolls_per_env * T[f].unroll_length for f in order}
    steps_per_iter = learner.pcfg.updates_per_batch * learner.pcfg.num_minibatches

    def check_budget(n, tot, opt_steps):
        want = {f: n * per_iter[f] for f in order}
        if tot != want or opt_steps != n * steps_per_iter:
            raise RuntimeError(f"budget mismatch: {tot} != {want} or {opt_steps} != {n * steps_per_iter} optimizer steps")

    if resume is None:
        st = learner.init(k_init)
        env = {f: collectors[f].reset(learner.body_key(k_env, f)) for f in order}
        start, opt_steps, wall0, t_compile, dev = 0, 0, 0.0, None, None
        tot, last_obs, history = {f: 0 for f in order}, {}, []
        secs = {"rollout": {f: 0.0 for f in order}, "learner": 0.0}              # without each session's compiling iteration
    else:
        s, fresh = resume, learner.init(k_init)
        like = jax.eval_shape(lambda: fresh)                                     # shapes; ``init`` itself cannot be traced
        if not np.array_equal(s["rng_key"], np.asarray(k_run)) or not 0 < s["iteration"] <= n_iter:
            raise Wall2ThreeBodyError("resume state: random key or iteration does not belong to this run")
        st = _state_class()(
            actor=_unpack(s["actor_params"], like.actor, "actor"),
            actor_opt=_unpack(s["actor_opt_state"], like.actor_opt, "actor optimizer"),
            critics={f: _unpack(s["critic_params"][f], like.critics[f], f"{f} critic") for f in order},
            critic_opts={f: _unpack(s["critic_opt_state"][f], like.critic_opts[f], f"{f} critic optimizer") for f in order},
            obs_stats={f: _unpack(s["obs_stats"][f], like.obs_stats[f], f"{f} observation statistics") for f in order})
        env = {f: _unpack(s["env_state"][f], jax.eval_shape(collectors[f].reset, learner.body_key(k_env, f)),
                          f"{f} environments") for f in order}
        start, opt_steps, wall0 = s["iteration"], int(np.asarray(st.actor_opt[0].count)), s["wall_s_accum"]
        tot, last_obs, history = dict(s["transitions"]), s["last_obs"], list(s["history"])
        secs = {"rollout": dict(s["seconds"]["rollout"]), "learner": s["seconds"]["learner"]}
        t_compile, dev = s["first_iteration_seconds"], s["epoch0_ratio_deviation"]
        check_budget(start, tot, opt_steps)
        if opt_steps != s["opt_steps"] or [r["iteration"] for r in history] != list(range(1, start + 1)):
            raise Wall2ThreeBodyError("resume state: counters and history disagree")
        atomic_write_bytes(log_path, "".join(json.dumps(r) + "\n" for r in history).encode())     # drops later lines
        log(f"[wall2-3body] resumed after iteration {start}/{n_iter}")
    t_start = time.perf_counter()
    for i in range(start, n_iter):
        kc, kl = jax.random.split(jax.random.fold_in(k_run, i))
        batches, cm, roll = {}, {}, {}
        for f in order:                                                          # all bodies act with st.actor
            t0 = time.perf_counter()
            env[f], batches[f], cm[f] = jax.block_until_ready(
                collectors[f].collect(st.actor, st.obs_stats[f], env[f], learner.body_key(kc, f)))
            roll[f] = time.perf_counter() - t0
        if i == start:                                                           # also after a resume: same check, new build
            d0 = epoch0_ratio_deviation(learner, st, batches)
            if not all(d[k] <= tol for d in d0.values() for k, tol in RATIO_STOP.items()):
                raise RuntimeError(f"importance ratios before the first update differ from 1: {d0}")
            dev = dev or d0
        t0 = time.perf_counter()
        st, lm = jax.block_until_ready(learner.learn(st, batches, kl))
        t_learn = time.perf_counter() - t0
        last_obs = {f: np.asarray(batches[f]["last_next_obs"][:64, :T[f].obs_dim]) for f in order}
        if i == start:
            t_compile = t_compile or time.perf_counter() - t_start
        else:
            secs["learner"] += t_learn
            for f in order:
                secs["rollout"][f] += roll[f]
        opt_steps = int(np.asarray(st.actor_opt[0].count))
        rec = {"iteration": i + 1, "optimizer_steps": opt_steps, "wall_seconds": wall0 + time.perf_counter() - t_start,
               "learner_seconds": t_learn, "bodies": {}}
        for f in order:
            m, l = jax.tree.map(np.asarray, cm[f]), {k: float(v) for k, v in lm[f].items()}
            n = int(m["transitions"])
            tot[f] += n
            rec["bodies"][f] = dict(
                l, transitions=tot[f], simulated_seconds=tot[f] * T[f].control_dt, rollout_seconds=roll[f],
                reward_per_step=float(m["reward_per_step"]), falls=int(m["falls"]),
                episodes_ended=int(m["episodes_ended"]),
                survival_8s=survival_estimate(float(m["falls"]), n, T[f].control_dt),
                reward_per_step_by_source=dict(zip(FAMILIES, m["reward_per_step_by_source"].round(5).tolist())))
            if not np.isfinite(l["total_loss"]):
                raise RuntimeError(f"{f}: non-finite PPO loss at iteration {i + 1}")
        with open(log_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        history.append(rec)
        if save_state and checkpoint_every and (i + 1) % checkpoint_every == 0:
            save_state({
                "iteration": i + 1, "opt_steps": opt_steps, "transitions": dict(tot),
                "simulated_seconds": {f: tot[f] * T[f].control_dt for f in order},
                "wall_s_accum": wall0 + time.perf_counter() - t_start, "seconds": secs, "history": history,
                "first_iteration_seconds": t_compile, "epoch0_ratio_deviation": dev, "last_obs": last_obs,
                "actor_params": _pack(st.actor), "actor_opt_state": _pack(st.actor_opt),
                "critic_params": {f: _pack(st.critics[f]) for f in order},
                "critic_opt_state": {f: _pack(st.critic_opts[f]) for f in order},
                "obs_stats": {f: _pack(st.obs_stats[f]) for f in order}, "env_state": {f: _pack(env[f]) for f in order},
                "rng_key": np.asarray(k_run)})
        if i == start or (i + 1) % max(1, n_iter // 20) == 0 or i + 1 == n_iter:
            log(f"[wall2-3body] {i + 1}/{n_iter} " + " | ".join(
                f"{f} r/step {b['reward_per_step']:.3f} surv8 {b['survival_8s']:.2f} kl {b['kl']:.4f} clip "
                f"{b['clip_fraction']:.2f} ratio0 {b['epoch0_step0_ratio_dev']:.1e}" for f, b in rec["bodies"].items()))
    check_budget(n_iter, tot, opt_steps)
    return st, last_obs, {
        "iterations": n_iter, "optimizer_steps": opt_steps, "transitions": tot, "transitions_all": sum(tot.values()),
        "simulated_seconds": {f: tot[f] * T[f].control_dt for f in order}, "epoch0_ratio_deviation": dev,
        "first_iteration_seconds_incl_compile": t_compile, "rollout_seconds": secs["rollout"],
        "learner_seconds": secs["learner"], "wall_seconds": wall0 + time.perf_counter() - t_start}


SMOKE = dict(timesteps=1, env_mult=1, unrolls_per_env=2, num_minibatches=2, updates_per_batch=1, episode_length=50)


def train(release_dir, release_sha256: str, out, *, mode: str, arm: str, seed: int = 0, target: str | None = None,
          acfg: ActorConfig = ActorConfig(), pcfg: PPOConfig3Body | None = None, cond_clip: float = 5.0,
          smoke: bool = False, dry_run: bool = False, allow_overwrite: bool = False, argv=None, log=print,
          checkpoint_every: int = CHECKPOINT_EVERY, resume: bool = False, allow_pilot_release: bool = False) -> dict:
    """One (mode, arm, seed) checkpoint: plan -> environments -> PPO -> checkpoint with the parity report."""
    import jax

    from . import wall1_v7_3body as E
    from .label_decoder import _git_rev, _jsonable
    from .schema import atomic_write_json

    targets = check_mode(mode, target)
    if checkpoint_every < 0:
        raise Wall2ThreeBodyError("checkpoint_every >= 0 (0 = no resume states)")
    man = load_wall1_release(release_dir, release_sha256)
    adm = admission_summary(man, release_dir)
    if adm["hc_cohort"] != "scale" and not (smoke or allow_pilot_release):
        raise Wall2ThreeBodyError(f"{release_dir}: HalfCheetah cohort {adm['hc_cohort']!r}, not 'scale'; a production run needs "
                                  "the scale release (allow_pilot_release / --allow-pilot-release accepts this one)")
    table = E.load_latent_table(Path(release_dir) / E.LATENTS_FIT, man["encoder_sha256"])
    plan = build_plan(table, man["fit_profiles"], arm, targets, release_record(man, release_dir), clip=cond_clip)
    acfg = replace(acfg, d_cond=plan.prep.dim)
    pcfg = pcfg or PPOConfig3Body(timesteps=BUDGETS[man["mode"]])
    if smoke:
        pcfg = replace(pcfg, **SMOKE)
    S = len(plan.streams)
    tp = {f: TargetPPO.make(f, S, pcfg) for f in targets}
    tag, n_iter = run_tag(mode, arm, seed, target), pcfg.iterations(S)
    # the same seed for every arm, mode and target: paired runs start from the same actor and draw the same randomness
    ppo_seed = _seed(SALT, "ppo", int(seed))
    rec = {"kind": "wall2_rl_3body_plan", "version": VERSION, "tag": tag, "mode": mode, "arm": arm, "seed": int(seed),
           "targets": list(targets), "ppo_seed": ppo_seed, "plan": plan.record(), "actor_config": asdict(acfg),
           "ppo_config": asdict(pcfg), "target_ppo": {f: asdict(t) for f, t in tp.items()}, "iterations": n_iter,
           "smoke": bool(smoke), "admission_summary": adm, "allow_pilot_release": bool(allow_pilot_release),
           "checkpoint_every": 0 if smoke else int(checkpoint_every), "halfcheetah_b00_role": TB.HC_ROLE_NOTE, "argv": list(argv or []),
           "git_rev": _git_rev(), "jax_default_matmul_precision": str(jax.config.jax_default_matmul_precision)}
    if dry_run:
        return rec
    identity, state = resume_identity(man["release_sha256"], mode, target, arm, seed, acfg, pcfg, plan.prep), None
    if resume:
        out, state = Path(out), open_resume_state(out, tag, identity, allow_overwrite)
    else:
        out = prepare_out(out, allow_overwrite, (PLAN_NAME, LOG_NAME, "ckpt_*.json", "ckpt_*.npz", resume_name("*"),
                                                 resume_name("*") + ".tmp"))
    if state is None or not (out / PLAN_NAME).is_file():
        atomic_write_json(out / PLAN_NAME, _jsonable(rec))                       # a resumed run keeps the first plan.json
    resumes = [*state["resumes"], {"iteration": state["iteration"], "git_rev": state["git_rev"]}] if state else []
    if state and state["git_rev"] != rec["git_rev"]:
        log(f"[wall2-3body] WARNING: the resume state was written at {state['git_rev']}, this is {rec['git_rev']}")
    log(f"[wall2-3body] ADMISSION {json.dumps(adm)}" + ("" if adm["hc_cohort"] == "scale" else "  *** NOT A SCALE RELEASE ***"))
    log(f"[wall2-3body] {tag}: {S} streams x {pcfg.env_mult} envs per target, {n_iter} iterations, transitions "
        + ", ".join(f"{f} {n_iter * t.num_envs * pcfg.unrolls_per_env * t.unroll_length:,}" for f, t in tp.items()))
    envs = {f: TB.make_env_3body(f) for f in targets}
    for f, e in envs.items():
        if "private_speed" in e._prog_j or "private_height" in e._prog_j:
            raise Wall2ThreeBodyError(f"{f}: the environment's default program carries a private table")
        for k in range(0, S, max(1, S // 4)) if arm == "label_oracle" else ():
            prog = V3.matched_program(e.caps, plan.streams[k][1])
            if not (np.array_equal(plan.tables[f]["speed"][k], np.asarray(prog.private_speed, np.float32))
                    and np.array_equal(plan.tables[f]["height"][k], np.asarray(prog.private_height, np.float32))):
                raise Wall2ThreeBodyError(f"{f}: oracle table of stream {k} != matched_program's private tables")
    graphs = {f: e.graph for f, e in envs.items()}
    ident = check_graph_port_identifiability(graphs, acfg.num_mp_steps, acfg)
    learner = Learner(tp, graphs, acfg, pcfg)
    coll = {f: Collector(learner, f, envs[f], plan.tables[f], plan.U) for f in targets}
    st, obs, budget = run_training(learner, coll, n_iter, jax.random.PRNGKey(ppo_seed), out / LOG_NAME, log,
                                   lambda s: write_resume_state(out / resume_name(tag), dict(
                                       s, format=RESUME_FORMAT, identity=identity, resumes=resumes, git_rev=rec["git_rev"])),
                                   rec["checkpoint_every"], state)
    actor = _cast(st.actor, np.float32)
    stats = {f: obs_stats_numpy(st.obs_stats[f]) for f in targets}
    codes = {s: np.stack([plan.codes[k] for k in plan.streams if k[0] == s][:2]) for s in FAMILIES}
    parity = verify_3body_export_parity(actor, acfg, graphs, stats, plan.prep, codes, obs)
    js = save_checkpoint(out, tag, actor, acfg, stats, plan.prep, graphs, codes,
                         dict(rec, kind="wall2_rl_3body_checkpoint", budget=budget, parity=parity, identifiability=ident,
                              resumed_from_iteration=resumes[-1]["iteration"] if resumes else None, resumes=resumes,
                              selection="none (final parameters after the fixed budget)",
                              jax_backend=jax.default_backend()))
    log(f"[wall2-3body] {js}: parity float64 {parity['max_abs_diff_float64']:.1e} -> {'ok' if parity['ok'] else 'FAIL'}")
    if not parity["ok"]:
        raise RuntimeError(f"export parity failed (checkpoint kept, evaluation refuses it): {parity['bodies']}")
    return json.loads(js.read_text())


# ====================================================================== 9-direction evaluation

def derange_within_source_root(profiles, source: str, root: int, perm_seed: int) -> dict[int, int]:
    """{profile: profile whose code replaces it}: one random cycle over the held profiles of one (source body, root), so
    no profile keeps its own code. A function of these arguments only: every model is shuffled identically."""
    ps = sorted({int(p) for p in profiles})
    if len(ps) < 2:
        raise Wall2ThreeBodyError("a derangement needs at least 2 profiles")
    o = np.random.default_rng(_seed(SALT, "derange", source, int(root), int(perm_seed))).permutation(len(ps))
    return {ps[a]: ps[b] for a, b in zip(o, np.roll(o, -1))}


def cell_name(src: str, tgt: str) -> str:
    return f"{src}->{tgt}"


def make_body_sim(family: str, lcfg, check_profiles=()):
    from . import label_decoder as LD

    with HC.registered():
        return LD.BodySim(family, lcfg, TB.build_graph_3body(family), check_profiles)


def _simulate(sim, art) -> tuple:
    with HC.registered():
        tr = sim.run(art)
        return tr, sim.response(tr)


_POOL_SIMS: dict = {}


def _pool_run(job):
    family, lcfg, art = job
    if (family, lcfg) not in _POOL_SIMS:
        _POOL_SIMS[family, lcfg] = make_body_sim(family, lcfg)
    return _simulate(_POOL_SIMS[family, lcfg], art)


def group_checkpoints(cks: list, release_sha256: str, eval_profiles) -> tuple[dict, dict]:
    """({(model, seed, target, arm): checkpoint}, {model: replicate seeds}). Every model has every arm of every target and
    replicate, all trained from this release on the same streams with the same per-target budget, none on an
    evaluation profile."""
    by, bad, same = {}, [], {}
    for ck in cks:
        m = ck.meta
        if m["plan"]["release"].get("release_sha256") != release_sha256:
            bad.append(f"{ck.path}: trained from another Wall #1 release")
        if set(m["plan"]["fit_profiles"]) & set(eval_profiles):
            bad.append(f"{ck.path}: trained on evaluation profiles")
        for f in m["targets"]:
            k = (m["mode"], int(m["seed"]), f, m["arm"])
            if k in by:
                bad.append(f"{ck.path}: second checkpoint for {k}")
            by[k] = ck
            facts = [("budget of " + f, m["budget"]["transitions"][f]), ("optimizer steps", m["budget"]["optimizer_steps"]),
                     ("streams", m["plan"]["streams_sha256"]), (f"tables of {f} ({m['arm'] == 'label_oracle'})",
                                                               m["plan"]["tables_sha256"][f]),
                     ("architecture " + str(m["arm"] == "label_oracle"), json.dumps(m["actor_config"], sort_keys=True))]
            for name, v in facts:
                if same.setdefault(name, v) != v:
                    bad.append(f"{ck.path}: {name} differs between checkpoints")
    reps = {mode: sorted({k[1] for k in by if k[0] == mode}) for mode in MODES if any(k[0] == mode for k in by)}
    bad += [f"missing checkpoint {k}" for mode, ss in reps.items() for s in ss for f in FAMILIES for a in ARMS
            if (k := (mode, s, f, a)) not in by]
    if len({tuple(v) for v in reps.values()}) > 1:
        bad.append(f"models have different replicates {reps}")
    if bad or not by:
        raise Wall2ThreeBodyError("checkpoints refused:\n  " + "\n  ".join(bad or ["none given"]))
    return by, reps


def export_controllers(by: dict, latents: dict, profiles, out: Path, man: dict | None = None) -> dict:
    """{(model, seed, target, arm, source, profile, root): {"art", "path", "sha256"}}; source / root (and the profile of
    ``mean_target``) are None where the arm does not use them. No simulation."""
    from .label_decoder import sha256_file

    gen = out / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    ctrl = {}
    for (model, s, f, arm), ck in sorted(by.items()):
        T = body_templates(ck.actor, ck.acfg, ck.graphs[f])
        if arm == "z_transfer":
            jobs = {(src, p, r): latents[src, p, r] for src in FAMILIES for p in profiles for r in ROOTS}
        elif arm == "label_oracle":
            jobs = {(None, p, None): intended_label(p, man) for p in profiles}
        else:
            jobs = {(None, None, None): np.zeros(ck.prep.dim)}
        for k, c in jobs.items():
            art = fold_graph_actor_to_policy_artifact(ck.actor, ck.graphs[f], ck.obs_stats[f], ck.prep, c, ck.acfg,
                                                      {"ckpt": ck.json_sha256, "arm": arm, "model": model}, T)
            p = art.save(gen / f"{model}_s{s}_{f}_{arm}__{'_'.join(map(str, k))}.pt")
            ctrl[(model, s, f, arm, *k)] = {"art": art, "path": str(p), "sha256": sha256_file(p)}
    return ctrl


METRICS = ("corr_imputed", "survival", "rmse_speed", "rmse_height")


def score_controllers(ctrl: dict, results: dict, sims: dict, profiles, man: dict | None = None) -> dict:
    """{controller key: {metric: (profiles,) array against every held profile's INTENDED response on that target}}."""
    from . import label_decoder as LD

    with HC.registered():
        want = {f: [sims[f].intended(p, man) for p in profiles] for f in {k[2] for k in ctrl}}
        out = {}
        for k in ctrl:
            tr, got = results[k]
            sc = [LD.score(tr, got, w, sims[k[2]].g) for w in want[k[2]]]
            out[k] = {m: np.array([x[m] for x in sc], np.float64) for m in METRICS}
    return out


def profile_columns(scores: dict, reps: dict, profiles, perm_seeds=PERM_SEEDS) -> dict:
    """{"model|cell|metric|quantity": {profile: value}}: means over both source roots, the replicates and (``z_shuffled``) the
    fixed permutations; then cell groups, and shared - independent when both models are present."""
    ps = sorted({int(p) for p in profiles})
    at = {p: i for i, p in enumerate(ps)}
    perms = {(s, r, q): derange_within_source_root(ps, s, r, q) for s in FAMILIES for r in ROOTS for q in perm_seeds}
    col: dict = {}
    for model, seeds in reps.items():
        for src, tgt in CELLS:
            for m in METRICS:
                v = {}
                for p in ps:
                    i = at[p]
                    z = lambda q, r, s: scores[model, s, tgt, "z_transfer", src, q, r][m]  # noqa: E731
                    sr = [(s, r) for s in seeds for r in ROOTS]
                    own = [z(p, r, s) for s, r in sr]
                    v.setdefault("z_true", {})[p] = np.mean([x[i] for x in own])
                    v.setdefault("z_shuffled", {})[p] = np.mean(
                        [z(perms[src, r, q][p], r, s)[i] for s, r in sr for q in perm_seeds])
                    v.setdefault("mean_target", {})[p] = np.mean(
                        [scores[model, s, tgt, "mean_target", None, None, None][m][i] for s in seeds])
                    v.setdefault("label_oracle", {})[p] = np.mean(
                        [scores[model, s, tgt, "label_oracle", None, p, None][m][i] for s in seeds])
                    if m == "corr_imputed":
                        v.setdefault("z_true_margin", {})[p] = np.mean([x[i] - np.delete(x, i).mean() for x in own])
                for a, b in (("z_true", "z_shuffled"), ("z_true", "mean_target"), ("label_oracle", "mean_target")):
                    v[f"{a}-{b}"] = {p: v[a][p] - v[b][p] for p in ps}
                for q, x in v.items():
                    col[f"{model}|{cell_name(src, tgt)}|{m}|{q}"] = {p: float(y) for p, y in x.items()}
        for name, cells in CELL_GROUPS.items():
            for k in [k for k in col if k.startswith(f"{model}|{cell_name(*cells[0])}|")]:
                rest = k.split("|", 2)[2]
                col[f"{model}|{name}|{rest}"] = {
                    p: float(np.mean([col[f"{model}|{cell_name(*c)}|{rest}"][p] for c in cells])) for p in ps}
    if set(reps) == set(MODES):
        for k in [k for k in col if k.startswith("shared|")]:
            rest = k.split("|", 1)[1]
            col[f"shared-independent|{rest}"] = {p: col[k][p] - col[f"independent|{rest}"][p] for p in ps}
    return col


def evaluate_9dir(ckpt_paths: list, release_dir, release_sha256: str, out, *, n_resets: int = 8, boot_draws: int = 10_000,
                  workers: int = 1, perm_seeds=PERM_SEEDS, allow_overwrite: bool = False, sim_factory=None,
                  man: dict | None = None, argv=None, log=print) -> dict:
    """Export and hash every controller, then simulate, score against the intended profiles and bootstrap."""
    from . import label_decoder as LD
    from . import wall1_v7_3body as E
    from .schema import atomic_write_json

    m = load_wall1_release(release_dir, release_sha256)
    profiles = sorted(int(p) for p in m["eval_profiles"])
    table = E.load_latent_table(Path(release_dir) / E.LATENTS_EVAL, m["encoder_sha256"])
    if set(table["latents"]) != set(TB.keys_3body(profiles)):
        raise Wall2ThreeBodyError("evaluation latents are not exactly the held (source body, profile, root) triplets")
    cks = [load_checkpoint(p) for p in ckpt_paths]
    by, reps = group_checkpoints(cks, m["release_sha256"], profiles)
    out = prepare_out(out, allow_overwrite, (PROVENANCE_NAME, EVAL_NAME, SUMMARY_NAME, "generated/*.pt"))
    ctrl = export_controllers(by, table["latents"], profiles, out, man)
    smoke = any(ck.meta["smoke"] for ck in cks)
    base = {"version": VERSION, "release": release_record(m, release_dir), "profiles": profiles, "replicates": reps,
            "primary_cells": [cell_name(*c) for c in PRIMARY_CELLS], "cells": [cell_name(*c) for c in CELLS],
            "perm_seeds": list(perm_seeds), "n_resets": int(n_resets), "smoke": smoke,
            "checkpoints": {ck.meta["tag"]: {"path": ck.path, "json_sha256": ck.json_sha256} for ck in cks},
            "halfcheetah_b00_role": TB.HC_ROLE_NOTE, "argv": list(argv or []), "git_rev": LD._git_rev()}
    atomic_write_json(out / PROVENANCE_NAME, LD._jsonable(dict(
        base, derangements={f"{s}/r{r}/seed{q}": derange_within_source_root(profiles, s, r, q)
                            for s in FAMILIES for r in ROOTS for q in perm_seeds},
        controllers={c["path"]: c["sha256"] for c in ctrl.values()})))
    log(f"[wall2-3body] {len(ctrl)} standalone controllers exported and hashed -> {out / PROVENANCE_NAME}")
    lcfg = LD.LoopConfig(n_resets=int(n_resets), salt=SALT)
    sims = {f: (sim_factory or functools.partial(make_body_sim, check_profiles=profiles[:2]))(f, lcfg) for f in FAMILIES}
    keys = list(ctrl)
    if workers > 1 and sim_factory is None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            res = list(ex.map(_pool_run, [(k[2], lcfg, ctrl[k]["art"]) for k in keys], chunksize=4))
    else:
        res = [_simulate(sims[k[2]], ctrl[k]["art"]) for k in keys]
    scores = score_controllers(ctrl, dict(zip(keys, res)), sims, profiles, man)
    col = profile_columns(scores, reps, profiles, perm_seeds)
    boot = E.joint_bootstrap(col, profiles, boot_draws, _seed(SALT, "bootstrap"))
    rep = dict(base, kind="wall2_rl_3body_eval", boot_draws=int(boot_draws), bootstrap=boot, per_profile=col,
               rule="primary endpoint: corr_imputed z_true - z_shuffled in each of the 4 HalfCheetah cross-body cells; every "
                    "cell is reported on its own; 95% CI from one whole-profile resample per draw shared by all columns")
    rep = LD._jsonable(rep)
    atomic_write_json(out / EVAL_NAME, rep)
    (out / SUMMARY_NAME).write_text(summary_text(rep))
    log(summary_text(rep))
    return rep


def summary_text(rep: dict) -> str:
    def f(name):
        b = rep["bootstrap"].get(name) or {}
        if b.get("mean") is None:
            return f"{'n/a':>22s}"
        ci = b["ci95"] or [float("nan")] * 2
        return f"{b['mean']:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]"

    L = [f"Wall #2 3-body, {len(rep['profiles'])} held profiles, replicates {rep['replicates']}, encoder "
         f"{rep['release']['encoder_sha256'][:12]}" + (" | SMOKE: plumbing check only" if rep["smoke"] else "")
         + (" | DIAGNOSTIC Wall #1 release" if rep["release"].get("diagnostic") else ""),
         "corr with the intended profile (dead = 0), mean [95% CI]; * = pre-registered primary cell"]
    cells = rep["cells"] + list(CELL_GROUPS)
    for model in [*rep["replicates"], *(["shared-independent"] if len(rep["replicates"]) == 2 else [])]:
        L += ["", f"== {model}", f"{'cell':25s} {'z_true':>22s} {'z_true-z_shuffled':>22s} {'z_true-mean_target':>22s} "
              f"{'label_oracle':>22s} {'survival z_true':>22s}"]
        for c in cells:
            col = [f(f"{model}|{c}|corr_imputed|{q}") for q in ("z_true", "z_true-z_shuffled", "z_true-mean_target",
                                                                "label_oracle")]
            L.append(f"{c + ('*' if c in rep['primary_cells'] else ''):25s} "
                     + " ".join([*col, f(f"{model}|{c}|survival|z_true")]))
    return "\n".join(L) + "\n"


__all__ = ["ARMS", "ActorConfig", "CELLS", "Checkpoint3Body", "Collector", "CondPrep3Body", "Learner", "MODES",
           "PPOConfig3Body", "PRIMARY_CELLS", "Plan3Body", "TargetPPO", "Wall2ThreeBodyError", "achieved_tables",
           "actor_logits", "body_templates", "build_plan", "check_graph_port_identifiability", "depth_report",
           "derange_within_source_root", "epoch0_ratio_deviation", "evaluate_9dir", "fold_graph_actor_to_policy_artifact",
           "fold_templates", "graph_arrays", "init_actor", "intended_label", "intended_tables", "load_checkpoint",
           "make_actor", "save_checkpoint", "stream_plan_3body", "train", "verify_3body_export_parity",
           "verify_checkpoint_parity"]
