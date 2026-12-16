"""general_fae v3: a return-trained decoder on the frozen semantic latent of a general_fae v2 checkpoint.

    z_sem  = E(theta_A, G_A)        the encoder of the v2 checkpoint, frozen
    theta' = D(z_sem, G_B)          one plain tanh MLP per (z_sem, body), trained for RETURN on body B in the source's regime

v2 trains D on action error, whose optimum is E[action | z]: for several incompatible gaits that mean is no gait. Here D is
free to settle on any gait of the target body that earns the source regime's reward.

What D gets in place of z_res (``prior_mode``)
--------------------------------------------
``graph_prior``: u = [ z_sem | z_res_prior(G_B) ], D's own graph-generated prior, exactly v2's cross-body actor. Rollouts, PPO replay and the
export all compute it from the current templates T = D(G_B), so the actor loss also trains z_res_prior. Nothing is per body: the exported
checkpoint keeps v2's latent dimensions and v2's encoder byte for byte (every z, and Test C, is v2's), ``use_z_res_prior_only`` makes
``general_fae`` decode Tests A and B alike, and with ``target_norm_mode`` xml_physics it decodes onto bodies that nothing was trained on.

``switch`` (default, so that runs of 28c4ce8 resume): the three constant coordinates of the next section. They belong to the three training
bodies, so such a checkpoint cannot decode onto any other.

Latent layout of ``switch``: why D can ignore z_res exactly
-----------------------------------------------------------
With q = u * gate(G_B), D is ``general_fae.GeneralGraphDecoder``: every latent coordinate r enters only through q_r times row r of
B1, C2, Bm2, C3, Bm3. Zero rows make D independent of that coordinate. But replacing z_res by the constant z_res_prior(G_B) leaves
a term sum_r q_r(B) row_r that DIFFERS between bodies, while the biases b1, b2 and the core W2 are shared: it cannot be folded into
them. So the latent gets three constant coordinates, which E emits as 1:

    u = [ z_sem | 1 1 1 | z_res ]        sem_dim = v2's + 3, res_dim = v2's

Their gates are set to 1.5 on "their" body and 0.5 on the others (an exact solve in the pooled graph token), which makes
(q_1, q_2, q_3)(B) an invertible 3 x 3 matrix P. Rows M @ rows_res with P M = Q, Q[B, r] = z_res_prior(B)_r gate_r(B), then
reproduce v2's prior term on each body. ``to_v3`` does this once; the z_res rows are zero afterwards and stay zero, because their
input is zero and so are their gradients. The three rows train like all others: a per-body bias.

Files: ``ckpt.json`` + ``.npz`` in the format of ``general_fae``, read by its ``eval`` as they are. With ``switch`` the exported
encoder is v2's with another last layer: z_sem is multiplied by ``SEM_SCALE`` = 2^10 (and D's z_sem rows divided by it, exactly), so that the three
ones do not move the cosines of Test C; z_res is 0, and so is ``z_res_prior``. Tests A and B therefore decode the same function of z_sem.

Training
--------
Population: exactly the checkpoint's own training actors, each of which must be on the allowlist of ``general_fae.TRAIN_RULES``.
Their z_sem are computed once, without dropout. ``latent_scatter``: per dimension, the pooled standard deviation between the seeds
of one (body, regime). Every iteration each environment's z_sem gets ``latent_noise_scale`` * scatter * N(0, I), constant within the
iteration.

Every body has ``num_envs`` MJX environments. An environment keeps one training regime for the whole run (physics, pushes and
reward of ``general_zoo_env``); what rotates over iterations is WHICH policy of that regime supplies z_sem: the source bodies take
strict turns, the seeds within a body too. Nothing is recompiled. Actions are tanh(u + exp(log_std) eps), log_std one vector per
body; it exists in the training state only. Observations are standardized with the v2 checkpoint's fixed (mu_B, sigma_B), pooled or
xml_physics as its ``target_norm_mode`` says; v3 has no option for it.

The actor reads (standardized observation, noisy z_sem) and G_B. The critic of each body reads these plus the regime's normalized
7-vector and a one-hot of the 6 objectives. One iteration: all bodies collect with the same actor; then for every minibatch the three
actor gradients, taken at the same parameters, are averaged with weight 1/3 for ONE Adam step, and each body's critic and log_std take
their own, each with its own optimizer state. gamma / unroll / reward scaling are those that trained the zoo (Walker 0.997 / 40 / 0.1,
others 0.97 / 10 / 1.0), so Walker contributes four times the transitions per iteration.

Stabilizers of a warm start, whose critics start from nothing:
  max_grad_norm        clips the global norm of every gradient (actor, each critic, each log_std on its own) before Adam; 0: off. Adam
                       divides by the gradient's own scale, so this limits what an outlier does to its moments, not the size of a first step
  actor_lr             Adam's rate for the actor and the log_stds; None: learning_rate, which is the critics'
  critic_warmup_iters  the first iterations train the critics only
  target_kl            once the mean KL to the collecting policy within an epoch exceeds it on any body, the remaining epochs of that
                       iteration train the critics only; 0: off. The first epoch always runs in full
"Critics only" leaves the actor, the log_stds and their optimizer states bit-identical.

``wta_bc_weight`` > 0 adds an action error to the closest training teacher of the target body in that regime (closest per
unroll), decaying linearly to 0 over the first ``wta_bc_decay_frac`` of the run.

What E reads (``source_input_mode``) and the friction rule (``exclude_family_friction_below``) are those of the v2 checkpoint's
configuration; v3 has no option for either. With "walker:0.70" no loaded training actor may be a Walker of friction < 0.70, and no Walker
environment gets such a regime: its environments are spread over the allowed ones. Ant and HalfCheetah keep all regimes. Both are
checked when a run is built, and the simulator's regime factory refuses such a Walker by itself.

Randomness is a function of (seed, iteration, body), so ``resume`` repeats an uninterrupted run up to the backend's determinism.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen
from flax.traverse_util import flatten_dict

from . import general_encoder_screen as S
from . import general_fae as F
from . import general_zoo_env as E
from . import general_zoo_train as T
from . import general_zoo_v2 as V
from . import wall2_rl_3body as W
from .schema import atomic_write_bytes

RESUME_FORMAT = "policy-codec/general-fae-v3-rl-resume-v2"
BODIES = E.BODIES
N_SWITCH = len(BODIES)
SEM_SCALE = 1024.0                       # a power of two: exact in every float format
LATENT_ROWS = ("B1", "C2", "Bm2", "C3")  # decoder parameters with one row per latent coordinate; "phi_act_Bm3" has one column
LOG_STD_RANGE = (-4.0, 1.0)
PRIV_DIM = len(V.AXES) + len(V.OBJECTIVES)
WARM_START_TOL = 1e-3                    # relative, on logits: float32 storage of the converted parameters; float32 arithmetic
GRAPH_PRIOR_TOL = 1e-5                   # relative, on logits, float64: the actor before any update against v2's exported cross-body actor
INITS = ("v2", "random")
PRIOR_MODES = ("switch", "graph_prior")


class V3Error(F.FAEError):
    """Fail-closed refusal."""


@dataclass(frozen=True)
class V3Config:
    seed: int = 0
    iterations: int = 750                # 256 envs x 16 unrolls: 31M transitions on Ant and HalfCheetah, 123M on Walker
    num_envs: int = 256                  # per body
    unrolls_per_env: int = 16
    num_minibatches: int = 16
    updates_per_batch: int = 4
    learning_rate: float = 3e-4          # of the critics, and of the rest unless actor_lr is given
    actor_lr: float | None = None        # of the actor and the log_stds
    max_grad_norm: float = 0.5           # 0: no clipping
    critic_warmup_iters: int = 0
    target_kl: float = 0.0               # 0: no early stopping
    entropy_cost: float = 1e-2
    gae_lambda: float = 0.95
    clipping_epsilon: float = 0.3
    latent_noise_scale: float = 1.0
    init_log_std: float = -1.0
    init: str = "v2"                     # decoder: the v2 checkpoint's, or random of the same architecture
    wta_bc_weight: float = 0.0
    wta_bc_decay_frac: float = 0.25
    prior_mode: str = "switch"           # what D gets in place of z_res (module docstring)

    def __post_init__(self):
        ok = (min(self.iterations, self.num_envs, self.unrolls_per_env, self.num_minibatches, self.updates_per_batch) >= 1
              and self.num_envs * self.unrolls_per_env % self.num_minibatches == 0 and self.init in INITS
              and all(x >= 0 for x in (self.latent_noise_scale, self.wta_bc_weight, self.entropy_cost, self.max_grad_norm, self.critic_warmup_iters, self.target_kl))
              and self.learning_rate > 0 and (self.actor_lr is None or self.actor_lr > 0) and 0 < self.wta_bc_decay_frac <= 1
              and LOG_STD_RANGE[0] <= self.init_log_std <= LOG_STD_RANGE[1])
        if self.prior_mode not in PRIOR_MODES:
            raise V3Error(f"prior_mode {self.prior_mode!r} not in {PRIOR_MODES}")
        if not ok:
            raise V3Error(f"invalid configuration {self} (num_envs x unrolls_per_env must split into num_minibatches)")

    def bc_coef(self, iteration: int) -> float:
        return self.wta_bc_weight * max(0.0, 1.0 - iteration / (self.wta_bc_decay_frac * self.iterations))


SMOKE = dict(iterations=2, unrolls_per_env=2, num_minibatches=2, updates_per_batch=1)


def body_ppo(family: str) -> dict:
    """gamma, unroll length and reward scaling that trained this body's specialists."""
    p = T._BODY_PPO[family]
    return {"gamma": p["discounting"], "unroll": p["unroll_length"], "reward_scaling": p["reward_scaling"]}


# ====================================================================== frozen encoder and training population

def load_frozen(path: Path, smoke: bool = False) -> F.Checkpoint:
    ck = F.Checkpoint(path)
    if ck.cfg.mode != "fae" or "v3" in ck.rec or set(ck.bodies) != set(BODIES):
        raise V3Error(f"{path}: needs a general_fae checkpoint in mode fae that was trained on {BODIES}, not a v3 one")
    if ck.rec["smoke"] and not smoke:
        raise V3Error(f"{path}: a smoke checkpoint; only --smoke may use it")
    return ck


def load_training_population(ck: F.Checkpoint, zoo_root: Path, v2_zoo_root: Path | None = None, log=print) -> F.TrainZoo:
    """The checkpoint's own training actors. The zoo loader only yields allowlisted rows (v1 ``train_fit``, v2 ``v2_train``) and opens
    nothing else, so a training id that it does not know is a held-out or missing actor: refused."""
    prov = ck.rec["provenance"]
    if "v2" in prov and v2_zoo_root is None:
        raise V3Error("the checkpoint was trained on general_zoo_v2 actors too: --v2-zoo-root is required")
    v2 = {"v2_root": v2_zoo_root, "v2_arm": prov["v2"]["arm"]} if "v2" in prov else {}
    zoo = F.load_train_zoo(zoo_root, True, bool(prov.get("unqualified_included")), log, **v2)
    for what, a, b in (("v1", prov, zoo.provenance), ("v2", prov.get("v2", {}), zoo.provenance.get("v2", {}))):
        if a.get("plan_sha256") != b.get("plan_sha256"):
            raise V3Error(f"the checkpoint was trained on another {what} plan than the one of this root")
    known = {p["actor_id"] for p in zoo.policies}
    foreign = sorted(ck.train_ids - known)
    if foreign:
        raise V3Error(f"{len(foreign)} training actors of the checkpoint are not complete actors of the training allowlist: {foreign[:5]}")
    extra = known - ck.train_ids
    if extra:
        log(f"{len(extra)} training actors that the checkpoint never saw are left out, e.g. {sorted(extra)[:3]}")
    left_out = {k: prov[k] for k in ("excluded_low_friction",) if k in prov}
    return check_population(ck, F.TrainZoo([p for p in zoo.policies if p["actor_id"] in ck.train_ids], {**zoo.provenance, **left_out}))


def check_population(ck: F.Checkpoint, zoo: F.TrainZoo) -> F.TrainZoo:
    """The allowlist, and the friction rule that the checkpoint says it was trained with."""
    text = ck.cfg.exclude_family_friction_below
    rule = F.parse_friction_rule(text)
    bad = [p["actor_id"] for p in zoo.policies if F.friction_excluded(p["family"], p["regime"], rule)]
    if bad:
        raise V3Error(f"{len(bad)} training actors violate the checkpoint's friction rule {text!r}: {bad[:5]}")
    return check_allowlist(zoo)


def check_allowlist(zoo: F.TrainZoo) -> F.TrainZoo:
    ids = [p["actor_id"] for p in zoo.policies]
    rule = lambda p: F.TRAIN_RULES.get(p.get("arm", "train_fit"), ((), ()))  # noqa: E731
    bad = [p["actor_id"] for p in zoo.policies if p["regime"] not in rule(p)[0] or p["seed"] not in rule(p)[1]]
    if bad or len(set(ids)) != len(ids) or {p["family"] for p in zoo.policies} != set(BODIES):
        raise V3Error(f"training actors must be unique, cover {BODIES} and follow the allowlist; refused: {bad[:5]}")
    return zoo


def encode_sem(ck: F.Checkpoint, policies: list[dict]) -> np.ndarray:
    """(P, sem_dim) float64. ``ck.encode`` reads an actor as the checkpoint's ``source_input_mode`` says, as in its training."""
    return np.stack([ck.encode(p["raw"], p["family"])[:ck.sem_dim] for p in policies])


def latent_scatter(Z: np.ndarray, policies: list[dict]) -> np.ndarray:
    """Per dimension: standard deviation between the seeds of one (body, regime), pooled with its degrees of freedom."""
    cells: dict = {}
    for i, p in enumerate(policies):
        cells.setdefault((p["family"], p["regime"]), []).append(i)
    cells = [c for c in cells.values() if len(c) > 1]
    if not cells:
        raise V3Error("no (body, regime) has two seeds; the latent scatter is undefined")
    return np.sqrt(sum(((Z[c] - Z[c].mean(0)) ** 2).sum(0) for c in cells) / sum(len(c) - 1 for c in cells))


# ====================================================================== latent layout: conversion and export

def v3_fae_config(v2: F.FAEConfig, prior_mode: str = "switch") -> F.FAEConfig:
    if prior_mode == "graph_prior":
        return replace(v2, use_z_res_prior_only=True)
    return replace(v2, sem_dim=v2.sem_dim + N_SWITCH, latent_dim=v2.latent_dim + N_SWITCH)


def _map_rows(dec: dict, fn) -> dict:
    """``fn``: (latent, x) -> (new latent, x), applied to everything in D that has one row per latent coordinate."""
    b = dec["phi_act_Bm3"]
    return {**dec, **{k: fn(np.asarray(dec[k], np.float64)) for k in LATENT_ROWS},
            "phi_act_Bm3": {"kernel": fn(np.asarray(b["kernel"], np.float64).T).T, "bias": fn(np.asarray(b["bias"], np.float64)[:, None])[:, 0]}}


def _f32(tree):
    return jax.tree.map(lambda x: np.asarray(x, np.float32), tree)


def _pooled_token(dec: dict, cfg: F.FAEConfig, family: str) -> np.ndarray:
    """g(G_B), the vector that the gates are a function of; float64."""
    def pool(p, G):
        _, aux = F._codec(cfg)["dec"].apply({"params": p}, G, capture_intermediates=lambda m, _: m.name == "pool")
        return aux["intermediates"]["pool"]["__call__"][0]

    with jax.enable_x64(True):
        return np.asarray(jax.jit(pool)(F._f64(dec), W.graph_arrays(F.public_body(family)["graph"], np.float64)))


def to_v3(dec: dict, v2cfg: F.FAEConfig) -> tuple[dict, dict]:
    """(D's parameters in the v3 layout, report). On every body D([z_sem | 1 | anything]) equals v2's D([z_sem | z_res_prior])."""
    cfg, sem, res = v3_fae_config(v2cfg), v2cfg.sem_dim, v2cfg.res_dim
    old = {f: F.templates64(dec, v2cfg, f) for f in BODIES}
    g = np.stack([_pooled_token(dec, v2cfg, f) for f in BODIES])
    A = np.linalg.lstsq(g, np.arctanh(np.eye(N_SWITCH) - 0.5), rcond=None)[0].astype(np.float32)
    P = 1.0 + np.tanh(g @ A.astype(np.float64))                                # the gates that the stored A really gives
    cond = float(np.linalg.cond(P))
    if not cond < 100.0:
        raise V3Error(f"the pooled graph tokens of the bodies do not separate them (condition number {cond:.1e})")
    M = np.linalg.solve(P, np.stack([old[f]["z_res_prior"] * old[f]["gate"][sem:] for f in BODIES]))
    new = _map_rows(dec, lambda R: np.concatenate([R[:sem], M @ R[sem:], np.zeros_like(R[sem:])]))
    kernel = np.asarray(dec["A"]["kernel"])
    new["A"] = {"kernel": np.concatenate([kernel[:, :sem], A, np.zeros_like(kernel[:, sem:])], 1)}
    new["z_res_prior"] = jax.tree.map(np.zeros_like, dec["z_res_prior"])
    new, rng, gap = _f32(new), np.random.default_rng(0), 0.0
    for f in BODIES:
        T_, y = F.templates64(new, cfg, f), rng.normal(size=(64, len(old[f]["W1"])))
        for z in rng.normal(size=(4, sem)):
            a = W.actor_logits(old[f], y, np.concatenate([z, old[f]["z_res_prior"]]), np)
            b = W.actor_logits(T_, y, np.concatenate([z, np.ones(N_SWITCH), rng.normal(size=res)]), np)
            gap = max(gap, float(np.abs(a - b).max() / max(1.0, np.abs(a).max())))
    if not gap <= WARM_START_TOL:
        raise V3Error(f"the converted decoder differs from v2's sem-only decoder by {gap:.1e} (relative, logits)")
    return new, {"max_rel_logit_gap_to_v2_prior_decoder": gap, "switch_gates": P.tolist(), "condition_number": cond}


def prior_latent(z_sem, T_: dict, xp=jnp):
    """u of ``graph_prior``: [z_sem | z_res_prior(G)], differentiable in both."""
    prior = T_["z_res_prior"]
    return xp.concatenate([z_sem, xp.broadcast_to(prior, (*z_sem.shape[:-1], len(prior)))], -1)


def start_graph_prior(dec: dict, v2cfg: F.FAEConfig, norm: dict) -> tuple[dict, dict]:
    """(D's parameters, unchanged; report). The actor that training starts with against the actor that v2 exports for [z_sem | z_res_prior]:
    in float64 (the function itself, within ``GRAPH_PRIOR_TOL``) and as training computes it, in float32 (rounding on top, within ``WARM_START_TOL``)."""
    dec, rng, fns, gap, gap32 = _f32(dec), np.random.default_rng(0), F._codec(v2cfg), 0.0, 0.0
    f32 = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
    for f in BODIES:
        T64, T32 = F.templates64(dec, v2cfg, f), fns["templates"](dec, W.graph_arrays(F.public_body(f)["graph"]))
        (mu, sigma), y = norm[f], rng.normal(size=(64, len(norm[f][0])))
        for z in rng.normal(size=(4, v2cfg.sem_dim)):
            v2 = S.mlp_logits_and_jacobian(F.fold_physical(T64, np.concatenate([z, T64["z_res_prior"]]), mu, sigma), mu + sigma * y)[0]
            rel = lambda u: float(np.abs(v2 - np.asarray(u, np.float64)).max() / max(1.0, np.abs(v2).max()))  # noqa: B023, E731
            gap = max(gap, rel(W.actor_logits(T64, y, prior_latent(z, T64, np), np)))
            gap32 = max(gap32, rel(fns["logits"](T32, f32(y), prior_latent(f32(z), T32))))
    if not (gap <= GRAPH_PRIOR_TOL and gap32 <= WARM_START_TOL):
        raise V3Error(f"the training actor differs from v2's sem-only decoder by {gap:.1e} (float32: {gap32:.1e}; relative, logits)")
    return dec, {"max_rel_logit_gap_to_v2_prior_decoder": gap, "float32_max_rel_logit_gap_to_v2_prior_decoder": gap32}


def latent_input(z_sem, res_dim: int):
    """u of the ``switch`` training layout: [z_sem | 1 1 1 | 0]."""
    lead = z_sem.shape[:-1]
    return jnp.concatenate([z_sem, jnp.ones((*lead, N_SWITCH), z_sem.dtype), jnp.zeros((*lead, res_dim), z_sem.dtype)], -1)


def export_decoder(dec: dict, v2cfg: F.FAEConfig) -> dict:
    """The training layout with the z_sem rows divided by ``SEM_SCALE``. Refuses a decoder that reads z_res."""
    sem, live = v2cfg.sem_dim, v2cfg.sem_dim + N_SWITCH

    def fn(R):
        if np.any(R[live:]):
            raise V3Error("the decoder has non-zero z_res rows")
        return np.concatenate([R[:sem] / SEM_SCALE, R[sem:]])

    if any(np.any(x) for x in jax.tree.leaves(dec["z_res_prior"])):
        raise V3Error("z_res_prior is not zero")
    return _f32(_map_rows(dec, fn))


def export_encoder(enc: dict, v2cfg: F.FAEConfig) -> dict:
    """v2's encoder with the last layer giving [SEM_SCALE z_sem | 1 1 1 | 0]."""
    sem, k, b = v2cfg.sem_dim, np.asarray(enc["to_z"]["kernel"]), np.asarray(enc["to_z"]["bias"])
    pad = v2cfg.res_dim + N_SWITCH
    return {**_f32(enc), "to_z": {"kernel": np.concatenate([k[:, :sem] * np.float32(SEM_SCALE), np.zeros((len(k), pad), np.float32)], 1),
                                  "bias": np.concatenate([b[:sem] * np.float32(SEM_SCALE), np.ones(N_SWITCH, np.float32),
                                                          np.zeros(v2cfg.res_dim, np.float32)])}}


def exported_latent(z_sem: np.ndarray, v2cfg: F.FAEConfig) -> np.ndarray:
    """What the exported encoder returns for a policy with this v2 z_sem."""
    lead = z_sem.shape[:-1]
    return np.concatenate([SEM_SCALE * z_sem, np.ones((*lead, N_SWITCH)), np.zeros((*lead, v2cfg.res_dim))], -1)


# ====================================================================== regimes of the environments, rotating sources

def privileged(regime: str) -> np.ndarray:
    """[normalized 7-vector | one-hot objective]: critic input and nothing else."""
    obj, vec = F.regime_coordinates(regime)
    return np.concatenate([vec, np.eye(len(V.OBJECTIVES))[V.OBJECTIVES.index(obj)]]).astype(np.float32)


class RegimeSlots:
    """Environment e of body B keeps ``regimes[B][e]``; ``sources(i, B)[e]`` is the policy that conditions it in iteration i.
    ``friction_rule``: ``general_fae``'s "walker:0.70"; a body's environments are spread over the regimes that the rule allows it. The
    sources of a regime are all its policies, whatever their body."""

    def __init__(self, policies: list[dict], num_envs: int, seed: int, friction_rule: str = ""):
        names, rule = sorted({p["regime"] for p in policies}), F.parse_friction_rule(friction_rule)
        if num_envs < len(names):
            raise V3Error(f"{num_envs} environments cannot hold {len(names)} training regimes")
        self.n_policies, self.pools = len(policies), {}
        rng = np.random.default_rng([seed, 11])
        for r in names:
            own = [[i for i, p in enumerate(policies) if (p["regime"], p["family"]) == (r, b)] for b in BODIES]
            self.pools[r] = [rng.permutation(x) for x in own if x]
        self.allowed = {f: [r for r in names if not F.friction_excluded(f, r, rule)] for f in BODIES}
        empty = [f for f, rs in self.allowed.items() if not rs]
        if empty:
            raise V3Error(f"the friction rule {friction_rule!r} leaves no training regime for {empty}")
        self.regimes = {f: [self.allowed[f][i] for i in np.resize(rng.permutation(len(self.allowed[f])), num_envs)] for f in BODIES}
        self.check_friction(friction_rule)
        self._rank = {f: self._occurrence(rs) for f, rs in self.regimes.items()}

    def check_friction(self, friction_rule: str) -> None:
        for f, x in F.parse_friction_rule(friction_rule).items():
            bad = sorted({r for r in self.regimes[f] if F.effective_friction(r) < x})
            if bad:
                raise V3Error(f"{f} environments in regimes of friction < {x:g}: {bad}")

    @staticmethod
    def _occurrence(rs):
        seen: Counter = Counter()
        rank = [(seen.update([r]), seen[r] - 1)[1] for r in rs]
        return [(k, seen[r]) for k, r in zip(rank, rs)]

    def sources(self, iteration: int, family: str) -> np.ndarray:
        """The environments of a regime walk through its policies, source bodies in strict turn, each body's seeds in turn."""
        out = []
        for r, (j, n) in zip(self.regimes[family], self._rank[family]):
            pos, pools = iteration * n + j + BODIES.index(family), self.pools[r]
            own = pools[pos % len(pools)]
            out.append(own[(pos // len(pools)) % len(own)])
        return np.array(out)


class RegimeSim:
    """One body's MJX environments, each with the physics, pushes and reward of its own regime. ``tree`` (leading axis: the
    environments) is an argument of every jitted function. ``trees``: ``general_fae.MJXCollector``, which refuses held-out regimes."""

    def __init__(self, trees: F.MJXCollector, family: str, regimes: list[str]):
        names = sorted(set(regimes))
        self.base, at = trees.env(family), jnp.array([names.index(r) for r in regimes])
        stacked = jax.tree.map(lambda *x: jnp.stack(x), *[trees.tree(family, r, None) for r in names])
        self.tree, self.horizon = jax.tree.map(lambda x: x[at], stacked), self.base.horizon

    def _env(self, tree):
        return E.wrap_general(self.base.bind(tree), self.horizon)

    def reset(self, tree, keys):
        return jax.vmap(lambda t, k: self._env(t).reset(k[None]))(tree, keys)

    def step(self, tree, state, action):
        return jax.vmap(lambda t, s, a: self._env(t).step(s, a[None]))(tree, state, action)

    @staticmethod
    def view(state) -> dict:
        ep = state.info["episode_metrics"]
        return {k: v[:, 0] for k, v in {"obs": state.obs, "reward": state.reward, "done": state.done, "truncation": state.info["truncation"],
                                        "return": ep["sum_reward"], "length": ep["length"]}.items()}


# ====================================================================== learner

def log_prob(loc, log_std, raw):
    """Of tanh(raw), raw ~ N(loc, exp(log_std)), summed over the actuators."""
    normal = -0.5 * ((raw - loc) * jnp.exp(-log_std)) ** 2 - log_std - 0.5 * math.log(2 * math.pi)
    return jnp.sum(normal - _log_det(raw), -1)


def _log_det(raw):
    return 2.0 * (math.log(2.0) - raw - jax.nn.softplus(-2.0 * raw))


class Learner:
    """``state``: {"actor", "actor_opt", "local": {body: {"critic", "log_std"}}, "critic_opt": {body: ...}, "log_std_opt": {body: ...}}.
    ``families``: the keys of all of these; ``multibody_v3_rl`` trains on other sets."""

    families = BODIES

    def __init__(self, fcfg: F.FAEConfig, norm: dict, cfg: V3Config):
        if fcfg.use_z_res_prior_only != (cfg.prior_mode == "graph_prior"):
            raise V3Error(f"the codec configuration is not one of prior_mode {cfg.prior_mode}")
        self.fcfg, self.cfg, self.sem = fcfg, cfg, fcfg.sem_dim - (N_SWITCH if cfg.prior_mode == "switch" else 0)
        self.norm = {f: tuple(jnp.asarray(x, jnp.float32) for x in norm[f]) for f in BODIES}
        self.G = {f: jax.tree.map(jnp.asarray, W.graph_arrays(F.public_body(f)["graph"])) for f in BODIES}
        self._build(PRIV_DIM)

    dims = staticmethod(lambda f: E.EXPECTED_DIMS[f])                             # (O, A) of a key; ``stage2_v3_rl`` has other keys
    ppo_of = staticmethod(body_ppo)

    def _build(self, priv_dim: int) -> None:
        """Critics, optimizers and compiled functions; ``priv_dim``: length of the critics' privileged input."""
        from brax.training import networks

        cfg = self.cfg
        self.ppo, self.act_dim = {f: self.ppo_of(f) for f in self.families}, {f: self.dims(f)[1] for f in self.families}
        self.value = {f: networks.make_value_network(self.dims(f)[0] + self.sem + priv_dim, hidden_layer_sizes=(256, 256),
                                                     activation=linen.tanh) for f in self.families}
        clip = optax.clip_by_global_norm(cfg.max_grad_norm) if cfg.max_grad_norm > 0 else optax.identity()
        adam = lambda lr: optax.flatten(optax.chain(clip, optax.adam(lr)))  # noqa: E731    on one vector: far fewer operations to compile
        self.critic_opt, self.actor_opt = adam(cfg.learning_rate), adam(cfg.learning_rate if cfg.actor_lr is None else cfg.actor_lr)
        self.learn = jax.jit(self._learn)
        self._ratio = jax.jit(self._ratio_deviation, static_argnums=0)

    def init(self, actor: dict, key) -> dict:
        actor = jax.tree.map(jnp.asarray, actor)
        local = {f: {"critic": self.value[f].init(jax.random.fold_in(key, i)), "log_std": jnp.full(self.act_dim[f], self.cfg.init_log_std, jnp.float32)}
                 for i, f in enumerate(self.families)}
        return {"actor": actor, "actor_opt": self.actor_opt.init(actor), "local": local,
                "critic_opt": {f: self.critic_opt.init(local[f]["critic"]) for f in self.families},
                "log_std_opt": {f: self.actor_opt.init(local[f]["log_std"]) for f in self.families}}

    # ---- the two networks
    def templates(self, actor: dict, f: str) -> dict:
        return F._codec(self.fcfg)["templates"](actor, self.G[f])                # traced once per body, whoever calls it

    def standardize(self, f: str, obs):
        return (obs - self.norm[f][0]) / self.norm[f][1]

    def logits(self, T_: dict, y, z):
        """All that an action depends on: the body's templates, the standardized observation and the (noisy) z_sem."""
        return W.actor_logits(T_, y, prior_latent(z, T_) if self.cfg.prior_mode == "graph_prior" else latent_input(z, self.fcfg.res_dim))

    def trajectory_logits(self, actor: dict, f: str, mb: dict):
        """(B, time, A) of the current actor on trajectories that ``Collector`` recorded."""
        return self.logits(self.templates(actor, f), mb["y"], mb["z"][:, None])

    def values(self, f: str, critic, y, z, priv):
        return self.value[f].apply(None, critic, jnp.concatenate([y, z, priv], -1))

    @staticmethod
    def log_std(local: dict):
        return jnp.clip(local["log_std"], *LOG_STD_RANGE)

    # ---- loss and update
    def body_loss(self, actor, local, f: str, mb: dict, key, bc_coef):
        """Brax's PPO loss (clipped surrogate + value error / 4 - entropy) on trajectories (B, time, ...) of one body."""
        from brax.training.agents.ppo.losses import compute_gae

        c, p = self.cfg, self.ppo[f]
        t = lambda x: jnp.swapaxes(x, 0, 1)  # noqa: E731
        loc, log_std = self.trajectory_logits(actor, f, mb), self.log_std(local)
        wide = lambda x: jnp.broadcast_to(x[:, None], (*mb["y"].shape[:2], x.shape[-1]))  # noqa: E731
        base = t(self.values(f, local["critic"], mb["y"], wide(mb["z"]), wide(mb["priv"])))
        boot = self.values(f, local["critic"], mb["last_y"], mb["z"], mb["priv"])
        truncation = t(mb["truncation"])
        vs, adv = compute_gae(truncation=truncation, termination=t(mb["done"]) * (1 - truncation), rewards=t(mb["reward"]) * p["reward_scaling"],
                              values=base, bootstrap_value=boot, lambda_=c.gae_lambda, discount=p["gamma"])
        adv = t((adv - adv.mean()) / (adv.std() + 1e-8))
        ratio = jnp.exp(log_prob(loc, log_std, mb["raw"]) - mb["log_prob"])
        eps = c.clipping_epsilon
        policy = -jnp.mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - eps, 1 + eps) * adv))
        value = 0.25 * jnp.mean((vs - base) ** 2)
        sample = loc + jnp.exp(log_std) * jax.random.normal(key, loc.shape)
        entropy = jnp.mean(jnp.sum(0.5 * math.log(2 * math.pi * math.e) + log_std + _log_det(sample), -1))
        total = policy + value - c.entropy_cost * entropy
        kl = jnp.sum(log_std - mb["log_std"], -1)[:, None] * -1 + jnp.sum(
            (jnp.exp(2 * log_std) + (loc - mb["loc"]) ** 2) / (2 * jnp.exp(2 * mb["log_std"][:, None])) - 0.5, -1)
        M = {"policy_loss": policy, "v_loss": value, "entropy": entropy, "kl": kl.mean(), "clip_fraction": jnp.mean(jnp.abs(ratio - 1) > eps),
             "ratio_dev": jnp.max(jnp.abs(ratio - 1)), "policy_std": jnp.exp(log_std).mean()}
        if "teacher" in mb:
            M["wta_bc"] = wta_bc(jnp.tanh(loc), mb["teacher"], mb["teacher_ok"])
            total += bc_coef * M["wta_bc"]
        return total, jax.lax.stop_gradient({"total_loss": total, **M})

    def minibatch_gradients(self, state: dict, mbs: dict, keys: dict, bc_coef):
        """({body: actor gradient}, {body: local gradient}, {body: metrics}), all at the same parameters."""
        ga, gl, met = {}, {}, {}
        for f in self.families:
            (_, met[f]), (ga[f], gl[f]) = jax.value_and_grad(self.body_loss, argnums=(0, 1), has_aux=True)(
                state["actor"], state["local"][f], f, mbs[f], keys[f], bc_coef)
            met[f]["actor_grad_norm"] = optax.global_norm(ga[f])
        return ga, gl, met

    @staticmethod
    def average(ga: dict):
        return jax.tree.map(lambda *g: sum(g) / len(ga), *ga.values())

    def update(self, state: dict, ga: dict, gl: dict, do_actor=True) -> dict:
        """One synchronized step. Without ``do_actor`` only the critics and their optimizer states change."""
        def step(opt, g, params, s):
            u, s = opt.update(g, s)
            return optax.apply_updates(params, u), s

        def gated(g, params, s):
            return jax.tree.map(lambda new, old: jnp.where(do_actor, new, old), step(self.actor_opt, g, params, s), (params, s))

        actor, actor_opt = gated(self.average(ga), state["actor"], state["actor_opt"])
        local, critic_opt, log_std_opt = {}, {}, {}
        for f in self.families:
            old = state["local"][f]
            critic, critic_opt[f] = step(self.critic_opt, gl[f]["critic"], old["critic"], state["critic_opt"][f])
            log_std, log_std_opt[f] = gated(gl[f]["log_std"], old["log_std"], state["log_std_opt"][f])
            local[f] = {"critic": critic, "log_std": log_std}
        return {"actor": actor, "actor_opt": actor_opt, "local": local, "critic_opt": critic_opt, "log_std_opt": log_std_opt}

    def _learn(self, state: dict, batches: dict, key, bc_coef, allow_actor):
        """(state, {body: metrics}, number of epochs that trained the actor). ``allow_actor``: a traced bool, False in critic warm-up."""
        M, target_kl = self.cfg.num_minibatches, self.cfg.target_kl
        keys = {f: jax.random.fold_in(key, i) for i, f in enumerate(self.families)}

        def epoch(carry, e):
            state, do_actor = carry

            def step(s, xs):
                ga, gl, met = self.minibatch_gradients(s, *xs, bc_coef)
                return self.update(s, ga, gl, do_actor), met

            mbs, ks = {}, {}
            for f in self.families:
                k1, k2 = jax.random.split(jax.random.fold_in(keys[f], e))
                n = len(batches[f]["reward"])
                perm = jax.random.permutation(k1, n)
                mbs[f] = jax.tree.map(lambda x: x[perm].reshape(M, n // M, *x.shape[1:]), batches[f])  # noqa: B023
                ks[f] = jax.random.split(k2, M)
            state, met = jax.lax.scan(step, state, (mbs, ks))
            max_kl = jnp.max(jnp.stack([jnp.mean(met[f]["kl"]) for f in self.families]))
            return (state, do_actor & ((target_kl <= 0.0) | (max_kl <= target_kl))), (met, do_actor)

        (state, _), (met, trained) = jax.lax.scan(epoch, (state, jnp.asarray(allow_actor, bool)), jnp.arange(self.cfg.updates_per_batch))
        used = jnp.sum(trained)
        return state, {f: {**{k: jnp.mean(v) for k, v in met[f].items() if k != "ratio_dev"}, "epoch0_step0_ratio_dev": met[f]["ratio_dev"][0, 0],
                           "max_ratio_dev": jnp.max(met[f]["ratio_dev"]),
                           "last_actor_kl": jnp.mean(met[f]["kl"], 1)[jnp.maximum(used - 1, 0)]} for f in self.families}, used      # of the last epoch that trained the actor

    def _ratio_deviation(self, f: str, actor, local, batch: dict):
        loc = self.trajectory_logits(actor, f, batch)
        dev = jnp.abs(jnp.exp(log_prob(loc, self.log_std(local), batch["raw"]) - batch["log_prob"]) - 1)
        return {"mean": jnp.mean(dev), "max": jnp.max(dev)}

    def ratio_deviation(self, state: dict, batches: dict) -> dict:
        """|importance ratio - 1| of fresh batches before any update: float32 rounding and nothing else."""
        return {f: {k: float(v) for k, v in self._ratio(f, state["actor"], state["local"][f], batches[f]).items()} for f in self.families}


def wta_bc(action, teacher, ok):
    """Mean over trajectories of the action MSE to their closest teacher. action (B, t, A), teacher (B, t, K, A), ok (B, K)."""
    err = jnp.where(ok, jnp.mean((action[:, :, None] - teacher) ** 2, (1, 3)), jnp.inf)
    some = ok.any(1)
    return jnp.sum(jnp.where(some, jnp.where(some, err.min(1), 0.0), 0.0)) / jnp.maximum(some.sum(), 1)


# ====================================================================== rollouts

class Collector:
    """Stochastic rollouts of one body. ``sim``: ``RegimeSim`` or anything with its attributes."""

    def __init__(self, learner: Learner, f: str, sim, regimes: list[str], Z: np.ndarray, scatter: np.ndarray, teachers: list[dict] | None = None):
        self.L, self.f, self.sim, self.regimes = learner, f, sim, regimes
        self.unroll = learner.ppo[f]["unroll"]
        self.data = {"tree": sim.tree, "priv": jnp.asarray(np.stack([privileged(r) for r in regimes])), "Z": jnp.asarray(Z, jnp.float32),
                     "noise": jnp.asarray(learner.cfg.latent_noise_scale * scatter, jnp.float32)}
        if teachers is not None:
            self.data |= self._teacher_bank(teachers)
        self.reset = jax.jit(lambda key: sim.reset(self.data["tree"], jax.random.split(key, len(regimes))))
        self._run = jax.jit(self._collect)

    def _teacher_bank(self, teachers: list[dict]) -> dict:
        mu, sigma = (np.asarray(x, np.float64) for x in self.L.norm[self.f])
        arrays = [F.teacher_arrays(p["raw"], mu, sigma) for p in teachers]
        own = [[i for i, p in enumerate(teachers) if p["regime"] == r] for r in self.regimes]
        K = max(map(len, own))
        if K == 0:
            raise V3Error(f"{self.f}: no teacher for the behaviour-cloning term")
        return {"bank": {k: jnp.asarray(np.stack([a[k] for a in arrays]), jnp.float32) for k in arrays[0]},
                "cand": jnp.array([(o + [0] * K)[:K] for o in own]), "cand_ok": jnp.array([[j < len(o) for j in range(K)] for o in own])}

    def collect(self, state: dict, env, sources: np.ndarray, key) -> tuple:
        """(environment state, trajectories (unrolls x envs, time, ...), metrics per environment)."""
        return self._run(state["actor"], state["local"][self.f], self.data, env, jnp.asarray(sources), key)

    def _collect(self, actor, local, data, env, sources, key):
        L, f, t, U, N = self.L, self.f, self.unroll, self.L.cfg.unrolls_per_env, len(self.regimes)
        kz, ka = jax.random.split(key)
        z = data["Z"][sources] + data["noise"] * jax.random.normal(kz, (N, L.sem))
        T_, log_std = L.templates(actor, f), L.log_std(local)

        def step(s, k):
            y = L.standardize(f, self.sim.view(s)["obs"])
            loc = L.logits(T_, y, z)
            raw = loc + jnp.exp(log_std) * jax.random.normal(k, loc.shape)
            s = self.sim.step(data["tree"], s, jnp.tanh(raw))
            v = self.sim.view(s)
            return s, {"y": y, "loc": loc, "raw": raw, "log_prob": log_prob(loc, log_std, raw), **{k: v[k] for k in ("reward", "done", "truncation", "return", "length")}}

        env, d = jax.lax.scan(step, env, jax.random.split(ka, U * t))                                     # (U t, N, ...)
        end = jnp.concatenate([d["y"][t::t], L.standardize(f, self.sim.view(env)["obs"])[None]])            # (U, N, O)
        done, over_n = d["done"], jnp.maximum(d["done"].sum(0), 1)
        M = {"reward_per_step": d["reward"].mean(0), "episodes": done.sum(0), "falls": jnp.sum(done * (1 - d["truncation"]), 0),
             "return": jnp.sum(done * d["return"], 0) / over_n / self.sim.horizon, "survival_frac": jnp.sum(done * d["length"], 0) / over_n / self.sim.horizon}
        each = lambda x: jnp.tile(x, (U, *(1,) * (x.ndim - 1)))  # noqa: E731
        traj = lambda x: jnp.moveaxis(x.reshape(U, t, N, *x.shape[2:]), 2, 1).reshape(U * N, t, *x.shape[2:])  # noqa: E731
        B = {**{k: traj(d[k]) for k in ("y", "loc", "raw", "log_prob", "reward", "done", "truncation")}, "last_y": end.reshape(U * N, -1),
             "z": each(z), "priv": each(data["priv"]), "log_std": jnp.broadcast_to(log_std, (U * N, len(log_std)))}
        if "bank" in data:
            def teach(x):                                                        # one environment at a time: K weight sets, not N K
                cand, y = x
                return jnp.tanh(F.teacher_logits(F._take(data["bank"], cand), jnp.broadcast_to(y, (len(cand), *y.shape))))

            acts = jax.lax.map(teach, (data["cand"], jnp.swapaxes(d["y"], 0, 1)))                         # (N, K, U t, A)
            B |= {"teacher": traj(jnp.transpose(acts, (2, 0, 1, 3))), "teacher_ok": each(data["cand_ok"])}
        return env, B, M


def rollout_record(M: dict, regimes: list[str], source_body: list[str]) -> dict:
    """``return``: mean reward per step of the 8 s horizon, 0 after a fall, over the episodes that ended in this iteration (null if
    none did); the evaluator's ``score``, of the exploring policy. An environment that falls early contributes one value, not many."""
    M = {k: np.asarray(v, np.float64) for k, v in M.items()}
    over, obj = M["episodes"] > 0, np.array([F.regime_coordinates(r)[0] for r in regimes])
    mean = lambda x, on: float(x[on].mean()) if on.any() else None  # noqa: E731
    return {"return": mean(M["return"], over), "survival_frac": mean(M["survival_frac"], over), "reward_per_step": float(M["reward_per_step"].mean()),
            "episodes": int(M["episodes"].sum()), "falls": int(M["falls"].sum()),
            "reward_per_step_by_objective": {o: mean(M["reward_per_step"], obj == o) for o in V.OBJECTIVES if (obj == o).any()},
            "reward_per_step_by_source": {b: mean(M["reward_per_step"], np.array(source_body) == b) for b in BODIES}}


# ====================================================================== run

class Run:
    """Everything of one training run that is fixed. ``sims``: {body: simulator}; None builds the MJX environments."""

    families = BODIES

    def __init__(self, ck: F.Checkpoint, zoo: F.TrainZoo, cfg: V3Config, sims=None, log=print):
        self.ck, self.zoo, self.cfg = ck, check_population(ck, zoo), cfg
        P, self.fcfg = zoo.policies, v3_fae_config(ck.cfg, cfg.prior_mode)
        if cfg.prior_mode == "graph_prior" and {p["actor_id"] for p in P} != ck.train_ids:
            raise V3Error("the population is not the checkpoint's own; its recorded latent statistics would not describe it")
        self.Z = encode_sem(ck, P)
        self.scatter = latent_scatter(self.Z, P)
        rule = ck.cfg.exclude_family_friction_below
        self.slots = RegimeSlots(P, cfg.num_envs, cfg.seed, rule)
        if cfg.init == "v2":
            dec = ck.params["dec"]
        else:
            dec = F._codec(ck.cfg)["init_dec"](jax.random.PRNGKey(cfg.seed), W.graph_arrays(F.public_body(BODIES[0])["graph"]))["params"]
        self.actor0, self.conversion = to_v3(dec, ck.cfg) if cfg.prior_mode == "switch" else start_graph_prior(dec, ck.cfg, ck.norm)
        self.learner = Learner(self.fcfg, ck.norm, cfg)
        if sims is None:
            trees = F.MJXCollector(ck.cfg, zoo.provenance["push_mass"])
            sims = {f: RegimeSim(trees, f, self.slots.regimes[f]) for f in BODIES}
        if rule:
            log(f"friction rule {rule}: lowest friction of any environment " + ", ".join(
                f"{f} {min(map(F.effective_friction, self.slots.regimes[f])):g} ({len(self.slots.allowed[f])} regimes)" for f in BODIES))
        own = lambda f: [p for p in P if p["family"] == f] if cfg.wta_bc_weight else None  # noqa: E731
        self.collectors = {f: Collector(self.learner, f, sims[f], self.slots.regimes[f], self.Z, self.scatter, own(f)) for f in BODIES}
        n = cfg.num_envs * cfg.unrolls_per_env
        self.per_iteration = {f: n * self.learner.ppo[f]["unroll"] for f in BODIES}
        centre = np.stack([self.Z[[i for i, p in enumerate(P) if p["regime"] == r]].mean(0) for r in self.slots.pools])
        self.noise_ratio = float(np.median(cfg.latent_noise_scale * self.scatter / np.maximum(centre.std(0), 1e-12)))
        log(f"{len(P)} source policies, {len(self.slots.pools)} regimes, {cfg.num_envs} environments per body, decoder from {cfg.init}, prior mode {cfg.prior_mode} "
            f"(gap to v2's sem-only decoder {self.conversion['max_rel_logit_gap_to_v2_prior_decoder']:.1e}); latent noise is {self.noise_ratio:.2f} x "
            "the standard deviation between regime means (median over z_sem)")

    def keys(self):
        return jax.random.split(jax.random.PRNGKey(self.cfg.seed), 3)                    # parameters, environments, iterations

    def init_state(self) -> dict:
        kp, ke, _ = self.keys()
        return {"iteration": 0, "learner": jax.jit(self.learner.init)(self.actor0, kp),
                "env": {f: self.collectors[f].reset(jax.random.fold_in(ke, i)) for i, f in enumerate(self.families)}}

    def rollouts(self, state: dict) -> tuple[dict, dict, dict]:
        """Every body with the same actor parameters. (environments, batches, records)."""
        i, env, batches, rec = state["iteration"], {}, {}, {}
        for j, f in enumerate(self.families):
            t0, src = time.perf_counter(), self.slots.sources(i, f)
            key = jax.random.fold_in(jax.random.fold_in(self.keys()[2], i), j)
            env[f], batches[f], M = jax.block_until_ready(self.collectors[f].collect(state["learner"], state["env"][f], src, key))
            rec[f] = {**self.rollout_record(f, M, src), "rollout_s": time.perf_counter() - t0}
        return env, batches, rec

    def rollout_record(self, f: str, M: dict, src: np.ndarray) -> dict:
        return rollout_record(M, self.slots.regimes[f], [self.zoo.policies[k]["family"] for k in src])

    def iterate(self, state: dict, check_ratio: bool = False) -> tuple[dict, dict]:
        i = state["iteration"]
        env, batches, rec = self.rollouts(state)
        dev = None
        if check_ratio:
            dev = self.learner.ratio_deviation(state["learner"], batches)
            if not all(d[k] <= tol for d in dev.values() for k, tol in W.RATIO_STOP.items()):
                raise V3Error(f"importance ratios before the first update differ from 1: {dev}")
        t0, key = time.perf_counter(), jax.random.fold_in(jax.random.fold_in(self.keys()[2], i), len(self.families))
        warmup = bool(i < self.cfg.critic_warmup_iters)
        new, met, used = jax.block_until_ready(self.learner.learn(state["learner"], batches, key, jnp.float32(self.cfg.bc_coef(i)), jnp.bool_(not warmup)))
        out = {"iteration": i + 1, "learner_s": time.perf_counter() - t0, "transitions": {f: (i + 1) * n for f, n in self.per_iteration.items()},
               "wta_bc_coef": self.cfg.bc_coef(i), "critic_warmup": warmup, "actor_epochs_used": int(used),
               "bodies": {f: {**rec[f], **{k: float(v) for k, v in met[f].items()}} for f in self.families}}
        if dev:
            out["ratio_check"] = dev
        bad = [f for f in self.families if not np.isfinite([met[f]["total_loss"], met[f]["actor_grad_norm"]]).all()]
        if bad:
            raise V3Error(f"iteration {i + 1}: the loss or the actor gradient is not finite on {bad}")
        return {"iteration": i + 1, "learner": new, "env": env}, out

    # ---- checkpoint and resume
    def pack(self, state: dict, smoke: bool = False) -> tuple[dict, bytes]:
        """(record, weights) in the format of ``general_fae.pack_checkpoint``; refuses a decoder that fails its parity gates."""
        v2, P, i = self.ck.cfg, self.zoo.policies, state["iteration"]
        actor, keep = jax.tree.map(np.asarray, state["learner"]["actor"]), self.cfg.prior_mode == "graph_prior"
        params = {"dec": _f32(actor), "enc": self.ck.params["enc"]} if keep else {"dec": export_decoder(actor, v2), "enc": export_encoder(self.ck.params["enc"], v2)}
        if not all(np.isfinite(x).all() for x in jax.tree.leaves(params)):
            raise V3Error(f"iteration {i}: non-finite parameters; the previous checkpoint is kept")
        z = np.concatenate([self.Z, np.zeros((len(P), v2.res_dim))], 1) if keep else exported_latent(self.Z, v2)          # z_res: replaced by the prior
        of = {f: np.array([p["family"] == f for p in P]) for f in BODIES}
        probes = np.stack([z[of[f]][0] for f in BODIES])                              # one real latent of every source body
        parity = F.verify_export_parity(params["dec"], self.fcfg, self.ck.norm, {f: np.concatenate([z[of[f]].mean(0)[None], probes]) for f in BODIES})
        data = T._npz_bytes(flatten_dict(params, sep="/"))
        layout = {"z_sem": [0, v2.sem_dim], "z_res_replaced_by_prior": [v2.sem_dim, v2.latent_dim]} if keep else {
            "z_sem": [0, v2.sem_dim], "constant_ones": [v2.sem_dim, v2.sem_dim + N_SWITCH], "z_res_ignored": [self.fcfg.sem_dim, self.fcfg.latent_dim]}
        # the same encoder and the same actors as v2's: its recorded statistics hold, to the bit
        stats = {f: {k: self.ck.bodies[f][k] for k in ("z_mean", "z_std")} if keep else {"z_mean": z[of[f]].mean(0).tolist(), "z_std": z[of[f]].std(0).tolist()}
                 for f in BODIES}
        v3 = {"kind": "general_fae_v3_rl", "config": asdict(self.cfg), "iteration": i, "transitions": {f: i * n for f, n in self.per_iteration.items()},
              "v2_ckpt": {"path": str(self.ck.path), "weights_sha256": self.ck.rec["weights_sha256"], "step": self.ck.rec["step"]},
              "prior_mode": self.cfg.prior_mode, "latent_layout": layout, "z_sem_scale": 1.0 if keep else SEM_SCALE,
              "latent_scatter": self.scatter.tolist(), "latent_noise_over_regime_std": self.noise_ratio, "conversion": self.conversion}
        rec = {"format": F.CKPT_FORMAT, "config": asdict(self.fcfg), "step": i, "complete": i == self.cfg.iterations, "smoke": smoke, "weights": None,
               "weights_sha256": hashlib.sha256(data).hexdigest(), "provenance": self.zoo.provenance, "zoo_sha256": self.zoo.sha256(),
               "git_rev": T._git_rev(), "parity": parity, "v3": v3,
               "bodies": {f: {"mu": self.ck.norm[f][0].tolist(), "sigma": self.ck.norm[f][1].tolist(), "public_graph_sha256": F.public_body(f)["sha256"],
                              **stats[f],
                              "train_ids": [p["actor_id"] for p in P if p["family"] == f]} for f in BODIES}}
        return rec, data

    def identity(self) -> dict:
        return {"config": asdict(self.cfg), "v2_weights_sha256": self.ck.rec["weights_sha256"], "zoo_sha256": self.zoo.sha256()}

    def write_resume(self, out: Path, state: dict) -> None:
        W.write_resume_state(Path(out) / F.RESUME_NAME, {"format": RESUME_FORMAT, "identity": self.identity(), "iteration": state["iteration"],
                                                         **{k: W._pack(state[k]) for k in ("learner", "env")}})

    def read_resume(self, out: Path) -> dict:
        path = Path(out) / F.RESUME_NAME
        if not path.is_file():
            raise V3Error(f"{path} is missing, nothing to resume")
        with open(path, "rb") as fh:
            s = pickle.load(fh)                                                      # written by this code in this directory
        theirs = dict(s.get("identity") or {})
        theirs["config"] = {"prior_mode": "switch", **theirs.get("config", {})}        # a state from before the field existed
        if s.get("format") != RESUME_FORMAT or theirs != self.identity():
            raise V3Error(f"{path}: state of another run (configuration, v2 checkpoint or zoo differs)")
        kp, ke, _ = self.keys()
        like = {"learner": jax.eval_shape(lambda: self.learner.init(self.actor0, kp)),
                "env": {f: jax.eval_shape(self.collectors[f].reset, ke) for f in self.families}}
        return {"iteration": s["iteration"], **{k: W._unpack(s[k], like[k], k) for k in like}}

    def fit(self, out: Path, resume: bool = False, checkpoint_every: int = 25, snapshot_iters: tuple[int, ...] = (), stop_after: int | None = None,
            smoke: bool = False, log=print) -> dict:
        """Train to ``cfg.iterations`` (or pause at ``stop_after``). ``snapshot_iters``: iterations kept for good as
        ``ckpt_step_<N>.json`` + ``.npz``. Returns the state."""
        out, snaps, end = Path(out), set(snapshot_iters), min(self.cfg.iterations, stop_after or self.cfg.iterations)
        if any(not 1 <= s <= self.cfg.iterations for s in snaps) or checkpoint_every < 1:
            raise V3Error(f"snapshot iterations {sorted(snaps)} outside 1 .. {self.cfg.iterations}, or checkpoint_every < 1")
        if not resume and out.exists() and any(out.iterdir()):
            raise V3Error(f"{out} is not empty (use a new directory or --resume)")
        out.mkdir(parents=True, exist_ok=True)
        state, log_path = self.read_resume(out) if resume else self.init_state(), out / F.LOG_NAME
        if resume and log_path.exists():
            kept, lines = [], log_path.read_bytes().splitlines()
            for n, x in enumerate(lines, 1):
                try:
                    i = json.loads(x)["iteration"]
                except ValueError as err:
                    if n < len(lines):
                        raise V3Error(f"{log_path}: line {n} of {len(lines)} is not JSON ({err})") from err
                    log(f"{log_path}: dropped the torn last line (the job was killed while writing it)")
                    break
                if i <= state["iteration"]:
                    kept.append(x + b"\n")
            atomic_write_bytes(log_path, b"".join(kept))
        if resume:
            lost = [s for s in sorted(snaps) if s <= state["iteration"] and not (out / F.snapshot_name(s)).exists()]
            log(f"resumed after iteration {state['iteration']}" + (f"; the snapshots {lost} are already behind and cannot be written" if lost else ""))
        first, t0 = state["iteration"], time.time()
        while state["iteration"] < end:
            state, rec = self.iterate(state, check_ratio=state["iteration"] == first)
            i = rec["iteration"]
            rec["wall_s"] = round(time.time() - t0, 1)                                 # of this session
            with open(log_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            n = lambda x: "  n/a" if x is None else f"{x:+.2f}"  # noqa: E731
            log(f"{i}/{self.cfg.iterations} {rec['wall_s']:.0f}s ep={rec['actor_epochs_used']}/{self.cfg.updates_per_batch} " + " | ".join(
                f"{f} ret {n(b['return'])} surv {n(b['survival_frac'])} r/step {b['reward_per_step']:+.2f} kl {b['kl']:.3f} clip {b['clip_fraction']:.2f} "
                f"std {b['policy_std']:.2f} ratio0 {b['epoch0_step0_ratio_dev']:.0e}" for f, b in rec["bodies"].items()))
            regular = i % checkpoint_every == 0 or i == end
            if regular or i in snaps:
                packed = self.pack(state, smoke)
                if i in snaps:                                                         # first: a resume state at i implies its snapshot
                    F.save_snapshot(out, packed, log)
                if regular:
                    F.save_checkpoint(out, None, None, packed=packed)
                    self.write_resume(out, state)
        return state


def train(out: Path, v2_ckpt: Path, zoo_root: Path, v2_zoo_root: Path | None, cfg: V3Config, *, smoke: bool = False, resume: bool = False,
          checkpoint_every: int = 25, snapshot_iters: tuple[int, ...] = (), log=print) -> dict:
    """``smoke``: real actors and real MJX, one environment per regime, 2 iterations, of which at most the first is critic warm-up (if any was
    asked for, so that both kinds run); accepts a smoke checkpoint."""
    if str(jax.config.jax_default_matmul_precision) != "highest" and not smoke:
        raise V3Error("set JAX_DEFAULT_MATMUL_PRECISION=highest before importing jax")
    ck = load_frozen(v2_ckpt, smoke)
    zoo = load_training_population(ck, zoo_root, v2_zoo_root, log)
    if smoke:
        cfg = replace(cfg, num_envs=len({p["regime"] for p in zoo.policies}), critic_warmup_iters=min(cfg.critic_warmup_iters, 1), **SMOKE)
        snapshot_iters = tuple(s for s in snapshot_iters if s <= cfg.iterations)
    return Run(ck, zoo, cfg, log=log).fit(out, resume, checkpoint_every, snapshot_iters, smoke=smoke, log=log)
