"""general_zoo_v1 functional autoencoder: actor weights -> z = [z_sem | z_res] -> weights of an actor for any body.

    z      = E(fingerprint(theta_A), G_A)          feed-forward; no simulator, clock, recorded state or regime label
    theta' = D([z_sem | z_res], G_B)               one plain two-hidden-layer tanh MLP, exported as ``actor_folded.npz``

Fingerprint (``fingerprint``; float64, exact). At the 64 natural probes ``xi`` of ``general_encoder_screen`` (``s = mu +
sigma xi``): pre-tanh logits ``u``, the standardized gain ``Gamma_ij = gear_i d u_i / d x_j`` and the per-actuator saturated
fraction. It is a function of the actor, so hidden-unit permutations and sign flips cannot change it. Signs are canonical
("positive moves the limb's tip towards +x", from ``G``). ``gear`` is relative to the body's mean gear everywhere in this
module: raw gears are 30 .. 150 and would only rescale one body's inputs and loss against another's.

Encoder (``RelationalJacobianEncoder``). Per probe, the ``n_a + n_o`` ports are tokens of an edge-biased transformer;
the edge (i, j) carries [Gamma_ij, rho_ij], rho static from ``G``. Edges bias the attention logits and scale the values by
``1 + tanh(MLP_edge)``, one gain per head (a 128-D gain per edge would need 16x the memory for one scalar of information).
``u`` and ``Gamma`` enter as ``sign(x) log(1 + |x|)``. Only the static part of a token is centred over the body's ports: that
part says which robot this is; the mean over ports of the dynamic part is behaviour. The structural key also holds the
joint's anchor position, without which Ant's diagonal legs are indistinguishable. 16 queries read all act tokens plus one
pooled obs token per probe.

Decoder (``GeneralGraphDecoder``). Message passing, port tokens and templates of ``wall2_rl_3body``; its ``actor_logits`` and
``fold_templates`` are reused as they are. Differences: one output kind (logits), B1 / C2 / Bm2 / C3 / Bm3 start at scale 1e-2
(at 0, d theta' / d z = 0 and nothing reaches E), and a learned ``z_res_prior(G_B)``. It works in the coordinates
``y = (s - mu_B) / sigma_B``, the pooled normalizer of body B's TRAINING policies, stored in the checkpoint and folded into
the exported weights. No held-out actor's normalizer is used to decode.

Dropping z_res replaces the whole block by ``z_res_prior(G)`` (not by zeros, and without rescaling): the decoder then sees in
training exactly the input it gets in cross-body decoding. A fixed share (``z_res_dropout``) of every body's batch is dropped.

Functional loss. ``L_AE = mean_s w(s) (|gear (u - u')|^2 + lambda_J |gear (J - J') v|^2)``, v ~ N(0, I), one ``jax.jvp``; J is
with respect to the teacher's standardized input x = (s - mu) / sigma, so a direction is weighted by how much the teacher
visits it. ``w(s) = exp(-|clip(x, +-5)|^2 / (2 n_o))``. States are constants. States: 50 % student rollouts in the policy's own
training regime, 25 % student rollouts in perturbed physics, 25 % mu + sigma N(0, I). Both rollout rings start with the
actor's own training states (``state_probe_bank.npz``), which is all there is until ``offline_warmstart_steps``.

Where regime labels enter: which policies share a batch (not with ``label_blind_sampler``: then a batch is a uniform draw per
body), the cross-body terms (InfoNCE, WTA), the simulator that collects training states, and diagnostics. Never E, D or L_AE.
Training reads only ``role == "train_fit"`` (train regimes, seeds 0, 1). A batch slot without an actor of its regime holds a
random policy that counts in L_AE only: VICReg, InfoNCE, CORAL and WTA mask it out.

Modes. ``autodecoder``: E is replaced by a free table ``z_table[policy]``; its closed-loop quality (``eval --eval-split train_fit``)
is the capacity ceiling of D. ``fae``: E and D jointly.

Evaluation (``run_eval``): native MuJoCo, standalone exported actors, paired resets and pushes. Test A same body, Test B
six cross-body directions, Test C retrieval without a simulator. Sealed rows are refused before any file is opened.

general_zoo_v2 (``v2_root`` / ``v2_zoo_root``; without it everything above is unchanged)
------------------------------------------------------------------------------------------
Training = v1 ``train_fit`` + the ``v2_train`` actors of one arm (``V2_ARMS``). ``TRAIN_RULES`` is the allowlist; the loader and
the Trainer both apply it. The anchors then have up to 8 seeds per body (0, 1 from v1, 3 .. 8 from v2). Every step draws
``seeds_per_regime`` = 2 distinct seeds of each sampled regime, so batch size and the number of WTA candidates stay those of v1
and all seeds take turns. Continuous regimes are simulated in their own physics (``general_zoo_v2.get_spec``).

All training regimes have coordinates (objective, normalized 7-vector) in the space of ``general_zoo_v2``. InfoNCE drops a pair of
DIFFERENT regimes from the negatives when their objective is the same and their L-inf distance is below ``nce_exclude_dist``.
With the frozen v2 catalog the default 0.20 excludes nothing: the closest pair (payload, v2_c04) is exactly 0.20 apart. 0.25 excludes
2 pairs and 0.30 excludes 4; training logs the list.

``enc_dropout`` acts on the residual branches of E (attention, FFN, readout) in ``total_loss`` only; every other caller of E runs
it without dropout. ``enc_weight_decay`` replaces ``weight_decay`` for the parameters of E. ``snapshot_steps`` of ``fit`` keeps
``ckpt_step_<N>.json`` + ``.npz``, full checkpoints without the resume state that are never overwritten or deleted.

Evaluation splits ``V2_EVAL_SPLITS`` read the 72 ``v2_val`` actors; ``v2_validation`` states the preregistered criteria.

What the encoder reads (``source_input_mode``; the arrays keep their shapes, so E and its parameters are the same in every mode)
-------------------------------------------------------------------------------------------------------------------------------
  full               everything above
  raw_weights_only   u, Gamma, sat at the actor's own standardized probes; mu = log_sigma = 0. Does not depend on (mu, sigma)
  stats_only         mu, log_sigma; u = Gamma = sat = 0. Does not depend on W1 .. b3
  folded_physical    u, Gamma, sat of the FOLDED actor (W1 / sigma, b1 - (W1 / sigma) mu) at 64 physical observations that depend on the
                     body alone (``general_encoder_screen.physical_probe_bank``: the probe pattern xi around the nominal standing pose,
                     with fixed physical widths), Gamma per body unit; mu = log_sigma = 0. A function of the deployed map obs -> action:
                     every split of it into weights and normalizer gives the same fingerprint
The mode is part of the configuration in the checkpoint, and ``Checkpoint.encode`` applies it. It changes E's input only: the functional
loss, the states and the pooled normalizer (mu_B, sigma_B) of the decoder still use the teachers' own normalizers.

Leaving one body's low-friction policies out (``exclude_family_friction_below``, e.g. "walker:0.70")
---------------------------------------------------------------------------------------------------
Every training actor of that body whose regime has sliding friction < threshold (strict) is dropped by the Trainer before anything is
computed from it: fingerprints, pooled normalizer, pairs, batches, refreshes and ``train_ids``. The DAgger simulator obeys the same limit:
perturbed physics of that body never goes below the threshold (the ordinary perturbation would take 0.72 down to 0.44). Batches stay
aligned: a sampled regime that a body does not have leaves filler slots on it (``valid`` False), which hold its other, allowed policies.

The decoder's coordinates y = (s - c_G) / s_G (``target_norm_mode``)
-------------------------------------------------------------------
``pooled`` (default) takes (mu_B, sigma_B) from body B's training policies: D then has no coordinates for a body without policies.
``xml_physics`` computes them from the body's nominal XML alone (``xml_target_norm``), for trained and new bodies by one rule. With
L = nominal standing height of the root body and g0 = 9.81 always (the gravity stored in a graph is never read):

  port                                                        c_G                             s_G
  limb hinge, angle (must be limited)                         home angle                      half of the joint's range
  limb hinge, rate                                            0                               sqrt(g0 / L)
  root height: free joint z, or a root slide along z          its reading when standing (*)   L
  root orientation: quaternion, unlimited root hinge          0                               1
  root orientation: limited root hinge                        0                               half of the joint's range
  root linear velocity: free joint, root slides               0                               sqrt(g0 L)
  root angular velocity: free joint, root hinge               0                               sqrt(g0 / L)
  anything else                                               ``FAEError``

  (*) a free joint reads the world height L. A planar root slide reads the displacement from the XML pose, so it reads 0, not L.

s_G is at least ``XML_NORM_FLOORS`` of its kind. The home pose is ``graph.params["home_qpos"]`` (nq numbers) if the graph has it, the repo's home
pose for a graph with the kinematics of one of its three bodies (Ant's ankles stand at 1 rad), and qpos0 = 0 otherwise; when 0 is outside a
joint's limits and nothing else is known, the graph is refused. An Ant of any other kinematics has to state its home pose, whatever its limits:
Ants do not stand at qpos0, so 0 would be a silent error. Training, DAgger, v3's rollouts and replay, and the export
(W1 / s_G, b1 - (W1 / s_G) c_G) all read the same (c_G, s_G); teachers keep their own (mu, sigma). Under ``xml_physics``
``Checkpoint.decode(z_sem, G)`` accepts any ``MorphologyGraph``: no policy and no rollout of that body is needed.

``use_z_res_prior_only`` marks checkpoints of general_fae_v3_rl's ``graph_prior`` mode: every decode, Test A included, takes z_res_prior(G) for z_res.

How D depends on the number of ports and limbs of a body (stage 2). Each default is the original decoder, operation by operation
--------------------------------------------------------------------------------------------------------------------------------
  port_center_mode  body_mean      LayerNorm(x - mean of x over the body's ports of that direction): a limb more or less moves every other token
                    token_ln       LayerNorm(x)
                    fixed_ref      LayerNorm(x - obs_ref), LayerNorm(x - act_ref): two constant vectors of length ``dec_dim``, computed once by
                                   ``port_references`` from the training bodies and stored in the configuration, hence in every checkpoint
  w1_scale_mode     inv_sqrt_obs   W1 / sqrt(O)
                    fixed_ref_obs  W1 / sqrt(w1_ref_obs), the same gain per observation on every body
  gate_mode         graph          1 + tanh(A g(G))
                    ones           1
They enter the templates only, so the rollouts, the fold and the export need no case distinction. The parameter tree is the same in all modes
(``ones`` keeps the unused matrix A), so a decoder of one mode can start from the parameters of another. ``port_references`` and these modes see a
port's embedding after message passing, which itself still averages over the children of a node.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import pickle
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict
from scipy.spatial.transform import Rotation

from . import general_encoder_screen as S
from . import general_zoo_env as E
from . import general_zoo_train as T
from . import general_zoo_v2 as V
from . import wall2_rl_3body as W
from .schema import MorphologyGraph, atomic_write_bytes, atomic_write_json

CKPT_FORMAT = "policy-codec/general-fae-ckpt-v1"
RESUME_FORMAT = "policy-codec/general-fae-resume-v1"
MODES = ("autodecoder", "fae")
TRAIN_SEEDS = (0, 1)
PARITY_TOL = 1e-6
PARITY_TOL_F32 = 1e-3                                                        # templates (absolute) and logits (relative)
FLOAT32_ACTION_PARITY_TOL = 5e-5                                             # tanh actions, absolute
SIGMA_FLOOR = 1e-4
MAX_ENCODE_CHUNK = 32
MODULATION_INIT = 1e-2
MAX_RANK = 64
EVAL_SPLITS = ("heldout", "dev", "seen_unseen_seed", "train_fit", "sealed")
V2_EVAL_SPLITS = {"v2_val_anchor": ("v2_val_anchor",), "v2_val_continuous": ("v2_val_continuous",),
                  "v2_val_all": ("v2_val_anchor", "v2_val_continuous")}
EVAL_NAMESPACE = "general_fae_eval"
SOURCE_INPUT_MODES = ("full", "raw_weights_only", "stats_only", "folded_physical")
TARGET_NORM_MODES = ("pooled", "xml_physics")
PORT_CENTER_MODES, W1_SCALE_MODES, GATE_MODES = ("body_mean", "token_ln", "fixed_ref"), ("inv_sqrt_obs", "fixed_ref_obs"), ("graph", "ones")
# smallest s_G of ``xml_physics`` per kind of observation port, in the port's physical unit (m, rad, m/s, rad/s)
XML_NORM_FLOORS = {"joint_angle": 0.05, "joint_rate": 0.1, "root_height": 0.05, "root_orientation": 0.05, "root_linear_velocity": 0.1,
                   "root_angular_velocity": 0.1}
DIRECTIONS = tuple((a, b) for a in E.BODIES for b in E.BODIES if a != b)
SWAP = ("ice", "grip")
RESUME_NAME, CKPT_NAME, LOG_NAME = "resume_state.pkl", "ckpt.json", "log.jsonl"


class FAEError(T.ZooError):
    """Fail-closed refusal."""


# ====================================================================== regimes and training actors of both zoos

# 18 of the 42 continuous regimes: 6 with one axis, 6 with two, 6 with three to five, one per objective in each group. Chosen once
# from the catalog alone: per group the choices whose axis counts are closest to the group's own (6/14 of them), then over the
# three groups the one whose mean and standard deviation of regime_vec are closest to those of all 42.
CONTINUOUS_108 = ("v2_c00", "v2_c02", "v2_c04", "v2_c06", "v2_c09", "v2_c10", "v2_c14", "v2_c16", "v2_c20", "v2_c22", "v2_c23", "v2_c25",
                  "v2_c28", "v2_c31", "v2_c33", "v2_c34", "v2_c35", "v2_c39")
_CONTINUOUS_IDS = tuple(r.regime_id for r in V.CONTINUOUS)
V2_ARMS = {"all": {"v2_anchor": V.ANCHORS, "v2_continuous": _CONTINUOUS_IDS}, "anchor_only": {"v2_anchor": V.ANCHORS},
           "continuous_108": {"v2_continuous": CONTINUOUS_108}}
# source of a training policy -> (regimes, seeds). Nothing else is ever trained on.
TRAIN_RULES = {"train_fit": (E.SPLITS["train"], TRAIN_SEEDS), "v2_anchor": (V.ANCHORS, V.ANCHOR_TRAIN_SEEDS),
               "v2_continuous": (_CONTINUOUS_IDS, V.CONTINUOUS_SEEDS)}
ALL_TRAIN_SEEDS = TRAIN_SEEDS + V.ANCHOR_TRAIN_SEEDS


def regime_spec(regime: str) -> E.RegimeSpec:
    """The simulator's regime of either zoo; ``split`` is "train" for training regimes only."""
    if regime in E.REGIMES:
        return E.REGIMES[regime]
    if regime not in V.REGIMES:
        raise FAEError(f"unknown regime {regime!r}")
    return V.get_spec(regime)


def effective_friction(regime: str) -> float:
    """Sliding friction of a regime of either zoo. The compiled models have this value on the floor and on every contacting geom
    (``general_zoo_env.verify_compiled_physics``), and MuJoCo takes the larger of the two, so it is the friction of the contact."""
    return float(regime_spec(regime).mu)


def parse_friction_rule(text: str) -> dict[str, float]:
    """{body: threshold} of "walker:0.70" or "walker:0.70,ant:0.30"; {} of ""."""
    out: dict[str, float] = {}
    for item in filter(None, (x.strip() for x in text.split(","))):
        family, _, value = item.partition(":")
        try:
            x = float(value)
        except ValueError:
            x = math.nan
        if family not in E.BODIES or family in out or not 0.0 < x < math.inf:
            raise FAEError(f"friction rule {text!r}: expected FAMILY:THRESHOLD[,...] with FAMILY in {E.BODIES}, each at most once, threshold > 0")
        out[family] = x
    return out


def friction_excluded(family: str, regime: str, rule: dict[str, float]) -> bool:
    """Strictly below the body's threshold; a regime exactly at it is allowed."""
    return family in rule and effective_friction(regime) < rule[family]


def regime_coordinates(regime: str) -> tuple[str, np.ndarray]:
    """(objective, normalized 7-vector) in the regime space of ``general_zoo_v2``, for both zoos."""
    return V.from_v1(E.REGIMES[regime]) if regime in E.REGIMES else (regime_spec(regime).reward, np.array(V.REGIMES[regime].vec))


def near_regimes(regimes: list[str], dist: float) -> np.ndarray:
    """(R, R) bool: different regimes with the same objective and an L-inf distance below ``dist``."""
    obj, vec = zip(*map(regime_coordinates, regimes))
    far = np.abs(np.array(vec)[:, None] - np.array(vec)[None]).max(-1)
    return (np.array(obj)[:, None] == np.array(obj)[None]) & (far < dist) & ~np.eye(len(regimes), dtype=bool)


# ====================================================================== configuration

@dataclass(frozen=True)
class FAEConfig:
    mode: str = "fae"
    seed: int = 0
    # latent
    latent_dim: int = 128
    sem_dim: int = 24
    # encoder
    enc_dim: int = 128
    enc_layers: int = 3
    enc_heads: int = 8
    enc_edge: int = 32
    enc_queries: int = 16
    # decoder
    dec_dim: int = 64
    dec_mp_steps: int = W.NUM_MP_STEPS
    dec_head: int = 128
    width: int = 256
    rank: int = 32
    z_res_dropout: float = 0.5
    # optimization
    steps: int = 50_000
    learning_rate: float = 3e-4
    warmup: int = 500
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    enc_dropout: float = 0.0             # residual branches of E, training loss only
    enc_weight_decay: float | None = None    # AdamW decay of E's parameters; None: weight_decay
    regimes_per_batch: int = 6
    seeds_per_regime: int = 2
    label_blind_sampler: bool = False    # policies_per_body uniform draws per body; no regime label is read
    states_per_policy: int = 256
    lambda_j: float = 0.1
    # collapse control and cross-body terms
    vicreg_var: float = 0.1
    vicreg_cov: float = 0.01
    cross_body_weight: float = 0.0
    coral_weight: float = 1.0            # relative to InfoNCE
    nce_temperature: float = 0.1
    nce_exclude_dist: float = 0.20       # same objective and closer than this in regime space: not a negative
    wta_weight: float = 0.0
    wta_states: int = 64
    # states
    offline_warmstart_steps: int = 5_000
    dagger_every: int = 1_000            # 0: never
    dagger_envs: int = 4                 # per policy and source
    dagger_seconds: float = 4.0
    dagger_chunk_size: int = 32          # policies simulated (and encoded) at once; memory only, the draws do not depend on it
    dagger_keep: int = 512               # states kept per policy, source and refresh
    ring_capacity: int = 2_048
    perturb_pool: int = 4                # perturbed physics variants per training regime
    # what E reads of an actor, and which training actors are left out (module docstring)
    source_input_mode: str = "full"
    exclude_family_friction_below: str = ""      # "walker:0.70": no Walker actor, and no Walker simulation, with friction < 0.70
    # the coordinates D works in, and what it gets for z_res (module docstring)
    target_norm_mode: str = "pooled"
    use_z_res_prior_only: bool = False           # set by general_fae_v3_rl in its checkpoints; not a training option here
    # how D depends on a body's number of ports (module docstring); the defaults are the original decoder
    port_center_mode: str = "body_mean"
    w1_scale_mode: str = "inv_sqrt_obs"
    gate_mode: str = "graph"
    w1_ref_obs: float = 17.0
    obs_ref: tuple[float, ...] = ()              # fixed_ref only: dec_dim numbers each
    act_ref: tuple[float, ...] = ()

    def __post_init__(self):
        for k in ("obs_ref", "act_ref"):
            object.__setattr__(self, k, tuple(float(x) for x in getattr(self, k)))                                   # a list when read from JSON
        for k, modes in (("port_center_mode", PORT_CENTER_MODES), ("w1_scale_mode", W1_SCALE_MODES), ("gate_mode", GATE_MODES)):
            if getattr(self, k) not in modes:
                raise FAEError(f"{k} {getattr(self, k)!r} not in {modes}")
        want = self.dec_dim if self.port_center_mode == "fixed_ref" else 0
        if any(len(r) != want or not all(map(math.isfinite, r)) for r in (self.obs_ref, self.act_ref)) or not 0.0 < self.w1_ref_obs < math.inf:
            raise FAEError(f"port_center_mode {self.port_center_mode}: obs_ref and act_ref must be {want} finite numbers each (port_references), and w1_ref_obs > 0")
        ok = (self.mode in MODES and 0 < self.sem_dim < self.latent_dim and 1 <= self.rank <= MAX_RANK
              and self.enc_dim % self.enc_heads == 0 and 0.0 <= self.z_res_dropout <= 1.0 and self.steps >= 1
              and self.states_per_policy >= 4 and self.regimes_per_batch >= 2 and self.seeds_per_regime >= 1
              and 1 <= self.wta_states <= self.states_per_policy and self.dagger_keep <= self.ring_capacity
              and self.dagger_chunk_size >= 1
              and min(self.cross_body_weight, self.wta_weight, self.lambda_j, self.dagger_every, self.nce_exclude_dist) >= 0
              and 0.0 <= self.enc_dropout < 1.0 and (self.enc_weight_decay is None or self.enc_weight_decay >= 0))
        if not ok:
            raise FAEError(f"invalid configuration {self}")
        if self.source_input_mode not in SOURCE_INPUT_MODES:
            raise FAEError(f"source_input_mode {self.source_input_mode!r} not in {SOURCE_INPUT_MODES}")
        if self.target_norm_mode not in TARGET_NORM_MODES:
            raise FAEError(f"target_norm_mode {self.target_norm_mode!r} not in {TARGET_NORM_MODES}")
        parse_friction_rule(self.exclude_family_friction_below)
        if self.mode == "autodecoder" and self.use_z_res_prior_only:
            raise FAEError("use_z_res_prior_only belongs to checkpoints with an encoder")
        if self.mode == "autodecoder" and self.source_input_mode != "full":
            raise FAEError("autodecoder mode has no encoder input to restrict")
        if self.mode == "autodecoder" and (self.cross_body_weight or self.wta_weight):
            raise FAEError("autodecoder mode measures same-body decoder capacity; the cross-body weights must be 0")
        if self.mode == "autodecoder" and (self.enc_dropout or self.enc_weight_decay is not None):
            raise FAEError("autodecoder mode has no encoder to regularize")
        if self.label_blind_sampler and self.wta_weight:
            raise FAEError("WTA pairs batch slots by regime; with label_blind_sampler its weight must be 0")

    @property
    def policies_per_body(self) -> int:
        return self.regimes_per_batch * self.seeds_per_regime

    @property
    def res_dim(self) -> int:
        return self.latent_dim - self.sem_dim

    def architecture(self) -> "FAEConfig":
        """The fields that define E and D, everything else at its default: the key of the compiled codec functions."""
        return FAEConfig(**{k: v for k, v in asdict(self).items() if k in ARCHITECTURE})


LATER_FIELDS = ("enc_dropout", "enc_weight_decay", "nce_exclude_dist", "dagger_chunk_size", "source_input_mode",
                "exclude_family_friction_below", "target_norm_mode", "use_z_res_prior_only", "port_center_mode", "w1_scale_mode", "gate_mode",
                "w1_ref_obs", "obs_ref", "act_ref")      # added after the first runs; defaults change nothing
ARCHITECTURE = ("latent_dim", "sem_dim", "enc_dim", "enc_layers", "enc_heads", "enc_edge", "enc_queries", "dec_dim", "dec_mp_steps",
                "dec_head", "width", "rank", "port_center_mode", "w1_scale_mode", "gate_mode", "w1_ref_obs", "obs_ref", "act_ref")
TINY = dict(latent_dim=12, sem_dim=4, enc_dim=8, enc_layers=1, enc_heads=2, enc_edge=4, enc_queries=4, dec_dim=16, dec_mp_steps=3, dec_head=16,
            width=32, rank=4, regimes_per_batch=2, states_per_policy=16, wta_states=8, dagger_keep=16, ring_capacity=64,
            dagger_envs=1, dagger_seconds=0.2, perturb_pool=1, warmup=1)
SMOKE = dict(TINY, steps=20, offline_warmstart_steps=10, dagger_every=5)


# ====================================================================== public-graph features of the encoder

RHO_CLASSES = S.RELATIONS + ("self", "same_limb", "other_limb", "torso")
OBS_TYPES = S.OBS_GROUPS + ("other",)


def _nominal_pose(g: MorphologyGraph) -> tuple[dict, dict]:
    """({joint: (axis, anchor)}, {body index: (position, position of the body's own end point)}) in the root frame, at the
    joint angles closest to zero: the pose ``general_encoder_screen`` takes its directions from."""
    pos, rot, joints, end = {}, {}, {}, {}
    for i, b in enumerate(g.bodies):
        if b.parent < 0:
            pos[i], rot[i] = np.zeros(3), Rotation.identity()
            continue
        R, p = rot[b.parent] * Rotation.from_quat(np.roll(b.local_quat, -1)), pos[b.parent] + rot[b.parent].apply(b.local_pos)
        for j in (g.joints[k] for k in b.joints):
            anchor = p + R.apply(j.local_pos)
            joints[j.name] = (R.apply(j.axis), anchor)
            R = R * Rotation.from_rotvec(np.asarray(j.axis) * (np.clip(0.0, *j.range) if j.limited else 0.0))
            p = anchor - R.apply(j.local_pos)
        pos[i], rot[i] = p, R
        end[i] = (p, p + R.apply(b.local_pos))
    return joints, end


def encoder_statics(g: MorphologyGraph, dtype=np.float32) -> dict[str, np.ndarray]:
    """Static encoder inputs of a body from ``G`` alone: ``xi`` (K, O) canonical probes, ``act_key`` (A, 10), ``obs_type`` (O, 8)
    and ``rho`` (N, N, F), N = A + O with the act tokens first. Port names are used to look joints up, never as a feature."""
    b, h0 = S.body_ports(g), float(g.params["nominal_height"])
    limb, order, _ = S._limb_geometry(g)
    pose, end = _nominal_pose(g)
    joints = {j.name: j for j in g.joints}
    parent = [x.parent for x in g.bodies]

    def subtree(i):
        return [i] + [k for c, p in enumerate(parent) if p == i for k in subtree(c)]

    total = sum(x.mass for x in g.bodies)
    tip = {l: end[max((joints[n].body for n in limb if limb[n] == l), key=lambda i: len(_path(parent, i)))][1]
           for l in set(limb.values())}
    key = []
    for a, p in enumerate(g.act_ports):
        axis, anchor = pose[p.target]
        key.append([order[p.target] / 2.0, np.linalg.norm(tip[limb[p.target]] - anchor) / h0, *(b.act_dir[a] * axis), *(anchor / h0),
                    np.log(b.gear[a] / b.gear.mean()), sum(g.bodies[k].mass for k in subtree(joints[p.target].body)) / total])

    # every token: (limb or None for the torso, joints from the root, canonical axis)
    def token(p, sign):
        if p.target in limb:
            return limb[p.target], order[p.target] + 1, sign * pose[p.target][0]
        if p.quantity in ("joint_pos", "joint_vel"):                       # planar root
            return None, 0, sign * np.asarray(joints[p.target].axis, float)
        k = p.axis - 1 if p.quantity == "root_quat" else p.axis
        return None, 0, sign * (np.arange(3) == k).astype(float)

    tok = [token(p, s) for p, s in zip(g.act_ports, b.act_dir)] + [token(p, s) for p, s in zip(g.obs_ports, b.obs_dir)]
    A, N = g.act_dim, len(tok)
    rho = np.zeros((N, N, 4 + len(RHO_CLASSES) + 6))
    for i, (li, di, ai) in enumerate(tok):
        for j, (lj, dj, aj) in enumerate(tok):
            if (i < A) != (j < A):
                name = b.relation[min(i, j), max(i, j) - A]
            else:
                name = "self" if i == j else "torso" if li is None or lj is None else "same_limb" if li == lj else "other_limb"
            rho[i, j, 2 * (i >= A) + (j >= A)] = 1.0
            rho[i, j, 4 + RHO_CLASSES.index(name)] = 1.0
            rho[i, j, -6:] = [(dj - di) / 3.0, (abs(dj - di) if li == lj else di + dj) / 3.0, *aj, float(ai @ aj)]
    xi = S.natural_probe_bank(b) * b.obs_dir
    out = {"xi": xi, "act_key": np.array(key), "obs_type": np.array([[g_ == t for t in OBS_TYPES] for g_ in b.obs_group]), "rho": rho}
    return {k: np.asarray(v, dtype) for k, v in out.items()}


def _path(parent: list[int], i: int) -> list[int]:
    out = [i]
    while parent[out[-1]] >= 0:
        out.append(parent[out[-1]])
    return out


def decoder_rounds(g: MorphologyGraph) -> int:
    """Message-passing rounds that D needs on a graph. Refuses a graph with ports that D cannot tell apart."""
    min_rounds = W.depth_report(g)["actuator_to_branch_origin"]
    if any(len(set(v)) != len(v) for v in W._structural_ids(g, min_rounds).values()):
        raise FAEError(f"{g.family}: two ports of the graph are indistinguishable to the decoder")
    return min_rounds


@functools.lru_cache(maxsize=None)
def public_body(family: str) -> dict:
    """Graph, typed ports and relative gear of a nominal body (read-only)."""
    g = E.build_public_graph(family)
    b = S.body_ports(g)
    return {"min_rounds": decoder_rounds(g), "graph": g, "ports": b, "gear": b.gear / b.gear.mean(), "sha256": E.public_graph_sha256(g)}


def fold_raw(raw: dict) -> dict[str, np.ndarray]:
    """``actor_raw`` arrays -> the weights on physical observations: W1 / sigma, b1 - (W1 / sigma) mu, as ``general_zoo_train`` exports them."""
    W1 = raw["W1"] / raw["sigma"]
    return {**{k: raw[k] for k in T.WEIGHT_KEYS}, "W1": W1, "b1": raw["b1"] - W1 @ raw["mu"]}


@functools.lru_cache(maxsize=None)
def physical_probes(family: str) -> np.ndarray:
    """(64, O) physical observations of ``folded_physical``: a function of the nominal body alone (read-only)."""
    out = S.physical_probe_bank(public_body(family)["ports"], S.nominal_home_obs(family))
    out.setflags(write=False)
    return out


def fingerprint(raw: dict, family: str | dict, mode: str = "full") -> dict[str, np.ndarray]:
    """What E reads of one actor, float64: ``u`` (K, A), ``gamma`` (K, A, O), ``sat`` (A,), ``mu`` (O,), ``log_sigma`` (O,), all in
    canonical directions and body units. ``raw``: the arrays of ``actor_raw.npz`` and nothing else. ``mode``: one of
    ``SOURCE_INPUT_MODES``; the parts that a mode withholds are zero. ``family``: a nominal body, or the ``public_body``-like dict of any other
    one, with its ``physical_probes`` under "probes"."""
    if set(raw) != {*T.WEIGHT_KEYS, "mu", "sigma"}:
        raise FAEError(f"the encoder reads exactly the raw weight arrays, got {sorted(raw)}")
    if mode not in SOURCE_INPUT_MODES:
        raise FAEError(f"source_input_mode {mode!r} not in {SOURCE_INPUT_MODES}")
    raw = {k: np.asarray(v, np.float64) for k, v in raw.items()}
    pub = public_body(family) if isinstance(family, str) else family
    b = pub["ports"]
    if mode == "folded_physical":
        u, J = S.mlp_logits_and_jacobian(fold_raw(raw), physical_probes(family) if isinstance(family, str) else pub["probes"])
        J = J * (b.obs_unit / b.obs_scale)                                           # per body unit: dimensionless, like one per sigma
    else:
        u, J = S.mlp_logits_and_jacobian(raw, S.natural_probe_bank(b))
    out = {"u": u * b.act_dir, "gamma": J * (pub["gear"] * b.act_dir)[:, None] * b.obs_dir, "sat": (np.abs(np.tanh(u)) > S.SATURATED).mean(0),
           "mu": b.obs_dir * b.obs_scale * raw["mu"] / b.obs_unit,
           "log_sigma": np.log(np.maximum(b.obs_scale * raw["sigma"] / b.obs_unit, SIGMA_FLOOR))}
    withheld = {"full": (), "stats_only": ("u", "gamma", "sat")}.get(mode, ("mu", "log_sigma"))
    return {k: np.zeros_like(v) if k in withheld else v for k, v in out.items()}


# ====================================================================== target coordinates from the XML alone

def _root_axis(g: MorphologyGraph, j) -> np.ndarray:
    return Rotation.from_quat(np.roll(g.bodies[j.body].local_quat, -1)).apply(j.axis)


def xml_port_kind(g: MorphologyGraph, p) -> str:
    """The row of the module docstring's table (a key of ``XML_NORM_FLOORS``) that an observation port belongs to."""
    j = next((j for j in g.joints if j.name == p.target), None) if (p.direction, p.target_kind) == ("obs", "joint") else None
    if j is not None and p.order == int(p.quantity.endswith("_vel")) and p.scale and p.sign:
        root, rate = g.bodies[j.body].parent < 0, p.order == 1
        if j.joint_type == "free":
            kind = {"root_quat": "root_orientation", "root_lin_vel": "root_linear_velocity", "root_ang_vel": "root_angular_velocity",
                    "root_pos": "root_height" if p.axis == 2 else None}.get(p.quantity)
        elif p.quantity not in ("joint_pos", "joint_vel"):
            kind = None
        elif j.joint_type == "hinge":
            kind = ("root_angular_velocity" if rate else "root_orientation") if root else "joint_rate" if rate else "joint_angle" if j.limited else None
        elif j.joint_type == "slide" and root:
            kind = "root_linear_velocity" if rate else "root_height" if abs(_root_axis(g, j)[2]) > 0.5 else None
        else:
            kind = None
        if kind:
            return kind
    raise FAEError(f"{g.family}: no XML normalization rule for the observation port {p.name!r} ({p.quantity} of {p.target_kind} {p.target!r}"
                   + (f", {'limited' if j.limited else 'unlimited'} {j.joint_type}" if j else "") + ")")


def _kinematics(g: MorphologyGraph) -> tuple:
    """All of a graph that a home pose depends on: no masses, gears, gravity or port order."""
    return ([(b.name, b.parent, b.local_pos, b.local_quat, b.joints) for b in g.bodies],
            [(j.name, j.body, j.joint_type, j.axis, j.local_pos, j.limited, j.range, j.qpos_adr) for j in g.joints])


def _home_qpos(g: MorphologyGraph) -> np.ndarray | None:
    """The home pose that a graph states, or that this repo defines for its kinematics; None: qpos0. Refuses an Ant with neither."""
    if "home_qpos" in g.params:
        q = np.asarray(g.params["home_qpos"], np.float64)
        n = sum({"free": 7, "ball": 4}.get(j.joint_type, 1) for j in g.joints)
        if q.shape != (n,) or not np.isfinite(q).all():
            raise FAEError(f"{g.family}: home_qpos must be {n} finite numbers")
        return q
    if g.family in E.BODIES and _kinematics(g) == _kinematics(public_body(g.family)["graph"]):
        return E.nominal_body(g.family).home
    if g.family == "ant":                                                        # its ankles stand bent: qpos0 is wrong even where the limits allow it
        raise FAEError('ant: the graph is not the nominal Ant and does not state its standing pose; set graph.params["home_qpos"]')
    return None


def xml_target_norm(graph_or_family: MorphologyGraph | str) -> tuple[np.ndarray, np.ndarray]:
    """(c_G, s_G), float64, one value per observation port, by the table in the module docstring. A pure function of the nominal body: it takes
    no regime, no policy and no state, and does not read the gravity of the graph."""
    if isinstance(graph_or_family, str) and graph_or_family not in E.BODIES:
        raise FAEError(f"unknown body {graph_or_family!r}; pass its MorphologyGraph")
    g = public_body(graph_or_family)["graph"] if isinstance(graph_or_family, str) else graph_or_family
    root, home, joints = next(b for b in g.bodies if b.parent < 0), _home_qpos(g), {j.name: j for j in g.joints}
    L = float(g.params.get("nominal_height", root.local_pos[2]))
    if not 0.0 < L < math.inf:
        raise FAEError(f"{g.family}: the nominal standing height is {L}")
    length = max(L, XML_NORM_FLOORS["root_height"])
    speed, rate, centre, scale = math.sqrt(E.G0 * length), math.sqrt(E.G0 / length), [], []
    for p in g.obs_ports:
        kind, j = xml_port_kind(g, p), joints[p.target]
        half = (j.range[1] - j.range[0]) / 2 if j.limited else 1.0
        if not 0.0 < half < math.inf:
            raise FAEError(f"{g.family}: joint {j.name} has the empty or unbounded range {j.range}")
        c, s = {"joint_angle": (0.0, half), "joint_rate": (0.0, rate), "root_height": (L, L), "root_orientation": (0.0, half),
                "root_linear_velocity": (0.0, speed), "root_angular_velocity": (0.0, rate)}[kind]
        if kind == "joint_angle":
            c = 0.0 if home is None else float(home[j.qpos_adr])
            if not j.range[0] - 1e-6 <= c <= j.range[1] + 1e-6:
                raise FAEError(f"{g.family}: the home angle {c:g} of joint {j.name} is outside its limits {j.range}; state the body's standing pose in "
                               'graph.params["home_qpos"]')
        elif kind == "root_height" and j.joint_type == "slide":
            c = (L - root.local_pos[2]) / _root_axis(g, j)[2] if home is None else float(home[j.qpos_adr])
        centre.append(c / (p.sign * p.scale))                                    # physical value = sign * scale * port value
        scale.append(max(s, XML_NORM_FLOORS[kind]) / abs(p.sign * p.scale))
    return np.array(centre), np.array(scale)


def target_norm_for_graph(graph: MorphologyGraph | str, mode: str, ckpt_norm: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(c_G, s_G) of a target body. ``xml_physics``: from the graph alone, whether or not ``ckpt_norm`` knows the body. ``pooled``: the entry
    of ``ckpt_norm``, which belongs to the public graph of that family and to no variant of it."""
    if mode == "xml_physics":
        return xml_target_norm(graph)
    if mode != "pooled":
        raise FAEError(f"target_norm_mode {mode!r} not in {TARGET_NORM_MODES}")
    family = graph if isinstance(graph, str) else graph.family
    if family not in (ckpt_norm or {}) or (graph is not family and E.public_graph_sha256(graph) != public_body(family)["sha256"]):
        raise FAEError(f"{family}: no training policy of this body, so it has no pooled normalizer (target_norm_mode xml_physics needs none)")
    return ckpt_norm[family]


# ====================================================================== encoder

def _symlog(x):
    return jnp.sign(x) * jnp.log1p(jnp.abs(x))


class RelationalJacobianEncoder(nn.Module):
    cfg: FAEConfig

    @nn.compact
    def __call__(self, fp: dict, st: dict, dropout: float = 0.0):
        """``fp``: stacked fingerprints (P, ...); ``st``: ``encoder_statics``. Returns z (P, latent_dim) = [z_sem | z_res].
        ``dropout`` is passed by the training loss only (it needs the "dropout" rng); the default is deterministic."""
        c = self.cfg
        d, h, (P, K, A), O = c.enc_dim, c.enc_heads, fp["u"].shape, fp["mu"].shape[-1]
        N, dh = A + O, d // h
        drop = lambda x, name: nn.Dropout(dropout, deterministic=False, name=f"drop_{name}")(x) if dropout else x  # noqa: E731

        def centred(x, name):                                   # static port identity, relative to the body's average port
            y = nn.Dense(d, name=f"{name}_2")(nn.gelu(nn.Dense(d, name=f"{name}_1")(x)))
            return nn.LayerNorm(name=f"{name}_norm")(y - y.mean(0))

        act = jnp.stack([_symlog(fp["u"]), jnp.broadcast_to(fp["sat"][:, None], (P, K, A))], -1)
        obs = jnp.stack([jnp.broadcast_to(st["xi"], (P, K, O)), jnp.broadcast_to(fp["mu"][:, None], (P, K, O)),
                         jnp.broadcast_to(fp["log_sigma"][:, None], (P, K, O))], -1)
        x = jnp.concatenate([nn.Dense(d, name="act_in")(act) + centred(st["act_key"], "act_static"),
                             nn.Dense(d, name="obs_in")(obs) + centred(st["obs_type"], "obs_static")], 2)         # (P, K, N, d)
        gamma = _symlog(fp["gamma"])
        edge = jnp.zeros((P, K, N, N), gamma.dtype).at[:, :, :A, A:].set(gamma).at[:, :, A:, :A].set(jnp.swapaxes(gamma, 2, 3))[..., None]

        def layer(_, x, edge, rho, l):
            y = nn.LayerNorm(name=f"att_norm_{l}")(x)
            q, k, v = (nn.Dense(d, use_bias=False, name=f"{n}_{l}")(y).reshape(P, K, N, h, dh) for n in "qkv")
            bias = nn.Dense(h, use_bias=False, name=f"w_att_gamma_{l}")(edge) + nn.Dense(h, use_bias=False, name=f"w_att_rho_{l}")(rho)
            e = nn.gelu(nn.Dense(c.enc_edge, name=f"edge_gamma_{l}")(edge) + nn.Dense(c.enc_edge, use_bias=False, name=f"edge_rho_{l}")(rho))
            gain = 1.0 + jnp.tanh(nn.Dense(h, name=f"edge_out_{l}")(e))                                              # (P, K, N, N, h)
            att = nn.softmax(jnp.einsum("pkihd,pkjhd->pkijh", q, k) / math.sqrt(dh) + bias, axis=3)
            x = x + drop(nn.Dense(d, name=f"att_out_{l}")(jnp.einsum("pkijh,pkjhd->pkihd", att * gain, v).reshape(P, K, N, d)), f"att_{l}")
            y = nn.LayerNorm(name=f"ff_norm_{l}")(x)
            return x + drop(nn.Dense(d, name=f"ff_out_{l}")(nn.gelu(nn.Dense(2 * d, name=f"ff_in_{l}")(y))), f"ff_{l}")

        # rematerialized: the backward pass holds the (P, K, N, N, .) edge tensors of one layer at a time, not of all
        for l in range(c.enc_layers):
            x = nn.remat(layer, static_argnums=(4,))(self, x, edge, st["rho"], l)
        # ---- Perceiver readout over all act tokens and one pooled obs token per probe
        kind = self.param("token_kind", nn.initializers.normal(0.02), (2, d))
        mem = jnp.concatenate([x[:, :, :A] + kind[0], x[:, :, A:].mean(2, keepdims=True) + kind[1]], 2).reshape(P, K * (A + 1), d)
        mem, M = nn.LayerNorm(name="read_norm")(mem), c.enc_queries
        query = self.param("queries", nn.initializers.normal(1.0), (M, d))
        q = nn.Dense(d, use_bias=False, name="read_q")(query).reshape(M, h, dh)
        k, v = (nn.Dense(d, use_bias=False, name=f"read_{n}")(mem).reshape(P, -1, h, dh) for n in "kv")
        att = nn.softmax(jnp.einsum("mhd,pjhd->pmjh", q, k) / math.sqrt(dh), axis=2)
        y = query + drop(nn.Dense(d, name="read_out")(jnp.einsum("pmjh,pjhd->pmhd", att, v).reshape(P, M, d)), "read")
        y = y + drop(nn.Dense(d, name="read_ff_out")(nn.gelu(nn.Dense(2 * d, name="read_ff_in")(nn.LayerNorm(name="read_ff_norm")(y)))), "read_ff")
        return nn.Dense(c.latent_dim, name="to_z")(nn.LayerNorm(name="z_norm")(y).reshape(P, M * d))


# ====================================================================== decoder

def _fan_in_uniform(fan_in):
    lim = math.sqrt(3.0 / fan_in)
    return lambda key, shape, dtype=jnp.float32: jax.random.uniform(key, shape, dtype, -lim, lim)


def center_ports(x, mode: str, ref):
    """Port embeddings (ports, dec_dim) before their LayerNorm, by ``port_center_mode``."""
    return x - x.mean(0) if mode == "body_mean" else x if mode == "token_ln" else x - jnp.asarray(ref, x.dtype)


class GeneralGraphDecoder(nn.Module):
    cfg: FAEConfig

    @nn.compact
    def __call__(self, G: dict) -> dict:
        """Templates of one body from ``wall2_rl_3body.graph_arrays(G_B)``; ``W.actor_logits(T, y, z)`` evaluates them and
        ``W.fold_templates(T, z)`` multiplies them out. ``T["z_res_prior"]`` is the body's learned stand-in for z_res."""
        c = self.cfg
        d, H, r, dz = c.dec_dim, c.width, c.rank, c.latent_dim
        zeros, small = nn.initializers.zeros, nn.initializers.normal(MODULATION_INIT)
        zd = functools.partial(nn.Dense, kernel_init=zeros)

        def mlp(name):
            return nn.Sequential([nn.Dense(d), nn.gelu, nn.Dense(d)], name=name)

        h = mlp("node_embed")(G["node_feat"])
        N, par, hp = h.shape[0], G["parent"], G["has_parent"][:, None]
        n_child = jnp.maximum(jax.ops.segment_sum(hp, par, N), 1.0)
        for k in range(c.dec_mp_steps):
            down = nn.Dense(d, name=f"msg_parent_{k}")(h)[par] * hp
            up = jax.ops.segment_sum(nn.Dense(d, name=f"msg_child_{k}")(h) * hp, par, N) / n_child
            h = h + mlp(f"update_{k}")(nn.LayerNorm(name=f"update_norm_{k}")(jnp.concatenate([h, down, up], -1)))
        ty = G["node_feat"][:, :3]
        g = nn.Dense(d, name="pool")(((ty.T @ h) / jnp.maximum(ty.sum(0), 1.0)[:, None]).reshape(-1))
        port = mlp("port_embed")

        def port_tokens(way):
            x = port(jnp.concatenate([h[G[f"{way}_attach"]], G[f"{way}_feat"], G[f"{way}_tag"]], -1))
            return nn.LayerNorm(name=f"port_norm_{way}")(center_ports(x, c.port_center_mode, c.obs_ref if way == "in" else c.act_ref))

        def trunk(x, name):
            y = nn.Dense(c.dec_head, name=f"{name}_token")(x) + \
                zd(c.dec_head, use_bias=False, name=f"{name}_g")(nn.LayerNorm(name=f"{name}_norm_g")(g))
            return nn.LayerNorm(name=f"{name}_norm")(jnp.tanh(y))

        ho, ha, p = trunk(port_tokens("in"), "phi_obs"), trunk(port_tokens("out"), "phi_act"), self.param
        act = lambda n, name, **kw: nn.Dense(n, name=f"phi_act_{name}", **kw)(ha).T  # noqa: E731
        fan_in = ho.shape[0] if c.w1_scale_mode == "inv_sqrt_obs" else c.w1_ref_obs
        gate = lambda: 1.0 + jnp.tanh(zd(dz, use_bias=False, name="A")(g))  # noqa: E731
        return {"W1": nn.Dense(H, name="phi_obs_W1")(ho) / math.sqrt(fan_in), "W3": act(H, "W3") / math.sqrt(H),
                "b3": act(1, "b3", kernel_init=zeros)[0], "V3": act(r, "V3") / math.sqrt(r),
                "Bm3": act(dz, "Bm3", kernel_init=nn.initializers.normal(MODULATION_INIT / math.sqrt(c.dec_head))),
                "gate": gate() if c.gate_mode == "graph" else jnp.ones_like(gate()),
                "z_res_prior": nn.Dense(c.res_dim, name="z_res_prior")(nn.LayerNorm(name="prior_norm")(g)),
                "b1": p("b10", zeros, (H,)), "B1": p("B1", small, (dz, H)),
                "W2": p("W20", _fan_in_uniform(H), (H, H)), "b2": p("b20", zeros, (H,)),
                "U2": p("U2", _fan_in_uniform(H), (H, r)), "V2": p("V2", _fan_in_uniform(r), (r, H)),
                "C2": p("C2", small, (dz, r)), "Bm2": p("Bm2", small, (dz, H)),
                "U3": p("U3", _fan_in_uniform(H), (H, r)), "C3": p("C3", small, (dz, r))}


def port_references(dec_params: dict, cfg: FAEConfig, graphs: dict[str, list[MorphologyGraph]]) -> dict[str, tuple[float, ...]]:
    """{"obs_ref", "act_ref"} for ``fixed_ref``: the mean port embedding of each direction under ``dec_params``, over the ports of a graph, then over the graphs of
    a group, then over the groups (``graphs``: {group: its graphs}). Float64."""
    cfg = replace(cfg.architecture(), port_center_mode="token_ln", obs_ref=(), act_ref=())                           # the embedding does not depend on the mode

    @jax.jit
    def embeddings(p, G):
        _, aux = _codec(cfg)["dec"].apply({"params": p}, G, capture_intermediates=lambda m, _: m.name == "port_embed")
        return [x.mean(0) for x in aux["intermediates"]["port_embed"]["__call__"]]                                   # observations, then actions

    with jax.enable_x64(True):
        rows = [np.mean([np.asarray(embeddings(_f64(dec_params), W.graph_arrays(g, np.float64))) for g in own], 0) for own in graphs.values()]
    ref = np.mean(rows, 0)
    if ref.shape != (2, cfg.dec_dim) or ref.dtype != np.float64 or not np.isfinite(ref).all():
        raise FAEError("the port references are not finite float64")
    return {k: tuple(map(float, x)) for k, x in zip(("obs_ref", "act_ref"), ref)}


def dtheta_dz_norm(T_: dict):
    """Exact ||d theta' / d z||_F of one body's folded weights. They are affine in z, so it does not depend on z."""
    c2, c3 = ((T_["gate"][:, None] * T_[k]) for k in ("C2", "C3"))
    low = lambda C, U, V: jnp.einsum("kr,rs,ks->", C, (U.T @ U) * (V @ V.T), C)  # noqa: E731
    lin = sum(jnp.sum((T_["gate"][:, None] * T_[k]) ** 2) for k in ("B1", "Bm2", "Bm3"))
    return jnp.sqrt(lin + low(c2, T_["U2"], T_["V2"]) + low(c3, T_["U3"], T_["V3"]))


def mix_latent(z, prior, keep, sem_dim: int):
    """[z_sem | z_res] where ``keep``, [z_sem | z_res_prior(G)] elsewhere. ``keep``: (P,) bool."""
    return jnp.concatenate([z[..., :sem_dim], jnp.where(keep[..., None], z[..., sem_dim:], prior)], -1)


# ====================================================================== functional loss

def teacher_arrays(raw: dict, mu_b: np.ndarray, sigma_b: np.ndarray) -> dict[str, np.ndarray]:
    """An actor re-expressed on y = (s - mu_B) / sigma_B, with x = a y + c its own standardized input."""
    a, c = sigma_b / raw["sigma"], (mu_b - raw["mu"]) / raw["sigma"]
    return {"W1": raw["W1"] * a, "b1": raw["b1"] + raw["W1"] @ c, **{k: raw[k] for k in ("W2", "b2", "W3", "b3")}, "a": a, "c": c}


def teacher_logits(t: dict, y):
    """(P, S, A) from stacked teachers (P, ...) at y (P, S, O)."""
    h = jnp.tanh(jnp.einsum("psi,phi->psh", y, t["W1"]) + t["b1"][:, None])
    h = jnp.tanh(jnp.einsum("psi,phi->psh", h, t["W2"]) + t["b2"][:, None])
    return jnp.einsum("psi,phi->psh", h, t["W3"]) + t["b3"][:, None]


def sobolev_terms(T_: dict, z, t: dict, gear, y, v) -> dict:
    """Per-state (P, S) parts of L_AE for students (T_, z (P, dz)) and teachers ``t`` at y (P, S, O), direction v in x."""
    def diff(y_):
        ut, us = teacher_logits(t, y_), W.actor_logits(T_, y_, z[:, None])
        return gear * (ut - us), (ut, us)

    e, de, (ut, us) = jax.jvp(diff, (y,), (v / t["a"][:, None],), has_aux=True)
    x = jnp.clip(y * t["a"][:, None] + t["c"][:, None], -5.0, 5.0)
    return {"w": jnp.exp(-jnp.sum(x * x, -1) / (2 * y.shape[-1])), "value": jnp.sum(e * e, -1), "jvp": jnp.sum(de * de, -1),
            "action": jnp.mean((jnp.tanh(ut) - jnp.tanh(us)) ** 2, -1)}


def ae_loss(terms: dict, lambda_j: float):
    """(P,) L_AE per policy."""
    return jnp.mean(terms["w"] * (terms["value"] + lambda_j * terms["jvp"]), -1)


# ====================================================================== latent regularizers and diagnostics

def _zero_filler(z, valid):
    """Rows of filler slots replaced by a constant: neither their value (not even a NaN) nor a gradient passes."""
    return jnp.where(valid[:, None], z, 0.0)


def vicreg(z, body, valid):
    """(variance hinge, covariance) of the ``valid`` rows of z around their body mean, so that separating robots does not count
    as variance. (0, 0) when no body has two valid rows."""
    z, one = _zero_filler(z, valid), jax.nn.one_hot(body, len(E.BODIES), dtype=z.dtype) * valid[:, None]
    n = one.sum(0)
    zc = z - one @ ((one.T @ z) / jnp.maximum(n, 1.0)[:, None])
    dof = valid.sum() - (n > 0).sum()
    C = zc.T @ zc / jnp.maximum(dof, 1)
    d = jnp.diag(C)
    return jnp.mean(jax.nn.relu(1.0 - jnp.sqrt(d + 1e-4))) * (dof > 0), (jnp.sum(C * C) - jnp.sum(d * d)) / len(d)


def info_nce(z, regime, uid, temperature: float, valid, near=None):
    """Multi-positive InfoNCE over the ``valid`` rows: positives are OTHER policies of the same training regime (other seed or
    other body). Filler rows are neither anchors, positives nor negatives. ``near`` (regimes, regimes) bool: pairs of different
    regimes that are no negatives either (``near_regimes``). 0 when no valid row has a positive."""
    z = _zero_filler(z, valid)
    zn = z / jnp.sqrt(jnp.sum(z * z, -1, keepdims=True) + 1e-8)
    pair = valid[:, None] & valid[None] & (uid[:, None] != uid[None])
    if near is not None:
        pair &= ~near[regime[:, None], regime[None]] | (regime[:, None] == regime[None])
    s = jnp.where(pair, zn @ zn.T / temperature, -1e9)
    pos = (pair & (regime[:, None] == regime[None])).astype(z.dtype)
    n = pos.sum(1)
    loss = -jnp.sum(pos * (s - jax.nn.logsumexp(s, axis=1, keepdims=True)), 1) / jnp.maximum(n, 1.0)
    return jnp.sum(loss * (n > 0)) / jnp.maximum(jnp.sum(n > 0), 1)


def coral(zs: list, valid: list):
    """Mean squared difference of means and covariances of the ``valid`` rows, averaged over the pairs of bodies that both have
    at least two of them (one row has no covariance to match). 0 when there is no such pair."""
    n, zs = [v.sum() for v in valid], [_zero_filler(z, v) for z, v in zip(zs, valid, strict=True)]
    m = [z.sum(0) / jnp.maximum(k, 1) for z, k in zip(zs, n)]
    zc = [(z - mu) * v[:, None] for z, mu, v in zip(zs, m, valid)]
    C = [x.T @ x / jnp.maximum(k, 1) for x, k in zip(zc, n)]
    pairs = [(i, j, (n[i] > 1) & (n[j] > 1)) for i in range(len(zs)) for j in range(i)]
    total = sum(on * (jnp.mean((m[i] - m[j]) ** 2) + jnp.mean((C[i] - C[j]) ** 2)) for i, j, on in pairs)
    return total / jnp.maximum(sum(on.astype(int) for *_, on in pairs), 1)


def nn_over_rand(z, regime, uid, body, cross_body: bool):
    """Distance to the nearest other policy of the same regime / mean distance to other regimes, within or across bodies.
    Below 1: the regime is visible in z. NaN when the batch has no such pair."""
    D = jnp.sqrt(jnp.sum((z[:, None] - z[None]) ** 2, -1))
    where = (uid[:, None] != uid[None]) & ((body[:, None] != body[None]) == cross_body)
    same, other = where & (regime[:, None] == regime[None]), where & (regime[:, None] != regime[None])
    near = jnp.min(jnp.where(same, D, jnp.inf), 1)
    ok = same.any(1) & other.any(1)
    far = jnp.sum(D * other, 1) / jnp.maximum(other.sum(1), 1)
    ratio = jnp.where(ok, jnp.where(ok, near, 0.0) / jnp.maximum(far, 1e-12), 0.0)
    return jnp.where(ok.any(), ratio.sum() / jnp.maximum(ok.sum(), 1), jnp.nan)


# ====================================================================== training zoo

@dataclass
class TrainZoo:
    """Training policies only. ``policies``: dicts with actor_id, family, regime, seed, raw and states (N, O) or None."""

    policies: list[dict]
    provenance: dict

    def sha256(self) -> str:
        h = hashlib.sha256(json.dumps(self.provenance, sort_keys=True).encode())
        for p in self.policies:
            h.update(p["actor_id"].encode())
            for k in sorted(p["raw"]):
                h.update(np.ascontiguousarray(p["raw"][k]).tobytes())
        return h.hexdigest()


def actor_path(root: Path, row: dict) -> Path:
    return Path(row.get("reuse_from") or Path(root) / "actors" / row["actor_id"])


def load_joint_plans(v1_root: Path, v2_root: Path) -> tuple[dict, dict]:
    """The plans of a v1 and a v2 root whose actors were trained under one protocol (PPO settings, push mass, environment)."""
    v1, v2 = T.load_plan(v1_root), V.load_plan(v2_root)
    if v1["config_sha256"] != v2["config_sha256"] or v1["push_mass"] != v2["push_mass"]:
        raise FAEError(f"{v1_root} and {v2_root} differ in PPO settings or push mass; their actors are not comparable")
    if v2["v1_reference"] and v2["v1_reference"]["plan_sha256"] != v1["plan_sha256"]:
        raise FAEError(f"{v2_root} was planned against another v1 root than {v1_root}")
    return v1, v2


def v2_training_rows(plan: dict, arm: str) -> list[dict]:
    """Rows of one of ``V2_ARMS``. Selected by role, arm and regime, then checked against ``TRAIN_RULES``; no file is opened."""
    if arm not in V2_ARMS:
        raise FAEError(f"v2 arm {arm!r} not in {tuple(V2_ARMS)}")
    want = V2_ARMS[arm]
    rows = sorted((r for r in plan["rows"] if r["role"] == "v2_train" and r["regime"] in want.get(r["arm"], ())), key=lambda r: r["actor_id"])
    bad = [r["actor_id"] for r in rows if r["seed"] not in TRAIN_RULES[r["arm"]][1] or regime_spec(r["regime"]).split != "train"]
    n = len(E.BODIES) * sum(len(g) * len(TRAIN_RULES[a][1]) for a, g in want.items())
    if bad or len(rows) != n:
        raise FAEError(f"v2 arm {arm}: {len(rows)} rows instead of {n}, outside the training allowlist: {bad[:5]}")
    return rows


def load_train_zoo(root: Path, allow_missing: bool = False, include_unqualified: bool = False, log=print, v2_root: Path | None = None,
                   v2_arm: str | None = None) -> TrainZoo:
    """``role == "train_fit"`` actors of a general_zoo_v1 root and, with ``v2_root``, the ``v2_train`` actors of ``v2_arm`` (default
    "all"). Rows of any other role are dropped before a file is opened."""
    if v2_root is None and v2_arm is not None:
        raise FAEError("a v2 arm needs a v2 zoo root")
    root, out, weak = Path(root), [], []
    plan, v2 = (T.load_plan(root), None) if v2_root is None else load_joint_plans(root, v2_root)
    rows = [(root, plan, r) for r in sorted((r for r in plan["rows"] if r["role"] == "train_fit"), key=lambda r: r["actor_id"])]
    if v2:
        v2_arm = v2_arm or "all"
        rows += [(Path(v2_root), v2, r) for r in v2_training_rows(v2, v2_arm)]
    missing = [r["actor_id"] for at, _, r in rows if not (actor_path(at, r) / "metadata.json").exists()]
    if missing and not allow_missing:
        raise FAEError(f"{len(missing)} training actors are missing (e.g. {missing[:3]}); --allow-missing trains without them")
    gone = set(missing)
    for at, its_plan, r in rows:
        if r["actor_id"] in gone:
            continue
        path, arm = actor_path(at, r), r.get("arm")
        T.verify_actor(path)                                                     # also covers the hash of the state bank
        raw, _, meta = S.load_actor(path, r, its_plan)
        if arm and any(meta.get(k) != r[k] for k in ("role", "arm", "objective", "regime_vec", "ppo_seed")):
            raise FAEError(f"{path}: role, regime or lineage differs from the v2 plan")
        if not meta.get("qualified", True):
            weak.append(r["actor_id"])
            if not include_unqualified:
                continue
        out.append({**{k: r[k] for k in ("actor_id", "family", "regime", "seed")}, **({"arm": arm} if arm else {}), "raw": raw,
                    "states": T.load_state_probe_bank(path, "training")["obs"]})
    log(f"{len(out)} training policies; missing {len(missing)}; not qualified at home {len(weak)} "
        f"({'kept' if include_unqualified else 'left out'})")
    prov = {"zoo": "general_zoo_v1", "plan_sha256": plan["plan_sha256"], "config_sha256": plan["config_sha256"],
            "push_mass": plan["push_mass"], "missing": missing, "not_qualified": weak, "unqualified_included": include_unqualified}
    if v2:
        n = {k: sum(p.get("arm", "train_fit") == k for p in out) for k in TRAIN_RULES}
        log(f"v2 arm {v2_arm}: " + ", ".join(f"{k} {v}" for k, v in n.items()))
        prov |= {"zoo": "general_zoo_v1+general_zoo_v2", "v2": {"plan_sha256": v2["plan_sha256"], "v2_catalog_sha256": v2["v2_catalog_sha256"],
                                                                "arm": v2_arm, "n_policies": n}}
    return TrainZoo(out, prov)


def synthetic_zoo(regimes=("nominal", "ice", "grip"), seeds=(0, 1), width: int = 24, seed: int = 0) -> TrainZoo:
    """Random actors with a regime-dependent part and a smaller seed-dependent part. For tests and ``--smoke`` without a zoo."""
    out = []
    for f in E.BODIES:
        o, a = E.EXPECTED_DIMS[f]
        shapes = {"W1": (width, o), "b1": (width,), "W2": (width, width), "b2": (width,), "W3": (a, width), "b3": (a,), "mu": (o,), "sigma": (o,)}

        def draw(*key):
            rng = np.random.default_rng(E.seed_from("synthetic", seed, f, *key))
            return {k: rng.normal(size=s) / (math.sqrt(s[-1]) if len(s) == 2 else 3.0) for k, s in shapes.items()}

        for r in regimes:
            for s in seeds:
                raw = {k: draw()[k] + 0.7 * draw(r)[k] + 0.2 * draw(r, s)[k] for k in shapes}
                out.append({"actor_id": f"{f}__{r}__s{s}", "family": f, "regime": r, "seed": s, "raw": dict(raw, sigma=np.exp(raw["sigma"])),
                            "states": None})
    return TrainZoo(out, {"zoo": "synthetic", "plan_sha256": None, "config_sha256": None, "push_mass": "torso"})


def exclude_low_friction(zoo: TrainZoo, rule_text: str, log=print) -> TrainZoo:
    """The zoo without the actors that ``exclude_family_friction_below`` names; they are listed in the provenance. Filtering twice is
    filtering once."""
    rule = parse_friction_rule(rule_text)
    if not rule:
        return zoo
    out = [p for p in zoo.policies if friction_excluded(p["family"], p["regime"], rule)]
    kept = [p for p in zoo.policies if not friction_excluded(p["family"], p["regime"], rule)]
    old = zoo.provenance.get("excluded_low_friction")
    if old and old["rule"] != rule_text:
        raise FAEError(f"this zoo was already filtered by another friction rule ({old['rule']!r}, now {rule_text!r})")
    ids = sorted({p["actor_id"] for p in out} | set(old["actor_ids"] if old else ()))
    for f, x in rule.items():
        mine, left = [p for p in out if p["family"] == f], [p for p in kept if p["family"] == f]
        if not left and (mine or old):
            raise FAEError(f"{f}: no training actor has friction >= {x:g}; the rule {rule_text!r} removes the whole body")
        mu = {p["regime"]: effective_friction(p["regime"]) for p in mine}
        log(f"friction rule {f} < {x:g}: excluded {len(mine)} {f} actors of {len(mu)} regimes ["
            + ", ".join(f"{r} {m:g}" for r, m in sorted(mu.items(), key=lambda v: (v[1], v[0]))) + f"]; {len(left)} {f} actors remain"
            + (f", lowest friction {min(effective_friction(p['regime']) for p in left):g}" if left else ""))
    return TrainZoo(kept, {**zoo.provenance, "excluded_low_friction": {"rule": rule_text, "actor_ids": ids}})


def body_normalizer(raws: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of the equal-weight mixture of the policies' own observation distributions."""
    mu, s2 = np.array([r["mu"] for r in raws]), np.array([r["sigma"] for r in raws]) ** 2
    m = mu.mean(0)
    return m, np.sqrt(np.maximum((s2 + mu**2).mean(0) - m**2, SIGMA_FLOOR**2))


# ====================================================================== simulator states (training only)

def perturbed_spec(spec: E.RegimeSpec, rng: np.random.Generator, min_friction: float = 0.1) -> E.RegimeSpec:
    """Randomized friction, slope, payload and pushes around a training regime; never exactly a held-out regime of either zoo.
    Pushes are off or on, at the regime's own strength if it has one (v2) and at v1's otherwise. ``min_friction``: lower end of the
    friction range (a body's friction rule)."""
    out = replace(spec, name=f"{spec.name}~perturbed", mu=float(np.clip(spec.mu * np.exp(rng.uniform(-0.5, 0.5)), min_friction, 2.0)),
                  incline_deg=spec.incline_deg + float(rng.uniform(-6, 6)),
                  added_mass_frac=spec.added_mass_frac + float(rng.uniform(0, 0.3)), pushes=(spec.pushes or True) if rng.random() < 0.5 else False)
    physics = lambda r: {k: v for k, v in asdict(r).items() if k not in ("name", "split")}  # noqa: E731
    if any(physics(out) == physics(r) for r in (*E.REGIME_LIST, *map(V.get_spec, V.HELDOUT_IDS)) if r.split != "train"):
        raise FAEError("a perturbation reproduced a held-out regime")
    return out


def padded_chunks(n: int, size: int):
    """Yield (rows, k): ``rows`` always has min(size, n) entries, the first k are new and the rest repeat row n - 1, so a jitted
    function sees one shape. The caller drops everything after the first k results."""
    size = min(size, n)
    for start in range(0, n, size):
        yield np.minimum(np.arange(start, start + size), n - 1), min(size, n - start)


class MJXCollector:
    """Deterministic student rollouts in MJX. ``collect(family, weights, regimes, kind, key)`` -> (states (P, T E, O), falls
    per transition (P,)). At most ``dagger_chunk_size`` policies are on the device at once (times ``dagger_envs`` environments). One
    compilation per body; the regime reaches the simulator only. A body with a friction rule is never simulated below its threshold."""

    def __init__(self, cfg: FAEConfig, push_mass: str):
        self.cfg, self.push_mass, self._env, self._tree, self._run = cfg, push_mass, {}, {}, {}
        self.rule = parse_friction_rule(cfg.exclude_family_friction_below)

    def env(self, family: str) -> E.GeneralRegimeMJXEnv:
        if family not in self._env:
            self._env[family] = E.GeneralRegimeMJXEnv(family, "nominal", self.push_mass)
        return self._env[family]

    def tree(self, family: str, regime: str, variant: int | None) -> dict:
        k = (family, regime, variant)
        if k not in self._tree:
            spec = regime_spec(regime)
            if spec.split != "train":
                raise FAEError(f"{regime}: only training regimes are simulated during training")
            if variant is not None:
                spec = perturbed_spec(spec, np.random.default_rng(E.seed_from("perturb", *k)), max(0.1, self.rule.get(family, 0.0)))
            if spec.mu < self.rule.get(family, 0.0) or friction_excluded(family, regime, self.rule):
                raise FAEError(f"{family} in {regime}: friction {spec.mu:g} is below the limit of {self.cfg.exclude_family_friction_below!r}")
            self._tree[k] = E.GeneralRegimeMJXEnv(family, spec, self.push_mass).regime_tree()
        return self._tree[k]

    def rollout_fn(self, family: str):
        """(stacked regime trees, stacked folded weights (physical observations), keys) -> (states, falls)."""
        base, n = self.env(family), self.cfg.dagger_envs
        steps = min(max(int(round(self.cfg.dagger_seconds / base.dt)), 1), base.horizon)

        def one(tree, w, key):
            env = E.wrap_general(base.bind(tree), base.horizon)

            def step(state, _):
                h = jnp.tanh(jnp.tanh(state.obs @ w["W1"].T + w["b1"]) @ w["W2"].T + w["b2"])
                new = env.step(state, jnp.tanh(h @ w["W3"].T + w["b3"]))
                return new, (state.obs, new.done)

            _, (obs, done) = jax.lax.scan(step, env.reset(jax.random.split(key, n)), None, steps)
            return obs.reshape(-1, obs.shape[-1]), done.mean()

        return jax.vmap(one)

    def draws(self, regimes: list[str], kind: str, key) -> tuple[list, jax.Array]:
        """(physics variant, key) of every policy; drawn for all of them at once, before any chunking."""
        rng = np.random.default_rng(np.asarray(jax.random.key_data(key)).ravel().tolist())
        return [None if kind == "native" else int(rng.integers(self.cfg.perturb_pool)) for _ in regimes], jax.random.split(key, len(regimes))

    def chunk_args(self, family: str, weights: list[dict], regimes: list[str], variants: list, keys, rows) -> tuple:
        trees = [self.tree(family, regimes[i], variants[i]) for i in rows]
        return (jax.tree.map(lambda *x: jnp.stack(x), *trees),
                {k: jnp.asarray(np.stack([weights[i][k] for i in rows]), jnp.float32) for k in T.WEIGHT_KEYS}, keys[rows])

    def batch_args(self, family: str, weights: list[dict], regimes: list[str], kind: str, key) -> tuple:
        return self.chunk_args(family, weights, regimes, *self.draws(regimes, kind, key), np.arange(len(regimes)))

    def collect(self, family, weights, regimes, kind, key) -> tuple[np.ndarray, np.ndarray]:
        if family not in self._run:
            self._run[family] = jax.jit(self.rollout_fn(family))
        (variants, keys), parts = self.draws(regimes, kind, key), []
        for rows, k in padded_chunks(len(regimes), self.cfg.dagger_chunk_size):
            out = self._run[family](*self.chunk_args(family, weights, regimes, variants, keys, rows))
            parts.append([np.asarray(x)[:k] for x in out])
        return tuple(np.concatenate(x) for x in zip(*parts))


def ring_push(ring: dict, new: np.ndarray) -> dict:
    """``ring``: states (P, C, O), n, ptr. ``new``: (P, k, O), k <= C."""
    C, k = ring["states"].shape[1], new.shape[1]
    out = ring["states"].copy()
    out[:, (ring["ptr"] + np.arange(k)) % C] = new
    return {"states": out, "n": min(ring["n"] + k, C), "ptr": (ring["ptr"] + k) % C}


# ====================================================================== compiled functions

def _codec(cfg: FAEConfig) -> dict:
    """Jitted encoder / decoder applications; they follow the dtype of their inputs (float64 under ``jax.enable_x64``)."""
    return _codec_fns(cfg.architecture())


@functools.lru_cache(maxsize=None)
def _codec_fns(cfg: FAEConfig) -> dict:
    enc, dec = RelationalJacobianEncoder(cfg), GeneralGraphDecoder(cfg)
    return {"enc": enc, "dec": dec, "encode": jax.jit(lambda p, fp, st: enc.apply({"params": p}, fp, st)),
            "init_enc": jax.jit(enc.init), "init_dec": jax.jit(dec.init),
            "templates": jax.jit(lambda p, G: dec.apply({"params": p}, G)), "logits": jax.jit(W.actor_logits)}


def make_optimizer(cfg: FAEConfig):
    lr = optax.warmup_cosine_decay_schedule(0.0, cfg.learning_rate, cfg.warmup, max(cfg.steps, cfg.warmup + 1), 0.05 * cfg.learning_rate)
    if cfg.enc_weight_decay is not None:
        rate = {"enc": cfg.enc_weight_decay}                                     # AdamW written out, with one decay per top-level group
        decay = optax.stateless(lambda up, params: {g: jax.tree.map(lambda u, p: u + rate.get(g, cfg.weight_decay) * p, up[g], params[g])  # noqa: B023
                                                    for g in up})
        return optax.chain(optax.flatten(optax.chain(optax.clip_by_global_norm(cfg.grad_clip), optax.scale_by_adam())), decay,
                           optax.scale_by_learning_rate(lr))
    # flattened to one vector: the same update with a fraction of the operations to compile
    return optax.flatten(optax.chain(optax.clip_by_global_norm(cfg.grad_clip), optax.adamw(lr, weight_decay=cfg.weight_decay)))


def _take(tree, idx):
    return jax.tree.map(lambda x: x[idx], tree)


def total_loss(params: dict, cfg: FAEConfig, data: dict, rings: dict, batch: dict, key):
    """(loss, metrics) of one step. ``data`` / ``rings`` / ``batch`` are keyed by body; the body order is the dict order."""
    bodies, sem, M = [f for f in E.BODIES if f in data], cfg.sem_dim, {}
    fns, z, Ts, held = _codec(cfg), {}, {}, {}
    n_nat, n_pert = cfg.states_per_policy // 2, cfg.states_per_policy // 4
    for i, f in enumerate(bodies):
        D, idx = data[f], batch[f]["idx"].reshape(-1)
        P, O = len(idx), D["teacher"]["W1"].shape[-1]
        ks = jax.random.split(jax.random.fold_in(key, i), 6)
        z[f] = fns["enc"].apply({"params": params["enc"]}, _take(D["fp"], idx), D["enc_static"], cfg.enc_dropout, rngs={"dropout": ks[5]}) \
            if cfg.mode == "fae" else params["z_table"][f][idx]
        Ts[f] = fns["dec"].apply({"params": params["dec"]}, D["G"])
        t = _take(D["teacher"], idx)
        row = jnp.arange(P)[:, None]
        pick = lambda r, k, n: jnp.asarray(rings[f][r]["states"])[idx][row, jax.random.randint(k, (P, n), 0, rings[f][r]["n"])]  # noqa: B023, E731
        sim = (jnp.concatenate([pick("native", ks[0], n_nat), pick("perturbed", ks[1], n_pert)], 1) - D["mu"]) / D["sigma"]
        xi = jax.random.normal(ks[2], (P, cfg.states_per_policy - n_nat - n_pert, O))
        y = jax.lax.stop_gradient(jnp.concatenate([sim, (xi - t["c"][:, None]) / t["a"][:, None]], 1))
        v = jax.random.normal(ks[3], y.shape)
        keep = jax.random.permutation(ks[4], P) >= round(cfg.z_res_dropout * P)
        terms = sobolev_terms(Ts[f], mix_latent(z[f], Ts[f]["z_res_prior"], keep, sem), t, D["gear"], y, v)
        held[f] = {"t": t, "y": y, "v": v}
        loss = ae_loss(terms, cfg.lambda_j)
        share = lambda x, on: jnp.sum(x.mean(-1) * on) / on.sum()                # noqa: E731   NaN: no such row in the batch
        M |= {f"{f}/L_AE": loss.mean(), f"{f}/action_mse": terms["action"].mean(), f"{f}/sobolev_jvp_mse": terms["jvp"].mean(),
              f"{f}/logit_mse": terms["value"].mean(), f"{f}/action_mse_full_z": share(terms["action"], keep),
              f"{f}/action_mse_sem_only": share(terms["action"], ~keep), f"{f}/mean_w": terms["w"].mean(),
              f"{f}/grad_norm_dtheta_dz": dtheta_dz_norm(Ts[f])}
    for k in ("L_AE", "action_mse", "sobolev_jvp_mse", "grad_norm_dtheta_dz"):
        M[k] = jnp.mean(jnp.stack([M[f"{f}/{k}"] for f in bodies]))
    Z = jnp.concatenate([z[f] for f in bodies])
    body = jnp.concatenate([jnp.full(len(z[f]), E.BODIES.index(f)) for f in bodies])
    regime, uid = (jnp.concatenate([data[f][k][batch[f]["idx"].reshape(-1)] for f in bodies]) for k in ("regime", "uid"))
    valid = {f: jnp.asarray(batch[f]["valid"]).reshape(-1) for f in bodies}
    ok = jnp.concatenate([valid[f] for f in bodies])
    (vs, cs), (va, ca) = vicreg(Z[:, :sem], body, ok), vicreg(Z, body, ok)
    total = M["L_AE"] + cfg.vicreg_var * (vs + va) + cfg.vicreg_cov * (cs + ca)
    M |= {"vicreg_var_sem": vs, "vicreg_var_z": va, "vicreg_cov_sem": cs, "vicreg_cov_z": ca}
    if cfg.cross_body_weight > 0:
        M["info_nce"] = info_nce(Z[:, :sem], regime, uid, cfg.nce_temperature, ok, data[bodies[0]]["near"])
        M["coral"] = coral([z[f][:, :sem] for f in bodies], [valid[f] for f in bodies])
        total += cfg.cross_body_weight * (M["info_nce"] + cfg.coral_weight * M["coral"])
    if cfg.wta_weight > 0:
        num, den, wins, met, contests, (R, m), S_ = 0.0, 0.0, {}, {}, {}, batch[bodies[0]]["idx"].shape, cfg.wta_states
        rows = jnp.arange(R)
        # evenly spaced states keep the native / perturbed / synthetic proportions of the batch
        on = np.linspace(0, cfg.states_per_policy - 1, S_).round().astype(int)
        for b in bodies:
            src, h, n = [a for a in bodies if a != b], held[b], len(bodies) - 1
            zs = jnp.concatenate([z[a][:, :sem].reshape(R, m, sem)[rows, batch[a]["source"]] for a in src])              # (n R, sem)
            zb = jnp.concatenate([zs, jnp.broadcast_to(Ts[b]["z_res_prior"], (n * R, cfg.res_dim))], -1)
            many = lambda x: jnp.tile(x, (n,) + (1,) * (x.ndim - 1))  # noqa: E731
            terms = sobolev_terms(Ts[b], jnp.repeat(zb, m, 0), jax.tree.map(many, h["t"]), data[b]["gear"], many(h["y"][:, on]), many(h["v"][:, on]))
            real = many(batch[b]["valid"])
            L = jnp.where(real, ae_loss(terms, cfg.lambda_j).reshape(n * R, m), jnp.inf)
            on_row = jnp.concatenate([batch[a]["valid"][rows, batch[a]["source"]] for a in src]) & real.any(1)
            num, den = num + jnp.sum(jnp.where(on_row, jnp.min(L, 1), 0.0)), den + on_row.sum()
            # which target seed wins, where at least two compete (a lone candidate wins by default and says nothing); with more than
            # two seeds in the zoo a seed's fraction is relative to the contests that it took part in
            hot = many(data[b]["seed_hot"][batch[b]["idx"]]) * real[..., None]                                             # (n R, m, seeds)
            contest = on_row & (real.sum(1) > 1)
            wins[b] = jnp.sum(contest[:, None] * jnp.take_along_axis(hot, jnp.argmin(L, 1)[:, None, None], 1)[:, 0], 0)
            met[b], contests[b] = jnp.sum(contest[:, None] * hot.sum(1), 0), contest.sum()
            M[f"{b}/wta_seed0_frac"] = wins[b][0] / met[b][0]                     # NaN (null in the log): no contest in the batch
        M["wta"], won, met_all = num / jnp.maximum(den, 1), sum(wins.values()), sum(met.values())
        # integer counts: fractions of different steps (or bodies) have different denominators, so pool wins / contests instead
        M |= {"wta_contests": sum(contests.values()), **{f"{b}/wta_contests": n for b, n in contests.items()}}
        for i, k in enumerate(ALL_TRAIN_SEEDS[:len(won)]):
            M |= {f"wta_seed{k}_frac": won[i] / met_all[i], f"wta_seed{k}_wins": won[i], f"wta_seed{k}_contests": met_all[i]}
            M |= {f"{b}/wta_seed{k}_{name}": n[b][i] for b in bodies for name, n in (("wins", wins), ("contests", met))}
        total += cfg.wta_weight * M["wta"]
    zd = jax.lax.stop_gradient(Z)
    centred = jnp.concatenate([jax.lax.stop_gradient(z[f] - z[f].mean(0)) for f in bodies])
    M |= {"loss": total, "z_sem_std": centred[:, :sem].std(0).mean(), "z_res_std": centred[:, sem:].std(0).mean(),
          "nn_over_rand": nn_over_rand(zd[:, :sem], regime, uid, body, False),
          "nn_over_rand_cross_body": nn_over_rand(zd[:, :sem], regime, uid, body, True)}
    return total, M


@functools.lru_cache(maxsize=None)
def _step_fn(cfg: FAEConfig):
    opt = make_optimizer(cfg)

    def step(params, opt_state, data, rings, batch, key):
        (_, M), g = jax.value_and_grad(total_loss, has_aux=True)(params, cfg, data, rings, batch, key)
        M |= {f"grad_norm_{k}": jnp.linalg.norm(jax.flatten_util.ravel_pytree(g[k])[0]) for k in g}
        up, opt_state = opt.update(g, opt_state, params)
        return optax.apply_updates(params, up), opt_state, M

    return opt, jax.jit(step)


# ====================================================================== trainer

class Trainer:
    """Every random draw is a function of (seed, step), so a resumed run repeats an uninterrupted one."""

    def __init__(self, zoo: TrainZoo, cfg: FAEConfig, collector=None, log=print):
        zoo = exclude_low_friction(zoo, cfg.exclude_family_friction_below, log)      # first: nothing below sees an excluded actor
        self.zoo, self.cfg, self.collector = zoo, cfg, collector
        self.bodies = [f for f in E.BODIES if any(p["family"] == f for p in zoo.policies)]
        self.policies = {f: [p for p in zoo.policies if p["family"] == f] for f in self.bodies}
        self.regimes = sorted({p["regime"] for p in zoo.policies})
        ids = [p["actor_id"] for p in zoo.policies]
        rule = lambda p: TRAIN_RULES.get(p.get("arm", "train_fit"), ((), ()))  # noqa: E731
        if len(set(ids)) != len(ids) or any(p["regime"] not in rule(p)[0] for p in zoo.policies):
            raise FAEError("training policies must be unique and from training regimes")
        leaked = [p["actor_id"] for p in zoo.policies if p["seed"] not in rule(p)[1]]
        if leaked:
            raise FAEError(f"training uses seeds {TRAIN_SEEDS} (v2 anchors: {V.ANCHOR_TRAIN_SEEDS}) only; held-out seeds in the training zoo: {leaked[:5]}")
        # v1 alone: seeds 0 and 1; with v2 anchors: all eight
        seeds = ALL_TRAIN_SEEDS if any(p["seed"] not in TRAIN_SEEDS for p in zoo.policies) else TRAIN_SEEDS
        self.near = near_regimes(self.regimes, cfg.nce_exclude_dist)
        if len(self.regimes) < 2 or (len(self.bodies) < 2 and (cfg.cross_body_weight or cfg.wta_weight)):
            raise FAEError("training needs two regimes, and two bodies for the cross-body terms")
        if cfg.use_z_res_prior_only:
            raise FAEError("use_z_res_prior_only marks general_fae_v3_rl checkpoints; to train D without z_res use z_res_dropout = 1")
        if cfg.dagger_every and cfg.offline_warmstart_steps < cfg.steps and collector is None:
            raise FAEError("DAgger refreshes need a collector (or dagger_every = 0)")
        f32, self.norm, self.data = lambda t: jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), t), {}, {}
        stack = lambda ds: {k: np.stack([d[k] for d in ds]) for k in ds[0]}  # noqa: E731
        for f in self.bodies:
            raws = [p["raw"] for p in self.policies[f]]
            mu, sigma = self.norm[f] = body_normalizer(raws) if cfg.target_norm_mode == "pooled" else target_norm_for_graph(f, cfg.target_norm_mode)
            pub = public_body(f)
            self.data[f] = {**f32({"fp": stack([fingerprint(r, f, cfg.source_input_mode) for r in raws]), "teacher": stack([teacher_arrays(r, mu, sigma) for r in raws]),
                                   "enc_static": encoder_statics(pub["graph"]), "gear": pub["gear"], "mu": mu, "sigma": sigma}),
                            "G": jax.tree.map(jnp.asarray, W.graph_arrays(pub["graph"])),
                            "regime": jnp.array([self.regimes.index(p["regime"]) for p in self.policies[f]]),
                            "near": jnp.asarray(self.near),
                            "seed_hot": jnp.array([[p["seed"] == k for k in seeds] for p in self.policies[f]], int),
                            "uid": jnp.array([ids.index(p["actor_id"]) for p in self.policies[f]])}
            if cfg.dec_mp_steps < pub["min_rounds"]:
                raise FAEError(f"{f}: {cfg.dec_mp_steps} message-passing rounds do not reach from the actuators to their limb's origin")
        self.opt, self.step_fn = _step_fn(cfg)

    # ---- state
    def init_params(self) -> dict:
        ke, kd, kz = jax.random.split(jax.random.PRNGKey(self.cfg.seed), 3)
        fns, D = _codec(self.cfg), self.data[self.bodies[0]]
        params = {"dec": fns["init_dec"](kd, D["G"])["params"]}
        if self.cfg.mode == "fae":
            params["enc"] = fns["init_enc"](ke, _take(D["fp"], jnp.arange(1)), D["enc_static"])["params"]
        else:
            params["z_table"] = {f: jax.random.normal(jax.random.fold_in(kz, i), (len(self.policies[f]), self.cfg.latent_dim))
                                 for i, f in enumerate(self.bodies)}
        return params

    def init_rings(self) -> dict:
        """Both rings start with the actor's training states, or with mu + sigma N(0, I) when there are none."""
        C, rings = self.cfg.ring_capacity, {}
        for f in self.bodies:
            rng, rows, n = np.random.default_rng(E.seed_from("ring", self.cfg.seed, f)), [], min(512, C)
            for p in self.policies[f]:
                r, s = p["raw"], p["states"]
                rows.append(r["mu"] + r["sigma"] * rng.normal(size=(n, len(r["mu"]))) if s is None
                            else np.asarray(s)[rng.choice(len(s), n, replace=len(s) < n)])
            empty = {"states": np.zeros((len(rows), C, rows[0].shape[1]), np.float32), "n": 0, "ptr": 0}
            rings[f] = {k: ring_push(empty, np.array(rows, np.float32)) for k in ("native", "perturbed")}
        return rings

    def init_state(self) -> dict:
        params = self.init_params()
        return {"params": params, "opt": jax.jit(self.opt.init)(params), "rings": self.init_rings(), "step": 0}

    # ---- batches
    def sample_batch(self, step: int) -> dict:
        """The same R training regimes for every body: idx (R, m), ``valid`` where the slot really is that regime (a body may
        miss actors; its spare slots hold random policies, which only enter L_AE), ``source``: the slot that WTA transfers.
        The m = ``seeds_per_regime`` slots are a fresh draw of distinct seeds, however many the regime has.

        ``label_blind_sampler``: distinct uniform draws per body, in the same arrays; rows then have no meaning."""
        rng, m, out = np.random.default_rng([self.cfg.seed, step, 1]), self.cfg.seeds_per_regime, {}
        if self.cfg.label_blind_sampler:
            for f in self.bodies:
                have = rng.permutation(len(self.policies[f]))[:self.cfg.policies_per_body]
                idx = rng.integers(len(self.policies[f]), size=self.cfg.policies_per_body)
                idx[:len(have)] = have
                out[f] = {"idx": idx.reshape(-1, m), "valid": (np.arange(len(idx)) < len(have)).reshape(-1, m),
                          "source": np.zeros(self.cfg.regimes_per_batch, int)}
            return out
        chosen = rng.choice(len(self.regimes), min(self.cfg.regimes_per_batch, len(self.regimes)), replace=False)
        for f in self.bodies:
            reg = np.array([self.regimes.index(p["regime"]) for p in self.policies[f]])
            idx, valid = rng.integers(len(reg), size=(len(chosen), m)), np.zeros((len(chosen), m), bool)
            for i, r in enumerate(chosen):
                have = rng.permutation(np.flatnonzero(reg == r))[:m]
                idx[i, :len(have)], valid[i, :len(have)] = have, True
            out[f] = {"idx": idx, "valid": valid, "source": rng.integers(np.maximum(valid.sum(1), 1))}
        return out

    # ---- latents and DAgger
    def latents(self, params: dict, f: str) -> np.ndarray:
        """z of every training policy of a body."""
        if self.cfg.mode == "autodecoder":
            return np.asarray(params["z_table"][f])
        D, encode, out = self.data[f], _codec(self.cfg)["encode"], []
        for rows, k in padded_chunks(len(self.policies[f]), min(self.cfg.dagger_chunk_size, MAX_ENCODE_CHUNK)):
            out.append(np.asarray(encode(params["enc"], _take(D["fp"], rows), D["enc_static"]))[:k])
        return np.concatenate(out)

    def refresh(self, state: dict) -> dict:
        """Roll every training policy's student out in its native and in a perturbed regime and push the states."""
        cfg, step, log = self.cfg, state["step"], {}
        base = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(cfg.seed), 2**31 - 1), step)
        for i, f in enumerate(self.bodies):
            T_ = jax.tree.map(np.asarray, _codec(cfg)["templates"](state["params"]["dec"], self.data[f]["G"]))
            weights = [fold_physical(T_, z, *self.norm[f]) for z in self.latents(state["params"], f)]
            for j, kind in enumerate(("native", "perturbed")):
                key = jax.random.fold_in(base, 2 * i + j)
                obs, falls = self.collector.collect(f, weights, [p["regime"] for p in self.policies[f]], kind, key)
                rng, new = np.random.default_rng([cfg.seed, step, 2, i, j]), []
                for p, s in zip(self.policies[f], obs, strict=True):
                    s = s[np.isfinite(s).all(1)]
                    if not len(s):
                        raise FAEError(f"{p['actor_id']}: the student rollout has no finite state")
                    new.append(s[rng.choice(len(s), cfg.dagger_keep, replace=len(s) < cfg.dagger_keep)])
                state["rings"][f][kind] = ring_push(state["rings"][f][kind], np.array(new, np.float32))
                log[f"{f}/{kind}_falls_per_step"] = float(np.mean(falls))
        return log

    # ---- resume
    def identity(self) -> dict:
        return {"config": asdict(self.cfg), "zoo_sha256": self.zoo.sha256()}

    def write_resume(self, out: Path, state: dict) -> None:
        W.write_resume_state(Path(out) / RESUME_NAME, {"format": RESUME_FORMAT, "identity": self.identity(), "step": state["step"],
                                                       "rings": state["rings"], **{k: W._pack(state[k]) for k in ("params", "opt")}})

    def read_resume(self, out: Path) -> dict:
        path = Path(out) / RESUME_NAME
        if not path.is_file():
            raise FAEError(f"{path} is missing, nothing to resume")
        with open(path, "rb") as fh:
            s = pickle.load(fh)                                                  # written by this code in this directory
        mine, theirs = self.identity(), dict(s.get("identity") or {})
        # a state written before a configuration field existed ran with that field's default
        theirs["config"] = {**{k: v for k, v in asdict(FAEConfig()).items() if k in LATER_FIELDS}, **theirs.get("config", {})}
        if s.get("format") != RESUME_FORMAT or theirs != mine:
            raise FAEError(f"{path}: state of another run (configuration or zoo differs)")
        like = jax.eval_shape(lambda: (lambda p: {"params": p, "opt": self.opt.init(p)})(self.init_params()))
        return {"step": s["step"], "rings": s["rings"], **{k: W._unpack(s[k], like[k], k) for k in ("params", "opt")}}

    def pack(self, state: dict, smoke: bool) -> tuple[dict, bytes]:
        return pack_checkpoint(self, state, smoke)

    # ---- loop
    def fit(self, out: Path, resume: bool = False, checkpoint_every: int = 1_000, log_every: int = 100, stop_after: int | None = None,
            smoke: bool = False, log=print, snapshot_steps: tuple[int, ...] = ()) -> dict:
        """Train to ``cfg.steps`` (or pause at ``stop_after``) and write the checkpoint. Returns the state. ``snapshot_steps``: steps
        whose checkpoint is also kept for good (``save_snapshot``)."""
        cfg, out, snaps = self.cfg, Path(out), set(snapshot_steps)
        if any(not 1 <= s <= cfg.steps for s in snaps):
            raise FAEError(f"snapshot steps {sorted(snaps)} outside 1 .. {cfg.steps}")
        if not resume and out.exists() and any(out.iterdir()):
            raise FAEError(f"{out} is not empty (use a new directory or --resume)")
        out.mkdir(parents=True, exist_ok=True)
        state, log_path = self.read_resume(out) if resume else self.init_state(), out / LOG_NAME
        if resume and log_path.exists():
            kept = [l for l in log_path.read_text().splitlines() if json.loads(l)["step"] <= state["step"]]
            atomic_write_bytes(log_path, "".join(l + "\n" for l in kept).encode())
        lost = [s for s in sorted(snaps) if s <= state["step"] and not (out / snapshot_name(s)).exists()]
        if lost:
            log(f"resumed at step {state['step']}: the snapshots {lost} are already behind and cannot be written")
        base, t0, dag, on_dev = jax.random.PRNGKey(cfg.seed), time.time(), {}, None
        end = min(cfg.steps, stop_after or cfg.steps)
        while state["step"] < end:
            s = state["step"]
            if cfg.dagger_every and s >= cfg.offline_warmstart_steps and (s - cfg.offline_warmstart_steps) % cfg.dagger_every == 0:
                dag, on_dev = self.refresh(state), None
            if on_dev is None:
                on_dev = {f: {k: {"states": jnp.asarray(r["states"]), "n": r["n"]} for k, r in v.items()} for f, v in state["rings"].items()}
            state["params"], state["opt"], M = self.step_fn(state["params"], state["opt"], self.data, on_dev, self.sample_batch(s),
                                                            jax.random.fold_in(base, s))
            state["step"] = s = s + 1
            last = s == end
            if s % log_every == 0 or last:
                rec = {k: np.asarray(v).item() for k, v in M.items()}                # counts stay integers
                if not np.isfinite([rec[k] for k in ("loss", "L_AE")] + [rec[k] for k in rec if k.startswith("grad_norm_")]).all():
                    raise FAEError(f"step {s}: the loss or a gradient is not finite")
                rec = {"step": s, "wall_s": round(time.time() - t0, 1), **{k: v if np.isfinite(v) else None for k, v in rec.items()}, **dag}
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                log(json.dumps({k: rec[k] for k in ("step", "loss", "action_mse", "sobolev_jvp_mse", "grad_norm_dtheta_dz", "z_sem_std",
                                                    "z_res_std", "nn_over_rand", "wall_s")}))
            regular = s % checkpoint_every == 0 or last
            if regular or s in snaps:
                if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(state["params"])):
                    raise FAEError(f"step {s}: non-finite parameters; the previous checkpoint is kept")
                packed = self.pack(state, smoke)
                if s in snaps:                                                   # first: a resume state at s implies its snapshot
                    save_snapshot(out, packed, log)
                if regular:
                    save_checkpoint(out, self, state, smoke, packed)
                    self.write_resume(out, state)
        return state


# ====================================================================== export and checkpoint

def fold_physical(T_: dict, z: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> dict[str, np.ndarray]:
    """Float64 (W1, b1, W2, b2, W3, b3) on PHYSICAL observations, in the row layout of ``actor_folded.npz``."""
    W1, b1, W2, b2, W3, b3 = W.fold_templates(T_, z)
    W1 = W1.T / sigma
    return {"W1": W1, "b1": b1 - W1 @ mu, "W2": W2.T, "b2": b2, "W3": W3.T, "b3": b3}


def _f64(tree):
    return jax.tree.map(lambda x: np.asarray(x, np.float64) if np.asarray(x).dtype.kind == "f" else np.asarray(x), tree)


def templates64(dec_params: dict, cfg: FAEConfig, body: str | MorphologyGraph) -> dict[str, np.ndarray]:
    graph = public_body(body)["graph"] if isinstance(body, str) else body
    with jax.enable_x64(True):
        out = _codec(cfg)["templates"](_f64(dec_params), W.graph_arrays(graph, np.float64))
        out = {k: np.asarray(v) for k, v in out.items()}
    if any(v.dtype != np.float64 or not np.isfinite(v).all() for v in out.values()):
        raise FAEError(f"{graph.family}: templates are not finite float64")
    return out


def write_actor(path: Path, folded: dict) -> Path:
    return atomic_write_bytes(Path(path) / "actor_folded.npz", T._npz_bytes(folded))


def verify_export_parity(dec_params: dict, cfg: FAEConfig, norms: dict, latents: dict | None = None, n_obs: int = 256,
                         tol: float = PARITY_TOL, tol32: float = PARITY_TOL_F32, tol32_actions: float = FLOAT32_ACTION_PARITY_TOL,
                         graphs: dict[str, MorphologyGraph] | None = None) -> dict:
    """Saved and reloaded ``actor_folded.npz`` against the factored decoder on logits and actions, for typical and 10x wider
    observations. Three gates per body:

    ``tol``    the decoder in float64: the algebra of the fold.
    ``tol32``  the decoder as training runs it, templates and forward in float32: its templates against the float64 ones the
               export is made of, and its logits against the reloaded actor. Templates are absolute; logits are
               relative to max(1, largest |logit|), because float32 rounding grows with them and a saturated actor's logits
               of some hundreds would otherwise stop a healthy run. ``float32_max_abs_logits`` is the ungated absolute gap.
    ``tol32_actions``  the tanh actions of the same float32 run against the reloaded actor, absolute (``float32_max_abs_actions``).

    With ``use_z_res_prior_only`` the z_res part of every latent is the decoder's own z_res_prior, in the precision of each side.

    A non-finite output on either side of a comparison fails the gate and is named in ``nonfinite``. ``graphs``: the graphs of keys of ``norms``
    that are not nominal bodies."""
    rep, rng, fns = {}, np.random.default_rng(0), _codec(cfg)
    f32 = lambda t: jax.tree.map(lambda x: jnp.asarray(x, jnp.float32 if np.asarray(x).dtype.kind == "f" else None), t)  # noqa: E731
    for f, (mu, sigma) in norms.items():
        graph = graphs[f] if graphs else public_body(f)["graph"]
        T64 = templates64(dec_params, cfg, graph)
        T32 = fns["templates"](f32(dec_params), W.graph_arrays(graph))
        zs = np.concatenate([rng.normal(size=(4, cfg.latent_dim)), np.zeros((1, cfg.latent_dim)),
                             np.reshape((latents or {}).get(f, []), (-1, cfg.latent_dim))])
        if cfg.use_z_res_prior_only:
            zs[:, cfg.sem_dim:] = T64["z_res_prior"]
        y = rng.normal(size=(n_obs, len(mu))) * np.where(np.arange(n_obs) % 2, 1.0, 10.0)[:, None]
        obs, worst, nonfinite = mu + sigma * y, {}, []

        def compare(name, got, ref):
            """max(prev, NaN) is prev, so finiteness is tested before the maximum is taken."""
            finite = bool(np.isfinite(got).all() and np.isfinite(ref).all())
            if not finite and name not in nonfinite:  # noqa: B023
                nonfinite.append(name)  # noqa: B023
            worst[name] = max(worst.get(name, 0.0), float(np.abs(got - ref).max()) if finite else math.inf)  # noqa: B023

        for k, v in T64.items():
            assert T32[k].dtype == jnp.float32
            compare("float32_max_abs_templates", np.asarray(T32[k], np.float64), v)
        y32 = (f32(obs) - f32(mu)) / f32(sigma)                                   # as ``total_loss`` normalizes states
        for z in zs:
            with jax.enable_x64(True):
                ref = np.asarray(fns["logits"](T64, jnp.asarray((obs - mu) / sigma), jnp.asarray(z)))
            assert ref.dtype == np.float64
            with tempfile.TemporaryDirectory() as tmp:
                write_actor(Path(tmp), fold_physical(T64, z, mu, sigma))
                w = {k: np.asarray(v) for k, v in T.load_encoder_actor(Path(tmp), "folded").items()}
            got, act = S.mlp_logits_and_jacobian(w, obs)[0], T.NumpyActor(w)(obs)
            compare("max_abs_logits", got, ref)
            compare("max_abs_actions", act, np.tanh(ref))
            z32 = jnp.concatenate([f32(z[:cfg.sem_dim]), T32["z_res_prior"]]) if cfg.use_z_res_prior_only else f32(z)
            run32 = fns["logits"](T32, y32, z32)
            assert run32.dtype == jnp.float32
            scale, u32 = max(1.0, float(np.abs(got).max())), np.asarray(run32, np.float64)
            compare("float32_max_abs_logits", u32, got)
            compare("float32_max_rel_logits", u32 / scale, got / scale)
            compare("float32_max_abs_actions", np.asarray(jnp.tanh(run32), np.float64), act)
        limit = lambda k: tol32_actions if k == "float32_max_abs_actions" else tol32 if k.startswith("float32") else tol  # noqa: E731
        ok = not nonfinite and all(v <= limit(k) for k, v in worst.items() if k != "float32_max_abs_logits")
        rep[f] = {**worst, "nonfinite": nonfinite, "n_latents": len(zs), "n_obs": n_obs, "tol": tol, "tol_float32": tol32,
                  "tol_float32_actions": tol32_actions, "ok": ok}
    bad = [f"{f}: " + (f"non-finite {', '.join(r['nonfinite'])}; " if r["nonfinite"] else "")
           + ", ".join(f"{k} {v:.2e}" for k, v in r.items() if "max_" in k) for f, r in rep.items() if not r["ok"]]
    if bad:
        raise FAEError("export parity failed: " + "; ".join(bad))
    return rep


def pack_checkpoint(tr: Trainer, state: dict, smoke: bool = False) -> tuple[dict, bytes]:
    """(record without the name of its weight file, weights). Refuses a decoder that fails the export parity gates."""
    params = jax.tree.map(np.asarray, state["params"])
    z = {f: tr.latents(state["params"], f).astype(np.float64) for f in tr.bodies}
    parity = verify_export_parity(params["dec"], tr.cfg, tr.norm, {f: v.mean(0) for f, v in z.items()})
    data = T._npz_bytes(flatten_dict(params, sep="/"))
    rec = {"format": CKPT_FORMAT, "config": asdict(tr.cfg), "step": state["step"], "complete": state["step"] == tr.cfg.steps,
           "smoke": smoke, "weights": None, "weights_sha256": hashlib.sha256(data).hexdigest(), "provenance": tr.zoo.provenance,
           "zoo_sha256": tr.zoo.sha256(), "git_rev": T._git_rev(), "parity": parity,
           "bodies": {f: {"mu": tr.norm[f][0].tolist(), "sigma": tr.norm[f][1].tolist(), "public_graph_sha256": public_body(f)["sha256"],
                          "z_mean": z[f].mean(0).tolist(), "z_std": z[f].std(0).tolist(),
                          "train_ids": [p["actor_id"] for p in tr.policies[f]]} for f in tr.bodies}}
    return rec, data


def save_checkpoint(out: Path, tr: Trainer, state: dict, smoke: bool = False, packed: tuple[dict, bytes] | None = None) -> Path:
    """``ckpt.json`` is written last and names its own weight file, so a kill never leaves a mismatched pair."""
    out, (rec, data) = Path(out), packed or pack_checkpoint(tr, state, smoke)
    name = f"ckpt_{rec['step']:08d}.npz"
    atomic_write_bytes(out / name, data)
    atomic_write_json(out / CKPT_NAME, {**rec, "weights": name})
    for old in out.glob("ckpt_[0-9]*.npz"):                                      # not the snapshots
        if old.name != name:
            old.unlink()
    return out / CKPT_NAME


def snapshot_name(step: int) -> str:
    return f"ckpt_step_{step}.json"


def save_snapshot(out: Path, packed: tuple[dict, bytes], log=print) -> Path:
    """``ckpt_step_<N>.json`` + ``.npz``; ``Checkpoint`` and ``eval --ckpt`` read the json like any ``ckpt.json``. An existing
    snapshot is never replaced: a run that was killed after it and repeats the step keeps the first one."""
    (rec, data), out = packed, Path(out)
    path = out / snapshot_name(rec["step"])
    if path.exists():
        old = json.loads(path.read_text())
        if hashlib.sha256((out / old["weights"]).read_bytes()).hexdigest() != old["weights_sha256"]:
            raise FAEError(f"{path}: {old['weights']} does not match its recorded hash")
        log(f"{path} exists and is kept" + ("" if old["weights_sha256"] == rec["weights_sha256"] else "; the repeated step gave other weights"))
        return path
    atomic_write_bytes(path.with_suffix(".npz"), data)
    return atomic_write_json(path, {**rec, "weights": path.with_suffix(".npz").name, "snapshot": True})


class Checkpoint:
    """A loaded codec. ``encode`` sees weight arrays and the body; ``decode`` sees a latent and the target body."""

    def __init__(self, path: Path):
        path = Path(path)
        path = path / CKPT_NAME if path.is_dir() else path
        self.path, self.rec = path, json.loads(path.read_text())
        if self.rec.get("format") != CKPT_FORMAT:
            raise FAEError(f"{path}: not a {CKPT_FORMAT} file")
        data = (path.parent / self.rec["weights"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != self.rec["weights_sha256"]:
            raise FAEError(f"{path}: {self.rec['weights']} does not match its recorded hash")
        with np.load(path.parent / self.rec["weights"], allow_pickle=False) as z:
            self.params = unflatten_dict({k: z[k] for k in z.files}, sep="/")
        self.cfg, self.bodies, self._T = FAEConfig(**self.rec["config"]), self.rec["bodies"], {}
        for f, b in self.bodies.items():
            if b["public_graph_sha256"] != public_body(f)["sha256"]:
                raise FAEError(f"{path}: trained on another public graph of {f}")
        self.norm = {f: (np.array(b["mu"]), np.array(b["sigma"])) for f, b in self.bodies.items()}
        if self.cfg.target_norm_mode == "xml_physics" and not all(np.allclose(a, b, rtol=1e-9, atol=1e-9) for f, n in self.norm.items()
                                                                  for a, b in zip(n, xml_target_norm(f))):
            raise FAEError(f"{path}: its normalizers are not those that xml_target_norm gives now; the rule changed since it was trained")
        self.train_ids = {i for b in self.bodies.values() for i in b["train_ids"]}

    @property
    def sem_dim(self) -> int:
        return self.cfg.sem_dim

    def encode(self, raw: dict, family: str) -> np.ndarray:
        """z (latent_dim,), float64."""
        if self.cfg.mode != "fae":
            raise FAEError("an autodecoder checkpoint has no encoder; only its own training policies have latents")
        with jax.enable_x64(True):
            fp = {k: v[None] for k, v in fingerprint(raw, family, self.cfg.source_input_mode).items()}
            z = np.asarray(_codec(self.cfg)["encode"](_f64(self.params["enc"]), fp, encoder_statics(public_body(family)["graph"], np.float64))[0])
        if z.dtype != np.float64 or not np.isfinite(z).all():
            raise FAEError("the latent is not finite float64")
        return z

    def table_latent(self, actor_id: str, family: str) -> np.ndarray:
        return np.asarray(self.params["z_table"][family][self.bodies[family]["train_ids"].index(actor_id)], np.float64)

    def z_mean(self, family: str) -> np.ndarray:
        return np.array(self.bodies[family]["z_mean"])

    def target_norm(self, body: str | MorphologyGraph) -> tuple[np.ndarray, np.ndarray]:
        """(c_G, s_G) of a target. A trained body: the recorded numbers."""
        return self.norm[body] if isinstance(body, str) and body in self.norm else target_norm_for_graph(body, self.cfg.target_norm_mode, self.norm)

    def templates(self, body: str | MorphologyGraph) -> dict:
        """``body``: a family that the checkpoint was trained on or, with ``xml_physics``, any family or graph."""
        trained = isinstance(body, str) and body in self.bodies
        key = body if isinstance(body, str) else E.public_graph_sha256(body)
        if key not in self._T:
            if not trained:
                if isinstance(body, str) and self.cfg.target_norm_mode == "pooled":
                    raise FAEError(f"the checkpoint was not trained on {body}")
                self.target_norm(body)                                           # refuses a body without coordinates
                if "v3" in self.rec and not self.cfg.use_z_res_prior_only:
                    raise FAEError(f"{self.path}: a v3 checkpoint of prior_mode switch has constants for its training bodies only")
                need = decoder_rounds(public_body(body)["graph"] if isinstance(body, str) else body)
                if self.cfg.dec_mp_steps < need:
                    raise FAEError(f"{key}: {self.cfg.dec_mp_steps} message-passing rounds do not reach from the actuators to their limb's origin ({need})")
            self._T[key] = templates64(self.params["dec"], self.cfg, body)
        return self._T[key]

    def decoder_latent(self, z: np.ndarray, T_: dict) -> np.ndarray:
        """The full latent that D gets for z on the body of ``T_``: z itself, or [z_sem | z_res_prior] for a z of length ``sem_dim`` and, with
        ``use_z_res_prior_only``, for every z."""
        z = np.asarray(z, np.float64)
        if len(z) not in (self.sem_dim, self.cfg.latent_dim):
            raise FAEError(f"a latent of length {len(z)}; expected {self.sem_dim} or {self.cfg.latent_dim}")
        return np.concatenate([z[:self.sem_dim], T_["z_res_prior"]]) if len(z) == self.sem_dim or self.cfg.use_z_res_prior_only else z

    def decode(self, z: np.ndarray, body: str | MorphologyGraph) -> dict[str, np.ndarray]:
        """Folded actor of ``body``, a family or (``xml_physics``) any graph. See ``decoder_latent`` for how z is completed."""
        T_ = self.templates(body)
        return fold_physical(T_, self.decoder_latent(z, T_), *self.target_norm(body))


# ====================================================================== training entry point

def train(out: Path, cfg: FAEConfig, zoo_root: Path | None = None, *, smoke: bool = False, resume: bool = False, allow_missing: bool = False,
          include_unqualified: bool = False, checkpoint_every: int = 1_000, log_every: int = 100, log=print, v2_zoo_root: Path | None = None,
          v2_arm: str | None = None, snapshot_steps: tuple[int, ...] = ()) -> dict:
    """``smoke``: a tiny model and budget, on the zoo or, without ``zoo_root``, on synthetic actors."""
    if zoo_root is None and not smoke:
        raise FAEError("--zoo-root is required (only --smoke may run on synthetic actors)")
    if str(jax.config.jax_default_matmul_precision) != "highest" and not smoke:
        raise FAEError("set JAX_DEFAULT_MATMUL_PRECISION=highest before importing jax")
    if zoo_root is None and (v2_zoo_root is not None or v2_arm is not None):
        raise FAEError("the v2 actors are added to those of a v1 root: --zoo-root is required")
    zoo = synthetic_zoo() if zoo_root is None else load_train_zoo(zoo_root, allow_missing, include_unqualified, log, v2_zoo_root, v2_arm)
    if smoke:
        cfg = replace(cfg, **{k: v for k, v in SMOKE.items() if k != "dagger_every" or cfg.dagger_every})
        checkpoint_every, log_every, snapshot_steps = 10, 1, tuple(s for s in snapshot_steps if s <= cfg.steps)
    needs_sim = cfg.dagger_every and cfg.offline_warmstart_steps < cfg.steps
    tr = Trainer(zoo, cfg, MJXCollector(cfg, zoo.provenance["push_mass"]) if needs_sim else None, log)
    log(f"{cfg.mode} (encoder input: {cfg.source_input_mode}): " + ", ".join(f"{f} {len(p)} policies" for f, p in tr.policies.items()) + f", {len(tr.regimes)} regimes, {cfg.steps} steps"
        + (f"; decoder coordinates: {cfg.target_norm_mode}" if cfg.target_norm_mode != "pooled" else ""))
    if cfg.cross_body_weight:
        log(f"InfoNCE: {int(tr.near.sum()) // 2} pairs of regimes are closer than {cfg.nce_exclude_dist} and no negatives: "
            f"{[(tr.regimes[i], tr.regimes[j]) for i, j in np.argwhere(np.triu(tr.near))]}")
    return tr.fit(out, resume, checkpoint_every, log_every, smoke=smoke, log=log, snapshot_steps=snapshot_steps)


# ====================================================================== evaluation: rows, jobs, statistics

def eval_rows(plan: dict, split: str, allow_sealed: bool = False) -> list[dict]:
    """``heldout`` = ``seen_unseen_seed`` (seed 2 of the train regimes) + ``dev``. ``sealed`` only with ``allow_sealed``. The splits
    ``V2_EVAL_SPLITS`` select from a v2 plan."""
    if split in V2_EVAL_SPLITS:
        return sorted((r for r in plan["rows"] if r["role"] == "v2_val" and r["arm"] in V2_EVAL_SPLITS[split]), key=lambda r: r["actor_id"])
    if split not in EVAL_SPLITS:
        raise FAEError(f"split {split!r} not in {EVAL_SPLITS + tuple(V2_EVAL_SPLITS)}")
    if split == "sealed" and not allow_sealed:
        raise FAEError("the sealed split is refused without --allow-sealed")
    roles = {"heldout": ("unseen_policy_seen_regime", "dev"), "dev": ("dev",), "seen_unseen_seed": ("unseen_policy_seen_regime",),
             "train_fit": ("train_fit",), "sealed": ("sealed",)}[split]
    return sorted((r for r in plan["rows"] if r["role"] in roles), key=lambda r: r["actor_id"])


def wrong_regime_donors(rows: list[dict]) -> dict[str, str]:
    """{actor_id: actor_id of the same body and another regime}: a fixed cyclic shift of a hashed regime order."""
    out = {}
    for f in {r["family"] for r in rows}:
        mine = [r for r in rows if r["family"] == f]
        order = sorted({r["regime"] for r in mine}, key=lambda x: E.seed_from("derange", f, x))
        if len(order) < 2:
            raise FAEError(f"{f}: the wrong-regime control needs actors of two regimes")
        for r in mine:
            donor = order[(order.index(r["regime"]) + 1) % len(order)]
            out[r["actor_id"]] = min((x for x in mine if x["regime"] == donor), key=lambda x: (x["seed"] != r["seed"], x["seed"]))["actor_id"]
    return out


@functools.lru_cache(maxsize=None)
def _env(family: str, regime: str, push_mass: str) -> E.GeneralRegimeNativeEnv:
    return E.GeneralRegimeNativeEnv(family, regime_spec(regime), push_mass)


def run_cell(job: tuple) -> dict:
    """One actor in one regime on episodes 0 .. n-1 of the shared namespace (the same resets and pushes for every actor of
    the body). ``partners``: actors whose actions are compared with this actor's on the states it visits."""
    family, regime, push_mass, path, partners, n, horizon = job
    env = _env(family, regime, push_mass)
    actor = T.zero_actor(env.action_size) if path is None else T.NumpyActor(T.load_encoder_actor(path, "folded"))
    eps = [E.run_episode(env, actor, env.episode_start(EVAL_NAMESPACE, e), horizon, record=bool(partners)) for e in range(n)]
    out = {k: [float(e[k]) for e in eps] for k in ("score", "survival_frac", "commanded_distance")}
    if partners:
        obs, act = (np.concatenate([e["trace"][k] for e in eps]) for k in ("obs", "act"))
        ok = np.isfinite(obs).all(1)
        out["rmse"] = {p: float(np.sqrt(np.mean((T.NumpyActor(T.load_encoder_actor(p, "folded"))(obs[ok]) - act[ok]) ** 2))) for p in partners}
    return out


def run_jobs(jobs: list[tuple], workers: int) -> list[dict]:
    if workers <= 1:
        return [run_cell(j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(run_cell, jobs))


def paired_bootstrap(D: np.ndarray, cluster: list, draws: int, seed: int = 0) -> dict:
    """Mean and 95 % interval of paired differences D (rows, episodes). Regimes (``cluster``) and episodes are resampled
    together; episodes are shared by all rows because the resets are. With one cluster only episodes are resampled, so the
    interval then says nothing about other policies or regimes."""
    names = sorted(set(cluster))
    C = np.array([np.mean([d for d, c in zip(D, cluster) if c == n], 0) for n in names])
    rng = np.random.default_rng(seed)
    r = rng.integers(len(C), size=(draws, len(C)))
    e = rng.integers(C.shape[1], size=(draws, C.shape[1]))
    m = np.array([C[i][:, j].mean() for i, j in zip(r, e)])
    return {"mean": float(C.mean()), "ci95": [float(x) for x in np.percentile(m, [2.5, 97.5])], "n_rows": len(D), "n_clusters": len(C),
            "n_episodes": int(C.shape[1]), "resampled": "clusters and episodes" if len(C) > 1 else "episodes only"}


def recovered(cells: list[dict], ref: str) -> float | None:
    """sum (z_true - ref) / sum (teacher - ref) over rows; None when the teachers have no advantage over ``ref``."""
    rows = [c for c in cells if c.get("teacher") is not None]
    den = sum(np.mean(c["teacher"]["score"]) - np.mean(c[ref]["score"]) for c in rows)
    return float(sum(np.mean(c["z_true"]["score"]) - np.mean(c[ref]["score"]) for c in rows) / den) if den > 1e-6 else None


def retrieval(Z: np.ndarray, rows: list[dict], query: np.ndarray, draws: int = 64, seed: int = 0) -> dict:
    """Test C. For every query (body a) and gallery body b != a: one random actor per regime (balanced), ranked by cosine.
    Actors that share the query's PPO seed are never in its gallery. Macro over regimes, then over the directions."""
    body, regime = (np.array([r[k] for r in rows]) for k in ("family", "regime"))
    lineage, rng = np.array([r["ppo_seed"] for r in rows]), np.random.default_rng(seed)
    Zn, per = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-300), {}
    for a, b in DIRECTIONS:
        top, rr, n_reg = {}, {}, []
        for q in np.flatnonzero(query & (body == a)):
            pool = {g: np.flatnonzero((body == b) & (regime == g) & (lineage != lineage[q])) for g in np.unique(regime[body == b])}
            pool = {g: v for g, v in pool.items() if len(v)}
            if regime[q] not in pool or len(pool) < 2:
                continue
            names = list(pool)
            s = np.stack([(Zn[rng.choice(pool[g], draws)] @ Zn[q]) for g in names], 1)                  # (draws, regimes)
            t = s[:, [names.index(regime[q])]]
            rank = 1 + (s > t).sum(1) + 0.5 * ((s == t).sum(1) - 1)                                        # ties: average rank
            top.setdefault(regime[q], []).append(np.mean(rank == 1))
            rr.setdefault(regime[q], []).append(np.mean(1 / rank))
            n_reg.append(len(names))
        if top:
            n = float(np.mean(n_reg))
            per[f"{a}->{b}"] = {"top1": float(np.mean([np.mean(v) for v in top.values()])), "mrr": float(np.mean([np.mean(v) for v in rr.values()])),
                                "chance_top1": float(np.mean([1 / k for k in n_reg])),
                                "chance_mrr": float(np.mean([np.mean(1 / np.arange(1, k + 1)) for k in n_reg])),
                                "n_queries": len(n_reg), "gallery_regimes": n,
                                "top1_by_regime": {str(g): float(np.mean(v)) for g, v in top.items()}}
    if not per:
        return {"available": False, "reason": "no query has a gallery with its own and another regime"}
    return {"available": True, **{k: float(np.mean([v[k] for v in per.values()])) for k in ("top1", "mrr", "chance_top1", "chance_mrr")},
            "directions": per}


def is_physics_only(regime: str) -> bool:
    """Same forward reward, different physics."""
    return regime_spec(regime).reward == "forward"


# Preregistered (2026-12-15), three times the 18 % / 15 % of the v1 joint model on its unseen seeds / regimes
WALKER_RECOVERY = {"v2_val_anchor": 0.54, "v2_val_continuous": 0.45}
MIN_RECIPROCAL = 4


def v2_validation(rep: dict, rows: list[dict]) -> dict:
    """The ice/grip swap of every direction over the fresh source seeds, and the criteria per arm:

      walker_recovery    Test A, Walker: sum (z_true - zero action) / sum (teacher - zero action) >= ``WALKER_RECOVERY``
      beats_source_mean  Test B, all directions pooled: lower 95 % bound of z_true - source-body mean > 0
      reciprocal_swap    anchors only: in at least 4 of 6 directions both sides of the swap (ice actor better in ice, grip actor
                         better in grip) are positive for EVERY fresh source seed. ``reciprocal_seed_mean`` is the weaker reading,
                         both sides positive on average over the seeds; it is reported and decides nothing.

    ``pass`` is None, and the verdict INCOMPLETE, where a test was not run or an actor of the arm is missing."""
    out, sign = {"arms": {}}, lambda b: "+" if b["ci95"][0] > 0 else "-" if b["ci95"][1] < 0 else "0"  # noqa: E731
    A, B, missing = rep.get("test_A"), rep.get("test_B"), set(rep["missing"])
    arms = sorted({r["arm"] for r in rows})
    if B and "v2_val_anchor" in arms:
        out["ice_grip_directions"] = {}
        for d in (f"{a}->{b}" for a, b in DIRECTIONS):
            seeds = {str(s): B["ice_grip_source_swap"][k] for s in V.ANCHOR_VAL_SEEDS if (k := f"{d}/s{s}") in B["ice_grip_source_swap"]}
            side = {s: {h: x[f"margin_in_{h}"]["mean"] for h in SWAP} for s, x in seeds.items()}
            full = len(seeds) == len(V.ANCHOR_VAL_SEEDS)
            out["ice_grip_directions"][d] = {
                "seeds": {s: {"margins": side[s], "interaction": x["interaction"], "sign": sign(x["interaction"]), "reciprocal": x["reciprocal"]}
                          for s, x in seeds.items()},
                "signs": "".join(sign(x["interaction"]) for x in seeds.values()), "reciprocal": all(x["reciprocal"] for x in seeds.values()) if full else None,
                "reciprocal_seed_mean": all(np.mean([m[h] for m in side.values()]) > 0 for h in SWAP) if full else None}
    for arm in arms:
        done, checks = not missing & {r["actor_id"] for r in rows if r["arm"] == arm}, {}
        a, b = (t and t["groups"].get(g) for t, g in ((A, f"{arm}/walker"), (B, arm)))
        value = a and a["recovered_over_zero"]
        checks["walker_recovery"] = {"value": value, "threshold": WALKER_RECOVERY[arm], "pass": value >= WALKER_RECOVERY[arm] if done and value is not None else None}
        value = b and b["true_minus_mean"]["ci95"][0]
        checks["beats_source_mean"] = {"value": value, "threshold": 0.0, "pass": value > 0 if done and value is not None else None}
        if arm == "v2_val_anchor":
            got = [x["reciprocal"] for x in out.get("ice_grip_directions", {}).values()]
            checks["reciprocal_swap"] = {"value": sum(map(bool, got)) if got else None, "threshold": MIN_RECIPROCAL,
                                         "pass": sum(got) >= MIN_RECIPROCAL if done and got and None not in got else None}
        ok = [c["pass"] for c in checks.values()]
        out["arms"][arm] = {"checks": checks, "verdict": "FAIL" if False in ok else "INCOMPLETE" if None in ok else "PASS",
                            "walker_survival": a and {k: a["survival"][k] for k in ("teacher", "z_true")}}
    return out


# ====================================================================== evaluation: tests A, B, C

def run_eval(ckpt: Path, zoo_root: Path, out: Path, split: str = "heldout", n_resets: int = 16, workers: int = 1, allow_sealed: bool = False,
             tests: str = "ABC", boot_draws: int = 10_000, horizon: int | None = None, log=print, v2_zoo_root: Path | None = None) -> dict:
    """``zoo_root`` is the v1 root. The splits of ``V2_EVAL_SPLITS`` read their actors from ``v2_zoo_root``, all others ignore it."""
    ck, zoo_root, out, v2 = Checkpoint(ckpt), Path(zoo_root), Path(out), split in V2_EVAL_SPLITS
    if v2 and v2_zoo_root is None:
        raise FAEError(f"split {split!r} needs the v2 zoo root")
    plan = load_joint_plans(zoo_root, v2_zoo_root)[1] if v2 else T.load_plan(zoo_root)
    zoo_root = Path(v2_zoo_root) if v2 else zoo_root
    rows = eval_rows(plan, split, allow_sealed)
    if out.exists() and any(out.iterdir()):
        raise FAEError(f"{out} is not empty")
    if ck.cfg.mode == "autodecoder":
        if split != "train_fit":
            raise FAEError("an autodecoder checkpoint has latents for its training policies only: use --eval-split train_fit")
        tests = "A"
    prov = ck.rec["provenance"]
    if prov["config_sha256"] is not None and prov["config_sha256"] != plan["config_sha256"]:
        raise FAEError("the checkpoint was trained on a zoo with another configuration")
    present = [r for r in rows if r["family"] in ck.bodies and (actor_path(zoo_root, r) / "metadata.json").exists()]
    if ck.cfg.mode == "autodecoder":
        present = [r for r in present if r["actor_id"] in ck.train_ids]
    missing = sorted({r["actor_id"] for r in rows} - {r["actor_id"] for r in present})
    if not present:
        raise FAEError(f"no complete actor in split {split!r}")
    seen = sorted(ck.train_ids & {r["actor_id"] for r in present})
    if seen and split != "train_fit":
        raise FAEError(f"held-out actors were used in training: {seen[:5]}")
    # ---- encode: weights and the public body only
    z, teacher, qualified = {}, {}, {}
    for r in present:
        path = actor_path(zoo_root, r)
        raw, _, meta = S.load_actor(path, r, plan)
        i, f = r["actor_id"], r["family"]
        z[i] = ck.table_latent(i, f) if ck.cfg.mode == "autodecoder" else ck.encode(raw, f)
        teacher[i], qualified[i] = str(path), bool(meta.get("qualified", True))
    log(f"{len(present)} actors encoded, {len(missing)} missing, split {split}")
    rep = {"kind": "general_fae_eval", "ckpt": str(ck.path), "ckpt_sha256": ck.rec["weights_sha256"], "mode": ck.cfg.mode, "step": ck.rec["step"],
           "source_input_mode": ck.cfg.source_input_mode, "exclude_family_friction_below": ck.cfg.exclude_family_friction_below,
           "target_norm_mode": ck.cfg.target_norm_mode, "use_z_res_prior_only": ck.cfg.use_z_res_prior_only, "smoke": ck.rec["smoke"], "split": split, "plan_sha256": plan["plan_sha256"], "n_resets": n_resets, "boot_draws": boot_draws,
           "namespace": EVAL_NAMESPACE, "missing": missing, "not_qualified": [i for i, q in qualified.items() if not q],
           "actor_ids": [r["actor_id"] for r in present], "git_rev": T._git_rev()}

    # ---- decoded actors and deduplicated simulator jobs
    pm, jobs, probes, rng = plan["push_mass"], {}, {}, np.random.default_rng(0)

    def decoded(name: str, zz: np.ndarray, target: str) -> str:
        d = out / "decoded" / target / name
        if str(d) not in probes:
            w = ck.decode(zz, target)
            write_actor(d, w)
            (mu, sigma), T_ = ck.norm[target], ck.templates(target)
            full = ck.decoder_latent(zz, T_)
            y = rng.normal(size=(64, len(mu)))
            gap = np.abs(S.mlp_logits_and_jacobian(T.load_encoder_actor(d, "folded"), mu + sigma * y)[0] - W.actor_logits(T_, y, full, np)).max()
            if not gap <= PARITY_TOL:
                raise FAEError(f"{d}: exported actor differs from the decoder by {gap:.2e}")
            probes[str(d)] = float(gap)
        return str(d)

    def cell(family, regime, path, partners=()):
        key = (family, regime, pm, path, tuple(partners), n_resets, horizon)
        jobs.setdefault(key, None)
        return key

    by_id = {r["actor_id"]: r for r in present}
    donor = wrong_regime_donors(present) if set(tests) & set("AB") else {}
    at = {(r["family"], r["regime"], r["seed"]): r["actor_id"] for r in present}
    A, B, crossA, crossB = [], [], {}, {}
    if "A" in tests:
        for i, r in by_id.items():
            f, reg = r["family"], r["regime"]
            paths = {"z_true": decoded(i, z[i], f), "z_wrong_regime": decoded(donor[i], z[donor[i]], f), "z_body_mean": decoded("body_mean", ck.z_mean(f), f)}
            A.append({"actor_id": i, "body": f, "regime": reg, "split": r.get("arm", r["role"]), "wrong_donor": donor[i], "paths": paths, "teacher_path": teacher[i],
                      "teacher": cell(f, reg, teacher[i], paths.values()), "zero": cell(f, reg, None),
                      **{k: cell(f, reg, p, (teacher[i],)) for k, p in paths.items()}})
        for f in ck.bodies:
            for s in sorted({r["seed"] for r in present}):
                if all((f, g, s) in at for g in SWAP):
                    for who in ("teacher", "reconstructed"):
                        crossA[f"{f}/s{s}/{who}"] = {(g, col): cell(f, col, teacher[at[f, g, s]] if who == "teacher" else decoded(at[f, g, s], z[at[f, g, s]], f))
                                                     for g in SWAP for col in SWAP}
    if "B" in tests:
        sem = ck.sem_dim
        for a, b in DIRECTIONS:
            if a not in ck.bodies or b not in ck.bodies:
                continue
            for i, r in by_id.items():
                if r["family"] != a:
                    continue
                reg = r["regime"]
                own = at.get((b, reg, r["seed"])) or next((v for (f, g, _), v in sorted(at.items()) if (f, g) == (b, reg)), None)
                paths = {"z_true": decoded(f"from_{i}", z[i][:sem], b), "z_wrong_regime": decoded(f"from_{donor[i]}", z[donor[i]][:sem], b),
                         "z_body_mean": decoded(f"from_{a}_mean", ck.z_mean(a)[:sem], b)}
                B.append({"source": i, "direction": f"{a}->{b}", "body": b, "regime": reg, **({"split": r["arm"]} if v2 else {}), "wrong_donor": donor[i], "target_teacher": own,
                          "teacher": own and cell(b, reg, teacher[own]), "zero": cell(b, reg, None), **{k: cell(b, reg, p) for k, p in paths.items()}})
            for s in sorted({r["seed"] for r in present}):
                if all((a, g, s) in at for g in SWAP):
                    crossB[f"{a}->{b}/s{s}"] = {(g, col): cell(b, col, decoded(f"from_{at[a, g, s]}", z[at[a, g, s]][:sem], b)) for g in SWAP for col in SWAP}
    if jobs:
        log(f"{len(jobs)} cells x {n_resets} episodes, {workers} workers")
        for k, res in zip(jobs, run_jobs(list(jobs), workers)):
            jobs[k] = res
    for c in A + B:
        c.update({k: jobs[c[k]] for k in ("teacher", "zero", "z_true", "z_wrong_regime", "z_body_mean") if c[k] is not None})
    score = lambda c, k: np.array(c[k]["score"])  # noqa: E731

    def contrast(cells, name):
        groups = [c["regime"] for c in cells]
        mean = lambda k, q: float(np.mean([c[k][q] for c in cells if c[k] is not None] or [np.nan]))  # noqa: E731
        boot = lambda ref: paired_bootstrap(np.array([score(c, "z_true") - score(c, ref) for c in cells]), groups, boot_draws,  # noqa: E731
                                            E.seed_from("boot", name))
        kinds = ("teacher", "z_true", "z_wrong_regime", "z_body_mean", "zero")
        num = lambda x: None if not np.isfinite(x) else x  # noqa: E731
        return {"n": len(cells), "score": {k: num(mean(k, "score")) for k in kinds}, "survival": {k: num(mean(k, "survival_frac")) for k in kinds},
                "true_minus_wrong": boot("z_wrong_regime"), "true_minus_mean": boot("z_body_mean"),
                "recovered_over_mean": recovered(cells, "z_body_mean"), "recovered_over_zero": recovered(cells, "zero")}

    def swap(table):
        """S[actor][column] and the paired interaction (ice in ice - grip in ice) + (grip in grip - ice in grip)."""
        S_ = {k: np.array(jobs[c]["score"]) for k, c in table.items()}
        i, g = SWAP
        own = {h: S_[h, h] - S_[o, h] for h, o in ((i, g), (g, i))}
        return {"matrix": {f"{r}_actor_in_{c}": float(v.mean()) for (r, c), v in S_.items()}, "reciprocal": all(v.mean() > 0 for v in own.values()),
                **{f"margin_in_{h}": paired_bootstrap(v[None], ["-"], boot_draws, 1) for h, v in own.items()},
                "interaction": paired_bootstrap((own[i] + own[g])[None], ["-"], boot_draws, 1)}

    if A:
        for c in A:
            c["action_rmse_teacher_states"] = {k: c["teacher"]["rmse"][p] for k, p in c["paths"].items()}
            c["action_rmse_student_states"] = {k: c[k]["rmse"][c["teacher_path"]] for k in c["paths"]}
        groups = {"all": A} | {f: x for f in ck.bodies if (x := [c for c in A if c["body"] == f])} | {
            s: x for s in sorted({c["split"] for c in A}) if (x := [c for c in A if c["split"] == s])}
        if v2:
            groups |= {f"{s}/{f}": x for s in V2_EVAL_SPLITS[split] for f in ck.bodies if (x := [c for c in A if (c["split"], c["body"]) == (s, f)])}
        rep["test_A"] = {"groups": {n: dict(contrast(x, f"A/{n}"), **{q: {k: float(np.mean([c[q][k] for c in x])) for k in x[0]["paths"]}
                                                                     for q in ("action_rmse_teacher_states", "action_rmse_student_states")})
                                    for n, x in groups.items()}, "ice_grip_crossover": {k: swap(t) for k, t in crossA.items()}, "cells": A}
    if B:
        dirs = sorted({c["direction"] for c in B})
        groups = [("all", B)] + [(d, [c for c in B if c["direction"] == d]) for d in dirs]
        if v2:
            for s in V2_EVAL_SPLITS[split]:
                mine = [c for c in B if c["split"] == s]
                groups += [(n, x) for n, x in ((s, mine), (f"{s}/physics", [c for c in mine if is_physics_only(c["regime"])])) if x]
        rep["test_B"] = {"groups": {n: contrast(x, f"B/{n}") for n, x in groups},
                         "ice_grip_source_swap": {k: swap(t) for k, t in crossB.items()}, "cells": B}
        if crossB:
            tot = [np.array(jobs[t[g, g]]["score"]) - np.array(jobs[t[o, g]]["score"]) for t in crossB.values() for g, o in (SWAP, SWAP[::-1])]
            D = np.array([x + y for x, y in zip(tot[::2], tot[1::2])])
            rep["test_B"]["ice_grip_interaction_pooled"] = paired_bootstrap(D, list(crossB), boot_draws, 2)
    if "C" in tests:
        Z, order = np.array([z[r["actor_id"]][:ck.sem_dim] for r in present]), present
        centred = Z - np.array([ck.z_mean(r["family"])[:ck.sem_dim] for r in order])
        phys = np.array([is_physics_only(r["regime"]) for r in order])
        rep["test_C"] = {"primary": "cosine of z_sem, all regimes", "body_mean": "training policies of the body, from the checkpoint"}
        for geo, X in (("cosine", Z), ("cosine_body_centred", centred)):
            sub = lambda on: retrieval(X[on], [r for r, k in zip(order, on) if k], np.ones(int(on.sum()), bool))  # noqa: B023, E731
            rep["test_C"][geo] = {"all_regimes": sub(np.ones(len(order), bool)), "physics_only_regimes": sub(phys), "skill_regimes": sub(~phys),
                                  "physics_only_queries_full_gallery": retrieval(X, order, phys), "skill_queries_full_gallery": retrieval(X, order, ~phys)}
    if v2:
        rep["v2_validation"] = v2_validation(rep, rows)
    rep["max_export_gap"] = max(probes.values(), default=None)
    atomic_write_bytes(out / "latents.npz", T._npz_bytes({"z": np.array([z[r["actor_id"]] for r in present]), "actor_id": np.array(rep["actor_ids"])}))
    atomic_write_bytes(out / "summary.txt", render_summary(rep).encode())
    atomic_write_json(out / "eval.json", rep)
    return rep


def render_summary(rep: dict) -> str:
    n = lambda x, f="+.3f": "n/a" if x is None else format(x, f)  # noqa: E731
    ci = lambda b: f"{b['mean']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]"  # noqa: E731
    lines = [f"general_fae {rep['mode']} step {rep['step']}, split {rep['split']}: {len(rep['actor_ids'])} actors, {len(rep['missing'])} missing, "
             f"{len(rep['not_qualified'])} not qualified, {rep['n_resets']} paired resets" + ("  [SMOKE]" if rep["smoke"] else "")]
    for t, title in (("test_A", "Test A: same body"), ("test_B", "Test B: cross body (teacher = the target body's own specialist)")):
        if t not in rep:
            continue
        lines += ["", title, f"  {'group':27s}{'n':>4s} {'teacher':>8s}{'z_true':>8s}{'wrong':>8s}{'mean':>8s}{'zero':>8s}  "
                  f"{'true - wrong [95% CI]':28s}{'true - mean [95% CI]':28s}recovered over mean / zero"]
        for g, c in rep[t]["groups"].items():
            lines.append(f"  {g:27s}{c['n']:4d} " + "".join(f"{n(c['score'][k]):>8s}" for k in ("teacher", "z_true", "z_wrong_regime", "z_body_mean", "zero"))
                         + f"  {ci(c['true_minus_wrong']):28s}{ci(c['true_minus_mean']):28s}{n(c['recovered_over_mean'], '.0%')} / {n(c['recovered_over_zero'], '.0%')}")
            if t == "test_A":
                a, b = c["action_rmse_teacher_states"], c["action_rmse_student_states"]
                rmse = lambda x: " / ".join(f"{x[k]:.3f}" for k in ("z_true", "z_wrong_regime", "z_body_mean"))  # noqa: E731
                lines.append(f"  {'':31s} survival {n(c['survival']['teacher'], '.2f')} -> {n(c['survival']['z_true'], '.2f')}; action RMSE "
                             f"true / wrong / mean: teacher states {rmse(a)}; student states {rmse(b)}")
        for k, s in rep[t].get("ice_grip_crossover", rep[t].get("ice_grip_source_swap", {})).items():
            lines.append(f"  ice/grip {k:32s} " + "  ".join(f"{m} {v:+.3f}" for m, v in s["matrix"].items())
                         + f"  interaction {ci(s['interaction'])}{'  reciprocal' if s['reciprocal'] else ''}")
        if "ice_grip_interaction_pooled" in rep[t]:
            lines.append(f"  ice/grip interaction pooled over directions {ci(rep[t]['ice_grip_interaction_pooled'])}")
    if "test_C" in rep:
        lines += ["", "Test C: cross-robot retrieval from z_sem (macro over regimes and directions)"]
        for geo in ("cosine", "cosine_body_centred"):
            for k, r in rep["test_C"][geo].items():
                lines.append(f"  {geo:21s}{k:36s}" + (f"top-1 {r['top1']:.2f} (chance {r['chance_top1']:.2f})  MRR {r['mrr']:.2f} "
                                                      f"(chance {r['chance_mrr']:.2f})" if r["available"] else "n/a"))
    if "v2_validation" in rep:
        v = rep["v2_validation"]
        if v.get("ice_grip_directions"):
            lines += ["", "Ice/grip swap per direction over the fresh source seeds (interaction [95% CI over resets]; margins in ice, in grip)"]
            for d, x in v["ice_grip_directions"].items():
                lines.append(f"  {d:22s} signs {x['signs']:3s} " + "  ".join(f"s{s} {ci(y['interaction'])} ({y['margins']['ice']:+.3f}, {y['margins']['grip']:+.3f})"
                                                                         for s, y in x["seeds"].items())
                             + ("  reciprocal in every seed" if x["reciprocal"] else "  reciprocal on average only" if x["reciprocal_seed_mean"] else ""))
        for arm, x in v["arms"].items():
            lines += ["", f"Preregistered criteria, {arm}: {x['verdict']}"]
            for k, c in x["checks"].items():
                lines.append(f"  {k:18s} {n(c['value'], '+.3f' if k != 'reciprocal_swap' else 'd'):>7s}  needs {'>' if k == 'beats_source_mean' else '>='} "
                             f"{c['threshold']}  {'undecided' if c['pass'] is None else 'pass' if c['pass'] else 'fail'}")
    return "\n".join(lines) + "\n"


def default_norms() -> dict:
    """A nominal (mean, scale) per body for a parity check without a checkpoint."""
    return {f: (S.nominal_home_obs(f), public_body(f)["ports"].obs_unit.copy()) for f in E.BODIES}


def verify_parity(ckpt: Path | None = None, cfg: FAEConfig | None = None, seed: int = 0) -> dict:
    """Export parity of a checkpoint, or of a randomly initialized decoder."""
    if ckpt is not None:
        ck = Checkpoint(ckpt)
        return verify_export_parity(ck.params["dec"], ck.cfg, ck.norm, {f: ck.z_mean(f) for f in ck.bodies})
    cfg = cfg or FAEConfig()
    params = _codec(cfg)["init_dec"](jax.random.PRNGKey(seed), W.graph_arrays(public_body(E.BODIES[0])["graph"]))["params"]
    return verify_export_parity(params, cfg, default_norms())
