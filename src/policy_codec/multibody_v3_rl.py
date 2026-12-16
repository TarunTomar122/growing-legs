"""multibody_v3_rl: the decoder of a ``multibody_fae`` checkpoint, trained for return over many shapes of every family (step 2B, stage 1).

    z_sem  = E(theta_A, G_A)                        the checkpoint's encoder, frozen
    theta' = D([z_sem | z_res_prior(G_B)], G_B)     the checkpoint's decoder, trained by PPO on body B in the source's regime

This is ``general_fae_v3_rl`` with prior_mode graph_prior; loss, optimizers, warm-up, KL stop, iteration, resume and file loop are its code. New here:

Bodies (``shape_pool``). Every family trains on K shapes of its one shape field (``multibody_zoo.SHAPE_FIELDS``):
  discrete     the training shapes of the checkpoint (0.80, 1.00, 1.20)
  continuous   ``continuous_shapes`` multipliers: half of them evenly spaced in [0.75, 0.86], the others in [0.94, 1.25], ends included
No training body may lie strictly inside (0.86, 0.94), around the held-out 0.90, or above 1.25. The check reads the multiplier off the body that is
simulated, not off its label, and a run from a zoo also refuses every body of the plan's ``dev_shape`` role.
No policy of a new shape exists or is needed: coordinates are ``xml_target_norm`` of its graph and the reward is computed from its own units.

Environments. Each of a family's ``num_envs`` environments keeps one (shape, regime) pair for the whole run; all pairs get the same number, up to one.
The policy of that regime that supplies z_sem changes every iteration: all training bodies in strict turn, the seeds of a body in turn (``ShapeSlots``).
MJX compiles once per family; shape, regime and push size are per-environment arguments (``multibody_zoo.MJXEnv.bind``).

Decoder. D runs once per update and family, vmapped over the K graphs; trajectories index the result. Only the templates in ``GRAPH_LEAVES`` depend on
the graph. The others are plain parameters of D and stay unbatched, so no W2 is copied per environment (and ``out_axes`` None fails if that changes).

Critic, one per family: [y | noisy z_sem | regime coordinates and objective | shape scale], scale = (multiplier - 1) / 0.25. The last two reach neither the
actor nor the export.

``wta_bc_weight`` > 0 (--copy-bc-weight) adds the action error to the closest teacher of the environment's regime on the nearest training shape of its family
that has one, decaying linearly to 0. Default 0: return alone.

Files are ``multibody_fae`` checkpoints with ``use_z_res_prior_only``: the encoder, the latent dimensions and the recorded ``bodies`` are the base
checkpoint's, so ``multibody_fae.run_eval`` reads them as they are. ``v3.shape_pool`` lists the bodies that were trained on; the evaluator needs it.

Export parity is checked before training and on every write, on two groups of graphs (``v3.parity_summary``):
  training_rl  the checkpoint's bodies and the whole pool
  held_out     0.90 and 1.30 of every trained family, and Hopper at 0.80, 0.90 and 1.20 (``held_out_shapes``)
Of the held-out bodies it reads the XML alone (graph and ``xml_target_norm``). Latents are those of training actors and random ones, observations are random;
no actor, trajectory or score of a held-out body is opened, and nothing is fitted to these graphs.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.traverse_util import flatten_dict

from . import general_encoder_screen as S
from . import general_fae as F
from . import general_fae_v3_rl as R
from . import general_zoo_env as E
from . import general_zoo_train as T
from . import multibody_fae as M
from . import multibody_zoo as Z
from . import wall2_rl_3body as W

SHAPE_POOLS = ("discrete", "continuous")
HOLDOUT = (0.86, 0.94)                   # open interval
RANGES = ((0.75, HOLDOUT[0]), (HOLDOUT[1], 1.25))
MAX_SHAPE = RANGES[1][1]
HELD_OUT_MULTIPLIERS = (0.90, 1.30)       # of every trained family: inside HOLDOUT, and beyond MAX_SHAPE
HOPPER_MULTIPLIERS = (0.80, 0.90, 1.20)  # Hopper is never trained on here
SCALE_UNIT = 0.25                        # the critic reads (multiplier - 1) / SCALE_UNIT
GRAPH_LEAVES = ("W1", "W3", "b3", "V3", "Bm3", "gate", "z_res_prior")
SHARED_LEAVES = ("b1", "B1", "W2", "b2", "U2", "V2", "C2", "Bm2", "U3", "C3")
AXES = {**dict.fromkeys(GRAPH_LEAVES, 0), **dict.fromkeys(SHARED_LEAVES)}


class MultiBodyV3Error(R.V3Error):
    """Fail-closed refusal."""


@dataclass(frozen=True)
class MultiBodyV3Config(R.V3Config):
    """``num_envs`` is per family."""

    actor_lr: float | None = 3e-5
    critic_warmup_iters: int = 10
    target_kl: float = 0.03
    latent_noise_scale: float = 0.3
    init_log_std: float = -0.7
    prior_mode: str = "graph_prior"
    shape_pool: str = "discrete"
    continuous_shapes: int = 12          # per family; unused with discrete

    def __post_init__(self):
        super().__post_init__()
        if self.prior_mode != "graph_prior" or self.init != "v2":
            raise MultiBodyV3Error("multi-body training starts from the checkpoint's decoder with prior_mode graph_prior")
        if self.shape_pool not in SHAPE_POOLS or self.continuous_shapes < 2:
            raise MultiBodyV3Error(f"shape_pool {self.shape_pool!r} not in {SHAPE_POOLS}, or continuous_shapes < 2")


# ====================================================================== shapes

@dataclass(frozen=True)
class Shape:
    spec: Z.BodySpec
    multiplier: float

    @property
    def graph(self):
        return Z.build_body(self.spec).graph

    def to_json(self) -> dict:
        return {"body_id": self.spec.body_id, "multiplier": self.multiplier, "spec": self.spec.to_json(), "public_graph_sha256": E.public_graph_sha256(self.graph)}


def _nominal(family: str) -> float:
    return getattr(Z._ALL_FAMILIES[family].params_cls(), Z.SHAPE_FIELDS[family])


def shape_multiplier(spec: Z.BodySpec) -> float:
    """What the body's shape field is in units of nominal. Refuses a body that differs from nominal in anything else."""
    field, o = Z.SHAPE_FIELDS[spec.family], dict(spec.overrides)
    if set(o) - {field}:
        raise MultiBodyV3Error(f"{spec}: changes {sorted(set(o) - {field})}, not only {field}; its place relative to the held-out shapes is undefined")
    return round(o.get(field, _nominal(spec.family)) / _nominal(spec.family), 9)


def multiplier_spec(family: str, x: float) -> Z.BodySpec:
    """``multibody_zoo.shape_spec`` for whole percentages; otherwise the label gives the multiplier in 1e-4 (``ant__x07720``)."""
    if abs(100 * x - round(100 * x)) < 1e-9:
        return Z.shape_spec(family, x)
    return Z.BodySpec(family, ((Z.SHAPE_FIELDS[family], _nominal(family) * x),), f"x{round(1e4 * x):05d}")


def continuous_multipliers(n: int) -> list[float]:
    """n // 2 values in [0.75, 0.86] and the rest in [0.94, 1.25], evenly spaced, rounded to 1e-4."""
    return [round(float(x), 4) for (a, b), k in zip(RANGES, (n // 2, n - n // 2)) for x in np.linspace(a, b, k)]


def check_training_shapes(shapes: Iterable[Shape]) -> None:
    """Refuses bodies in the held-out interval or above the largest training shape."""
    bad = [f"{s.spec} ({shape_multiplier(s.spec):g})" for s in shapes
           if HOLDOUT[0] + 1e-9 < shape_multiplier(s.spec) < HOLDOUT[1] - 1e-9 or shape_multiplier(s.spec) > MAX_SHAPE + 1e-9]
    if bad:
        raise MultiBodyV3Error(f"training shapes inside the held-out interval {HOLDOUT} or above {MAX_SHAPE}: {bad}")


def shape_pool(ck: M.Checkpoint, cfg: MultiBodyV3Config) -> dict[str, list[Shape]]:
    """{trained family: its K training shapes, ascending}. Deterministic: no seed enters."""
    own = [Z.BodySpec.from_json(b["spec"]) for b in ck.bodies.values()]
    pool = {f: [s for s in own if s.family == f] if cfg.shape_pool == "discrete" else [multiplier_spec(f, x) for x in continuous_multipliers(cfg.continuous_shapes)]
            for f in E.BODIES if f in ck.rec["train_families"]}
    pool = {f: sorted((Shape(s, shape_multiplier(s)) for s in specs), key=lambda s: s.multiplier) for f, specs in pool.items()}
    every = [s for shapes in pool.values() for s in shapes]
    check_training_shapes(every)
    need = max(b["min_rounds"] for b in Z.check_bodies(s.spec for s in every).values())
    if need > ck.cfg.dec_mp_steps:
        raise MultiBodyV3Error(f"the decoder has {ck.cfg.dec_mp_steps} message-passing rounds, the pool needs {need}")
    if any(len({M.bucket_name(s.graph) for s in shapes}) != 1 for shapes in pool.values()):
        raise MultiBodyV3Error("the shapes of one family must have one topology")
    return pool


def held_out_shapes(families: Iterable[str], dec_mp_steps: int) -> list[Shape]:
    """The public held-out bodies on which every export is checked, built from their ``BodySpec`` alone."""
    which = [(f, x) for f in families for x in HELD_OUT_MULTIPLIERS] + [("hopper", x) for x in HOPPER_MULTIPLIERS]
    shapes = [Shape(Z.shape_spec(f, x), x) for f, x in which]
    need = max(b["min_rounds"] for b in Z.check_bodies(s.spec for s in shapes).values())
    if need > dec_mp_steps:
        raise MultiBodyV3Error(f"the decoder has {dec_mp_steps} message-passing rounds, the held-out bodies need {need}")
    return shapes


def check_not_held_out(pool: dict[str, list[Shape]], plan: dict) -> None:
    held = {b["public_graph_sha256"]: i for i, b in plan["bodies"].items() if b["role"] != "train_shape"}
    bad = [f"{s.spec} = {held[h]}" for v in pool.values() for s in v if (h := E.public_graph_sha256(s.graph)) in held]
    if bad:
        raise MultiBodyV3Error(f"held-out bodies of the zoo plan in the training pool: {bad}")


# ====================================================================== base checkpoint and its training population

def load_base(path: Path, smoke: bool = False) -> M.Checkpoint:
    ck = M.Checkpoint(path)
    if "v3" in ck.rec or ck.cfg.use_z_res_prior_only:
        raise MultiBodyV3Error(f"{path}: needs an autoencoder checkpoint of multibody_fae, not one of this module")
    if ck.rec["smoke"] and not smoke:
        raise MultiBodyV3Error(f"{path}: a smoke checkpoint; only --smoke may use it")
    return ck


def check_population(ck: M.Checkpoint, zoo: F.TrainZoo) -> F.TrainZoo:
    """Exactly the actors that the checkpoint was trained on, to the bit (``zoo_sha256``)."""
    if any(p["role"] != "train_shape" or E.get_regime(p["regime"]).split != "train" for p in zoo.policies):
        raise MultiBodyV3Error("a source policy is not of a training shape and a training regime")
    if sorted(p["actor_id"] for p in zoo.policies) != sorted(ck.rec["train_actor_ids"]) or zoo.sha256() != ck.rec["zoo_sha256"]:
        raise MultiBodyV3Error("the source policies are not the ones that the checkpoint was trained on")
    return zoo


def load_training_population(ck: M.Checkpoint, zoo_root: Path, log=print) -> F.TrainZoo:
    """The checkpoint's own training actors, through the loader that opens ``train_shape`` rows only."""
    prov, want = ck.rec["provenance"], set(ck.rec["train_actor_ids"])
    zoo = M.load_train_zoo(zoo_root, ck.cfg.exclude_families, True, bool(prov.get("unqualified_included")), log)
    if prov["plan_sha256"] != zoo.provenance["plan_sha256"]:
        raise MultiBodyV3Error("the checkpoint was trained on another zoo plan")
    foreign = sorted(want - {p["actor_id"] for p in zoo.policies})
    if foreign:
        raise MultiBodyV3Error(f"{len(foreign)} training actors of the checkpoint are not complete training actors of this root: {foreign[:5]}")
    return check_population(ck, F.TrainZoo([p for p in zoo.policies if p["actor_id"] in want], prov))


# ====================================================================== environments

class ShapeSlots:
    """Environment e of family f keeps shape ``shape[f][e]`` (an index into the pool) and regime ``regimes[f][e]``; ``sources(i, f)[e]`` is the policy that
    conditions it in iteration i."""

    def __init__(self, policies: list[dict], n_shapes: dict[str, int], num_envs: int, seed: int):
        self.families, names, rng = tuple(n_shapes), sorted({p["regime"] for p in policies}), np.random.default_rng([seed, 11])
        self.pools, self.shape, self.regimes = {}, {}, {}
        for r in names:                                                          # one full turn: every body equally often, and each of its seeds equally often
            own = [rng.permutation([i for i, p in enumerate(policies) if (p["regime"], p["body_id"]) == (r, b)]) for b in sorted({p["body_id"] for p in policies if p["regime"] == r})]
            self.pools[r] = np.array([x[k % len(x)] for k in range(math.lcm(*map(len, own))) for x in own])
        for f, K in n_shapes.items():
            pairs = [(s, r) for s in range(K) for r in names]
            if num_envs < len(pairs):
                raise MultiBodyV3Error(f"{f}: {num_envs} environments cannot hold {K} shapes x {len(names)} regimes")
            chosen = [pairs[i] for i in np.resize(rng.permutation(len(pairs)), num_envs)]
            self.shape[f], self.regimes[f] = np.array([s for s, _ in chosen]), [r for _, r in chosen]
        self._rank = {f: [k for k, _ in R.RegimeSlots._occurrence(rs)] for f, rs in self.regimes.items()}

    def sources(self, iteration: int, family: str) -> np.ndarray:
        """The k-th environment of a regime is k places further in that regime's turn, and everyone moves on by one per iteration."""
        at = iteration + self.families.index(family)
        return np.array([self.pools[r][(at + k) % len(self.pools[r])] for r, k in zip(self.regimes[family], self._rank[family])])


class ShapeSim(R.RegimeSim):
    """One family's MJX environments, each with the body, physics, pushes and reward of its own (shape, regime)."""

    def __init__(self, trees: M.MultiBodyCollector, family: str, slots: list[tuple[Z.BodySpec, str]]):
        names = list(dict.fromkeys(slots))
        self.base, at = trees.env(family), jnp.array([names.index(x) for x in slots])
        stacked = jax.tree.map(lambda *x: jnp.stack(x), *[trees.tree(family, x, None) for x in names])
        self.tree, self.horizon = jax.tree.map(lambda x: x[at], stacked), self.base.horizon


# ====================================================================== learner

class Learner(R.Learner):
    """``general_fae_v3_rl.Learner`` where a key is a family with K shapes. ``slot_shape``: {family: pool index of each environment}."""

    def __init__(self, fcfg: M.MultiBodyConfig, pool: dict[str, list[Shape]], slot_shape: dict[str, np.ndarray], cfg: MultiBodyV3Config):
        if not fcfg.use_z_res_prior_only:
            raise MultiBodyV3Error("the codec configuration must have use_z_res_prior_only")
        self.fcfg, self.cfg, self.sem, self.families, self.pool = fcfg, cfg, fcfg.sem_dim, tuple(pool), pool
        self.slot_shape = {f: jnp.asarray(slot_shape[f]) for f in pool}
        self.G = {f: jax.tree.map(jnp.asarray, self.graphs(f)) for f in pool}
        self.shape_norm = {f: tuple(np.stack(x) for x in zip(*(F.xml_target_norm(s.graph) for s in shapes))) for f, shapes in pool.items()}
        self.norm = {f: tuple(jnp.asarray(x[slot_shape[f]], jnp.float32) for x in self.shape_norm[f]) for f in pool}        # (environments, O)
        self._build(R.PRIV_DIM + 1)

    def graphs(self, f: str, dtype=np.float32) -> dict:
        return jax.tree.map(lambda *x: np.stack(x), *(W.graph_arrays(s.graph, dtype) for s in self.pool[f]))

    def shape_templates(self, actor: dict, G: dict) -> dict:
        """D on K stacked graphs; a leading K on ``GRAPH_LEAVES`` only."""
        return jax.vmap(lambda g: F._codec(self.fcfg)["dec"].apply({"params": actor}, g), out_axes=AXES)(G)

    @staticmethod
    def take(T_: dict, shape) -> dict:
        return {k: v[shape] if k in GRAPH_LEAVES else v for k, v in T_.items()}

    def templates(self, actor: dict, f: str) -> dict:
        """Of every environment of the family."""
        return self.take(self.shape_templates(actor, self.G[f]), self.slot_shape[f])

    def logits(self, T_: dict, y, z):
        """Row e: templates e, y[e] (..., O) and z[e] (..., sem)."""
        return jax.vmap(lambda t, y, z: W.actor_logits(t, y, R.prior_latent(z, t)), in_axes=(AXES, 0, 0))(T_, y, z)

    def trajectory_logits(self, actor: dict, f: str, mb: dict):
        return self.logits(self.take(self.shape_templates(actor, self.G[f]), mb["shape"]), mb["y"], mb["z"][:, None])


class Collector(R.Collector):
    """Rollouts of one family. Trajectories also record ``shape``, the pool index of their body."""

    def __init__(self, learner: Learner, f: str, sim, regimes: list[str], Z_: np.ndarray, scatter: np.ndarray, teachers: list[dict] | None = None):
        self.shape = np.asarray(learner.slot_shape[f])
        super().__init__(learner, f, sim, regimes, Z_, scatter, teachers)
        scale = (np.array([s.multiplier for s in learner.pool[f]])[self.shape] - 1.0) / SCALE_UNIT
        self.data |= {"priv": jnp.concatenate([self.data["priv"], jnp.asarray(scale[:, None], jnp.float32)], 1), "shape": jnp.asarray(self.shape)}

    def _teacher_bank(self, teachers: list[dict]) -> dict:
        """Per environment: the teachers of its regime on the nearest training shape (log ratio of the multipliers) that has any, in the environment's own
        coordinates."""
        at, near = [shape_multiplier(p["spec"]) for p in teachers], []
        for s, r in zip(self.shape, self.regimes):
            d = {i: abs(math.log(at[i] / self.L.pool[self.f][s].multiplier)) for i, p in enumerate(teachers) if p["regime"] == r}
            near.append([(int(s), i) for i, x in d.items() if x <= min(d.values()) + 1e-9])
        rows, K = sorted({x for own in near for x in own}), max(map(len, near))
        if K == 0:
            raise MultiBodyV3Error(f"{self.f}: no teacher for the behaviour-cloning term")
        arrays = [F.teacher_arrays(teachers[i]["raw"], *(x[s] for x in self.L.shape_norm[self.f])) for s, i in rows]
        return {"bank": {k: jnp.asarray(np.stack([a[k] for a in arrays]), jnp.float32) for k in arrays[0]},
                "cand": jnp.array([[rows.index(x) for x in own] + [0] * (K - len(own)) for own in near]), "cand_ok": jnp.array([[j < len(own) for j in range(K)] for own in near])}

    def _collect(self, actor, local, data, env, sources, key):
        env, B, Mt = super()._collect(actor, local, data, env, sources, key)
        return env, {**B, "shape": jnp.tile(data["shape"], self.L.cfg.unrolls_per_env)}, Mt


# ====================================================================== run

class Run(R.Run):
    """Everything of one training run that is fixed. ``sims``: {family: simulator}; None builds the MJX environments. ``float32_action_tol``: the export
    gate on float32 actions, no part of the run's identity (as in ``multibody_fae``)."""

    def __init__(self, ck: M.Checkpoint, zoo: F.TrainZoo, cfg: MultiBodyV3Config, sims=None, log=print, float32_action_tol: float = F.FLOAT32_ACTION_PARITY_TOL):
        self.ck, self.zoo, self.cfg, self.float32_action_tol = ck, check_population(ck, zoo), cfg, float32_action_tol
        self.pool, self.fcfg, P = shape_pool(ck, cfg), replace(ck.cfg, use_z_res_prior_only=True), zoo.policies
        self.families, specs = tuple(self.pool), {i: Z.BodySpec.from_json(b["spec"]) for i, b in ck.bodies.items()}
        self.Z = np.stack([ck.encode(p["raw"], specs[p["body_id"]])[:ck.cfg.sem_dim] for p in P])
        self.scatter = R.latent_scatter(self.Z, [{**p, "family": p["body_id"]} for p in P])
        self.slots = ShapeSlots(P, {f: len(v) for f, v in self.pool.items()}, cfg.num_envs, cfg.seed)
        self.learner, self.actor0 = Learner(self.fcfg, self.pool, self.slots.shape, cfg), R._f32(ck.params["dec"])
        self.parity_graphs = self.export_graphs()
        self.conversion = self.check_start()
        start = self.parity_summary(self.verify_parity(self.actor0))             # a decoder that could never be written is refused now, not at the first checkpoint
        if sims is None:
            trees = M.MultiBodyCollector(ck.cfg, zoo.provenance["push_mass"])
            sims = {f: ShapeSim(trees, f, [(self.pool[f][s].spec, r) for s, r in zip(self.slots.shape[f], self.slots.regimes[f])]) for f in self.families}
        own = lambda f: [{**p, "spec": specs[p["body_id"]]} for p in P if p["family"] == f] if cfg.wta_bc_weight else None  # noqa: E731
        self.collectors = {f: Collector(self.learner, f, sims[f], self.slots.regimes[f], self.Z, self.scatter, own(f)) for f in self.families}
        self.per_iteration = {f: cfg.num_envs * cfg.unrolls_per_env * self.learner.ppo[f]["unroll"] for f in self.families}
        centre = np.stack([self.Z[[i for i, p in enumerate(P) if p["regime"] == r]].mean(0) for r in self.slots.pools])
        self.noise_ratio = float(np.median(cfg.latent_noise_scale * self.scatter / np.maximum(centre.std(0), 1e-12)))
        log(f"{len(P)} source policies, {len(self.slots.pools)} regimes, {cfg.num_envs} environments per family, {cfg.shape_pool} shapes: "
            + "; ".join(f"{f} {', '.join(f'{s.multiplier:g}' for s in v)}" for f, v in self.pool.items())
            + f". Gap to the checkpoint's z_res_prior actor {self.conversion['max_logit_gap_to_base_prior_decoder']:.1e} (float32, relative: "
            f"{self.conversion['float32_max_rel_logit_gap_to_base_prior_decoder']:.1e}); latent noise is {self.noise_ratio:.2f} x the standard deviation between "
            "regime means (median over z_sem). Export parity at the start, largest float32 action gap: "
            + ", ".join(f"{g} {x['float32_max_abs_actions']:.1e} on {len(x['bodies'])} bodies" for g, x in start.items()))

    def check_start(self) -> dict:
        """The training actor before any update, through the learner's own batched path, against ``Checkpoint.decode`` of [z_sem | z_res_prior] on every shape
        of the pool: absolute in float64 (<= ``GRAPH_PRIOR_TOL``), relative to max(1, |logit|) in float32 (<= ``WARM_START_TOL``)."""
        rng, gap, gap32, L = np.random.default_rng(0), 0.0, 0.0, self.learner
        for f, shapes in self.pool.items():
            row = np.repeat(np.arange(len(shapes), dtype=np.int32), 4)                           # two random and two real latents per shape
            z = np.stack([rng.normal(size=self.Z.shape[1]) if k % 4 < 2 else self.Z[rng.integers(len(self.Z))] for k in range(len(row))])
            y = rng.normal(size=(len(row), 32, L.dims(f)[0]))
            mu, sigma = L.shape_norm[f]
            want = np.stack([S.mlp_logits_and_jacobian(self.ck.decode(z[k], shapes[s].graph), mu[s] + sigma[s] * y[k])[0] for k, s in enumerate(row)])
            run = lambda actor, G, y, z: L.logits(L.take(L.shape_templates(actor, G), row), y, z[:, None])  # noqa: B023, E731
            with jax.enable_x64(True):
                u = np.asarray(jax.jit(run)(F._f64(self.actor0), L.graphs(f, np.float64), y, z))
            u32 = np.asarray(jax.jit(run)(self.actor0, L.G[f], jnp.asarray(y, jnp.float32), jnp.asarray(z, jnp.float32)), np.float64)
            if u.dtype != np.float64:
                raise MultiBodyV3Error("the warm-start check did not run in float64")
            if not all(np.all(np.isfinite(x)) for x in (want, u, u32, u - want, u32 - want)):                      # max(gap, NaN) would be gap
                raise MultiBodyV3Error(f"{f}: non-finite logits in the warm-start check")
            gap, gap32 = max(gap, float(np.abs(u - want).max())), max(gap32, float((np.abs(u32 - want).max((1, 2)) / np.maximum(1.0, np.abs(want).max((1, 2)))).max()))
        if not (gap <= R.GRAPH_PRIOR_TOL and gap32 <= R.WARM_START_TOL):
            raise MultiBodyV3Error(f"the training actor differs from the checkpoint's z_res_prior actor by {gap:.1e} (float32, relative: {gap32:.1e}; logits)")
        return {"max_logit_gap_to_base_prior_decoder": gap, "float32_max_rel_logit_gap_to_base_prior_decoder": gap32}

    def rollout_record(self, f: str, M_: dict, src: np.ndarray) -> dict:
        over, out = np.asarray(M_["episodes"]) > 0, super().rollout_record(f, M_, src)
        for k, on in (("reward_per_step", np.ones_like(over)), ("return", over), ("survival_frac", over)):
            x = np.asarray(M_[k], np.float64)
            out[f"{k}_by_shape"] = {f"{s.multiplier:g}": float(x[at].mean()) if (at := on & (self.slots.shape[f] == j)).any() else None for j, s in enumerate(self.pool[f])}
        return out

    # ---- checkpoint and resume
    def export_graphs(self) -> dict[str, dict]:
        """{"training_rl" | "held_out": {body_id: graph}}. The groups share no graph, and one name is one graph."""
        own = [(i, Z.build_body(Z.BodySpec.from_json(b["spec"])).graph) for i, b in self.ck.bodies.items()] + [(s.spec.body_id, s.graph) for v in self.pool.values() for s in v]
        held = [(s.spec.body_id, s.graph) for s in held_out_shapes(self.families, self.fcfg.dec_mp_steps)]
        sha = {i: E.public_graph_sha256(g) for i, g in own + held}
        if any(sha[i] != E.public_graph_sha256(g) for i, g in own + held) or {sha[i] for i, _ in own} & {sha[i] for i, _ in held}:
            raise MultiBodyV3Error("a held-out body is among the training bodies, or one body_id names two bodies")
        return {"training_rl": dict(own), "held_out": dict(held)}

    def verify_parity(self, dec: dict) -> dict:
        """{body_id: report, with its ``group``} on every graph of ``export_graphs``. Refuses a missing graph, a non-finite number, > 1e-6 in float64 and
        > ``float32_action_tol`` on float32 actions."""
        P, pad = self.zoo.policies, lambda z: np.concatenate([z, np.zeros((len(z), self.fcfg.res_dim))], 1)                # z_res: replaced by the prior
        graphs = {i: g for group in self.parity_graphs.values() for i, g in group.items()}
        probes = np.stack([self.Z.mean(0)] + [self.Z[next(i for i, p in enumerate(P) if p["family"] == f)] for f in E.BODIES if any(p["family"] == f for p in P)])
        rep = F.verify_export_parity(dec, self.fcfg, {i: F.xml_target_norm(g) for i, g in graphs.items()}, dict.fromkeys(graphs, pad(probes)),
                                     tol32_actions=self.float32_action_tol, graphs=graphs)
        if set(rep) != set(graphs):
            raise MultiBodyV3Error(f"export parity was not checked on {sorted(set(graphs) - set(rep))}, or on a graph that nobody asked for")
        limits = {"max_abs_logits": F.PARITY_TOL, "max_abs_actions": F.PARITY_TOL, "float32_max_abs_actions": self.float32_action_tol}
        bad = [f"{i}: {k} {r[k]:.2e}" for i, r in rep.items() for k, tol in limits.items() if not r[k] <= tol] + [i for i, r in rep.items() if r["nonfinite"] or not r["ok"]]
        if bad:
            raise MultiBodyV3Error(f"export parity failed: {'; '.join(bad)}")
        return {i: {**rep[i], "group": g} for g, own in self.parity_graphs.items() for i in own}

    @staticmethod
    def parity_summary(parity: dict) -> dict:
        """{group: its bodies and the largest gap of each kind over them}."""
        rows = {g: {i: r for i, r in parity.items() if r["group"] == g} for g in ("training_rl", "held_out")}
        return {g: {"bodies": list(x), **{k: max(r[k] for r in x.values()) for k in ("max_abs_logits", "max_abs_actions", "float32_max_abs_actions", "float32_max_rel_logits")}}
                for g, x in rows.items()}

    def pack(self, state: dict, smoke: bool = False) -> tuple[dict, bytes]:
        """(record, weights) in the format of ``MultiBodyTrainer.pack``; refuses a decoder that fails its parity gates on any training or held-out graph."""
        base, i = self.ck.rec, state["iteration"]
        params = {"dec": R._f32(state["learner"]["actor"]), "enc": self.ck.params["enc"]}
        if not all(np.isfinite(x).all() for x in jax.tree.leaves(params)):
            raise MultiBodyV3Error(f"iteration {i}: non-finite parameters; the previous checkpoint is kept")
        parity, data, sem = self.verify_parity(params["dec"]), T._npz_bytes(flatten_dict(params, sep="/")), self.fcfg.sem_dim
        v3 = {"kind": "multibody_v3_rl", "config": asdict(self.cfg), "iteration": i, "transitions": {f: i * n for f, n in self.per_iteration.items()},
              "base_ckpt": {"path": str(self.ck.path), "weights_sha256": base["weights_sha256"], "step": base["step"]},
              "shape_pool": {f: [s.to_json() for s in v] for f, v in self.pool.items()}, "holdout_interval": list(HOLDOUT), "max_shape": MAX_SHAPE,
              "latent_layout": {"z_sem": [0, sem], "z_res_replaced_by_prior": [sem, self.fcfg.latent_dim]}, "latent_scatter": self.scatter.tolist(),
              "latent_noise_over_regime_std": self.noise_ratio, "conversion": self.conversion, "parity_summary": self.parity_summary(parity)}
        # encoder and training actors are the base checkpoint's: what it recorded about them holds to the bit
        return {**{k: base[k] for k in ("format", "provenance", "zoo_sha256", "train_body_ids", "train_families", "train_actor_ids", "bodies")},
                "config": asdict(self.fcfg), "step": i, "complete": i == self.cfg.iterations, "smoke": smoke, "weights": None,
                "weights_sha256": hashlib.sha256(data).hexdigest(), "git_rev": T._git_rev(), "parity": parity, "v3": v3}, data

    def identity(self) -> dict:
        return {"kind": "multibody_v3_rl", "config": asdict(self.cfg), "base_weights_sha256": self.ck.rec["weights_sha256"], "zoo_sha256": self.ck.rec["zoo_sha256"],
                "shape_pool": {f: [s.spec.body_id for s in v] for f, v in self.pool.items()}}


def train(out: Path, base_ckpt: Path, zoo_root: Path, cfg: MultiBodyV3Config, *, smoke: bool = False, resume: bool = False, checkpoint_every: int = 25,
          snapshot_iters: tuple[int, ...] = (), float32_action_tol: float = F.FLOAT32_ACTION_PARITY_TOL, log=print) -> dict:
    """``smoke``: real actors and real MJX, one environment per (shape, regime), at most 4 continuous shapes, 2 iterations, of which at most the first is critic
    warm-up; accepts a smoke checkpoint."""
    if str(jax.config.jax_default_matmul_precision) != "highest" and not smoke:
        raise MultiBodyV3Error("set JAX_DEFAULT_MATMUL_PRECISION=highest before importing jax")
    ck = load_base(base_ckpt, smoke)
    zoo = load_training_population(ck, zoo_root, log)
    if smoke:
        cfg = replace(cfg, continuous_shapes=min(cfg.continuous_shapes, 4), critic_warmup_iters=min(cfg.critic_warmup_iters, 1), **R.SMOKE)
        cfg = replace(cfg, num_envs=max(map(len, shape_pool(ck, cfg).values())) * len({p["regime"] for p in zoo.policies}))
        snapshot_iters = tuple(s for s in snapshot_iters if s <= cfg.iterations)
    check_not_held_out(shape_pool(ck, cfg), Z.load_plan(zoo_root))
    return Run(ck, zoo, cfg, log=log, float32_action_tol=float32_action_tol).fit(out, resume, checkpoint_every, snapshot_iters, smoke=smoke, log=log)
