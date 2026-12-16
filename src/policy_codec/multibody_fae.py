"""general_fae on many bodies: training over the shapes of ``multibody_zoo``, zero-shot evaluation on held-out shapes and families (step 2B).

    z = E(fingerprint(theta_A), G_A)        theta' = D([z_sem | z_res_prior(G_B)], G_B)        E and D are ``general_fae``'s, unchanged

What differs from ``general_fae`` in training
---------------------------------------------
* A body is a ``multibody_zoo.BodySpec``; everything is indexed by its ``body_id`` (``ant__s080``), never by its family.
* Bodies with the same (observations, actions, graph nodes) form a bucket and go through E and D in one ``vmap`` (Walker and HalfCheetah share
  one). Each body keeps its own graph, gear and coordinates, and every body of a batch has the same weight in the loss. The simulator compiles once per family.
* A step draws ``shapes_per_family`` bodies of every family (0: all). The default 2 gives 6 bodies x 12 policies, twice general_fae's batch.
* The decoder's coordinates are always ``xml_physics``. No statistic of any policy, trained or not, enters a decode onto a new graph.
* WTA transfers from ``wta_sources`` random other bodies of the batch to each target (general_fae: from both others). VICReg centres per body.
* ``exclude_families`` leaves families out altogether: their actors are not loaded and their bodies are not simulated.
Only ``role == "train_shape"`` actors are trained on.

Evaluation (``run_eval``; native MuJoCo). A cell = (source actor, target body) in the source's regime; sources are the training actors
-------------------------------------------------------------------------------------------------------------------------------------
  dev_shape       held-out shapes of trained families, from every training actor: same-family and cross-family sources
  heldout_family  every shape of the excluded families, from every training actor
  train_shape     sanity check: every training actor decoded back onto its own body with its full latent
Checkpoints of ``multibody_v3_rl`` have ``use_z_res_prior_only`` set: every decode, also in train_shape, gets z_res_prior(G_B) in place of z_res.
They are evaluated only if ``v3.shape_pool`` names the bodies of every trained family and none of them is a held-out body (``rl_shapes``).
All conditions of a target body run on the same episodes (start state and pushes):
  teacher         the target body's own specialist of that regime and of the source's seed; no other seed stands in for it. Never encoded
  true            D(z_sem of the source)
  wrong           D(z_sem of an actor of the source's body and another regime)
  mean            D(mean z_sem of the source body's training actors)
  zero            zero action
  copy_retrieved  deployable: on the training body nearest to the target, the actor whose z_sem has the highest cosine with the source's, copied
  copy_source     deployable: the source actor itself, copied
  copy_oracle     ORACLE: on the nearest training body, the actor of the true regime, copied. It uses the regime label
"Best deployable copy" is the one of the two deployable copies with the higher mean score in the group at hand. That choice looks at the
outcome, so it only sets the point comparator; the intervals are required against each of the two copies.

Copying (``port_map``) reads the two public graphs only. Same topology: the donor's weights and its own preprocessing, unchanged. Otherwise ports
are matched by type: root height, tilt per axis, root velocities per axis; limb joints by limb (hip-to-knee position in units of the standing height,
then port order) and by order from the root. Values go through deviations from home, in h0 / v0 / t0 units and canonical directions (positive moves the
tip towards +x; a quaternion component is half an angle). An unmatched donor observation stays at the donor's home value, an unmatched target
action is 0. ``coverage`` counts the target's matched ports.

Recovery of a condition over a group: sum (condition - zero) / sum (teacher - zero). Gates (``gate_report``)
  heldout_shapes      pooled over all sources: true recovers >= 60 %, >= 10 points more than the best deployable copy, and the 95 % intervals of
                      true - copy_retrieved and of true - copy_source are both above 0; within the same-family and within the cross-family sources
                      true - best deployable copy is above 0 and so are both intervals (only if the split has both relations); in every family
                      the intervals of true - wrong and true - mean are above 0
  leave_<family>_out  true recovers >= 40 % and survives >= 70 % of the horizon
INCOMPLETE while any (body, regime, seed) that the zoo plan has for the gate's target bodies is missing, also one that no cell uses
(``target_teachers``). Teachers that are not qualified at home are counted next to the verdict and do not change it.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.traverse_util import flatten_dict, unflatten_dict
from scipy.optimize import linear_sum_assignment

from . import general_encoder_screen as S
from . import general_fae as F
from . import general_zoo_env as E
from . import general_zoo_train as T
from . import multibody_zoo as Z
from . import wall2_rl_3body as W
from .schema import MorphologyGraph, atomic_write_bytes, atomic_write_json

CKPT_FORMAT = "policy-codec/multibody-fae-ckpt-v1"
EVAL_NAMESPACE = "multibody_fae_eval"
SPLITS = ("dev_shape", "heldout_family", "train_shape")
DEPLOYABLE = ("copy_retrieved", "copy_source")
RELATIONS = ("same_family", "cross_family")
KINDS = ("teacher", "true", "wrong", "mean", "zero", *DEPLOYABLE, "copy_oracle")
GATE = {"shape_recovery": 0.60, "shape_points_over_copy": 0.10, "family_recovery": 0.40, "family_survival": 0.70}
SMOKE = dict(F.SMOKE, dec_mp_steps=W.NUM_MP_STEPS)


class MultiBodyFAEError(F.FAEError):
    """Fail-closed refusal."""


@dataclass(frozen=True)
class MultiBodyConfig(F.FAEConfig):
    target_norm_mode: str = "xml_physics"
    cross_body_weight: float = 0.1
    wta_weight: float = 0.1
    exclude_families: tuple[str, ...] = ()
    shapes_per_family: int = 2           # bodies per family and step; 0: all
    wta_sources: int = 2                 # source bodies per target body and step

    def __post_init__(self):
        object.__setattr__(self, "exclude_families", tuple(sorted(self.exclude_families)))
        super().__post_init__()
        if self.mode != "fae" or self.target_norm_mode != "xml_physics" or self.label_blind_sampler or self.exclude_family_friction_below:
            raise MultiBodyFAEError("multi-body training is mode fae with xml_physics coordinates; the label-blind sampler and the friction rule are not supported")
        if self.shapes_per_family < 0 or self.wta_sources < 1 or len(set(self.exclude_families)) != len(self.exclude_families) or \
                not set(self.exclude_families) <= set(Z.FAMILIES):
            raise MultiBodyFAEError(f"invalid configuration {self}")


# ====================================================================== bodies

@functools.lru_cache(maxsize=None)
def public_body(spec: Z.BodySpec) -> dict:
    """``general_fae.public_body`` of any body that E can read, with the physical probes of ``folded_physical`` (read-only)."""
    b = Z.build_body(spec)
    try:
        ports = S.body_ports(b.graph)
    except ValueError as err:                                                    # Hopper has no second limb: D decodes onto it, E cannot read it
        raise MultiBodyFAEError(f"{spec}: the encoder's port relations do not cover this body ({err})") from err
    home = np.concatenate([b.home, np.zeros(b.model.nv)])[b.obs_index]
    return {"spec": spec, "graph": b.graph, "ports": ports, "gear": ports.gear / ports.gear.mean(), "min_rounds": F.decoder_rounds(b.graph),
            "sha256": E.public_graph_sha256(b.graph), "probes": S.physical_probe_bank(ports, home)}


def bucket_name(g: MorphologyGraph) -> str:
    return f"o{g.obs_dim}a{g.act_dim}n{1 + len(g.bodies) + len(g.joints)}"


# ====================================================================== training zoo

def load_train_zoo(root: Path, exclude_families: tuple[str, ...] = (), allow_missing: bool = False, include_unqualified: bool = False, log=print) -> F.TrainZoo:
    """The ``train_shape`` actors of a multi-body zoo without the excluded families. No file of any other actor is opened."""
    plan, out, weak = Z.load_plan(root), [], []
    rows = sorted((r for r in plan["rows"] if r["role"] == "train_shape" and r["family"] not in exclude_families), key=lambda r: r["actor_id"])
    missing = [r["actor_id"] for r in rows if not (Z.actor_path(root, r) / "metadata.json").exists()]
    if missing and not allow_missing:
        raise MultiBodyFAEError(f"{len(missing)} training actors are missing (e.g. {missing[:3]}); --allow-missing trains without them")
    for r in rows:
        if r["actor_id"] in missing:
            continue
        raw, meta = Z.load_actor(root, r, plan)
        if not meta["qualified"]:
            weak.append(r["actor_id"])
            if not include_unqualified:
                continue
        out.append({**{k: r[k] for k in ("actor_id", "body_id", "family", "regime", "seed", "role")}, "raw": raw,
                    "states": T.load_state_probe_bank(Z.actor_path(root, r), "training")["obs"]})
    log(f"{len(out)} training policies; missing {len(missing)}; not qualified at home {len(weak)} ({'kept' if include_unqualified else 'left out'})")
    used = {p["body_id"] for p in out}
    return F.TrainZoo(out, {"zoo": Z.VERSION, "plan_sha256": plan["plan_sha256"], "push_mass": plan["push_mass"], "missing": missing, "not_qualified": weak,
                            "unqualified_included": include_unqualified, "excluded_families": sorted(exclude_families),
                            "bodies": {i: Z.plan_body(plan, i).to_json() for i in plan["bodies"] if i in used}})


def synthetic_raw(spec: Z.BodySpec, regime: str, seed: int, width: int = 24) -> dict:
    """A random actor with a body-, a regime- and a smaller seed-dependent part. For tests and ``--smoke`` without a zoo."""
    g = Z.build_body(spec).graph
    o, a = g.obs_dim, g.act_dim
    shapes = {"W1": (width, o), "b1": (width,), "W2": (width, width), "b2": (width,), "W3": (a, width), "b3": (a,), "mu": (o,), "sigma": (o,)}

    def draw(*key):
        rng = np.random.default_rng(E.seed_from("synthetic_multibody", spec.family, *key))
        return {k: rng.normal(size=s) / (math.sqrt(s[-1]) if len(s) == 2 else 3.0) for k, s in shapes.items()}

    parts = [(1.0, draw()), (0.1, draw(spec.body_id)), (0.7, draw(regime)), (0.2, draw(spec.body_id, regime, seed))]
    raw = {k: sum(c * d[k] for c, d in parts) for k in shapes}
    return dict(raw, sigma=np.exp(raw["sigma"]))


def synthetic_zoo(specs=None, regimes=("nominal", "ice", "grip"), seeds=(0, 1), width: int = 24) -> F.TrainZoo:
    specs = [Z.shape_spec(f, x) for f in Z.PILOT["families"] for x in Z.PILOT["train_shapes"]] if specs is None else specs
    out = [{"actor_id": f"{b}__{r}__s{s}", "body_id": b.body_id, "family": b.family, "regime": r, "seed": s, "role": "train_shape",
            "raw": synthetic_raw(b, r, s, width), "states": None} for b in specs for r in regimes for s in seeds]
    return F.TrainZoo(out, {"zoo": "synthetic", "plan_sha256": None, "push_mass": "total", "excluded_families": [],
                            "bodies": {b.body_id: b.to_json() for b in specs}})


# ====================================================================== training states

class MultiBodyCollector(F.MJXCollector):
    """``general_fae.MJXCollector`` with one compilation per FAMILY: what it calls a regime is a pair (``BodySpec``, regime) here."""

    def env(self, family: str) -> Z.MJXEnv:
        if family not in self._env:
            self._env[family] = Z.MJXEnv(Z.BodySpec(family), "nominal", self.push_mass)
        return self._env[family]

    def tree(self, family: str, what: tuple[Z.BodySpec, str], variant: int | None) -> dict:
        (body, regime), base = what, self.env(family)
        k = (body, regime, variant)
        if k not in self._tree:
            spec = F.regime_spec(regime)
            if spec.split != "train" or body.family != family or family in self.cfg.exclude_families:
                raise MultiBodyFAEError(f"{body} in {regime}: only training regimes and training families are simulated during training")
            if variant is not None:
                spec = F.perturbed_spec(spec, np.random.default_rng(E.seed_from("perturb", *k)))
            env = Z.MJXEnv(body, spec, self.push_mass)
            if (env.sub_dt, env.action_repeat) != (base.sub_dt, base.action_repeat):
                raise MultiBodyFAEError(f"{body}: another control clock than {family}; its shapes cannot share a compilation")
            self._tree[k] = env.regime_tree()
        return self._tree[k]


# ====================================================================== loss

def vicreg(z, body, valid, n_bodies: int):
    """``general_fae.vicreg`` for any number of bodies."""
    z, one = F._zero_filler(z, valid), jax.nn.one_hot(body, n_bodies, dtype=z.dtype) * valid[:, None]
    n = one.sum(0)
    zc = z - one @ ((one.T @ z) / jnp.maximum(n, 1.0)[:, None])
    dof = valid.sum() - (n > 0).sum()
    C = zc.T @ zc / jnp.maximum(dof, 1)
    d = jnp.diag(C)
    return jnp.mean(jax.nn.relu(1.0 - jnp.sqrt(d + 1e-4))) * (dof > 0), (jnp.sum(C * C) - jnp.sum(d * d)) / len(d)


def total_loss(params: dict, cfg: MultiBodyConfig, layout: tuple, data: dict, rings: dict, batch: dict, key):
    """(loss, metrics) of one step: the loss of ``general_fae.total_loss`` with a vmap over the bodies of each bucket. ``layout``: ((bucket, (family of
    each body slot, ...)), ...). The body slots of a batch are numbered through all buckets in this order."""
    fns, sem, M, rows = F._codec(cfg), cfg.sem_dim, {}, []
    n_nat, n_pert = cfg.states_per_policy // 2, cfg.states_per_policy // 4
    n_syn, held = cfg.states_per_policy - n_nat - n_pert, {}
    for i, (name, _) in enumerate(layout):
        D, b, ring = data["buckets"][name], batch[name], rings[name]
        B, R, m = b["idx"].shape
        P, idx, st = R * m, b["idx"].reshape(B, -1), F._take(D["static"], b["body"])
        ks = jax.random.split(jax.random.fold_in(key, i), (B, 6))
        z = jax.vmap(lambda fp, s, k: fns["enc"].apply({"params": params["enc"]}, fp, s, cfg.enc_dropout, rngs={"dropout": k}))(
            F._take(D["fp"], idx), st["enc"], ks[:, 5])
        Ts = jax.vmap(lambda G: fns["dec"].apply({"params": params["dec"]}, G))(st["G"])
        t = F._take(D["teacher"], idx)

        def one(T_, z, t, s, idx, k):
            pick = lambda r, k, n: jnp.asarray(ring[r]["states"])[idx[:, None], jax.random.randint(k, (P, n), 0, ring[r]["n"])]  # noqa: B023, E731
            sim = (jnp.concatenate([pick("native", k[0], n_nat), pick("perturbed", k[1], n_pert)], 1) - s["mu"]) / s["sigma"]
            xi = jax.random.normal(k[2], (P, n_syn, sim.shape[-1]))  # noqa: B023
            y = jax.lax.stop_gradient(jnp.concatenate([sim, (xi - t["c"][:, None]) / t["a"][:, None]], 1))
            v = jax.random.normal(k[3], y.shape)
            keep = jax.random.permutation(k[4], P) >= round(cfg.z_res_dropout * P)  # noqa: B023
            terms = F.sobolev_terms(T_, F.mix_latent(z, T_["z_res_prior"], keep, sem), t, s["gear"], y, v)
            share = lambda on: jnp.sum(terms["action"].mean(-1) * on) / on.sum()  # noqa: E731
            return y, v, {"L_AE": F.ae_loss(terms, cfg.lambda_j).mean(), "action_mse": terms["action"].mean(), "sobolev_jvp_mse": terms["jvp"].mean(),
                          "logit_mse": terms["value"].mean(), "action_mse_full_z": share(keep), "action_mse_sem_only": share(~keep),
                          "grad_norm_dtheta_dz": F.dtheta_dz_norm(T_)}

        y, v, m_ = jax.vmap(one)(Ts, z, t, st, idx, ks)
        held[name] = {"T": Ts, "t": t, "y": y, "v": v, "gear": st["gear"], "valid": b["valid"]}
        rows.append({"m": m_, "z": z.reshape(B, R, m, -1), "valid": jnp.asarray(b["valid"]), "regime": D["regime"][idx].reshape(B, R, m),
                     "uid": D["uid"][idx].reshape(B, R, m)})
    rows = jax.tree.map(lambda *x: jnp.concatenate(x), *rows)                    # (body slots, ...)
    fams, (n, R, m, _) = [f for _, fs in layout for f in fs], rows["z"].shape
    M = {k: v.mean() for k, v in rows["m"].items()}
    for f in dict.fromkeys(fams):
        on = np.flatnonzero([g == f for g in fams])
        M |= {f"{f}/{k}": v[on].mean() for k, v in rows["m"].items()}
    flat = lambda x: x.reshape(n * R * m, *x.shape[3:])  # noqa: E731
    z, ok, regime, uid, body = flat(rows["z"]), flat(rows["valid"]), flat(rows["regime"]), flat(rows["uid"]), jnp.repeat(jnp.arange(n), R * m)
    (vs, cs), (va, ca) = vicreg(z[:, :sem], body, ok, n), vicreg(z, body, ok, n)
    total = M["L_AE"] + cfg.vicreg_var * (vs + va) + cfg.vicreg_cov * (cs + ca)
    M |= {"vicreg_var_sem": vs, "vicreg_var_z": va, "vicreg_cov_sem": cs, "vicreg_cov_z": ca}
    z_sem = rows["z"][..., :sem]
    if cfg.cross_body_weight > 0:
        M["info_nce"] = F.info_nce(z[:, :sem], regime, uid, cfg.nce_temperature, ok, data["near"])
        M["coral"] = F.coral(list(z_sem.reshape(n, R * m, sem)), list(rows["valid"].reshape(n, -1)))
        total += cfg.cross_body_weight * (M["info_nce"] + cfg.coral_weight * M["coral"])
    if cfg.wta_weight > 0:
        reg = jnp.arange(R)
        on = np.linspace(0, cfg.states_per_policy - 1, cfg.wta_states).round().astype(int)

        def wta(T_, t, y, v, gear, valid, src, slot):
            """(sum of the winning losses, number of transfers) onto one body from the body slots ``src`` (k,), policy ``slot`` (k, R)."""
            k = len(src)
            zs = z_sem[src[:, None], reg[None], slot].reshape(k * R, sem)
            zb = jnp.concatenate([zs, jnp.broadcast_to(T_["z_res_prior"], (k * R, cfg.res_dim))], -1)
            many = lambda x: jnp.tile(x, (k,) + (1,) * (x.ndim - 1))  # noqa: E731
            terms = F.sobolev_terms(T_, jnp.repeat(zb, m, 0), jax.tree.map(many, t), gear, many(y[:, on]), many(v[:, on]))
            real = many(valid)
            L = jnp.where(real, F.ae_loss(terms, cfg.lambda_j).reshape(k * R, m), jnp.inf)
            row = rows["valid"][src[:, None], reg[None], slot].reshape(-1) & real.any(1)
            return jnp.sum(jnp.where(row, jnp.min(L, 1), 0.0)), row.sum()

        parts = [jax.vmap(wta)(h["T"], h["t"], h["y"], h["v"], h["gear"], jnp.asarray(h["valid"]), batch[name]["src"], batch[name]["slot"])
                 for name, h in held.items()]
        num, den = (sum(p[i].sum() for p in parts) for i in (0, 1))
        M |= {"wta": num / jnp.maximum(den, 1), "wta_transfers": den}
        total += cfg.wta_weight * M["wta"]
    zd = jax.lax.stop_gradient(z)
    dev = jax.lax.stop_gradient(rows["z"] - rows["z"].mean((1, 2), keepdims=True)).reshape(n * R * m, -1)
    family = jnp.asarray([list(dict.fromkeys(fams)).index(f) for f in fams])[body]
    M |= {"loss": total, "z_sem_std": dev[:, :sem].std(0).mean(), "z_res_std": dev[:, sem:].std(0).mean(),
          "nn_over_rand": F.nn_over_rand(zd[:, :sem], regime, uid, body, False), "nn_over_rand_cross_body": F.nn_over_rand(zd[:, :sem], regime, uid, body, True),
          "nn_over_rand_cross_family": F.nn_over_rand(zd[:, :sem], regime, uid, family, True)}
    return total, M


@functools.lru_cache(maxsize=None)
def _step_fn(cfg: MultiBodyConfig, layout: tuple):
    opt = F.make_optimizer(cfg)

    def step(params, opt_state, data, rings, batch, key):
        (_, M), g = jax.value_and_grad(total_loss, has_aux=True)(params, cfg, layout, data, rings, batch, key)
        M |= {f"grad_norm_{k}": optax.global_norm(g[k]) for k in g}
        up, opt_state = opt.update(g, opt_state, params)
        return optax.apply_updates(params, up), opt_state, M

    return opt, jax.jit(step)


# ====================================================================== trainer

class MultiBodyTrainer(F.Trainer):
    """``general_fae.Trainer`` indexed by ``body_id``. ``fit`` with its checkpoints, snapshots, log and resume is inherited.

    ``float32_action_tol`` is the export gate on the float32 actions. It is no part of the run's identity: a run that the gate stopped can be resumed
    with another value, which every checkpoint then records."""

    def __init__(self, zoo: F.TrainZoo, cfg: MultiBodyConfig, collector=None, log=print, float32_action_tol: float = F.FLOAT32_ACTION_PARITY_TOL):
        if cfg.use_z_res_prior_only:
            raise MultiBodyFAEError("use_z_res_prior_only belongs to checkpoints of multibody_v3_rl; autoencoder training needs z_res")
        gone = [p for p in zoo.policies if p["family"] in cfg.exclude_families]
        if gone:
            log(f"excluded {len(gone)} actors of {', '.join(cfg.exclude_families)}")
            zoo = F.TrainZoo([p for p in zoo.policies if p["family"] not in cfg.exclude_families],
                             {**zoo.provenance, "excluded_families": list(cfg.exclude_families)})
        self.zoo, self.cfg, self.collector, self.float32_action_tol = zoo, cfg, collector, float32_action_tol
        ids = [p["actor_id"] for p in zoo.policies]
        if len(set(ids)) != len(ids) or any(p["role"] != "train_shape" or E.get_regime(p["regime"]).split != "train" for p in zoo.policies):
            raise MultiBodyFAEError("training policies must be unique, of training shapes and in training regimes")
        specs = {i: Z.BodySpec.from_json(d) for i, d in zoo.provenance["bodies"].items()}
        self.bodies = [i for i in specs if any(p["body_id"] == i for p in zoo.policies)]
        self.specs, self.pub = {i: specs[i] for i in self.bodies}, {i: public_body(specs[i]) for i in self.bodies}
        self.graphs = {i: p["graph"] for i, p in self.pub.items()}
        self.policies = {i: [p for p in zoo.policies if p["body_id"] == i] for i in self.bodies}
        self.regimes = sorted({p["regime"] for p in zoo.policies})
        if sum(map(len, self.policies.values())) != len(ids) or len(self.bodies) < 2 or len(self.regimes) < 2:
            raise MultiBodyFAEError("training needs two regimes and two bodies, and the specification of every body")
        if cfg.dagger_every and cfg.offline_warmstart_steps < cfg.steps and collector is None:
            raise MultiBodyFAEError("DAgger refreshes need a collector (or dagger_every = 0)")
        short = [i for i, p in self.pub.items() if p["min_rounds"] > cfg.dec_mp_steps]
        if short:
            raise MultiBodyFAEError(f"{short}: {cfg.dec_mp_steps} message-passing rounds do not reach from the actuators to their limb's origin")
        self.norm, self.near = {i: F.xml_target_norm(g) for i, g in self.graphs.items()}, F.near_regimes(self.regimes, cfg.nce_exclude_dist)
        # ---- buckets: bodies of one topology, families together; their policies in one array, body after body
        self.members: dict[str, list[str]] = {}
        for i in sorted(self.bodies, key=lambda i: (Z.FAMILIES.index(self.specs[i].family), self.bodies.index(i))):
            self.members.setdefault(bucket_name(self.graphs[i]), []).append(i)
        f32, stack = lambda t: jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), t), lambda ds: jax.tree.map(lambda *x: np.stack(x), *ds)
        self.where, self.data, layout = {}, {"buckets": {}, "near": jnp.asarray(self.near)}, []
        for name, members in self.members.items():
            start = np.cumsum([0] + [len(self.policies[i]) for i in members])
            self.where |= {i: (name, k, np.arange(start[k], start[k + 1])) for k, i in enumerate(members)}
            pol = [(i, p) for i in members for p in self.policies[i]]
            self.data["buckets"][name] = {
                **f32({"fp": stack([F.fingerprint(p["raw"], self.pub[i], cfg.source_input_mode) for i, p in pol]),
                       "teacher": stack([F.teacher_arrays(p["raw"], *self.norm[i]) for i, p in pol])}),
                "static": {**f32({"enc": stack([F.encoder_statics(self.graphs[i]) for i in members]), "gear": np.stack([self.pub[i]["gear"] for i in members]),
                                  **{k: np.stack([self.norm[i][j] for i in members]) for j, k in enumerate(("mu", "sigma"))}}),
                           "G": jax.tree.map(jnp.asarray, stack([W.graph_arrays(self.graphs[i]) for i in members]))},
                "regime": jnp.array([self.regimes.index(p["regime"]) for _, p in pol]), "uid": jnp.array([ids.index(p["actor_id"]) for _, p in pol])}
            fams = [self.specs[i].family for i in members]
            layout.append((name, tuple(f for f in dict.fromkeys(fams) for _ in range(min(fams.count(f), cfg.shapes_per_family or fams.count(f))))))
        self.layout = tuple(layout)
        if cfg.wta_weight and sum(len(f) for _, f in self.layout) < 2:
            raise MultiBodyFAEError("WTA needs two bodies in a batch")
        self.opt, self.step_fn = _step_fn(cfg, self.layout)

    def init_params(self) -> dict:
        ke, kd, _ = jax.random.split(jax.random.PRNGKey(self.cfg.seed), 3)
        fns, D = F._codec(self.cfg), next(iter(self.data["buckets"].values()))
        return {"dec": fns["init_dec"](kd, F._take(D["static"]["G"], 0))["params"],
                "enc": fns["init_enc"](ke, F._take(D["fp"], jnp.arange(1)), F._take(D["static"]["enc"], 0))["params"]}

    def init_rings(self) -> dict:
        """Both rings of a policy start with its training states, or with mu + sigma N(0, I) when there are none."""
        C, rings = self.cfg.ring_capacity, {}
        for name, members in self.members.items():
            rows, n = [], min(512, C)
            for i in members:
                rng = np.random.default_rng(E.seed_from("ring", self.cfg.seed, i))
                for p in self.policies[i]:
                    r, s = p["raw"], p["states"]
                    rows.append(r["mu"] + r["sigma"] * rng.normal(size=(n, len(r["mu"]))) if s is None else np.asarray(s)[rng.choice(len(s), n, replace=len(s) < n)])
            empty = {"states": np.zeros((len(rows), C, rows[0].shape[1]), np.float32), "n": 0, "ptr": 0}
            rings[name] = {k: F.ring_push(empty, np.array(rows, np.float32)) for k in ("native", "perturbed")}
        return rings

    def sample_batch(self, step: int) -> dict:
        """The same R training regimes on every drawn body. Per bucket: ``body`` (B,) rows of the bucket, ``idx`` / ``valid`` (B, R, m) as in general_fae,
        ``src`` (B, k) other body slots of the whole batch and ``slot`` (B, k, R) the policy that WTA takes from them."""
        rng, cfg, out = np.random.default_rng([self.cfg.seed, step, 1]), self.cfg, {}
        chosen = rng.choice(len(self.regimes), min(cfg.regimes_per_batch, len(self.regimes)), replace=False)
        for name, fams in self.layout:
            body = []
            for f in dict.fromkeys(fams):
                have = [k for k, i in enumerate(self.members[name]) if self.specs[i].family == f]
                body += sorted(rng.choice(have, fams.count(f), replace=False))
            idx, valid = [], []
            for k in body:
                i = self.members[name][k]
                at, reg = self.where[i][2], np.array([self.regimes.index(p["regime"]) for p in self.policies[i]])
                a, ok = rng.integers(len(reg), size=(len(chosen), cfg.seeds_per_regime)), np.zeros((len(chosen), cfg.seeds_per_regime), bool)
                for j, r in enumerate(chosen):
                    have = rng.permutation(np.flatnonzero(reg == r))[:cfg.seeds_per_regime]
                    a[j, :len(have)], ok[j, :len(have)] = have, True
                idx.append(at[a])
                valid.append(ok)
            out[name] = {"body": np.array(body), "idx": np.array(idx), "valid": np.array(valid)}
        source = np.concatenate([rng.integers(np.maximum(b["valid"].sum(-1), 1)) for b in out.values()])                # (body slots, R)
        n, at = len(source), 0
        for b in out.values():
            b["src"] = np.array([rng.choice(np.delete(np.arange(n), at + k), min(cfg.wta_sources, n - 1), replace=False) for k in range(len(b["body"]))]).reshape(len(b["body"]), -1)
            b["slot"], at = source[b["src"]], at + len(b["body"])
        return out

    def latents(self, params: dict, i: str) -> np.ndarray:
        """z of every training policy of a body."""
        (name, k, at), encode, out = self.where[i], F._codec(self.cfg)["encode"], []
        D = self.data["buckets"][name]
        for rows, n in F.padded_chunks(len(at), min(self.cfg.dagger_chunk_size, F.MAX_ENCODE_CHUNK)):
            out.append(np.asarray(encode(params["enc"], F._take(D["fp"], at[rows]), F._take(D["static"]["enc"], k)))[:n])
        return np.concatenate(out)

    def refresh(self, state: dict) -> dict:
        """Roll every training policy's student out in its own and in a perturbed regime and push the states; one simulator call per family."""
        cfg, step, log, job = self.cfg, state["step"], {}, 0
        base = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(cfg.seed), 2**31 - 1), step)
        for name, members in self.members.items():
            weights = {}
            for i in members:
                T_ = jax.tree.map(np.asarray, F._codec(cfg)["templates"](state["params"]["dec"], F._take(self.data["buckets"][name]["static"]["G"], self.where[i][1])))
                weights[i] = [F.fold_physical(T_, z, *self.norm[i]) for z in self.latents(state["params"], i)]
            for kind in ("native", "perturbed"):
                new = []
                for f in dict.fromkeys(self.specs[i].family for i in members):
                    mine, job = [i for i in members if self.specs[i].family == f], job + 1
                    pol = [p for i in mine for p in self.policies[i]]
                    obs, falls = self.collector.collect(f, [w for i in mine for w in weights[i]], [(self.specs[p["body_id"]], p["regime"]) for p in pol], kind,
                                                        jax.random.fold_in(base, job))
                    rng = np.random.default_rng([cfg.seed, step, 2, job])
                    for p, s in zip(pol, obs, strict=True):
                        s = s[np.isfinite(s).all(1)]
                        if not len(s):
                            raise MultiBodyFAEError(f"{p['actor_id']}: the student rollout has no finite state")
                        new.append(s[rng.choice(len(s), cfg.dagger_keep, replace=len(s) < cfg.dagger_keep)])
                    log[f"{f}/{kind}_falls_per_step"] = float(np.mean(falls))
                state["rings"][name][kind] = F.ring_push(state["rings"][name][kind], np.array(new, np.float32))
        return log

    def pack(self, state: dict, smoke: bool) -> tuple[dict, bytes]:
        """(record, weights). Refuses a decoder that fails an export gate on any training body: fold and reload in float64 <= 1e-6, float32 actions <=
        ``float32_action_tol``."""
        params = jax.tree.map(np.asarray, state["params"])
        z = {i: self.latents(state["params"], i).astype(np.float64) for i in self.bodies}
        parity = F.verify_export_parity(params["dec"], self.cfg, self.norm, {i: v.mean(0) for i, v in z.items()}, tol32_actions=self.float32_action_tol,
                                        graphs=self.graphs)
        data = T._npz_bytes(flatten_dict(params, sep="/"))
        return {"format": CKPT_FORMAT, "config": asdict(self.cfg), "step": state["step"], "complete": state["step"] == self.cfg.steps, "smoke": smoke,
                "weights": None, "weights_sha256": hashlib.sha256(data).hexdigest(), "provenance": self.zoo.provenance, "zoo_sha256": self.zoo.sha256(),
                "git_rev": T._git_rev(), "parity": parity, "train_body_ids": self.bodies, "train_families": sorted({s.family for s in self.specs.values()}),
                "train_actor_ids": sorted(p["actor_id"] for p in self.zoo.policies),
                "bodies": {i: {"spec": self.specs[i].to_json(), "public_graph_sha256": self.pub[i]["sha256"], "mu": self.norm[i][0].tolist(),
                               "sigma": self.norm[i][1].tolist(), "z_mean": z[i].mean(0).tolist(), "z_std": z[i].std(0).tolist(),
                               "train_ids": [p["actor_id"] for p in self.policies[i]]} for i in self.bodies}}, data


def train(out: Path, cfg: MultiBodyConfig, zoo_root: Path | None = None, *, smoke: bool = False, resume: bool = False, allow_missing: bool = False,
          include_unqualified: bool = False, checkpoint_every: int = 1_000, log_every: int = 100, snapshot_steps: tuple[int, ...] = (),
          float32_action_tol: float = F.FLOAT32_ACTION_PARITY_TOL, log=print) -> dict:
    """``smoke``: a tiny model and budget, on the zoo or, without ``zoo_root``, on synthetic actors."""
    if zoo_root is None and not smoke:
        raise MultiBodyFAEError("--zoo-root is required (only --smoke may run on synthetic actors)")
    if str(jax.config.jax_default_matmul_precision) != "highest" and not smoke:
        raise MultiBodyFAEError("set JAX_DEFAULT_MATMUL_PRECISION=highest before importing jax")
    zoo = synthetic_zoo() if zoo_root is None else load_train_zoo(zoo_root, cfg.exclude_families, allow_missing, include_unqualified, log)
    if smoke:
        cfg = replace(cfg, **{k: v for k, v in SMOKE.items() if k != "dagger_every" or cfg.dagger_every})
        checkpoint_every, log_every, snapshot_steps = 10, 1, tuple(s for s in snapshot_steps if s <= cfg.steps)
    sim = cfg.dagger_every and cfg.offline_warmstart_steps < cfg.steps
    tr = MultiBodyTrainer(zoo, cfg, MultiBodyCollector(cfg, zoo.provenance["push_mass"]) if sim else None, log, float32_action_tol)
    log(f"multi-body fae (encoder input: {cfg.source_input_mode}): " + ", ".join(f"{i} {len(p)}" for i, p in tr.policies.items())
        + f" policies; {len(tr.regimes)} regimes; batch of {', '.join(f'{n}: {len(f)} bodies' for n, f in tr.layout)} x {cfg.policies_per_body} policies; {cfg.steps} steps"
        + (f"; without {', '.join(cfg.exclude_families)}" if cfg.exclude_families else ""))
    return tr.fit(out, resume, checkpoint_every, log_every, smoke=smoke, log=log, snapshot_steps=snapshot_steps)


# ====================================================================== checkpoint

class Checkpoint:
    """A loaded codec. ``encode``: weight arrays and the body they belong to. ``decode``: a latent and ANY graph, with no statistic of that body."""

    def __init__(self, path: Path):
        path = Path(path) / F.CKPT_NAME if Path(path).is_dir() else Path(path)
        self.path, self.rec, self._T = path, json.loads(path.read_text()), {}
        if self.rec.get("format") != CKPT_FORMAT:
            raise MultiBodyFAEError(f"{path}: not a {CKPT_FORMAT} file")
        data = (path.parent / self.rec["weights"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != self.rec["weights_sha256"]:
            raise MultiBodyFAEError(f"{path}: {self.rec['weights']} does not match its recorded hash")
        with np.load(path.parent / self.rec["weights"], allow_pickle=False) as z:
            self.params = unflatten_dict({k: z[k] for k in z.files}, sep="/")
        self.cfg, self.bodies = MultiBodyConfig(**self.rec["config"]), self.rec["bodies"]
        for i, b in self.bodies.items():
            g = Z.build_body(Z.BodySpec.from_json(b["spec"])).graph
            if b["public_graph_sha256"] != E.public_graph_sha256(g) or not all(np.allclose(x, y, rtol=1e-9, atol=1e-9) for x, y in zip((b["mu"], b["sigma"]), F.xml_target_norm(g))):
                raise MultiBodyFAEError(f"{path}: {i} is another body now, or the rule of its coordinates changed")

    def encode(self, raw: dict, spec: Z.BodySpec) -> np.ndarray:
        """z (latent_dim,), float64."""
        pub = public_body(spec)
        with jax.enable_x64(True):
            fp = {k: v[None] for k, v in F.fingerprint(raw, pub, self.cfg.source_input_mode).items()}
            z = np.asarray(F._codec(self.cfg)["encode"](F._f64(self.params["enc"]), fp, F.encoder_statics(pub["graph"], np.float64))[0])
        if z.dtype != np.float64 or not np.isfinite(z).all():
            raise MultiBodyFAEError("the latent is not finite float64")
        return z

    def z_mean(self, body_id: str) -> np.ndarray:
        return np.array(self.bodies[body_id]["z_mean"])

    def templates(self, g: MorphologyGraph) -> dict:
        key = E.public_graph_sha256(g)
        if key not in self._T:
            need = F.decoder_rounds(g)                                           # refuses ports that D cannot tell apart
            if self.cfg.dec_mp_steps < need:
                raise MultiBodyFAEError(f"{g.family}: the decoder has {self.cfg.dec_mp_steps} message-passing rounds, this graph needs {need}")
            self._T[key] = F.templates64(self.params["dec"], self.cfg, g)
        return self._T[key]

    def full_latent(self, z: np.ndarray, g: MorphologyGraph) -> np.ndarray:
        """z itself, or [z_sem | z_res_prior(g)] for a z of length ``sem_dim`` and, with ``use_z_res_prior_only``, for every z."""
        z = np.asarray(z, np.float64)
        if len(z) not in (self.cfg.sem_dim, self.cfg.latent_dim):
            raise MultiBodyFAEError(f"a latent of length {len(z)}; expected {self.cfg.sem_dim} or {self.cfg.latent_dim}")
        if len(z) == self.cfg.latent_dim and not self.cfg.use_z_res_prior_only:
            return z
        return np.concatenate([z[:self.cfg.sem_dim], self.templates(g)["z_res_prior"]])

    def decode(self, z: np.ndarray, g: MorphologyGraph) -> dict[str, np.ndarray]:
        """Folded actor on the physical observations of ``g``."""
        return F.fold_physical(self.templates(g), self.full_latent(z, g), *F.xml_target_norm(g))

    def export(self, path: Path, z: np.ndarray, g: MorphologyGraph) -> float:
        """Write ``decode(z, g)`` and return its largest logit gap to the factored decoder; refuses more than 1e-6."""
        F.write_actor(path, self.decode(z, g))
        (c, s), y = F.xml_target_norm(g), np.random.default_rng(0).normal(size=(64, g.obs_dim))
        gap = float(np.abs(S.mlp_logits_and_jacobian(T.load_encoder_actor(path, "folded"), c + s * y)[0]
                           - W.actor_logits(self.templates(g), y, self.full_latent(z, g), np)).max())
        if not gap <= F.PARITY_TOL:
            raise MultiBodyFAEError(f"{path}: exported actor differs from the decoder by {gap:.2e}")
        return gap


# ====================================================================== copying a policy onto another body

def same_topology(a: MorphologyGraph, b: MorphologyGraph) -> bool:
    """Same family, tree, joints and ports in the same order; lengths, masses and gears may differ."""
    shape = lambda g: (g.family, [(x.name, x.parent, x.joints) for x in g.bodies], [(j.name, j.body, j.joint_type, j.axis) for j in g.joints],  # noqa: E731
                       [(p.semantic_key(), p.address) for p in (*g.obs_ports, *g.act_ports)])
    return shape(a) == shape(b)


def _typed_ports(g: MorphologyGraph) -> dict:
    """``obs``: (key, value of one canonical unit, home value) per port; ``act``: (key, direction); keys of limb joints start with the limb's index in
    ``limbs``, the (x, y) position of each limb in standing heights, in port order."""
    limb, order, forward = S._limb_geometry(g)
    anchors, joints = F._nominal_pose(g)[0], {j.name: j for j in g.joints}
    h0, q0 = float(g.params["nominal_height"]), F._home_qpos(g)
    v0, t0, ids = math.sqrt(E.G0 * h0), math.sqrt(h0 / E.G0), list(dict.fromkeys(limb[p.target] for p in g.act_ports))
    ids += [l for l in dict.fromkeys(limb.values()) if l not in ids]
    limbs = np.array([np.mean([anchors[n][1][:2] for n in limb if limb[n] == l], 0) / h0 for l in ids])
    axis = lambda v: (int(np.argmax(np.abs(v))), float(np.sign(v[np.argmax(np.abs(v))])))  # noqa: E731
    obs = []
    for p in g.obs_ports:
        rate, j = p.order == 1, joints.get(p.target)
        if p.target in limb and p.quantity in ("joint_pos", "joint_vel"):
            key, unit = ("limb", ids.index(limb[p.target]), order[p.target], rate), forward[p.target] * (1 / t0 if rate else 1.0)
        elif p.quantity in ("joint_pos", "joint_vel"):                           # planar root
            a, sign = axis(F._root_axis(g, j))
            hinge = j.joint_type == "hinge"
            key = ("rate" if rate else "tilt", a) if hinge else ("velocity" if rate else "position", a)
            unit = sign * ((1 / t0 if rate else 1.0) if hinge else (v0 if rate else h0))
        elif p.quantity == "root_quat":
            key, unit = (("tilt", p.axis - 1), 0.5) if p.axis else (("quat_w",), 1.0)
        else:
            key, unit = {"root_pos": (("position", p.axis), h0), "root_lin_vel": (("velocity", p.axis), v0), "root_ang_vel": (("rate", p.axis), 1 / t0)}[p.quantity]
        kind, at = p.address
        home = float(q0[at]) if kind == "qpos" and q0 is not None else 0.0
        obs.append((key, unit / (p.sign * p.scale), home))
    act = [(("limb", ids.index(limb[p.target]), order[p.target]), forward[p.target] * float(np.sign(p.sign * p.scale))) for p in g.act_ports]
    return {"obs": obs, "act": act, "limbs": limbs}


def port_map(donor: MorphologyGraph, target: MorphologyGraph) -> dict:
    """How a policy of ``donor`` is run on ``target``: donor observation = ``offset`` + ``M`` target observation, target action = ``A`` donor action.
    A deterministic function of the two public graphs (module docstring)."""
    if same_topology(donor, target):
        n, a = donor.obs_dim, donor.act_dim
        M, offset, A = np.eye(n), np.zeros(n), np.eye(a)
    else:
        d, t = _typed_ports(donor), _typed_ports(target)
        cost = np.linalg.norm(d["limbs"][:, None] - t["limbs"][None], axis=-1) + 1e-3 * np.abs(np.arange(len(d["limbs"]))[:, None] - np.arange(len(t["limbs"])))
        limb = {int(j): int(i) for i, j in zip(*linear_sum_assignment(cost))}                                        # target limb -> donor limb
        to_donor = lambda key: ("limb", limb.get(key[1]), *key[2:]) if key[0] == "limb" else key  # noqa: E731
        d_obs, d_act = {k[0]: i for i, k in enumerate(d["obs"])}, {k[0]: i for i, k in enumerate(d["act"])}
        M, offset, A = np.zeros((donor.obs_dim, target.obs_dim)), np.array([h for *_, h in d["obs"]]), np.zeros((target.act_dim, donor.act_dim))
        for j, (key, unit, home) in enumerate(t["obs"]):
            i = d_obs.get(to_donor(key))
            if i is not None:
                M[i, j] = d["obs"][i][1] / unit
                offset[i] -= M[i, j] * home
        for j, (key, sign) in enumerate(t["act"]):
            i = d_act.get(to_donor(key))
            if i is not None:
                A[j, i] = sign * d["act"][i][1]
    obs, act = (M != 0).any(0), (A != 0).any(1)
    return {"M": M, "offset": offset, "A": A, "coverage": {
        "same_topology": same_topology(donor, target), "obs": float(obs.mean()), "act": float(act.mean()), "obs_matched": int(obs.sum()), "obs_total": target.obs_dim,
        "act_matched": int(act.sum()), "act_total": target.act_dim, "donor_obs_used": int((M != 0).any(1).sum()), "donor_obs_total": donor.obs_dim,
        "unmatched_obs": [p.name for p, ok in zip(target.obs_ports, obs) if not ok], "unmatched_act": [p.name for p, ok in zip(target.act_ports, act) if not ok]}}


def copy_policy(folded: dict, pm: dict) -> dict[str, np.ndarray]:
    """A donor's folded weights through a ``port_map``: an actor on the target's physical observations. Exact (tanh is odd, ``A`` has entries 0, +-1)."""
    w = {k: np.asarray(folded[k], np.float64) for k in T.WEIGHT_KEYS}
    if pm["coverage"]["same_topology"]:
        return w
    return {**w, "W1": w["W1"] @ pm["M"], "b1": w["b1"] + w["W1"] @ pm["offset"], "W3": pm["A"] @ w["W3"], "b3": pm["A"] @ w["b3"]}


def shape_distance(a: MorphologyGraph, b: MorphologyGraph) -> float:
    """RMS log ratio of standing height, body masses and link offsets (same topology), or of standing height and total mass (otherwise)."""
    def sizes(g):
        mass = [x.mass for x in g.bodies]
        return [g.params["nominal_height"], *mass, *(n for x in g.bodies if x.parent >= 0 and (n := float(np.linalg.norm(x.local_pos))) > 1e-9)] \
            if same_topology(a, b) else [g.params["nominal_height"], sum(mass)]
    return float(np.sqrt(np.mean(np.log(np.array(sizes(a)) / np.array(sizes(b))) ** 2)))


def nearest_body(target: MorphologyGraph, donors: dict[str, MorphologyGraph]) -> str:
    """The donor body for a target, from public graphs alone: same topology first, then action and observation coverage, then ``shape_distance``."""
    def rank(i):
        c = port_map(donors[i], target)["coverage"]
        return not c["same_topology"], -c["act"], -c["obs"], round(shape_distance(donors[i], target), 12), i
    return min(donors, key=rank)


# ====================================================================== evaluation

@functools.lru_cache(maxsize=None)
def _env(spec: Z.BodySpec, regime: str, push_mass: str):
    return Z.NativeEnv(spec, regime, push_mass)


def run_cell(job: tuple) -> dict:
    """One actor (path, or None for zero action) on one body in one regime, on episodes 0 .. n-1 that depend on the body alone."""
    spec, regime, push_mass, path, n, horizon = job
    env = _env(spec, regime, push_mass)
    actor = T.zero_actor(env.action_size) if path is None else T.NumpyActor(T.load_encoder_actor(path, "folded"))
    eps = [E.run_episode(env, actor, env.episode_start(EVAL_NAMESPACE, e), horizon) for e in range(n)]
    return {k: [float(e[k]) for e in eps] for k in ("score", "survival_frac", "commanded_distance")}


def run_jobs(jobs: list[tuple], workers: int) -> list[dict]:
    if workers <= 1:
        return [run_cell(j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(run_cell, jobs))


def recovery(cells: list[dict], kind: str) -> float | None:
    """sum (kind - zero) / sum (teacher - zero) over the cells with a teacher; None when the teachers have no advantage."""
    rows = [c["result"] for c in cells if c["result"]["teacher"] is not None]
    mean = lambda r, k: float(np.mean(r[k]["score"]))  # noqa: E731
    den = sum(mean(r, "teacher") - mean(r, "zero") for r in rows)
    return sum(mean(r, kind) - mean(r, "zero") for r in rows) / den if den > 1e-6 else None


def group_report(cells: list[dict], name: str, boot_draws: int) -> dict:
    """Scores, survival and recovery of every condition, and paired differences with 95 % intervals over regimes and episodes."""
    has = [k for k in KINDS if k == "teacher" or all(c["result"][k] is not None for c in cells)]
    mean = lambda k, q: float(np.mean([c["result"][k][q] for c in cells if c["result"][k] is not None] or [np.nan]))  # noqa: E731
    num = lambda x: None if x is None or not np.isfinite(x) else x  # noqa: E731
    score = lambda c, k: np.array(c["result"][k]["score"])  # noqa: E731
    boot = lambda k: F.paired_bootstrap(np.array([score(c, "true") - score(c, k) for c in cells]), [c["regime"] for c in cells], boot_draws,  # noqa: E731
                                        E.seed_from("boot", name))
    best = max((k for k in DEPLOYABLE if k in has), key=lambda k: mean(k, "score"))
    rec = {k: num(recovery(cells, k)) for k in has}
    diff = {f"true_minus_{k}": boot(k) if k in has else None for k in ("wrong", "mean", *DEPLOYABLE, "copy_oracle")}
    out = {"n": len(cells), "relations": sorted({c["relation"] for c in cells}),
           "n_without_teacher": sum(c["result"]["teacher"] is None for c in cells), "score": {k: num(mean(k, "score")) for k in has},
           "survival": {k: num(mean(k, "survival_frac")) for k in has}, "recovery": rec, "best_deployable_copy": best,
           "points_over_best_copy": None if rec["true"] is None else rec["true"] - rec[best], **diff,
           "true_minus_best_deployable_copy": diff[f"true_minus_{best}"],
           "retrieved_regime_correct": float(np.mean([c["copies"]["copy_retrieved"]["regime"] == c["regime"] for c in cells]))}
    return out | {"coverage": {k: {q: float(np.mean([c["copies"][k]["coverage"][q] for c in cells])) for q in ("obs", "act")} for k in (*DEPLOYABLE, "copy_oracle") if k in has}}


def target_teachers(plan_rows: list[dict], bodies, qualified: dict[str, bool]) -> dict:
    """Every (body, regime, seed) row of the zoo plan on the target ``bodies``, looked up by its own actor id in ``qualified`` ({existing actor: ok})."""
    ids = sorted(r["actor_id"] for r in plan_rows if r["body_id"] in bodies)
    return {"planned": len(ids), "missing": [i for i in ids if i not in qualified], "unqualified": [i for i in ids if not qualified.get(i, True)]}


def gate_report(groups: dict, families: list[str], excluded: list[str], teachers: dict[str, dict]) -> dict:
    """The Step 2B gates of the module docstring that this checkpoint can answer. A check is None where its numbers are missing.
    ``teachers``: {group: ``target_teachers`` of its target bodies} for ``dev_shape`` and every ``heldout_family/<family>``."""
    def check(value, threshold, strict=False):
        return {"value": value, "threshold": threshold, "strict": strict, "pass": None if value is None else bool(value > threshold if strict else value >= threshold)}

    def low(x, k):
        d = x and x[f"true_minus_{k}"]
        return check(d["ci95"][0] if d else None, 0.0, True)

    def gate(name, checks):
        t = teachers[name]
        return {"checks": checks, "complete": not t["missing"] and not groups[name]["n_without_teacher"], "planned_target_teachers": t["planned"],
                "missing_target_teachers": len(t["missing"]), "unqualified_target_teachers": len(t["unqualified"])}

    out = {}
    g = groups.get("dev_shape")
    if g:
        c = {"recovery": check(g["recovery"]["true"], GATE["shape_recovery"]),
             "points_over_best_deployable_copy": check(g["points_over_best_copy"], GATE["shape_points_over_copy"]),
             **{f"true_minus_{k}_ci_low": low(g, k) for k in DEPLOYABLE}}
        for rel in RELATIONS if len(g["relations"]) > 1 else ():                 # with one relation the pooled checks are that relation's
            x = groups.get(f"dev_shape/{rel}")
            c |= {f"{rel}_true_minus_best_deployable_copy": check(x and x["true_minus_best_deployable_copy"]["mean"], 0.0, True),
                  **{f"{rel}_true_minus_{k}_ci_low": low(x, k) for k in DEPLOYABLE}}
        for f in families:
            x = groups.get(f"dev_shape/{f}")
            c |= {f"{f}_true_minus_{k}_ci_low": low(x, k) for k in ("wrong", "mean")}
        out["heldout_shapes"] = gate("dev_shape", c) | {"relations": g["relations"]}
    for f in excluded:
        g = groups.get(f"heldout_family/{f}")
        if g:
            out[f"leave_{f}_out"] = gate(f"heldout_family/{f}", {"recovery": check(g["recovery"]["true"], GATE["family_recovery"]),
                                                                 "survival": check(g["survival"]["true"], GATE["family_survival"])})
    for x in out.values():
        ok = [c["pass"] for c in x["checks"].values()]
        x["verdict"] = "INCOMPLETE" if not x["complete"] or None in ok else "GO" if all(ok) else "NO-GO"
    return out


def rl_shapes(ck: Checkpoint) -> dict[str, str]:
    """{body_id: public graph hash} of the bodies that ``multibody_v3_rl`` trained on, rebuilt from their saved specs; {} for an autoencoder checkpoint.
    Refuses a ``use_z_res_prior_only`` checkpoint that does not say what it was trained on, or whose record disagrees with itself."""
    if not ck.cfg.use_z_res_prior_only and "v3" not in ck.rec:
        return {}
    v3, out = ck.rec.get("v3"), {}
    pool = v3.get("shape_pool") if isinstance(v3, dict) else None
    families = {*ck.rec["train_families"], *(b["spec"]["family"] for b in ck.bodies.values())}
    if not isinstance(pool, dict) or set(pool) != families or not all(isinstance(v, list) and v for v in pool.values()):
        raise MultiBodyFAEError(f"{ck.path}: v3.shape_pool must list the training shapes of each of {sorted(families)}; without it the held-out bodies cannot be told apart")
    for f, shapes in pool.items():
        for k, x in enumerate(shapes):
            try:
                spec, stored = Z.BodySpec.from_json(x["spec"]), (x["body_id"], x["public_graph_sha256"])
                sha = E.public_graph_sha256(Z.build_body(spec).graph)
            except Exception as e:                                               # whatever a malformed body raises, down to the XML compiler
                raise MultiBodyFAEError(f"{ck.path}: v3.shape_pool, {f}, entry {k}: missing or malformed body ({type(e).__name__}: {e})") from e
            if spec.family != f or stored != (spec.body_id, sha):
                raise MultiBodyFAEError(f"{ck.path}: v3.shape_pool, {f}, entry {k}: the saved spec is {spec} with graph hash {sha[:12]}, the record says {stored}")
            if spec.body_id in out:                                              # the second would hide the graph of the first
                raise MultiBodyFAEError(f"{ck.path}: v3.shape_pool, {f}, entry {k}: {spec} is listed twice")
            out[spec.body_id] = sha
    return out


def run_eval(ckpt: Path, zoo_root: Path, out: Path, splits: tuple[str, ...] | None = None, n_resets: int = 16, workers: int = 1, boot_draws: int = 10_000,
             horizon: int | None = None, log=print) -> dict:
    """``splits``: some of ``SPLITS``; default: all that the checkpoint has (``heldout_family`` only after ``exclude_families``)."""
    ck, zoo_root, out, plan = Checkpoint(ckpt), Path(zoo_root), Path(out), Z.load_plan(zoo_root)
    if out.exists() and any(out.iterdir()):
        raise MultiBodyFAEError(f"{out} is not empty")
    if ck.rec["provenance"]["plan_sha256"] != plan["plan_sha256"]:
        raise MultiBodyFAEError("the checkpoint was trained on another zoo plan")
    trained, excluded, rows = ck.rec["train_families"], list(ck.cfg.exclude_families), {r["actor_id"]: r for r in plan["rows"]}
    targets = {"dev_shape": [i for i, b in plan["bodies"].items() if b["role"] == "dev_shape" and b["family"] in trained],
               "heldout_family": [i for i, b in plan["bodies"].items() if b["family"] in excluded], "train_shape": list(ck.bodies)}
    splits = tuple(s for s in SPLITS if targets[s]) if splits is None else tuple(splits)
    if not splits or any(s not in SPLITS or not targets[s] for s in splits):
        raise MultiBodyFAEError(f"splits {splits}: choose from {[s for s in SPLITS if targets[s]]} for this checkpoint")
    rl = rl_shapes(ck)
    names, shas = {*ck.bodies, *rl}, {*(b["public_graph_sha256"] for b in ck.bodies.values()), *rl.values()}
    for s in ("dev_shape", "heldout_family"):                                    # also when only train_shape was asked for
        seen = [i for i in targets[s] if i in names or plan["bodies"][i]["public_graph_sha256"] in shas]
        if seen or any(rows[a]["body_id"] in targets[s] for a in ck.rec["train_actor_ids"]):
            raise MultiBodyFAEError(f"{s}: {seen} was trained on")
    # ---- sources: the training actors; weights and public graphs only
    src = [rows[i] for i in ck.rec["train_actor_ids"]]
    raws, qualified = {}, {}
    for r in src:
        raws[r["actor_id"]] = Z.load_actor(zoo_root, r, plan)[0]
    wanted = {i for s in splits for i in targets[s]}
    for r in plan["rows"]:
        if r["body_id"] in wanted and (Z.actor_path(zoo_root, r) / "metadata.json").exists():
            qualified[r["actor_id"]] = bool(Z.verify_actor(Z.actor_path(zoo_root, r), r, plan)["qualified"])
    teachers = {(r["body_id"], r["regime"], r["seed"]): r["actor_id"] for r in plan["rows"] if r["actor_id"] in qualified}
    audit = {s: target_teachers(plan["rows"], targets[s], qualified) for s in splits}
    audit |= {f"heldout_family/{f}": target_teachers(plan["rows"], [i for i in targets["heldout_family"] if plan["bodies"][i]["family"] == f], qualified)
              for f in excluded if "heldout_family" in splits}
    every = target_teachers(plan["rows"], wanted, qualified)
    specs = {i: Z.plan_body(plan, i) for i in plan["bodies"]}
    graphs = {i: Z.build_body(s).graph for i, s in specs.items()}
    sem, z = ck.cfg.sem_dim, {r["actor_id"]: ck.encode(raws[r["actor_id"]], specs[r["body_id"]]) for r in src}
    unit = {i: v[:sem] / max(np.linalg.norm(v[:sem]), 1e-300) for i, v in z.items()}
    wrong = F.wrong_regime_donors([{**r, "family": r["body_id"]} for r in src])
    log(f"{len(src)} source actors encoded; targets: " + "; ".join(f"{s} {', '.join(targets[s])}" for s in splits)
        + f"; planned target teachers {every['planned']}, missing {len(every['missing'])}, not qualified {len(every['unqualified'])}")
    # ---- actors to run, and deduplicated simulator jobs
    jobs, gaps, maps, cells = {}, {}, {}, []

    def decoded(name, zz, target):
        d = out / "decoded" / target / name
        if d not in gaps:
            gaps[d] = ck.export(d, zz, graphs[target])
        return str(d)

    def copied(actor, target):
        """(path, description) of a training actor copied onto a target body."""
        b, d = rows[actor]["body_id"], out / "copied" / target / actor
        if (b, target) not in maps:
            maps[b, target] = port_map(graphs[b], graphs[target])
        if not d.exists():
            F.write_actor(d, copy_policy(T.load_encoder_actor(Z.actor_path(zoo_root, rows[actor]), "folded"), maps[b, target]))
        return str(d), {"donor": actor, "donor_body": b, "regime": rows[actor]["regime"], "coverage": maps[b, target]["coverage"]}

    def cell(target, regime, path):
        job = (specs[target], regime, plan["push_mass"], path, n_resets, horizon)
        jobs.setdefault(job, None)
        return job

    for s in splits:
        for target in targets[s]:
            near = nearest_body(graphs[target], {i: graphs[i] for i in ck.bodies})
            for r in src:
                i, b, reg = r["actor_id"], r["body_id"], r["regime"]
                own = s == "train_shape"
                if own and b != target:
                    continue
                full = own and not ck.cfg.use_z_res_prior_only
                part, tag = (lambda v: v) if full else (lambda v: v[:sem]), "full" if full else "sem"
                pool = [x for x in src if x["body_id"] == near and not (own and x["actor_id"] == i)]
                if not pool:
                    raise MultiBodyFAEError(f"{near}: no training actor to copy onto {target}")
                found = max(pool, key=lambda x: (float(unit[x["actor_id"]] @ unit[i]), x["actor_id"]))["actor_id"]
                label = [x for x in pool if x["regime"] == reg]
                oracle = min(label, key=lambda x: (x["seed"] != r["seed"], x["seed"]))["actor_id"] if label else None
                teacher = teachers.get((target, reg, r["seed"]))                 # missing: no teacher, never another seed's
                path, copies = {}, {}
                for k, a in (("copy_retrieved", found), ("copy_source", None if own else i), ("copy_oracle", oracle)):
                    path[k], copies[k] = copied(a, target) if a else (None, None)
                path |= {"true": decoded(f"{tag}_{i}", part(z[i]), target), "wrong": decoded(f"{tag}_{wrong[i]}", part(z[wrong[i]]), target),
                         "mean": decoded(f"{tag}_mean_{b}", part(ck.z_mean(b)), target), "teacher": teacher and str(Z.actor_path(zoo_root, rows[teacher]))}
                cells.append({"split": s, "source": i, "source_body": b, "target_body": target, "family": specs[target].family, "regime": reg, "nearest_body": near,
                              "relation": "same_body" if own else "same_family" if r["family"] == specs[target].family else "cross_family", "teacher": teacher,
                              "wrong_donor": wrong[i], "copies": copies,
                              "result": {k: cell(target, reg, path.get(k)) if k == "zero" or path[k] else None for k in KINDS}})
    log(f"{len(cells)} cells, {len(jobs)} simulator jobs x {n_resets} episodes, {workers} workers")
    for job, res in zip(jobs, run_jobs(list(jobs), workers)):
        jobs[job] = res
    for c in cells:
        c["result"] = {k: v if v is None else jobs[v] for k, v in c["result"].items()}
    groups = {}
    for s in splits:
        mine = [c for c in cells if c["split"] == s]
        fams = list(dict.fromkeys(c["family"] for c in mine))
        parts = [(s, mine)] + [(f"{s}/{f}", [c for c in mine if c["family"] == f]) for f in fams]
        if s != "train_shape":
            parts += [(f"{n}/{rel}", x) for n, y in parts for rel in RELATIONS if (x := [c for c in y if c["relation"] == rel]) and len(x) < len(y)]
        groups |= {n: group_report(x, n, boot_draws) for n, x in sorted(parts, key=lambda p: p[0])}
    rep = {"kind": "multibody_fae_eval", "ckpt": str(ck.path), "ckpt_sha256": ck.rec["weights_sha256"], "step": ck.rec["step"], "smoke": ck.rec["smoke"],
           "source_input_mode": ck.cfg.source_input_mode, "use_z_res_prior_only": ck.cfg.use_z_res_prior_only, "train_body_ids": ck.rec["train_body_ids"], "exclude_families": excluded, "plan_sha256": plan["plan_sha256"],
           "splits": {s: targets[s] for s in splits}, "n_resets": n_resets, "boot_draws": boot_draws, "horizon": horizon, "namespace": EVAL_NAMESPACE,
           "planned_target_teachers": every["planned"], "missing_target_teachers": len(every["missing"]), "unqualified_target_teachers": len(every["unqualified"]),
           "target_teachers": audit, "max_export_gap": max(gaps.values()), "git_rev": T._git_rev(), "groups": groups,
           "gates": gate_report(groups, [f for f in trained if f"dev_shape/{f}" in groups], excluded, audit), "cells": cells}
    atomic_write_bytes(out / "latents.npz", T._npz_bytes({"z": np.array([z[r["actor_id"]] for r in src]), "actor_id": np.array([r["actor_id"] for r in src])}))
    atomic_write_bytes(out / "summary.txt", render_summary(rep).encode())
    atomic_write_json(out / "eval.json", rep)
    return rep


def render_summary(rep: dict) -> str:
    n = lambda x, f="+.3f": "n/a" if x is None else format(x, f)  # noqa: E731
    ci = lambda b: "n/a" if b is None else f"{b['mean']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]"  # noqa: E731
    short = {"copy_retrieved": "retrieved", "copy_source": "source", "copy_oracle": "ORACLE"}
    lines = [f"multibody_fae step {rep['step']}, {rep['n_resets']} paired resets, encoder input {rep['source_input_mode']}"
             + (", z_res_prior in every split" if rep["use_z_res_prior_only"] else "") + ("  [SMOKE]" if rep["smoke"] else ""),
             f"trained on {', '.join(rep['train_body_ids'])}" + (f"; families left out: {', '.join(rep['exclude_families'])}" if rep["exclude_families"] else "")]
    counts = lambda x: ", ".join(f"{k} {x[k]}" for k in ("planned_target_teachers", "missing_target_teachers", "unqualified_target_teachers"))  # noqa: E731
    lines.append(f"all evaluated splits: {counts(rep)}")
    for s in rep["splits"]:
        lines += [f"  {s}, {k}: {', '.join(v)}" for k in ("missing", "unqualified") if (v := rep["target_teachers"][s][k])]
    for s, bodies in rep["splits"].items():
        lines += ["", f"{s}: {', '.join(bodies)}",
                  "  recovery = (condition - zero) / (teacher - zero); retrieved, source: deployable copies; ORACLE: copy chosen by the regime label",
                  f"  {'group':38s}{'n':>5s}" + "".join(f"{short.get(k, k):>11s}" for k in KINDS[1:])]
        mine = {k: g for k, g in rep["groups"].items() if k.split("/")[0] == s}
        for what, f in (("recovery", ".0%"), ("survival", ".2f"), ("score", "+.3f")):
            for k, g in mine.items():
                lines.append(f"  {k:38s}{g['n']:5d}" + "".join(f"{n(g[what].get(c), f):>11s}" for c in KINDS[1:]) + f"  {what}"
                             + (f", teacher {n(g[what]['teacher'], f)}" if what != "recovery" else ""))
        lines.append("  paired score differences [95% CI]")
        for k, g in mine.items():
            lines.append(f"  {k:38s} true - wrong {ci(g['true_minus_wrong'])}  true - mean {ci(g['true_minus_mean'])}  true - retrieved copy "
                         f"{ci(g['true_minus_copy_retrieved'])}  true - source copy {ci(g['true_minus_copy_source'])}"
                         f"  true - best deployable copy ({short[g['best_deployable_copy']]}) {n(g['points_over_best_copy'] and 100 * g['points_over_best_copy'], '+.1f')} points"
                         f"  true - ORACLE {ci(g['true_minus_copy_oracle'])}")
        lines.append("  port coverage of the copies, observations / actions (retrieved regime correct)")
        for k, g in mine.items():
            lines.append(f"  {k:38s} " + "  ".join(f"{short[c]} {v['obs']:.0%} / {v['act']:.0%}" for c, v in g["coverage"].items()) + f"  ({g['retrieved_regime_correct']:.0%})")
    lines += ["", "Step 2B gates"] + ([] if rep["gates"] else ["  none: no held-out split was evaluated"])
    for k, g in rep["gates"].items():
        lines.append(f"  {k}: {g['verdict']}" + ("  [SMOKE: not a result]" if rep["smoke"] else "") + f"  ({counts(g)})")
        if len(g.get("relations", RELATIONS)) < 2:
            lines.append(f"    only {g['relations'][0]} sources: no separate check per relation")
        for name, c in g["checks"].items():
            lines.append(f"    {name:48s}{n(c['value']):>8s}  needs {'>' if c['strict'] else '>='} {c['threshold']:.2f}  {'undecided' if c['pass'] is None else 'pass' if c['pass'] else 'fail'}")
    return "\n".join(lines) + "\n"
