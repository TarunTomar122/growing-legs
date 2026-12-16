"""general_zoo_v2: 432 new specialists on the bodies, environments, PPO settings and file layout of general_zoo_v1.

Nothing of v1 is written or redefined here: this module composes ``general_zoo_env`` (XML patcher, rewards, simulators) and
``general_zoo_train`` (PPO, folding, export) and adds a continuous regime space and a manifest.

Regime space
------------
One regime = an objective (a v1 reward kind) + 7 physical parameters, with the same meaning on the three bodies:

  friction       floor and feet, 0.15 .. 1.60 (nominal 0.9), log axis
  slope_deg      -8 .. 8, positive is uphill towards +x (so it is downhill for ``backward``)
  payload_frac   torso mass change. > 0: this fraction of the nominal TOTAL mass is added to the torso, as in v1's ``payload``.
                 < 0: this fraction of the nominal TORSO mass is removed, as in v1's ``light_torso``. (Walker's torso is 15 % of
                 its mass: removing 20 % of the total would leave it a negative mass.)
  gravity_scale  0.85 .. 1.25
  damping_scale  actuated joints, 0.5 .. 3.0, log axis
  gear_scale     0.60 .. 1.20
  push_scale     0 (calm) or 0.15 .. 0.50: the LARGEST impulse of the push schedule, in whole-body-mass x v0 (``push_mass``
                 "total"). Impulses are uniform in [push_scale / 2, push_scale]; 0.50 is exactly v1's ``pushes`` regime.

``regime_vec`` is the normalized 7-vector in the order of ``AXES``: (t(x) - t(nominal)) / (largest |t(x) - t(nominal)| of the
axis), t = log or identity. Nominal is 0 and every entry is in [-1, 1]. Like the regime label it is written to the plan and to
``metadata.json`` only; it never reaches an observation or the public graph.

A regime becomes a ``general_zoo_env.RegimeSpec``. Its ``pushes`` field is then a multiplier of v1's push forces
(``push_scale / 0.50``) instead of a bool: v1 code reads the field as ``float(r.pushes)`` or as a truth value, so every v1
entry point that takes a ``RegimeSpec`` simulates the right pushes.

Catalog
-------
``CONTINUOUS`` is a frozen literal table: 14 single-axis regimes (two per axis), 14 two-axis, 14 with three to five axes. It was
drawn once by a seeded search (stratified values per axis) that balanced the objectives: every objective occurs 7 times and has
one low (< 0.35), one middle and one high (> 1.0) friction and 4 nominal ones, and the mean of every other axis is close to
equal across objectives. ``HELDOUT`` has one regime per objective. ``check_catalog`` enforces, as largest difference over the
axes of ``regime_vec``: at least 0.25 from every v1 dev / sealed regime with the same objective, and at least 0.25 between a
held-out regime and any training regime of v1 or v2 whatever its objective.

Manifest
--------
  role      arm                 regimes               seeds      actors
  v2_train  v2_anchor           6 v1 train regimes    3 .. 8     108
  v2_train  v2_continuous       v2_c00 .. v2_c41      0, 1       252
  v2_val    v2_val_anchor       6 v1 train regimes    9, 10       36
  v2_val    v2_val_continuous   v2_vc00 .. v2_vc05    0, 1        36

``ppo_seed`` hashes "v2:<body>:<regime>:<seed>". The roles differ from v1's on purpose: v1 loaders select ``train_fit`` and
cannot pick up a v2 actor by accident. ``config_sha256`` is v1's hash (environment version, PPO settings, push mass), so equal
hashes mean that actors of the two zoos were trained under the same protocol; ``build_v2_plan(v1_root=...)`` requires it.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import jax
import numpy as np

from . import general_zoo_env as E
from . import general_zoo_train as T
from .ppo_compiled import PPOConfig
from .schema import stable_hash

VERSION = "general_zoo_v2"
PLAN_KIND = "general_zoo_v2_plan"
OBJECTIVES = ("forward", "backward", "crouch", "high_posture", "economical", "sprint")
ANCHORS = ("nominal", "ice", "grip", "uphill", "payload", "backward")
ANCHOR_TRAIN_SEEDS, ANCHOR_VAL_SEEDS, CONTINUOUS_SEEDS = (3, 4, 5, 6, 7, 8), (9, 10), (0, 1)
ARMS = {"v2_anchor": ("v2_train", 108), "v2_continuous": ("v2_train", 252),
        "v2_val_anchor": ("v2_val", 36), "v2_val_continuous": ("v2_val", 36)}
MIN_HELDOUT_DISTANCE = 0.25


# ---------------------------------------------------------------- regime space

@dataclass(frozen=True)
class Axis:
    name: str
    lo: float
    hi: float
    nominal: float
    log: bool = False

    def _t(self, x: float) -> float:
        return math.log(x) if self.log else float(x)

    def normalize(self, x: float) -> float:
        n = self._t(self.nominal)
        return (self._t(x) - n) / max(abs(self._t(self.lo) - n), abs(self._t(self.hi) - n))


MAX_PUSH, MIN_PUSH = E.PUSH_RANGE[1], 0.15
AXES = (Axis("friction", 0.15, 1.60, E.NOMINAL_MU, log=True), Axis("slope_deg", -8.0, 8.0, 0.0), Axis("payload_frac", -0.20, 0.40, 0.0),
        Axis("gravity_scale", 0.85, 1.25, 1.0), Axis("damping_scale", 0.5, 3.0, 1.0, log=True), Axis("gear_scale", 0.60, 1.20, 1.0),
        Axis("push_scale", 0.0, MAX_PUSH, 0.0))
AXIS_NAMES = tuple(a.name for a in AXES)


@dataclass(frozen=True)
class ContinuousRegime:
    regime_id: str
    objective: str
    friction: float = E.NOMINAL_MU
    slope_deg: float = 0.0
    payload_frac: float = 0.0
    gravity_scale: float = 1.0
    damping_scale: float = 1.0
    gear_scale: float = 1.0
    push_scale: float = 0.0

    def __post_init__(self):
        bad = [a.name for a in AXES if not a.lo <= getattr(self, a.name) <= a.hi]
        if self.objective not in OBJECTIVES or bad or 0.0 < self.push_scale < MIN_PUSH:
            raise ValueError(f"{self.regime_id}: objective or parameter outside the supported range {bad}: {self}")

    @property
    def physics(self) -> dict[str, float]:
        return {n: float(getattr(self, n)) for n in AXIS_NAMES}

    @property
    def vec(self) -> list[float]:
        """The normalized 7-vector, in the order of ``AXES``."""
        return [a.normalize(getattr(self, a.name)) for a in AXES]

    @property
    def active_axes(self) -> tuple[str, ...]:
        return tuple(a.name for a in AXES if getattr(self, a.name) != a.nominal)

    def spec(self, split: str = "train") -> E.RegimeSpec:
        p = self.payload_frac
        return E.RegimeSpec(self.regime_id, split, mu=self.friction, incline_deg=self.slope_deg, gravity_scale=self.gravity_scale,
                            torso_mass_scale=1.0 + min(p, 0.0), added_mass_frac=max(p, 0.0), damping_scale=self.damping_scale,
                            gear_scale=self.gear_scale, pushes=self.push_scale / MAX_PUSH if self.push_scale else False,
                            reward=self.objective)


_c = ContinuousRegime
CONTINUOUS = (
    # one axis
    _c("v2_c00", "high_posture", friction=1.33),
    _c("v2_c01", "backward", friction=0.18),
    _c("v2_c02", "sprint", slope_deg=7.3),
    _c("v2_c03", "forward", slope_deg=-5.7),
    _c("v2_c04", "forward", payload_frac=0.32),
    _c("v2_c05", "economical", payload_frac=-0.1),
    _c("v2_c06", "crouch", gravity_scale=0.88),
    _c("v2_c07", "sprint", gravity_scale=1.21),
    _c("v2_c08", "crouch", damping_scale=2.23),
    _c("v2_c09", "economical", damping_scale=0.53),
    _c("v2_c10", "backward", gear_scale=1.12),
    _c("v2_c11", "high_posture", gear_scale=0.65),
    _c("v2_c12", "backward", push_scale=0.35),
    _c("v2_c13", "forward", push_scale=0.17),
    # two axes
    _c("v2_c14", "forward", friction=0.47, slope_deg=2.1),
    _c("v2_c15", "high_posture", friction=0.37, payload_frac=0.27),
    _c("v2_c16", "sprint", friction=0.16, gear_scale=0.9),
    _c("v2_c17", "crouch", friction=0.21, push_scale=0.27),
    _c("v2_c18", "high_posture", slope_deg=-6.7, gravity_scale=1.11),
    _c("v2_c19", "economical", slope_deg=4.7, gear_scale=0.69),
    _c("v2_c20", "economical", slope_deg=2.7, push_scale=0.3),
    _c("v2_c21", "crouch", payload_frac=-0.13, gravity_scale=1.2),
    _c("v2_c22", "high_posture", payload_frac=0.21, damping_scale=1.3),
    _c("v2_c23", "crouch", payload_frac=0.38, push_scale=0.38),
    _c("v2_c24", "sprint", gravity_scale=0.9, damping_scale=0.77),
    _c("v2_c25", "backward", gravity_scale=1.24, gear_scale=0.79),
    _c("v2_c26", "backward", damping_scale=1.82, gear_scale=1.18),
    _c("v2_c27", "forward", damping_scale=0.58, push_scale=0.32),
    # three to five axes
    _c("v2_c28", "backward", friction=1.44, gravity_scale=0.94, gear_scale=0.72),
    _c("v2_c29", "sprint", friction=1.24, slope_deg=-4.1, damping_scale=2.57),
    _c("v2_c30", "economical", friction=0.28, slope_deg=-7.6, payload_frac=0.13),
    _c("v2_c31", "high_posture", payload_frac=-0.18, gravity_scale=0.86, push_scale=0.21),
    _c("v2_c32", "high_posture", friction=0.32, slope_deg=6.6, gravity_scale=1.18, push_scale=0.41),
    _c("v2_c33", "forward", friction=0.25, slope_deg=4.0, damping_scale=2.79, gear_scale=0.63),
    _c("v2_c34", "economical", friction=0.56, payload_frac=-0.15, damping_scale=2.06, push_scale=0.48),
    _c("v2_c35", "crouch", friction=1.08, slope_deg=-4.8, gravity_scale=1.15, gear_scale=0.76),
    _c("v2_c36", "forward", friction=1.53, gravity_scale=1.13, gear_scale=1.16, push_scale=0.24),
    _c("v2_c37", "crouch", friction=0.6, slope_deg=5.7, gravity_scale=0.92, damping_scale=0.71),
    _c("v2_c38", "sprint", payload_frac=0.16, gravity_scale=1.06, damping_scale=1.46, gear_scale=0.83, push_scale=0.47),
    _c("v2_c39", "sprint", friction=0.72, slope_deg=-3.1, payload_frac=0.09, damping_scale=0.62, push_scale=0.2),
    _c("v2_c40", "backward", friction=0.43, slope_deg=-1.9, payload_frac=0.23, gear_scale=0.87, push_scale=0.43),
    _c("v2_c41", "economical", friction=1.14, payload_frac=0.34, gravity_scale=1.08, damping_scale=1.64, gear_scale=1.09),
)
HELDOUT = (
    _c("v2_vc00", "sprint", slope_deg=-2.8),
    _c("v2_vc01", "high_posture", damping_scale=1.35),
    _c("v2_vc02", "backward", damping_scale=0.55, gear_scale=0.82),
    _c("v2_vc03", "crouch", friction=0.34, gravity_scale=0.87),
    _c("v2_vc04", "forward", friction=1.43, slope_deg=-6.8, payload_frac=0.34, push_scale=0.23),
    _c("v2_vc05", "economical", payload_frac=0.38, gravity_scale=0.88, gear_scale=1.14, push_scale=0.23),
)


def from_v1(spec: E.RegimeSpec) -> tuple[str, np.ndarray]:
    """(objective, regime_vec) of a v1 regime. ``light_torso`` is slightly outside this space (-0.25) and ``bounding`` is an
    objective that v2 does not have; both still have coordinates, which is all that a distance needs."""
    payload = spec.added_mass_frac if spec.added_mass_frac else spec.torso_mass_scale - 1.0
    x = (spec.mu, spec.incline_deg, payload, spec.gravity_scale, spec.damping_scale, spec.gear_scale, MAX_PUSH * float(spec.pushes))
    return spec.reward, np.array([a.normalize(v) for a, v in zip(AXES, x)])


def _anchor(name: str) -> ContinuousRegime:
    r = E.REGIMES[name]
    return ContinuousRegime(name, r.reward, r.mu, r.incline_deg, r.added_mass_frac, r.gravity_scale, r.damping_scale, r.gear_scale,
                            MAX_PUSH * float(r.pushes))


REGIMES = {r.regime_id: r for r in (*map(_anchor, ANCHORS), *CONTINUOUS, *HELDOUT)}
HELDOUT_IDS = frozenset(r.regime_id for r in HELDOUT)


def get_spec(regime_id: str) -> E.RegimeSpec:
    """The simulator's regime: v1's own object for an anchor."""
    if regime_id in ANCHORS:
        return E.REGIMES[regime_id]
    return REGIMES[regime_id].spec("dev" if regime_id in HELDOUT_IDS else "train")


def catalog_sha256() -> str:
    return stable_hash([asdict(r) for r in REGIMES.values()])


CATALOG_SHA256 = "6e8cbfd3bc2d2e0b08f0bb6a6588465e66ea8e38b51593d739e3659471f7b91b"     # frozen: a test fails on any edit


def check_catalog() -> dict[str, float]:
    """Distances of the docstring; raises when one is too small."""
    far = lambda v, w: float(np.abs(np.asarray(v) - w).max())  # noqa: E731
    reserved = [from_v1(r) for r in E.REGIME_LIST if r.split != "train"]
    train = [from_v1(r)[1] for r in E.REGIME_LIST if r.split == "train"] + [r.vec for r in CONTINUOUS]
    out = {"to_v1_dev_and_sealed_same_objective": min(far(r.vec, v) for r in CONTINUOUS + HELDOUT for o, v in reserved if o == r.objective),
           "heldout_to_any_training_regime": min(far(r.vec, v) for r in HELDOUT for v in train)}
    if min(out.values()) < MIN_HELDOUT_DISTANCE or len(REGIMES) != len(ANCHORS) + 48:
        raise T.ZooError(f"v2 catalog is too close to a held-out regime or has a duplicate id: {out}")
    return out


def verify_v2_physics(env: E.GeneralRegimeNativeEnv, regime_id: str) -> dict:
    """Read the 7 parameters back from the COMPILED model and the push coefficient of an environment, and compare them with the
    regime. Comes on top of ``general_zoo_env.verify_compiled_physics``, which compares whole arrays with the spec."""
    base = E.verify_compiled_physics(env.mj_model, env.family, get_spec(regime_id))
    b, m, n, r = env.body, env.mj_model, env.body.model, REGIMES[regime_id]
    foot, (gx, _, gz) = int(b.foot_geoms[0]), m.opt.gravity
    dof, ratio = b.act_dofs[0], m.body_mass[b.torso] / b.torso_mass
    got = {"friction": m.geom_friction[foot, 0], "slope_deg": math.degrees(math.atan2(-gx, -gz)),
           "payload_frac": (ratio - 1.0) * (b.torso_mass / b.total_mass if ratio > 1.0 else 1.0),
           "gravity_scale": math.hypot(gx, gz) / E.G0, "damping_scale": m.dof_damping[dof] / n.dof_damping[dof],
           "gear_scale": m.actuator_gear[0, 0] / n.actuator_gear[0, 0], "push_scale": MAX_PUSH * float(env._coef["push"])}
    bad = {k: (float(v), r.physics[k]) for k, v in got.items() if not abs(v - r.physics[k]) <= 1e-9}
    if bad or env.regime.reward != r.objective:
        raise E.PhysicsMismatchError(f"{env.family}/{regime_id}: compiled != planned: {bad or env.regime.reward}")
    return {**base, "regime_params": {k: float(v) for k, v in got.items()}}


# ---------------------------------------------------------------- manifest

def ppo_seed(family: str, regime_id: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f"v2:{family}:{regime_id}:{seed}".encode()).digest()[:4], "little") >> 1


def actor_row(family: str, regime_id: str, seed: int, arm: str) -> dict:
    r = REGIMES[regime_id]
    return {"actor_id": f"{family}__{regime_id}__s{seed}", "family": family, "regime": regime_id, "seed": int(seed), "arm": arm,
            "role": ARMS[arm][0], "regime_split": get_spec(regime_id).split, "ppo_seed": ppo_seed(family, regime_id, seed),
            "objective": r.objective, "regime_vec": r.vec, "regime_params": r.physics}


def v2_manifest() -> list[dict]:
    """432 rows in a fixed random order."""
    cells = [("v2_anchor", ANCHORS, ANCHOR_TRAIN_SEEDS), ("v2_continuous", [r.regime_id for r in CONTINUOUS], CONTINUOUS_SEEDS),
             ("v2_val_anchor", ANCHORS, ANCHOR_VAL_SEEDS), ("v2_val_continuous", [r.regime_id for r in HELDOUT], CONTINUOUS_SEEDS)]
    rows = [actor_row(f, r, s, arm) for arm, regimes, seeds in cells for f in E.BODIES for r in regimes for s in seeds]
    v1 = T.scale_manifest()
    ids, seeds = ([r[k] for r in rows + v1] for k in ("actor_id", "ppo_seed"))
    if {a: sum(r["arm"] == a for r in rows) for a in ARMS} != {a: n for a, (_, n) in ARMS.items()} or \
            len(set(ids)) != len(ids) or len(set(seeds)) != len(seeds):
        raise T.ZooError("v2 manifest: wrong counts, or an actor id / PPO seed shared with another v2 or v1 actor")
    return T._shuffled(rows, "v2")


def v1_reference(v1_root: Path, config_sha256: dict) -> dict:
    """What a joint training set needs to know about a finished v1 scale root. Reads its plan and the metadata of ``train_fit``
    actors; writes nothing and opens no other actor."""
    v1_root = Path(v1_root).resolve()
    plan = T.load_plan(v1_root)
    if plan["cohort"] != "scale" or plan["config_sha256"] != config_sha256:
        raise T.ZooError(f"{v1_root}: not a v1 scale root with this plan's PPO settings and push mass ({plan['push_mass']}); "
                         "actors of the two zoos would not be comparable")
    metas = [Path(r.get("reuse_from") or v1_root / "actors" / r["actor_id"]) / "metadata.json" for r in plan["rows"] if r["role"] == "train_fit"]
    ok = sum(json.loads(p.read_text())["qualified"] for p in metas if p.exists())
    return {"root": str(v1_root), "plan_sha256": plan["plan_sha256"], "role": "train_fit", "n_planned": len(metas), "n_qualified": ok,
            "n_training_actors_with_v2": ok + sum(n for role, n in ARMS.values() if role == "v2_train")}


def build_v2_plan(push_mass: str = "total", timesteps: dict[str, int] | None = None, v1_root: Path | None = None) -> dict:
    E.push_impulse_unit("ant", push_mass)
    if set(timesteps or {}) - set(E.BODIES):
        raise T.ZooError(f"timesteps for unknown bodies {sorted(set(timesteps) - set(E.BODIES))}")
    ppo = {f: asdict(T.ppo_config(f, (timesteps or {}).get(f))) for f in E.BODIES}
    config = {f: T._config_sha(ppo[f], push_mass) for f in E.BODIES}
    plan = {"kind": PLAN_KIND, "version": VERSION, "cohort": "v2", "push_mass": push_mass, "ppo": ppo, "config_sha256": config,
            "catalog_sha256": E.catalog_sha256(), "v2_catalog_sha256": catalog_sha256(), "catalog_distances": check_catalog(),
            "public_graph_sha256": {f: E.public_graph_sha256(f) for f in E.BODIES}, "axes": [asdict(a) for a in AXES],
            "v1_reference": None if v1_root is None else v1_reference(v1_root, config), "rows": v2_manifest()}
    plan["plan_sha256"] = stable_hash(plan)
    return plan


def write_plan(root: Path, plan: dict) -> Path:
    root = Path(root).resolve()
    ref = plan["v1_reference"]
    if ref and Path(ref["root"]) in (root, *root.parents):
        raise T.ZooError(f"{root} is inside the v1 root; v2 never writes there")
    return T.write_plan(root, plan)


def load_plan(root: Path) -> dict:
    path = Path(root) / "plan.json"
    if not path.exists():
        raise T.ZooError(f"{path} is missing (run `plan` first)")
    plan = json.loads(path.read_text())
    if plan.get("kind") != PLAN_KIND or stable_hash({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]:
        raise T.ZooError(f"{path} was edited or is not a {PLAN_KIND}")
    if (plan["catalog_sha256"], plan["v2_catalog_sha256"]) != (E.catalog_sha256(), catalog_sha256()) or \
            plan["public_graph_sha256"] != {f: E.public_graph_sha256(f) for f in E.BODIES}:
        raise T.ZooError(f"{path} was written by another version of the regimes or bodies")
    return plan


# ---------------------------------------------------------------- training

def export_meta(env: E.GeneralRegimeNativeEnv, row: dict) -> dict:
    """The v2 entries of ``metadata.json``; ``T.export_actor`` adds everything a v1 actor has. ``version`` stays that of the
    environment (general_zoo_v1), ``zoo_version`` says which manifest the actor belongs to."""
    return {"zoo_version": VERSION, **{k: row[k] for k in ("arm", "objective", "regime_vec", "regime_params")},
            "regime_axes": list(AXIS_NAMES), "verified_compiled_physics": verify_v2_physics(env, row["regime"])}


def train_shard(root: Path, task_index: int, num_tasks: int, smoke: bool = False, log=print) -> list[dict]:
    """Train the missing actors of one shard with v1's PPO, one compilation per body. ``smoke``: tiny budget, ``<root>/smoke``."""
    root, plan = Path(root), load_plan(root)
    if str(jax.config.jax_default_matmul_precision) != "highest" and not smoke:
        raise T.ZooError("set JAX_DEFAULT_MATMUL_PRECISION=highest before importing jax")
    out_root, ppos, done = root / "smoke" if smoke else root, {}, []
    for row in T.shard_rows(plan, task_index, num_tasks):
        out = out_root / "actors" / row["actor_id"]
        if out.exists():
            T.verify_actor(out)
            log(f"{row['actor_id']}: complete, skipped")
            continue
        family, spec, t0 = row["family"], get_spec(row["regime"]), time.time()
        cfg = T.ppo_config(family, smoke=True) if smoke else PPOConfig(**plan["ppo"][family])
        env, native = (cls(family, spec, plan["push_mass"]) for cls in (E.GeneralRegimeMJXEnv, E.GeneralRegimeNativeEnv))
        extra = export_meta(native, row)                                         # refuses wrong physics before training
        if family not in ppos:
            ppos[family] = T.GeneralPPO(env, cfg)
        ppo, curve = ppos[family], []

        def on_epoch(e, steps, params, metrics):
            ev = E.evaluate_native(native, T.NumpyActor(T.actor_arrays(params, native.graph)[0]), 4, "progress")  # noqa: B023
            curve.append({"epoch": e, "env_steps": steps, "wall_s": round(time.time() - t0, 1),  # noqa: B023
                          **{k: ev[k] for k in ("score", "commanded_distance", "median_survival_frac")}})
            log(f"{row['actor_id']} {json.dumps(curve[-1])}")  # noqa: B023

        params, steps = ppo.train(env.regime_tree(), row["ppo_seed"], on_epoch)
        meta = {"smoke": smoke, "plan_sha256": plan["plan_sha256"], "ppo": asdict(cfg), "env_steps": steps,
                "config_sha256": T._config_sha(asdict(cfg), plan["push_mass"]), "training_curve": curve, "wall_s": time.time() - t0,
                "git_rev": T._git_rev(), "device": str(jax.devices()[0]),
                "jax_default_matmul_precision": str(jax.config.jax_default_matmul_precision), **extra}
        rec = T.export_actor(out, params, native, row, meta)
        log(f"{row['actor_id']}: exported, qualified={rec['qualified']}, {rec['wall_s']:.0f} s, "
            f"parity={rec['parity']['max_abs_folded']:.1e}, compiled={ppo.compiled_counts()}")
        done.append(rec)
    return done


def status(root: Path) -> dict:
    plan, rows = load_plan(root), []
    for r in plan["rows"]:
        path, state = Path(root) / "actors" / r["actor_id"] / "metadata.json", "missing"
        if path.exists():
            state = "qualified" if json.loads(path.read_text())["qualified"] else "not_qualified"
        rows.append({"index": r["index"], "actor_id": r["actor_id"], "arm": r["arm"], "state": state})
    count = lambda on: {s: sum(x["state"] == s for x in on) for s in ("qualified", "not_qualified", "missing")}  # noqa: E731
    return {"cohort": "v2", "total": len(rows), **count(rows), "by_arm": {a: count([x for x in rows if x["arm"] == a]) for a in ARMS}, "rows": rows}
