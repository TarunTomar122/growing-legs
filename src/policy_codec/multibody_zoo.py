"""Multi-body specialist zoo: the regimes of general_zoo_v1 on parameterized bodies (foundation plan, step 2B).

One specialist = one (body, regime, seed); a body is a ``BodySpec`` = family + overrides of its ``params_cls``, named by ``body_id``
(``ant__s080`` = the family's shape field at 0.80 of nominal). Actors are stored like those of general_zoo_v1.

Same physics, by construction
-----------------------------
``general_zoo_env`` defines regimes, rewards, pushes and both simulators, but looks every body up by family name. ``GE`` below is a private second
instance of that same source file in which the three body lookups (``nominal_body``, ``PUSH_SUBSTEPS``, ``ECONOMY_WEIGHT``) accept a
``BodySpec``; everything else in it is the original code. The public module is neither modified nor patched, and its classes ``RegimeSpec`` and
its catalog are shared. Every body has its own units (h0, v0, t0, torso mass, total mass), measured in its own home pose.

Public graph
------------
``params`` holds the generator parameters, the nominal height and, unlike v1, the home pose ``home_qpos``, so that ``general_fae.xml_target_norm``
accepts every variant. ``v1_graph_sha256`` is the hash of the same graph without ``home_qpos``: for an unmodified body exactly v1's.

Pilot catalog ``pilot_v1``: 12 bodies (3 families x shape 0.80 / 1.00 / 1.20 for training, 0.90 held out) x 6 regimes x 2 seeds = 144 actors. The
shape field is one limb length per family (``SHAPE_FIELDS``); HalfCheetah's is its hind leg only, so its shapes also stand at another pitch
once the feet load. Every regime is a training regime of v1.

Reuse of v1 actors: the 36 actors on the unmodified bodies are the same training runs as v1's (same XML, regime, PPO settings, push mass and PPO
seed). ``link_v1_actor`` links one only after checking all of those, its file hashes and its qualification; the new directory has its own
``metadata.json`` and symlinks to the weight files.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from . import general_zoo_env as E
from . import general_zoo_train as T
from . import wall2_rl_3body as W
from .envs.locomotion import FAMILIES as _ALL_FAMILIES
from .envs.locomotion import RootKinematics
from .envs.xml_graph import graph_from_model, grounded_model
from .ppo_compiled import PPOConfig
from .schema import atomic_write_bytes, atomic_write_json, stable_hash

VERSION = "multibody_zoo_v1"
PLAN_KIND = "multibody_zoo_plan"
FAMILIES = ("ant", "walker", "halfcheetah", "hopper")
DIMS = {**E.EXPECTED_DIMS, "hopper": (11, 3)}
SHAPE_FIELDS = {"ant": "shin_len", "walker": "leg_len", "halfcheetah": "hind_scale", "hopper": "shaft_len"}

PILOT = {"name": "pilot_v1", "families": ("ant", "walker", "halfcheetah"), "train_shapes": (0.80, 1.00, 1.20), "dev_shapes": (0.90,),
         "regimes": ("nominal", "ice", "grip", "uphill", "backward", "economical"), "seeds": (0, 1)}
CATALOGS = {"pilot_v1": PILOT}
ROLES = ("train_shape", "dev_shape")
ACTOR_FILES = ("actor_folded.npz", "actor_raw.npz", "state_probe_bank.npz")

# Hopper is no body of general_zoo_v1. Same timestep and root as Walker, hence Walker's push length and PPO settings; the work weight follows
# v1's rule (a penalty of about 2 under sigma = 0.5 random actions, where W+ / (M g h0) per t0 is HOPPER_WORK).
HOPPER_WORK = 2.0
PUSH_SUBSTEPS = {**E.PUSH_SUBSTEPS, "hopper": E.PUSH_SUBSTEPS["walker"]}
ECONOMY_WEIGHT = {**E.ECONOMY_WEIGHT, "hopper": round(2.0 / HOPPER_WORK, 2)}


class MultiBodyError(T.ZooError):
    """Fail-closed refusal."""


# ====================================================================== bodies

@dataclass(frozen=True)
class BodySpec:
    """A body of one of ``FAMILIES``. Hashable and picklable: it is the key of every body lookup, and prints as its ``body_id``."""

    family: str
    overrides: tuple[tuple[str, float | int | str], ...] = ()
    label: str = ""

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise MultiBodyError(f"family {self.family!r} not in {FAMILIES}")
        object.__setattr__(self, "overrides", tuple(sorted((k, v) for k, v in dict(self.overrides).items())))
        if not self.overrides:
            object.__setattr__(self, "label", "s100")
        have = {f.name: f.default for f in fields(_ALL_FAMILIES[self.family].params_cls)}
        for k, v in self.overrides:
            number = isinstance(v, (int, float)) and not isinstance(v, bool)
            if k not in have:
                raise MultiBodyError(f"{self.family} has no parameter {k!r}; it has {sorted(have)}")
            if isinstance(have[k], str) == number or (number and not math.isfinite(v)):
                raise MultiBodyError(f"{self.family}: bad value {v!r} for {k}")

    @property
    def body_id(self) -> str:
        return f"{self.family}__{self.label or 'b' + stable_hash(self.overrides)[:10]}"

    def __str__(self) -> str:
        return self.body_id

    def to_json(self) -> dict:
        return {"family": self.family, "overrides": dict(self.overrides), "label": self.label}

    @staticmethod
    def from_json(d: dict) -> "BodySpec":
        return BodySpec(d["family"], tuple(d["overrides"].items()), d["label"])


def shape_spec(family: str, multiplier: float) -> BodySpec:
    """The family's nominal body with its shape field multiplied; ``<family>__s090`` for 0.90."""
    if family not in FAMILIES:
        raise MultiBodyError(f"family {family!r} not in {FAMILIES}")
    percent = round(100 * multiplier)
    if abs(100 * multiplier - percent) > 1e-9 or not 10 <= percent <= 999:
        raise MultiBodyError(f"shape multiplier {multiplier} is not a whole percentage")
    name = SHAPE_FIELDS[family]
    value = getattr(_ALL_FAMILIES[family].params_cls(), name) * (percent / 100)
    return BodySpec(family, () if percent == 100 else ((name, value),), f"s{percent:03d}")


def _explicit_torso_mass(xml: str, m: mujoco.MjModel) -> str | None:
    """Regimes scale the torso through its geoms' ``mass``. A torso with one geom of given density (Hopper) gets that geom's mass written out; the
    compiled body is the same. None: nothing to do."""
    root = ET.fromstring(xml)
    geoms = root.find("worldbody/body").findall("geom")
    if all(g.get("mass") is not None for g in geoms):
        return None
    if len(geoms) != 1:
        raise MultiBodyError("a torso of several geoms needs explicit masses")
    geoms[0].set("mass", repr(float(m.body_mass[1])))
    return ET.tostring(root, encoding="unicode")


def build_body(family: str | BodySpec, overrides=()) -> SimpleNamespace:
    """``general_zoo_env.nominal_body`` for any family of ``FAMILIES`` and any overrides of its ``params_cls``: a ``BodySpec``, or a family and a
    dict. The same fields, plus ``spec``, ``body_id`` and ``v1_graph_sha256``. Cached, treat as read-only."""
    return _build(family if isinstance(family, BodySpec) else BodySpec(family, overrides))


@functools.lru_cache(maxsize=None)
def _build(spec: BodySpec) -> SimpleNamespace:
    fam = _ALL_FAMILIES[spec.family]
    params = fam.params_cls(**dict(spec.overrides))
    xml, m, home = grounded_model(lambda z: fam.xml_fn(params, z), fam.home_fn)
    explicit = _explicit_torso_mass(xml, m)
    if explicit:
        old, xml, m = m, explicit, mujoco.MjModel.from_xml_string(explicit)
        if not (np.allclose(m.body_mass, old.body_mass, rtol=1e-12) and np.allclose(m.body_inertia, old.body_inertia, rtol=1e-12)):
            raise MultiBodyError(f"{spec}: writing the torso mass out changed the body")
    d = mujoco.MjData(m)
    d.qpos[:] = home
    mujoco.mj_forward(m, d)
    torso, h0 = 1, float(d.xpos[1, 2])
    name = lambda kind, i: mujoco.mj_id2name(m, kind, i)  # noqa: E731
    floor, feet = E.contact_geoms(m)
    joints = m.actuator_trnid[:, 0].astype(int)
    public = {"body": params.to_dict(), "nominal_height": h0}
    graph_of = lambda p: graph_from_model(m, spec.family, params.action_repeat, (), params=p)  # noqa: E731
    graph = graph_of({**public, "home_qpos": [float(x) for x in home]})
    if (graph.obs_dim, graph.act_dim) != DIMS[spec.family] or any(p.is_global or p.target_kind == "task" for p in graph.obs_ports):
        raise MultiBodyError(f"{spec}: unexpected ports {graph.obs_dim}/{graph.act_dim}")
    if not feet or d.ncon and (d.contact.dist < 0).any():
        raise MultiBodyError(f"{spec}: no foot, or the home pose penetrates the floor")
    kin = RootKinematics(graph, torso, m.nv)
    off, feet = {"qpos": 0, "qvel": m.nq}, np.array(feet)
    x_q, z_q = (kin.qa, kin.qa + 2) if kin.mode == "free" else (kin.x_q, kin.z_q)
    return SimpleNamespace(
        spec=spec, body_id=spec.body_id, family=spec.family, fam=fam, params=params, xml=xml, model=m, home=np.asarray(home, np.float64), torso=torso,
        h0=h0, v0=math.sqrt(E.G0 * h0), t0=math.sqrt(h0 / E.G0), torso_mass=float(m.body_mass[torso]), total_mass=float(m.body_mass.sum()),
        graph=graph, v1_graph_sha256=E.public_graph_sha256(graph_of(public)), kin=kin, x_q=x_q, z_q=z_q, z_offset=h0 - float(home[z_q]),
        floor_names=[name(mujoco.mjtObj.mjOBJ_GEOM, g) for g in floor], foot_names=[name(mujoco.mjtObj.mjOBJ_GEOM, g) for g in feet],
        foot_geoms=feet, foot_bodies=m.geom_bodyid[feet].astype(int), act_joints=joints,
        act_joint_names=[name(mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints], act_dofs=m.jnt_dofadr[joints].astype(int),
        sub_dt=float(m.opt.timestep), action_repeat=int(params.action_repeat), dt=float(m.opt.timestep) * int(params.action_repeat),
        obs_index=np.array([off[p.address[0]] + p.address[1] for p in graph.obs_ports]), ctrl_index=np.array([p.address[1] for p in graph.act_ports]))


def check_bodies(specs) -> dict[str, dict]:
    """{body_id: what a decoder needs to know}. Refuses duplicate bodies, ports that a graph decoder cannot tell apart, and bodies that need more
    message-passing rounds than a decoder has (``wall2_rl_3body.NUM_MP_STEPS``). Run on every body of a plan before anything is trained."""
    out, seen = {}, {}
    for spec in specs:
        g = build_body(spec).graph
        rounds, sha = W.depth_report(g)["actuator_to_branch_origin"], E.public_graph_sha256(g)
        if rounds > W.NUM_MP_STEPS:
            raise MultiBodyError(f"{spec}: needs {rounds} message-passing rounds, decoders have {W.NUM_MP_STEPS}")
        if any(len(set(v)) != len(v) for v in W._structural_ids(g, rounds).values()):
            raise MultiBodyError(f"{spec}: two ports of the graph are indistinguishable to the decoder")
        if spec.body_id in out or sha in seen:
            raise MultiBodyError(f"{spec}: the same body or name as {seen.get(sha, spec.body_id)}")
        out[spec.body_id] = {"min_rounds": rounds, "public_graph_sha256": sha}
        seen[sha] = spec.body_id
    return out


# ====================================================================== environments

class _ByFamily(dict):
    """A per-family constant that is looked up with a ``BodySpec``."""

    def __missing__(self, key):
        return self[key.family]


def _private_environment_module():
    name = __package__ + "._multibody_zoo_env"
    spec = importlib.util.spec_from_file_location(name, E.__file__)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                                                      # dataclasses look their module up here
    spec.loader.exec_module(mod)
    mod.RegimeSpec, mod.REGIMES = E.RegimeSpec, E.REGIMES                        # one regime type and one catalog for both instances
    mod.nominal_body, mod.PUSH_SUBSTEPS, mod.ECONOMY_WEIGHT = build_body, _ByFamily(PUSH_SUBSTEPS), _ByFamily(ECONOMY_WEIGHT)
    return mod


GE = _private_environment_module()
NativeEnv = GE.GeneralRegimeNativeEnv                                            # NativeEnv(BodySpec, regime, push_mass)
horizon_steps = GE.horizon_steps
BODY_SCALARS = ("h0", "v0", "t0", "z_offset", "torso_mass", "total_mass")


class MJXEnv(GE.GeneralRegimeMJXEnv):
    """The MJX environment of a ``BodySpec``. Its ``regime_tree`` also holds what depends on the shape, so ``bind`` switches regime AND shape within
    a family: one compilation per family."""

    def __init__(self, body: BodySpec, regime, push_mass: str = "total", reset_noise: float = E.RESET_NOISE):
        super().__init__(body, regime, push_mass, reset_noise)
        if self.mj_model.nhfield:
            raise MultiBodyError("height fields are not supported")
        # a static numpy field that differs between shapes and is read for height-field contacts only
        self.mx = self.mx.replace(_impl=self.mx._impl.replace(geom_rbound_hfield=np.zeros_like(self.mx._impl.geom_rbound_hfield)))
        self._push_unit = GE.push_impulse_unit(body, push_mass)

    def regime_tree(self) -> dict:
        b = self.body
        f32 = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
        return {**super().regime_tree(), "shape": {"home": f32(b.home), "push": f32(self._push_unit),
                                                   **{k: f32(getattr(b, k)) for k in BODY_SCALARS}}}

    def bind(self, tree: dict) -> "MJXEnv":
        if jax.tree.structure(tree["mx"]) != jax.tree.structure(self.mx):
            raise MultiBodyError(f"{self.family}: another model structure; only shapes of one family share an environment")
        view, shape = super().bind(tree), tree["shape"]
        view.body = SimpleNamespace(**{**vars(self.body), "home": shape["home"], **{k: shape[k] for k in BODY_SCALARS}})
        view._push_scale = shape["push"] / self._push_unit                         # fresh_start draws pushes in units of THIS body
        return view

    def fresh_start(self, key):
        q, v, sched = super().fresh_start(key)
        return q, v, dict(sched, force=sched["force"] * getattr(self, "_push_scale", 1.0))


def ppo_config(body: BodySpec, timesteps: int | None = None, smoke: bool = False) -> PPOConfig:
    """general_zoo_v1's settings of the family; Hopper takes Walker's."""
    cfg = T.ppo_config("walker" if body.family == "hopper" else body.family, timesteps, smoke)
    return cfg if smoke else replace(cfg, episode_length=horizon_steps(body))


# ====================================================================== plan

def catalog_bodies(cat: dict) -> dict[str, tuple[BodySpec, str, float]]:
    """{body_id: (spec, role, shape multiplier)}."""
    out = {}
    for f in cat["families"]:
        for role, key in zip(ROLES, ("train_shapes", "dev_shapes")):
            out |= {(s := shape_spec(f, x)).body_id: (s, role, x) for x in cat[key]}
    return out


def actor_row(spec: BodySpec, role: str, shape: float, regime: str, seed: int) -> dict:
    if E.get_regime(regime).split != "train":
        raise MultiBodyError(f"{regime}: only training regimes of general_zoo_v1")
    key = spec.family if not spec.overrides and spec.family in E.BODIES else spec.body_id          # the unmodified body repeats v1's runs
    return {"actor_id": f"{spec.body_id}__{regime}__s{seed}", "body_id": spec.body_id, "family": spec.family, "shape": shape, "regime": regime,
            "seed": int(seed), "role": role, "ppo_seed": E.seed_from("ppo", key, regime, seed)}


def build_plan(catalog: str = "pilot_v1", timesteps: dict[str, int] | None = None, push_mass: str = "total", reuse_v1_root: Path | None = None,
               log=print) -> dict:
    if catalog not in CATALOGS:
        raise MultiBodyError(f"catalog {catalog!r} not in {tuple(CATALOGS)}")
    cat, bodies = CATALOGS[catalog], catalog_bodies(CATALOGS[catalog])
    E.push_impulse_unit("ant", push_mass)                                        # validates push_mass
    unknown = sorted(set(timesteps or {}) - set(cat["families"]))
    if unknown:
        raise MultiBodyError(f"timesteps for unknown families {unknown}")
    ports = check_bodies(s for s, _, _ in bodies.values())
    rows = [actor_row(s, role, x, r, k) for s, role, x in bodies.values() for r in cat["regimes"] for k in cat["seeds"]]
    random.Random(f"{T.ORDER_SEED}/{catalog}").shuffle(rows)
    ppo = {i: asdict(ppo_config(s, (timesteps or {}).get(s.family))) for i, (s, _, _) in bodies.items()}
    plan = {"kind": PLAN_KIND, "version": VERSION, "catalog": catalog, "catalog_spec": json.loads(json.dumps(cat)), "push_mass": push_mass,
            "regime_catalog_sha256": E.catalog_sha256(), "ppo": ppo, "config_sha256": {i: T._config_sha(c, push_mass) for i, c in ppo.items()},
            "bodies": {i: {**s.to_json(), "role": role, "shape": x, "h0": build_body(s).h0, **ports[i]} for i, (s, role, x) in bodies.items()},
            "rows": [dict(r, index=k, reuse_from=None) for k, r in enumerate(rows)]}
    for row in plan["rows"] if reuse_v1_root is not None else ():
        found, why = find_v1_actor(reuse_v1_root, plan, row)
        row["reuse_from"] = found and str(found)
        if not found and why:
            log(f"{row['actor_id']}: not reused, {why}")
    plan["plan_sha256"] = stable_hash(plan)
    return plan


def write_plan(root: Path, plan: dict) -> Path:
    """Write ``plan.json`` (immutable) and link the reused v1 actors."""
    path = Path(root) / "plan.json"
    if path.exists():
        raise MultiBodyError(f"{path} exists; a plan is immutable (use a new root)")
    atomic_write_json(path, plan)
    for row in plan["rows"]:
        if row["reuse_from"] and not link_v1_actor(root, plan, row, Path(row["reuse_from"]).parents[1]):
            raise MultiBodyError(f"{row['actor_id']}: {row['reuse_from']} changed while the plan was written")
    return path


def load_plan(root: Path) -> dict:
    path = Path(root) / "plan.json"
    if not path.exists():
        raise MultiBodyError(f"{path} is missing (run `plan` first)")
    plan = json.loads(path.read_text())
    if plan.get("kind") != PLAN_KIND or stable_hash({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]:
        raise MultiBodyError(f"{path} was edited or is not a {PLAN_KIND}")
    if plan["regime_catalog_sha256"] != E.catalog_sha256() or any(E.public_graph_sha256(build_body(plan_body(plan, i)).graph) != b["public_graph_sha256"]
                                                                  for i, b in plan["bodies"].items()):
        raise MultiBodyError(f"{path} was written by another version of the regimes or bodies")
    return plan


def plan_body(plan: dict, body_id: str) -> BodySpec:
    return BodySpec.from_json(plan["bodies"][body_id])


def shard_rows(plan: dict, task_index: int, num_tasks: int) -> list[dict]:
    """Rows of one task, grouped by family (one compilation each). Reused rows are dealt out separately: they cost nothing while their links exist."""
    if not 0 <= task_index < num_tasks:
        raise MultiBodyError(f"task index {task_index} outside 0..{num_tasks - 1}")
    new, old = ([r for r in plan["rows"] if bool(r["reuse_from"]) == reused] for reused in (False, True))
    return sorted(new[task_index::num_tasks] + old[task_index::num_tasks], key=lambda r: (FAMILIES.index(r["family"]), r["index"]))


# ====================================================================== actors

def actor_path(root: Path, row: dict) -> Path:
    return Path(root) / "actors" / row["actor_id"]


_IDENTITY = ("actor_id", "body_id", "family", "shape", "regime", "seed", "role", "ppo_seed")


def verify_actor(path: Path, row: dict, plan: dict, allow_smoke: bool = False) -> dict:
    """Metadata of a complete actor that is the plan's ``row`` and whose files match their hashes."""
    path = Path(path)
    if not (path / "metadata.json").exists():
        raise MultiBodyError(f"{path}: no complete actor")
    meta = json.loads((path / "metadata.json").read_text())
    if any(meta[k] != row[k] for k in _IDENTITY) or meta["push_mass"] != plan["push_mass"] or \
            (meta["smoke"] and not allow_smoke) or (not meta["smoke"] and meta["config_sha256"] != plan["config_sha256"][row["body_id"]]):
        raise MultiBodyError(f"{path}: not an actor of this plan")
    if meta["public_graph_sha256"] != plan["bodies"][row["body_id"]]["public_graph_sha256"]:
        raise MultiBodyError(f"{path}: trained on another public graph of {row['body_id']}")
    for n, sha in meta["files"].items():
        if T._sha(path / n) != sha:
            raise MultiBodyError(f"{path / n} does not match its recorded hash")
    return meta


def load_actor(root: Path, row: dict, plan: dict) -> tuple[dict, dict]:
    """(raw weight arrays float64, metadata) of a verified actor; the raw and the folded file must be the same actor."""
    path = actor_path(root, row)
    meta = verify_actor(path, row, plan)
    raw, folded = ({k: np.asarray(v, np.float64) for k, v in T.load_encoder_actor(path, w).items()} for w in ("raw", "folded"))
    o, a = DIMS[row["family"]]
    if raw["W1"].shape[1] != o or raw["W3"].shape[0] != a or not all(np.isfinite(v).all() for v in (*raw.values(), *folded.values())) or (raw["sigma"] <= 0).any():
        raise MultiBodyError(f"{path}: weights do not fit {row['family']}, or are not finite")
    if not np.allclose(folded["W1"] * raw["sigma"], raw["W1"], rtol=1e-9, atol=1e-9):
        raise MultiBodyError(f"{path}: raw and folded weights are different actors")
    return raw, meta


def _write_directory(out: Path, fill) -> None:
    """Fill a temporary directory, then rename it: a directory under ``actors/`` is complete."""
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    fill(tmp)
    os.replace(tmp, out)


def find_v1_actor(v1_root: Path, plan: dict, row: dict) -> tuple[Path | None, str]:
    """(directory, "") of the general_zoo_v1 actor that is exactly this row's training run, or (None, reason); reason "" for a modified body."""
    body, r = build_body(plan_body(plan, row["body_id"])), row["regime"]
    if body.spec.overrides or body.family not in E.BODIES:
        return None, ""
    v1 = T.load_plan(v1_root)
    entry = next((x for x in v1["rows"] if (x["family"], x["regime"], x["seed"]) == (body.family, r, row["seed"])), None)
    if entry is None:
        return None, "the v1 plan has no such actor"
    path = Path(entry.get("reuse_from") or Path(v1_root) / "actors" / entry["actor_id"]).resolve()
    if not (path / "metadata.json").exists():
        return None, "the v1 actor is missing"
    meta = T.verify_actor(path)                                                  # file hashes; an altered actor is an error, not a mismatch
    want = {"smoke": False, "actor_id": entry["actor_id"], "public_graph_sha256": body.v1_graph_sha256, "ppo": plan["ppo"][row["body_id"]],
            "push_mass": plan["push_mass"], "config_sha256": plan["config_sha256"][row["body_id"]], "regime_spec": asdict(E.REGIMES[r]),
            "seed": row["seed"], "ppo_seed": row["ppo_seed"], "qualified": True}
    differs = [k for k, v in want.items() if meta.get(k) != v]
    return (None, "different " + ", ".join(differs)) if differs else (path, "")


def link_v1_actor(root: Path, plan: dict, row: dict, v1_root: Path) -> bool:
    """Make ``row``'s actor directory from the matching v1 actor: symlinks to its arrays and metadata of this plan. False when there is no match."""
    out = actor_path(root, row)
    if out.exists():
        return True
    src, _ = find_v1_actor(v1_root, plan, row)
    if src is None:
        return False
    meta = json.loads((src / "metadata.json").read_text())

    def fill(tmp):
        for n in ACTOR_FILES:
            (tmp / n).symlink_to(src / n)
        atomic_write_json(tmp / "metadata.json", {**meta, **{k: row[k] for k in _IDENTITY}, "version": VERSION, "zoo_plan_sha256": plan["plan_sha256"],
                                                  "public_graph_sha256": plan["bodies"][row["body_id"]]["public_graph_sha256"],
                                                  "reused_from": {"path": str(src), "actor_id": meta["actor_id"], "version": meta["version"],
                                                                  "public_graph_sha256": meta["public_graph_sha256"], "metadata_sha256": T._sha(src / "metadata.json")}})

    _write_directory(out, fill)
    return True


def export_actor(out: Path, params, env, row: dict, meta: dict, horizon: int | None = None, episodes: int = T.EVAL_EPISODES) -> dict:
    """``general_zoo_train.export_actor`` for a ``BodySpec``: fold, check parity (<= 1e-6, float64), evaluate at home, write atomically."""
    if env.family.body_id != row["body_id"]:
        raise MultiBodyError(f"{row['actor_id']}: the environment is {env.family}")
    held = T.rollout_states(env, T.NumpyActor(T.actor_arrays(params, env.graph)[0]), T.PROBE_STATES, "export_parity", horizon)["obs"]
    wide = held.mean(0) + (10.0 * held.std(0) + 1.0) * np.random.default_rng(0).normal(size=held.shape)
    folded, raw, parity = T.fold_actor(params, env.graph, np.concatenate([held, wide]))
    actor = T.NumpyActor(folded)
    bank = T.rollout_states(env, actor, T.PROBE_STATES, f"{T.PROBE_TAG}/{row['actor_id']}", horizon)
    home = T.home_evaluation(env, actor, episodes, horizon)
    rec = dict(meta, **{k: row[k] for k in _IDENTITY}, version=VERSION, encoder_facing=False, body=env.family.to_json(), regime_spec=asdict(env.regime),
               push_mass=env.push_mass, public_graph_sha256=E.public_graph_sha256(env.graph), parity=parity, home=home, qualified=T.is_competent(home)["ok"],
               compiled_physics=dict(GE.verify_compiled_physics(env.mj_model, env.family, env.regime), family=row["family"]), reused_from=None)

    def fill(tmp):
        for n, arrays in zip(ACTOR_FILES, (folded, raw, dict(bank, tag=np.array(T.PROBE_TAG)))):
            atomic_write_bytes(tmp / n, T._npz_bytes(arrays))
        rec["files"] = {n: T._sha(tmp / n) for n in ACTOR_FILES}
        atomic_write_json(tmp / "metadata.json", rec)

    _write_directory(Path(out), fill)
    return rec


# ====================================================================== training

def train_shard(root: Path, task_index: int, num_tasks: int, smoke: bool = False, reuse_v1_root: Path | None = None, log=print) -> list[dict]:
    """Train the missing actors of one shard; complete ones are verified and skipped, an interrupted one starts over. ``smoke``: a tiny budget,
    written to ``<root>/smoke`` only. ``reuse_v1_root``: link matching v1 actors instead of training them, also where the plan did not."""
    root, plan = Path(root), load_plan(root)
    if str(jax.config.jax_default_matmul_precision) != "highest" and not smoke:
        raise MultiBodyError("set JAX_DEFAULT_MATMUL_PRECISION=highest before importing jax")
    out_root, ppos, done = root / "smoke" if smoke else root, {}, []
    for row in shard_rows(plan, task_index, num_tasks):
        out, spec, t0 = actor_path(out_root, row), plan_body(plan, row["body_id"]), time.time()
        if out.exists():
            verify_actor(out, row, plan, allow_smoke=smoke)
            log(f"{row['actor_id']}: complete, skipped")
            continue
        v1_root = reuse_v1_root or (Path(row["reuse_from"]).parents[1] if row["reuse_from"] else None)
        if v1_root is not None and Path(v1_root).exists() and not smoke and link_v1_actor(root, plan, row, v1_root):
            log(f"{row['actor_id']}: linked to the matching general_zoo_v1 actor")
            continue
        cfg = ppo_config(spec, smoke=True) if smoke else PPOConfig(**plan["ppo"][row["body_id"]])
        env, native = MJXEnv(spec, row["regime"], plan["push_mass"]), NativeEnv(spec, row["regime"], plan["push_mass"])
        if (spec.family, cfg) not in ppos:
            ppos[spec.family, cfg] = T.GeneralPPO(env, cfg)
        ppo, curve = ppos[spec.family, cfg], []

        def on_epoch(e, steps, params, metrics):
            ev = E.evaluate_native(native, T.NumpyActor(T.actor_arrays(params, native.graph)[0]), 4, "progress")  # noqa: B023
            curve.append({"epoch": e, "env_steps": steps, "wall_s": round(time.time() - t0, 1),  # noqa: B023
                          **{k: ev[k] for k in ("score", "commanded_distance", "median_survival_frac")}})
            log(f"{row['actor_id']} {json.dumps(curve[-1])}")  # noqa: B023

        params, steps = ppo.train(env.regime_tree(), row["ppo_seed"], on_epoch)
        meta = {"smoke": smoke, "zoo_plan_sha256": plan["plan_sha256"], "ppo": asdict(cfg), "env_steps": steps,
                "config_sha256": T._config_sha(asdict(cfg), plan["push_mass"]), "training_curve": curve, "wall_s": time.time() - t0, "git_rev": T._git_rev(),
                "device": str(jax.devices()[0]), "jax_default_matmul_precision": str(jax.config.jax_default_matmul_precision)}
        if out.exists():
            log(f"{row['actor_id']}: another task finished it first, kept")
            continue
        rec = export_actor(out, params, native, row, meta)
        log(f"{row['actor_id']}: exported, qualified={rec['qualified']}, {rec['wall_s']:.0f} s, parity={rec['parity']['max_abs_folded']:.1e}, "
            f"compiled={ppo.compiled_counts()}")
        done.append(rec)
    return done


def status(root: Path) -> dict:
    plan, rows = load_plan(root), []
    for r in sorted(plan["rows"], key=lambda r: r["index"]):
        path = actor_path(root, r) / "metadata.json"
        meta = json.loads(path.read_text()) if path.exists() else None
        rows.append({"index": r["index"], "actor_id": r["actor_id"], "role": r["role"], "reused": bool(meta and meta.get("reused_from")),
                     "state": "missing" if meta is None else "qualified" if meta["qualified"] else "not_qualified"})
    return {"catalog": plan["catalog"], "total": len(rows), **{s: sum(x["state"] == s for x in rows) for s in ("qualified", "not_qualified", "missing")},
            "reused": sum(x["reused"] for x in rows), "rows": rows}
