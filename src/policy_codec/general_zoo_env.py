"""general_zoo_v1 environments: stationary physics / reward regimes on three nominal bodies, no clock and no cues.

One specialist = one (body, regime, seed). The actor sees only the physical ports of the body (joint positions and
velocities, root height / orientation / velocities): no time, no program, no regime label, no horizontal position.
What differs between regimes is the private physics (patched into the XML that BOTH MJX and native MuJoCo compile)
and the private stationary reward. Neither ever reaches the public graph ``G``, which is built once per body from the
nominal XML.

Units and references (nominal body, home pose)
----------------------------------------------
``h0`` torso height, ``v0 = sqrt(g h0)``, ``t0 = sqrt(h0 / g)``, ``M`` nominal TORSO mass (the reference of the push
impulse and of the work normalization; ``push_mass="total"`` uses the whole-body mass for the push instead).

Reward of one control step (0 on the terminating step; every term is a function of the step, never of time)
    1 + w_progress * dir * (dx / h0) * (t0 / dt)  -  w_ctrl * mean(a^2)  -  w_work * (W+ / (M g h0)) * (t0 / dt)
      - w_crouch * tanh(relu(z/h0 - 0.85) / 0.1)  -  w_high * tanh(relu(1.05 - z/h0) / 0.1)
      + w_bound * landing_bonus * (t0 / dt)
``W+`` is the positive actuator work summed over physics substeps. The posture penalties are bounded below the alive
reward so that ending the episode is never the best response. ``landing_bonus`` (bounding only) is paid once at the
first foot contact after a flight of 0.05..0.8 s: the forward distance covered since the last stance, in h0, clipped to
[0, 1.5].

Pushes are an episode-private schedule of (onset substep, force) drawn at every reset, auto-resets included. The force
acts on the torso's centre of mass along world x for a fixed number of substeps and is then cleared.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from brax.envs.base import Env, State, Wrapper
from brax.envs.wrappers import training as brax_training
from mujoco import mjx

from .envs.locomotion import FAMILIES as _FAMILY_SPECS
from .envs.locomotion import RootKinematics
from .envs.xml_graph import graph_from_model, grounded_model
from .schema import MorphologyGraph, stable_hash

VERSION = "general_zoo_v1"
BODIES = ("ant", "walker", "halfcheetah")
EXPECTED_DIMS = {"ant": (27, 8), "walker": (17, 6), "halfcheetah": (17, 6)}
G0 = 9.81
NOMINAL_MU = 0.9
HORIZON_S = 8.0
RESET_NOISE = 0.1

PUSH_RANGE = (0.25, 0.50)                 # J / M in units of v0
PUSH_INTERVAL_S = (0.8, 1.8)              # onset to onset (and reset to first onset)
PUSH_SUBSTEPS = {"ant": 3, "walker": 10, "halfcheetah": 3}      # 0.03 s, 0.02 s, 0.03 s
PUSH_MASSES = ("torso", "total")
N_PUSH_EVENTS = int(math.ceil(HORIZON_S / PUSH_INTERVAL_S[0])) + 1

CROUCH_MAX, HIGH_MIN, POSTURE_SCALE = 0.85, 1.05, 0.10
FLIGHT_S, FLIGHT_MAX_H0 = (0.05, 0.80), 1.5
# W+ / (M g h0) per t0 under sigma = 0.5 random actions is 132 / 8.1 / 3.6 (Ant's unit joint armatures dominate its
# work), so one common weight would switch the term off on one body or make it the whole reward on another. These put
# that vigorous-action level at a penalty of about 2 on every body (nominal progress pays 3 per v0).
ECONOMY_WEIGHT = {"ant": 0.015, "walker": 0.25, "halfcheetah": 0.5}

REWARD_KINDS = ("forward", "backward", "crouch", "high_posture", "economical", "sprint", "bounding")
METRIC_KEYS = ("dx", "vx", "height", "work", "slip", "contact", "impulse", "landing")


class PhysicsMismatchError(ValueError):
    """The compiled model is not the regime it claims to be."""


# ---------------------------------------------------------------- regime catalog

@dataclass(frozen=True)
class RegimeSpec:
    name: str
    split: str                            # "train" | "dev" | "sealed"
    mu: float = NOMINAL_MU                # sliding friction of the floor AND of every contacting foot
    incline_deg: float = 0.0              # > 0: uphill for +x travel
    gravity_scale: float = 1.0
    torso_mass_scale: float = 1.0         # multiplies the nominal torso mass ...
    added_mass_frac: float = 0.0          # ... then this fraction of the nominal TOTAL mass is added to the torso
    damping_scale: float = 1.0            # actuated joints only
    gear_scale: float = 1.0
    pushes: bool = False
    reward: str = "forward"

    def __post_init__(self):
        if self.split not in ("train", "dev", "sealed") or self.reward not in REWARD_KINDS:
            raise ValueError(f"bad regime {self}")

    @property
    def direction(self) -> float:
        return -1.0 if self.reward == "backward" else 1.0

    @property
    def gravity(self) -> tuple[float, float, float]:
        a, g = math.radians(self.incline_deg), G0 * self.gravity_scale
        return (-g * math.sin(a) + 0.0, 0.0, -g * math.cos(a))


_R = RegimeSpec
REGIME_LIST = (
    _R("nominal", "train"),
    _R("ice", "train", mu=0.15),
    _R("grip", "train", mu=1.60),
    _R("pushes", "train", pushes=True),
    _R("uphill", "train", incline_deg=8.0),
    _R("downhill", "train", incline_deg=-8.0),
    _R("payload", "train", added_mass_frac=0.40),
    _R("heavy_gravity", "train", gravity_scale=1.25),
    _R("high_damping", "train", damping_scale=3.0),
    _R("weak_motors", "train", gear_scale=0.60),
    _R("backward", "train", reward="backward"),
    _R("crouch", "train", reward="crouch"),
    _R("high_posture", "train", reward="high_posture"),
    _R("economical", "train", reward="economical"),
    _R("sprint", "train", reward="sprint"),
    _R("mid_friction", "dev", mu=0.45),
    _R("weak_downhill", "dev", gear_scale=0.60, incline_deg=-8.0),
    _R("backward_payload", "dev", reward="backward", added_mass_frac=0.40),
    _R("ice_uphill", "sealed", mu=0.15, incline_deg=8.0),
    _R("payload_pushes", "sealed", added_mass_frac=0.40, pushes=True),
    _R("crouch_ice", "sealed", reward="crouch", mu=0.15),
    _R("incline_5deg", "sealed", incline_deg=5.0),
    _R("light_torso", "sealed", torso_mass_scale=0.75),
    _R("bounding", "sealed", reward="bounding"),
)
REGIMES = {r.name: r for r in REGIME_LIST}
SPLITS = {s: tuple(r.name for r in REGIME_LIST if r.split == s) for s in ("train", "dev", "sealed")}


def catalog_sha256() -> str:
    return stable_hash([asdict(r) for r in REGIME_LIST])


CATALOG_SHA256 = "5389f3af84ceccea526e3cbd4237b17bca5216460275e415f170f68542c9b7fa"     # frozen: a test fails on any edit


def get_regime(regime: "str | RegimeSpec") -> RegimeSpec:
    return regime if isinstance(regime, RegimeSpec) else REGIMES[regime]


def reward_coefficients(family: str, regime: "str | RegimeSpec") -> dict[str, float]:
    r = get_regime(regime)
    c = {"dir": r.direction, "progress": 3.0, "ctrl": 0.1, "work": 0.0, "crouch": 0.0, "high": 0.0, "bound": 0.0,
         "push": float(r.pushes)}
    c.update({"crouch": {"crouch": 0.9}, "high_posture": {"high": 0.9},
              "economical": {"work": ECONOMY_WEIGHT[family]}, "sprint": {"progress": 6.0, "ctrl": 0.02},
              "bounding": {"progress": 1.5, "bound": 3.0}}.get(r.reward, {}))
    return c


# ---------------------------------------------------------------- nominal body and public graph

def contact_geoms(m: mujoco.MjModel) -> tuple[list[int], list[int]]:
    """(world geoms, robot geoms) that can collide with each other."""
    hit = lambda a, b: bool((m.geom_contype[a] & m.geom_conaffinity[b])  # noqa: E731
                            | (m.geom_contype[b] & m.geom_conaffinity[a]))
    world = [g for g in range(m.ngeom) if m.geom_bodyid[g] == 0]
    robot = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0]
    return ([w for w in world if any(hit(w, r) for r in robot)], [r for r in robot if any(hit(r, w) for w in world)])


@functools.lru_cache(maxsize=None)
def nominal_body(family: str) -> SimpleNamespace:
    """Everything derived from the nominal (default-parameter) XML of a body. Treat as read-only."""
    if family not in BODIES:
        raise ValueError(f"family {family!r} not in {BODIES}")
    fam = _FAMILY_SPECS[family]
    params = fam.params_cls()
    xml, m, home = grounded_model(lambda z: fam.xml_fn(params, z), fam.home_fn)
    d = mujoco.MjData(m)
    d.qpos[:] = home
    mujoco.mj_forward(m, d)
    torso, h0 = 1, float(d.xpos[1, 2])
    geom_name = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)  # noqa: E731
    floor, feet = contact_geoms(m)
    joints = m.actuator_trnid[:, 0].astype(int)
    graph = graph_from_model(m, family, params.action_repeat, (),
                             params={"body": params.to_dict(), "nominal_height": h0})
    if (graph.obs_dim, graph.act_dim) != EXPECTED_DIMS[family] or any(p.is_global or p.target_kind == "task"
                                                                      for p in graph.obs_ports):
        raise ValueError(f"{family}: unexpected ports {graph.obs_dim}/{graph.act_dim}")
    kin = RootKinematics(graph, torso, m.nv)
    off = {"qpos": 0, "qvel": m.nq}
    x_q, z_q = (kin.qa, kin.qa + 2) if kin.mode == "free" else (kin.x_q, kin.z_q)
    feet = np.array(feet)
    return SimpleNamespace(
        family=family, fam=fam, params=params, xml=xml, model=m, home=np.asarray(home, np.float64), torso=torso,
        h0=h0, v0=math.sqrt(G0 * h0), t0=math.sqrt(h0 / G0), torso_mass=float(m.body_mass[torso]),
        total_mass=float(m.body_mass.sum()), graph=graph, kin=kin, x_q=x_q, z_q=z_q,
        z_offset=h0 - float(home[z_q]), floor_names=[geom_name(g) for g in floor],
        foot_names=[geom_name(g) for g in feet], foot_geoms=feet, foot_bodies=m.geom_bodyid[feet].astype(int),
        act_joints=joints, act_joint_names=[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints],
        act_dofs=m.jnt_dofadr[joints].astype(int), sub_dt=float(m.opt.timestep),
        action_repeat=int(params.action_repeat), dt=float(m.opt.timestep) * int(params.action_repeat),
        obs_index=np.array([off[p.address[0]] + p.address[1] for p in graph.obs_ports]),
        ctrl_index=np.array([p.address[1] for p in graph.act_ports]))


def build_public_graph(family: str) -> MorphologyGraph:
    """``G`` of a body: nominal XML only. Takes no regime on purpose."""
    return MorphologyGraph.from_json(copy.deepcopy(nominal_body(family).graph.to_json()))


def public_graph_sha256(graph: "MorphologyGraph | str") -> str:
    """SHA-256 of the full serialized graph (branch tags, addresses and generator parameters included)."""
    g = build_public_graph(graph) if isinstance(graph, str) else graph
    return stable_hash(g.to_json())


def horizon_steps(family: str, seconds: float = HORIZON_S) -> int:
    return int(round(seconds / nominal_body(family).dt))


# ---------------------------------------------------------------- private physics

def torso_mass_ratio(family: str, regime: "str | RegimeSpec") -> float:
    b, r = nominal_body(family), get_regime(regime)
    return r.torso_mass_scale + r.added_mass_frac * b.total_mass / b.torso_mass


def build_regime_xml(family: str, regime: "str | RegimeSpec") -> str:
    """The nominal XML with the regime's friction, gravity, torso mass + inertia, damping and gear written in.

    Every torso geom's mass is multiplied by one ratio, which scales the inertia by the same ratio and leaves the centre
    of mass where it was."""
    b, r = nominal_body(family), get_regime(regime)
    root, m = ET.fromstring(b.xml), b.model
    vec = lambda v: " ".join(repr(float(x)) for x in v)  # noqa: E731
    geoms = {g.get("name"): g for g in root.iter("geom")}
    for name in b.floor_names + b.foot_names:
        tors_roll = m.geom_friction[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name), 1:]
        geoms[name].set("friction", vec([r.mu, *tors_roll]))
    root.find("option").set("gravity", vec(r.gravity))
    ratio = torso_mass_ratio(family, r)
    if ratio != 1.0:
        torso = root.find("worldbody/body")
        for g in torso.findall("geom"):
            if g.get("mass") is None:
                raise ValueError(f"torso geom {g.get('name')} has no explicit mass")
            g.set("mass", repr(float(g.get("mass")) * ratio))
    joints = {j.get("name"): j for j in root.iter("joint") if j.get("name")}
    for name, dof in zip(b.act_joint_names, b.act_dofs):
        joints[name].set("damping", repr(float(m.dof_damping[dof]) * r.damping_scale))
    for a, motor in enumerate(root.find("actuator")):
        motor.set("gear", repr(float(m.actuator_gear[a, 0]) * r.gear_scale))
    return ET.tostring(root, encoding="unicode")


def compile_regime(family: str, regime: "str | RegimeSpec") -> tuple[str, mujoco.MjModel]:
    """(xml, verified model). MJX and native MuJoCo both start from this model."""
    xml = build_regime_xml(family, regime)
    m = mujoco.MjModel.from_xml_string(xml)
    verify_compiled_physics(m, family, regime)
    return xml, m


def verify_compiled_physics(mj_model: mujoco.MjModel, family: str, regime: "str | RegimeSpec") -> dict:
    """Compare a compiled model with the regime and with the nominal body; raises ``PhysicsMismatchError``."""
    b, r, m, n = nominal_body(family), get_regime(regime), mj_model, nominal_body(family).model
    bad: list[str] = []

    def need(what, got, want, tol=1e-9):
        got, want = np.asarray(got, float), np.asarray(want, float)
        if got.shape != want.shape or not np.allclose(got, want, rtol=tol, atol=1e-12):
            bad.append(f"{what}: compiled {got.tolist()}, expected {want.tolist()}")

    if (m.nq, m.nv, m.nu, m.nbody, m.ngeom) != (n.nq, n.nv, n.nu, n.nbody, n.ngeom):
        raise PhysicsMismatchError(f"{family}/{r.name}: different model topology")
    floor, feet = contact_geoms(m)
    if (floor, feet) != contact_geoms(n):
        bad.append("contact geoms changed")
    touch = floor + feet
    need("sliding friction (floor, feet)", m.geom_friction[touch, 0], np.full(len(touch), r.mu))
    need("torsional / rolling friction", m.geom_friction[touch, 1:], n.geom_friction[touch, 1:])
    need("gravity", m.opt.gravity, r.gravity)
    ratio = torso_mass_ratio(family, r)
    scale = np.where(np.arange(m.nbody) == b.torso, ratio, 1.0)
    need("body masses", m.body_mass, n.body_mass * scale)
    need("body inertias", m.body_inertia, n.body_inertia * scale[:, None])
    need("body centres of mass", m.body_ipos, n.body_ipos)
    need("total mass", m.body_mass.sum(), b.total_mass + (ratio - 1.0) * b.torso_mass)
    damping = n.dof_damping.copy()
    damping[b.act_dofs] *= r.damping_scale
    need("joint damping", m.dof_damping, damping)
    need("actuator gear", m.actuator_gear, n.actuator_gear * r.gear_scale)
    for name in ("body_pos", "body_quat", "jnt_range", "jnt_stiffness", "dof_armature", "geom_size", "actuator_ctrlrange"):
        need(name, getattr(m, name), getattr(n, name))
    need("timestep", m.opt.timestep, n.opt.timestep)
    if bad:
        raise PhysicsMismatchError(f"{family}/{r.name}: " + "; ".join(bad))
    return {"family": family, "regime": r.name, "mu": r.mu, "gravity": m.opt.gravity.tolist(),
            "total_mass": float(m.body_mass.sum()), "torso_mass": float(m.body_mass[b.torso]),
            "torso_mass_ratio": ratio, "torso_inertia": m.body_inertia[b.torso].tolist(),
            "actuated_damping": m.dof_damping[b.act_dofs].tolist(), "gear": m.actuator_gear[:, 0].tolist()}


# ---------------------------------------------------------------- push schedule

def seed_from(*parts) -> int:
    return int.from_bytes(hashlib.sha256("/".join(map(str, (VERSION, *parts))).encode()).digest()[:4], "little") >> 1


def push_impulse_unit(family: str, push_mass: str = "torso") -> float:
    """M * v0 in N s: the impulse of a push of relative size 1."""
    if push_mass not in PUSH_MASSES:
        raise ValueError(f"push_mass {push_mass!r} not in {PUSH_MASSES}")
    b = nominal_body(family)
    return (b.torso_mass if push_mass == "torso" else b.total_mass) * b.v0


def _schedule(family, push_mass, intervals, sizes, signs, xp):
    b, n = nominal_body(family), PUSH_SUBSTEPS[family]
    onset = xp.cumsum(xp.round(intervals / b.sub_dt).astype(xp.int32)).astype(xp.int32)
    force = signs * sizes * push_impulse_unit(family, push_mass) / (n * b.sub_dt)
    return {"onset": onset, "force": force}


def sample_push_schedule(key, family: str, push_mass: str = "torso") -> dict:
    k1, k2, k3 = jax.random.split(key, 3)
    shape = (N_PUSH_EVENTS,)
    return _schedule(family, push_mass, jax.random.uniform(k1, shape, minval=PUSH_INTERVAL_S[0], maxval=PUSH_INTERVAL_S[1]),
                     jax.random.uniform(k2, shape, minval=PUSH_RANGE[0], maxval=PUSH_RANGE[1]),
                     jnp.where(jax.random.bernoulli(k3, 0.5, shape), 1.0, -1.0), jnp)


def sample_push_schedule_np(rng: np.random.Generator, family: str, push_mass: str = "torso") -> dict:
    return _schedule(family, push_mass, rng.uniform(*PUSH_INTERVAL_S, N_PUSH_EVENTS),
                     rng.uniform(*PUSH_RANGE, N_PUSH_EVENTS), rng.choice([-1.0, 1.0], N_PUSH_EVENTS), np)


def single_push(family: str, relative_impulse: float, onset: int = 0, push_mass: str = "torso") -> dict:
    """A schedule with one push (signed, in units of M v0) at physics substep ``onset``."""
    n = PUSH_SUBSTEPS[family]
    onsets, force = np.full(N_PUSH_EVENTS, np.iinfo(np.int32).max // 2, np.int32), np.zeros(N_PUSH_EVENTS)
    onsets[0] = onset
    force[0] = relative_impulse * push_impulse_unit(family, push_mass) / (n * nominal_body(family).sub_dt)
    return {"onset": onsets, "force": force}


# ---------------------------------------------------------------- mechanics shared by MJX (xp = jnp) and native (xp = np)

class _RegimeCore:
    """Observation, reward, termination and push rules; one implementation for both simulators."""

    def __init__(self, family: str, regime: "str | RegimeSpec", push_mass: str = "torso",
                 reset_noise: float = RESET_NOISE):
        self.family, self.regime, self.push_mass = family, get_regime(regime), push_mass
        self.body = b = nominal_body(family)
        push_impulse_unit(family, push_mass)       # validates push_mass
        self.graph = build_public_graph(family)
        self.xml, self.mj_model = compile_regime(family, self.regime)
        self.dt, self.sub_dt, self.action_repeat = b.dt, b.sub_dt, b.action_repeat
        self.reset_noise, self.push_substeps = reset_noise, PUSH_SUBSTEPS[family]
        self.horizon = horizon_steps(family)
        self.noise_q = np.ones(self.mj_model.nq)
        self.noise_q[b.x_q] = 0.0                  # horizontal position is irrelevant and unobserved
        if b.kin.mode == "free":
            self.noise_q[b.x_q + 1] = 0.0
            self.noise_q[b.kin.qa + 3:b.kin.qa + 7] = 0.0         # keep the root quaternion exact
        self._flight_n = (FLIGHT_S[0] / b.sub_dt, FLIGHT_S[1] / b.sub_dt)

    @property
    def observation_size(self) -> int:
        return self.graph.obs_dim

    @property
    def action_size(self) -> int:
        return self.graph.act_dim

    def observe(self, qpos, qvel, xp):
        """The whole actor input. Its arguments are the only things an observation can depend on."""
        return xp.concatenate([qpos, qvel])[self.body.obs_index]

    def start_state(self, uq, nv, xp):
        """(qpos, qvel) from uniform(-1, 1) and normal draws; vertical root noise is upward only."""
        b = self.body
        dq = self.reset_noise * xp.asarray(self.noise_q) * uq
        up = np.arange(self.mj_model.nq) == b.z_q
        return xp.asarray(b.home) + xp.where(up, xp.abs(dq), dq), self.reset_noise * nv

    def push_force(self, sched, substep, coef, xp):
        on = (substep >= sched["onset"]) & (substep < sched["onset"] + self.push_substeps)
        return coef["push"] * xp.sum(xp.where(on, sched["force"], 0.0))

    def contact_stats(self, geom, dist, pos, cvel, com, xp):
        """Per foot: (touching, tangential speed of its fastest contact point)."""
        feet = self.body.foot_geoms
        if geom.shape[0] == 0:
            return xp.zeros(len(feet), bool), xp.zeros(len(feet))
        on = xp.any(geom[None, :, :] == feet[:, None, None], -1) & (dist < 0.0)[None, :]
        v = cvel[self.body.foot_bodies]
        r = pos[None, :, :] - com
        w, lin = v[:, None, :3], v[:, None, 3:]
        vx = lin[..., 0] + w[..., 1] * r[..., 2] - w[..., 2] * r[..., 1]
        vy = lin[..., 1] + w[..., 2] * r[..., 0] - w[..., 0] * r[..., 2]
        return xp.any(on, -1), xp.max(xp.where(on, xp.sqrt(vx * vx + vy * vy), 0.0), -1)

    def new_tracker(self, x, xp):
        zero = xp.zeros_like(x)
        return {"armed": xp.asarray(False), "air_n": xp.asarray(0, xp.int32), "takeoff_x": x + zero, "work": zero,
                "slip": zero, "impulse": zero, "landing": zero, "contact": zero}

    def track_substep(self, tr, x, qvel, gear, action, force, touching, slip_speed, coef, xp):
        b, h = self.body, self.sub_dt
        any_c = xp.any(touching)
        flew = (tr["air_n"] >= self._flight_n[0]) & (tr["air_n"] <= self._flight_n[1])
        leap = xp.clip(coef["dir"] * (x - tr["takeoff_x"]) / b.h0, 0.0, FLIGHT_MAX_H0)
        return {"armed": tr["armed"] | any_c,
                "air_n": xp.where(any_c | ~tr["armed"], 0, tr["air_n"] + 1).astype(xp.int32),
                "takeoff_x": xp.where(any_c | ~tr["armed"], x, tr["takeoff_x"]),
                "work": tr["work"] + xp.sum(xp.maximum(gear * action * qvel[b.act_dofs], 0.0)) * h,
                "slip": tr["slip"] + xp.sum(slip_speed) * h / len(b.foot_geoms),
                "impulse": tr["impulse"] + force * h,
                "landing": tr["landing"] + xp.where(any_c & flew, leap, 0.0),
                "contact": tr["contact"] + xp.mean(touching) / self.action_repeat}

    def step_tracker(self, tr, xp):
        """Clear the per-control-step sums; the flight state carries over."""
        zero = xp.zeros_like(tr["work"])
        return dict(tr, work=zero, slip=zero, impulse=zero, landing=zero, contact=zero)

    def height(self, qpos):
        return qpos[self.body.z_q] + self.body.z_offset

    def pitch(self, qpos, xp):
        k = self.body.kin
        if k.mode == "free":
            w, x, y, z = (qpos[k.qa + 3 + i] for i in range(4))
            return xp.arcsin(xp.clip(2 * (w * y - z * x), -1.0, 1.0))
        return qpos[k.pitch_q]

    def terminated(self, qpos, qvel, xp):
        b, f = self.body, self.body.fam
        z = self.height(qpos) / b.h0
        bad = ~xp.all(xp.isfinite(qpos)) | ~xp.all(xp.isfinite(qvel)) | (xp.max(xp.abs(qvel)) > 100.0)
        bad = bad | (z < f.min_height_frac) | (z > f.max_height_frac)
        if b.kin.mode == "free":
            x, y = qpos[b.kin.qa + 4], qpos[b.kin.qa + 5]
            return bad | (1 - 2 * (x * x + y * y) < f.max_tilt)
        return bad | (xp.abs(qpos[b.kin.pitch_q]) > f.max_tilt)

    def finish_step(self, x0, qpos, qvel, action, tr, coef, xp):
        """(reward, done, metrics) of a control step that started at root position ``x0``."""
        b, per_t0 = self.body, self.body.t0 / self.dt
        done = self.terminated(qpos, qvel, xp)
        dx, z = qpos[b.x_q] - x0, self.height(qpos)
        work = tr["work"] / (b.torso_mass * G0 * b.h0)
        r = (1.0 + coef["progress"] * coef["dir"] * dx / b.h0 * per_t0 - coef["ctrl"] * xp.mean(action * action)
             - coef["work"] * work * per_t0
             - coef["crouch"] * xp.tanh(xp.maximum(z / b.h0 - CROUCH_MAX, 0.0) / POSTURE_SCALE)
             - coef["high"] * xp.tanh(xp.maximum(HIGH_MIN - z / b.h0, 0.0) / POSTURE_SCALE)
             + coef["bound"] * tr["landing"] * per_t0)
        ok = lambda v: xp.where(done, 0.0, xp.nan_to_num(v))  # noqa: E731
        metrics = {"dx": ok(dx), "vx": ok(dx / self.dt), "height": ok(z), "work": ok(tr["work"]), "slip": ok(tr["slip"]),
                   "contact": ok(tr["contact"]), "impulse": xp.nan_to_num(tr["impulse"]), "landing": ok(tr["landing"])}
        return ok(r), done, metrics


# ---------------------------------------------------------------- MJX / Brax environment

class GeneralRegimeMJXEnv(_RegimeCore, Env):
    """Brax ``Env``. ``env.bind(tree)`` swaps the regime (physics, gears, reward weights) for another one of the same
    body, possibly a traced argument, so one compilation serves every regime of a body."""

    def __init__(self, family: str, regime: "str | RegimeSpec", push_mass: str = "torso",
                 reset_noise: float = RESET_NOISE, impl: str = "jax"):
        super().__init__(family, regime, push_mass, reset_noise)
        self.mx = mjx.put_model(self.mj_model, impl=impl)
        self._coef = {k: jnp.asarray(v, jnp.float32) for k, v in reward_coefficients(family, self.regime).items()}
        self._gear = jnp.asarray(self.mj_model.actuator_gear[:, 0], jnp.float32)

    def regime_tree(self) -> dict:
        return {"mx": self.mx, "coef": self._coef, "gear": self._gear}

    def bind(self, tree: dict) -> "GeneralRegimeMJXEnv":
        view = copy.copy(self)
        view.mx, view._coef, view._gear = tree["mx"], tree["coef"], tree["gear"]
        return view

    @property
    def backend(self) -> str:
        return "mjx"

    def fresh_start(self, key):
        """(qpos, qvel, push schedule) of a new episode."""
        k1, k2, k3 = jax.random.split(key, 3)
        q, v = self.start_state(jax.random.uniform(k1, (self.mj_model.nq,), minval=-1.0, maxval=1.0),
                                jax.random.normal(k2, (self.mj_model.nv,)), jnp)
        return q, v, sample_push_schedule(k3, self.family, self.push_mass)

    def place(self, data, qpos, qvel):
        """Put a state into ``data``. mjx.step recomputes everything else from (qpos, qvel, ctrl, xfrc_applied)."""
        return data.replace(qpos=qpos, qvel=qvel, ctrl=jnp.zeros_like(data.ctrl), time=jnp.zeros_like(data.time),
                            xfrc_applied=jnp.zeros_like(data.xfrc_applied),
                            qacc_warmstart=jnp.zeros_like(data.qacc_warmstart))

    def episode_info(self, qpos, sched) -> dict:
        return {"sched": {"onset": sched["onset"], "force": sched["force"]}, "substep": jnp.zeros((), jnp.int32),
                "tracker": self.new_tracker(qpos[self.body.x_q], jnp)}

    def reset_to(self, qpos, qvel, sched=None) -> State:
        sched = single_push(self.family, 0.0) if sched is None else sched
        sched = {"onset": jnp.asarray(sched["onset"], jnp.int32), "force": jnp.asarray(sched["force"], jnp.float32)}
        qpos, qvel = jnp.asarray(qpos, jnp.float32), jnp.asarray(qvel, jnp.float32)
        data = self.place(mjx.make_data(self.mx), qpos, qvel)
        zero = jnp.zeros(())
        return State(data, self.observe(qpos, qvel, jnp), zero, zero, {k: zero for k in METRIC_KEYS},
                     {"episode": self.episode_info(qpos, sched)})

    def reset(self, rng) -> State:
        return self.reset_to(*self.fresh_start(rng))

    def step(self, state: State, action) -> State:
        b, ep, coef = self.body, state.info["episode"], self._coef
        action = jnp.clip(action, -1.0, 1.0)
        data = state.pipeline_state
        x0 = data.qpos[b.x_q]
        data = data.replace(ctrl=data.ctrl.at[b.ctrl_index].set(action))

        def substep(i, carry):
            d, tr = carry
            force = self.push_force(ep["sched"], ep["substep"] + i, coef, jnp)
            d = mjx.step(self.mx, d.replace(xfrc_applied=d.xfrc_applied.at[b.torso, 0].set(force)))
            con = d._impl.contact
            touching, slip = self.contact_stats(con.geom, con.dist, con.pos, d.cvel, d.subtree_com[b.torso], jnp)
            return d, self.track_substep(tr, d.qpos[b.x_q], d.qvel, self._gear, action, force, touching, slip, coef, jnp)

        data, tr = jax.lax.fori_loop(0, self.action_repeat, substep, (data, self.step_tracker(ep["tracker"], jnp)))
        data = data.replace(xfrc_applied=jnp.zeros_like(data.xfrc_applied))
        reward, done, metrics = self.finish_step(x0, data.qpos, data.qvel, action, tr, coef, jnp)
        episode = dict(ep, substep=ep["substep"] + self.action_repeat, tracker=tr)
        return state.replace(pipeline_state=data, obs=self.observe(data.qpos, data.qvel, jnp), reward=reward,
                             done=done.astype(jnp.float32), metrics=dict(state.metrics, **metrics),
                             info=dict(state.info, episode=episode))


class FreshAutoReset(Wrapper):
    """Auto-reset that draws a NEW initial state and a NEW push schedule for every episode.

    Brax's ``AutoResetWrapper`` replays the first reset of each stream, which would make the disturbance times of a
    stream a learnable constant."""

    def __init__(self, env, base: GeneralRegimeMJXEnv):
        super().__init__(env)
        self._base = base

    def reset(self, rng):
        state = self.env.reset(rng)
        return state.replace(info=dict(state.info, reset_key=jax.vmap(lambda k: jax.random.fold_in(k, 1))(rng)))

    def step(self, state, action):
        info = dict(state.info, steps=jnp.where(state.done, jnp.zeros_like(state.info["steps"]), state.info["steps"]))
        state = self.env.step(state.replace(done=jnp.zeros_like(state.done), info=info), action)
        base, done, data = self._base, state.done, state.pipeline_state

        def pick(new, old):
            return jnp.where(done.reshape(done.shape + (1,) * (old.ndim - 1)) > 0, new, old)

        keys = jax.vmap(jax.random.split)(state.info["reset_key"])
        qpos, qvel, sched = jax.vmap(base.fresh_start)(keys[:, 0])
        fresh = jax.vmap(base.place)(data, qpos, qvel)
        data = data.replace(**{k: pick(getattr(fresh, k), getattr(data, k))
                               for k in ("qpos", "qvel", "ctrl", "time", "xfrc_applied", "qacc_warmstart")})
        episode = jax.tree.map(pick, jax.vmap(base.episode_info)(qpos, sched), state.info["episode"])
        return state.replace(pipeline_state=data, obs=jax.vmap(lambda q, v: base.observe(q, v, jnp))(data.qpos, data.qvel),
                             info=dict(state.info, episode=episode, reset_key=pick(keys[:, 1], state.info["reset_key"])))


def wrap_general(env: GeneralRegimeMJXEnv, episode_length: int) -> FreshAutoReset:
    if episode_length > env.horizon:
        raise ValueError(f"episode_length {episode_length} exceeds the {env.horizon}-step horizon the push schedule covers")
    return FreshAutoReset(brax_training.EpisodeWrapper(brax_training.VmapWrapper(env), episode_length, 1), env)


# ---------------------------------------------------------------- native MuJoCo environment

class GeneralRegimeNativeEnv(_RegimeCore):
    """The same regime on native MuJoCo (float64, CPU): evaluation, probe banks and parity checks."""

    def __init__(self, family: str, regime: "str | RegimeSpec", push_mass: str = "torso",
                 reset_noise: float = RESET_NOISE):
        super().__init__(family, regime, push_mass, reset_noise)
        self.data = mujoco.MjData(self.mj_model)
        self._coef = reward_coefficients(family, self.regime)
        self._gear = self.mj_model.actuator_gear[:, 0].copy()

    def episode_start(self, namespace: str, episode: int):
        """(qpos, qvel, schedule) of a numbered episode: the same for every actor and every regime of the body."""
        rng = np.random.default_rng(seed_from("episode", namespace, self.family, int(episode)))
        q, v = self.start_state(rng.uniform(-1, 1, self.mj_model.nq), rng.normal(size=self.mj_model.nv), np)
        return q, v, sample_push_schedule_np(rng, self.family, self.push_mass)

    def reset(self, namespace: str = "default", episode: int = 0):
        return self.reset_to(*self.episode_start(namespace, episode))

    def reset_to(self, qpos, qvel, sched=None):
        d = self.data
        mujoco.mj_resetData(self.mj_model, d)
        d.qpos[:], d.qvel[:] = np.asarray(qpos, np.float64), np.asarray(qvel, np.float64)
        self.sched = single_push(self.family, 0.0) if sched is None else {k: np.asarray(v) for k, v in sched.items()}
        self.substep, self.tracker = 0, self.new_tracker(np.float64(d.qpos[self.body.x_q]), np)
        return self.observe(d.qpos, d.qvel, np)

    def step(self, action):
        """(obs, reward, done, metrics)."""
        b, d, coef = self.body, self.data, self._coef
        action = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
        x0 = float(d.qpos[b.x_q])
        d.ctrl[b.ctrl_index] = action
        tr = self.step_tracker(self.tracker, np)
        for i in range(self.action_repeat):
            force = self.push_force(self.sched, self.substep + i, coef, np)
            d.xfrc_applied[b.torso, 0] = force
            mujoco.mj_step(self.mj_model, d)
            con = d.contact
            touching, slip = self.contact_stats(con.geom, con.dist, con.pos, d.cvel, d.subtree_com[b.torso], np)
            tr = self.track_substep(tr, d.qpos[b.x_q], d.qvel, self._gear, action, force, touching, slip, coef, np)
        d.xfrc_applied[b.torso, 0] = 0.0
        self.substep, self.tracker = self.substep + self.action_repeat, tr
        reward, done, metrics = self.finish_step(x0, d.qpos, d.qvel, action, tr, coef, np)
        return self.observe(d.qpos, d.qvel, np), float(reward), bool(done), {k: float(v) for k, v in metrics.items()}


RECOVERY_WINDOW_S = 0.5          # shorter than the shortest push interval


def run_episode(env: GeneralRegimeNativeEnv, actor, start, horizon: int | None = None, record: bool = False) -> dict:
    """One deterministic episode over a fixed horizon; everything after termination counts as zero.

    Reported separately: mean reward per horizon step (``score``), survival, signed world-x distance, contact slip (per
    foot), positive actuator work, and per-push recovery (alive ``RECOVERY_WINDOW_S`` after the onset; time until the
    forward speed is back within 0.1 v0 of its mean over the 0.2 s before the push, capped at the window)."""
    b, T = env.body, env.horizon if horizon is None else horizon
    obs, total, vx = env.reset_to(*start), 0.0, np.zeros(T)
    sums, n_alive = dict.fromkeys(("dx", "work", "slip"), 0.0), 0
    log = {"obs": [], "act": [], "qpos": [], "qvel": []}
    for t in range(T):
        a = np.asarray(actor(obs), np.float64)
        if record:
            for k, v in (("obs", obs), ("act", a), ("qpos", env.data.qpos), ("qvel", env.data.qvel)):
                log[k].append(np.array(v))
        obs, r, done, m = env.step(a)
        if done:
            break
        total, vx[t], n_alive = total + r, m["vx"], n_alive + 1
        for k in sums:
            sums[k] += m[k]
    out = {"score": total / T, "survival_s": n_alive * env.dt, "survival_frac": n_alive / T, "signed_distance": sums["dx"],
           "commanded_distance": env.regime.direction * sums["dx"], "slip_distance": sums["slip"],
           "positive_work_J": sums["work"], "positive_work_norm": sums["work"] / (b.torso_mass * G0 * b.h0)}
    if env.regime.pushes:
        w, pre = int(round(RECOVERY_WINDOW_S / env.dt)), max(int(round(0.2 / env.dt)), 1)
        survived, times = [], []
        for on in env.sched["onset"]:
            k = int(on) // env.action_repeat
            if k + w > T or k >= n_alive:          # window leaves the horizon, or the robot fell before this push
                continue
            survived.append(float(k + w <= n_alive))
            if survived[-1]:
                end = (int(on) + env.push_substeps - 1) // env.action_repeat + 1
                back = np.abs(vx[end:k + w] - vx[max(k - pre, 0):k].mean()) < 0.1 * b.v0
                times.append((end - k + int(np.argmax(back))) * env.dt if back.any() else RECOVERY_WINDOW_S)
        out.update(push_count=len(survived), push_survived_frac=float(np.mean(survived)) if survived else None,
                   push_recovery_s=float(np.mean(times)) if times else None)
    if record:
        out["trace"] = {k: np.array(v) for k, v in log.items()}
    return out


def evaluate_native(env: GeneralRegimeNativeEnv, actor, n_episodes: int, namespace: str, horizon: int | None = None) -> dict:
    """Episodes ``0..n-1`` of ``namespace`` (paired across actors and regimes) and their summary."""
    eps = [run_episode(env, actor, env.episode_start(namespace, e), horizon) for e in range(n_episodes)]
    mean = lambda k: float(np.mean([e[k] for e in eps if e[k] is not None] or [np.nan]))  # noqa: E731
    out = {k: mean(k) for k in eps[0]}
    out.update(median_survival_frac=float(np.median([e["survival_frac"] for e in eps])), n_episodes=n_episodes,
               namespace=namespace, episode_scores=[e["score"] for e in eps])
    return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in out.items()}
