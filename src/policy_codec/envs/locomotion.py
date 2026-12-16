"""MJX environment (Brax ``Env`` API) for all six families, plus a native-MuJoCo mirror.

The observation is a gather over ``concat(qpos, qvel, cues)`` at the addresses declared
by G's obs ports, so permuting ports permutes the observation and nothing else knows
about dimensions. Rewards come from the shared ``program`` module.

Root kinematics are derived from G's root joints, never from the family name:
  * ``free``   one free joint (ant): heading, height, tilt;
  * ``planar`` slide x + slide z + hinge y (hopper, walker, halfcheetah): sagittal plane;
  * ``swim``   slide x + slide y + hinge z (swimmer): horizontal plane, heading, no height;
  * ``fixed``  only hinges on the root body (arm): fixed base, fingertip kinematics.

The reward program is held as a pytree of arrays (``env._prog_j``). ``env.bind(tree)``
returns a view of the same compiled body that reads another program; inside ``jit`` the
tree can be a traced argument, so one compilation serves every program of a body.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from brax.envs.base import Env, State
from brax.envs.wrappers import training as brax_training
from mujoco import mjx

from ..schema import MorphologyGraph
from . import program as P
from .ant import AntParams, ant_home_qpos, ant_xml
from .arm import ArmParams, arm_xml
from .halfcheetah import HalfCheetahParams, halfcheetah_xml
from .hopper import HopperParams, hopper_xml
from .swimmer import SwimmerParams, swimmer_xml
from .walker import WalkerParams, walker_xml
from .xml_graph import graph_from_model, grounded_model


@dataclass(frozen=True)
class FamilySpec:
    name: str
    params_cls: type
    xml_fn: object
    home_fn: object
    speed_range: tuple[float, float]
    reverse_prob: float
    height_frac: tuple[float, float]
    phase_seconds: tuple[float, float]
    min_height_frac: float          # terminate below this fraction of nominal torso height
    max_height_frac: float
    max_tilt: float                 # free root: min up-vector z; planar: max |pitch| (rad)
    # Day-2 fields
    task: str = "locomotion"        # "locomotion" | "reach"
    grounded: bool = True           # place the lowest collision geom on the floor
    terminate: bool = True          # height / tilt termination (else only non-finite or blow-up)
    asym_groups: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())   # limb groups (body names)
    templates: tuple[str, ...] = ()
    push_prob: float = 0.0
    push_range: tuple[float, float] = (0.0, 0.0)
    tip_body: str = ""              # reach: end-effector body
    root_z_up: bool = False         # reset noise on the vertical root slide is upward only


_LEG_TEMPLATES = ("speed_phases", "stop_reverse", "crouch", "push_recovery", "asym_swing")

FAMILIES = {
    "ant": FamilySpec("ant", AntParams, ant_xml, ant_home_qpos, (0.3, 2.0), 0.15, (0.75, 1.1),
                      (4.0, 12.0), 0.35, 2.0, 0.0),
    "hopper": FamilySpec("hopper", HopperParams, hopper_xml, None, (0.4, 2.5), 0.1, (0.9, 1.05),
                         (2.0, 5.0), 0.55, 10.0, 0.6),
    "walker": FamilySpec("walker", WalkerParams, walker_xml, None, (0.3, 1.8), 0.15, (0.8, 1.0),
                         (2.0, 5.0), 0.6, 2.0, 1.0,
                         asym_groups=(("foot_left",), ("foot_right",)), templates=_LEG_TEMPLATES,
                         push_prob=0.25, push_range=(0.3, 1.0), root_z_up=True),
    "halfcheetah": FamilySpec("halfcheetah", HalfCheetahParams, halfcheetah_xml, None, (0.5, 5.0), 0.15,
                              (0.85, 1.1), (2.0, 5.0), 0.4, 3.0, 1.2,
                              asym_groups=(("ffoot",), ("bfoot",)),
                              templates=("speed_phases", "accel_brake", "crouch", "push_recovery",
                                         "asym_swing", "stop_reverse"),
                              push_prob=0.25, push_range=(0.5, 1.5), root_z_up=True),
    "swimmer": FamilySpec("swimmer", SwimmerParams, swimmer_xml, None, (0.05, 0.4), 0.2, (1.0, 1.0),
                          (3.0, 8.0), 0.0, 0.0, 0.0, grounded=False, terminate=False,
                          templates=("slalom", "reverse", "speed_mod", "heading_hold"),
                          push_prob=0.25, push_range=(0.1, 0.3)),
    "arm": FamilySpec("arm", ArmParams, arm_xml, None, (0.0, 0.0), 0.0, (1.0, 1.0), (1.0, 3.0),
                      0.0, 0.0, 0.0, task="reach", grounded=False, terminate=False,
                      templates=("waypoints", "dwell", "disturbance"), push_prob=0.3,
                      push_range=(2.0, 5.0), tip_body="fingertip"),
}

# per-family speed tolerance of the tracking term (m/s); Day-1 families keep 0.35
SIGMA_SPEED = {"swimmer": 0.08, "halfcheetah": 0.6}

METRIC_KEYS = ("speed", "vx", "vy", "yaw", "z", "power", "contact", "reward_task", "track", "phase",
               "target_err")


class RootKinematics:
    """Root pose/velocity extraction derived from the root joint types in G."""

    def __init__(self, graph: MorphologyGraph, root_body_id: int, nv: int,
                 asym_ids: tuple[tuple[int, ...], tuple[int, ...]] = ((), ()), tip_id: int = -1):
        root = next(i for i, b in enumerate(graph.bodies) if b.parent == -1)
        js = [graph.joints[j] for j in graph.bodies[root].joints]
        types = sorted(j.joint_type for j in js)
        self.body_id, self.nv = root_body_id, nv
        self.asym_a, self.asym_b = (np.asarray(g, np.int32) for g in asym_ids)
        self.tip_id = tip_id
        if types == ["free"]:
            self.mode, self.qa, self.da = "free", js[0].qpos_adr, js[0].dof_adr
            self._push = [self.da, self.da + 1]
        elif types == ["hinge", "slide", "slide"]:
            slides = [j for j in js if j.joint_type == "slide"]
            vertical = [j for j in slides if abs(j.axis[2]) > 0.5]
            hinge = next(j for j in js if j.joint_type == "hinge")
            if vertical:
                self.mode = "planar"
                self.pitch_q = hinge.qpos_adr
                x = next(j for j in slides if abs(j.axis[0]) > 0.5)
                self.x_q, self.x_d = x.qpos_adr, x.dof_adr
                self.z_q, self.z_d = vertical[0].qpos_adr, vertical[0].dof_adr
                self._push = [self.x_d]
            else:
                self.mode = "swim"
                x = next(j for j in slides if abs(j.axis[0]) > 0.5)
                y = next(j for j in slides if abs(j.axis[1]) > 0.5)
                self.x_q, self.x_d, self.y_q, self.y_d = x.qpos_adr, x.dof_adr, y.qpos_adr, y.dof_adr
                self.yaw_q = hinge.qpos_adr
                self._push = [self.x_d, self.y_d]
            self.root_dofs = sorted(j.dof_adr for j in js)
        elif js and all(t == "hinge" for t in types):
            if tip_id < 0:
                raise ValueError("fixed-base body needs a tip body")
            self.mode = "fixed"
            self._push = list(range(nv))
        else:
            raise NotImplementedError(f"root joints {types}")
        self._E = np.zeros((nv, len(self._push)), np.float32)   # push components -> qvel
        self._E[self._push, np.arange(len(self._push))] = 1.0

    @property
    def has_yaw(self) -> bool:
        return self.mode in ("free", "swim")

    @property
    def has_height(self) -> bool:
        return self.mode in ("free", "planar")

    def __call__(self, qpos, qvel, xpos, xp) -> dict:
        z = xpos[self.body_id, 2]
        zero = xp.zeros_like(z)
        asym = (xp.mean(xpos[self.asym_a, 2]) - xp.mean(xpos[self.asym_b, 2])
                if len(self.asym_a) and len(self.asym_b) else zero)
        if self.mode == "free":
            a, d = self.qa, self.da
            w, x, y, zq = qpos[a + 3], qpos[a + 4], qpos[a + 5], qpos[a + 6]
            yaw = xp.arctan2(2 * (w * zq + x * y), 1 - 2 * (y * y + zq * zq))
            up_z = 1 - 2 * (x * x + y * y)
            return {"xy": xp.stack([qpos[a], qpos[a + 1]]), "vxy": xp.stack([qvel[d], qvel[d + 1]]),
                    "vz": qvel[d + 2], "z": z, "yaw": yaw, "tilt": up_z, "asym": asym}
        if self.mode == "planar":
            return {"xy": xp.stack([qpos[self.x_q], xp.zeros_like(qpos[self.x_q])]),
                    "vxy": xp.stack([qvel[self.x_d], xp.zeros_like(qvel[self.x_d])]),
                    "vz": qvel[self.z_d], "z": z, "yaw": xp.zeros_like(z), "tilt": qpos[self.pitch_q],
                    "asym": asym}
        if self.mode == "swim":
            return {"xy": xp.stack([qpos[self.x_q], qpos[self.y_q]]),
                    "vxy": xp.stack([qvel[self.x_d], qvel[self.y_d]]), "vz": zero, "z": z,
                    "yaw": qpos[self.yaw_q], "tilt": zero, "asym": asym}
        tip = xpos[self.tip_id]
        return {"xy": tip[:2], "vxy": xp.zeros_like(tip[:2]), "vz": zero, "z": tip[2], "yaw": zero,
                "tilt": zero, "asym": asym, "tip": tip, "qv": qvel}

    def push_dofs(self) -> list[int]:
        """Dofs a disturbance acts on (root horizontal translation; every joint for a fixed base)."""
        return list(self._push)

    def push_basis(self, angle, xp):
        """Unit disturbance direction in qvel space for a direction angle (rad)."""
        n = len(self._push)
        if self.mode in ("free", "swim"):
            c = xp.stack([xp.cos(angle), xp.sin(angle)])
        elif self.mode == "planar":
            c = xp.where(xp.cos(angle) >= 0, 1.0, -1.0)[None]
        else:   # fixed base: a joint-velocity pattern on every dof
            c = xp.cos(angle + 2.0 * np.pi * np.arange(n, dtype=np.float32) / n)
        return xp.asarray(self._E) @ xp.asarray(c, dtype=xp.float32)


class LocomotionEnv(Env):
    """One body of one family. (Named for Day 1; it also serves swimmer and arm.)"""

    def __init__(self, family: str, body_params, program: P.RewardProgram | None = None,
                 program_seed: int = 0, impl: str = "jax", reset_noise: float = 0.1):
        fam = FAMILIES[family]
        self.family, self.fam, self.body_params = family, fam, body_params
        if fam.grounded:
            xml, m, home = grounded_model(lambda z: fam.xml_fn(body_params, z), fam.home_fn)
        else:
            xml = fam.xml_fn(body_params)
            m = mujoco.MjModel.from_xml_string(xml)
            home = fam.home_fn(m) if fam.home_fn else m.qpos0.copy()
        self.xml, self.mj_model, self.home_qpos = xml, m, home.astype(np.float32)
        d = mujoco.MjData(m)
        d.qpos[:] = home
        mujoco.mj_forward(m, d)
        root_body = 1
        self.nominal_height = float(d.xpos[root_body, 2])
        self.action_repeat = int(body_params.action_repeat)
        self.dt = float(m.opt.timestep) * self.action_repeat
        probe_g = graph_from_model(m, family, self.action_repeat)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        asym = tuple(tuple(bid(n) for n in grp) for grp in fam.asym_groups)
        tip = bid(fam.tip_body) if fam.tip_body else -1
        self.kin = RootKinematics(probe_g, root_body, m.nv, asym, tip)
        target_dim, reach, base = 0, 0.0, (0.0, 0.0, 0.0)
        if fam.task == "reach":
            hinge_axes = [np.asarray(d.xaxis[j]) for j in range(m.njnt)]
            target_dim = 2 if all(abs(a[2]) > 0.999 for a in hinge_axes) else 3
            base = tuple(float(x) for x in d.xanchor[0])
            reach = float(np.linalg.norm(d.xpos[tip] - d.xanchor[0]))
        self.caps = P.TaskCaps(self.kin.has_yaw, self.nominal_height, fam.speed_range,
                               fam.reverse_prob, fam.height_frac, fam.phase_seconds, self.dt,
                               kind=fam.task, has_height=self.kin.has_height,
                               has_asym=bool(fam.asym_groups[0]), templates=fam.templates,
                               push_prob=fam.push_prob, push_range=fam.push_range,
                               target_dim=target_dim, reach=reach, base=base,
                               sigma_speed=SIGMA_SPEED.get(family, 0.35))
        self.spec = self.caps.spec()
        if program is None:
            program = P.sample_program(np.random.default_rng(program_seed), self.caps)
        if program.spec != self.spec:
            raise ValueError(f"program spec {program.spec} does not fit body spec {self.spec}")
        self.program = program
        self.graph = graph_from_model(m, family, self.action_repeat, P.cue_ports(self.spec),
                                      params={"body": body_params.to_dict(),
                                              "nominal_height": self.nominal_height})
        self.reset_noise = reset_noise
        self.impl = impl
        self.mx = mjx.put_model(m, impl=impl)
        self._prog_j = P.program_arrays(program, jnp)
        self._prog_n = P.program_arrays(program, np)
        nq, nv = m.nq, m.nv
        off = {"qpos": 0, "qvel": nq, "cue": nq + nv}
        self.obs_index = np.array([off[p.address[0]] + p.address[1] for p in self.graph.obs_ports])
        self.ctrl_index = np.array([p.address[1] for p in self.graph.act_ports])
        self.act_dofs = np.array([self.graph.joints[[j.name for j in self.graph.joints].index(p.target)].dof_adr
                                  for p in self.graph.act_ports])
        self.gears = np.array([p.gear for p in self.graph.act_ports], np.float32)
        # Static contact slots (feet vs floor) for contact-duty descriptors.
        # (jitted: one compile instead of op-by-op dispatch of the whole forward pass, ~5x faster)
        cgeom = np.asarray(jax.jit(lambda mx: mjx.forward(mx, mjx.make_data(mx))._impl.contact.geom)(self.mx)
                           ).reshape(-1, 2)
        feet = sorted({int(g) for pair in cgeom for g in pair if g >= 0 and m.geom_bodyid[int(g)] != 0})
        self.foot_geoms = feet
        self.has_contact = bool(feet)
        self.contact_map = np.array([[float(f in pair) for pair in cgeom.tolist()] for f in feet],
                                    np.float32)
        self.invalid_outcomes = self._invalid_outcomes()

    def _invalid_outcomes(self) -> tuple[str, ...]:
        bad = set()
        if not self.has_contact:
            bad.add("contact_duty")
        if not self.spec.has_height:
            bad.add("mean_torso_height")
        if self.spec.kind == "reach":
            bad |= {"mean_speed", "heading_rad", "turn_rate", "energy_per_meter"}
        else:
            bad.add("target_error")
        return tuple(sorted(bad))

    def bind(self, prog_tree) -> "LocomotionEnv":
        """Same body, another program pytree (may be traced). Shares the compiled model."""
        view = copy.copy(self)
        view._prog_j = prog_tree
        return view

    # -- Brax Env API ---------------------------------------------------------
    @property
    def observation_size(self) -> int:
        return self.graph.obs_dim

    @property
    def action_size(self) -> int:
        return self.graph.act_dim

    @property
    def backend(self) -> str:
        return "mjx"

    def _obs(self, data, ts, kin, xp, prog):
        src = xp.concatenate([data_qpos(data), data_qvel(data), P.cue_vector(ts, kin, prog, xp, self.spec)])
        return src[self.obs_index]

    def initial_qpos_qvel(self, rng):
        k1, k2 = jax.random.split(rng)
        nq, nv = self.mj_model.nq, self.mj_model.nv
        qpos = jnp.asarray(self.home_qpos) + self.reset_noise * jax.random.uniform(k1, (nq,), minval=-1, maxval=1)
        if self.kin.mode == "free":   # keep the root quaternion exact
            qpos = qpos.at[self.kin.qa + 3:self.kin.qa + 7].set(jnp.asarray(self.home_qpos[self.kin.qa + 3:self.kin.qa + 7]))
        if self.fam.root_z_up and self.kin.mode == "planar":   # never start inside the floor
            z0 = self.home_qpos[self.kin.z_q]
            qpos = qpos.at[self.kin.z_q].set(z0 + jnp.abs(qpos[self.kin.z_q] - z0))
        qvel = self.reset_noise * jax.random.normal(k2, (nv,))
        return qpos, qvel

    def reset_to(self, qpos, qvel, push_t=-1.0, push_dv=None) -> State:
        data = mjx.make_data(self.mx).replace(qpos=qpos, qvel=qvel)
        data = mjx.forward(self.mx, data)
        kin = self.kin(data.qpos, data.qvel, data.xpos, jnp)
        ts = P.task_reset(kin["xy"], self.action_size, jnp)
        ts["push_t"] = jnp.asarray(push_t, jnp.float32)
        ts["push_dv"] = jnp.zeros(self.mj_model.nv) if push_dv is None else jnp.asarray(push_dv)
        obs = self._obs(data, ts, kin, jnp, self._prog_j)
        zero = jnp.zeros(())
        metrics = {k: zero for k in METRIC_KEYS}
        return State(data, obs, zero, zero, metrics, {"task": ts})

    def reset(self, rng) -> State:
        return self.reset_to(*self.initial_qpos_qvel(rng))

    def program_impulse(self, t, prog, xp):
        """Scheduled private disturbance of the program (zero unless t == push_t)."""
        kick = prog["push_mag"] * self.kin.push_basis(prog["push_angle"], xp)
        return xp.where(t == prog["push_t"], kick, 0.0)

    def step(self, state: State, action) -> State:
        ts = state.info["task"]
        prog = self._prog_j
        action = jnp.clip(action, -1.0, 1.0)
        data = state.pipeline_state
        dv = jnp.where(ts["t"] == ts["push_t"], ts["push_dv"], 0.0) + self.program_impulse(ts["t"], prog, jnp)
        data = data.replace(qvel=data.qvel + dv, ctrl=data.ctrl.at[self.ctrl_index].set(action))
        data = jax.lax.fori_loop(0, self.action_repeat, lambda _, d: mjx.step(self.mx, d), data)
        kin = self.kin(data.qpos, data.qvel, data.xpos, jnp)
        nts, task_r, terms = P.task_step(ts, kin, action, prog, jnp, self.spec)
        done = self._done(kin, data.qpos, data.qvel, jnp)
        obs = self._obs(data, nts, kin, jnp, prog)
        power = jnp.sum(jnp.abs(self.gears * action * data.qvel[self.act_dofs]))
        if self.has_contact:
            dist = data._impl.contact.dist
            contact = jnp.mean((self.contact_map @ (dist < 1e-3).astype(jnp.float32)) > 0)
        else:
            contact = jnp.zeros(())
        metrics = {"speed": jnp.linalg.norm(kin["vxy"]), "vx": kin["vxy"][0], "vy": kin["vxy"][1],
                   "yaw": kin["yaw"], "z": kin["z"], "power": power, "contact": contact,
                   "reward_task": task_r, "track": terms["track"],
                   "phase": ts["phase"].astype(jnp.float32),
                   "target_err": self.target_error(ts, kin, prog, jnp)}
        metrics = dict(state.metrics, **metrics)   # keep keys wrappers added (e.g. Brax eval 'reward')
        reward = jnp.where(done > 0, 0.0, task_r)
        info = dict(state.info, task=nts)
        return state.replace(pipeline_state=data, obs=obs, reward=reward, done=done,
                             metrics=metrics, info=info)

    def target_error(self, ts, kin, prog, xp):
        if self.spec.kind != "reach":
            return xp.zeros(())
        return xp.linalg.norm(P._target_err(kin, prog, ts["phase"], self.spec, xp))

    def _done(self, kin, qpos, qvel, xp):
        bad = ~xp.all(xp.isfinite(qpos)) | (xp.max(xp.abs(qvel)) > 100.0)
        if self.fam.terminate:
            h0, f = self.nominal_height, self.fam
            bad = bad | (kin["z"] < f.min_height_frac * h0) | (kin["z"] > f.max_height_frac * h0)
            if self.kin.mode == "free":
                bad = bad | (kin["tilt"] < f.max_tilt)
            else:
                bad = bad | (xp.abs(kin["tilt"]) > f.max_tilt)
        return xp.where(bad, 1.0, 0.0).astype(xp.float32)


def data_qpos(d):
    return d.qpos


def data_qvel(d):
    return d.qvel


class TaskAutoReset(brax_training.AutoResetWrapper):
    """Brax AutoReset that also resets the program state in ``info['task']``."""

    def reset(self, rng):
        state = super().reset(rng)
        state.info["first_task"] = state.info["task"]
        return state

    def step(self, state, action):
        state = super().step(state, action)
        done = state.done

        def where_done(x, y):
            dd = jnp.reshape(done, [x.shape[0]] + [1] * (x.ndim - 1)) if done.shape else done
            return jnp.where(dd, x, y)

        task = jax.tree.map(where_done, state.info["first_task"], state.info["task"])
        return state.replace(info=dict(state.info, task=task))


def wrap_for_training(env, episode_length=1000, action_repeat=1, randomization_fn=None):
    if randomization_fn is not None:
        raise NotImplementedError("domain randomization is not used for specialists")
    env = brax_training.VmapWrapper(env)
    env = brax_training.EpisodeWrapper(env, episode_length, action_repeat)
    return TaskAutoReset(env)


class NativeMirror:
    """Same G, program and observation map on native MuJoCo (float64, CPU)."""

    def __init__(self, env: LocomotionEnv, prog_tree: dict | None = None):
        self.env = env
        self.m = env.mj_model
        self.d = mujoco.MjData(self.m)
        self.prog = env._prog_n if prog_tree is None else prog_tree

    def reset_to(self, qpos, qvel):
        self.d.qpos[:] = np.asarray(qpos, np.float64)
        self.d.qvel[:] = np.asarray(qvel, np.float64)
        self.d.ctrl[:] = 0
        mujoco.mj_forward(self.m, self.d)
        kin = self.env.kin(self.d.qpos, self.d.qvel, self.d.xpos, np)
        self.ts = P.task_reset(kin["xy"], self.env.action_size, np)
        return self._obs(kin)

    def _obs(self, kin):
        cues = P.cue_vector(self.ts, kin, self.prog, np, self.env.spec)
        src = np.concatenate([self.d.qpos, self.d.qvel, cues])
        return src[self.env.obs_index]

    def step(self, action):
        action = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
        self.d.qvel[:] += self.env.program_impulse(self.ts["t"], self.prog, np)
        self.d.ctrl[self.env.ctrl_index] = action
        for _ in range(self.env.action_repeat):
            mujoco.mj_step(self.m, self.d)
        kin = self.env.kin(self.d.qpos, self.d.qvel, self.d.xpos, np)
        self.ts, r, _ = P.task_step(self.ts, kin, action, self.prog, np, self.env.spec)
        done = float(self.env._done(kin, self.d.qpos, self.d.qvel, np))
        return self._obs(kin), float(r), done


def make_env(family: str, body_seed: int | None = None, program_seed: int = 0, body_params=None,
             impl: str = "jax", program: P.RewardProgram | None = None) -> LocomotionEnv:
    fam = FAMILIES[family]
    if body_params is None:
        body_params = (fam.params_cls() if body_seed is None
                       else fam.params_cls.sample(np.random.default_rng(body_seed)))
    return LocomotionEnv(family, body_params, program=program, program_seed=program_seed, impl=impl)


def sample_family_program(env: LocomotionEnv, program_seed: int) -> P.RewardProgram:
    """The program a body of this family gets for a manifest program seed (no env rebuild)."""
    return P.sample_program(np.random.default_rng(program_seed), env.caps)
