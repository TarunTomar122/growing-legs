"""MuJoCo model -> MorphologyGraph G with typed PortSpecs. No hand-written dimension tables.

Observation-port rule (applied identically to every family):
  * free root joint: root height (world z), orientation quaternion, linear velocity
    (world frame, MuJoCo convention) and angular velocity (body frame);
    horizontal root position is excluded (translation invariance);
  * slide joint: position unless it is a root translation along a horizontal world
    axis; velocity always;
  * hinge joint: position and velocity;
  * task cue ports (declared by the reward program) are appended last.
Action ports: one per actuator, pointing at its transmission joint.

Sibling-branch symmetry tags (``policy_codec.branch_tags``) are computed from the extracted tree and persisted in
``graph.params['branch_tags']`` (provenance only; ``MorphologyGraph.identity`` excludes params). The codec derives the
same tags from any graph (old ``graph.json`` files included), so the persisted copy is never required.
"""

from __future__ import annotations

from typing import Callable

import mujoco
import numpy as np

from .. import branch_tags as BT
from ..schema import BodyNode, JointSpec, MorphologyGraph, PortSpec

_JTYPE = {int(mujoco.mjtJoint.mjJNT_FREE): "free", int(mujoco.mjtJoint.mjJNT_BALL): "ball",
          int(mujoco.mjtJoint.mjJNT_SLIDE): "slide", int(mujoco.mjtJoint.mjJNT_HINGE): "hinge"}


def _name(m, obj, i) -> str:
    n = mujoco.mj_id2name(m, obj, i)
    if not n:
        raise ValueError(f"unnamed {obj} {i}: every body, joint and actuator must be named")
    return n


def collision_bottom_z(m: mujoco.MjModel, d: mujoco.MjData) -> float:
    """Lowest world z of any non-world collidable geom's bounding box."""
    zmin = np.inf
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0 or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
            continue
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        R = d.geom_xmat[g].reshape(3, 3)
        zmin = min(zmin, d.geom_xpos[g, 2] + R[2] @ c - np.abs(R[2]) @ h)
    return float(zmin)


def grounded_model(xml_fn: Callable[[float], str], home_qpos_fn=None, probe_z: float = 2.0,
                   clearance: float = 0.002) -> tuple[str, mujoco.MjModel, np.ndarray]:
    """Place the root so the lowest collision geom sits ``clearance`` above z=0 in the home pose."""
    m = mujoco.MjModel.from_xml_string(xml_fn(probe_z))
    d = mujoco.MjData(m)
    q = home_qpos_fn(m) if home_qpos_fn else m.qpos0.copy()
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    z = probe_z - collision_bottom_z(m, d) + clearance
    xml = xml_fn(z)
    m = mujoco.MjModel.from_xml_string(xml)
    return xml, m, (home_qpos_fn(m) if home_qpos_fn else m.qpos0.copy())


def _is_root(m, j) -> bool:
    return m.body_parentid[m.jnt_bodyid[j]] == 0


def physical_obs_ports(m: mujoco.MjModel) -> list[PortSpec]:
    ports: list[PortSpec] = []
    for j in range(m.njnt):
        jt, jn = _JTYPE[int(m.jnt_type[j])], _name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        qa, da = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        lim = bool(m.jnt_limited[j])
        rng = tuple(float(x) for x in m.jnt_range[j]) if lim else (-np.inf, np.inf)
        if jt == "free":
            ports.append(PortSpec(f"{jn}.pos.z", "obs", "root_pos", "joint", jn, "world", 2,
                                  units="m", address=("qpos", qa + 2)))
            for k, c in enumerate("wxyz"):
                ports.append(PortSpec(f"{jn}.quat.{c}", "obs", "root_quat", "joint", jn, "world", k,
                                      bounds=(-1.0, 1.0), address=("qpos", qa + 3 + k)))
            for k, c in enumerate("xyz"):
                ports.append(PortSpec(f"{jn}.linvel.{c}", "obs", "root_lin_vel", "joint", jn, "world",
                                      k, order=1, units="m/s", address=("qvel", da + k)))
            for k, c in enumerate("xyz"):
                ports.append(PortSpec(f"{jn}.angvel.{c}", "obs", "root_ang_vel", "joint", jn, "body",
                                      k, order=1, units="rad/s", address=("qvel", da + 3 + k)))
        elif jt in ("slide", "hinge"):
            unit = "m" if jt == "slide" else "rad"
            world_axis = m.jnt_axis[j]
            if _is_root(m, j):
                q = m.body_quat[m.jnt_bodyid[j]]
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, q)
                world_axis = R.reshape(3, 3) @ world_axis
            horizontal_root_slide = jt == "slide" and _is_root(m, j) and abs(world_axis[2]) < 0.5
            if not horizontal_root_slide:
                ports.append(PortSpec(f"{jn}.pos", "obs", "joint_pos", "joint", jn, "joint", 0,
                                      bounds=rng, units=unit, address=("qpos", qa)))
            ports.append(PortSpec(f"{jn}.vel", "obs", "joint_vel", "joint", jn, "joint", 0, order=1,
                                  units=unit + "/s", address=("qvel", da)))
        else:
            raise NotImplementedError(f"joint type {jt} ({jn}) has no port rule yet")
    return ports


def action_ports(m: mujoco.MjModel) -> list[PortSpec]:
    ports = []
    for a in range(m.nu):
        if m.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
            raise NotImplementedError("only joint transmissions are supported")
        is_motor = (m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED
                    and m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_NONE
                    and m.actuator_gainprm[a, 0] == 1.0)
        if not is_motor:
            raise NotImplementedError("only direct torque motors are supported in v1")
        j = int(m.actuator_trnid[a, 0])
        lo, hi = (float(x) for x in m.actuator_ctrlrange[a])
        jn = _name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        ports.append(PortSpec(f"{_name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)}", "act", "torque", "joint",
                              jn, "joint", 0, scale=(hi - lo) / 2.0, bounds=(lo, hi), units="N m",
                              gear=float(m.actuator_gear[a, 0]), actuator_mode="torque",
                              address=("ctrl", a)))
    return ports


def graph_from_model(m: mujoco.MjModel, family: str, action_repeat: int,
                     cue_ports: list[PortSpec] = (), params: dict | None = None) -> MorphologyGraph:
    joints = []
    for j in range(m.njnt):
        da = int(m.jnt_dofadr[j])
        joints.append(JointSpec(
            name=_name(m, mujoco.mjtObj.mjOBJ_JOINT, j), body=int(m.jnt_bodyid[j]) - 1,
            joint_type=_JTYPE[int(m.jnt_type[j])], axis=tuple(float(x) for x in m.jnt_axis[j]),
            local_pos=tuple(float(x) for x in m.jnt_pos[j]), limited=bool(m.jnt_limited[j]),
            range=tuple(float(x) for x in m.jnt_range[j]), damping=float(m.dof_damping[da]),
            stiffness=float(m.jnt_stiffness[j]), armature=float(m.dof_armature[da]),
            qpos_adr=int(m.jnt_qposadr[j]), dof_adr=da))
    bodies = []
    for b in range(1, m.nbody):
        bodies.append(BodyNode(
            name=_name(m, mujoco.mjtObj.mjOBJ_BODY, b), parent=int(m.body_parentid[b]) - 1,
            local_pos=tuple(float(x) for x in m.body_pos[b]),
            local_quat=tuple(float(x) for x in m.body_quat[b]), mass=float(m.body_mass[b]),
            inertia=tuple(float(x) for x in m.body_inertia[b]),
            joints=tuple(j for j in range(m.njnt) if m.jnt_bodyid[j] == b)))
    roots = [b for b in bodies if b.parent == -1]
    if len(roots) != 1:
        raise ValueError(f"expected one root body, got {[b.name for b in roots]}")
    g = MorphologyGraph(
        family=family, bodies=tuple(bodies), joints=tuple(joints),
        obs_ports=tuple(physical_obs_ports(m)) + tuple(cue_ports), act_ports=tuple(action_ports(m)),
        timestep=float(m.opt.timestep), action_repeat=int(action_repeat),
        gravity=tuple(float(x) for x in m.opt.gravity), params=dict(params or {}))
    g.params[BT.PARAMS_KEY] = BT.to_params(g)
    return g
