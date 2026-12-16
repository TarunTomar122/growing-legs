"""Parameterized sprawled four-leg quadruped (Ant-like) as MuJoCo XML.

Leg k leaves the torso at yaw ``leg_yaw[k]``; hip hinge about body z, ankle hinge
about the horizontal axis perpendicular to the leg so positive ankle angles bend
the foot down (range 30..70 deg for every leg). Only foot spheres collide with the
floor (four sphere-plane contacts), the cheapest contact set for MJX.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class AntParams:
    torso_radius: float = 0.25
    torso_mass: float = 0.33          # kg (default ~ density-5 sphere)
    hip_len: float = 0.283            # radial torso->hip-joint segment
    thigh_len: float = 0.283
    shin_len: float = 0.566
    leg_radius: float = 0.08
    foot_radius: float = 0.08
    splay_deg: float = 45.0           # footprint: front legs at +-splay, back at 180-+splay
    front_scale: float = 1.0          # asymmetry: front legs' segment scale
    back_scale: float = 1.0
    gear: float = 150.0
    hip_range_deg: float = 30.0
    joint_damping: float = 1.0
    armature: float = 1.0
    timestep: float = 0.01
    action_repeat: int = 5

    @staticmethod
    def sample(rng: np.random.Generator) -> "AntParams":
        return AntParams(
            torso_radius=float(rng.uniform(0.2, 0.3)),
            torso_mass=float(rng.uniform(0.2, 0.8)),
            hip_len=float(rng.uniform(0.2, 0.35)),
            thigh_len=float(rng.uniform(0.2, 0.35)),
            shin_len=float(rng.uniform(0.4, 0.7)),
            splay_deg=float(rng.uniform(30.0, 60.0)),
            front_scale=float(rng.uniform(0.8, 1.2)),
            back_scale=float(rng.uniform(0.8, 1.2)),
        )

    def to_dict(self) -> dict:
        return asdict(self)


def ant_xml(p: AntParams, torso_z: float = 1.0) -> str:
    s = p.splay_deg
    legs = [("fl", s, p.front_scale), ("fr", 180.0 - s, p.front_scale),
            ("bl", 180.0 + s, p.back_scale), ("br", 360.0 - s, p.back_scale)]
    acts, bodies = [], []
    for name, yaw, sc in legs:
        a = np.deg2rad(yaw)
        u = np.array([np.cos(a), np.sin(a), 0.0])
        ax = np.array([-np.sin(a), np.cos(a), 0.0])  # positive rotation bends the foot down
        h, t, k = p.hip_len * sc, p.thigh_len * sc, p.shin_len * sc
        hv, tv, kv = h * u, t * u, k * u
        f = lambda v: " ".join(f"{x:.6f}" for x in v)  # noqa: E731
        bodies.append(f"""
      <body name="{name}_hip" pos="0 0 0">
        <geom name="{name}_hip_geom" fromto="0 0 0 {f(hv)}" size="{p.leg_radius}" type="capsule"/>
        <body name="{name}_thigh" pos="{f(hv)}">
          <joint name="{name}_hip" type="hinge" axis="0 0 1" range="{-p.hip_range_deg} {p.hip_range_deg}"/>
          <geom name="{name}_thigh_geom" fromto="0 0 0 {f(tv)}" size="{p.leg_radius}" type="capsule"/>
          <body name="{name}_shin" pos="{f(tv)}">
            <joint name="{name}_ankle" type="hinge" axis="{f(ax)}" range="30 70"/>
            <geom name="{name}_shin_geom" fromto="0 0 0 {f(kv)}" size="{p.leg_radius}" type="capsule"/>
            <geom name="{name}_foot" contype="1" pos="{f(kv)}" size="{p.foot_radius}" type="sphere" mass="0"/>
          </body>
        </body>
      </body>""")
        acts += [f'    <motor name="{name}_hip_motor" joint="{name}_hip" gear="{p.gear}" ctrlrange="-1 1"/>',
                 f'    <motor name="{name}_ankle_motor" joint="{name}_ankle" gear="{p.gear}" ctrlrange="-1 1"/>']
    return f"""<mujoco model="ant">
  <compiler angle="degree" inertiafromgeom="true" autolimits="true"/>
  <option timestep="{p.timestep}" iterations="4" ls_iterations="8"/>
  <default>
    <joint armature="{p.armature}" damping="{p.joint_damping}" limited="true"/>
    <geom contype="0" conaffinity="0" condim="3" density="5.0" friction="1 0.5 0.5"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="40 40 40" conaffinity="1" condim="3"/>
    <body name="torso" pos="0 0 {torso_z:.6f}">
      <joint name="root" type="free" armature="0" damping="0" limited="false"/>
      <geom name="torso_geom" type="sphere" size="{p.torso_radius}" mass="{p.torso_mass}"/>{''.join(bodies)}
    </body>
  </worldbody>
  <actuator>
{chr(10).join(acts)}
  </actuator>
</mujoco>
"""


def ant_home_qpos(m) -> np.ndarray:
    """Home pose: hips 0, ankles at 1 rad (inside the 30..70 deg range)."""
    import mujoco

    q = m.qpos0.copy()
    for j in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        if name and name.endswith("_ankle"):
            q[m.jnt_qposadr[j]] = 1.0
    return q
