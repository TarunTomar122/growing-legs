"""Parameterized planar biped (Walker-like) as MuJoCo XML.

Root: slide x, slide z, hinge y on the torso (same planar convention as the hopper).
Two legs (right, left) of thigh / shank / foot hang from the torso bottom. Configurable
leg length and thigh:shank ratio, torso mass plus a head mass (torso inertia), and
left/right asymmetry of knee and ankle damping and of the joint torque limits (gear).
Only the two feet collide with the floor.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class WalkerParams:
    torso_len: float = 0.4
    torso_mass: float = 3.5           # kg, torso capsule
    head_mass: float = 0.0            # kg, point mass at the torso top (raises torso inertia)
    leg_len: float = 0.95             # thigh + shank (m)
    thigh_ratio: float = 0.47         # thigh / leg_len
    foot_len: float = 0.2
    foot_radius: float = 0.06
    knee_damping: float = 0.1
    ankle_damping: float = 0.1
    damping_asym: float = 0.0         # left = base * (1 + a), right = base * (1 - a)
    gear: float = 100.0
    gear_asym: float = 0.0            # left gear * (1 + a), right gear * (1 - a)
    timestep: float = 0.002
    action_repeat: int = 4

    @staticmethod
    def sample(rng: np.random.Generator) -> "WalkerParams":
        return WalkerParams(
            torso_len=float(rng.uniform(0.3, 0.5)),
            torso_mass=float(rng.uniform(2.5, 5.0)),
            head_mass=float(rng.choice([0.0, rng.uniform(0.3, 1.5)])),
            leg_len=float(rng.uniform(0.8, 1.1)),
            thigh_ratio=float(rng.uniform(0.38, 0.56)),
            foot_len=float(rng.uniform(0.15, 0.28)),
            knee_damping=float(rng.uniform(0.05, 1.0)),
            ankle_damping=float(rng.uniform(0.05, 1.0)),
            damping_asym=float(rng.uniform(-0.6, 0.6)),
            gear_asym=float(rng.uniform(-0.25, 0.25)),
        )

    def to_dict(self) -> dict:
        return asdict(self)


def walker_xml(p: WalkerParams, torso_z: float = 1.25) -> str:
    th = p.leg_len * p.thigh_ratio
    sh = p.leg_len - th
    half = p.torso_len / 2
    head = (f'<geom name="head_geom" type="sphere" size="0.05" pos="0 0 {half:.6f}" mass="{p.head_mass:.6f}"/>'
            if p.head_mass > 0 else "")

    def leg(side: str, sgn: float) -> str:
        kd = p.knee_damping * (1 + sgn * p.damping_asym)
        ad = p.ankle_damping * (1 + sgn * p.damping_asym)
        fl, fr = p.foot_len, p.foot_radius
        return f"""
      <body name="thigh_{side}" pos="0 0 {-half:.6f}">
        <joint name="hip_{side}" type="hinge" axis="0 -1 0" range="-2.61799 0"/>
        <geom name="thigh_{side}_geom" type="capsule" size="0.05 {th / 2:.6f}" pos="0 0 {-th / 2:.6f}"/>
        <body name="shank_{side}" pos="0 0 {-th:.6f}">
          <joint name="knee_{side}" type="hinge" axis="0 -1 0" range="-2.61799 0" damping="{kd:.6f}"/>
          <geom name="shank_{side}_geom" type="capsule" size="0.04 {sh / 2:.6f}" pos="0 0 {-sh / 2:.6f}"/>
          <body name="foot_{side}" pos="0 0 {-sh:.6f}">
            <joint name="ankle_{side}" type="hinge" axis="0 -1 0" range="-0.785398 0.785398" damping="{ad:.6f}"/>
            <geom name="foot_{side}_geom" type="capsule" contype="1" size="{fr} {fl / 2:.6f}" pos="{fl / 4:.6f} 0 0" quat="0.707107 0 -0.707107 0" friction="0.9 0.005 0.0001"/>
          </body>
        </body>
      </body>"""

    acts = []
    for side, sgn in (("right", -1.0), ("left", 1.0)):
        g = p.gear * (1 + sgn * p.gear_asym)
        for j in ("hip", "knee", "ankle"):
            acts.append(f'    <motor name="{j}_{side}_motor" joint="{j}_{side}" gear="{g:.4f}" ctrlrange="-1 1"/>')
    return f"""<mujoco model="walker">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{p.timestep}" iterations="4" ls_iterations="8"/>
  <default>
    <joint limited="true" armature="0.01" damping="0.1"/>
    <geom contype="0" conaffinity="0" condim="3" density="1000" friction="0.7 0.1 0.1"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="40 40 0.125" conaffinity="1" condim="3"/>
    <body name="torso" pos="0 0 {torso_z:.6f}">
      <joint name="rootx" type="slide" axis="1 0 0" limited="false" armature="0" damping="0"/>
      <joint name="rootz" type="slide" axis="0 0 1" limited="false" armature="0" damping="0"/>
      <joint name="rooty" type="hinge" axis="0 1 0" limited="false" armature="0" damping="0"/>
      <geom name="torso_geom" type="capsule" size="0.05 {half:.6f}" mass="{p.torso_mass:.6f}"/>
      {head}{leg("right", -1.0)}{leg("left", 1.0)}
    </body>
  </worldbody>
  <actuator>
{chr(10).join(acts)}
  </actuator>
</mujoco>
"""
