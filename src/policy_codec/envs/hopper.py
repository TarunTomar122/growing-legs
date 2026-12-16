"""Parameterized planar one-leg hopper as MuJoCo XML.

Root: slide x, slide z, hinge y on the torso (Brax convention, all at the torso
origin). Configurable joint springs/damping, shaft (leg) length, thigh length and
foot shape (capsule or box). Only the foot collides with the floor.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class HopperParams:
    torso_len: float = 0.4
    thigh_len: float = 0.45
    shaft_len: float = 0.5            # leg (shank) length
    foot_len: float = 0.39
    foot_radius: float = 0.06
    foot_shape: str = "capsule"       # "capsule" | "box"
    joint_stiffness: float = 0.0      # passive spring on thigh/leg/foot (N m / rad)
    joint_damping: float = 1.0
    torso_density_scale: float = 1.0
    gear: float = 200.0
    timestep: float = 0.002
    action_repeat: int = 4

    @staticmethod
    def sample(rng: np.random.Generator) -> "HopperParams":
        return HopperParams(
            torso_len=float(rng.uniform(0.3, 0.5)),
            thigh_len=float(rng.uniform(0.35, 0.55)),
            shaft_len=float(rng.uniform(0.35, 0.65)),
            foot_len=float(rng.uniform(0.3, 0.5)),
            foot_shape=str(rng.choice(["capsule", "box"])),
            joint_stiffness=float(rng.choice([0.0, rng.uniform(2.0, 20.0)])),
            joint_damping=float(rng.uniform(0.5, 3.0)),
            torso_density_scale=float(rng.uniform(0.7, 1.4)),
        )

    def to_dict(self) -> dict:
        return asdict(self)


def hopper_xml(p: HopperParams, torso_z: float = 1.25) -> str:
    th, sh, fl, fr = p.thigh_len, p.shaft_len, p.foot_len, p.foot_radius
    if p.foot_shape == "capsule":
        foot = (f'<geom name="foot_geom" type="capsule" contype="1" size="{fr} {fl / 2:.6f}" '
                f'pos="{fl / 6:.6f} 0 0" quat="0.707107 0 -0.707107 0" friction="2 0.005 0.0001"/>')
    elif p.foot_shape == "box":
        foot = (f'<geom name="foot_geom" type="box" contype="1" size="{fl / 2 + fr:.6f} {fr} {fr * 0.75:.6f}" '
                f'pos="{fl / 6:.6f} 0 0" friction="2 0.005 0.0001"/>')
    else:
        raise ValueError(f"foot_shape {p.foot_shape!r}")
    return f"""<mujoco model="hopper">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{p.timestep}" iterations="4" ls_iterations="8"/>
  <default>
    <joint limited="true" armature="1" damping="{p.joint_damping}" stiffness="{p.joint_stiffness}"/>
    <geom contype="0" conaffinity="0" condim="3" solimp="0.8 0.8 0.01" margin="0.001" density="1000"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="20 20 0.125" conaffinity="1" condim="3"/>
    <body name="torso" pos="0 0 {torso_z:.6f}">
      <joint name="rootx" type="slide" axis="1 0 0" limited="false" armature="0" damping="0" stiffness="0"/>
      <joint name="rootz" type="slide" axis="0 0 1" limited="false" armature="0" damping="0" stiffness="0"/>
      <joint name="rooty" type="hinge" axis="0 1 0" limited="false" armature="0" damping="0" stiffness="0"/>
      <geom name="torso_geom" type="capsule" size="0.05 {p.torso_len / 2:.6f}" density="{1000 * p.torso_density_scale:.3f}" friction="0.9 0.005 0.0001"/>
      <body name="thigh" pos="0 0 {-p.torso_len / 2:.6f}">
        <joint name="thigh_joint" type="hinge" axis="0 -1 0" range="-2.61799 0"/>
        <geom name="thigh_geom" type="capsule" size="0.05 {th / 2:.6f}" pos="0 0 {-th / 2:.6f}" friction="0.9 0.005 0.0001"/>
        <body name="leg" pos="0 0 {-th:.6f}">
          <joint name="leg_joint" type="hinge" axis="0 -1 0" range="-2.61799 0"/>
          <geom name="leg_geom" type="capsule" size="0.04 {sh / 2:.6f}" pos="0 0 {-sh / 2:.6f}" friction="0.9 0.005 0.0001"/>
          <body name="foot" pos="0 0 {-sh:.6f}">
            <joint name="foot_joint" type="hinge" axis="0 -1 0" range="-0.785398 0.785398"/>
            {foot}
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="thigh_motor" joint="thigh_joint" gear="{p.gear}" ctrlrange="-1 1"/>
    <motor name="leg_motor" joint="leg_joint" gear="{p.gear}" ctrlrange="-1 1"/>
    <motor name="foot_motor" joint="foot_joint" gear="{p.gear}" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""
