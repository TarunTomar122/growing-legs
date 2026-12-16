"""Parameterized planar quadruped (HalfCheetah-like) as MuJoCo XML.

Root: slide x, slide z, hinge y on the spine. A hind leg hangs from the rear end of the
spine and a fore leg from the front end; each is thigh / shin / foot with hinges about
-y... +y (all ``0 1 0``). Configurable spine length and mass, head mass, fore and hind
segment scales (leg geometry), fore and hind gear (leverage), foot length and radius.
Only the two feet collide with the floor.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

# Nominal segment vectors (x, z) from each joint to the next, and joint ranges (rad).
_HIND = {"thigh": (0.16, -0.25), "shin": (-0.28, -0.14), "foot": (0.03, -0.19)}
_FORE = {"thigh": (-0.14, -0.24), "shin": (0.13, -0.18), "foot": (0.05, -0.14)}
_RANGE = {"bthigh": (-0.52, 1.05), "bshin": (-0.785, 0.785), "bfoot": (-0.4, 0.785),
          "fthigh": (-1.0, 0.7), "fshin": (-1.2, 0.87), "ffoot": (-0.5, 0.5)}
_GEAR = {"bthigh": 120.0, "bshin": 90.0, "bfoot": 60.0, "fthigh": 120.0, "fshin": 60.0, "ffoot": 30.0}


@dataclass(frozen=True)
class HalfCheetahParams:
    spine_len: float = 1.0
    spine_mass: float = 6.0           # kg
    head_mass: float = 1.0            # kg, at the front end of the spine
    hind_scale: float = 1.0           # hind leg segment scale
    fore_scale: float = 1.0
    hind_gear: float = 1.0            # hind leverage multiplier
    fore_gear: float = 1.0
    foot_scale: float = 1.0           # foot segment length multiplier
    foot_radius: float = 0.046
    damping_scale: float = 1.0       # damping = scale * stiffness / 40
    timestep: float = 0.01
    action_repeat: int = 5

    @staticmethod
    def sample(rng: np.random.Generator) -> "HalfCheetahParams":
        return HalfCheetahParams(
            spine_len=float(rng.uniform(0.8, 1.2)),
            spine_mass=float(rng.uniform(4.0, 9.0)),
            head_mass=float(rng.uniform(0.5, 2.0)),
            hind_scale=float(rng.uniform(0.8, 1.25)),
            fore_scale=float(rng.uniform(0.8, 1.25)),
            hind_gear=float(rng.uniform(0.75, 1.25)),
            fore_gear=float(rng.uniform(0.75, 1.25)),
            foot_scale=float(rng.uniform(0.7, 1.4)),
            foot_radius=float(rng.uniform(0.035, 0.06)),
            damping_scale=float(rng.uniform(0.5, 2.0)),
        )

    def to_dict(self) -> dict:
        return asdict(self)


def halfcheetah_xml(p: HalfCheetahParams, torso_z: float = 0.7) -> str:
    def spring(j: str) -> str:
        k = 2.0 * _GEAR[j]
        return f'stiffness="{k:.3f}" damping="{p.damping_scale * k / 40:.4f}"'

    def leg(prefix: str, hip_x: float, seg: dict, sc: float, gear_scale: float) -> tuple[str, list[str]]:
        f = lambda v: f"{v[0] * sc:.6f} 0 {v[1] * sc:.6f}"  # noqa: E731
        foot = (seg["foot"][0] * p.foot_scale, seg["foot"][1] * p.foot_scale)
        body = f"""
      <body name="{prefix}thigh" pos="{hip_x:.6f} 0 0">
        <joint name="{prefix}thigh" type="hinge" axis="0 1 0" {spring(prefix + 'thigh')} range="{_RANGE[prefix + 'thigh'][0]} {_RANGE[prefix + 'thigh'][1]}"/>
        <geom name="{prefix}thigh_geom" type="capsule" fromto="0 0 0 {f(seg['thigh'])}" size="0.046"/>
        <body name="{prefix}shin" pos="{f(seg['thigh'])}">
          <joint name="{prefix}shin" type="hinge" axis="0 1 0" {spring(prefix + 'shin')} range="{_RANGE[prefix + 'shin'][0]} {_RANGE[prefix + 'shin'][1]}"/>
          <geom name="{prefix}shin_geom" type="capsule" fromto="0 0 0 {f(seg['shin'])}" size="0.046"/>
          <body name="{prefix}foot" pos="{f(seg['shin'])}">
            <joint name="{prefix}foot" type="hinge" axis="0 1 0" {spring(prefix + 'foot')} range="{_RANGE[prefix + 'foot'][0]} {_RANGE[prefix + 'foot'][1]}"/>
            <geom name="{prefix}foot_geom" type="capsule" contype="1" fromto="0 0 0 {f(foot)}" size="{p.foot_radius:.6f}"/>
          </body>
        </body>
      </body>"""
        acts = [f'    <motor name="{prefix}{j}_motor" joint="{prefix}{j}" gear="{_GEAR[prefix + j] * gear_scale:.4f}" ctrlrange="-1 1"/>'
                for j in ("thigh", "shin", "foot")]
        return body, acts

    half = p.spine_len / 2
    hind, ah = leg("b", -half, _HIND, p.hind_scale, p.hind_gear)
    fore, af = leg("f", half, _FORE, p.fore_scale, p.fore_gear)
    return f"""<mujoco model="halfcheetah">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{p.timestep}" iterations="4" ls_iterations="8"/>
  <default>
    <joint limited="true" armature="0.1"/>
    <geom contype="0" conaffinity="0" condim="3" density="1000" friction="0.4 0.1 0.1"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="40 40 40" conaffinity="1" condim="3"/>
    <body name="torso" pos="0 0 {torso_z:.6f}">
      <joint name="rootx" type="slide" axis="1 0 0" limited="false" armature="0" damping="0" stiffness="0"/>
      <joint name="rootz" type="slide" axis="0 0 1" limited="false" armature="0" damping="0" stiffness="0"/>
      <joint name="rooty" type="hinge" axis="0 1 0" limited="false" armature="0" damping="0" stiffness="0"/>
      <geom name="torso_geom" type="capsule" fromto="{-half:.6f} 0 0 {half:.6f} 0 0" size="0.046" mass="{p.spine_mass:.6f}"/>
      <geom name="head_geom" type="capsule" fromto="{half:.6f} 0 0 {half + 0.17:.6f} 0 0.13" size="0.046" mass="{p.head_mass:.6f}"/>{hind}{fore}
    </body>
  </worldbody>
  <actuator>
{chr(10).join(ah + af)}
  </actuator>
</mujoco>
"""
