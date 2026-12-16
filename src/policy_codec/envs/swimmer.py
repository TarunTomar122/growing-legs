"""Parameterized N-link planar swimmer (3 to 6 links) in a viscous fluid, as MuJoCo XML.

Root: slide x, slide y, hinge z on the head link (motion in the horizontal plane; no
floor and no contacts). Links trail the head along -x, joined by hinges about z, each
driven by a motor. Configurable link count, total length and per-link length ratios,
link radius, joint damping and armature, gear and the fluid (density, viscosity; MuJoCo's
inertia-box drag model, which MJX implements).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class SwimmerParams:
    n_links: int = 3
    total_len: float = 3.0
    ratios: tuple[float, ...] = ()    # per-link length fractions; empty = equal links
    radius: float = 0.1
    fluid_density: float = 4000.0
    viscosity: float = 0.1
    joint_damping: float = 0.0
    armature: float = 0.5             # rotor inertia; also keeps the float32 MJX chain well conditioned
    joint_range_deg: float = 100.0
    gear: float = 150.0
    timestep: float = 0.01
    action_repeat: int = 4

    def __post_init__(self):
        if not 3 <= self.n_links <= 6:
            raise ValueError(f"n_links {self.n_links} outside 3..6")
        if self.ratios and len(self.ratios) != self.n_links:
            raise ValueError("ratios must have n_links entries")

    def lengths(self) -> np.ndarray:
        r = np.asarray(self.ratios or np.ones(self.n_links), np.float64)
        return self.total_len * r / r.sum()

    @staticmethod
    def sample(rng: np.random.Generator) -> "SwimmerParams":
        n = int(rng.integers(3, 7))
        return SwimmerParams(
            n_links=n,
            total_len=float(rng.uniform(2.4, 3.6)),
            ratios=tuple(float(x) for x in rng.uniform(0.7, 1.3, n)),
            radius=float(rng.uniform(0.07, 0.13)),
            fluid_density=float(rng.uniform(2500.0, 5500.0)),
            viscosity=float(rng.uniform(0.05, 0.2)),
            joint_damping=float(rng.uniform(0.0, 1.0)),
            armature=float(rng.uniform(0.4, 0.8)),
            gear=float(rng.uniform(100.0, 200.0)),
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ratios"] = list(self.ratios)
        return d


def swimmer_xml(p: SwimmerParams, root_z: float = 0.0) -> str:
    L = p.lengths()
    r = p.radius
    # Head link spans [+0.5 L0, -0.5 L0] around the root so the root sits mid-head.
    inner = ""
    for i in range(p.n_links - 1, 0, -1):
        inner = f"""
<body name="link{i}" pos="{-L[i - 1] if i > 1 else -L[0] / 2:.6f} 0 0">
  <joint name="joint{i}" type="hinge" axis="0 0 1" range="{-p.joint_range_deg} {p.joint_range_deg}"/>
  <geom name="link{i}_geom" type="capsule" fromto="0 0 0 {-L[i]:.6f} 0 0" size="{r}"/>{inner}
</body>"""
    acts = [f'    <motor name="joint{i}_motor" joint="joint{i}" gear="{p.gear:.4f}" ctrlrange="-1 1"/>'
            for i in range(1, p.n_links)]
    return f"""<mujoco model="swimmer">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="{p.timestep}" density="{p.fluid_density}" viscosity="{p.viscosity}"/>
  <default>
    <joint limited="true" armature="{p.armature}" damping="{p.joint_damping}"/>
    <geom contype="0" conaffinity="0" density="1000"/>
  </default>
  <worldbody>
    <body name="link0" pos="0 0 {root_z:.6f}">
      <joint name="slider_x" type="slide" axis="1 0 0" limited="false" armature="0" damping="0"/>
      <joint name="slider_y" type="slide" axis="0 1 0" limited="false" armature="0" damping="0"/>
      <joint name="heading" type="hinge" axis="0 0 1" limited="false" armature="0" damping="0"/>
      <geom name="link0_geom" type="capsule" fromto="{L[0] / 2:.6f} 0 0 {-L[0] / 2:.6f} 0 0" size="{r}"/>{inner}
    </body>
  </worldbody>
  <actuator>
{chr(10).join(acts)}
  </actuator>
</mujoco>
"""
