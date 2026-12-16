"""Parameterized serial arm (2 to 4 links), planar or "3D-light", as MuJoCo XML.

Fixed base (no free or slide root). Planar: every hinge about world z, so the arm moves
in the horizontal plane and gravity does no work. 3D-light: the base link carries a yaw
hinge (z) and a shoulder pitch hinge (y); every further hinge pitches about y, so the
fingertip reaches a 3D workspace against gravity. A jointless ``fingertip`` body marks
the end effector. Configurable link count and lengths, link radius (inertia), torque
limits (gear per joint, tapering distally), damping and armature. No contacts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ArmParams:
    n_links: int = 2
    planar: bool = True
    lengths: tuple[float, ...] = ()   # empty = 0.3 m per link
    radius: float = 0.02
    density: float = 1000.0
    gear: float = 4.0                 # proximal joint torque limit (N m)
    gear_taper: float = 0.75          # each distal joint: gear *= taper
    joint_damping: float = 0.2
    armature: float = 0.01
    timestep: float = 0.01
    action_repeat: int = 2

    def __post_init__(self):
        if not 2 <= self.n_links <= 4:
            raise ValueError(f"n_links {self.n_links} outside 2..4")
        if self.lengths and len(self.lengths) != self.n_links:
            raise ValueError("lengths must have n_links entries")

    def link_lengths(self) -> np.ndarray:
        return np.asarray(self.lengths or (0.3,) * self.n_links, np.float64)

    @staticmethod
    def sample(rng: np.random.Generator) -> "ArmParams":
        n = int(rng.integers(2, 5))
        planar = bool(rng.random() < 0.5)
        total = float(rng.uniform(0.5, 0.9))
        r = rng.uniform(0.6, 1.4, n)
        return ArmParams(
            n_links=n, planar=planar,
            lengths=tuple(float(x) for x in total * r / r.sum()),
            radius=float(rng.uniform(0.015, 0.03)),
            gear=float(rng.uniform(3.0, 8.0) * (1.0 if planar else 2.0)),
            gear_taper=float(rng.uniform(0.5, 0.9)),
            joint_damping=float(rng.uniform(0.05, 0.5)),
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["lengths"] = list(self.lengths)
        return d


def arm_xml(p: ArmParams, base_z: float = 0.0) -> str:
    L = p.link_lengths()
    pitch_axis = "0 0 1" if p.planar else "0 1 0"
    joints_per_link: list[list[tuple[str, str]]] = []
    for i in range(p.n_links):
        if i == 0:
            joints_per_link.append([("base_yaw", "0 0 1")] + ([] if p.planar else [("shoulder", "0 1 0")]))
        else:
            joints_per_link.append([(f"elbow{i}", pitch_axis)])
    tip = f"""
<body name="fingertip" pos="{L[-1]:.6f} 0 0">
  <geom name="fingertip_geom" type="sphere" size="{p.radius * 1.2:.6f}" mass="0.01"/>
</body>"""
    inner = tip
    for i in range(p.n_links - 1, -1, -1):
        js = "".join(f'\n  <joint name="{n}" type="hinge" axis="{ax}" range="-170 170"/>'
                     for n, ax in joints_per_link[i])
        pos = f"0 0 {base_z:.6f}" if i == 0 else f"{L[i - 1]:.6f} 0 0"
        inner = f"""
<body name="link{i}" pos="{pos}">{js}
  <geom name="link{i}_geom" type="capsule" fromto="0 0 0 {L[i]:.6f} 0 0" size="{p.radius}"/>{inner}
</body>"""
    names = [n for js in joints_per_link for n, _ in js]
    acts = [f'    <motor name="{n}_motor" joint="{n}" gear="{p.gear * p.gear_taper ** k:.4f}" ctrlrange="-1 1"/>'
            for k, n in enumerate(names)]
    return f"""<mujoco model="arm">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="{p.timestep}"/>
  <default>
    <joint limited="true" armature="{p.armature}" damping="{p.joint_damping}"/>
    <geom contype="0" conaffinity="0" density="{p.density}"/>
  </default>
  <worldbody>{inner}
  </worldbody>
  <actuator>
{chr(10).join(acts)}
  </actuator>
</mujoco>
"""
