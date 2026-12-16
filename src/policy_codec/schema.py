"""Typed artifacts: morphology graph G, port specs, policy theta, outcomes, rollout buffers.

Everything that crosses a process boundary is plain numpy + JSON-able dicts, so an
artifact can be loaded without JAX, Brax or a simulator. Semantics live in
``PortSpec``: no field of this module infers meaning from a dimension, an index
position or a robot name.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

SCHEMA_VERSION = "policy-codec/v1"

JOINT_TYPES = ("free", "ball", "slide", "hinge")
DIRECTIONS = ("obs", "act")
TARGET_KINDS = ("joint", "body", "world", "task")
FRAMES = ("world", "body", "joint", "heading")
# Observation quantities. Root-pose quantities come from free/slide/hinge root joints;
# task quantities are causal cues of the private reward program.
OBS_QUANTITIES = (
    "joint_pos", "joint_vel",              # hinge / slide coordinate and its rate
    "root_pos", "root_quat",               # free-joint position (world) and orientation (w,x,y,z)
    "root_lin_vel", "root_ang_vel",        # free-joint velocities (MuJoCo: linear world, angular body)
    "cmd_speed", "cmd_heading", "cmd_height", "phase_progress",
    "cmd_target", "cmd_target_err",        # reach: commanded fingertip target and target - fingertip
)
ACT_QUANTITIES = ("torque", "position_target", "velocity_target")


# ---------------------------------------------------------------- atomic io

def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return path


def atomic_write_json(path: str | Path, obj: Any) -> Path:
    return atomic_write_bytes(path, (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode())


def stable_hash(obj: Any) -> str:
    """SHA-256 of a canonical JSON encoding (floats via repr, so bitwise-faithful)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _f(x) -> list[float] | float:
    a = np.asarray(x, dtype=np.float64)
    return a.tolist()


# ---------------------------------------------------------------- morphology graph G

@dataclass(frozen=True)
class BodyNode:
    name: str
    parent: int                      # index into MorphologyGraph.bodies, -1 for the root
    local_pos: tuple[float, float, float]
    local_quat: tuple[float, float, float, float]  # w, x, y, z
    mass: float
    inertia: tuple[float, float, float]            # principal moments
    joints: tuple[int, ...] = ()     # indices into MorphologyGraph.joints, in kinematic order


@dataclass(frozen=True)
class JointSpec:
    name: str
    body: int                        # index of the child body this joint moves
    joint_type: str                  # one of JOINT_TYPES
    axis: tuple[float, float, float]  # in the body frame
    local_pos: tuple[float, float, float]
    limited: bool
    range: tuple[float, float]
    damping: float
    stiffness: float
    armature: float
    qpos_adr: int
    dof_adr: int

    def __post_init__(self):
        if self.joint_type not in JOINT_TYPES:
            raise ValueError(f"joint_type {self.joint_type!r} not in {JOINT_TYPES}")


@dataclass(frozen=True)
class PortSpec:
    """One scalar observation input or action output.

    ``address`` is how the environment fills an observation port, e.g. ("qpos", 7);
    it is bookkeeping derived from the XML and excluded from semantic identity.
    """

    name: str
    direction: str                   # "obs" | "act"
    quantity: str
    target_kind: str                 # "joint" | "body" | "world" | "task"
    target: str                      # joint/body name, "world" or a task-channel name
    frame: str                       # "world" | "body" | "joint" | "heading"
    axis: int = 0                    # component index within the quantity (x,y,z / w,x,y,z)
    scale: float = 1.0               # physical value = sign * scale * port value
    sign: float = 1.0
    order: int = 0                   # time derivative order (0 position, 1 velocity)
    bounds: tuple[float, float] = (-np.inf, np.inf)
    is_global: bool = False          # True when not attached to a body/joint
    units: str = ""
    gear: float = 0.0                # act ports: torque per unit control
    actuator_mode: str = ""          # act ports: "torque" | "position" | "velocity"
    address: tuple[str, int] | None = None

    def __post_init__(self):
        if self.direction not in DIRECTIONS:
            raise ValueError(f"direction {self.direction!r}")
        if self.target_kind not in TARGET_KINDS:
            raise ValueError(f"target_kind {self.target_kind!r}")
        if self.frame not in FRAMES:
            raise ValueError(f"frame {self.frame!r}")
        allowed = OBS_QUANTITIES if self.direction == "obs" else ACT_QUANTITIES
        if self.quantity not in allowed:
            raise ValueError(f"{self.direction} quantity {self.quantity!r} not in {allowed}")

    def semantic_key(self) -> tuple:
        return (self.direction, self.target_kind, self.target, self.quantity, self.frame, self.axis,
                self.order)

    def to_json(self) -> dict:
        d = asdict(self)
        d["bounds"] = [float(b) if np.isfinite(b) else None for b in self.bounds]
        d["address"] = list(self.address) if self.address is not None else None
        return d

    @staticmethod
    def from_json(d: dict) -> "PortSpec":
        d = dict(d)
        d["bounds"] = tuple(np.inf * (1 if i else -1) if b is None else float(b)
                            for i, b in enumerate(d["bounds"]))
        d["address"] = tuple(d["address"]) if d["address"] is not None else None
        return PortSpec(**d)


@dataclass(frozen=True)
class MorphologyGraph:
    """G: a rooted body/joint tree with typed observation and action ports."""

    family: str
    bodies: tuple[BodyNode, ...]
    joints: tuple[JointSpec, ...]
    obs_ports: tuple[PortSpec, ...]
    act_ports: tuple[PortSpec, ...]
    timestep: float
    action_repeat: int
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    params: dict = field(default_factory=dict)   # generator parameters (provenance only)

    @property
    def obs_dim(self) -> int:
        return len(self.obs_ports)

    @property
    def act_dim(self) -> int:
        return len(self.act_ports)

    @property
    def control_dt(self) -> float:
        return self.timestep * self.action_repeat

    def to_json(self) -> dict:
        return {
            "family": self.family,
            "bodies": [asdict(b) for b in self.bodies],
            "joints": [asdict(j) for j in self.joints],
            "obs_ports": [p.to_json() for p in self.obs_ports],
            "act_ports": [p.to_json() for p in self.act_ports],
            "timestep": self.timestep,
            "action_repeat": self.action_repeat,
            "gravity": list(self.gravity),
            "params": self.params,
        }

    @staticmethod
    def from_json(d: dict) -> "MorphologyGraph":
        def tup(obj, cls):
            kw = {}
            for f in fields(cls):
                v = obj[f.name]
                kw[f.name] = tuple(v) if isinstance(v, list) else v
            return cls(**kw)

        return MorphologyGraph(
            family=d["family"],
            bodies=tuple(tup(b, BodyNode) for b in d["bodies"]),
            joints=tuple(tup(j, JointSpec) for j in d["joints"]),
            obs_ports=tuple(PortSpec.from_json(p) for p in d["obs_ports"]),
            act_ports=tuple(PortSpec.from_json(p) for p in d["act_ports"]),
            timestep=float(d["timestep"]),
            action_repeat=int(d["action_repeat"]),
            gravity=tuple(d["gravity"]),
            params=d.get("params", {}),
        )

    def canonical_order(self) -> tuple[np.ndarray, np.ndarray]:
        """Permutations sorting obs/act ports by semantic key (order-free identity)."""
        po = sorted(range(self.obs_dim), key=lambda i: self.obs_ports[i].semantic_key())
        pa = sorted(range(self.act_dim), key=lambda i: self.act_ports[i].semantic_key())
        return np.asarray(po), np.asarray(pa)

    def permute_ports(self, obs_perm: Sequence[int], act_perm: Sequence[int]) -> "MorphologyGraph":
        """New port order: new port k = old port perm[k]."""
        return replace(self, obs_ports=tuple(self.obs_ports[i] for i in obs_perm),
                       act_ports=tuple(self.act_ports[i] for i in act_perm))

    def identity(self) -> str:
        """Hash invariant to port order; excludes env addresses and provenance params."""
        po, pa = self.canonical_order()
        d = self.to_json()
        d.pop("params")
        strip = lambda p: {k: v for k, v in p.items() if k != "address"}  # noqa: E731
        d["obs_ports"] = [strip(d["obs_ports"][i]) for i in po]
        d["act_ports"] = [strip(d["act_ports"][i]) for i in pa]
        return stable_hash(d)


# ---------------------------------------------------------------- policy artifact theta

@dataclass
class ObsNormalizer:
    """x_norm = (x - mean) / denom, optionally clipped to [-clip, clip] per port.

    ``denom`` is the *effective* denominator (Brax: sqrt(var + std_eps) clamped), so
    eps placement is already resolved; ``eps_placement`` records where it was.
    """

    mean: np.ndarray
    denom: np.ndarray
    clip: np.ndarray | None = None
    eps: float = 0.0
    eps_placement: str = "inside_sqrt"


@dataclass
class PolicyArtifact:
    """theta: typed 2-hidden-layer tanh MLP executing on physical observations.

    Execution graph (``ops``):
      [clip(normalize(x))] -> W1 -> tanh -> W2 -> tanh -> W3 -> output_transform
    When ``normalizer`` is None the normalizer has been folded into W1/b1 exactly.
    """

    weights: list[np.ndarray]        # [W1 (H1,obs), W2 (H2,H1), W3 (act,H2)]
    biases: list[np.ndarray]
    graph: MorphologyGraph
    normalizer: ObsNormalizer | None = None
    activation: str = "tanh"
    output_transform: str = "tanh"   # deterministic action = tanh(mean) (Brax NormalTanh mode)
    dist_head: dict | None = None    # {"W": (act,H2), "b": (act,), "transform": ...} distributional track
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        W1, W2, W3 = self.weights
        if W1.shape[1] != self.graph.obs_dim or W3.shape[0] != self.graph.act_dim:
            raise ValueError(f"W shapes {W1.shape}/{W3.shape} vs G obs={self.graph.obs_dim} "
                             f"act={self.graph.act_dim}")
        if W2.shape != (W2.shape[0], W1.shape[0]) or W3.shape[1] != W2.shape[0]:
            raise ValueError("inconsistent hidden widths")
        if self.activation != "tanh":
            raise ValueError("only tanh actors are supported in v1")

    @property
    def widths(self) -> tuple[int, int]:
        return self.weights[0].shape[0], self.weights[1].shape[0]

    @property
    def ops(self) -> list[str]:
        pre = []
        if self.normalizer is not None:
            pre.append("normalize")
            if self.normalizer.clip is not None:
                pre.append("clip")
        return pre + ["linear", self.activation, "linear", self.activation, "linear",
                      self.output_transform]

    # -- normalizer folding -------------------------------------------------
    def fold_normalizer(self) -> "PolicyArtifact":
        """W1' = W1 diag(1/d), b1' = b1 - W1' mu, computed and stored in float64.

        Refuses when a clip operator is present. Float64 storage keeps the fold exact even
        when tiny denominators (near-constant training inputs) make b1' a large cancellation;
        ``meta['fold_condition']`` records max|W1'| for auditing float32 deployment.
        """
        if self.normalizer is None:
            return self
        if self.normalizer.clip is not None:
            raise ValueError("cannot fold a normalizer through a clip operator; keep it typed")
        W1 = self.weights[0].astype(np.float64)
        mu = self.normalizer.mean.astype(np.float64)
        d = self.normalizer.denom.astype(np.float64)
        W1f = W1 / d[None, :]
        b1f = self.biases[0].astype(np.float64) - W1f @ mu
        meta = dict(self.meta, folded_normalizer={"mean": _f(mu), "denom": _f(d),
                                                  "eps": self.normalizer.eps,
                                                  "eps_placement": self.normalizer.eps_placement},
                    fold_condition=float(np.abs(W1f).max()))
        return replace(self, weights=[W1f] + [w.astype(np.float64) for w in self.weights[1:]],
                       biases=[b1f] + [b.astype(np.float64) for b in self.biases[1:]],
                       normalizer=None, meta=meta)

    # -- port permutation / canonical form -----------------------------------
    def permute_ports(self, obs_perm: Sequence[int], act_perm: Sequence[int]) -> "PolicyArtifact":
        po, pa = np.asarray(obs_perm), np.asarray(act_perm)
        W1, W2, W3 = self.weights
        b1, b2, b3 = self.biases
        norm = self.normalizer
        if norm is not None:
            norm = ObsNormalizer(norm.mean[po], norm.denom[po],
                                 None if norm.clip is None else norm.clip[po], norm.eps,
                                 norm.eps_placement)
        dist = None
        if self.dist_head is not None:
            dist = dict(self.dist_head, W=self.dist_head["W"][pa], b=self.dist_head["b"][pa])
        return replace(self, weights=[W1[:, po], W2, W3[pa]], biases=[b1, b2, b3[pa]],
                       graph=self.graph.permute_ports(po, pa), normalizer=norm, dist_head=dist)

    def canonicalize_ports(self) -> "PolicyArtifact":
        po, pa = self.graph.canonical_order()
        return self.permute_ports(po, pa)

    def identity(self) -> str:
        """Hash of the port-canonical artifact: graph identity + exact weight bytes."""
        c = self.canonicalize_ports()
        h = hashlib.sha256(c.graph.identity().encode())
        for a in c.weights + c.biases:
            h.update(np.ascontiguousarray(a).tobytes())
        if c.normalizer is not None:
            for a in (c.normalizer.mean, c.normalizer.denom):
                h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()

    # -- execution ------------------------------------------------------------
    def to_torch(self, dtype=torch.float32) -> "PolicyMLP":
        return PolicyMLP.from_artifact(self, dtype=dtype)

    def act_numpy(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)
        if self.normalizer is not None:
            x = (x - self.normalizer.mean) / self.normalizer.denom
            if self.normalizer.clip is not None:
                x = np.clip(x, -self.normalizer.clip, self.normalizer.clip)
        W1, W2, W3 = (w.astype(np.float64) for w in self.weights)
        b1, b2, b3 = (b.astype(np.float64) for b in self.biases)
        h = np.tanh(x @ W1.T + b1)
        h = np.tanh(h @ W2.T + b2)
        y = h @ W3.T + b3
        return np.tanh(y) if self.output_transform == "tanh" else y

    # -- serialization --------------------------------------------------------
    def to_dict(self) -> dict:
        n = self.normalizer
        return {
            "format": SCHEMA_VERSION + "/policy",
            "weights": [torch.from_numpy(np.array(w)) for w in self.weights],
            "biases": [torch.from_numpy(np.array(b)) for b in self.biases],
            "graph": self.graph.to_json(),
            "normalizer": None if n is None else {
                "mean": torch.from_numpy(np.array(n.mean)), "denom": torch.from_numpy(np.array(n.denom)),
                "clip": None if n.clip is None else torch.from_numpy(np.array(n.clip)),
                "eps": n.eps, "eps_placement": n.eps_placement},
            "activation": self.activation,
            "output_transform": self.output_transform,
            "ops": self.ops,
            "dist_head": None if self.dist_head is None else {
                k: (torch.from_numpy(np.array(v)) if isinstance(v, np.ndarray) else v)
                for k, v in self.dist_head.items()},
            "meta": self.meta,
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        torch.save(self.to_dict(), tmp)
        os.replace(tmp, path)
        return path

    @staticmethod
    def load(path: str | Path) -> "PolicyArtifact":
        d = torch.load(path, map_location="cpu", weights_only=False)
        if d.get("format") != SCHEMA_VERSION + "/policy":
            raise ValueError(f"unknown format {d.get('format')!r}")
        n = d["normalizer"]
        norm = None if n is None else ObsNormalizer(
            n["mean"].numpy(), n["denom"].numpy(), None if n["clip"] is None else n["clip"].numpy(),
            n["eps"], n["eps_placement"])
        dist = None if d["dist_head"] is None else {
            k: (v.numpy() if isinstance(v, torch.Tensor) else v) for k, v in d["dist_head"].items()}
        return PolicyArtifact(
            weights=[w.numpy() for w in d["weights"]], biases=[b.numpy() for b in d["biases"]],
            graph=MorphologyGraph.from_json(d["graph"]), normalizer=norm,
            activation=d["activation"], output_transform=d["output_transform"],
            dist_head=dist, meta=d["meta"])


class PolicyMLP(nn.Module):
    """Standalone PyTorch actor: physical obs -> bounded action, no simulator/JAX needed."""

    def __init__(self, obs_dim: int, act_dim: int, widths: tuple[int, int] = (64, 64),
                 output_transform: str = "tanh"):
        super().__init__()
        self.l1 = nn.Linear(obs_dim, widths[0])
        self.l2 = nn.Linear(widths[0], widths[1])
        self.l3 = nn.Linear(widths[1], act_dim)
        self.output_transform = output_transform
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_denom", torch.ones(obs_dim))
        self.register_buffer("obs_clip", torch.full((obs_dim,), float("inf")))

    @staticmethod
    def from_artifact(art: PolicyArtifact, dtype=torch.float32) -> "PolicyMLP":
        m = PolicyMLP(art.graph.obs_dim, art.graph.act_dim, art.widths, art.output_transform).to(dtype)
        with torch.no_grad():  # cast first so float64 artifacts are copied without rounding
            for lin, W, b in zip((m.l1, m.l2, m.l3), art.weights, art.biases):
                lin.weight.copy_(torch.from_numpy(np.asarray(W, np.float64)))
                lin.bias.copy_(torch.from_numpy(np.asarray(b, np.float64)))
            if art.normalizer is not None:
                m.obs_mean.copy_(torch.from_numpy(np.asarray(art.normalizer.mean, np.float64)))
                m.obs_denom.copy_(torch.from_numpy(np.asarray(art.normalizer.denom, np.float64)))
                if art.normalizer.clip is not None:
                    m.obs_clip.copy_(torch.from_numpy(np.asarray(art.normalizer.clip, np.float64)))
        return m.eval()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = (obs - self.obs_mean) / self.obs_denom
        x = torch.maximum(torch.minimum(x, self.obs_clip), -self.obs_clip)
        h = torch.tanh(self.l1(x))
        h = torch.tanh(self.l2(h))
        y = self.l3(h)
        return torch.tanh(y) if self.output_transform == "tanh" else y


# ---------------------------------------------------------------- outcome descriptors

OUTCOME_FIELDS = ("mean_speed", "heading_rad", "turn_rate", "energy_per_meter",
                  "mean_torso_height", "contact_duty", "survival_frac", "task_return",
                  "disturbance_recovery", "target_error")


@dataclass
class OutcomeDescriptors:
    """y_behavior: body-independent physical outcome summary of one checkpoint.

    Units: m/s, rad (world yaw of mean horizontal velocity), rad/s, J/m, m, fraction,
    fraction, task return (program units), fraction, m (mean fingertip-to-target
    distance). ``valid[k]`` is False where the quantity is undefined for this body
    (heading for a planar hopper, contact duty for a swimmer or an arm, root speed for a
    fixed-base arm, target error for every locomotion body).
    """

    values: dict[str, float]
    valid: dict[str, bool]
    n_episodes: int = 0
    n_steps: int = 0

    def __post_init__(self):
        for k in OUTCOME_FIELDS:
            self.values.setdefault(k, float("nan"))
            self.valid.setdefault(k, False)
        for k in OUTCOME_FIELDS:
            if self.valid[k] and not np.isfinite(self.values[k]):
                self.valid[k] = False

    def vector(self) -> tuple[np.ndarray, np.ndarray]:
        v = np.array([self.values[k] for k in OUTCOME_FIELDS], dtype=np.float64)
        m = np.array([self.valid[k] for k in OUTCOME_FIELDS], dtype=bool)
        return np.where(m, v, 0.0), m

    def to_json(self) -> dict:
        return {"values": {k: (float(v) if np.isfinite(v) else None) for k, v in self.values.items()},
                "valid": self.valid, "n_episodes": self.n_episodes, "n_steps": self.n_steps}

    @staticmethod
    def from_json(d: dict) -> "OutcomeDescriptors":
        return OutcomeDescriptors({k: (np.nan if v is None else v) for k, v in d["values"].items()},
                                  dict(d["valid"]), d["n_episodes"], d["n_steps"])


# ---------------------------------------------------------------- rollout buffer

@dataclass
class RolloutBuffer:
    """Teacher-occupancy states with normalized deterministic teacher action means.

    obs: (N, obs_dim) physical units in G port order; act_mean: (N, act_dim) in [-1, 1]
    (fraction of actuator half-range); episode_id: (N,); t: (N,) step within episode.
    """

    obs: np.ndarray
    act_mean: np.ndarray
    episode_id: np.ndarray
    t: np.ndarray
    policy_id: str
    lineage_id: str
    checkpoint_tag: str = "final"

    def __post_init__(self):
        n = len(self.obs)
        if not (len(self.act_mean) == len(self.episode_id) == len(self.t) == n):
            raise ValueError("ragged rollout buffer")

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, obs=self.obs.astype(np.float32),
                            act_mean=self.act_mean.astype(np.float32),
                            episode_id=self.episode_id.astype(np.int32), t=self.t.astype(np.int32),
                            policy_id=self.policy_id, lineage_id=self.lineage_id,
                            checkpoint_tag=self.checkpoint_tag, format=SCHEMA_VERSION + "/rollout")
        os.replace(tmp, path)
        return path

    @staticmethod
    def load(path: str | Path) -> "RolloutBuffer":
        z = np.load(path, allow_pickle=False)
        return RolloutBuffer(z["obs"], z["act_mean"], z["episode_id"], z["t"],
                             str(z["policy_id"]), str(z["lineage_id"]), str(z["checkpoint_tag"]))
