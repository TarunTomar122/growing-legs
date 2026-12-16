"""Zero-learning relational Jacobian screen of general_zoo_v1: is the regime readable from an actor's weights?

Four fixed feature maps (no fitted parameter anywhere) are compared before any encoder is trained:

  A  relational gain spectrum at 64 probes of the actor's own standardized input space, pooled normalizer statistics
     and pre-tanh logits
  B  the pooled normalizer statistics of A alone
  C  the gain spectrum and logits at one physical probe bank per body, through the folded actor; no (mu, sigma)
  D  weight and bias norms (sanity check)

What a feature map may read: the actor's weight arrays (``actor_raw.npz``, ``actor_folded.npz``) and its body's nominal
public graph ``G``; Arm C also uses the nominal standing posture of the body. No simulator is stepped, no state recorded
by an actor is read, and regime labels / returns enter only the metrics.

Conventions
-----------
* The zoo's actor is ``tanh(u)``, ``u = W3 tanh(W2 tanh(W1 x + b1) + b2) + b3``, ``x = (s - mu) / sigma``. Its normalizer
  has NO clip (``ObsNormalizer.clip is None``), so none is applied here.
* Signed quantities are expressed in body-independent directions. Port ``sign`` / ``scale`` are applied first; they are
  all 1 in this zoo although Walker's and HalfCheetah's hinge axes point in opposite directions, so each limb joint
  also gets a direction from the geometry in ``G``: positive moves the limb's tip towards +x.
* ``|xi| <= 1`` is per coordinate: no probe leaves one standard deviation of what the actor visited in any port.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import binomtest, qmc

from . import general_zoo_env as E
from . import general_zoo_train as T
from .schema import MorphologyGraph, atomic_write_bytes, atomic_write_json

KIND = "general_zoo_v1_encoder_screen"
K_PROBES = 64
SATURATED = 0.95
OBS_GROUPS = ("qpos", "qvel", "torso_z", "torso_orient", "torso_linvel_x", "torso_linvel_other", "torso_angvel")
JOINT_RELATIONS = ("same_joint_qpos", "same_joint_qvel", "same_limb_other_qpos", "same_limb_other_qvel",
                   "other_limb_qpos", "other_limb_qvel")
TORSO_RELATIONS = ("torso_z", "torso_orient", "torso_linvel_x", "torso_linvel_other", "torso_angvel")
RELATIONS = JOINT_RELATIONS + TORSO_RELATIONS + ("other_obs",)
POOLED_RELATIONS = RELATIONS[:-1]         # ``other_obs`` is a fallback that no body of this zoo uses
ROLES = ("proximal", "mid", "distal")
STATS = ("mean", "abs", "probe_std")
ARMS = {"A": "relational gains + logits at natural probes + normalizer", "B": "normalizer statistics only",
        "C": "relational gains + logits at shared physical probes, no normalizer", "D": "weight norms"}

# Physical probe half-widths (Arm C), in rad and in the body's units h0, v0 = sqrt(g h0), 1 / t0. A quaternion component
# is half a tilt angle.
PHYS_WIDTH = {"qpos": 0.3, "qvel": 1.0, "torso_z": 0.1, "torso_orient": 0.2, "torso_linvel_x": 0.5,
              "torso_linvel_other": 0.25, "torso_angvel": 0.5}

ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
SIGNIFICANCE = 0.05
NORMALIZER_MARGIN = 0.05                  # A must beat B by more than this (cross-body top-1) to credit J and u
MIN_REGIMES_FOR_VERDICT = 6
VERDICTS = ("GO_AUTOENCODER", "NORMALIZER_IS_SIGNAL", "BUILD_PROBE_GENERATOR", "BODY_SPECIFIC_ONLY", "PILOT_DIAGNOSTIC")


# ---------------------------------------------------------------- analytic forward pass and Jacobian

def mlp_logits_and_jacobian(w: dict, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``u`` (K, act) and ``du/dx`` (K, act, obs) of the two-hidden-layer tanh MLP ``w`` at the rows of ``x``."""
    h1 = np.tanh(x @ w["W1"].T + w["b1"])
    h2 = np.tanh(h1 @ w["W2"].T + w["b2"])
    back = ((w["W3"][None] * (1 - h2**2)[:, None]) @ w["W2"]) * (1 - h1**2)[:, None]
    return h2 @ w["W3"].T + w["b3"], back @ w["W1"]


# ---------------------------------------------------------------- what the public graph says about the ports

@dataclass(frozen=True)
class BodyPorts:
    """Typed view of a body's ports, derived from ``G`` alone."""

    obs_group: np.ndarray        # (obs,) one of OBS_GROUPS or "other"
    relation: np.ndarray         # (act, obs) one of RELATIONS
    role: np.ndarray             # (act,) one of ROLES
    obs_dir: np.ndarray          # (obs,) +-1: port direction -> canonical direction
    obs_scale: np.ndarray        # (obs,) |physical value / port value|
    obs_unit: np.ndarray         # (obs,) physical size of one body unit
    act_dir: np.ndarray          # (act,)
    gear: np.ndarray             # (act,) torque per unit control
    axis_ports: dict             # "vx" | "omega" | "z" -> obs index
    quat_ports: np.ndarray       # obs indices of a root quaternion (empty on planar bodies)
    canonical_obs: np.ndarray    # port-order-free ordering of the obs ports

    @property
    def obs_dim(self) -> int:
        return len(self.obs_group)


def _limb_geometry(g: MorphologyGraph) -> tuple[dict, dict, dict]:
    """Per limb-joint name: limb id (child of the root), rank (0 = closest to the root) and forward direction.

    The direction is the sign of d(tip x)/dq at the joint angle closest to zero within its range. The tip is the limb's
    deepest body, extended by its own link offset because ``G`` stores no end point for a leaf."""
    pos, rot, frames, limb, depth = {}, {}, {}, {}, {}
    for i, b in enumerate(g.bodies):
        if b.parent < 0:
            pos[i], rot[i], limb[i], depth[i] = np.zeros(3), Rotation.identity(), None, 0
            continue
        if b.parent >= i:
            raise ValueError("bodies are not in topological order")
        limb[i], depth[i] = (i if depth[b.parent] == 0 else limb[b.parent]), depth[b.parent] + 1
        R = rot[b.parent] * Rotation.from_quat(np.roll(b.local_quat, -1))
        p = pos[b.parent] + rot[b.parent].apply(b.local_pos)
        for j in (g.joints[k] for k in b.joints):
            if j.joint_type != "hinge":
                raise ValueError(f"limb joint {j.name} is a {j.joint_type}")
            anchor, axis = p + R.apply(j.local_pos), R.apply(j.axis)
            R = R * Rotation.from_rotvec(np.asarray(j.axis) * (np.clip(0.0, *j.range) if j.limited else 0.0))
            p = anchor - R.apply(j.local_pos)
            frames[j.name] = (i, anchor, axis)
        pos[i], rot[i] = p, R
    tips = {}
    for i in (i for i in limb if limb[i] is not None):
        if limb[i] not in tips or depth[i] > depth[tips[limb[i]]]:
            tips[limb[i]] = i
    tip = {l: pos[i] + rot[i].apply(g.bodies[i].local_pos) for l, i in tips.items()}
    ids, order, forward = {}, {}, {}
    for name, (i, anchor, axis) in frames.items():               # topological, so ranks count from the root outwards
        ids[name], order[name] = limb[i], sum(v == limb[i] for v in ids.values())
        dx = float(np.cross(axis, tip[limb[i]] - anchor)[0])
        forward[name] = -1.0 if dx < -1e-9 else 1.0
    return ids, order, forward


def body_ports(g: MorphologyGraph) -> BodyPorts:
    joints = {j.name: j for j in g.joints}
    limb, order, forward = _limb_geometry(g)
    h0 = float(g.params["nominal_height"])
    v0, t0 = np.sqrt(E.G0 * h0), np.sqrt(h0 / E.G0)
    unit = {"qpos": 1.0, "qvel": 1 / t0, "torso_z": h0, "torso_orient": 1.0, "torso_linvel_x": v0,
            "torso_linvel_other": v0, "torso_angvel": 1 / t0, "other": 1.0}
    group, obs_dir, axes = [], [], {}
    for k, p in enumerate(g.obs_ports):
        kind, direction, vel = "other", 1.0, p.order == 1 or p.quantity.endswith("_vel")
        if p.target in limb and p.quantity in ("joint_pos", "joint_vel"):
            kind, direction = ("qvel" if vel else "qpos"), forward[p.target]
        elif p.quantity in ("joint_pos", "joint_vel"):           # planar root: slides x, z and a pitch hinge
            j = joints[p.target]
            a = int(np.argmax(np.abs(j.axis)))
            direction = float(np.sign(j.axis[a]))
            if j.joint_type == "hinge":
                kind = "torso_angvel" if vel else "torso_orient"
                axes.update({"omega": k} if vel else {})
            elif vel:
                kind = "torso_linvel_x" if a == 0 else "torso_linvel_other"
            elif a == 2:
                kind = "torso_z"
        elif p.quantity == "root_pos" and p.axis == 2:
            kind = "torso_z"
        elif p.quantity == "root_quat":
            kind = "torso_orient"
        elif p.quantity == "root_lin_vel":
            kind = "torso_linvel_x" if p.axis == 0 else "torso_linvel_other"
        elif p.quantity == "root_ang_vel":
            kind = "torso_angvel"
            axes.update({"omega": k} if p.axis == 1 else {})     # pitch rate, the one axis every body has
        axes.update({"torso_linvel_x": {"vx": k}, "torso_z": {"z": k}}.get(kind, {}))
        group.append(kind)
        obs_dir.append(direction * np.sign(p.sign * p.scale))
    roles, act_dir = [], []
    for p in g.act_ports:
        last = max(order[n] for n in limb if limb[n] == limb[p.target])
        roles.append("proximal" if order[p.target] == 0 else "distal" if order[p.target] == last else "mid")
        act_dir.append(forward[p.target] * np.sign(p.sign * p.scale))

    def relation(a, o, kind):
        if kind not in ("qpos", "qvel"):
            return "other_obs" if kind == "other" else kind
        where = "same_joint" if a == o else "same_limb_other" if limb[a] == limb[o] else "other_limb"
        return f"{where}_{kind}"

    rel = np.array([[relation(a.target, o.target, k) for o, k in zip(g.obs_ports, group)] for a in g.act_ports])
    missing = sorted(set(POOLED_RELATIONS) - set(rel.ravel())) + sorted({"vx", "omega", "z"} - set(axes))
    if missing:
        raise ValueError(f"{g.family}: the graph has no port for {missing}")
    return BodyPorts(obs_group=np.array(group), relation=rel, role=np.array(roles), obs_dir=np.array(obs_dir),
                     obs_scale=np.array([abs(p.scale) for p in g.obs_ports]), obs_unit=np.array([unit[k] for k in group]),
                     act_dir=np.array(act_dir), gear=np.array([p.gear * abs(p.scale) for p in g.act_ports]),
                     axis_ports=axes, canonical_obs=g.canonical_order()[0],
                     quat_ports=np.array([k for k, p in enumerate(g.obs_ports) if p.quantity == "root_quat"], int))


# ---------------------------------------------------------------- probe banks

def natural_probe_bank(b: BodyPorts) -> np.ndarray:
    """(64, obs) standardized probes: the mean state, +-0.5 / +-1 sweeps of six typed groups, +-0.25 / +-0.75 sweeps of
    forward speed, pitch rate and height alone, and 27 scrambled Sobol points of the unit box (fixed seed)."""
    rows = [np.zeros(b.obs_dim)]
    for kinds in (("qpos",), ("qvel",), ("torso_linvel_x", "torso_linvel_other"), ("torso_angvel",), ("torso_z",),
                  ("torso_orient",)):
        rows += [a * np.isin(b.obs_group, kinds) for a in (-1.0, -0.5, 0.5, 1.0)]
    for name in ("vx", "omega", "z"):
        rows += [a * (np.arange(b.obs_dim) == b.axis_ports[name]) for a in (-0.75, -0.25, 0.25, 0.75)]
    fill = np.zeros((K_PROBES - len(rows), b.obs_dim))
    fill[:, b.canonical_obs] = 2 * qmc.Sobol(b.obs_dim, scramble=True, seed=0).random_base2(5)[:len(fill)] - 1
    return np.concatenate([rows, fill]) * b.obs_dir


def physical_probe_bank(b: BodyPorts, home_obs: np.ndarray) -> np.ndarray:
    """(64, obs) observations around the nominal standing posture at rest: the same pattern with fixed physical widths."""
    width = np.array([PHYS_WIDTH.get(k, 0.0) for k in b.obs_group]) * b.obs_unit
    width[b.quat_ports] /= 2
    s = home_obs + natural_probe_bank(b) * width / b.obs_scale
    if len(b.quat_ports):
        s[:, b.quat_ports] /= np.linalg.norm(s[:, b.quat_ports], axis=1, keepdims=True)
    return s


def nominal_home_obs(family: str) -> np.ndarray:
    n = E.nominal_body(family)
    return np.concatenate([n.home, np.zeros(n.model.nv)])[n.obs_index]


# ---------------------------------------------------------------- features

def _pool(values: np.ndarray) -> list[float]:
    """Mean, mean magnitude and variation over probes (averaged over entries) of (K, entries)."""
    return [values.mean(), np.abs(values).mean(), values.std(0).mean()]


def _gain_and_logit_features(b: BodyPorts, u: np.ndarray, J: np.ndarray) -> dict[str, float]:
    """``u``, ``J`` in port directions; ``J`` per standard deviation (Arm A) or per body unit (Arm C)."""
    gamma = J * (b.gear * b.act_dir)[:, None] * b.obs_dir
    hip = (b.role == "proximal")[:, None]
    out = {f"gain/{r}/{s}": v for r in POOLED_RELATIONS for s, v in zip(STATS, _pool(gamma[:, b.relation == r]))}
    out |= {f"gain_hip/{r}/{s}": v for r in TORSO_RELATIONS
            for s, v in zip(STATS, _pool(gamma[:, (b.relation == r) & hip]))}
    uc = u * b.act_dir
    for name, on in (("proximal", b.role == "proximal"), ("distal", b.role != "proximal")):      # Ant has no mid joint
        out |= {f"logit/{name}/mean": uc[:, on].mean(), f"logit/{name}/abs": np.abs(uc[:, on]).mean()}
    return out | {"logit/saturated_frac": (np.abs(np.tanh(u)) > SATURATED).mean()}


def _normalizer_features(b: BodyPorts, mu: np.ndarray, sigma: np.ndarray) -> dict[str, float]:
    m, ls = b.obs_dir * b.obs_scale * mu / b.obs_unit, np.log(b.obs_scale * sigma / b.obs_unit)
    return {f"norm/{g}/{s}": v[b.obs_group == g].mean() for g in OBS_GROUPS for s, v in (("mu", m), ("log_sigma", ls))}


def _norm_features(raw: dict) -> dict[str, float]:
    out = {}
    for i in (1, 2, 3):
        out |= {f"W{i}/fro": np.linalg.norm(raw[f"W{i}"]), f"W{i}/spectral": np.linalg.norm(raw[f"W{i}"], 2),
                f"b{i}/norm": np.linalg.norm(raw[f"b{i}"])}
    return out


def _physics_readouts(b: BodyPorts, raw: dict, u: np.ndarray, J: np.ndarray) -> dict[str, float]:
    """Quantities of the pre-registered sign tests. ``*_phys`` divide by sigma: gain per body unit, not per deviation."""
    Jc = J * b.act_dir[:, None] * b.obs_dir
    per_unit = b.obs_unit / (b.obs_scale * raw["sigma"])
    om, hip_vx = b.relation == "torso_angvel", (b.relation == "torso_linvel_x") & (b.role == "proximal")[:, None]
    nf = _normalizer_features(b, raw["mu"], raw["sigma"])
    return {"abs_du_domega": np.abs(Jc[:, om]).mean(), "abs_du_domega_phys": np.abs(Jc * per_unit)[:, om].mean(),
            "abs_du_hip_dvx": np.abs(Jc[:, hip_vx]).mean(), "du_hip_dvx": Jc[:, hip_vx].mean(),
            "abs_du_hip_dvx_phys": np.abs(Jc * per_unit)[:, hip_vx].mean(), "du_hip_dvx_phys": (Jc * per_unit)[:, hip_vx].mean(),
            "log_sigma_omega": nf["norm/torso_angvel/log_sigma"], "log_sigma_vx": nf["norm/torso_linvel_x/log_sigma"],
            "mu_vx": nf["norm/torso_linvel_x/mu"], "abs_u_mean_state": np.abs(u[0]).mean(),
            "torque_abs_u": (b.gear * np.abs(u)).mean()}


def actor_features(raw: dict, folded: dict, graph: MorphologyGraph, home_obs: np.ndarray) -> tuple[dict, dict]:
    """({arm: {feature name: value}}, physics readouts) of one actor. Sees weights and the public body, nothing else."""
    b = body_ports(graph)
    u, J = mlp_logits_and_jacobian(raw, natural_probe_bank(b))
    u_s, J_s = mlp_logits_and_jacobian(folded, physical_probe_bank(b, home_obs))
    norm = _normalizer_features(b, raw["mu"], raw["sigma"])
    arms = {"A": _gain_and_logit_features(b, u, J) | norm, "B": norm,
            "C": _gain_and_logit_features(b, u_s, J_s * b.obs_unit / b.obs_scale), "D": _norm_features(raw)}
    return arms, _physics_readouts(b, raw, u, J)


# ---------------------------------------------------------------- loading

def select_rows(plan: dict, split: str | None = None, allow_sealed: bool = False) -> tuple[str, list[dict]]:
    """``pilot``: pilot regimes and seeds. ``train``: the 15 train regimes, every seed. ``all``: train + dev, and sealed
    only with ``allow_sealed``. Sealed rows are dropped here, before any of their files is opened."""
    split = split or ("pilot" if plan["cohort"] == "pilot" else "train")
    pilot = {r["actor_id"] for r in T.pilot_manifest()}
    keep = {"pilot": lambda r: r["actor_id"] in pilot, "train": lambda r: r["regime_split"] == "train",
            "all": lambda r: allow_sealed or r["regime_split"] != "sealed"}[split]
    return split, sorted((r for r in plan["rows"] if keep(r)), key=lambda r: r["actor_id"])


def load_actor(path: Path, row: dict, plan: dict) -> tuple[dict, dict, dict]:
    """(raw, folded, metadata) of one complete actor, checked against the plan, its hashes and the nominal graph."""
    meta = json.loads((path / "metadata.json").read_text())
    if any(meta[k] != row[k] for k in ("actor_id", "family", "regime", "seed")) or meta.get("smoke") or \
            meta["config_sha256"] != plan["config_sha256"][row["family"]]:
        raise T.ZooError(f"{path}: not an actor of this plan")
    if meta["public_graph_sha256"] != E.public_graph_sha256(row["family"]):
        raise T.ZooError(f"{path}: public graph hash is not the nominal graph of {row['family']}")
    for n in ("actor_raw.npz", "actor_folded.npz"):
        if hashlib.sha256((path / n).read_bytes()).hexdigest() != meta["files"][n]:
            raise T.ZooError(f"{path / n} does not match its recorded hash")
    raw, folded = ({k: np.asarray(v, np.float64) for k, v in T.load_encoder_actor(path, w).items()} for w in ("raw", "folded"))
    if raw["W1"].shape[1] != E.EXPECTED_DIMS[row["family"]][0] or raw["W3"].shape[0] != E.EXPECTED_DIMS[row["family"]][1]:
        raise T.ZooError(f"{path}: weight shapes do not fit {row['family']}")
    if not all(np.isfinite(v).all() for v in (*raw.values(), *folded.values())) or (raw["sigma"] <= 0).any():
        raise T.ZooError(f"{path}: non-finite weights or sigma <= 0")
    if not np.allclose(folded["W1"] * raw["sigma"], raw["W1"], rtol=1e-9, atol=1e-9):
        raise T.ZooError(f"{path}: raw and folded weights are different actors")
    return raw, folded, meta


# ---------------------------------------------------------------- metrics (labels enter here)

def zscore_by_body(X: np.ndarray, body: np.ndarray) -> np.ndarray:
    """Uses body identity only. A feature that is constant within a body becomes 0 there."""
    Z = np.zeros_like(X)
    for f in np.unique(body):
        x = X[body == f]
        sd = x.std(0)
        ok = sd > 1e-12 * (1 + np.abs(x).max(0))
        Z[body == f] = np.where(ok, (x - x.mean(0)) / np.where(ok, sd, 1.0), 0.0)
    return Z


def residualize_return(X: np.ndarray, body: np.ndarray, ret: np.ndarray) -> np.ndarray:
    """Remove the within-body linear effect of the home return from every feature (a constant return removes nothing)."""
    R = X.copy()
    for f in np.unique(body):
        on = body == f
        r = ret[on] - ret[on].mean()
        if r @ r > 1e-18 * (1 + ret[on] @ ret[on]):
            R[on] -= np.outer(r, r @ (X[on] - X[on].mean(0)) / (r @ r))
    return R


def permute_within_body(y: np.ndarray, body: np.ndarray, n_perm: int, seed: int) -> np.ndarray:
    """(1 + n_perm, n) labels; row 0 is the observed labelling."""
    rng, Y = np.random.default_rng(seed), np.tile(y, (n_perm + 1, 1))
    for f in np.unique(body):
        idx = np.flatnonzero(body == f)
        Y[1:, idx] = rng.permuted(Y[1:, idx], axis=1)
    return Y


def _p(stat: np.ndarray) -> float:
    """Monte Carlo permutation p-value with the observed labelling counted (never 0)."""
    return float((stat >= stat[0] - 1e-12).mean())


def within_body_retrieval(X, body, regime, n_perm: int, seed: int = 0) -> dict:
    """Metric 1: is the cosine-nearest other actor of the same body from the same regime?

    Queries are actors whose regime has another actor of that body; every same-body actor can be retrieved."""
    codes = np.unique(regime, return_inverse=True)[1]
    Z = zscore_by_body(X, body)
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-300)
    hits, chance, per_body, perms = [], [], {}, permute_within_body(codes, body, n_perm, seed)
    for f in np.unique(body):
        idx = np.flatnonzero(body == f)
        same = np.array([(codes[idx] == c).sum() - 1 for c in codes[idx]])
        n_query = int((same > 0).sum())
        if n_query == 0 or len(np.unique(codes[idx])) < 2:
            continue
        S = Z[idx] @ Z[idx].T
        np.fill_diagonal(S, -np.inf)
        h = (perms[:, idx[S.argmax(1)]] == perms[:, idx]).sum(1)
        ch = float(same.sum() / (len(idx) - 1))
        per_body[str(f)] = {"top1": float(h[0] / n_query), "chance": ch / n_query, "p": _p(h), "n_queries": n_query,
                            "n_actors": len(idx)}
        hits.append(h)
        chance.append(ch)
    n = sum(v["n_queries"] for v in per_body.values())
    if not n:
        return {"available": False, "reason": "no body has two regimes and a regime with two actors"}
    tot = np.sum(hits, 0)
    return {"available": True, "top1": float(tot[0] / n), "chance": float(sum(chance) / n), "p": _p(tot), "n_queries": n,
            "per_body": per_body}


def _ridge_smoother(Xtr: np.ndarray, Xte: np.ndarray) -> list[np.ndarray]:
    """Per alpha the matrix H with ``prediction = H @ Y`` of ridge regression with an unpenalized intercept."""
    n, m = len(Xtr), Xtr.mean(0)
    A, C = Xtr - m, np.eye(n) - 1.0 / n
    w, V = np.linalg.eigh(A @ A.T)
    left = (Xte - m) @ A.T @ V
    return [1.0 / n + left / (np.maximum(w, 0) + a) @ V.T @ C for a in ALPHAS]


def cross_body_classification(X, body, regime, seeds, n_perm: int, seed: int = 0) -> dict:
    """Metric 2: ridge one-vs-all classifier fitted on the other bodies, tested on a body it never saw.

    Classes are the regimes the held-out body shares with the others. Alpha is chosen by leave-one-seed-out accuracy
    (then squared error, then the larger alpha) inside the training bodies. The permutation test relabels within every
    body and repeats the whole procedure, alpha selection included. Predictions are linear in the one-hot labels, so all
    permutations share the smoother matrices."""
    Z, per_body, accs = zscore_by_body(X, body), {}, []
    for f in np.unique(body):
        te_all, tr_all = np.flatnonzero(body == f), np.flatnonzero(body != f)
        shared = np.intersect1d(regime[te_all], regime[tr_all])
        if len(shared) < 2:
            continue
        te, tr = (i[np.isin(regime[i], shared)] for i in (te_all, tr_all))
        C = len(shared)
        ytr = permute_within_body(np.searchsorted(shared, regime[tr]), body[tr], n_perm, seed)
        yte = permute_within_body(np.searchsorted(shared, regime[te]), body[te], n_perm, seed + 1)
        Y = np.eye(C)[ytr]                                                            # (perm, train, class)
        acc, err = np.zeros((len(ALPHAS), len(Y))), np.zeros((len(ALPHAS), len(Y)))
        folds = [s for s in np.unique(seeds[tr]) if len(np.unique(seeds[tr])) > 1]
        for s in folds:
            va = seeds[tr] == s
            for a, H in enumerate(_ridge_smoother(Z[tr[~va]], Z[tr[va]])):
                P = H @ Y[:, ~va]
                acc[a] += (P.argmax(-1) == ytr[:, va]).sum(1)
                err[a] += ((P - Y[:, va]) ** 2).sum((1, 2))
        # lexicographic: accuracy counts are integers, the error term stays below one half, ties go to the larger alpha
        key = acc - 0.5 * err / (1 + err.max()) + 1e-9 * np.arange(len(ALPHAS))[:, None]
        best = key.argmax(0) if folds else np.full(len(Y), ALPHAS.index(10.0))
        top1, rr = np.zeros(len(Y)), 0.0
        for a, H in enumerate(_ridge_smoother(Z[tr], Z[te])):
            on = np.flatnonzero(best == a)
            if not len(on):
                continue
            P, t = H @ Y[on], yte[on]
            hit = P.argmax(-1) == t
            top1[on] = np.mean([(hit & (t == c)).sum(1) / (t == c).sum(1) for c in range(C)], 0)
            if on[0] == 0:
                rank = 1 + (P[0] > np.take_along_axis(P[0], t[0][:, None], 1)).sum(1)
                rr = float(np.mean([(1 / rank)[t[0] == c].mean() for c in range(C)]))
        per_body[str(f)] = {"top1": float(top1[0]), "mrr": rr, "chance": 1 / C, "chance_mrr": float((1 / np.arange(1, C + 1)).mean()),
                            "p": _p(top1), "alpha": ALPHAS[best[0]], "regimes": shared.tolist(), "n_train": len(tr),
                            "n_test": len(te)}
        accs.append(top1)
    if not accs:
        return {"available": False, "reason": "no body shares two regimes with another body"}
    mean = lambda k: float(np.mean([v[k] for v in per_body.values()]))  # noqa: E731
    return {"available": True, "macro_top1": mean("top1"), "mrr": mean("mrr"), "chance": mean("chance"),
            "chance_mrr": mean("chance_mrr"), "p": _p(np.mean(accs, 0)), "per_body": per_body}


# (regime, reference, claim, [(readout, +1 larger / -1 smaller in ``regime``)], diagnostics not part of the claim)
SIGN_TESTS = (
    ("pushes", "nominal", "stronger torso-rate feedback and wider torso-rate visitation",
     (("abs_du_domega", 1), ("log_sigma_omega", 1)), (("abs_du_domega_phys", 1),)),
    ("ice", "grip", "weaker hip feedback on forward speed and narrower speed visitation",
     (("abs_du_hip_dvx", -1), ("du_hip_dvx", -1), ("log_sigma_vx", -1)), (("abs_du_hip_dvx_phys", -1), ("du_hip_dvx_phys", -1))),
    ("backward", "nominal", "negative against positive mean forward speed", (("mu_vx", -1),), ()),
    ("payload", "nominal", "larger stance bias torque", (("abs_u_mean_state", 1), ("torque_abs_u", 1)), ()),
)


def _sign_test(wins: int, total: int) -> dict:
    one = float(binomtest(wins, total, alternative="greater").pvalue) if total else None
    two = float(binomtest(wins, total).pvalue) if total else None
    return {"wins": wins, "total": total, "p_one_sided": one, "p_two_sided": two}


def physics_sign_tests(readouts: list[dict], body, regime, seeds) -> dict:
    """Metric 3: paired over (body, seed); equal values are left out, as in the standard sign test."""
    at, out = {(b, r, int(s)): q for b, r, s, q in zip(body, regime, seeds, readouts)}, {}
    for r, ref, claim, tests, extra in SIGN_TESTS:
        pairs = sorted((b, s) for b, x, s in at if x == r and (b, ref, s) in at)
        if not pairs:
            continue
        diff = {k: np.array([at[(b, r, s)][k] - at[(b, ref, s)][k] for b, s in pairs]) * d for k, d in tests + extra}
        one = lambda k, d: dict(_sign_test(int((diff[k] > 0).sum()), int((diff[k] != 0).sum())),  # noqa: B023, E731
                                expected="larger" if d > 0 else "smaller")
        rec = {"claim": claim, "pairs": [f"{b}/s{s}" for b, s in pairs], "smallest_possible_p_one_sided": 0.5 ** len(pairs),
               "components": {k: one(k, d) for k, d in tests}, "diagnostics": {k: one(k, d) for k, d in extra},
               "all_components_hold": int(np.all([diff[k] > 0 for k, _ in tests], 0).sum())}
        if r == "backward":
            rec["strict_sign_split"] = sum(at[(b, r, s)]["mu_vx"] < 0 < at[(b, ref, s)]["mu_vx"] for b, s in pairs)
        rec["in_predicted_direction"] = all(2 * c["wins"] > c["total"] for c in rec["components"].values())
        out[f"{r}_vs_{ref}"] = rec
    return out


def _passes(m: dict, acc: str) -> bool:
    return bool(m["available"] and m["p"] < SIGNIFICANCE and m[acc] > m["chance"])


def decide(metrics: dict, residual: dict | None, n_regimes: int) -> dict:
    """Verdict from Metrics 1 and 2 (p < 0.05 and above chance = "passes"):

      A passes both, and beats B across bodies by more than 5 points                         GO_AUTOENCODER
      A passes both without that margin, or only B passes both                               NORMALIZER_IS_SIGNAL
      A does not pass both but C does, or A fails within bodies: the natural probes are the limit BUILD_PROBE_GENERATOR
      A passes within bodies only                                                            BODY_SPECIFIC_ONLY
      fewer than 6 regimes                                                                   PILOT_DIAGNOSTIC

    Sign tests and the return check do not change the verdict; they are raised as caveats."""
    ok = {a: {"within": _passes(m["within_body"], "top1"), "cross": _passes(m["cross_body"], "macro_top1")}
          for a, m in metrics.items()}
    both = {a: v["within"] and v["cross"] for a, v in ok.items()}
    if both["A"]:
        gain = metrics["A"]["cross_body"]["macro_top1"] - metrics["B"]["cross_body"]["macro_top1"]
        rule = "GO_AUTOENCODER" if gain > NORMALIZER_MARGIN else "NORMALIZER_IS_SIGNAL"
    elif both["C"]:
        rule = "BUILD_PROBE_GENERATOR"
    elif both["B"]:
        rule = "NORMALIZER_IS_SIGNAL"
    else:
        rule = "BODY_SPECIFIC_ONLY" if ok["A"]["within"] else "BUILD_PROBE_GENERATOR"
    caveats = []
    if any(ok["D"].values()):
        caveats.append("Arm D (weight norms) is above chance: part of the signal may be training scale, not behaviour.")
    if residual is None:
        caveats.append("Home returns are missing, so the return-confound check did not run.")
    else:
        lost = [k for k, m, acc in (("within-body", "within_body", "top1"), ("cross-body", "cross_body", "macro_top1"))
                if ok["A"][k.split("-")[0]] and not _passes(residual["A"][m], acc)]
        if lost:
            caveats.append(f"Arm A no longer passes the {' and '.join(lost)} metric once home return is regressed out.")
    if n_regimes < MIN_REGIMES_FOR_VERDICT:
        caveats.append(f"{n_regimes} regimes: too few for a verdict; the rule alone would say {rule}.")
    return {"verdict": rule if n_regimes >= MIN_REGIMES_FOR_VERDICT else "PILOT_DIAGNOSTIC", "rule_outcome": rule,
            "passes": ok, "caveats": caveats, "rule": decide.__doc__}


# ---------------------------------------------------------------- the screen

def run_screen(zoo_root: Path, out: Path, split: str | None = None, n_perm: int = 2000, allow_sealed: bool = False,
               log=print) -> dict:
    zoo_root, out = Path(zoo_root), Path(out)
    plan = T.load_plan(zoo_root)
    split, rows = select_rows(plan, split, allow_sealed)
    public = {f: (E.build_public_graph(f), nominal_home_obs(f)) for f in E.BODIES}
    done, missing, feats, readouts, returns, unqualified = [], [], [], [], [], []
    for r in rows:
        path = Path(r.get("reuse_from") or zoo_root / "actors" / r["actor_id"])
        if not (path / "metadata.json").exists():
            missing.append(r["actor_id"])
            continue
        raw, folded, meta = load_actor(path, r, plan)
        f, q = actor_features(raw, folded, *public[r["family"]])         # weights and the public body only
        done.append(r)
        feats.append(f)
        readouts.append({k: float(v) for k, v in q.items()})
        score = (meta.get("home") or {}).get("score")
        returns.append(np.nan if score is None else float(score))
        if not meta.get("qualified", True):
            unqualified.append(r["actor_id"])
    if not done:
        raise T.ZooError(f"{zoo_root}: no complete actor in split {split!r}")
    log(f"{len(done)} actors ({len(missing)} missing), split {split}")
    body, regime = (np.array([r[k] for r in done]) for k in ("family", "regime"))
    seeds, returns = np.array([r["seed"] for r in done]), np.array(returns)
    names = {a: list(feats[0][a]) for a in ARMS}
    X = {a: np.array([[f[a][n] for n in names[a]] for f in feats]) for a in ARMS}
    if not all(np.isfinite(x).all() for x in X.values()):
        raise T.ZooError("non-finite features")
    score = lambda V: {"within_body": within_body_retrieval(V, body, regime, n_perm),  # noqa: E731
                       "cross_body": cross_body_classification(V, body, regime, seeds, n_perm)}
    metrics = {a: score(x) for a, x in X.items()}
    residual = {a: score(residualize_return(x, body, returns)) for a, x in X.items()} if np.isfinite(returns).all() else None
    n_regimes = len(np.unique(regime))
    report = {"kind": KIND, "plan_sha256": plan["plan_sha256"], "cohort": plan["cohort"], "split": split,
              "sealed_included": bool((np.array([r["regime_split"] for r in done]) == "sealed").any()),
              "n_actors": len(done), "missing": missing, "not_qualified": unqualified,
              "n_regimes": n_regimes, "regimes": np.unique(regime).tolist(), "n_perm": n_perm,
              "actor_ids": [r["actor_id"] for r in done],
              "arms": {a: {"what": ARMS[a], "dim": len(names[a]), "features": names[a]} for a in ARMS},
              "probe_bank_sha256": {f: hashlib.sha256(natural_probe_bank(body_ports(g)).tobytes()).hexdigest()
                                    for f, (g, _) in public.items()},
              "metrics": metrics, "physics_sign_tests": physics_sign_tests(readouts, body, regime, seeds),
              "return_residualized": residual, "readouts": {r["actor_id"]: q for r, q in zip(done, readouts)},
              "decision": decide(metrics, residual, n_regimes)}
    atomic_write_bytes(out / "features.npz", T._npz_bytes({**X, "actor_id": np.array(report["actor_ids"])}))
    atomic_write_bytes(out / "summary.txt", render_summary(report).encode())
    atomic_write_json(out / "screen_report.json", report)
    return report


def render_summary(rep: dict) -> str:
    d = rep["decision"]
    lines = [f"general_zoo_v1 encoder screen: {d['verdict']}",
             f"{rep['n_actors']} actors, {rep['n_regimes']} regimes, split {rep['split']}, {len(rep['missing'])} missing, "
             f"{len(rep['not_qualified'])} not qualified at home, {rep['n_perm']} permutations"]
    lines += [f"caveat: {c}" for c in d["caveats"]]

    def table(title, metrics):
        rows = ["", title, f"  {'arm':4s}{'dim':>4s}   {'within-body top-1':28s}{'cross-body top-1':28s}cross-body MRR"]
        for a, m in metrics.items():
            w, x = m["within_body"], m["cross_body"]
            cell = lambda q, k: f"{q[k]:.2f} (chance {q['chance']:.2f}) p={q['p']:.4f}" if q["available"] else "n/a"  # noqa: E731
            mrr = f"{x['mrr']:.2f} (chance {x['chance_mrr']:.2f})" if x["available"] else "n/a"
            rows.append(f"  {a:4s}{rep['arms'][a]['dim']:4d}   {cell(w, 'top1'):28s}{cell(x, 'macro_top1'):28s}{mrr}")
        return rows

    lines += table("regime readout", rep["metrics"])
    if rep["return_residualized"]:
        lines += table("regime readout after regressing out home return within each body", rep["return_residualized"])
    lines += [""] + [f"  {a}: {v['what']}" for a, v in rep["arms"].items()]
    lines += ["", "per body (Arm A)"]
    for key, acc in (("within_body", "top1"), ("cross_body", "top1")):
        for f, v in rep["metrics"]["A"][key].get("per_body", {}).items():
            lines.append(f"  {key:12s} {f:12s} {v[acc]:.2f} (chance {v['chance']:.2f}) p={v['p']:.4f}")
    lines += ["", "pre-registered sign tests: wins / pairs in the predicted direction, exact one-sided p (two-sided)"]
    for name, t in rep["physics_sign_tests"].items():
        lines.append(f"  {name}: {t['claim']}; smallest possible p {t['smallest_possible_p_one_sided']:.4f}")
        for label, tests in (("", t["components"]), (" [diagnostic]", t["diagnostics"])):
            lines += [f"    {k:22s} {c['expected']:8s} {c['wins']}/{c['total']}" + (
                f"  p={c['p_one_sided']:.4f} ({c['p_two_sided']:.4f})" if c["total"] else "") + label for k, c in tests.items()]
        if "strict_sign_split" in t:
            lines.append(f"    mu_vx negative in {name.split('_vs_')[0]} and positive in nominal: {t['strict_sign_split']}/{len(t['pairs'])}")
    return "\n".join(lines) + "\n"
