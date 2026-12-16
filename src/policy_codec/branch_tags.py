"""Morphology-general sibling-branch symmetry tags for the morphology graph G.

Why
---
The port tokens of ``codec.layers.MorphologyEncoder`` are a function of the graph's geometry, so two ports on
geometrically IDENTICAL sibling subtrees get identical tokens. On the planar Walker the left and right legs (hip,
knee, ankle; positions, velocities and torques) are exactly such a pair: every permutation-equivariant encoder sees
the two legs as interchangeable and every decoder emits identical W1 columns / W3 rows for them. ``port_embed``
(``codec.decoder``) breaks the tie with a learned per-port-INDEX embedding, which only works for one fixed body.
These tags break it for any morphology, from the tree alone.

Rule (deterministic; names, ports and actuator order are never read)
-------------------------------------------------------------------
1. A bottom-up geometric subtree signature per body: the body's rest transform (local position and quaternion), its
   joints in kinematic order (type, axis, anchor, limited flag, range when limited) and the sorted multiset of its
   children's signatures. Floats are rounded to ``DECIMALS`` decimals (-0.0 == 0.0). Mass, inertia, damping and
   gear are NOT part of the signature (geometry only).
2. Siblings (same parent) with equal signatures form a tied group of size m. A body of rank r (its order in the
   graph's body list, i.e. the source tree) inside its group gets ``u = 2 r / (m - 1) - 1`` (m > 1), so a pair gets
   -1 / +1; singletons (and the root) get 0.
3. A body's tag is the fixed-length vector of the u values of the TIED bodies on its root -> body path (root-first),
   truncated to ``depth`` (default ``DEPTH`` = 3) and zero-padded. A joint carries its body's tag; a port carries
   the tag of the joint / body it points to; world / task ports carry zeros.
On the Walker: every right-leg body / joint / port gets (-1, 0, 0), every left-leg one (+1, 0, 0) (right is first in
the source tree), the torso and root joints (0, 0, 0). Ant quadrants, HalfCheetah front / rear legs, Hopper, Swimmer
and the Arm have no geometric sibling ties: all zeros.

The same function runs at extraction (``envs.xml_graph.graph_from_model`` persists the tags in ``graph.params
['branch_tags']``, provenance only: ``MorphologyGraph.identity`` excludes params) and on already-saved
``graph.json`` dicts (``tags_from_graph_json``), which gives exactly the same tags without re-exporting a policy.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

VERSION = "branch-tags-v1"
DEPTH = 3
DECIMALS = 6
PARAMS_KEY = "branch_tags"


def _q(x) -> list[float]:
    a = np.round(np.asarray(x, np.float64).ravel(), DECIMALS) + 0.0      # + 0.0 folds -0.0 into 0.0
    return [float(v) for v in a]


def _joint_sig(j) -> list:
    lim = bool(j.limited)
    return [str(j.joint_type), _q(j.axis), _q(j.local_pos), lim, _q(j.range) if lim else None]


def subtree_signatures(graph) -> list[str]:
    """Bottom-up geometric signature (sha256 hex) of every body's subtree, in body order."""
    bodies, joints = graph.bodies, graph.joints
    children: dict[int, list[int]] = {i: [] for i in range(len(bodies))}
    for i, b in enumerate(bodies):
        if b.parent >= 0:
            children[b.parent].append(i)
    sig: dict[int, str] = {}

    def visit(i: int) -> str:            # iterative-safe for MuJoCo trees (depth is small)
        if i in sig:
            return sig[i]
        b = bodies[i]
        payload = ["body", _q(b.local_pos), _q(b.local_quat), [_joint_sig(joints[j]) for j in b.joints],
                   sorted(visit(c) for c in children[i])]
        sig[i] = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
        return sig[i]

    return [visit(i) for i in range(len(bodies))]


def sibling_ranks(graph) -> np.ndarray:
    """u per body: 2 r / (m - 1) - 1 inside a tied geometric sibling group of size m > 1, else 0."""
    sig = subtree_signatures(graph)
    u = np.zeros(len(graph.bodies))
    groups: dict[tuple[int, str], list[int]] = {}
    for i, b in enumerate(graph.bodies):
        if b.parent >= 0:
            groups.setdefault((b.parent, sig[i]), []).append(i)
    for members in groups.values():
        m = len(members)
        if m > 1:
            for r, i in enumerate(sorted(members)):
                u[i] = 2.0 * r / (m - 1) - 1.0
    return u


def tied(graph) -> np.ndarray:
    """Bool per body: the body belongs to a tied geometric sibling group (m > 1)."""
    sig = subtree_signatures(graph)
    cnt: dict[tuple[int, str], int] = {}
    for i, b in enumerate(graph.bodies):
        if b.parent >= 0:
            cnt[(b.parent, sig[i])] = cnt.get((b.parent, sig[i]), 0) + 1
    return np.array([b.parent >= 0 and cnt[(b.parent, sig[i])] > 1 for i, b in enumerate(graph.bodies)])


def body_tags(graph, depth: int = DEPTH) -> np.ndarray:
    """(n_bodies, depth) ancestor branch tags (root-first u of the tied bodies on the path), zero-padded."""
    if depth < 1:
        raise ValueError("depth must be >= 1")
    u, t = sibling_ranks(graph), tied(graph)
    out = np.zeros((len(graph.bodies), depth))
    for i in range(len(graph.bodies)):
        path, k = [], i
        while k >= 0:
            path.append(k)
            k = graph.bodies[k].parent
        vals = [u[k] for k in reversed(path) if t[k]][:depth]
        out[i, :len(vals)] = vals
    return out


def port_tags(graph, depth: int = DEPTH) -> tuple[np.ndarray, np.ndarray]:
    """((obs_dim, depth), (act_dim, depth)) tags of the observation / action ports (zeros for world / task)."""
    bt = body_tags(graph, depth)
    bidx = {b.name: i for i, b in enumerate(graph.bodies)}
    jbody = {j.name: j.body for j in graph.joints}

    def tag(p):
        if p.target_kind == "joint" and p.target in jbody and jbody[p.target] >= 0:
            return bt[jbody[p.target]]
        if p.target_kind == "body" and p.target in bidx:
            return bt[bidx[p.target]]
        return np.zeros(depth)

    zi = np.zeros((0, depth))
    ti = np.stack([tag(p) for p in graph.obs_ports]) if graph.obs_ports else zi
    to = np.stack([tag(p) for p in graph.act_ports]) if graph.act_ports else zi
    return ti, to


def to_params(graph, depth: int = DEPTH) -> dict:
    """The JSON record persisted in ``graph.params['branch_tags']`` (provenance only)."""
    return {"version": VERSION, "depth": int(depth), "bodies": body_tags(graph, depth).tolist()}


def tags_from_graph_json(d: dict, depth: int = DEPTH) -> np.ndarray:
    """(n_bodies, depth) tags from an already-saved ``graph.json`` dict (no re-export needed)."""
    from .schema import MorphologyGraph

    return body_tags(MorphologyGraph.from_json(d), depth)


def persisted(graph) -> np.ndarray | None:
    """The tags persisted in ``graph.params`` (None for graphs saved before the tags existed)."""
    rec = (graph.params or {}).get(PARAMS_KEY)
    if not isinstance(rec, dict) or rec.get("version") != VERSION:
        return None
    return np.asarray(rec["bodies"], np.float64).reshape(len(graph.bodies), int(rec["depth"]))


__all__ = ["DEPTH", "PARAMS_KEY", "VERSION", "body_tags", "persisted", "port_tags", "sibling_ranks",
           "subtree_signatures", "tags_from_graph_json", "tied", "to_params"]
