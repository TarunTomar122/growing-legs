"""Weights-only featurization: G-defined input coordinates, exact tanh sign canonicalization,
and padded batch tensors for the codec.

Nothing here touches a simulator, a rollout buffer or a probe input. Inputs are the
policy artifact theta (weights, biases and its typed observation normalizer, which is
part of the executable actor) and the morphology graph G.

G-coordinates
-------------
Every actor the codec reads or writes is expressed on the same public, G-defined input
scaling ``x_g = (x - c_G) / s_G`` (``g_input_scaling``). A teacher's first layer is
re-expressed exactly (float64) in these coordinates:

    W1 (x - mu) / d + b1  =  W1 diag(s/d) x_g  +  b1 + W1 (c - mu) / d

so a folded and an unfolded copy of the same teacher give the same encoder input, and
the decoder's emitted actors live in the same coordinates. A clip operator is not
foldable; its thresholds are carried as typed per-input-port features in G-coordinates.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import torch

from .. import branch_tags as BT
from ..schema import ACT_QUANTITIES, FRAMES, JOINT_TYPES, OBS_QUANTITIES, TARGET_KINDS, MorphologyGraph, PolicyArtifact

# ---------------------------------------------------------------- public G input scaling

# Typical magnitude per observation quantity, used when a port declares no finite bounds.
DEFAULT_QUANTITY_SCALE = {
    "joint_pos": 1.0, "joint_vel": 5.0, "root_pos": 1.0, "root_quat": 1.0,
    "root_lin_vel": 2.0, "root_ang_vel": 5.0, "cmd_speed": 1.0, "cmd_heading": 1.0,
    "cmd_height": 1.0, "phase_progress": 1.0, "cmd_target": 0.5, "cmd_target_err": 0.5,
}
MIN_HALF_RANGE = 0.05
MAX_BOUNDED_RANGE = 1e3


def g_input_scaling(graph: MorphologyGraph) -> tuple[np.ndarray, np.ndarray]:
    """(center, scale) per observation port, a pure function of the port specs.

    Finite bounds -> center at the midpoint, scale = half-range (at least 0.05).
    Otherwise center 0 and the quantity's default magnitude.
    """
    c = np.zeros(graph.obs_dim)
    s = np.ones(graph.obs_dim)
    for i, p in enumerate(graph.obs_ports):
        lo, hi = p.bounds
        if np.isfinite(lo) and np.isfinite(hi) and 0 < hi - lo < MAX_BOUNDED_RANGE:
            c[i] = 0.5 * (lo + hi)
            s[i] = max(0.5 * (hi - lo), MIN_HALF_RANGE)
        else:
            s[i] = DEFAULT_QUANTITY_SCALE.get(p.quantity, 1.0)
    return c, s


# ---------------------------------------------------------------- theta -> G-coordinates

@dataclass
class GWeights:
    """A 2-hidden-layer tanh actor in G-coordinates (float64), plus clip port features."""

    weights: list[np.ndarray]        # W1 (H1, I), W2 (H2, H1), W3 (O, H2)
    biases: list[np.ndarray]
    in_extra: np.ndarray             # (I, 3): clip_lo_g, clip_hi_g, has_clip

    def copy(self) -> GWeights:
        return GWeights([w.copy() for w in self.weights], [b.copy() for b in self.biases],
                        self.in_extra.copy())


def align_to_graph(art: PolicyArtifact, graph: MorphologyGraph) -> PolicyArtifact:
    """Reorder ``art``'s ports to ``graph``'s port order (semantic keys must match as sets)."""
    ko = [p.semantic_key() for p in art.graph.obs_ports]
    ka = [p.semantic_key() for p in art.graph.act_ports]
    go = [p.semantic_key() for p in graph.obs_ports]
    ga = [p.semantic_key() for p in graph.act_ports]
    if ko == go and ka == ga:
        return art
    if sorted(ko) != sorted(go) or sorted(ka) != sorted(ga) or len(set(go)) != len(go):
        raise ValueError("artifact ports do not match the graph's ports")
    po = [ko.index(k) for k in go]
    pa = [ka.index(k) for k in ga]
    return art.permute_ports(po, pa)


def to_g_coordinates(art: PolicyArtifact, graph: MorphologyGraph | None = None) -> GWeights:
    graph = graph or art.graph
    art = align_to_graph(art, graph)
    c, s = g_input_scaling(graph)
    W1, W2, W3 = (np.asarray(w, np.float64) for w in art.weights)
    b1, b2, b3 = (np.asarray(b, np.float64) for b in art.biases)
    I = graph.obs_dim
    extra = np.zeros((I, 3))
    if art.normalizer is not None:
        mu = np.asarray(art.normalizer.mean, np.float64)
        d = np.asarray(art.normalizer.denom, np.float64)
        if art.normalizer.clip is not None:
            clip = np.asarray(art.normalizer.clip, np.float64)
            lo = (mu - d * clip - c) / s
            hi = (mu + d * clip - c) / s
            fin = np.isfinite(clip)
            extra[:, 0] = np.where(fin, np.clip(lo, -50, 50), 0.0)
            extra[:, 1] = np.where(fin, np.clip(hi, -50, 50), 0.0)
            extra[:, 2] = fin.astype(np.float64)
    else:
        mu, d = np.zeros(I), np.ones(I)
    W1g = W1 * (s / d)[None, :]
    b1g = b1 + W1 @ ((c - mu) / d)
    return GWeights([W1g, W2.copy(), W3.copy()], [b1g, b2.copy(), b3.copy()], extra)


# ---------------------------------------------------------------- exact tanh sign canonicalization

@dataclass
class CanonStats:
    ties: list[int] = field(default_factory=lambda: [0, 0])     # unresolved units per hidden layer
    pruned: list[int] = field(default_factory=lambda: [0, 0])   # all-zero-incoming units per layer
    views: int = 1
    overflow: bool = False                                      # ties exceeded max_views (+1 fallback)


def sign_pivot(W_in: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Per-unit sign making the unit canonical, and a mask of unresolved (tied) units.

    bias > 0 when |bias| > eps; else the first odd power sum (sum w, then sum w^3) whose
    magnitude exceeds eps relative to the row's matching absolute sum. Odd power sums of
    the incoming row are invariant to permutations of the (already oriented) predecessors.
    """
    s = np.ones(len(b))
    resolved = np.abs(b) > eps
    s[resolved] = np.sign(b[resolved])
    for p in (1, 3):
        m = (W_in ** p).sum(1)
        ref = (np.abs(W_in) ** p).sum(1)
        ok = (~resolved) & (np.abs(m) > eps * np.maximum(ref, 1e-300)) & (ref > 0)
        s[ok] = np.sign(m[ok])
        resolved |= ok
    return s, ~resolved


def _canon_layer(gw: GWeights, layer: int, eps: float, forced: dict[int, float] | None = None):
    W_in, b, W_out = gw.weights[layer], gw.biases[layer], gw.weights[layer + 1]
    dead = (np.abs(W_in).max(1, initial=0.0) == 0) & (b == 0)
    W_out[:, dead] = 0.0                      # tanh(0) = 0: an all-zero unit has no influence
    s, tie = sign_pivot(W_in, b, eps)
    tie &= ~dead                              # a pruned unit is exactly sign-symmetric
    for i, v in (forced or {}).items():
        s[i] = v
    W_in *= s[:, None]
    b *= s
    W_out *= s[None, :]
    return np.flatnonzero(tie), int(dead.sum())


class TieOverflowError(ValueError):
    """More exact sign ties than ``max_views`` can enumerate (strict canonicalization)."""


def _n_branches(n_ties: int, max_views: int) -> int:
    """2**n_ties, computed without allocating; saturates at max_views + 1 (overflow)."""
    return (1 << n_ties) if n_ties < max_views.bit_length() + 1 else max_views + 1


def _tie_overflow(layer: int, n_ties: int, n_views: int, max_views: int, strict: bool):
    if strict:
        raise TieOverflowError(
            f"sign canonicalization: {n_ties} unresolved tanh sign tie(s) in hidden layer {layer + 1} would "
            f"need >= {n_views} views (max_views={max_views}). The policy has degenerate zero-bias units with "
            f"zero odd incoming sums; raise max_views, or pass strict_ties=False to break ties by +1 "
            f"(deterministic but no longer exactly sign invariant).")


def canonicalize_signs(gw: GWeights, eps: float = 1e-6, max_views: int = 8, strict_ties: bool = True
                       ) -> tuple[list[GWeights], CanonStats]:
    """Exact sign canonical form(s) of a tanh actor, in execution order.

    Returns a single view when every unit resolves. Unresolved units are enumerated over
    both orientations (downstream orientation completed per branch) when the number of
    views stays <= ``max_views``; the encoder averages z over the views (training-time
    evaluation and ``encode(theta, G)`` alike), which is exactly invariant.

    The branch count ``2**ties`` is checked before anything is enumerated. Beyond
    ``max_views``: ``strict_ties=True`` (default) raises ``TieOverflowError`` (a
    ``ValueError``); ``strict_ties=False`` breaks the remaining ties by +1 and sets
    ``overflow`` -- deterministic, but not exactly invariant to flipping those units.
    """
    if max_views < 1:
        raise ValueError("max_views must be >= 1")
    stats = CanonStats()
    base = gw.copy()
    t1, stats.pruned[0] = _canon_layer(base, 0, eps)
    stats.ties[0] = len(t1)
    views: list[GWeights] = []
    n1 = _n_branches(len(t1), max_views)
    if n1 > max_views:
        _tie_overflow(0, len(t1), n1, max_views, strict_ties)
        stats.overflow, n1 = True, 1
    branches1 = [()] if n1 == 1 else list(itertools.product((1.0, -1.0), repeat=len(t1)))
    for br in branches1:
        g1 = base.copy()
        if br:
            sgn = np.asarray(br)
            g1.weights[0][t1] *= sgn[:, None]
            g1.biases[0][t1] *= sgn
            g1.weights[1][:, t1] *= sgn[None, :]
        g2 = g1.copy()
        t2, pr2 = _canon_layer(g2, 1, eps)
        stats.pruned[1] = pr2
        stats.ties[1] = max(stats.ties[1], len(t2))
        n2 = _n_branches(len(t2), max_views)
        if len(branches1) * n2 > max_views:
            _tie_overflow(1, len(t2), len(branches1) * n2, max_views, strict_ties)
            stats.overflow, n2 = True, 1
        branches2 = [()] if n2 == 1 else list(itertools.product((1.0, -1.0), repeat=len(t2)))
        for br2 in branches2:
            g = g2.copy()
            if br2:
                sgn = np.asarray(br2)
                g.weights[1][t2] *= sgn[:, None]
                g.biases[1][t2] *= sgn
                g.weights[2][:, t2] *= sgn[None, :]
            views.append(g)
    stats.views = len(views)
    return views, stats


def random_signed_permutation(gw: GWeights, rng: np.random.Generator) -> GWeights:
    """Function-preserving random hidden permutation and tanh sign flip (sign augmentation)."""
    g = gw.copy()
    W1, W2, W3 = g.weights
    b1, b2, _ = g.biases
    H1, H2 = W1.shape[0], W2.shape[0]
    p1, p2 = rng.permutation(H1), rng.permutation(H2)
    s1, s2 = rng.choice((-1.0, 1.0), H1), rng.choice((-1.0, 1.0), H2)
    g.weights[0] = s1[:, None] * W1[p1]
    g.biases[0] = s1 * b1[p1]
    g.weights[1] = s2[:, None] * W2[p2][:, p1] * s1[None, :]
    g.biases[1] = s2 * b2[p2]
    g.weights[2] = W3[:, p2] * s2[None, :]
    return g


@torch.no_grad()
def _torch_pivot(W_in, b, row_mask, eps):
    W_in = W_in * row_mask
    s = torch.ones_like(b)
    resolved = b.abs() > eps
    s = torch.where(resolved, torch.sign(b), s)
    for p in (1, 3):
        m = (W_in ** p).sum(-1)
        ref = (W_in.abs() ** p).sum(-1)
        ok = (~resolved) & (m.abs() > eps * ref.clamp_min(1e-30)) & (ref > 0)
        s = torch.where(ok, torch.sign(m), s)
        resolved = resolved | ok
    return s


def canonicalize_signs_torch(wb: WeightBatch, eps: float = 1e-6) -> WeightBatch:
    """Batched, differentiable-almost-everywhere sign canonicalization (ties -> +1).

    Signs are piecewise constant in the weights, so they are computed without gradient
    and multiplied in; used to re-encode decoded actors (cycle consistency).
    """
    s1 = _torch_pivot(wb.w1, wb.b1, wb.in_mask[:, None, :].to(wb.w1.dtype), eps)
    w1 = wb.w1 * s1[..., None]
    b1 = wb.b1 * s1
    w2 = wb.w2 * s1[:, None, :]
    s2 = _torch_pivot(w2, wb.b2, wb.h1_mask[:, None, :].to(wb.w1.dtype), eps)
    w2 = w2 * s2[..., None]
    b2 = wb.b2 * s2
    w3 = wb.w3 * s2[:, None, :]
    return WeightBatch(w1, b1, w2, b2, w3, wb.b3, wb.in_mask, wb.h1_mask, wb.h2_mask, wb.out_mask,
                       wb.in_extra)


# ---------------------------------------------------------------- batches

@dataclass
class WeightBatch:
    """Padded actors in G-coordinates. Hidden width H may differ per policy (mask)."""

    w1: torch.Tensor   # (B, H, I)
    b1: torch.Tensor   # (B, H)
    w2: torch.Tensor   # (B, H, H)
    b2: torch.Tensor   # (B, H)
    w3: torch.Tensor   # (B, O, H)
    b3: torch.Tensor   # (B, O)
    in_mask: torch.Tensor   # (B, I) bool
    h1_mask: torch.Tensor   # (B, H) bool
    h2_mask: torch.Tensor   # (B, H) bool
    out_mask: torch.Tensor  # (B, O) bool
    in_extra: torch.Tensor  # (B, I, 3)

    def to(self, device) -> WeightBatch:
        return WeightBatch(*(getattr(self, f).to(device) for f in self.__dataclass_fields__))

    @property
    def batch_size(self) -> int:
        return self.w1.shape[0]


def collate_weights(items: list[GWeights], I: int, O: int, dtype=torch.float32) -> WeightBatch:
    B = len(items)
    H = max(max(g.weights[0].shape[0], g.weights[1].shape[0]) for g in items)
    w1 = np.zeros((B, H, I)); b1 = np.zeros((B, H))
    w2 = np.zeros((B, H, H)); b2 = np.zeros((B, H))
    w3 = np.zeros((B, O, H)); b3 = np.zeros((B, O))
    im = np.zeros((B, I), bool); h1 = np.zeros((B, H), bool); h2 = np.zeros((B, H), bool)
    om = np.zeros((B, O), bool); ex = np.zeros((B, I, 3))
    for k, g in enumerate(items):
        W1, W2, W3 = g.weights
        n1, ni = W1.shape
        n2 = W2.shape[0]
        no = W3.shape[0]
        w1[k, :n1, :ni] = W1; b1[k, :n1] = g.biases[0]
        w2[k, :n2, :n1] = W2; b2[k, :n2] = g.biases[1]
        w3[k, :no, :n2] = W3; b3[k, :no] = g.biases[2]
        im[k, :ni] = True; h1[k, :n1] = True; h2[k, :n2] = True; om[k, :no] = True
        ex[k, :ni] = g.in_extra
    t = lambda a: torch.as_tensor(a, dtype=dtype)
    return WeightBatch(t(w1), t(b1), t(w2), t(b2), t(w3), t(b3), torch.as_tensor(im),
                       torch.as_tensor(h1), torch.as_tensor(h2), torch.as_tensor(om), t(ex))


# ---------------------------------------------------------------- morphology / port features

PORT_FEAT_DIM = 2 + len(OBS_QUANTITIES) + len(ACT_QUANTITIES) + len(TARGET_KINDS) + len(FRAMES) \
    + 4 + 3 + 4 + 2 + 3 + 2
NODE_TYPES = ("world", "body", "joint")
_BODY_F, _JOINT_F, _WORLD_F = 13, len(JOINT_TYPES) + 14, 6
_BODY_O = len(NODE_TYPES)
_JOINT_O = _BODY_O + _BODY_F
_WORLD_O = _JOINT_O + _JOINT_F
NODE_FEAT_DIM = _WORLD_O + _WORLD_F
ACT_MODES = ("torque", "position", "velocity")
BRANCH_TAG_DIM = BT.DEPTH     # sibling-branch symmetry tags per port (``policy_codec.branch_tags``; opt-in readers)
_QUANT = OBS_QUANTITIES + ACT_QUANTITIES


def _clipf(x, lim=10.0):
    return float(np.clip(x, -lim, lim)) if np.isfinite(x) else 0.0


def port_features(p, center: float = 0.0, scale: float = 1.0) -> np.ndarray:
    f = []
    f += [p.direction == "obs", p.direction == "act"]
    f += [p.quantity == q for q in _QUANT]
    f += [p.target_kind == k for k in TARGET_KINDS]
    f += [p.frame == k for k in FRAMES]
    f += [min(p.axis, 3) == a for a in range(4)]
    f += [float(p.order), float(p.sign), float(np.log(max(abs(p.scale), 1e-6)))]
    lo, hi = p.bounds
    f += [np.isfinite(lo), np.isfinite(hi), _clipf((lo - center) / scale), _clipf((hi - center) / scale)]
    f += [float(p.is_global), float(np.log1p(abs(p.gear)))]
    f += [p.actuator_mode == m for m in ACT_MODES]
    f += [float(np.log(scale)), _clipf(center / scale)]
    return np.asarray(f, np.float64)


@dataclass
class GraphTensors:
    """Per-graph numpy pieces (cached by the caller)."""

    node_feat: np.ndarray       # (N, NODE_FEAT_DIM), node 0 = world
    parent: np.ndarray          # (N,) parent node index, -1 for world
    in_feat: np.ndarray         # (I, PORT_FEAT_DIM)
    in_attach: np.ndarray       # (I,) node index
    out_feat: np.ndarray
    out_attach: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    in_rank: np.ndarray         # position of each input port in the semantic canonical order
    out_rank: np.ndarray
    in_tag: np.ndarray          # (I, BRANCH_TAG_DIM) sibling-branch tags (read only by branch_tags=True modules)
    out_tag: np.ndarray


def graph_tensors(g: MorphologyGraph) -> GraphTensors:
    nb, nj = len(g.bodies), len(g.joints)
    N = 1 + nb + nj
    feat = np.zeros((N, NODE_FEAT_DIM))
    parent = np.full(N, -1)
    feat[0, 0] = 1.0
    feat[0, _WORLD_O:_WORLD_O + _WORLD_F] = [np.log(g.timestep), np.log(g.action_repeat), np.log(g.control_dt),
                        *(np.asarray(g.gravity) / 9.81)]
    depth = np.zeros(nb)
    for i, b in enumerate(g.bodies):
        depth[i] = 0 if b.parent < 0 else depth[b.parent] + 1
    for i, b in enumerate(g.bodies):
        k = 1 + i
        parent[k] = 0 if b.parent < 0 else 1 + b.parent
        x = [np.log(max(b.mass, 1e-6)), *np.log(np.maximum(b.inertia, 1e-9)), *b.local_pos,
             *b.local_quat, float(b.parent < 0), depth[i] / 4.0]
        feat[k, 1] = 1.0
        feat[k, _BODY_O:_BODY_O + _BODY_F] = np.asarray(x, np.float64)
    gear = {p.target: p.gear for p in g.act_ports if p.target_kind == "joint"}
    for i, j in enumerate(g.joints):
        k = 1 + nb + i
        parent[k] = 1 + j.body
        rng_lo, rng_hi = (j.range if j.limited else (0.0, 0.0))
        x = [*(j.joint_type == t for t in JOINT_TYPES), *j.axis, *j.local_pos, float(j.limited),
             _clipf(rng_lo), _clipf(rng_hi), np.log1p(j.damping), np.log1p(j.stiffness),
             np.log1p(100 * j.armature), float(j.name in gear), np.log1p(abs(gear.get(j.name, 0.0)))]
        feat[k, 2] = 1.0
        feat[k, _JOINT_O:_JOINT_O + _JOINT_F] = np.asarray(x, np.float64)
    bidx = {b.name: 1 + i for i, b in enumerate(g.bodies)}
    jidx = {j.name: 1 + nb + i for i, j in enumerate(g.joints)}

    def attach(p):
        if p.target_kind == "joint":
            return jidx[p.target]
        if p.target_kind == "body":
            return bidx[p.target]
        return 0

    c, s = g_input_scaling(g)
    in_feat = np.stack([port_features(p, c[i], s[i]) for i, p in enumerate(g.obs_ports)])
    out_feat = np.stack([port_features(p) for p in g.act_ports])
    po, pa = g.canonical_order()
    in_rank = np.empty(g.obs_dim, int); in_rank[po] = np.arange(g.obs_dim)
    out_rank = np.empty(g.act_dim, int); out_rank[pa] = np.arange(g.act_dim)
    in_tag, out_tag = BT.port_tags(g, BRANCH_TAG_DIM)
    return GraphTensors(feat, parent, in_feat, np.array([attach(p) for p in g.obs_ports]),
                        out_feat, np.array([attach(p) for p in g.act_ports]), c, s, in_rank, out_rank,
                        in_tag, out_tag)


@dataclass
class GraphBatch:
    node_feat: torch.Tensor     # (Nt, F) all graphs' nodes
    parent: torch.Tensor        # (Nt,) flat index or -1
    node_graph: torch.Tensor    # (Nt,) graph index in batch
    in_feat: torch.Tensor       # (B, I, Fp)
    in_attach: torch.Tensor     # (B, I) flat node index
    in_mask: torch.Tensor       # (B, I)
    out_feat: torch.Tensor
    out_attach: torch.Tensor
    out_mask: torch.Tensor
    center: torch.Tensor        # (B, I) padded with 0
    scale: torch.Tensor         # (B, I) padded with 1
    in_rank: torch.Tensor       # (B, I) padded with -1
    out_rank: torch.Tensor
    in_tag: torch.Tensor        # (B, I, BRANCH_TAG_DIM) sibling-branch tags, padded with 0
    out_tag: torch.Tensor       # (B, O, BRANCH_TAG_DIM)

    def to(self, device) -> GraphBatch:
        return GraphBatch(*(getattr(self, f).to(device) for f in self.__dataclass_fields__))

    @property
    def batch_size(self) -> int:
        return self.in_feat.shape[0]

    @property
    def n_in(self) -> int:
        return self.in_feat.shape[1]

    @property
    def n_out(self) -> int:
        return self.out_feat.shape[1]


class GraphCache:
    """Memoizes ``graph_tensors`` by object id (graphs are immutable frozen dataclasses)."""

    def __init__(self):
        self._c: dict[int, tuple[MorphologyGraph, GraphTensors]] = {}

    def get(self, g: MorphologyGraph) -> GraphTensors:
        hit = self._c.get(id(g))
        if hit is None or hit[0] is not g:
            hit = (g, graph_tensors(g))
            self._c[id(g)] = hit
        return hit[1]


_DEFAULT_CACHE = GraphCache()


def collate_graphs(graphs: list[MorphologyGraph], I: int | None = None, O: int | None = None,
                   dtype=torch.float32, cache: GraphCache | None = None) -> GraphBatch:
    cache = cache or _DEFAULT_CACHE
    gts = [cache.get(g) for g in graphs]
    B = len(gts)
    I = I or max(len(t.in_feat) for t in gts)
    O = O or max(len(t.out_feat) for t in gts)
    feats, parents, ng = [], [], []
    in_feat = np.zeros((B, I, PORT_FEAT_DIM)); out_feat = np.zeros((B, O, PORT_FEAT_DIM))
    in_att = np.zeros((B, I), int); out_att = np.zeros((B, O), int)
    im = np.zeros((B, I), bool); om = np.zeros((B, O), bool)
    cen = np.zeros((B, I)); sca = np.ones((B, I))
    ir = np.full((B, I), -1); orr = np.full((B, O), -1)
    itg = np.zeros((B, I, BRANCH_TAG_DIM)); otg = np.zeros((B, O, BRANCH_TAG_DIM))
    off = 0
    for k, t in enumerate(gts):
        n = len(t.node_feat)
        feats.append(t.node_feat)
        parents.append(np.where(t.parent >= 0, t.parent + off, -1))
        ng.append(np.full(n, k))
        ni, no = len(t.in_feat), len(t.out_feat)
        in_feat[k, :ni] = t.in_feat; out_feat[k, :no] = t.out_feat
        in_att[k, :ni] = t.in_attach + off; out_att[k, :no] = t.out_attach + off
        in_att[k, ni:] = off; out_att[k, no:] = off
        im[k, :ni] = True; om[k, :no] = True
        cen[k, :ni] = t.center; sca[k, :ni] = t.scale
        ir[k, :ni] = t.in_rank; orr[k, :no] = t.out_rank
        itg[k, :ni] = t.in_tag; otg[k, :no] = t.out_tag
        off += n
    tf = lambda a: torch.as_tensor(a, dtype=dtype)
    ti = lambda a: torch.as_tensor(a, dtype=torch.long)
    return GraphBatch(tf(np.concatenate(feats)), ti(np.concatenate(parents)), ti(np.concatenate(ng)),
                      tf(in_feat), ti(in_att), torch.as_tensor(im), tf(out_feat), ti(out_att),
                      torch.as_tensor(om), tf(cen), tf(sca), ti(ir), ti(orr), tf(itg), tf(otg))


# ---------------------------------------------------------------- per-policy prepared input

@dataclass
class PreparedPolicy:
    """Encoder input for one policy: G-coordinate weights and their canonical view(s)."""

    graph: MorphologyGraph
    raw: GWeights
    views: list[GWeights]
    stats: CanonStats


def prepare_policy(art: PolicyArtifact, graph: MorphologyGraph | None = None, eps: float = 1e-6,
                   max_views: int = 8, strict_ties: bool = True) -> PreparedPolicy:
    """G-coordinate weights and canonical views; see ``canonicalize_signs`` for tie overflow."""
    graph = graph or art.graph
    raw = to_g_coordinates(art, graph)
    views, stats = canonicalize_signs(raw, eps, max_views, strict_ties)
    return PreparedPolicy(graph, raw, views, stats)
