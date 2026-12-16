"""Weights-only invariant graph metanetwork encoder E(theta, G) -> z.

Tokens: one per input port, hidden unit (layer 1 and 2) and output port. Hidden units
carry only a shared layer/type embedding plus permutation-equivariant scalar features
(bias, incoming/outgoing RMS, global per-layer scales); they have no index or padding
features, so hidden permutations are invisible by construction. Ports carry their typed
morphology embedding, so physical endpoints keep their identity while any reordering of
the ports (with the weights) leaves z unchanged.

Four bidirectional edge-gated graph attention blocks then two pooling blocks with 16
learned queries produce z. Edge information is held per adjacent layer pair and per head
as scalars ([B, heads, n_dst, n_src]); no [E, d] tensor is ever formed.

``encode(model, artifact, graph)`` is the deployment API: it accepts only theta and G,
applies the exact tanh sign canonicalization (averaging z over the canonical views of
unresolved ties) and calls no simulator, buffer or probe.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..schema import MorphologyGraph, PolicyArtifact
from .features import GraphBatch, PreparedPolicy, WeightBatch, collate_graphs, collate_weights, prepare_policy
from .layers import FFN, MHA, MorphologyEncoder

N_BASIS = 5
N_GLOBAL = 7
TOKEN_FEAT_DIM = 10 + 3 + N_GLOBAL
W_CLAMP = 10.0


@dataclass
class EncoderConfig:
    d: int = 384
    heads: int = 8
    ffn: int = 1536
    blocks: int = 4
    pool_queries: int = 16
    pool_blocks: int = 2
    latent_dim: int = 256
    d_node: int = 128
    morph_rounds: int = 2
    use_composed_path: bool = False
    dropout: float = 0.0     # training only: residual-branch + pooled-feature dropout (0 = off, bit-identical)
    branch_tags: bool = False  # opt-in: sibling-branch symmetry tags on the port tokens (policy_codec.branch_tags);
                               # off = old checkpoints load unchanged; new runs should set True

    def to_json(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- weight-derived features

def _rms(x: torch.Tensor, mask: torch.Tensor, dim) -> torch.Tensor:
    m = mask.to(x.dtype)
    return ((x * x * m).sum(dim) / m.sum(dim).clamp_min(1.0) + 1e-12).sqrt()   # finite grad at 0


def _slog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def composed_path(wb: WeightBatch) -> torch.Tensor:
    """W_eff = W3 W2 W1 (O x I): invariant to interior signed permutations."""
    return wb.w3 @ (wb.w2 @ wb.w1)


def global_features(wb: WeightBatch, weff: torch.Tensor | None) -> torch.Tensor:
    m1 = wb.h1_mask[:, :, None] & wb.in_mask[:, None, :]
    m2 = wb.h2_mask[:, :, None] & wb.h1_mask[:, None, :]
    m3 = wb.out_mask[:, :, None] & wb.h2_mask[:, None, :]
    eps = 1e-6
    g = [torch.log(_rms(wb.w1, m1, (1, 2)) + eps), torch.log(_rms(wb.w2, m2, (1, 2)) + eps),
         torch.log(_rms(wb.w3, m3, (1, 2)) + eps), torch.log(_rms(wb.b1, wb.h1_mask, 1) + eps),
         torch.log(_rms(wb.b2, wb.h2_mask, 1) + eps), torch.log(_rms(wb.b3, wb.out_mask, 1) + eps)]
    if weff is not None:
        mo = wb.out_mask[:, :, None] & wb.in_mask[:, None, :]
        g.append(torch.log(_rms(weff, mo, (1, 2)) + eps))
    else:
        g.append(torch.zeros_like(g[0]))
    return torch.stack(g, -1)


def token_features(wb: WeightBatch, glob: torch.Tensor) -> torch.Tensor:
    """(B, I + 2H + O, TOKEN_FEAT_DIM) scalar features, equivariant to hidden permutations."""
    B, H, I = wb.w1.shape
    O = wb.w3.shape[1]
    m1 = wb.h1_mask[:, :, None] & wb.in_mask[:, None, :]
    m2 = wb.h2_mask[:, :, None] & wb.h1_mask[:, None, :]
    m3 = wb.out_mask[:, :, None] & wb.h2_mask[:, None, :]
    z = lambda n: wb.w1.new_zeros(B, n)
    one = lambda n: wb.w1.new_ones(B, n)
    # (bias, rms_in, rms_out, has_in, has_out, has_bias) per segment
    segs = [
        (z(I), z(I), _rms(wb.w1, m1, 1), z(I), one(I), z(I)),
        (wb.b1, _rms(wb.w1, m1, 2), _rms(wb.w2, m2, 1), one(H), one(H), one(H)),
        (wb.b2, _rms(wb.w2, m2, 2), _rms(wb.w3, m3, 1), one(H), one(H), one(H)),
        (wb.b3, _rms(wb.w3, m3, 2), z(O), one(O), z(O), one(O)),
    ]
    rows = []
    for b, ri, ro, hi, ho, hb in segs:
        rows.append(torch.stack([_slog(b), b.clamp(-5, 5), b.abs().clamp(max=5),
                                 torch.log(ri + 1e-6), torch.log(ro + 1e-6), ri.clamp(max=5),
                                 ro.clamp(max=5), hi, ho, hb], -1))
    f = torch.cat(rows, 1)
    extra = torch.cat([wb.in_extra, wb.w1.new_zeros(B, 2 * H + O, 3)], 1)
    n = f.shape[1]
    return torch.cat([f, extra, glob[:, None, :].expand(B, n, N_GLOBAL)], -1)


@dataclass
class EdgePair:
    kind: int                # 0 = a weight layer, 1 = the composed input->output path
    src: int                 # segment index
    dst: int
    basis: torch.Tensor      # (B, nd, ns, N_BASIS)
    mask: torch.Tensor       # (B, nd, ns) bool
    res_in: torch.Tensor     # (B, nd, ns) residual weight, / sqrt(valid sources)
    res_out: torch.Tensor    # (B, nd, ns) residual weight, / sqrt(valid destinations)


def edge_pair(kind: int, src: int, dst: int, W: torch.Tensor, dmask: torch.Tensor, smask: torch.Tensor) -> EdgePair:
    mask = dmask[:, :, None] & smask[:, None, :]
    mf = mask.to(W.dtype)
    w = W.clamp(-W_CLAMP, W_CLAMP) * mf
    std = _rms(W, mask, (1, 2)).clamp_min(1e-8)
    ws = (W / std[:, None, None]).clamp(-W_CLAMP, W_CLAMP) * mf
    basis = torch.stack([mf, w, w.abs(), w * w, ws], -1)
    n_src = smask.to(W.dtype).sum(1).clamp_min(1.0)[:, None, None]
    n_dst = dmask.to(W.dtype).sum(1).clamp_min(1.0)[:, None, None]
    return EdgePair(kind, src, dst, basis, mask, w / n_src.sqrt(), w / n_dst.sqrt())


# ---------------------------------------------------------------- blocks

def _drop(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    """Dropout that is skipped entirely (no RNG draw, no op) when ``p == 0`` or in eval mode, so the
    default encoder computes exactly what it did before the knob existed."""
    return F.dropout(x, p, True) if p > 0.0 and training else x


class GraphBlock(nn.Module):
    """Bidirectional edge-gated graph attention block (pre-LN).

    For each direction separately, per head: signed scalar edge gate and attention bias from
    the basis [1, w, |w|, w^2, w/std_layer]; softmax over present neighbours of
    q.k/sqrt(d_h) + bias; message = sum(alpha * gate * v) + lambda * sum(w * v)/sqrt(n), the
    second (unnormalized) term keeping the overall gain that softmax would remove.
    Incoming and outgoing messages are fused by one projection, then a 4x FFN.
    """

    def __init__(self, d: int, heads: int, ffn: int, n_kinds: int = 2, dropout: float = 0.0):
        super().__init__()
        self.h = heads
        self.p = dropout
        self.ln = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        # per edge kind (weight layer / composed path) and direction: gate + attention bias per head
        self.edge_in = nn.ModuleList(nn.Linear(N_BASIS, 2 * heads, bias=False) for _ in range(n_kinds))
        self.edge_out = nn.ModuleList(nn.Linear(N_BASIS, 2 * heads, bias=False) for _ in range(n_kinds))
        for lin in [*self.edge_in, *self.edge_out]:
            nn.init.normal_(lin.weight, 0.0, 0.05)
            with torch.no_grad():
                lin.weight[:heads, 0] += 1.0        # gate starts near +1 on present edges
        self.lam_in = nn.Parameter(torch.full((n_kinds, heads), 0.5))
        self.lam_out = nn.Parameter(torch.full((n_kinds, heads), 0.5))
        self.fuse = nn.Linear(2 * d, d)
        self.ffn = FFN(d, ffn)

    def _attend(self, q, k, v, basis, mask, res, lin, lam):
        H = self.h
        ge = lin(basis).permute(0, 3, 1, 2)                     # (B, 2H, nq, nk)
        gate, eb = ge[:, :H], ge[:, H:]
        m = mask[:, None]
        logit = (q @ k.transpose(-1, -2)) * q.shape[-1] ** -0.5 + eb
        a = logit.masked_fill(~m, -1e9).softmax(-1)
        coef = (a * gate + lam.view(1, H, 1, 1) * res[:, None]) * m.to(a.dtype)
        return coef @ v

    def forward(self, x: torch.Tensor, segs: list[tuple[int, int]], pairs: list[EdgePair]) -> torch.Tensor:
        B, N, d = x.shape
        H, dh = self.h, d // self.h
        q, k, v = self.qkv(self.ln(x)).view(B, N, 3, H, dh).permute(2, 0, 3, 1, 4)
        m_in: list[torch.Tensor | None] = [None] * len(segs)
        m_out: list[torch.Tensor | None] = [None] * len(segs)
        sl = [slice(a, b) for a, b in segs]
        for p in pairs:
            s, t = sl[p.src], sl[p.dst]
            inc = self._attend(q[:, :, t], k[:, :, s], v[:, :, s], p.basis, p.mask, p.res_in,
                               self.edge_in[p.kind], self.lam_in[p.kind])
            out = self._attend(q[:, :, s], k[:, :, t], v[:, :, t], p.basis.transpose(1, 2),
                               p.mask.transpose(1, 2), p.res_out.transpose(1, 2), self.edge_out[p.kind],
                               self.lam_out[p.kind])
            m_in[p.dst] = inc if m_in[p.dst] is None else m_in[p.dst] + inc
            m_out[p.src] = out if m_out[p.src] is None else m_out[p.src] + out

        def gather(ms):
            parts = [m if m is not None else x.new_zeros(B, H, b - a, dh) for m, (a, b) in zip(ms, segs)]
            return torch.cat(parts, 2).transpose(1, 2).reshape(B, N, d)

        x = x + _drop(self.fuse(torch.cat([gather(m_in), gather(m_out)], -1)), self.p, self.training)
        return x + _drop(self.ffn(x), self.p, self.training)


class PoolBlock(nn.Module):
    """Standard pre-LN attention + FFN block over the pooling queries.

    ``cross=True``: queries attend to the unordered node tokens; otherwise they self-attend.
    The encoder alternates cross, self, cross, ... (default: one of each).
    """

    def __init__(self, d: int, heads: int, ffn: int, cross: bool, dropout: float = 0.0):
        super().__init__()
        self.cross = cross
        self.p = dropout
        self.ln_q = nn.LayerNorm(d)
        self.ln_kv = nn.LayerNorm(d) if cross else None
        self.attn = MHA(d, heads)
        self.ffn = FFN(d, ffn)

    def forward(self, q, nodes, node_mask):
        h = self.ln_q(q)
        if self.cross:
            q = q + _drop(self.attn(h, self.ln_kv(nodes), node_mask), self.p, self.training)
        else:
            q = q + _drop(self.attn(h, h), self.p, self.training)
        return q + _drop(self.ffn(q), self.p, self.training)


# ---------------------------------------------------------------- encoder

class GMNEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig | None = None):
        super().__init__()
        cfg = cfg or EncoderConfig()
        self.cfg = cfg
        d = cfg.d
        self.morph = MorphologyEncoder(cfg.d_node, d, cfg.morph_rounds, cfg.branch_tags)
        self.type_emb = nn.Parameter(torch.randn(4, d) * 0.02)     # input, hidden-1, hidden-2, output
        self.scal = nn.Sequential(nn.Linear(TOKEN_FEAT_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(GraphBlock(d, cfg.heads, cfg.ffn, dropout=cfg.dropout)
                                    for _ in range(cfg.blocks))
        self.ln_nodes = nn.LayerNorm(d)
        self.queries = nn.Parameter(torch.randn(cfg.pool_queries, d))
        self.pool = nn.ModuleList(PoolBlock(d, cfg.heads, cfg.ffn, cross=(i % 2 == 0), dropout=cfg.dropout)
                                  for i in range(cfg.pool_blocks))
        self.ln_out = nn.LayerNorm(d)
        self.to_z = nn.Linear(cfg.pool_queries * d, cfg.latent_dim)

    @property
    def latent_dim(self) -> int:
        return self.cfg.latent_dim

    @property
    def feature_dim(self) -> int:
        """Width of ``features`` (the pooled vector ``to_z`` reads; a VIB log-variance head reads it too)."""
        return self.to_z.in_features

    def forward(self, wb: WeightBatch, gb: GraphBatch) -> torch.Tensor:
        return self.head(self.features(wb, gb))

    def head(self, h: torch.Tensor) -> torch.Tensor:
        """Pooled features -> z (the posterior mean when the codec has a VIB head)."""
        return self.to_z(h)

    def features(self, wb: WeightBatch, gb: GraphBatch) -> torch.Tensor:
        B, H, I = wb.w1.shape
        O = wb.w3.shape[1]
        weff = None
        if self.cfg.use_composed_path:
            weff = composed_path(wb)
        glob = global_features(wb, weff)
        feats = token_features(wb, glob)
        tin, tout = self.morph(gb)
        te = self.type_emb
        x = self.scal(feats)
        x = x + torch.cat([tin + te[0], te[1].expand(B, H, -1), te[2].expand(B, H, -1), tout + te[3]], 1)
        segs = [(0, I), (I, I + H), (I + H, I + 2 * H), (I + 2 * H, I + 2 * H + O)]
        pairs = [edge_pair(0, 0, 1, wb.w1, wb.h1_mask, wb.in_mask),
                 edge_pair(0, 1, 2, wb.w2, wb.h2_mask, wb.h1_mask),
                 edge_pair(0, 2, 3, wb.w3, wb.out_mask, wb.h2_mask)]
        if weff is not None:
            mo = wb.out_mask[:, :, None] & wb.in_mask[:, None, :]
            wn = weff / _rms(weff, mo, (1, 2)).clamp_min(1e-8)[:, None, None]
            pairs.append(edge_pair(1, 0, 3, wn, wb.out_mask, wb.in_mask))
        for blk in self.blocks:
            x = blk(x, segs, pairs)
        nodes = self.ln_nodes(x)
        node_mask = torch.cat([wb.in_mask, wb.h1_mask, wb.h2_mask, wb.out_mask], 1)
        q = self.queries[None].expand(B, -1, -1)
        for blk in self.pool:
            q = blk(q, nodes, node_mask)
        return _drop(self.ln_out(q).reshape(B, -1), self.cfg.dropout, self.training)


# ---------------------------------------------------------------- deployment API

def encode_prepared(encoder: nn.Module, items: list[PreparedPolicy], device=None, dtype=None) -> torch.Tensor:
    """z for prepared policies, averaging over each policy's canonical views (exact ties)."""
    p0 = next(encoder.parameters())
    device = device or p0.device
    dtype = dtype or p0.dtype
    flat, owner = [], []
    for k, it in enumerate(items):
        for v in it.views:
            flat.append((it.graph, v))
            owner.append(k)
    I = max(g.obs_dim for g, _ in flat)
    O = max(g.act_dim for g, _ in flat)
    wb = collate_weights([v for _, v in flat], I, O, dtype).to(device)
    gb = collate_graphs([g for g, _ in flat], I, O, dtype).to(device)
    z = encoder(wb, gb)
    idx = torch.as_tensor(owner, device=device)
    out = z.new_zeros(len(items), z.shape[1]).index_add_(0, idx, z)
    cnt = z.new_zeros(len(items)).index_add_(0, idx, z.new_ones(len(owner)))
    return out / cnt[:, None]


@torch.no_grad()
def encode(encoder: nn.Module, artifact: PolicyArtifact, graph: MorphologyGraph) -> torch.Tensor:
    """E(theta, G) -> z (latent_dim,). Uses only the artifact's weights/normalizer and G."""
    was = encoder.training
    encoder.eval()
    try:
        return encode_prepared(encoder, [prepare_policy(artifact, graph)])[0]
    finally:
        encoder.train(was)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


__all__ = [
    "EncoderConfig",
    "GMNEncoder",
    "composed_path",
    "count_parameters",
    "encode",
    "encode_prepared",
]
