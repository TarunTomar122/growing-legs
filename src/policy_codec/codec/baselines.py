"""Matched baselines sharing the codec's decoder, data, loss and evaluation.

* ``g_only``  - the same slot decoder with z fixed to zero: the morphology-only ceiling.
  Its shuffled-z delta is zero by construction.
* ``2d_gmn``  - the exact GMN codec with ``latent_dim = 2`` (``CodecConfig(kind="2d_gmn")``
  sets it): does zoo diversity beat a 2-D bottleneck?
* ``flat_ae`` - Tenedini-style non-equivariant functional autoencoder: G-coordinate
  weights are placed positionally (ports in their semantic canonical order, hidden units
  in stored order, padded to fixed sizes), flattened and read by an MLP into z; decoded
  by the shared slot decoder (default) or by a flat MLP decoder.
* ``row_token`` - SANE-style aligned row-token transformer: one token per neuron row
  (incoming weights + bias) across all layers, hidden units put in a deterministic
  aligned order (exact sign canonical form, then sorted by bias), a standard transformer
  over the rows, 16 pooling queries -> z, and the shared slot decoder. Unlike the GMN
  reader it sees hidden-unit *positions* (after alignment) and input weights by port
  position, so it is invariant to hidden permutations only through the alignment.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .decoder import SlotDecoder
from .encoder import GMNEncoder, PoolBlock, _drop
from .features import GraphBatch, WeightBatch
from .layers import FFN, MHA, MorphologyEncoder
from .model import Codec, CodecConfig


def g_only(cfg: CodecConfig) -> Codec:
    return Codec(cfg, None, SlotDecoder(cfg.dec), canonical_input=False)


def gmn_2d(cfg: CodecConfig) -> Codec:
    if cfg.latent_dim != 2:
        raise ValueError("2d_gmn needs latent_dim = 2")
    return Codec(cfg, GMNEncoder(cfg.enc), SlotDecoder(cfg.dec), canonical_input=True)


def _scatter_last(x: torch.Tensor, rank: torch.Tensor, size: int) -> torch.Tensor:
    """Place x[..., i] at position rank[b, i] of a zero tensor (..., size); rank -1 drops."""
    B = x.shape[0]
    idx = torch.where(rank >= 0, rank, torch.full_like(rank, size))
    shape = list(x.shape[:-1]) + [size + 1]
    idx = idx.view(B, *([1] * (x.dim() - 2)), -1).expand_as(x)
    return x.new_zeros(shape).scatter(-1, idx, x)[..., :size]


class FlatEncoder(nn.Module):
    def __init__(self, latent_dim: int, max_obs: int = 64, max_act: int = 16, max_hidden: int = 128,
                 hidden: int = 384, dropout: float = 0.0):
        super().__init__()
        self.max_obs, self.max_act, self.max_hidden = max_obs, max_act, max_hidden
        self.p = dropout
        H = max_hidden
        self.flat_dim = H * max_obs + H * H + max_act * H + 2 * H + max_act
        self.net = nn.Sequential(nn.Linear(self.flat_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                 nn.GELU(), nn.Linear(hidden, latent_dim))

    @property
    def feature_dim(self) -> int:
        return self.net[-1].in_features

    def features(self, wb: WeightBatch, gb: GraphBatch) -> torch.Tensor:
        n = self.net
        h = n[1](n[0](self.flatten(wb, gb)))
        h = n[3](n[2](_drop(h, self.p, self.training)))
        return _drop(h, self.p, self.training)

    def flatten(self, wb: WeightBatch, gb: GraphBatch) -> torch.Tensor:
        B, H, I = wb.w1.shape
        O = wb.w3.shape[1]
        Hm = self.max_hidden
        if H > Hm or I > self.max_obs or O > self.max_act:
            raise ValueError(f"flat_ae sizes exceeded: H={H} I={I} O={O}")
        pad_h = lambda t, dims: nn.functional.pad(t, dims)
        w1 = _scatter_last(pad_h(wb.w1, (0, 0, 0, Hm - H)), gb.in_rank, self.max_obs)
        w2 = pad_h(wb.w2, (0, Hm - H, 0, Hm - H))
        w3 = _scatter_last(pad_h(wb.w3, (0, Hm - H)).transpose(1, 2), gb.out_rank, self.max_act)
        b3 = _scatter_last(wb.b3, gb.out_rank, self.max_act)
        b1, b2 = pad_h(wb.b1, (0, Hm - H)), pad_h(wb.b2, (0, Hm - H))
        flat = torch.cat([w1.reshape(B, -1), w2.reshape(B, -1), w3.reshape(B, -1), b1, b2, b3], 1)
        return flat.clamp(-10, 10)

    def forward(self, wb: WeightBatch, gb: GraphBatch) -> torch.Tensor:
        return self.head(self.features(wb, gb))

    def head(self, h: torch.Tensor) -> torch.Tensor:
        return self.net[-1](h)


class FlatMLPDecoder(nn.Module):
    """z -> positional flat 128-128 actor (canonical port order) -> graph port order."""

    def __init__(self, latent_dim: int, max_obs: int = 64, max_act: int = 16, hidden: int = 128,
                 width: int = 512):
        super().__init__()
        self.max_obs, self.max_act, self.hidden = max_obs, max_act, hidden
        H = hidden
        self.sizes = [H * max_obs, H * H, max_act * H, H, H, max_act]
        self.net = nn.Sequential(nn.Linear(latent_dim, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, sum(self.sizes)))
        self.log_gain = nn.Parameter(torch.zeros(3))

    @property
    def latent_dim(self) -> int:
        return self.net[0].in_features

    def forward(self, z: torch.Tensor, gb: GraphBatch) -> WeightBatch:
        B, H = z.shape[0], self.hidden
        I, O = gb.n_in, gb.n_out
        parts = torch.split(self.net(z), self.sizes, 1)
        w1f = parts[0].view(B, H, self.max_obs)
        w2 = parts[1].view(B, H, H)
        w3f = parts[2].view(B, self.max_act, H)
        g = self.log_gain.exp()
        idx_in = gb.in_rank.clamp_min(0)
        idx_out = gb.out_rank.clamp_min(0)
        im, om = gb.in_mask.to(z.dtype), gb.out_mask.to(z.dtype)
        fan1 = im.sum(1).clamp_min(1.0)
        w1 = torch.gather(w1f, 2, idx_in[:, None, :].expand(B, H, I)) * im[:, None, :]
        w1 = w1 * (g[0] / fan1.sqrt())[:, None, None]
        w3 = torch.gather(w3f, 1, idx_out[:, :, None].expand(B, O, H)) * om[:, :, None] * (g[2] / math.sqrt(H))
        b3 = torch.gather(parts[5], 1, idx_out) * om
        hm = gb.in_mask.new_ones(B, H)
        return WeightBatch(w1, parts[3], w2 * (g[1] / math.sqrt(H)), parts[4], w3, b3, gb.in_mask, hm, hm,
                           gb.out_mask, z.new_zeros(B, I, 3))


def flat_ae(cfg: CodecConfig) -> Codec:
    enc = FlatEncoder(cfg.latent_dim, cfg.flat_max_obs, cfg.flat_max_act, max(cfg.dec.hidden, 128),
                      cfg.flat_hidden, dropout=cfg.enc.dropout)
    if cfg.flat_decoder == "slot":
        dec = SlotDecoder(cfg.dec)
    elif cfg.flat_decoder == "mlp":
        dec = FlatMLPDecoder(cfg.latent_dim, cfg.flat_max_obs, cfg.flat_max_act, cfg.dec.hidden)
    else:
        raise ValueError(f"flat_decoder {cfg.flat_decoder!r}")
    return Codec(cfg, enc, dec, canonical_input=False)


# ---------------------------------------------------------------- aligned row-token transformer

def align_hidden(wb: WeightBatch) -> WeightBatch:
    """Deterministic hidden order: layer by layer in execution order, sort units by bias
    (descending; ties by incoming RMS), padded units last; permute outgoing columns to match.

    Applied to sign-canonical weights (bias >= 0 when nonzero), so the order is a function of
    the actor up to exact ties. Indices are data, not parameters (no gradient through them).
    """
    def order(b, w_in, mask):
        with torch.no_grad():
            key = b + 1e-4 * w_in.pow(2).mean(-1).sqrt()
            key = torch.where(mask, key, torch.full_like(key, -float("inf")))
            return torch.argsort(key, dim=1, descending=True, stable=True)

    def take_rows(x, idx):
        return torch.gather(x, 1, idx.view(*idx.shape, *([1] * (x.dim() - 2))).expand(-1, -1, *x.shape[2:]))

    def take_cols(x, idx):
        return torch.gather(x, 2, idx[:, None, :].expand(-1, x.shape[1], -1))

    p1 = order(wb.b1, wb.w1, wb.h1_mask)
    w1, b1, m1 = take_rows(wb.w1, p1), torch.gather(wb.b1, 1, p1), torch.gather(wb.h1_mask, 1, p1)
    w2 = take_cols(wb.w2, p1)
    p2 = order(wb.b2, w2, wb.h2_mask)
    w2, b2, m2 = take_rows(w2, p2), torch.gather(wb.b2, 1, p2), torch.gather(wb.h2_mask, 1, p2)
    w3 = take_cols(wb.w3, p2)
    return WeightBatch(w1, b1, w2, b2, w3, wb.b3, wb.in_mask, m1, m2, wb.out_mask, wb.in_extra)


class RowBlock(nn.Module):
    """Pre-LN transformer block (self-attention + FFN) with a key mask."""

    def __init__(self, d: int, heads: int, ffn: int, dropout: float = 0.0):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.attn = MHA(d, heads)
        self.ffn = FFN(d, ffn)
        self.p = dropout

    def forward(self, x, mask):
        h = self.ln(x)
        x = x + _drop(self.attn(h, h, mask), self.p, self.training)
        return x + _drop(self.ffn(x), self.p, self.training)


class RowTokenEncoder(nn.Module):
    """Tokens: input ports (morphology embedding + canonical-rank position), one token per
    hidden-1 row [W1 row by port rank, b1], hidden-2 row [W2 row, b2] and output row
    [W3 row, b3] (+ the output port's morphology embedding). Every row token carries its
    layer embedding and aligned position. Transformer -> 16 pooling queries -> z."""

    def __init__(self, latent_dim: int, d: int = 384, heads: int = 8, ffn: int = 1536, layers: int = 4,
                 pool_queries: int = 16, pool_blocks: int = 2, d_node: int = 128, morph_rounds: int = 2,
                 max_obs: int = 64, max_act: int = 16, max_hidden: int = 128, dropout: float = 0.0):
        super().__init__()
        self.max_obs, self.max_act, self.max_hidden = max_obs, max_act, max_hidden
        self.p = dropout
        self.row_len = max(max_obs, max_hidden)
        self.morph = MorphologyEncoder(d_node, d, morph_rounds)
        self.row_in = nn.Linear(self.row_len + 4, d)          # weights, bias, |bias|, log rms, has_bias
        self.layer_emb = nn.Parameter(torch.randn(4, d) * 0.02)   # input port, hidden-1, hidden-2, output
        self.pos_emb = nn.Parameter(torch.randn(max(max_hidden, max_obs), d) * 0.02)
        self.blocks = nn.ModuleList(RowBlock(d, heads, ffn, dropout) for _ in range(layers))
        self.ln_nodes = nn.LayerNorm(d)
        self.queries = nn.Parameter(torch.randn(pool_queries, d))
        self.pool = nn.ModuleList(PoolBlock(d, heads, ffn, cross=(i % 2 == 0), dropout=dropout)
                                  for i in range(pool_blocks))
        self.ln_out = nn.LayerNorm(d)
        self.to_z = nn.Linear(pool_queries * d, latent_dim)

    @property
    def feature_dim(self) -> int:
        return self.to_z.in_features

    def _rows(self, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        pad = self.row_len - w.shape[-1]
        wc = nn.functional.pad(w, (0, pad)).clamp(-10, 10)
        rms = (w.pow(2).mean(-1) + 1e-12).sqrt()
        return torch.cat([wc, b.clamp(-10, 10)[..., None], b.abs().clamp(max=10)[..., None],
                          torch.log(rms + 1e-6)[..., None], torch.ones_like(b)[..., None]], -1)

    def forward(self, wb: WeightBatch, gb: GraphBatch) -> torch.Tensor:
        return self.head(self.features(wb, gb))

    def head(self, h: torch.Tensor) -> torch.Tensor:
        return self.to_z(h)

    def features(self, wb: WeightBatch, gb: GraphBatch) -> torch.Tensor:
        B, H, I = wb.w1.shape
        O = wb.w3.shape[1]
        if H > self.max_hidden or I > self.max_obs or O > self.max_act:
            raise ValueError(f"row_token sizes exceeded: H={H} I={I} O={O}")
        wb = align_hidden(wb)
        w1 = _scatter_last(wb.w1, gb.in_rank, self.max_obs)          # columns by canonical port rank
        tin, tout = self.morph(gb)
        le, pe = self.layer_emb, self.pos_emb
        rank = gb.in_rank.clamp_min(0)
        x_in = tin + le[0] + pe[rank]
        x_h1 = self.row_in(self._rows(w1, wb.b1)) + le[1] + pe[:H]
        x_h2 = self.row_in(self._rows(wb.w2, wb.b2)) + le[2] + pe[:H]
        x_out = self.row_in(self._rows(wb.w3, wb.b3)) + le[3] + tout
        x = torch.cat([x_in, x_h1, x_h2, x_out], 1)
        mask = torch.cat([wb.in_mask, wb.h1_mask, wb.h2_mask, wb.out_mask], 1)
        for blk in self.blocks:
            x = blk(x, mask)
        nodes = self.ln_nodes(x)
        q = self.queries[None].expand(B, -1, -1)
        for blk in self.pool:
            q = blk(q, nodes, mask)
        return _drop(self.ln_out(q).reshape(B, -1), self.p, self.training)


def row_token(cfg: CodecConfig) -> Codec:
    e = cfg.enc
    enc = RowTokenEncoder(cfg.latent_dim, d=e.d, heads=e.heads, ffn=e.ffn, layers=cfg.row_layers,
                          pool_queries=e.pool_queries, pool_blocks=e.pool_blocks, d_node=e.d_node,
                          morph_rounds=e.morph_rounds, max_obs=cfg.flat_max_obs, max_act=cfg.flat_max_act,
                          max_hidden=max(cfg.dec.hidden, 128), dropout=e.dropout)
    return Codec(cfg, enc, SlotDecoder(cfg.dec), canonical_input=True)
