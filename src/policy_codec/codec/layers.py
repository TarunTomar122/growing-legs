"""Shared building blocks: masked multi-head attention, pre-LN FFN, and the morphology/port
embedder used (as separate instances) by the encoder and the decoder."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .features import BRANCH_TAG_DIM, NODE_FEAT_DIM, PORT_FEAT_DIM, GraphBatch


class FFN(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, d)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(self.ln(x))))


class MHA(nn.Module):
    """Multi-head attention with a boolean key mask (True = attend)."""

    def __init__(self, d: int, heads: int, d_kv: int | None = None):
        super().__init__()
        d_kv = d_kv or d
        self.h = heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d_kv, d)
        self.v = nn.Linear(d_kv, d)
        self.o = nn.Linear(d, d)

    def forward(self, x, ctx, key_mask=None):
        B, Nq, d = x.shape
        Nk = ctx.shape[1]
        dh = d // self.h
        q = self.q(x).view(B, Nq, self.h, dh).transpose(1, 2)
        k = self.k(ctx).view(B, Nk, self.h, dh).transpose(1, 2)
        v = self.v(ctx).view(B, Nk, self.h, dh).transpose(1, 2)
        mask = None if key_mask is None else key_mask[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(y.transpose(1, 2).reshape(B, Nq, d))


def scatter_mean(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = src.new_zeros((n, src.shape[-1])).index_add_(0, index, src)
    cnt = src.new_zeros(n).index_add_(0, index, src.new_ones(len(index)))
    return out / cnt.clamp_min(1.0)[:, None]


class MorphologyEncoder(nn.Module):
    """G -> typed port tokens.

    Node attributes (world / body / joint) -> 2-layer MLP, then ``rounds`` of rooted
    parent/child message passing (message from the parent, mean of messages from the
    children). Each port token = MLP([embedding of the node it points to, port spec]).
    World- and task-level ports attach to the world node, which carries timestep, action
    repeat and gravity.

    ``branch_tags=True`` (opt-in; default off so old checkpoints load unchanged) appends the port's sibling-branch
    symmetry tag (``policy_codec.branch_tags``, ``BRANCH_TAG_DIM`` values) to the port spec, so ports on
    geometrically identical sibling subtrees (planar Walker left / right legs) get distinct tokens.
    """

    def __init__(self, d_node: int, d_out: int, rounds: int = 2, branch_tags: bool = False):
        super().__init__()
        self.branch_tags = bool(branch_tags)
        self.embed = nn.Sequential(nn.Linear(NODE_FEAT_DIM, d_node), nn.GELU(), nn.Linear(d_node, d_node))
        self.msg_parent = nn.ModuleList(nn.Linear(d_node, d_node) for _ in range(rounds))
        self.msg_child = nn.ModuleList(nn.Linear(d_node, d_node) for _ in range(rounds))
        self.update = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(3 * d_node), nn.Linear(3 * d_node, d_node), nn.GELU(),
                          nn.Linear(d_node, d_node)) for _ in range(rounds))
        n_tag = BRANCH_TAG_DIM if self.branch_tags else 0
        self.port = nn.Sequential(nn.Linear(d_node + PORT_FEAT_DIM + n_tag, d_out), nn.GELU(),
                                  nn.Linear(d_out, d_out))

    def nodes(self, gb: GraphBatch) -> torch.Tensor:
        h = self.embed(gb.node_feat)
        n = h.shape[0]
        has_p = gb.parent >= 0
        par = gb.parent.clamp_min(0)
        child_idx = torch.nonzero(has_p).squeeze(-1)
        for mp, mc, up in zip(self.msg_parent, self.msg_child, self.update):
            from_parent = mp(h)[par] * has_p[:, None].to(h.dtype)
            from_child = scatter_mean(mc(h)[child_idx], gb.parent[child_idx], n)
            h = h + up(torch.cat([h, from_parent, from_child], -1))
        return h

    def forward(self, gb: GraphBatch) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.nodes(gb)
        fin, fout = gb.in_feat, gb.out_feat
        if self.branch_tags:
            fin = torch.cat([fin, gb.in_tag.to(fin.dtype)], -1)
            fout = torch.cat([fout, gb.out_tag.to(fout.dtype)], -1)
        tin = self.port(torch.cat([h[gb.in_attach], fin], -1))
        tout = self.port(torch.cat([h[gb.out_attach], fout], -1))
        return tin, tout
