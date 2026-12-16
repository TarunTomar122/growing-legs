"""Morphology-conditioned slot decoder D(z, G) -> standalone 128-128 tanh actor.

z -> 16 conditioning tokens (width 256). The sequence is [input-port tokens from target G,
128 learned hidden-1 slots, 128 learned hidden-2 slots, output-port tokens]; four pre-LN
blocks of self-attention over it plus cross-attention to the z tokens. Separate role/layer
projections to 128 channels emit every weight matrix as

    W_l = (Q_dst K_src^T / sqrt(128)) * gain_l / sqrt(fan_in_l)

and scalar heads emit the biases. Two stabilizers (both on by default, see DecoderConfig):
hidden-slot tokens are centred over their slots before the projections, and each emitted
Q K^T / sqrt(128) is rescaled to unit RMS per policy and layer, so ``gain_l`` alone sets the
scale. Without centring, the shared component of all slot tokens lets Adam grow a rank-1
mode in W2 within ~50 updates (top singular value 0.36 -> 0.9 of the Frobenius norm,
layer-2 pre-activation std 1 -> 11) and the actor saturates. Hard centring would force
1^T W1 = 0 and W2 1 = 1^T W2 = 0 (rank(W2) <= 127), so the slot mean m is re-added with a
learnable per-hidden-layer coefficient:

    x_h  <-  (x_h - m) + alpha_l * m,      alpha_l initialised to 0

At step 0 this is exact centring (no rank-1 blow-up); training may grow alpha_l to recover
the full-rank common mode if the loss wants it. The emitted actor works on G-coordinates
``x_g = (x - c_G) / s_G``; ``export_artifact`` writes that scaling as the artifact's
(unclipped) observation normalizer, so the runtime needs neither the decoder nor z.
Hidden slots have identities: they define the new actor's own coordinate system.

``film=True`` (off by default; older checkpoints load unchanged) attacks the "generic body
controller" failure, where the decoder reads G and ignores z:

  1. z-FiLM in every block (AdaLN-Zero style). ``e = SiLU(Linear(z))``; each block predicts
     (gamma, beta, gate) for its self-attention, cross-attention and FFN residual streams,
     ``x <- x + (1 + gate) * f(LN(x) * (1 + gamma) + beta)``. The per-block modulation layers
     start at zero, so a FiLM decoder at step 0 computes exactly what the plain decoder does.
  2. Explicit residual emission ``W = W_base(G) + W_delta(z, G)``. The trunk runs twice with
     shared weights, once on z and once on z = 0 (tokens x_z, x_0). The base head emits from
     x_0 only, so it is a function of G alone. The delta heads (their own Q/K projections and
     bias heads) emit ``E_delta(x_z) - E_delta(x_0)``, which is exactly zero at z = 0, so every
     specialist-specific weight has to come through z. Both parts share the base's per-policy RMS
     normalizer and the per-layer gain, and the delta has its own learnable per-layer scale
     (``delta_log_scale``, initialised to 0).

``port_embed`` (off by default): the decoder is equivariant over port tokens, so two ports with IDENTICAL
morphology features get identical W1 columns / W3 rows. On the planar Walker the left and right legs (hip, knee,
ankle; positions and velocities and torques) have exactly identical tokens, so every decoded Walker actor drives
both legs with the same torque from a left / right symmetric read-out and cannot walk. ``port_embed = n`` adds a
learned embedding per port INDEX (the frozen graph's port order) to the input / output tokens, which breaks the tie
for a fixed body (not morphology-general: index i means different ports on different bodies).

``branch_tags`` (off by default; old checkpoints load unchanged): the morphology-general alternative to
``port_embed``. The port tokens read the sibling-branch symmetry tags of ``policy_codec.branch_tags`` (computed from G
alone: geometric subtree signatures, source-tree rank inside a tied sibling group), so the Walker's left and right
legs get distinct tokens on any body that has the tie, while ports stay exactly permutation-equivariant.

``n_modes`` (0 by default = no mode input): K globally shared learned mode tokens e_1..e_K. ``forward(z, G,
mode=k)`` decodes D(z, G, e_k): e_k is one extra cross-attention conditioning token (and, with ``film``, is added to
the FiLM embedding before its SiLU). Used by the label decoder's two-mode matched-assignment training
(``label_decoder.two_mode``): two independent teachers of one (profile, body) are two modes, not one average.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch
from torch import nn

from ..schema import MorphologyGraph, ObsNormalizer, PolicyArtifact
from .features import GraphBatch, WeightBatch, collate_graphs, g_input_scaling
from .layers import FFN, MHA, MorphologyEncoder


@dataclass
class DecoderConfig:
    latent_dim: int = 256
    d: int = 256
    heads: int = 8
    ffn: int = 1024
    blocks: int = 4
    cond_tokens: int = 16
    hidden: int = 128
    emit_dim: int = 128
    d_node: int = 128
    morph_rounds: int = 2
    emit_norm: str = "rms"       # "rms": unit-RMS emitted matrix per policy and layer; "none"
    center_slots: bool = True    # subtract the slot mean (re-added x common_mode_alpha) before projections
    film: bool = False           # z-FiLM in every block + W = W_base(G) + W_delta(z, G) (see module doc)
    port_embed: int = 0          # > 0 (opt-in): learned per-port-INDEX embeddings (up to this many input / output
                                 # ports) added to the morphology tokens; breaks the tie between ports whose graph
                                 # features are identical (planar Walker left / right legs), see module doc
    branch_tags: bool = False    # opt-in: sibling-branch symmetry tags on the port tokens (morphology-general tie
                                 # breaker, see module doc); new runs should set True
    n_modes: int = 0             # > 0 (opt-in): K shared learned mode tokens; forward(z, G, mode=k)

    def to_json(self) -> dict:
        return asdict(self)


class DecoderBlock(nn.Module):
    """Pre-LN self-attention over the token sequence, cross-attention to the z tokens, FFN.

    ``film_dim`` > 0 adds a zero-initialised modulation layer: from a z embedding (B, film_dim)
    it predicts (gamma, beta, gate) for each of the three residual streams.
    """

    def __init__(self, d: int, heads: int, ffn: int, film_dim: int = 0):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn = MHA(d, heads)
        self.cross = MHA(d, heads)
        self.ffn = FFN(d, ffn)
        self.film = None
        if film_dim:
            self.film = nn.Linear(film_dim, 9 * d)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self, x, mask, cond, film_emb=None):
        if self.film is None or film_emb is None:
            h = self.ln1(x)
            x = x + self.self_attn(h, h, mask)
            x = x + self.cross(self.ln2(x), cond)
            return x + self.ffn(x)
        g1, b1, a1, g2, b2, a2, g3, b3, a3 = self.film(film_emb)[:, None, :].chunk(9, -1)
        h = self.ln1(x) * (1 + g1) + b1
        x = x + (1 + a1) * self.self_attn(h, h, mask)
        x = x + (1 + a2) * self.cross(self.ln2(x) * (1 + g2) + b2, cond)
        f = self.ffn
        h = f.ln(x) * (1 + g3) + b3
        return x + (1 + a3) * f.fc2(torch.nn.functional.gelu(f.fc1(h)))


def apply_weights(wb: WeightBatch, obs_g: torch.Tensor, out_tanh: torch.Tensor | None = None) -> torch.Tensor:
    """Batched actor forward on G-coordinate observations (B, N, I) -> tanh actions (B, N, O).

    ``out_tanh`` (opt-in, (B,) bool): per-policy output transform, True = tanh, False = linear (a ``PolicyArtifact``
    with ``output_transform`` "linear"). None (default) = tanh for every policy, unchanged."""
    x = obs_g * wb.in_mask[:, None, :].to(obs_g.dtype)
    h = torch.tanh(x @ wb.w1.transpose(1, 2) + wb.b1[:, None])
    h = torch.tanh(h @ wb.w2.transpose(1, 2) + wb.b2[:, None])
    y = h @ wb.w3.transpose(1, 2) + wb.b3[:, None]
    if out_tanh is None:
        return torch.tanh(y)
    return torch.where(out_tanh[:, None, None], torch.tanh(y), y)


def to_g_obs(obs: torch.Tensor, gb: GraphBatch) -> torch.Tensor:
    """Physical observations (B, N, I) -> G-coordinates, zero on padded ports."""
    return (obs - gb.center[:, None]) / gb.scale[:, None] * gb.in_mask[:, None].to(obs.dtype)


class SlotDecoder(nn.Module):
    def __init__(self, cfg: DecoderConfig | None = None):
        super().__init__()
        cfg = cfg or DecoderConfig()
        self.cfg = cfg
        d, e = cfg.d, cfg.emit_dim
        self.z_proj = nn.Linear(cfg.latent_dim, cfg.cond_tokens * d)
        self.ln_cond = nn.LayerNorm(d)
        self.morph = MorphologyEncoder(cfg.d_node, d, cfg.morph_rounds, cfg.branch_tags)
        self.slots1 = nn.Parameter(torch.randn(cfg.hidden, d))
        self.slots2 = nn.Parameter(torch.randn(cfg.hidden, d))
        self.type_emb = nn.Parameter(torch.randn(2, d) * 0.02)   # input port, output port
        self.blocks = nn.ModuleList(DecoderBlock(d, cfg.heads, cfg.ffn, d if cfg.film else 0)
                                    for _ in range(cfg.blocks))
        self.ln_f = nn.LayerNorm(d)
        # role/layer projections: (dst, src) per weight layer
        self.q1, self.k1 = nn.Linear(d, e, bias=False), nn.Linear(d, e, bias=False)
        self.q2, self.k2 = nn.Linear(d, e, bias=False), nn.Linear(d, e, bias=False)
        self.q3, self.k3 = nn.Linear(d, e, bias=False), nn.Linear(d, e, bias=False)
        for lin in (self.q1, self.k1, self.q2, self.k2, self.q3, self.k3):
            nn.init.normal_(lin.weight, 0.0, 1.0 / math.sqrt(d))   # unit-variance Q.K/sqrt(e) at init
        self.bh1, self.bh2, self.bh3 = nn.Linear(d, 1), nn.Linear(d, 1), nn.Linear(d, 1)
        for lin in (self.bh1, self.bh2, self.bh3):
            nn.init.normal_(lin.weight, 0.0, 0.01 / math.sqrt(d))
            nn.init.zeros_(lin.bias)
        self.log_gain = nn.Parameter(torch.zeros(3))
        # per hidden layer: weight of the slot-mean (common-mode) component; 0 = exact centring
        self.common_mode_alpha = nn.Parameter(torch.zeros(2))
        if cfg.film:
            self.film_embed = nn.Sequential(nn.Linear(cfg.latent_dim, d), nn.SiLU())
            # delta heads: W_delta(z, G) = E_delta(x_z) - E_delta(x_0)
            self.dq1, self.dk1 = nn.Linear(d, e, bias=False), nn.Linear(d, e, bias=False)
            self.dq2, self.dk2 = nn.Linear(d, e, bias=False), nn.Linear(d, e, bias=False)
            self.dq3, self.dk3 = nn.Linear(d, e, bias=False), nn.Linear(d, e, bias=False)
            for lin in (self.dq1, self.dk1, self.dq2, self.dk2, self.dq3, self.dk3):
                nn.init.normal_(lin.weight, 0.0, 1.0 / math.sqrt(d))
            self.dbh1, self.dbh2, self.dbh3 = nn.Linear(d, 1), nn.Linear(d, 1), nn.Linear(d, 1)
            for lin in (self.dbh1, self.dbh2, self.dbh3):
                nn.init.normal_(lin.weight, 0.0, 0.01 / math.sqrt(d))
                nn.init.zeros_(lin.bias)
            self.delta_log_scale = nn.Parameter(torch.zeros(3))
        if cfg.port_embed:
            self.in_port_emb = nn.Parameter(torch.randn(cfg.port_embed, d) * 0.5)
            self.out_port_emb = nn.Parameter(torch.randn(cfg.port_embed, d) * 0.5)
        if cfg.n_modes:
            self.mode_emb = nn.Parameter(torch.randn(cfg.n_modes, d))           # extra cross-attention token
            if cfg.film:
                self.mode_film = nn.Parameter(torch.randn(cfg.n_modes, d) * 0.5)  # added to the FiLM embedding

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # checkpoints from before common_mode_alpha decode with hard centring, i.e. alpha = 0
        state_dict.setdefault(prefix + "common_mode_alpha", torch.zeros_like(self.common_mode_alpha))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @property
    def latent_dim(self) -> int:
        return self.cfg.latent_dim

    def _mode_index(self, mode, B: int, device) -> torch.Tensor | None:
        """(B,) long mode indices, or None for a decoder without modes. A mode is required iff n_modes > 0."""
        K = self.cfg.n_modes
        if not K:
            if mode is not None:
                raise ValueError("this decoder has no mode tokens (DecoderConfig.n_modes = 0)")
            return None
        if mode is None:
            raise ValueError(f"decoder with n_modes={K}: pass mode=k (0..{K - 1})")
        m = torch.as_tensor(mode, dtype=torch.long, device=device)
        m = m.expand(B) if m.dim() == 0 else m
        if m.shape != (B,) or bool((m < 0).any()) or bool((m >= K).any()):
            raise ValueError(f"mode must be in 0..{K - 1} (scalar or one per row)")
        return m

    def _trunk(self, z: torch.Tensor, gb: GraphBatch, film_z: bool = False, mode=None):
        """Token stream after all blocks; with ``film_z`` the batch is [z; 0] (2B rows, shared weights).
        Returns (xin, xh1, xh2, xout), hidden slots centred as configured."""
        cfg = self.cfg
        B = z.shape[0]
        mi = self._mode_index(mode, B, z.device)
        I, Hd = gb.n_in, cfg.hidden
        tin, tout = self.morph(gb)
        if cfg.port_embed:
            if tin.shape[1] > cfg.port_embed or tout.shape[1] > cfg.port_embed:
                raise ValueError(f"port_embed {cfg.port_embed} < ports ({tin.shape[1]} in, {tout.shape[1]} out)")
            tin = tin + self.in_port_emb[:tin.shape[1]]
            tout = tout + self.out_port_emb[:tout.shape[1]]
        x = torch.cat([tin + self.type_emb[0], self.slots1[None].expand(B, -1, -1),
                       self.slots2[None].expand(B, -1, -1), tout + self.type_emb[1]], 1)
        ones = gb.in_mask.new_ones(B, 2 * Hd)
        mask = torch.cat([gb.in_mask, ones, gb.out_mask], 1)
        film_emb = None
        if film_z:
            z = torch.cat([z, torch.zeros_like(z)], 0)
            x, mask = torch.cat([x, x], 0), torch.cat([mask, mask], 0)
            mi = None if mi is None else torch.cat([mi, mi], 0)
            if mi is None:
                film_emb = self.film_embed(z)
            else:
                film_emb = self.film_embed[1](self.film_embed[0](z) + self.mode_film[mi])
        cond = self.ln_cond(self.z_proj(z).view(z.shape[0], cfg.cond_tokens, cfg.d))
        if mi is not None:
            cond = torch.cat([cond, self.mode_emb[mi][:, None, :]], 1)
        for blk in self.blocks:
            x = blk(x, mask, cond, film_emb)
        x = self.ln_f(x)
        xin, xh1, xh2, xout = x[:, :I], x[:, I:I + Hd], x[:, I + Hd:I + 2 * Hd], x[:, I + 2 * Hd:]
        if cfg.center_slots:
            m1, m2 = xh1.mean(1, keepdim=True), xh2.mean(1, keepdim=True)
            xh1 = (xh1 - m1) + self.common_mode_alpha[0] * m1
            xh2 = (xh2 - m2) + self.common_mode_alpha[1] * m2
        return xin, xh1, xh2, xout

    def _scores(self, toks, heads, gb: GraphBatch):
        """Raw (Q K^T / sqrt(e)) per layer on present pairs, and raw biases, for one head set."""
        xin, xh1, xh2, xout = toks
        (q1, k1, q2, k2, q3, k3), (bh1, bh2, bh3) = heads
        dt = xin.dtype
        B, Hd = xin.shape[0], self.cfg.hidden
        im, om = gb.in_mask.to(dt), gb.out_mask.to(dt)
        hm = im.new_ones(B, Hd)
        s = [self._qk(q1(xh1), k1(xin), hm, im), self._qk(q2(xh2), k2(xh1), hm, hm),
             self._qk(q3(xout), k3(xh2), om, hm)]
        b = [bh1(xh1).squeeze(-1), bh2(xh2).squeeze(-1), bh3(xout).squeeze(-1) * om]
        return s, b

    def _base_heads(self):
        return (self.q1, self.k1, self.q2, self.k2, self.q3, self.k3), (self.bh1, self.bh2, self.bh3)

    def _delta_heads(self):
        return (self.dq1, self.dk1, self.dq2, self.dk2, self.dq3, self.dk3), (self.dbh1, self.dbh2, self.dbh3)

    def _layer_scales(self, gb: GraphBatch, dtype) -> list[torch.Tensor]:
        gain = self.log_gain.exp()
        fan1 = gb.in_mask.to(dtype).sum(1).clamp_min(1.0)
        Hd = self.cfg.hidden
        return [(gain[0] / fan1.sqrt())[:, None, None], gain[1] / math.sqrt(Hd), gain[2] / math.sqrt(Hd)]

    def _pack(self, ws, bs, gb: GraphBatch, z: torch.Tensor) -> WeightBatch:
        B, I, Hd = z.shape[0], gb.n_in, self.cfg.hidden
        hm = gb.in_mask.new_ones(B, Hd)
        return WeightBatch(ws[0], bs[0], ws[1], bs[1], ws[2], bs[2], gb.in_mask, hm, hm, gb.out_mask,
                           z.new_zeros(B, I, 3))

    def forward(self, z: torch.Tensor, gb: GraphBatch, mode=None) -> WeightBatch:
        if self.cfg.film:
            base, delta = self.decompose(z, gb, mode)
            return replace(base, w1=base.w1 + delta.w1, b1=base.b1 + delta.b1, w2=base.w2 + delta.w2,
                           b2=base.b2 + delta.b2, w3=base.w3 + delta.w3, b3=base.b3 + delta.b3)
        toks = self._trunk(z, gb, mode=mode)
        s, b = self._scores(toks, self._base_heads(), gb)
        sc = self._layer_scales(gb, z.dtype)
        ws = [self._normalize(si, mi) * c for (si, mi), c in zip(s, sc)]
        return self._pack(ws, b, gb, z)

    def decompose(self, z: torch.Tensor, gb: GraphBatch, mode=None) -> tuple[WeightBatch, WeightBatch]:
        """FiLM decoder only: (W_base(G), W_delta(z, G)) with W = W_base + W_delta and W_delta(0, G) = 0.
        With mode tokens the base is W_base(G, e_k) (the mode token is in both trunk halves)."""
        if not self.cfg.film:
            raise ValueError("decompose needs DecoderConfig(film=True)")
        B = z.shape[0]
        toks = self._trunk(z, gb, film_z=True, mode=mode)
        tz = tuple(t[:B] for t in toks)
        t0 = tuple(t[B:] for t in toks)
        sb, bb = self._scores(t0, self._base_heads(), gb)
        dz, dbz = self._scores(tz, self._delta_heads(), gb)
        d0, db0 = self._scores(t0, self._delta_heads(), gb)
        sc = self._layer_scales(gb, z.dtype)
        dscale = self.delta_log_scale.exp()
        wb_, wd_ = [], []
        for i, ((s0, m), (sz, _), (s00, _), c) in enumerate(zip(sb, dz, d0, sc)):
            r = self._rms(s0, m)          # the base's per-policy RMS sets the units of both parts
            wb_.append(s0 / r * c)
            wd_.append((sz - s00) / r * c * dscale[i])
        bd_ = [(x - y) * dscale[i] for i, (x, y) in enumerate(zip(dbz, db0))]
        return self._pack(wb_, bb, gb, z), self._pack(wd_, bd_, gb, z)

    def _qk(self, q, k, dmask, smask):
        m = dmask[:, :, None] * smask[:, None, :]
        return (q @ k.transpose(1, 2)) / math.sqrt(self.cfg.emit_dim) * m, m

    def _rms(self, w, m):
        if self.cfg.emit_norm != "rms":
            return w.new_ones(w.shape[0], 1, 1)
        return ((w * w).sum((1, 2)) / m.sum((1, 2)).clamp_min(1.0) + 1e-8).sqrt()[:, None, None]

    def _normalize(self, w, m):
        return w / self._rms(w, m)

    @torch.no_grad()
    def calibrate_gains(self, z: torch.Tensor, gb: GraphBatch, obs_g: torch.Tensor,
                        targets: tuple[float, float, float] = (1.0, 1.0, 0.5), iters: int = 3,
                        mode=None) -> list[float]:
        """Set per-layer gains so pre-activation stds on real states hit ``targets`` at step 0."""
        for _ in range(iters):
            wb = self(z, gb, mode=mode) if mode is not None else self(z, gb)
            x = obs_g * wb.in_mask[:, None, :].to(obs_g.dtype)
            a1 = x @ wb.w1.transpose(1, 2) + wb.b1[:, None]
            h1 = torch.tanh(a1)
            a2 = h1 @ wb.w2.transpose(1, 2) + wb.b2[:, None]
            h2 = torch.tanh(a2)
            a3 = h2 @ wb.w3.transpose(1, 2) + wb.b3[:, None]
            om = wb.out_mask[:, None, :].expand_as(a3)
            stds = [a1.std().item(), a2.std().item(), a3[om].std().item()]
            for i, (s, t) in enumerate(zip(stds, targets)):
                if s > 1e-8:
                    self.log_gain[i] += math.log(t / s)
        return [float(v) for v in self.log_gain.exp()]

    @torch.no_grad()
    def export_artifact(self, z: torch.Tensor, target_graph: MorphologyGraph, meta: dict | None = None,
                        mode=None) -> PolicyArtifact:
        """Decode once and detach to a standalone 128-128 tanh ``PolicyArtifact`` on G."""
        return export_decoded(self, z, target_graph, meta, mode=mode)


@torch.no_grad()
def export_decoded(decoder: nn.Module, z: torch.Tensor, target_graph: MorphologyGraph,
                   meta: dict | None = None, mode=None) -> PolicyArtifact:
    """Run any decoder D(z, G) once and serialize its actor as an ordinary ``PolicyArtifact``.

    The G input scaling becomes the artifact's unclipped normalizer; arrays are float64
    copies of the decoded tensors, so the artifact needs neither z nor the decoder.
    """
    p0 = next(decoder.parameters())
    z = z.reshape(1, -1).to(device=p0.device, dtype=p0.dtype)
    gb = collate_graphs([target_graph], dtype=p0.dtype).to(p0.device)
    wb = decoder(z, gb) if mode is None else decoder(z, gb, mode=mode)
    cvt = lambda t: t[0].detach().cpu().double().numpy()
    c, s = g_input_scaling(target_graph)
    I, O = target_graph.obs_dim, target_graph.act_dim
    H1, H2 = wb.w1.shape[1], wb.w2.shape[1]
    return PolicyArtifact(
        weights=[cvt(wb.w1)[:, :I], cvt(wb.w2), cvt(wb.w3)[:O]],
        biases=[cvt(wb.b1), cvt(wb.b2), cvt(wb.b3)[:O]],
        graph=target_graph,
        normalizer=ObsNormalizer(mean=np.asarray(c, np.float64), denom=np.asarray(s, np.float64),
                                 clip=None, eps=0.0, eps_placement="g_input_scaling"),
        meta=dict(meta or {}, decoded_by=type(decoder).__name__, widths=[H1, H2],
                  input_scaling="g_input_scaling", **({} if mode is None else {"mode": int(mode)})))
