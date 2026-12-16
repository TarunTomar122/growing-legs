"""The codec module: encoder + slot decoder (+ training-only outcome head), and a factory
for the proposed model and its matched baselines.

Round-5 anti-memorization options (all off by default; a config without them builds the exact
pre-Round-5 module tree, so old checkpoints load strictly and old runs reproduce):

* ``z_vib``: a log-variance head ``z_logvar`` on the encoder's pooled features. The encoder's own
  output is the posterior mean, so ``encode`` / ``encode_batch`` / ``encode_prepared`` (deployment
  and evaluation) stay deterministic ``E(theta, G) -> mu``. Training samples ``mu + sigma * eps``
  (``Codec.encode_stats`` + ``train.py``).
* ``behav_proj``: training-only ``BehaviourProjector`` that maps a specialist's teacher actions on
  shared states to a latent-sized fingerprint embedding (behaviour-anchored InfoNCE in train.py).
  Never used by encode / decode / export.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import torch
from torch import nn

from ..schema import OUTCOME_FIELDS, MorphologyGraph, PolicyArtifact
from .decoder import DecoderConfig, SlotDecoder, export_decoded
from .encoder import EncoderConfig, GMNEncoder, count_parameters, encode_prepared
from .features import (
    CanonStats,
    GraphBatch,
    PreparedPolicy,
    WeightBatch,
    canonicalize_signs_torch,
    prepare_policy,
    to_g_coordinates,
)

KINDS = ("gmn", "2d_gmn", "flat_ae", "g_only", "row_token")


@dataclass
class CodecConfig:
    kind: str = "gmn"
    latent_dim: int = 256
    enc: EncoderConfig = field(default_factory=EncoderConfig)
    dec: DecoderConfig = field(default_factory=DecoderConfig)
    outcome_head: bool = False
    flat_decoder: str = "slot"          # flat_ae only: "slot" (shared slot decoder) | "mlp"
    flat_max_obs: int = 64
    flat_max_act: int = 16
    flat_hidden: int = 384
    row_layers: int = 4                 # row_token only: transformer layers (12.76M encoder vs GMN 13.41M)
    z_vib: bool = False                 # Round 5: log-variance head (training-time posterior sampling)
    behav_proj: bool = False            # Round 5: training-only behaviour fingerprint projector

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind {self.kind!r} not in {KINDS}")
        if self.kind == "2d_gmn":
            self.latent_dim = 2
        self.enc = replace(self.enc, latent_dim=self.latent_dim)
        self.dec = replace(self.dec, latent_dim=self.latent_dim)

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> CodecConfig:
        d = dict(d)
        d["enc"] = EncoderConfig(**d["enc"])
        d["dec"] = DecoderConfig(**d["dec"])
        return CodecConfig(**d)


class OutcomeHead(nn.Module):
    """Training-only P(z) -> standardized OutcomeDescriptors (masked loss)."""

    def __init__(self, latent_dim: int, hidden: int = 256, n_out: int = len(OUTCOME_FIELDS)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim, hidden), nn.GELU(), nn.Linear(hidden, n_out))

    def forward(self, z):
        return self.net(z)


VIB_INIT_LOGVAR = -4.0       # sigma ~ 0.14 at step 0: z starts informative, the KL then shapes it
VIB_LOGVAR_RANGE = (-12.0, 6.0)


class BehaviourProjector(nn.Module):
    """Training-only behaviour fingerprint -> embedding in R^latent.

    Input per row: G-coordinate states ``obs_g`` (B, S, I), teacher actions ``act`` (B, S, O) on
    those states and their within-group residual ``act - group mean`` (same shape). Rows of one
    same-body group share their states, so within a group the rows differ only in behaviour.
    Each state's [obs_g, act, residual] (zero-padded to fixed widths) goes through a per-state MLP,
    the result is mean-pooled over states and projected. The fingerprint is the teacher's function
    on the shared states, never its weights.
    """

    def __init__(self, latent_dim: int, max_obs: int = 64, max_act: int = 16, hidden: int = 256):
        super().__init__()
        self.max_obs, self.max_act = max_obs, max_act
        self.state = nn.Sequential(nn.Linear(max_obs + 2 * max_act, hidden), nn.GELU(),
                                   nn.Linear(hidden, hidden), nn.GELU())
        self.out = nn.Linear(hidden, latent_dim)

    def forward(self, obs_g: torch.Tensor, act: torch.Tensor, resid: torch.Tensor) -> torch.Tensor:
        I, O = obs_g.shape[-1], act.shape[-1]
        if I > self.max_obs or O > self.max_act:
            raise ValueError(f"behaviour projector sizes exceeded: I={I} O={O}")
        pad = nn.functional.pad
        x = torch.cat([pad(obs_g, (0, self.max_obs - I)), pad(act, (0, self.max_act - O)),
                       pad(resid, (0, self.max_act - O))], -1)
        return self.out(self.state(x).mean(1))


class Codec(nn.Module):
    """E(theta, G) -> z -> D(z, G). ``encoder`` is None for the G-only baseline (z = 0)."""

    def __init__(self, cfg: CodecConfig, encoder: nn.Module | None, decoder: nn.Module,
                 canonical_input: bool = True):
        super().__init__()
        self.cfg = cfg
        self.encoder = encoder
        self.decoder = decoder
        self.canonical_input = canonical_input   # encoder reads sign-canonical weights
        self.outcome_head = OutcomeHead(cfg.latent_dim) if cfg.outcome_head else None
        # Round-5 modules are created after every pre-existing one and only when enabled, so the
        # default build draws exactly the same initial weights as before.
        self.z_logvar = None
        if cfg.z_vib and encoder is not None:
            if not hasattr(encoder, "features"):
                raise ValueError(f"{cfg.kind}: encoder exposes no pooled features for a VIB head")
            self.z_logvar = nn.Linear(encoder.feature_dim, cfg.latent_dim)
            nn.init.zeros_(self.z_logvar.weight)
            nn.init.constant_(self.z_logvar.bias, VIB_INIT_LOGVAR)
        self.behav_proj = (BehaviourProjector(cfg.latent_dim, cfg.flat_max_obs, cfg.flat_max_act)
                           if cfg.behav_proj else None)

    @property
    def latent_dim(self) -> int:
        return self.cfg.latent_dim

    @property
    def has_encoder(self) -> bool:
        return self.encoder is not None

    def encode_batch(self, wb: WeightBatch, gb: GraphBatch) -> torch.Tensor:
        if self.encoder is None:
            return wb.w1.new_zeros(wb.batch_size, self.latent_dim)
        return self.encoder(wb, gb)

    def encode_stats(self, wb: WeightBatch, gb: GraphBatch) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(mu, logvar): ``mu`` equals ``encode_batch``; ``logvar`` is None without a VIB head."""
        if self.encoder is None or self.z_logvar is None:
            return self.encode_batch(wb, gb), None
        h = self.encoder.features(wb, gb)
        return self.encoder.head(h), self.z_logvar(h).clamp(*VIB_LOGVAR_RANGE)

    def reencode(self, wb: WeightBatch, gb: GraphBatch, canonicalize: bool = True) -> torch.Tensor:
        """Encode decoder output (cycle consistency); canonicalizes signs for the GMN reader."""
        if self.canonical_input and canonicalize:
            wb = canonicalize_signs_torch(wb)
        return self.encode_batch(wb, gb)

    def decode(self, z: torch.Tensor, gb: GraphBatch) -> WeightBatch:
        return self.decoder(z, gb)

    @torch.no_grad()
    def encode(self, artifact: PolicyArtifact, graph: MorphologyGraph) -> torch.Tensor:
        """Deployment API: E(theta, G) -> z from weights and G only."""
        if self.encoder is None:
            p = next(self.parameters())
            return torch.zeros(self.latent_dim, device=p.device, dtype=p.dtype)
        was = self.training
        self.eval()
        try:
            if self.canonical_input:
                prep = prepare_policy(artifact, graph)
            else:   # raw readers never canonicalize, so sign ties cannot fail them
                raw = to_g_coordinates(artifact, graph)
                prep = PreparedPolicy(graph, raw, [raw], CanonStats())
            return encode_prepared(self.encoder, [prep])[0]
        finally:
            self.train(was)

    @torch.no_grad()
    def export_artifact(self, z: torch.Tensor, target_graph: MorphologyGraph, meta: dict | None = None
                        ) -> PolicyArtifact:
        return export_decoded(self.decoder, z, target_graph, dict(meta or {}, codec_kind=self.cfg.kind))

    def parameter_counts(self) -> dict:
        d = {"encoder": count_parameters(self.encoder) if self.encoder is not None else 0,
             "decoder": count_parameters(self.decoder),
             "outcome_head": count_parameters(self.outcome_head) if self.outcome_head is not None else 0}
        if self.z_logvar is not None:
            d["z_logvar"] = count_parameters(self.z_logvar)
        if self.behav_proj is not None:
            d["behav_proj"] = count_parameters(self.behav_proj)
        d["encoder_decoder"] = d["encoder"] + d["decoder"]
        d["total"] = count_parameters(self)
        return d


def build_codec(cfg: CodecConfig) -> Codec:
    if cfg.kind in ("gmn", "2d_gmn"):
        return Codec(cfg, GMNEncoder(cfg.enc), SlotDecoder(cfg.dec), canonical_input=True)
    from . import baselines
    if cfg.kind == "g_only":
        return baselines.g_only(cfg)
    if cfg.kind == "flat_ae":
        return baselines.flat_ae(cfg)
    if cfg.kind == "row_token":
        return baselines.row_token(cfg)
    raise ValueError(cfg.kind)
