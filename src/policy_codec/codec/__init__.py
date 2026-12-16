"""Foundation weight-space codec: E(theta, G) -> z -> D(z, G), and matched baselines.

Pure PyTorch + numpy. Nothing in this package imports or calls a simulator (MuJoCo, MJX,
JAX, Brax); the encoder reads only policy weights and the morphology graph.
"""

from .decoder import DecoderConfig, SlotDecoder, apply_weights, export_decoded, to_g_obs
from .encoder import EncoderConfig, GMNEncoder, count_parameters, encode, encode_prepared
from .features import (
                       GraphBatch,
                       TieOverflowError,
                       WeightBatch,
                       canonicalize_signs,
                       canonicalize_signs_torch,
                       collate_graphs,
                       collate_weights,
                       g_input_scaling,
                       prepare_policy,
                       to_g_coordinates,
)
from .model import KINDS, Codec, CodecConfig, build_codec

__all__ = [
                       "KINDS",
                       "Codec",
                       "CodecConfig",
                       "DecoderConfig",
                       "EncoderConfig",
                       "GMNEncoder",
                       "GraphBatch",
                       "SlotDecoder",
                       "TieOverflowError",
                       "WeightBatch",
                       "apply_weights",
                       "build_codec",
                       "canonicalize_signs",
                       "canonicalize_signs_torch",
                       "collate_graphs",
                       "collate_weights",
                       "count_parameters",
                       "encode",
                       "encode_prepared",
                       "export_decoded",
                       "g_input_scaling",
                       "prepare_policy",
                       "to_g_coordinates",
                       "to_g_obs",
]
