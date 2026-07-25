"""Phase F-A6.1: host source of truth for the two new full-block glue kernels of
the GPT-2 layer-0 block decode (F-B7 single-value contract, frozen commit
``470fc8c95b58afc63abbc05e428ae62791627224``).

Adds two numeric contracts on top of the accepted attention (F-A5) and MLP (F-A4)
slices:

* ``resident_layernorm`` (mode 528, ``f_a6_layernorm_f32``): shape-generic fp32
  LayerNorm over the last dim (768). F-B7 formula:
    mean = mean(x)            (fp32 reduction, computed fp64)
    var  = mean((x-mean)^2)   (BIASED -- divide by N, not N-1)
    y    = (x - mean) * rsqrt(var + eps) * gamma + beta,  eps = 1e-5 (GPT-2)
  Computed fp64 then cast fp32 (the softmax faithfulness discipline). ONE kernel
  reused for BOTH ln_1 and ln_2 -- gamma/beta are ordinary operands, the kernel
  binds no ln_1/ln_2 constant.

* ``resident_ln_requant_u8`` (mode 527, ``f_a6_ln_requant_u8``): requant the
  fp32[1,768] LayerNorm output to a u8 activation envelope. It FORWARDS to the
  frozen 516 requant numeric core (``resident_requant_u8``) -- byte-identical to
  what 516/526 produce on the same input -- but carries its OWN kernel-id / mode
  / build identity (it is NEITHER 526, the attention ctx requant, NOR 516). This
  mirrors the 526->516 forwarding template established in F-A5.

``ln_requant_envelope`` packs the 776-byte activation envelope
(u8[1,768] ++ azp int32 ++ ascale fp32), U8-domain zero-point (azp_s8 + 128),
matching the frozen c_fc/ctx envelope convention.

All oracles are board-free: on a board path the DSP authors the resident result,
so each call refuses via ``_refuse_on_board`` (a host recompute there is a
silent-fallback bug, not a residency result).
"""

from __future__ import annotations

import numpy as np

from . import resident_mlp_ref as mlpref
from . import resident_q8_ref as q8ref

# GPT-2 LayerNorm epsilon (cfg.layer_norm_epsilon); the F-B7 contract pins 1e-5.
LN_EPS = 1e-5


def resident_layernorm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, *,
                       eps: float = LN_EPS) -> np.ndarray:
    """Mode 528: shape-generic fp32 LayerNorm over the last dim.

    ``y = (x - mean) * rsqrt(var + eps) * gamma + beta`` with BIASED variance
    (divide by N). Reduction over the last axis (768); per-row for M>1. Computed
    fp64 then cast fp32 (reference precision, matching the F-A5 softmax
    discipline). gamma/beta are ordinary [N] operands; the same kernel is invoked
    for ln_1 and ln_2 with different gamma/beta.
    """
    q8ref._refuse_on_board("resident_layernorm")
    x64 = np.ascontiguousarray(x, dtype=np.float64)
    g64 = np.ascontiguousarray(gamma, dtype=np.float64).reshape(-1)
    b64 = np.ascontiguousarray(beta, dtype=np.float64).reshape(-1)
    n = x64.shape[-1]
    if g64.shape[0] != n or b64.shape[0] != n:
        raise ValueError(
            f"gamma/beta length {g64.shape[0]}/{b64.shape[0]} != last dim {n}")
    mean = x64.mean(axis=-1, keepdims=True)
    centered = x64 - mean
    var = np.mean(centered * centered, axis=-1, keepdims=True)  # biased (÷N)
    normed = centered / np.sqrt(var + eps)
    y64 = normed * g64 + b64
    return y64.astype(np.float32)


def resident_ln_requant_u8(x: np.ndarray, *, M: int, N: int
                           ) -> tuple[np.ndarray, int, float]:
    """Mode 527: requant fp32 LayerNorm output [M,N] -> u8 + (azp int32, ascale).

    Forwards to the frozen 516 requant numeric core (asymmetric per-token
    int8[-128,127] carried to u8 via +128); a distinct mode/identity because it
    is a separate invoke at the LN->consumer boundary, NOT the 526 attention ctx
    requant and NOT 516 itself. ``azp`` is returned in the s8 domain (the 516
    core's convention); the envelope packer carries the +128 to the u8 domain.
    """
    q8ref._refuse_on_board("resident_ln_requant_u8")
    return mlpref.resident_requant_u8(x, M=M, N=N)


def ln_requant_envelope(x: np.ndarray, *, M: int, N: int) -> bytes:
    """Pack the 776-byte u8 activation envelope for the LN->consumer boundary.

    Layout (matching the frozen c_fc/ctx envelope): u8[1,N] (N B) ++ azp int32
    (4 B, U8-domain zp = azp_s8 + 128) ++ ascale fp32 (4 B). For N=768 this is
    768 + 4 + 4 = 776 bytes.
    """
    q8ref._refuse_on_board("ln_requant_envelope")
    u8, azp_s8, ascale = resident_ln_requant_u8(x, M=M, N=N)
    azp_u8 = int(azp_s8) + 128
    return (np.ascontiguousarray(u8, dtype=np.uint8).tobytes()
            + np.array([azp_u8], dtype=np.int32).tobytes()
            + np.array([ascale], dtype=np.float32).tobytes())
