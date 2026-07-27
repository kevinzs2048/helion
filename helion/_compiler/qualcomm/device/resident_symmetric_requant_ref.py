"""F-A7.3 independent host reference for symmetric resident requant.

This oracle is intentionally independent of both the production Torch bridge
and the native-C renderer.  Tests compare each implementation separately to
``activation_bridge.quantize_activation_per_token(..., symmetric=True)``.
"""

from __future__ import annotations

import numpy as np

from . import resident_q8_ref as q8ref


def resident_symmetric_requant_u8(
    x: np.ndarray, *, M: int, N: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize fp32[M,N] into the resident symmetric u8 envelope.

    The signed-domain contract is per-token ``scale=max(abs(row))/127``, clamped
    through ``max(abs(row)) >= 1e-12``, ``zp_s8=0``, and round-to-nearest with
    ties-to-even.  The resident envelope converts to the uint8 carrier, so it
    stores ``q_u8=q_s8+128`` and the constant ``zp_u8=128`` followed by fp32
    scales, one of each qparam per row.
    """
    q8ref._refuse_on_board("resident_symmetric_requant_u8")
    rows = np.ascontiguousarray(x, dtype=np.float32)
    if rows.shape != (M, N):
        raise ValueError(
            f"symmetric requant input shape {rows.shape} != declared {(M, N)}"
        )
    amax = np.max(np.abs(rows), axis=1).astype(np.float32)
    amax = np.maximum(amax, np.float32(1e-12))
    scale = (amax / np.float32(127.0)).astype(np.float32)
    scaled = (rows / scale[:, None]).astype(np.float32)
    q_s8 = np.clip(np.rint(scaled), -128, 127).astype(np.int8)
    q_u8 = (q_s8.astype(np.int16) + 128).astype(np.uint8)
    zp_u8 = np.full((M,), 128, dtype=np.int32)
    return q_u8, zp_u8, scale
