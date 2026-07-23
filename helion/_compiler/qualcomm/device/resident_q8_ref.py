"""Phase F-A3.2: host source of truth for the two resident GPT-2 layer-0
``mlp.c_fc`` kernels (resident ABI v3, modes 513/514).

ONE definition of the numeric contract, read by the off-board executor model, the
native DSP kernel port, and the identity checks alike:

* ``resident_q8_projection`` (mode 513, ``f_a3_q8_projection_m1``): the resident
  Q8 fused projection K1. It reads the activation (in0, uint8 [M,K]), the packed
  weight blob (in1), and the qparam record (in2 = azp int32[M] + ascale fp32[M]),
  and produces the pre-bias fp32 result [M,N]. Bit-exact vs the frozen Phase-D
  epilogue: corrected int32 partial ``raw_u8_dot - azp*sumw`` per group, D
  strictly ascending, separate fp32 multiply/add, ``ascale`` applied once at end.
* ``resident_bias_add`` (mode 514, ``f_a3_bias_add_f32``): the resident
  elementwise fp32 per-column bias-add K2. It reads K1's resident pre-bias (in0,
  fp32 [M,N]) and the per-column bias (in1, fp32 [N]) and produces the final
  fp32 result op-by-op.

The projection recovers the logical weight, per-group scale, and per-group
weight-sum FROM the blob, so the blob is the single packed source; no separate
weight tensor is threaded.
"""

from __future__ import annotations

import contextlib
import threading

import numpy as np
import torch

from .. import pack_format as pf
from ..weight_pack import unpack_q8x4x2

_LAYOUT = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1
_K_BLOCK = pf.K_BLOCK  # 256


class ResidentOracleOnBoardPathError(RuntimeError):
    """The board-free numeric oracle was entered on a board path.

    ``resident_q8_projection`` / ``resident_bias_add`` are the HOST source of
    truth: they exist for the off-board numeric model and identity checks. On a
    real board the DSP produces the resident pre_bias (K1) and the resident
    final (K2), so recomputing either on the host would be a silent substitution
    masquerading as a residency result. The board driver arms
    :func:`board_path_guard` around its DSP chain; if control ever reaches an
    oracle under that guard, it fails loud here rather than returning plausible
    bytes the caller would mistake for the DSP's own output.
    """


# Thread-local so the guard is scoped to the driving thread, not process-global:
# an off-board model on one thread must keep using the oracle even if a board
# chain runs on another.
_BOARD_PATH = threading.local()


def _on_board_path() -> bool:
    return bool(getattr(_BOARD_PATH, "active", False))


@contextlib.contextmanager
def board_path_guard():
    """Mark the dynamic extent as a board path: any oracle call inside fails loud.

    Re-entrant (nested guards restore the prior state), so a board driver can arm
    it around the whole chain without disturbing an outer scope.
    """
    prev = getattr(_BOARD_PATH, "active", False)
    _BOARD_PATH.active = True
    try:
        yield
    finally:
        _BOARD_PATH.active = prev


def _refuse_on_board(fn_name: str) -> None:
    if _on_board_path():
        raise ResidentOracleOnBoardPathError(
            f"{fn_name} is the board-free host oracle; on a board path the DSP "
            "authors the resident result, so the host must not recompute it. "
            "Reaching this is a silent-host-fallback bug, not a residency result."
        )


def _unpack_blob(blob: bytes, K: int, N: int):
    """Recover (w_logical[K,N] int64, wscale[D,N] fp32, sumw[D,N] int64) FROM the
    packed blob -- the single packed source of truth for the weight material."""
    geo = pf.blob_geometry(_LAYOUT, K, N)
    D = K // _K_BLOCK
    body = np.frombuffer(
        blob[geo.packed_off:geo.packed_off + geo.packed_bytes],
        dtype=np.uint8).astype(np.int8)
    w_logical = unpack_q8x4x2(torch.from_numpy(body), K, N).numpy().astype(
        np.int64)
    wscale = np.frombuffer(
        blob[geo.scale_off:geo.scale_off + geo.scale_bytes],
        dtype=np.float32).reshape(D, N).copy()
    sumw = np.frombuffer(
        blob[geo.sumw_off:geo.sumw_off + geo.sumw_bytes],
        dtype=np.int32).reshape(D, N).astype(np.int64)
    return w_logical, wscale, sumw


def _unpack_qparam(in2: bytes, M: int):
    """Split the qparam record into azp int32[M] + ascale fp32[M]."""
    azp = np.frombuffer(in2[:M * 4], dtype=np.int32)
    ascale = np.frombuffer(in2[M * 4:M * 4 + M * 4], dtype=np.float32)
    return azp, ascale


def logical_weight_from_blob(blob: bytes, K: int, N: int) -> np.ndarray:
    """The logical int8 [K,N] weight recovered FROM the packed blob.

    This is the single packed source's view of the weight material -- the tensor
    whose content SHA is the frozen F-B3 ``q8_weight_logical`` identity. Exposed
    so identity checks hash the same recovered weight the projection consumes,
    never a separately threaded copy.
    """
    w_logical, _wscale, _sumw = _unpack_blob(blob, K, N)
    return w_logical.astype(np.int8)


def resident_q8_projection(act_u8: np.ndarray, blob: bytes, in2: bytes, *,
                           M: int, N: int, K: int) -> np.ndarray:
    """Mode 513 K1: pre-bias fp32 [M,N] from the resident Q8 fused projection.

    corrected[m,d,n] = <a_u8[m], w[d,n]> - azp[m] * sumw[d,n]; then
    pre_bias[m,n] = ascale[m] * Sum_d wscale[d,n] * fp32(corrected[m,d,n]),
    D strictly ascending, separate fp32 multiply/add, ascale once at the end.
    """
    _refuse_on_board("resident_q8_projection")
    a = np.ascontiguousarray(act_u8).astype(np.int64).reshape(M, K)
    w_logical, wscale, sumw = _unpack_blob(blob, K, N)
    azp, ascale = _unpack_qparam(in2, M)
    D = K // _K_BLOCK
    acc = np.zeros((M, N), dtype=np.float32)
    for d in range(D):  # D strictly ascending
        sl = slice(d * _K_BLOCK, (d + 1) * _K_BLOCK)
        raw = a[:, sl] @ w_logical[sl, :]                      # [M,N] int64
        corrected = raw - azp[:, None] * sumw[None, d, :]      # [M,N] int64
        acc = acc + corrected.astype(np.float32) * wscale[d].astype(np.float32)
    return (acc * ascale[:, None]).astype(np.float32)


def resident_bias_add(pre_bias: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Mode 514 K2: final[m,n] = pre_bias[m,n] + bias[n], op-by-op fp32."""
    _refuse_on_board("resident_bias_add")
    pre = np.ascontiguousarray(pre_bias, dtype=np.float32)
    b = np.ascontiguousarray(bias, dtype=np.float32)
    return (pre + b[None, :]).astype(np.float32)
