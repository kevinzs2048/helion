"""int4 nibble-partial -- STEP 1 surface: the real carrier + region capture.

This is the first step of the int4 partial (matmul-region recognition + emit),
the sibling of ``q8_partial_jit``. It carries a REAL ``@helion.kernel`` matmul
(``matmul_u8_i4`` below, in this file so its source is readable by the compiler)
and captures the region-lowered C emitted under the internal ``q4_partial_i32``
target. NO test kernel impersonates the region: the source is the compiler's own
matmul-region lowering (``c_ast_walker._emit_q4_partial_region_c``).

DELIBERATELY NOT HERE YET (await the formal int4 work order + the A/B convergence
on nibble layout / signed decode / correction): the device-JIT bridge
(BufferSpec/adapter), the content ``build_id``, and any manifest. Step 1 wires the
recognition + emit only; it re-emits the mode-11 golden verbatim and commits to no
new nibble/decode/correction decision.

The carrier's weight is an int8 tensor holding LOGICAL int4 values in [-8, 7]
(int4 rides the int8 carrier). Its user-visible meaning is the merged [M, N]
matmul; under the ``q4_partial_i32`` scope its recognized K-loop region lowers to
the int32 [M, D, N] nibble-partial out-gate.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

from . import c_ast_walker as walker
from . import matmul_target as mt


@helion.kernel(backend="qualcomm",
               configs=[helion.Config(block_sizes=[32, 32, 256])])
def matmul_u8_i4(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The carrier u8xi4 matmul (int4 logical weight on an int8 carrier). Its
    user-visible result is the merged [M, N] int32 matmul; under the
    q4_partial_i32 target its recognized K-loop region lowers to the int32
    [M, D, N] nibble-partial out-gate."""
    M, K = a.shape
    K2, N = w.shape
    out = torch.empty([M, N], dtype=torch.int32, device=a.device)
    for tm, tn in hl.tile([M, N]):
        acc = hl.zeros([tm, tn], dtype=torch.int32)
        for tk in hl.tile(K):
            acc = torch.addmm(acc, a[tm, tk], w[tk, tn])
        out[tm, tn] = acc
    return out


class Q4PartialSourceError(RuntimeError):
    """The compile did not produce a region-lowered int4 partial compute kernel."""


def capture_partial_source(m: int, k: int, n: int, kernel=matmul_u8_i4,
                           path: str = "slow") -> str:
    """Compile ``kernel`` under q4_partial_i32 at ``path`` and return the region-
    lowered C.

    The trigger inputs are throwaway torch tensors of the given shape (only the
    SHAPE drives region recognition; the values never reach the device). The
    compile is expected to stop once the region has emitted its device kernel; a
    later exception from the unfinished merged-[M,N] host wrapper is swallowed.
    """
    from . import hexagon_jit as hj

    act = torch.zeros((m, k), dtype=torch.uint8)
    # logical int4 values in [-8, 7] on the int8 carrier.
    weight = torch.zeros((k, n), dtype=torch.int8)
    captured: dict[str, str] = {}
    original = walker._emit_matmul_region_c

    def hook(name, params, call, p):
        c = original(name, params, call, p)
        captured["source"] = c
        return c

    walker._emit_matmul_region_c = hook
    try:
        with mt.matmul_target_scope(mt.TARGET_Q4_PARTIAL_I32), \
                hj.path_scope(path):
            try:
                kernel(act, weight)
            except Exception:
                pass
    finally:
        walker._emit_matmul_region_c = original

    src = captured.get("source")
    if not src or "_hexkl_q4_partial_" not in src:
        raise Q4PartialSourceError(
            "no q4_partial region compute kernel was emitted -- the matmul "
            "region was not recognized under the q4_partial_i32 target")
    return src
