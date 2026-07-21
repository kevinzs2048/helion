"""D1a-2 / D2.1: the DIAGNOSTIC twin of mode 18's kernel.

Diagnostic build. It registers no mode of its own: the adapter rides mode 17's
selector and picks the kernel per call from ``eps``, so A (mode 17's algorithm),
C (mode 18's kernel) and the device's scalar gold share one build and one
session. Mode 17's text is read, never modified.

Since D2.1 the kernel body comes from ``fused.scalar_epi_kernel_fn`` -- the same
generator production mode 18 uses -- with fault injection enabled. There is one
algorithm here, not a copy of one.

D1.5 measured this kernel with the partial in a 128-byte-aligned tile-local
array. That array is tile-local and never reaches DDR, but "never reaches DDR"
was an argument from the source, not a physical fact: the compiler is free to
put it on the stack, and the stack is DDR. D1a-2 removes the argument by putting
the partial in a VTCM lease taken through the shared helper, and then proves it
from the disassembly and the addresses rather than from the C.

What changes against the D1.5 kernel, and nothing else:

* ONE lease per RPC (not per tile, not per call to the dot), acquired after the
  scale validation and released on EVERY exit exactly once;
* the scratch is derived from the lease pointer by 128-byte alignment, with a
  128-byte canary block on each side of it;
* both canaries are checked after every N tile, so a stray store is attributed
  to the tile that made it rather than discovered at the end;
* the counters carry the three sizes that must never be conflated -- the partial
  the algorithm actually touches, the request including alignment and canaries,
  and the lease the hardware actually charged.

The integer dot is untouched: it is the text of ``fused.KERNEL_C``, reached by
rewriting one region, so it cannot drift from mode 17's. A test asserts the dot
region appears in the derived source verbatim.
"""

from __future__ import annotations

from helion._compiler.qualcomm import f32_epilogue as ep
from helion._compiler.qualcomm import fused
from helion._compiler.qualcomm import pack_format as pf

MODE = fused.MODE_Q4_FUSED_U8_F32_V1        # ridden by the adapter, not registered

# `eps` selects the kernel on a per-call basis, so A and C are one build.
VARIANT_A = 0   # fused_hvx: the mode-17 qf32 algorithm, untouched
VARIANT_C = 1   # fused_hvx_vtcm: VTCM scratch + scalar IEEE epilogue
VARIANT_S = 2   # fused_scalar: the device's own scalar IEEE gold

# The kernel body is NOT written here. ``fused.scalar_epi_kernel_fn`` is the one
# generator; production mode 18 and this diagnostic both call it, so there is one
# algorithm rather than two that can drift. The diagnostic asks for the
# fault-injecting variant, which adds a parameter and three injection sites and
# changes nothing inside the dot, the scratch derivation or the epilogue.
SCRATCH_MAX_D = fused.SCALAR_EPI_MAX_D
CANARY_BYTES = fused.CANARY_BYTES
CANARY_WORD = fused.CANARY_WORD

CN_SLOTS = fused.CN_SLOTS_SCALAR_EPI
CN_NAMES = fused.CN_NAMES_SCALAR_EPI

FAULT_NONE = 0
FAULT_RELEASE_AND_FAIL = 1   # release, then report acquire-failed
FAULT_CANARY_LO = 2          # corrupt the leading canary
FAULT_CANARY_HI = 3          # corrupt the trailing canary


def vtcm_kernel_fn() -> str:
    """The diagnostic twin of mode 18's kernel, from the same generator."""
    return fused.scalar_epi_kernel_fn("fused_hvx_vtcm", fault_inject=True)


def kernel_c() -> str:
    """One object holding BOTH kernels: fused_hvx (A) and fused_hvx_vtcm (C)."""
    return (pf.BLOB_CHECK_C
            + '#include "helion_f32_epilogue.h"\n'
            + '#include "helion_vtcm.h"\n'
            + ep.KERNEL_SCALAR_C + ep.KERNEL_HVX_C
            + fused.KERNEL_C + vtcm_kernel_fn())


def adapter_c(with_counters: bool = True) -> str:
    """Mode-17 adapter; ``eps`` selects which kernel runs on this call.

    A and C therefore share the build, the session, the validator, the buffer
    sizes and the fixed per-call overheads. The only difference between an A
    call and a C call is which function the entry point jumps to.
    """
    extra = CN_SLOTS * 4 if with_counters else 0
    cptr = "(int*)(void*)(out0 + M * N * 4)" if with_counters else "0"
    return f"""#include "helion_hexagon_abi.h"
#include "helion_pack_format.h"
#include "helion_f32_epilogue.h"

int fused_hvx(const unsigned char*, const void*, const float*, const float*,
              float*, int, int, int, int, int*);
int fused_hvx_vtcm(const unsigned char*, const void*, const float*, const float*,
              float*, int, int, int, int, int*, int);
int fused_scalar(const unsigned char*, const void*, const float*, const float*,
              float*, int, int, int, int, int*);

int helion_kernel_entry(int mode, int M, int N, int K, float eps,
    const unsigned char* in0, int in0Len, const unsigned char* in1, int in1Len,
    const unsigned char* in2, int in2Len, unsigned char* out0, int out0Len) {{
    if (mode != {MODE}) return HEX_ERR_BAD_MODE;
    if (M <= 0) return HEX_KSTAT_BAD_M;
    {{
        hpk_map mp;
        int rc = hpk_check(in1, in1Len, K, N,
                           HPK_LAYOUT_HELION_Q4X4X2_KBLOCK_V1, &mp);
        if (rc != HEX_OK) return rc;
        if (in0Len != M * K) return HEX_KSTAT_ACT_LEN;
        if (in2Len != M * 4) return HEX_KSTAT_ACT_SCALE_LEN;
        if (out0Len != M * N * 4 + {extra}) return HEX_KSTAT_EPILOGUE_OUT_LEN;
        if (!in0 || !in1 || !in2 || !out0) return HEX_ERR_NULL_USED_BUF;
        if ((int)eps == {VARIANT_S})
            return fused_scalar(in0, (const void*)(in1 + mp.packed_off),
                    (const float*)(const void*)(in1 + mp.scale_off),
                    (const float*)(const void*)in2,
                    (float*)(void*)out0, M, K, N, 1, {cptr});
        if ((int)eps >= {VARIANT_C})
            /* eps == VARIANT_C runs clean; VARIANT_C + f injects fault f */
            return fused_hvx_vtcm(in0, (const void*)(in1 + mp.packed_off),
                    (const float*)(const void*)(in1 + mp.scale_off),
                    (const float*)(const void*)in2,
                    (float*)(void*)out0, M, K, N, 1, {cptr},
                    (int)eps - {VARIANT_C});
        return fused_hvx(in0, (const void*)(in1 + mp.packed_off),
                    (const float*)(const void*)(in1 + mp.scale_off),
                    (const float*)(const void*)in2,
                    (float*)(void*)out0, M, K, N, 1, {cptr});
    }}
}}
"""


def sources() -> tuple[str, str]:
    return kernel_c(), adapter_c()


def assert_shape(ev: dict) -> list[str]:
    """The disassembly contract: HVX dot kept, scalar IEEE epilogue, no qf32."""
    bad = []
    if not ev.get("vrmpy"):
        bad.append("no vrmpy -- the integer dot is not the HVX one")
    if not ev.get("sfmpy") or not ev.get("sfadd"):
        bad.append("no scalar IEEE multiply/add in the epilogue")
    if ev.get("qf32"):
        bad.append("qf32 present -- this is not the scalar IEEE epilogue")
    if ev.get("sffma"):
        bad.append("FMA present -- -ffp-contract=off was defeated")
    return bad
