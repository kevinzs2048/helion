"""D1a-2: the C diagnostic kernel with its partial in PHYSICAL VTCM.

Diagnostic build. No mode is registered, mode 17 is not touched, and the parked
modes 18/19 are not involved.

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

MODE = fused.MODE_Q4_FUSED_U8_F32_V1        # ridden, NOT registered anew
SCRATCH_MAX_D = 16
CANARY_BYTES = 128
CANARY_WORD = 0xC0DECAFE

# `eps` selects the kernel on a per-call basis, so A and C are one build.
VARIANT_A = 0   # fused_hvx: the mode-17 qf32 algorithm, untouched
VARIANT_C = 1   # fused_hvx_vtcm: VTCM scratch + scalar IEEE epilogue
VARIANT_S = 2   # fused_scalar: the device's own scalar IEEE gold

# The diagnostic counter block. The first six slots keep fused.CN_* meanings so
# the shared adapter's accounting still reads the same; the rest are D1a-2's.
CN_TOTAL, CN_QF32, CN_FB, CN_DOTBLK, CN_TERMS, CN_PARTIAL_DDR = range(6)
(CN_VTCM_REQUESTED, CN_VTCM_GRANTED, CN_VTCM_PEAK_USED, CN_ACQUIRE,
 CN_RELEASE, CN_CANARY_CHECKS, CN_VTCM_BASE_ADDR, CN_SCRATCH_ADDR) = range(6, 14)
CN_SLOTS = 14
CN_NAMES = ("output_elements", "qf32_lanes", "fallback_lanes",
            "integer_dot_blocks", "qf32_terms", "partial_ddr_bytes",
            "vtcm_requested_bytes", "vtcm_granted_bytes",
            "partial_vtcm_peak_bytes", "vtcm_acquires", "vtcm_releases",
            "canary_checks", "vtcm_base_addr", "scratch_addr")

_PRELUDE = f"""
#define HFU_MAX_D {SCRATCH_MAX_D}
#define HFU_CANARY_BYTES {CANARY_BYTES}
#define HFU_CANARY_WORD 0x{CANARY_WORD:08X}u

/* A canary is a full 128-byte block on each side of the scratch: the stores it
 * guards against are vector stores, and a single guard word could be stepped
 * over by one. */
static void hfu_canary_fill(unsigned int* p) {{
    for (unsigned int i = 0; i < HFU_CANARY_BYTES / 4u; ++i) p[i] = HFU_CANARY_WORD;
}}
static int hfu_canary_ok(const unsigned int* p) {{
    for (unsigned int i = 0; i < HFU_CANARY_BYTES / 4u; ++i)
        if (p[i] != HFU_CANARY_WORD) return 0;
    return 1;
}}
"""

_DECLS_OLD = ("    const HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);\n"
              "    float accbuf[32];")

_DECLS_NEW = """    const HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    /* ---- ONE VTCM lease for this RPC, shared by every (m, tile) ----------
     * Taken after the scale validation, so an invalid blob never acquires; and
     * released on every path out of this function, exactly once. The lease is
     * a local: there is nowhere for it to survive the call. */
    helion_vtcm_lease lease;
    const unsigned int partial_bytes = (unsigned int)D * 64u * 4u;
    const unsigned int scratch_bytes = (partial_bytes + 127u) & ~127u;
    /* +128 lets the base be rounded UP to a 128-byte boundary without running
     * past the grant; the two canary blocks bracket the scratch. */
    const unsigned int request_bytes =
        scratch_bytes + 2u * HFU_CANARY_BYTES + 128u;
    int* scr;
    unsigned int* canary_lo;
    unsigned int* canary_hi;
    int vrc;
    if (D > HFU_MAX_D) return HEX_KSTAT_PARTIAL_LEN;
    vrc = helion_vtcm_acquire(&lease, request_bytes, 1000000u);
    if (vrc != HEX_OK) return vrc;
    {
        unsigned char* a128 = (unsigned char*)
            (((unsigned long)lease.base + 127ul) & ~127ul);
        canary_lo = (unsigned int*)a128;
        scr = (int*)(a128 + HFU_CANARY_BYTES);
        canary_hi = (unsigned int*)((unsigned char*)scr + scratch_bytes);
        hfu_canary_fill(canary_lo);
        hfu_canary_fill(canary_hi);
    }
    if (counters) {
        for (int i = 6; i < 14; ++i) counters[i] = 0;
        counters[6] = (int)request_bytes;          /* vtcm_requested_bytes */
        counters[7] = (int)lease.granted_bytes;    /* vtcm_granted_bytes */
        counters[8] = (int)partial_bytes;          /* partial_vtcm_peak_bytes */
        counters[9] = 1;                           /* vtcm_acquires */
        /* The addresses themselves: whether the partial is physically in the
         * lease is a question about pointers, and the host can only answer it
         * if the device reports the pointers rather than describing them. */
        counters[12] = (int)((unsigned long)lease.base & 0xFFFFFFFFul);
        counters[13] = (int)((unsigned long)scr & 0xFFFFFFFFul);
    }"""

_EPILOGUE_NEW = """                /* D1a-2: the int32 partial for this (tile, d) goes to the
                 * VTCM scratch of THIS RPC's lease, reused by the next d and
                 * the next tile. No [M, D, N] array exists, and the bytes are
                 * not in DDR at all -- the address chain starts at the lease
                 * pointer, which the disassembly gate checks. */
                *(HVX_UVector*)(scr + (long)d * 64 +  0) = a0;
                *(HVX_UVector*)(scr + (long)d * 64 + 32) = a1;
                if (counters) { counters[3] += 64; counters[4] += 64; }
            }
            /* scalar IEEE epilogue: per lane, d ASCENDING, read from VTCM.
             * The frozen statement order -- separate multiply and add, no FMA,
             * no qf32 -- so this is bit-identical to the scalar path. */
            for (int j = 0; j < 64; ++j) {
                const int n = nt * 64 + j;
                float acc = 0.0f;
                for (int d = 0; d < D; ++d) {
                    float p = (float)scr[(long)d * 64 + j];
                    float term = p * wscale[(long)d * N + n];
                    acc = acc + term;
                }
                float o = acc * ascale[m];
                if (!hepi_finite(o)) {
                    helion_vtcm_release(&lease);
                    if (counters) counters[10] = 1;
                    return HEX_KSTAT_NUMERIC_OVERFLOW;
                }
                out[m * N + n] = o;
                if (counters) counters[0]++;
            }
            /* every tile, immediately: a stray store is attributed to the tile
             * that made it instead of being found at the end of the call */
            if (!hfu_canary_ok(canary_lo) || !hfu_canary_ok(canary_hi)) {
                helion_vtcm_release(&lease);
                if (counters) counters[10] = 1;
                return HEX_KSTAT_VTCM_CANARY_FAILED;
            }
            if (counters) counters[11]++;
"""


def vtcm_kernel_fn() -> str:
    """The VTCM variant of ``fused_hvx``, named ``fused_hvx_vtcm``.

    Only the function is emitted: it lives in the SAME translation unit as
    ``fused.KERNEL_C``, so A (the mode-17 algorithm) and C (this one) are one
    build and one session, and the comparison between them cannot be a
    comparison between two compilations.
    """
    k = fused.KERNEL_C
    a = k.index("                /* convert + scale")
    b = k.index("            }\n        }\n    }\n    return HEX_OK;", a)
    # The replacement closes the 64-lane loop itself (it has to: the canary
    # check runs after that loop and before the tile ends), so the original's
    # matching brace is dropped rather than left to close a loop twice.
    rest = k[b:]
    assert rest.startswith("            }\n")
    rest = rest[len("            }\n"):]
    out = k[:a] + _EPILOGUE_NEW + rest
    out = out.replace(_DECLS_OLD, _DECLS_NEW, 1)

    tail = "        }\n    }\n    return HEX_OK;\n}\n"
    assert out.endswith(tail), "fused_hvx is expected to be the last function"
    out = out[: out.rfind(tail)] + (
        "        }\n    }\n"
        "    helion_vtcm_release(&lease);\n"
        "    if (counters) counters[10] = 1;\n"
        "    return HEX_OK;\n}\n")

    # keep ONLY the function: HFU_MAX_N and hfu_colsafe are already defined by
    # fused.KERNEL_C in this translation unit
    fn = out[out.index("int fused_hvx("):]
    fn = fn.replace("int fused_hvx(", "int fused_hvx_vtcm(", 1)
    return _PRELUDE + fn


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
              float*, int, int, int, int, int*);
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
        if ((int)eps == {VARIANT_C})
            return fused_hvx_vtcm(in0, (const void*)(in1 + mp.packed_off),
                    (const float*)(const void*)(in1 + mp.scale_off),
                    (const float*)(const void*)in2,
                    (float*)(void*)out0, M, K, N, 1, {cptr});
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
