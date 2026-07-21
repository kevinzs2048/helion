"""D1.5 carrier 2: the C-diagnostic FUSED kernel. Diagnostic build, no mode.

Same integer dot as mode 17 -- same HVX instructions, same tile order, same Q4
``asum`` correction -- but the int32 partial for each (tile, d) goes to a
TILE-LOCAL scratch instead of being consumed in-register, and the epilogue is
the scalar IEEE statement sequence reading that scratch in ascending d.

The scratch is ``D x 64`` int32, reused by the next d and the next tile: 768 B
at D=3, 3072 B at D=12. No ``[M, D, N]`` array is ever materialised, so
``partial_ddr_bytes`` is 0 -- spilling the whole partial to DDR would have
charged C for an avoidable design choice rather than for what it needs.

Built by rewriting exactly one region of ``fused.KERNEL_C`` so that the dot
cannot drift from the shipped one.
"""

from __future__ import annotations

from helion._compiler.qualcomm import f32_epilogue as ep
from helion._compiler.qualcomm import fused
from helion._compiler.qualcomm import pack_format as pf

MODE = fused.MODE_Q4_FUSED_U8_F32_V1        # ridden, NOT registered anew
SCRATCH_MAX_D = 16
SCRATCH_BYTES_MAX = SCRATCH_MAX_D * 64 * 4

_SPILL = """                /* C-DIAGNOSTIC: the int32 partial for this (tile, d) goes to a
                 * TILE-LOCAL scratch, reused by the next d and the next tile.
                 * No [M, D, N] array is materialised, so no partial reaches DDR. */
                *(HVX_UVector*)(scr + (long)d * 64 +  0) = a0;
                *(HVX_UVector*)(scr + (long)d * 64 + 32) = a1;
                if (counters) { counters[3] += 64; counters[4] += 64; }
            }
            /* scalar IEEE epilogue: per lane, d ASCENDING, read from scratch.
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
                if (!hepi_finite(o)) return HEX_KSTAT_NUMERIC_OVERFLOW;
                out[m * N + n] = o;
                if (counters) counters[0]++;
"""


def fused_kernel_body() -> str:
    """``fused.KERNEL_C`` with the qf32 epilogue replaced by scratch + scalar."""
    k = fused.KERNEL_C
    a = k.index("                /* convert + scale")
    b = k.index("            }\n        }\n    }\n    return HEX_OK;", a)
    out = k[:a] + _SPILL + k[b:]
    out = out.replace(
        "    const HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);\n    float accbuf[32];",
        "    const HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);\n"
        "    if (D > HFU_MAX_D) return HEX_KSTAT_PARTIAL_LEN;\n"
        "    /* tile-local int32 partial scratch: D x 64 words, reused every tile */\n"
        "    int scr[HFU_MAX_D * 64] __attribute__((aligned(128)));", 1)
    out = out.replace("#define HFU_MAX_N 8192",
                      f"#define HFU_MAX_N 8192\n#define HFU_MAX_D {SCRATCH_MAX_D}", 1)
    return out


def kernel_c() -> str:
    return (pf.BLOB_CHECK_C + '#include "helion_f32_epilogue.h"\n'
            + ep.KERNEL_SCALAR_C + ep.KERNEL_HVX_C + fused_kernel_body())


def sources() -> tuple[str, str]:
    return kernel_c(), fused.adapter_c(MODE)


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
