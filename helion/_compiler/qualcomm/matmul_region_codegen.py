"""Slow-path codegen for the decode-matmul region (the golden).

This is the SLOW lowering of the matmul region: a block-serial scalar whole-
region dot-product that is the numerical golden and the first acceptance gate.
The fast (vrmpy microkernel) region reuses the same region boundary and is
bit-judged against this.

Two contract points are baked in here, both from the design review:

* dtype follows the CONTRACT, not the operator signature. The activation is read
  as ``unsigned char`` (uint8) because the board-validated math is uint8 x int8;
  writing it as ``signed char`` would make judge-3 compare two different maths
  (a negative activation would flip sign). Golden = semantic reference, and the
  semantics is the contract's u8 x i8.

* the accumulation order is fixed (K ascending) and commented, so a fast-path
  residual can be attributed against the exact order the golden used. (Integer
  accumulation is order-independent for the value, but the order is still the
  contract the fast path must be judged against.)

The K%4 companion clause (q8x4x2 chunk) is checked at emit time so the contract
lives in one place even for the slow path.
"""

from __future__ import annotations

from ... import exc
from .matmul_graph_transform import HEXKL_Q4X4X2_V2
from .matmul_graph_transform import HEXKL_Q8X4X2_V1


def emit_slow_matmul_region_c(
    name: str,
    m: int,
    n: int,
    k: int,
    *,
    act_ctype: str = "unsigned char",
    weight_ctype: str = "signed char",
    out_ctype: str = "int",
) -> str:
    """Emit a standalone C function for the whole-region scalar u8xi8->i32 dot.

    Row-major logical layout: ``act[M, K]``, ``weight[K, N]``, ``out[M, N]``.
    NOT the packed q8x4x2 layout -- the slow golden is defined on the logical
    layout (the packing is a separate transform the fast path applies; judge 1
    is pack round-trip, judge 3 is the packed fast path vs this).
    """
    if k % 4 != 0:
        # v1 shape companion clause: q8x4x2 is chunked by 4.
        raise exc.BackendUnsupported(
            "qualcomm", f"matmul region K={k} not a multiple of 4 (q8x4x2 chunk)"
        )
    return f"""// slow matmul region golden: u8 x i8 -> i32, logical [M,K]x[K,N]->[M,N]
// CONTRACT: activation is uint8 (unsigned char), NOT the operator's signed
// signature -- golden follows the contract's math. K ascending = golden order.
extern "C" void {name}(
    const {act_ctype}* act, const {weight_ctype}* weight, {out_ctype}* out
) {{
    for (int mm = 0; mm < {m}; ++mm) {{
        for (int nn = 0; nn < {n}; ++nn) {{
            {out_ctype} acc = 0;
            for (int kk = 0; kk < {k}; ++kk) {{  // golden order: K ascending
                acc += ({out_ctype})act[mm * {k} + kk]
                     * ({out_ctype})weight[kk * {n} + nn];
            }}
            out[mm * {n} + nn] = acc;
        }}
    }}
}}
"""


# --- criterion-3: the microkernel body (HVX vrmpy, DSP-only) -----------------
# This is the FAST body. It does NOT compile on host g++ (HVX intrinsics); it is
# emitted for the DSP toolchain, and its numeric validity is the standalone-
# board-validated vrmpy path this generated form mirrors. Judge-3 (generated
# microkernel vs the slow golden, on board, bit-equal + anchor) is the M4
# deployment step, since it needs the DSP dispatch path.
#
# The weight is expected ALREADY PACKED (q8x4x2) -- pack is the fast body's
# private prelude, emitted host-side by the launcher (live-in stays the logical
# weight; the slow body keeps eating logical layout, so the segment-1/2 chain
# stays valid). Two shape-companion guards live in the preamble:
#   * the v1 layout tag: refuse a stale/mismatched packing rather than feeding
#     wrong bytes to vrmpy (a stride check cannot tell two packings apart);
#   * K % 4 == 0: q8x4x2 is chunked by 4; a non-4 K would read the wrong chunk
#     count. Both fail loud in the preamble.


def emit_microkernel_matmul_region_c(
    name: str,
    m: int,
    n: int,
    k: int,
    *,
    layout_tag: int = HEXKL_Q8X4X2_V1,
    kc_unroll: int = 4,
) -> str:
    """Emit the HVX vrmpy whole-region microkernel (DSP toolchain).

    ``act`` is uint8 [M, K]; ``wpacked`` is the q8x4x2-packed int8 weight;
    ``out`` is int32 [M, N]. N must be a multiple of 32 and K a multiple of 4.

    DEFAULT = the board-validated OPTIMAL form (paying down the emission debt,
    not leaving it for M3 to re-search). The two attribution-table transforms are
    baked in: v1b NAMED per-N-block accumulators (register-resident; an array
    indexed by a variable spills, named vars do not -- ``nblk`` is a compile-time
    constant so the exact set is generated), and v2 the loop reordered
    kc-outer/nb-inner so the activation splat is amortized once across N-blocks,
    with the kc loop unrolled by ``kc_unroll`` (a knob M3 may search ABOVE this).
    """
    if k % 4 != 0:
        raise exc.BackendUnsupported(
            "qualcomm", f"microkernel region K={k} not a multiple of 4 (q8x4x2)"
        )
    if n % 32 != 0:
        raise exc.BackendUnsupported(
            "qualcomm", f"microkernel region N={n} not a multiple of 32 (q8x4x2)"
        )
    nblk = n // 32

    def step(kc_expr: str) -> str:
        loads = " ".join(
            f"a{i}=Q6_Vw_vrmpyacc_VwVubVb(a{i},va,"
            f"*(const HVX_UVector*)(W{i}+({kc_expr})*128));"
            for i in range(nblk)
        )
        return (
            f"{{ int _a4; __builtin_memcpy(&_a4, __builtin_assume_aligned(act+mm*{k}+({kc_expr})*4,4), 4);"
            f" HVX_Vector va=Q6_V_vsplat_R(_a4); {loads} }}"
        )

    decls = " ".join(f"HVX_Vector a{i}=Q6_V_vzero();" for i in range(nblk))
    wbases = " ".join(
        f"const signed char* W{i}=wpacked+{i}*kchunk*128;" for i in range(nblk)
    )
    unrolled = "\n            ".join(step(f"kc+{j}") for j in range(kc_unroll))
    stores = " ".join(
        f"*(HVX_UVector*)(out+mm*{n}+{i}*32)=a{i};" for i in range(nblk)
    )
    return f"""#include <hexagon_types.h>
#include <hexagon_protos.h>
// HVX vrmpy whole-region microkernel (u8 x i8 -> i32), q8x4x2 packed weight.
// DEFAULT = board-validated optimal (named accumulators + splat-amortized
// reorder + kc-unroll {kc_unroll}); judge-3 validates the generated form on board.
#define HEXKL_Q8X4X2_V1 {layout_tag}
extern "C" int {name}(
    const unsigned char* act, const signed char* wpacked, int* out, int layout_tag
) {{
    if (layout_tag != HEXKL_Q8X4X2_V1) return -2;   // stale/wrong packing
    if (({k} % 4) != 0 || ({n} % 32) != 0) return -3;  // geometry violated
    const int kchunk = {k} / 4;
    for (int mm = 0; mm < {m}; ++mm) {{
        {decls}
        {wbases}
        int kc = 0;
        for (; kc + {kc_unroll} <= kchunk; kc += {kc_unroll}) {{
            {unrolled}
        }}
        for (; kc < kchunk; ++kc) {step("kc")}
        {stores}
    }}
    return 0;
}}
"""


# --- machine-stage: DMA-engine DDR->VTCM double-buffered streaming microkernel.
# For weights that stream from DDR (don't fit L2), the hardware user-DMA engine
# double-buffers weight blocks DDR->VTCM while the vrmpy consumes the resident
# block. Measured on-board at 18.71 GB/s (5.6x the no-prefetch basic form, 4.4x
# software l2fetch) -- the compute is fully hidden under the DMA (DMA-bound).
# A COPY of the board-validated standalone (release-barrier dmstart via
# hex-dma.h, VTCM via HAP_compute_res acquire+acquire_cached, ping/pong queue);
# depends on hex-dma.{c,h} being linked. K must be a multiple of BLK(256).


def emit_dma_stream_matmul_region_c(
    name: str,
    m: int,
    n: int,
    k: int,
    *,
    layout_tag: int = HEXKL_Q8X4X2_V1,
    dequant: bool = False,
) -> str:
    """Emit the DMA-engine DDR->VTCM double-buffered streaming microkernel.

    Dispatches the compute BODY by layout version -- v1 (int8 q8x4x2) vs v2 (int4
    q4x4x2) -- over a SHARED streaming scaffold (depth-4 prefetch + BM=4 blocks +
    VTCM). v2 streams half the bytes (2 nibbles/byte) and unpacks bias-folded.

    Two output modes:
      * ``dequant=False`` (raw): integer matmul, ``int* out``. v2 folds the
        ``-8*sum(act)`` midpoint correction ONCE at the end (constant midpoint,
        factors out of the block sum) -- bit-comparable, like v1.
      * ``dequant=True`` (fp): per-block scale + inter-block fp32 sum,
        ``const float* scales, float* out``. The scale is per (K-block, column),
        so accumulation is PER-BLOCK (fresh integer partial -> scale -> fp add),
        and v2's correction becomes PER-BLOCK too (``sum_b d*8*sum(act_b)`` does
        NOT factor -- d varies per block). fp layer is envelope-judged, not bit.
    """
    if k % 256 != 0:
        raise exc.BackendUnsupported(
            "qualcomm", f"DMA-stream region K={k} not a multiple of 256 (K-block)"
        )
    if n % 64 != 0:
        raise exc.BackendUnsupported(
            "qualcomm", f"DMA-stream region N={n} not a multiple of 64 (q8x4x2 N-tile)"
        )
    if layout_tag not in (HEXKL_Q8X4X2_V1, HEXKL_Q4X4X2_V2):
        raise exc.BackendUnsupported(
            "qualcomm", f"DMA-stream region unknown layout_tag {layout_tag}"
        )
    is_q4 = layout_tag == HEXKL_Q4X4X2_V2
    # LARGE-N TILING: the packed weight is N-tile-major (64-column tiles). The
    # emission streams+computes ONE tile at a time (nblk=2 = the production
    # 2-accumulator kernel), looping over n_tiles. Register budget stays the
    # resident-validated 2-accumulator form regardless of N (8192 or 128256);
    # each tile's weight is a contiguous DMA stream. N=64 -> single tile ->
    # exactly the original kernel.
    nblk = 2
    n_tiles = n // 64
    tag_name = "HEXKL_Q4X4X2_V2" if is_q4 else "HEXKL_Q8X4X2_V1"
    wp_ctype = "unsigned char" if is_q4 else "signed char"
    # Bytes streamed per K-block: v2 packs 2 nibbles/byte -> half of v1.
    bb_expr = "nblk*(kchunk/2)*128" if is_q4 else "nblk*kchunk*128"
    out_ctype = "float" if dequant else "int"
    scales_param = ", const float* scales" if dequant else ""

    # --- inner integer dot per K-block, into a named target accumulator ---------
    def _dot_into(target: str) -> str:
        if is_q4:
            loads = " ".join(
                f"{{ HVX_Vector _pv=*(const HVX_UVector*)(wb+({i}*(kchunk/2)+m)*128);"
                f" {target}{i}=Q6_Vw_vrmpyacc_VwVubVb({target}{i},vlo,Q6_V_vand_VV(_pv,_m0f));"
                f" {target}{i}=Q6_Vw_vrmpyacc_VwVubVb({target}{i},vhi,Q6_Vub_vlsr_VubR(_pv,4)); }}"
                for i in range(nblk)
            )
            return f"""for (int m=0; m<kchunk/2; ++m) {{
                int _alo; __builtin_memcpy(&_alo, __builtin_assume_aligned(act+gb*256+(2*m)*4,4), 4);
                int _ahi; __builtin_memcpy(&_ahi, __builtin_assume_aligned(act+gb*256+(2*m+1)*4,4), 4);
                HVX_Vector vlo=Q6_V_vsplat_R(_alo), vhi=Q6_V_vsplat_R(_ahi);
                {loads}
            }}"""
        kloads = " ".join(
            f"{target}{i}=Q6_Vw_vrmpyacc_VwVubVb({target}{i},va,"
            f"*(const HVX_UVector*)(wb+({i}*kchunk+kc)*128));"
            for i in range(nblk)
        )
        kloads_j = " ".join(
            f"{target}{i}=Q6_Vw_vrmpyacc_VwVubVb({target}{i},va,"
            f"*(const HVX_UVector*)(wb+({i}*kchunk+kc+j)*128));"
            for i in range(nblk)
        )
        return f"""int kc=0;
            for (; kc+4<=kchunk; kc+=4) {{
                for (int j=0;j<4;j++) {{ int a4; __builtin_memcpy(&a4, __builtin_assume_aligned(act+gb*256+(kc+j)*4,4), 4);
                    HVX_Vector va = Q6_V_vsplat_R(a4); {kloads_j} }}
            }}
            for (; kc<kchunk; ++kc) {{ int a4; __builtin_memcpy(&a4, __builtin_assume_aligned(act+gb*256+kc*4,4), 4);
                HVX_Vector va = Q6_V_vsplat_R(a4); {kloads}
            }}"""

    mask_decl = "HVX_Vector _m0f=Q6_V_vsplat_R(0x0F0F0F0F); " if is_q4 else ""

    if dequant:
        # fp accumulators; per-block partial -> (v2 correct) -> scale -> fp add.
        decls = " ".join(f"HVX_Vector of{i}=Q6_V_vzero();" for i in range(nblk))
        extra_decls = mask_decl
        rd_zero = " ".join(f"HVX_Vector rd{i}=Q6_V_vzero();" for i in range(nblk))
        sig_correct = (
            (
                "int _sg=0; for (int _kk=0;_kk<256;++_kk) _sg+=act[gb*256+_kk]; "
                "HVX_Vector _cr=Q6_V_vsplat_R(8*_sg); "
                + " ".join(
                    f"rd{i}=Q6_Vw_vsub_VwVw(rd{i},_cr);" for i in range(nblk)
                )
            )
            if is_q4
            else ""
        )
        # scale is per (K-block, GLOBAL column) -> tile t's columns are t*64+i*32.
        scale_acc = " ".join(
            f"{{ HVX_Vector _d=*(const HVX_UVector*)(scales+gb*{n}+t*64+{i}*32);"
            f" of{i}=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(of{i},"
            f" Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(rd{i}),_d)))); }}"
            for i in range(nblk)
        )
        compute_body = (
            f"{rd_zero} {_dot_into('rd')} {sig_correct} {scale_acc}"
        )
        stores = " ".join(
            f"*(HVX_UVector*)(out+t*64+{i}*32)=of{i};" for i in range(nblk)
        )
    else:
        decls = " ".join(f"HVX_Vector a{i}=Q6_V_vzero();" for i in range(nblk))
        compute_body = _dot_into("a")
        if is_q4:
            # -8*sum(act) folded once at the end (constant midpoint factors out).
            extra_decls = (
                mask_decl
                + f"int _sig=0; for (int _kk=0;_kk<{k};++_kk) _sig+=act[_kk]; "
                "HVX_Vector _corr=Q6_V_vsplat_R(8*_sig);"
            )
            stores = " ".join(
                f"*(HVX_UVector*)(out+t*64+{i}*32)=Q6_Vw_vsub_VwVw(a{i},_corr);"
                for i in range(nblk)
            )
        else:
            extra_decls = ""
            stores = " ".join(
                f"*(HVX_UVector*)(out+t*64+{i}*32)=a{i};" for i in range(nblk)
            )
    # DEEP-STREAM: one DMA stream over the WHOLE [K,N] weight (N-tile-major ->
    # tiles are contiguous, so total depth = n_tiles*D_tile blocks keeps the
    # depth-4 prefetch fed even when per-tile K is shallow). The compute walks
    # block-by-block; accumulators reset at each tile's first block and store at
    # its last -- the N-tile is now in the COMPUTE, not a fresh shallow stream.
    acc_prefix = "of" if dequant else "a"
    reset_stmts = " ".join(f"{acc_prefix}{i}=Q6_V_vzero();" for i in range(nblk))
    return f"""#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <string.h>
#include "HAP_compute_res.h"
extern "C" {{
#include "hex-dma.h"
}}
// machine-stage DMA-engine DDR->VTCM double-buffered streaming microkernel.
#define {tag_name} {layout_tag}
static uint8_t* _hexkl_vtcm = 0; static uint32_t _hexkl_rctx = 0;
static int _hexkl_vtcm_setup() {{
    if (_hexkl_vtcm) return 0;
    unsigned int vsz = 8*1024*1024;
    HAP_compute_res_query_VTCM(0,&vsz,0,0,0);
    compute_res_attr_t attr; HAP_compute_res_attr_init(&attr);
    HAP_compute_res_attr_set_serialize(&attr,0);
    HAP_compute_res_attr_set_cache_mode(&attr,1);
    HAP_compute_res_attr_set_vtcm_param_v2(&attr,vsz,vsz,vsz);
    uint32_t rctx = HAP_compute_res_acquire(&attr,1000000);
    if (!rctx) return -1;
    void* p;
    if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr,&p,&vsz)!=0) {{ HAP_compute_res_release(rctx); return -2; }}
    _hexkl_vtcm=(uint8_t*)p; _hexkl_rctx=rctx;
    if (HAP_compute_res_acquire_cached(_hexkl_rctx,1000000u)!=0) return -3;
    return 0;
}}
extern "C" int {name}(
    const unsigned char* act, const {wp_ctype}* wpacked{scales_param}, {out_ctype}* out, int layout_tag
) {{
    if (layout_tag != {tag_name}) return -2;
    if (_hexkl_vtcm_setup() != 0) return -4;
    // depth-4 预取环 + BM=4 大块(实测: pop自旋 196->36 cyc/块, A 648->380us, 重叠 49%->~100%).
    // 深度破 pop 自旋(浅队列 DMA 追不上 compute); 大块摊薄 push/pop 每块固定标量开销.
    const int NB=4, BM=4;
    const int nblk = 2, kchunk = 256/4, D_tile = {k}/256, bb = {bb_expr};
    const int n_tiles = {n}/64;              // 64-column N-tiles
    const int D = n_tiles * D_tile;          // TOTAL blocks in the one deep stream
    const int DB = (D+BM-1)/BM;              // DMA 超块数 (over the whole weight)
    // VTCM 预算守卫: NB 个 BM-大块缓冲必须放得下.
    if ((long long)NB*BM*bb > 8*1024*1024) return -5;
    {wp_ctype}* vb[NB]; for (int i=0;i<NB;i++) vb[i]=({wp_ctype}*)_hexkl_vtcm+(long long)i*BM*bb;
    {extra_decls}  // mask + sum(act): tile-INDEPENDENT, computed once
    {decls}         // accumulators declared once; reset at each tile boundary
    dma_queue* q = dma_queue_create(NB*4);
    // 序言灌 NB 超块(整权重深流).
    for (int sb=0; sb<DB && sb<NB; ++sb) {{
        int cnt=(sb*BM+BM<=D)?BM:(D-sb*BM); int sz=cnt*bb;
        while (!dma_queue_push(q, dma_make_ptr(vb[sb%NB],(const void*)(wpacked+(long long)sb*BM*bb)), sz,sz,sz,1)) dma_queue_pop(q);
    }}
    for (int sb = 0; sb < DB; ++sb) {{
        const {wp_ctype}* wsb = (const {wp_ctype}*) dma_queue_pop(q).dst;
        int cnt=(sb*BM+BM<=D)?BM:(D-sb*BM);
        for (int sj=0; sj<cnt; ++sj) {{
            const {wp_ctype}* wb = wsb + (long long)sj*bb;
            int _gbi = sb*BM+sj, t = _gbi/D_tile, gb = _gbi%D_tile;  // tile t, within-tile K-block gb
            if (gb==0) {{ {reset_stmts} }}                            // tile start: reset accumulators
            {compute_body}
            if (gb==D_tile-1) {{ {stores} }}                         // tile end: store out+t*64
        }}
        int pf=sb+NB; if (pf<DB) {{
            int pcnt=(pf*BM+BM<=D)?BM:(D-pf*BM); int psz=pcnt*bb;
            while (!dma_queue_push(q, dma_make_ptr(vb[pf%NB],(const void*)(wpacked+(long long)pf*BM*bb)), psz,psz,psz,1)) dma_queue_pop(q);
        }}
    }}
    dma_queue_flush(q); dma_queue_delete(q);
    return 0;
}}
"""


# --- machine-stage body selection ---------------------------------------------
# Which region body to emit for a weight of a given size. This is CORRECTNESS-
# ADJACENT: the wrong body does not produce wrong VALUES (all bodies bit-judge
# to the same golden), but the wrong PERF FORM -- a resident-cache kernel on a
# streaming weight is bandwidth-starved; a DMA-stream kernel on a tiny weight
# pays VTCM/DMA setup for nothing. The threshold is the L2 cache size, a BOARD
# PARAMETER -- a hanging point, never welded: pass the measured cache size in.

# Default L2 size (QCS8550-class, ~1MB). MUST be overridden with the runtime-
# queried value on a different board; this is only a fallback.
_DEFAULT_L2_BYTES = 1024 * 1024


def select_matmul_body(weight_bytes: int, *, l2_bytes: int = _DEFAULT_L2_BYTES) -> str:
    """Pick 'dma_stream' (weight streams from DDR) or 'fast_basic' (L2-resident).

    A weight that does not fit L2 streams from DDR -> the DMA-engine double
    buffer (18.9 GB/s) wins; one that fits stays resident -> the basic vrmpy
    form (no DMA/VTCM setup cost) wins. ``l2_bytes`` is the board's L2 size and
    is the sole hanging point -- query it at runtime, do not bake it.
    """
    return "dma_stream" if weight_bytes > l2_bytes else "fast_basic"


# --- machine-stage weight residency (the "should decode LRU" accounting) -------
# The reference stack's DMA cache is an LRU. But decode's access pattern is the
# LRU WORST CASE: every token scans ALL weight sequentially, then loops. If the
# working set (all weight) exceeds cache, sequential-scan + LRU evicts the
# about-to-be-reused oldest block every time -> hit rate collapses to 0
# (thrashing), WORSE than no cache plus the management cost. So the first version
# is a BINARY decision, not LRU:
#   * weight fits VTCM  -> RESIDENT: DMA it in once, every later token computes
#                          from VTCM with no re-transfer (streaming pays first
#                          token only -- the decode production form).
#   * weight exceeds VTCM -> STREAM: the DMA double-buffer, each token re-streams
#                          (deterministic; no thrashing management cost).
# LRU's intelligence is deferred until a real capacity-tight scenario forces it
# -- a borrowed strategy must not make a bad decision where no one is looking.
# NON-TRIVIALITY ANCHOR (cache version): hit/miss counts MUST be recorded -- an
# all-miss cache and no cache bit-judge identically green; only the count exposes
# a cache that is silently doing nothing.


def select_weight_residency(weight_bytes: int, *, vtcm_bytes: int) -> str:
    """'resident' (weight fits VTCM, DMA once) or 'stream' (re-stream per token).

    Binary, NOT LRU -- decode's sequential-scan-then-loop is LRU's worst case.
    ``vtcm_bytes`` is the runtime-queried scratchpad size (a hanging point).
    """
    return "resident" if weight_bytes <= vtcm_bytes else "stream"
