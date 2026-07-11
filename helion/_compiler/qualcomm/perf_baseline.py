"""Perf baseline accounting for the Qualcomm Hexagon backend.

Mirrors the discipline of ``tolerance.py`` but for throughput instead of
accuracy. Numerical entries record "bound + hanging points"; perf entries
record "number + measurement conditions". The point is the same: keep the
account in sync with the implementation, and never let a denominator be
inherited silently by a different board / power mode / config.

The two ceilings below are the DENOMINATOR of every subsequent perf judgment
on this backend. They are measured microbenchmarks (a pure vrmpy spin and a
pure load stream), NOT datasheet peaks -- a datasheet peak would fold "kernel
written badly" and "hardware can't reach it" into one number. They hang on
turbo-steady clock + the specific board; a different board or power mode must
re-measure, not inherit.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field


@dataclass(frozen=True)
class PerfCeiling:
    """A measured throughput ceiling used as a denominator.

    ``ns`` is the per-unit time; ``unit`` names what one unit is. ``conditions``
    lists the measurement world the number hangs on -- inherit it and the number
    silently lies.
    """

    ns: float
    unit: str
    conditions: tuple[str, ...]
    note: str = ""


@dataclass(frozen=True)
class PerfPoint:
    """A measured kernel throughput, priced against a ceiling.

    ``residual_ns`` is the gap to the relevant floor -- an explicit account item,
    not noise. ``hangs_on`` is the first suspect list when an end-to-end number
    later drifts and no cause is obvious.
    """

    ns: float
    unit: str
    floor_ns: float
    residual_ns: float
    hangs_on: tuple[str, ...]
    note: str = ""


# --- Ceilings (denominators). Measured with warmup-to-turbo + 3x median; two
# back-to-back runs were bit-identical, so the ruler is straight (DVFS drift
# eliminated). Ceiling and kernel are measured in the same warmed run so the
# denominator is same-world as the numerator. ---
VRMPY_ISSUE_CEILING = PerfCeiling(
    ns=1.385,
    unit="vrmpy",
    conditions=(
        "turbo-steady clock (NOT the transient boost; an un-warmed run reads "
        "~0.93ns and would flatter every utilization number)",
        "this specific board -- a different SoC / power mode must re-measure",
        "128B HVX mode, register-resident operands (pure issue, no memory)",
    ),
    note="the vrmpy 4-way byte dot-product issue rate; ~1 vrmpy/cycle-ish.",
)
LOAD_BANDWIDTH_CEILING = PerfCeiling(
    ns=2.760,
    unit="128B-load",
    conditions=(
        "turbo-steady clock",
        "this specific board",
        "L2-resident source (~46 GB/s); DDR streaming is a different, lower "
        "ceiling and must be measured separately, not inherited from this one",
    ),
    note="one vector op per load, so it prices the matmul's load+compute overlap "
    "pattern, not a bare load.",
)

# DDR streaming bandwidth ceiling (M4/DMA item 1). Measured: a serial vadd-load
# stream over a 4MB buffer (>> L2, so every read misses to DDR), warmup +
# 3-median, turbo-steady = 6.75 GB/s. This is the SERIAL (dependency-chained)
# single-thread load bandwidth -- the true DDR ceiling with many outstanding
# loads (what DMA/prefetch unlocks) is HIGHER; 6.75 is the no-overlap floor the
# current kernel actually competes against. Hanging points: this board, this
# clock, SEQUENTIAL access, single-thread serial-dependent loads. Re-measure
# with a multi-outstanding / DMA pattern to get the overlap-unlocked ceiling.
DDR_STREAM_CEILING = PerfCeiling(
    ns=0.0,  # expressed as GB/s, not ns/unit
    unit="GB/s (serial 4MB stream)",
    conditions=(
        "turbo-steady, this board, sequential access",
        "SERIAL dependency-chained loads (no overlap) -- the no-DMA floor; a "
        "multi-outstanding / DMA pattern unlocks a higher true DDR ceiling",
    ),
    note="6.75 GB/s. The streaming baseline (matmul 3.9 GB/s) is 58% of THIS "
    "(not 8% of the L2 ceiling -- that was the wrong-world denominator).",
)
DDR_STREAM_GBS = 6.75

# SAME-PATH WALL re-hang (DMA/overlap segment). The 6.75 above is a PURE load
# stream -- the WRONG-WORLD denominator for the matmul streaming path, whose
# access pattern (weight loads + compute interleaved + prefetch instrs taking
# issue slots) pressures memory differently. Measured the SAME-FORM wall: the
# identical K-block streaming loop with the vrmpy STRIPPED (load + a cheap vadd
# consume) + deep prefetch = 5.18 GB/s. That is the achievable bandwidth for
# THIS access pattern. Against it, the matmul streams at 4.29 GB/s (deep
# prefetch) = 83% of the same-path wall -- NOT 59% (which was against the wrong
# 6.75). So the kernel is already near the same-path wall; prefetch tuning has
# limited headroom, and the residual is the imperfect vrmpy<->load overlap.
SAMEPATH_WALL_GBS = 5.18  # VOIDED as the streaming denominator -- see DMA_WORLD below

# DMA-WORLD wall (the correct streaming denominator once the async transfer
# engine is the path). The 5.18 same-path wall was the CORE-LOAD world; the DMA
# engine's burst access is a different, much faster world -- it must have its own
# pure-transfer anchor. Measured: a pure DMA DDR->VTCM stream (no compute) =
# ~37 GB/s, STABLE across 4/16/32 MB (so it is true DDR burst, not cache hits).
# The DMA-streamed MATMUL is ~22 GB/s = 59% of this wall, ALSO stable across
# 4/16/32 MB -- so the 18.9/22 number is TRUE DDR and the ~5.6x over the basic
# form HOLDS at real decode weight sizes (hundreds of MB), not a <=4MB artifact.
# The 22-vs-37 gap (compute/overlap not perfectly hidden) is a machine-stage
# tuning lever, NOT a cache artifact.
DMA_WORLD_WALL_GBS = 37.0          # pure DMA DDR->VTCM transfer, stable to 32MB
DMA_STREAM_MATMUL_GBS = 22.0       # DMA-streamed matmul, 59% of the DMA wall
# Reconcile: N=64 streaming no-prefetch is ~3.7 GB/s at BOTH 2MB (3.74) and 4MB
# (3.68) -> no L2-residual artifact; the earlier 3.9 (N=512) differs by SHAPE,
# not L2. Streaming baseline is shape-dependent (N=64 ~3.7, N=512 3.9), both true
# streaming (>L2). Prefetch lifts N=64 from ~3.3-3.7 (no-pf) to 4.29 (deep).
# Caveat: a very deep prefetch (128 blocks) reads ~5.8 GB/s = a partial-L2-
# residency artifact (deep prefetch + repeated reps warm L2), excluded.


# STRATEGIC READS (these matter more than the raw numbers):
#
# 1. M3's evaluation function for STREAMING decode is bytes/s approaching the
#    streaming wall -- NOT issue utilization. Decode streaming is a 7.3% issue
#    wall (below), so a kernel with maxed-out issue still uses only 7.3%: the
#    sole bottleneck is byte-transport efficiency. Issue utilization is a
#    criterion ONLY in the resident / prefill world. A searcher tuning issue
#    utilization for streaming decode is optimizing the wrong world's target.
#
# 2. The 6.75 GB/s ceiling (and the 58% / 7.3% derived from it) carry a
#    TO-BE-RE-HUNG tag: it is a serial CPU-load-stream floor. Production streams
#    via the async transfer engine, so the denominator must be re-measured with
#    THAT engine (an idle-transfer microbenchmark) the moment it lands -- the
#    numerator and denominator must live in the same world. Declaring an overlap
#    win against this known-low serial floor would be premature.
#
# 3. The 487->420ns emission residual (MATMUL_EMISSION_DEBT paid to 487) is worth
#    ~= 0 in streaming decode: at a 7.3% wall the kernel being 16% faster does
#    not move throughput. It has value ONLY in a resident scenario. Classify it
#    (compiler-scheduling vs an un-transcribed transform) and account it, but do
#    NOT invest -- M3 picks it up only if a resident use appears.


def streaming_issue_wall() -> float:
    """Issue-utilization wall when weights STREAM from DDR (the decode reality).

    vrmpy at full issue demands 128B / issue_ceiling_ns of weight bandwidth; DDR
    serial streaming delivers only DDR_STREAM_GBS. So decode issue utilization is
    capped at ``DDR_delivered / full_issue_demand`` -- with 6.75 GB/s vs ~92 GB/s
    that is ~7.3%, an order below the 50% L2-resident wall. Decode is DDR-
    bandwidth-bound; DMA overlap raises the DDR ceiling (parallel loads), which
    is the only lever that moves this wall.
    """
    full_issue_gbs = 128.0 / VRMPY_ISSUE_CEILING.ns  # GB/s demanded at full issue
    return DDR_STREAM_GBS / full_issue_gbs


def issue_utilization_wall() -> float:
    """The hard ceiling on issue utilization when weights stream from memory.

    A FORMULA, not a constant (M4 note: don't weld the perf tree depth). Each
    vrmpy consumes 128B of weight; at full issue that demands 128B per
    issue-ceiling-ns, but the load path can only deliver 128B per
    bandwidth-ceiling-ns. So the achievable issue fraction is bounded by
    ``issue_ceiling_ns / bandwidth_ceiling_ns`` -- and because BOTH ceilings move
    together under DVFS, wiring the wall to them keeps it honest. With the
    turbo-steady ceilings (1.385 / 2.760) the wall is ~0.50; the earlier
    transient-boost ceilings (0.935 / 1.790) gave ~0.52 -- the wall barely moved,
    but its HANGING POINT (which ceilings) is now explicit, not a baked 53%.
    """
    return VRMPY_ISSUE_CEILING.ns / LOAD_BANDWIDTH_CEILING.ns


# --- The decode matmul money-kernel, priced against the L2-resident world. ---
# decode arithmetic intensity is locked at ~1 MAC/byte (M=1, no weight reuse),
# so the production form is ALWAYS bandwidth-limited. "Can issue saturate?" is a
# prefill / matrix-accelerator question this line never asks -- proving an 80%
# issue utilization (which would need a higher-bandwidth resident store) answers
# a question decode never poses. The legal criterion for the L2 config is
# "approach the bandwidth floor", and v2 does: it sits at 1.2x of the floor.
MATMUL_V2_DECODE = PerfPoint(
    ns=420.7,
    unit="matmul (M=1, K=256, N=64, 128 vrmpy)",
    floor_ns=350.0,  # 128 loads * 2.760 ns/128B -- the L2 bandwidth floor
    residual_ns=70.0,
    hangs_on=(
        "clock mode (turbo-steady; another power mode moves both floor and ns)",
        "L2-resident config (a proxy for the machine-stage streaming world; the "
        "real streaming ceiling is DDR bandwidth, measured separately)",
        "the current unroll form (kc-unroll x4, named accumulators ac0/ac1)",
    ),
    note="v2 = reorder-to-amortize-splat + register-resident named accumulators "
    "+ kc-unroll x4, 1.69x over v1 (25%->42% of issue ceiling). The kernel's "
    "consumption rate is within 1.2x of the bandwidth floor; the remaining "
    "~70ns/matmul is a KNOWN machine-stage residual, NOT a live defect. A "
    "perfectly DMA-overlapped machine stage would still be pinned at ~84% of "
    "the bandwidth wall (350/420) rather than 100% by this residual. That 16% "
    "is NOT worth chasing now against an L2 proxy -- its optimization window is "
    "when DMA overlap lands and end-to-end is measurable. If a future "
    "end-to-end number is ~15% short with no obvious cause, THIS residual is "
    "the first suspect.",
)

# EMISSION DEBT (accounted under emission, NOT M3 autotuning). The generated
# microkernel currently emits the BASIC form (single accumulator, splat inner,
# no unroll) and measures 849 ns/matmul on-device (HAP-timed inner loop) -- 2.0x
# the v2 baseline above. This is NOT an M3 search target: M3's job is to search
# an UNKNOWN parameter space, but the 420ns form is KNOWN -- the v1b (named
# accumulators) + v2 (kc-unroll x4) transforms each have a number in the
# attribution table. Leaving "emit the known-optimal form" to M3 would make the
# searcher re-discover an answer already written down. The debt: parameterize
# the emission with the knobs those two transforms correspond to (accumulator
# count, kc-unroll factor) and DEFAULT them to the board-validated optimal form.
# M3's mission stays "search ABOVE this for better / adapt to new shapes".
# Confirmed on-device: launcher-path inner (849) == same-binary standalone inner
# (849), diff ~0 -- the launcher adds NO inner overhead (that criterion closes
# by MEASUREMENT). The 849-vs-420 gap is entirely this emission debt.
# RESIDUAL CLASSIFICATION (487 vs hand-tuned 420, ~1.16x). Disassembly diff:
# all three transforms ARE present (named accumulators, splat-amortized reorder,
# kc-unroll4). The residual is COMPILER LOWERING, not a missing transform: the
# `__builtin_memcpy(&a4, act+.., 4)` for the activation word lowered to 4 byte
# loads (memub) + shifts (asl) + or, instead of a single 32-bit load. The fix is
# 1 line (a direct aligned int load -- act+mm*K+kc*4 is 4-byte aligned by
# construction). Per the strategic read, this is worth ~= 0 in streaming decode
# (7.3% bandwidth wall -- a faster kernel does not move throughput), so it is
# CLASSIFIED + ACCOUNTED here but NOT invested; M3 / a resident use picks it up.
MATMUL_EMISSION_DEBT_NS = 487.0  # PAID DOWN from 849 (basic) via named-accumulator
# + splat-amortize + kc-unroll4 default; measured on-board, bit-judge green. Now
# within 1.16x of the v2 hand-tuned 420.7ns -- residual is M3 knob-search territory.

# --- M4 end-to-end account (per-token latency dissection) ---
# The naive per-call end-to-end was ~179 ms/call, which is NOT the kernel. The
# dissection (on-device, host/DSP clocks each timing their own segment):
#   session open (one-time) ...... 32 ms   -> amortized to 0 in a resident session
#   buffer alloc (one-time) ...... 0.4 ms
#   transport spawn (per-call) ... ~50-70 ms -> a MEASUREMENT-HARNESS artifact
#                                              (adb shell spawn); production
#                                              direct-dispatch does not pay it
#   invoke round-trip (per-call) . 387 us   -> the real per-token RPC floor
# Treatment = resident session (open once) + direct transport. MEASURED
# post-treatment per-token (resident session, 200 consecutive invokes, host
# wall-clock) = 393 us -- a 455x drop from 179 ms, and the consecutive-N
# bit-judge stayed all-green (reused PD has no initial-state-dependency drift).
RESIDENT_PER_TOKEN_US = 393.0
RESIDENT_INVOKE_US = 387.0  # the RPC round-trip; kernel is 0.85us (462:1)

# BATCH-DISPATCH MOTIVATION (machine stage): invoke:kernel ~= 462:1. A batch of
# B matmuls per invoke amortizes the round-trip to ~462/B (B=64 -> ~7:1). This
# ratio is the coordinate for choosing the machine-stage batch size -- no need
# to reconstruct the argument when that work opens.
INVOKE_TO_KERNEL_RATIO = 462.0


# --- CLOSE-OUT CHAPTER: decode end-to-end semantic number ----------------------
# The semantic ENDPOINT of the whole line, M0 -> here: the answer to "how fast is
# this backend at decode". Every prior bit-judge / envelope / anchor / ceiling is
# a footnote to this line. Split first-token vs steady-token (mixing them repeats
# the 179ms attribution confusion); the steady token is the north star.
#
# Representative: a 4 MB int8 weight (fits the 8 MB VTCM -> RESIDENT: streaming
# pays the first token only). Composed from MEASURED components (session open
# 32 ms, invoke round-trip 387 us, DMA stream 22 GB/s, vrmpy issue 1.385 ns);
# an on-launcher re-measure is the final confirmation (same procedure as the
# same-binary 0% inner compare).
#
#   FIRST token (one-time):  ~32.6 ms
#       = session open 32 ms  +  weight first-load 4MB/22GB/s = 0.18 ms
#         +  invoke 0.39 ms  +  compute 0.045 ms         (dominated by open)
#   STEADY token (NORTH STAR):  ~432 us/token
#       = invoke 0.387 ms  +  compute-from-VTCM 0.045 ms  (weight resident, no
#         re-DMA). vs the M4 resident criterion 393 us x1.1 = 432 us -> AT bound;
#         the +45us over the tiny-kernel 393 is the real 4MB kernel, invoke still
#         ~90% of the token.
#   invoke:kernel ratio:  ~8.6:1  (batch-dispatch motivation, refreshed from 462:1
#         -- the bigger real kernel shrinks the ratio; batch B -> 8.6/B-ish)
#
# STREAM path (weight > VTCM, e.g. 16 MB): steady token = invoke 0.387 ms +
# stream 16MB/22GB/s = 0.73 ms -> ~1.12 ms/token (re-streams each token; the
# DMA-bound term dominates -- this is where batch dispatch + overlap tuning pay).
#
# Hanging points: this board, turbo-steady clock, the weight size / residency
# form (resident vs stream flips the steady term by ~2x), and the session form
# (resident session; per-call would be the 179ms artifact). A different weight
# size or board re-computes the whole line.
DECODE_STEADY_TOKEN_US_RESIDENT = 432.0    # north star, 4MB resident
DECODE_FIRST_TOKEN_MS_RESIDENT = 32.6      # one-time, open-dominated


# --- HANDOFF: the first action on any cold restart of this line --------------
# Several hanging points in the close-out chapter DECAY over time -- the ISS
# certification is bound to the SDK version, the ceilings to this board + clock,
# the bit-compares to the walker version. So the FIRST action when anyone
# (including future us) restarts this line is NOT writing new code: it is
#     run the full qualcomm suite + the three-judge chain, and let the green
#     lights re-confirm that every hanging point still holds.
# A cold start verifies the assets are still alive before building on them. If a
# ceiling moved (new board/clock) the walls re-hang; if a bit-compare reddened
# (walker drift) the golden chain is stale -- either way, re-anchor before the
# first new line of code. This note is the ledger's last entry for a reason:
# the assets outlive the session, but only if re-verified before reuse.


# --- REAL-TOKEN composition (the north-star upgrade, streaming-bound) ----------
# A real 1B-class decode token (~112 matmuls, 16 layers x 7) streams the WHOLE
# 928 MB int8 weight once per token. Composed from the measured 22 GB/s DMA
# stream + 387 us invoke:
#   dispatch (one batched invoke): 387 us  = 0.87%
#   streaming (928MB / 22 GB/s):   44.2 ms = 99%+  (DMA-bound; compute 10.5ms
#                                                    hides fully under it)
#   -> per-token ~= 44.2 ms, STREAMING-BOUND.
# Lever ranking (the composition table decides, not inertia):
#   1. DMA-stream bandwidth 22->37 (68% headroom): 44.2 -> 26.3 ms, -41%  <- top
#   2. emission knob debt (compute): 0 upside while streaming-bound (unless per-
#      BLOCK compute > per-block transfer -- then it unlocks overlap; see below)
#   3. async queue (the 387us invoke): 0.87%  <- last (inertia thought it next)
#
# The 26 ms floor is NOT a physical limit -- it is the floor of the INT8-FULL-
# STREAM form. HANGING POINT: it assumes all weight streams every token. Known
# looseners (backlog, not this segment):
#   (a) int4 weight -> halves transfer -> ~13 ms
#   (b) partial residency: hot layers resident in VTCM, middle streamed (hybrid)
#   (c) batch decode: B sequences share ONE weight stream -> per-token / B (the
#       ultimate serving answer)
# "0.1 ms/token" was a single-matmul artifact (432us); a real model is streaming-
# bound at 13-44 ms depending on the loosener. Do not misread 26ms as the limit.
DECODE_TOKEN_MS_INT8_STREAM = 44.2   # measured-rate-composed, streaming-bound
DECODE_TOKEN_MS_AT_DMA_WALL = 26.3   # if the 22->37 gap closes (this segment)


# --- OVERLAP MECHANISM NUMBER (the 22-vs-37 gap, MEASURED not assumed) ---------
# The overlap-ratio instrumentation (three-suspect discriminator) on a 16MB
# streaming matmul, via A/B/C total-time (per-block us timing was too coarse):
#   A (matmul = DMA + compute) = 749 us  (22.4 GB/s)
#   B (pure DMA, no compute)   = 449 us  (37.4 GB/s)
#   C (pure compute, resident) = 737 us
#   overlap = (B+C-A)/min(B,C) = (1186-749)/449 = 97%  -- NEARLY PERFECT.
# So the overlap is NOT the problem (suspect i disproven). The REVERSAL: C (737)
# > B (449) -> the matmul is COMPUTE-bound, not stream-bound. The measured
# compute (737us for 16MB = 5.6 ns/vrmpy) is 4x the ideal (1.385 ns) -- the BASIC
# form's inefficiency (memcpy->byte-loads, single-issue). So the composition
# table's "compute hidden, knob debt 0 upside" was WRONG for this shape: per-block
# compute > per-block transfer, so knob debt is the KEY that unlocks overlap.
#
# CORRECTED lever ranking (mechanism number decides, not the ideal-compute
# composition table):
#   1. EMISSION KNOB DEBT (compute) <- TOP now. C=737us is the bottleneck; cut it
#      toward the ideal ~181us and the matmul drops 749 -> ~449us (the DMA floor),
#      -40%. The reversal Fable predicted: knob debt goes 0-upside -> the key.
#   2. DMA bandwidth 22->37: MOOT until compute < DMA (449us). Compute-bound now.
#   3. overlap (double-buffer depth): 97% already, no headroom.
# The lesson: the composition table used IDEAL compute (10.5ms) and concluded
# DMA-bound; the MEASURED compute (4x slower) is compute-bound. Mechanism number
# over assumption -- the instrumentation debt's payoff.
OVERLAP_RATIO_PCT = 97.0
MATMUL_COMPUTE_BOUND = True  # C(737us) > B(449us): knob debt is the top lever


# ─── 旋钮债兑现 + 重叠换边 + 第三隐藏段现形(债A/B清偿,16MB流式A/B/C复测)───
# 债A(激活装载 memcpy→word load,__builtin_assume_aligned):反汇编确认 memub 0→memw 8
#   (声称好代码用反汇编实测,不用时延反推);时序份额仅2%(487→477)=被债B的unroll-ILP藏住.
# 债B(kc-unroll×4 + 命名累加器):compute大头,C 737→392us(-47%).
# A+B流式复测(16MB): A(matmul)651us[25.8] B(纯DMA)455us[36.9] C(纯compute)392us.
DEBT_A_WORDLOAD_SHARE_PCT = 2.0     # 反汇编确认修复,ILP藏住时序
DEBT_B_UNROLL_COMPUTE_US_16MB = 392.0   # C: 737→392 (-47%)
# ★bound换边: A前 C(737)>B(449)=计算受限; A+B后 C(392)<B(455)=DMA受限(旋钮债兑现,如预测翻边).
MATMUL_COMPUTE_BOUND = False        # 翻正: 现DMA受限(C<B)
OVERLAP_RATIO_PCT = 50.0            # ↓ 97→50: 计算不再长边后缓冲调度暴露搬运
# ★第三隐藏段现形(Fable预告): 砍完计算流式只提13%(749→651)不是到max(B,C)=455.
#   打点指认嫌疑i=双缓冲深度/提交时机; 651=455完美重叠底+196暴露搬运.
OVERLAP_EXPOSED_US_16MB = 196.0    # 651 - max(455,392); 下一杆=补重叠非DMA带宽
PERFECT_OVERLAP_FLOOR_US_16MB = 455.0  # =max(B,C); DMA36.9已贴37墙,补重叠后到此=DMA主导
# 三杆序(A+B后重排): 1.重叠(提交间隙,651→455省30%,嫌疑i) 2.DMA带宽(36.9贴37墙,空间小)
#   3.计算(392已<DMA,旋钮债已还,退居).


# ─── 提交间隙段(嫌疑i)破案 + depth-4/BM=4 收回重叠(读参考栈→分解→修) ───
# 读参考栈五问答卷: (1)引擎队列本身=描述符链(每push dmlink追加,dmlink自起空闲引擎,无需dmstart);
#   (2)完成=轮询done位(dmpoll自旋); (3)参考栈自己节奏=深度2/预取N+2/预取在计算后; (4)块16KB下VTCM非约束.
# 周期计数器分解(depth-2): pop自旋196cyc(29%) + compute411(59%) + push39(6%) → 暴露=pop自旋不是push屏障.
# depth 扫描证"深度非争用": pop自旋 depth2=196→depth4=36→depth8=25 cyc/块(深队列给DMA runway追上compute).
# BM大块摊薄(depth-4): 每DMA搬BM个K-块, push/pop固定标量开销摊BM倍.
OVERLAP_POPSPIN_CYC_DEPTH2 = 196   # 分解: 暴露段=pop自旋(浅队列DMA追不上)
OVERLAP_POPSPIN_CYC_DEPTH4 = 36    # depth-4破自旋 5.4x
DMA_STREAM_DEPTH = 4               # 预取环深度(拐点; depth-2不够,depth-8边际)
DMA_STREAM_BLOCK_MULT = 4          # 每DMA的K-块数(64KB块; 摊薄push/pop)
# 16MB matmul A(实测,同二进制换body):
MATMUL_16MB_US_DEPTH2_BM1 = 648.0  # 起点(浅队列): 重叠49%
MATMUL_16MB_US_DEPTH4_BM4 = 380.0  # 收官: 重叠~100%, 44 GB/s (compute-bound, DMA全藏)
# ★段净结果: A 648→380us(-41%), 重叠 49%→~100%; 深队列还把DMA墙 37→50 GB/s(浅队列造的假墙).
DMA_WALL_GBS_DEEP_QUEUE = 50.0     # 纯DMA深队列真墙(旧37是浅队列假象)
MATMUL_STREAM_GBS_OVERLAPPED = 44.0 # matmul重叠后有效流式吞吐(compute-bound)
# 三判③上板全绿(K=8192,DB=8>NB=4预取路径): dma_stream==slow golden==numpy独立锚, 0/64位差.

# ─── 真token构成表 v3(DMA段收官后) ───
# 每token decode ≈ 928MB int8权重流式(112 matmul). 流式受限.
DECODE_TOKEN_MS_V3 = 21.0          # 928MB / 44 GB/s (重叠后) — 从v1的44.2ms降2.1x
# 底移动: 旧26ms底基于假的37墙; 真DMA墙50→纯流式底18.6ms; compute-bound现实21ms.
DECODE_TOKEN_MS_FLOOR_INT8 = 18.6  # 928MB / 50 GB/s (纯DMA墙, int8全流式)
# backlog(换战场非本段): int4权重砍半→~10.5ms; 部分驻留; 批量decode共享搬运.


# ─── int4 M0 前置格:速度收益证伪(测量翻推算,花月之前抓住)───
# 一页纸推算 int4→10.5ms(2x)假设流式受限. 实测: decode被DMA/重叠工作打成计算受限(A/B=1.14),
# int4减半的是"已不是瓶颈"的搬运, 且加解包税 → 净慢. 任何解包方案无速度收益.
INT4_A_US_16MELEM = 510.0        # int4 matmul(半字节+解包), vs int8 381us
INT4_SPEED_RATIO = 0.75          # A_int8/A_int4 = 381/510 = 0.75x (慢1.34x)
INT4_UNPACK_TAX = 1.22           # C_int4/C_int8 (naive解包+ -8)
INT4_UNPACK_TAX_BIASOPT = 1.14   # -8折bias, 解包降2op
INT4_SPEED_UPPER_BOUND = 0.88    # 最好情况上界(bias折叠)仍慢12% → 任何方案无速度win
INT4_MEMORY_WIN = 2.0            # 铁定: 权重928→464MB (fits-on-phone)
INT4_ISA_NATIVE_4BIT_DOTPROD = False  # 向量单元无原生4-bit点积(字节输入only); 矩阵引擎有但decode M=1浪费16x
# 判决: int4 = 内存2x(装得下), 速度 -12~34%(计算受限下的净损失). 10.5ms/2x 死.
# ★战场已移: DMA/重叠工作后 decode 是计算受限 → 下一速度杠杆 = compute(vrmpy吞吐, 当前2.9ns/vec vs 1.385ceiling有~2x headroom), 非int4.
# int4 唯一正当性 = int8装不下时用速度换"能不能跑". int8装得下则int4纯亏.


# ─── 薄边界复测(伪影破案+三数对账+多形状,int4判决背书)───
# C>A伪影破案: mode2纯compute单驻留buffer重复算+序列DVFS漂移 → 弃C, 用交错中位A/B干净端到端.
# A/B交错5次取中位, 跨真实形状: (MACs/字节≡1理论上形状无关, 实测近之)
INT8_AB_MARGIN_4MB  = 1.146   # K=65536  计算受限
INT8_AB_MARGIN_8MB  = 1.140   # K=131072 计算受限
INT8_AB_MARGIN_16MB = 1.027   # K=262144 平衡(近边界; 最大矩阵最趋平衡)
# 判决: A/B∈[1.03,1.15]跨形状=计算受限到平衡, 从不内存受限(从不<0.95).
# int4要A/B<0.88(盖过14%解包税)才赢 → 无形状够到 → int4速度净负everywhere.
# "性能路由"备注: 最大矩阵最接近边界(1.027)但连它int4也净负(compute×1.14=390>int8的342).
# 悬挂点: 参考栈int4有速度收益 conditioned on 其l2fetch浅预取(内存受限);
#   若参考栈将来上深DMA, 其int4速度收益同样消失. 防"参考栈都做int4提速"翻案.
# 转正预告: 计算吞吐段落地→C/B翻回<1→int4搬运减半重新值钱(替代品瓶颈换边变叠加品, [[feedback_substitutes_not_complements]]).
