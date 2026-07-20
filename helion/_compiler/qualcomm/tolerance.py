"""Numerical tolerance policy for the Qualcomm Hexagon backend (design E).

A tiled/multithreaded quantized reduction keeps intra-block integer
accumulation bit-exact; the *only* non-associative step is the inter-block
float sum over ``B = K / block_len`` terms. Standard forward-error analysis of
summing ``B`` floats bounds the per-output-element deviation from a
higher-precision oracle by::

    |y_impl - y_oracle| <= c * u * D * sum_b |s_b * P_b|

where ``u`` is the unit roundoff of the summation precision, ``D`` is the
deepest inter-block reduction depth in the schedule space, and
``sum_b |s_b * P_b|`` is the per-element sum of absolute block partial products
(computed by the oracle). The constant ``c`` is calibrated separately, not
guessed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ... import exc

# Unit roundoff of fp32 (IEEE binary32 has a 24-bit significand).
FP32_UNIT_ROUNDOFF = 2.0**-24

# Unit roundoff of fp16 (IEEE binary16 has an 11-bit significand). This is the
# ACTIVATION representation floor for the fp16 attention path: Q/K/V enter as
# fp16, so the output carries ~u_fp16 * |out| no matter how clean the arithmetic
# (the qf32-accumulated dots add negligibly on top). Three orders looser than
# FP32_UNIT_ROUNDOFF -- a different world (fp16 activations), NOT slack.
FP16_UNIT_ROUNDOFF = 2.0**-11

# Per-row 8-bit activation quantization step (int8 vrmpy decode path). The
# activation row is quantized to 8 bits with a per-row scale s_a = |a|_max/127,
# so each element carries ~s_a/2 error. This is the DOMINANT term when the fp16
# activation is replaced by an int8 (vrmpy) activation -- an order above the
# fp16 floor. NOT a roundoff of a clean value: it is a representation change
# (the numerical CONTRACT moved), so switching to this path voids the fp16-floor
# budget curve and requires the HEXKL_MATMUL_Q8_ACT re-derivation below.
U8_ACT_STEP = 2.0**-8


@dataclass(frozen=True)
class InstrError:
    """Per-instruction error budget, split by error TYPE.

    The two error types compose by ADDITION into the total but must be stored
    separately, because they are fixed by different means and the attributor
    reports which one is tight:

    - ``rounding``: random-sign roundoff, magnitude ~ ``u * |value|``, which
      shrinks as the operands become well-conditioned. Fixed by swapping the
      instruction (a lossier for a cleaner one) or reordering evaluation.
    - ``approx``: algorithmic/approximation error -- a polynomial or Newton
      residual. Deterministic, structured, and does NOT shrink with operand
      conditioning; it propagates through downstream sensitivity as an input
      perturbation. Fixed by raising approximation order, adding refinement
      steps, or improving argument reduction.

    Folding them into one number reintroduces the "points the wrong way"
    failure (an "approx over" reads as "rounding over"), so keep them typed.

    ``margin`` separates a raw analytic/worst-case bound (1.0) from a measured
    maximum scaled by a safety factor (>1.0) -- different confidence claims,
    kept distinguishable in the table. ``note`` records the precondition the
    constant hangs on (argument-reduction domain bound, Newton step count, and
    the ISS/toolchain version a *measured* constant was certified on); when that
    precondition changes the constant must be re-derived, not silently reused.
    """

    rounding: float = 0.0
    approx: float = 0.0
    margin: float = 1.0
    note: str = ""

    @property
    def total(self) -> float:
        """The single worst-case relative error (both types summed, margined)."""
        return (self.rounding + self.approx) * self.margin


# Per-*instruction* error budget, keyed by the emitted HVX intrinsic or by a
# composite-instruction marker the walker emits into the generated C (single
# source of truth). The budget assembler reads this from the emission record --
# not from an op's "default" instruction -- so swapping an instruction (a future
# IEEE add, a same-sign fast path, a tail-predicated variant) moves its u
# automatically, with no silent stale-envelope mismatch.
#
# Primitive intrinsics -- measured on v73: the qf32 vector add is non-IEEE
# (~2^-13, driven by magnitude mismatch / cancellation in an arbitrary binary
# add); the qf32 vector multiply is IEEE-clean.
#
# Composite "N-step refinement / approximation" instructions (exp poly, Newton
# reciprocal / reciprocal-sqrt) carry a measured or design end-to-end error that
# subsumes their internal intrinsics; the walker emits the marker key so the
# emission record sees the composite instead of separately summing its parts.
#
# NOTE (tightening switch -- CORRECTED, qf32 re-pricing applied to this very
# note): an earlier version claimed "same-sign / monotone accumulation -> u
# approaches 2^-24". That reasoning was IEEE-conditioned (same sign kills
# cancellation, and IEEE add error is cancellation-dominated). It does NOT hold
# on qf32, whose error is magnitude-MISMATCH dominated -- same sign does not
# prevent that. The real condition is magnitude MATCH: a sum of squares
# measures ~2u clean not because it is same-sign but because the terms are
# same-scale. A sum whose addends span magnitudes (e.g. sum-of-exp in softmax,
# terms from 1 down to e^-87 added into an O(1) accumulator) is the naive-sigmoid
# 1+mismatch pattern in bulk and can hit ~2^-13 per step -- it must be MEASURED,
# never assumed 2u. (The 5th qf32-add re-pricing; here it corrects a pre-rule
# note of our own.) Confirmed on silicon: a well-scaled Horner exp with r in
# [-ln2/2, ln2/2] and same-magnitude adds measures ~1e-7 -- see
# HEXKL_EXP_POLY_DEG5.
#
# GENERAL (qf32 re-pricing rule): any classic technique that adds a *tiny
# correction term onto an O(1) magnitude* must be re-priced on this target,
# because the qf32 add's magnitude-mismatch loss (up to 2^-13) is exactly the
# premise it assumes cheap. Measured three times: (1) elementwise add,
# (2) naive sigmoid 1/(1+exp(-a)) for a<0, (3) textbook Cody-Waite's lo
# correction. Trigger this alertness for compensated summation, FMA
# reconstruction, double-single, etc. -- validate on silicon, don't trust the
# IEEE-derived cost.
HVX_INSTRUCTION_U: dict[str, InstrError] = {
    "Q6_Vqf32_vadd_VsfVsf": InstrError(
        rounding=2.0**-13,
        note="worst-case, magnitude-mismatch driven; same-sign/monotone use "
        "approaches 2^-24",
    ),
    "Q6_Vqf32_vmpy_VsfVsf": InstrError(rounding=FP32_UNIT_ROUNDOFF),
    # deg-5 Horner exp on the reduced interval (poly section). approx/rounding
    # measured on v73 silicon over 40M points (top binades exhausted), margin x2.
    # Hangs on the range-reduction guaranteeing r in [-ln2/2, ln2/2] -- enforced
    # by an explicit range-correction step (|dk|<=1 shown exhaustively over 268M
    # fp32) asserted in verify mode. The full exp (with reduction + 2^k) measures
    # ~2.7e-6 at |k|=25; that reduction error is HEXKL_EXP_REDUCE, a separate
    # account, NOT folded here. ISS==silicon bitwise-certified SDK 6.5.0.0/toolv19.
    "HEXKL_EXP_POLY_DEG5": InstrError(
        approx=2.28e-7,
        rounding=2.83e-7,
        margin=2.0,
        note="poly section only; measured on v73 silicon, r in [-ln2/2, ln2/2]; "
        "reduction error accounted separately (HEXKL_EXP_REDUCE)",
    ),
    # Range-reduction error: product-rounding-limited reduction. NOT textbook
    # Cody-Waite -- a distinct, structurally-better scheme on this target. Uses a
    # full-precision ln2_hi and SKIPS the lo correction entirely (emits no lo
    # instruction). Two typed accounts: the k*ln2_hi multiply rounding (~5e-7 at
    # |k|=25, grows linearly in |k|) and the skipped-lo residual |k|*(ln2 -
    # float(ln2)) <= 5e-8 (negligible, hence dropped). Beats Cody-Waite here
    # because CW spends a ~2e-6 qf32 mismatch-add on the lo term to buy a ~5e-7
    # product exactness -- a bad trade under qf32 (see GENERAL re-pricing note).
    # TWO preconditions this constant choice hangs on, both must hold:
    #   (a) |k| <= 25. Error is linear in |k|; a wider domain (e.g. softmax reuse
    #       with |k| ~ 126) can flip the ordering back to Cody-Waite.
    #   (b) conditioned on the qf32 add. If the reduction's arithmetic migrates
    #       to IEEE-semantic instructions, Cody-Waite regains the advantage.
    "HEXKL_EXP_REDUCE": InstrError(
        approx=5.0e-8,
        rounding=5.0e-7,
        margin=2.0,
        note="product-rounding-limited (full-precision hi, no lo); measured on "
        "v73 silicon. HANGS ON: (a) |k|<=25 (error linear in |k|); (b) qf32 add "
        "-- re-eval if domain widens or arithmetic moves to IEEE semantics",
    ),
    # Reciprocal-sqrt via Newton (RMSNorm 1/sqrt(mean+eps)). Fully-converged
    # (3 steps from a bit-hack seed drives the residual below ulp); recorded
    # explicitly rather than folded into "exact rsqrt". Design bound pending an
    # on-silicon measurement when the HVX Newton replaces the scalar glue.
    "HEXKL_RSQRT_NEWTON": InstrError(
        approx=FP32_UNIT_ROUNDOFF,
        margin=1.0,
        note="design bound: 3-step Newton, residual < ulp; hangs on step count "
        "3 and input >= eps; pending on-silicon measurement",
    ),
    # int8 decode matmul. SPECIES DIFFERENCE from the transcendentals: the
    # int8 x int8 -> int32 dot-product is EXACT (integer accumulate, zero
    # rounding), so it is BIT-comparable (vrmpy vs scalar int32), not enveloped
    # -- a stronger acceptance layer. Error enters ONLY at dequant + the
    # inter-block fp32 sum, bounded by dot_product_envelope (the block partials
    # are s_b * P_b). Rounding here is the inter-block-sum u. THREE preconditions:
    #   (a) int32 no-overflow: a 256-element block is 256 x 127^2 ~= 4.1M << 2^31
    #       -- the block length AND int8-symmetric quant are hanging points; a
    #       longer block or wider type must recompute this.
    #   (b) scale = per-block w_scale + per-row a_scale, so dequant multiplies the
    #       block partial and the inter-block sum is sum_b s_b * P_b in fp32 --
    #       exactly the dot_product_envelope form. A per-row scale would move the
    #       multiply after the sum (different envelope form).
    #   (c) the inter-block sum runs on DSP SCALAR IEEE (u=2^-24), an
    #       implementation choice (no clean int32->fp32 HVX convert; small block
    #       count; IEEE is tighter), NOT a measurement -- re-eval if it moves to
    #       qf32 (2^-13, magnitude-mismatch #6) or the block count grows large.
    # Measured on v73 silicon (K=512, D=2): dequant residual within the envelope.
    # int4 v2 (symmetric Q4_0). Two-LAYER judge (the fp/int split the epilogue
    # forces): (a) raw-nibble dot + the -8*sum(act) midpoint correction are BOTH
    # INTEGER -> bit-judge (the board judge-3 raw layer is 0/64 exact); (b) the
    # per-block scale is an fp multiply + inter-block fp32 sum -> ENVELOPE, NOT
    # bit-judge (scale-multiply bit-equality holds only if both multiply orders
    # match -- coincidence, not contract). Same dot_product_envelope as Q8; the
    # int4 raw dot is exact just like int8, so the fp error budget is identical
    # (dequant ~u + inter-block fp32 sum). The -8*sum(act) correction CASHES the
    # deferred offset*sum epilogue mechanism noted on HEXKL_MATMUL_Q8 (ii).
    # PERF ACCOUNT (Sigma_act's home): sum(act) per block is a reduction. First
    # cut computes it DSP-side (a per-token reduction on the critical path) --
    # under the measured COMPUTE-BOUND regime this adds to the unpack-tax line,
    # so the -12% number's composition must name Sigma_act. Host-side (produced
    # free when the activation is quantized, carried through marshaling) is the
    # optimization once correctness stands.

# ── ATTENTION fp16 REDUCTION account (2026-07-10, A three-separate path) ──
# QK^T and x V are fp16 activation x fp16 (KV) with a REDUCTION over K. The
# "reuse existing qf32 infra" framing HIDES a numerical account: the reduction
# is SIGNED (dot-products before softmax have no non-negativity), and a long
# reduction (x V: K=seq_len) is exactly the qf32 magnitude-mismatch battlefield
# the sum-of-exp note flagged ("same-sign tightening CONDITIONED on magnitude
# match" -- does NOT hold for signed cancelling sums). This account is
# ARCHITECTURE-INDEPENDENT (fused OR three-separate both incur it) -- measured
# per form, world-tagged:
#   QK^T:  K=head_dim=64  (SHORT reduction, likely clean)
#   x V :  K=seq_len      (LONG reduction, magnitude-mismatch main suspect)
# MEASURED on v73 silicon @fp16-in/qf32-accumulate (item 1, board): max rel err
#   K=64  1.27e-4 | K=2048  3.01e-4 | K=8192  4.55e-5 -- the 2^-13 qf32 mismatch
#   DOES show (1.27e-4 ~ 2^-13, not "reuse existing infra" free), but does NOT
#   grow catastrophically with K because x V scores are softmax-NORMALIZED
#   (well-scaled sum, so mismatch stays bounded). Account = ~3e-4 worst,
#   MANAGEABLE (not the feared 1e-2 blow-up). fp16 input precision (~2^-11)
#   co-dominates. WORLD TAG: fp16-in, qf32-accum, normalized x V scores; a raw
#   signed QK^T (both operands signed, cancellation) is the OTHER half -- K=64
#   short so likely similar-or-better, re-measure when the QK^T kernel lands.
#
# FUSED ONLINE softmax -- BACKLOG (filed, NOT abandoned): reference flash-attn
# uses online (running-max + rescale, changes sum order -> the old two-pass-vs-
# online golden-contract-redefinition debt). Deferred behind three-separate,
# which becomes online's CONCRETE golden carrier: acceptance = fused-vs-three-
# separate envelope (order diff into envelope, the sum-barrier measured playbook
# replays). The abstract-contract-redefinition problem is thus DOWNGRADED to a
# measured account -- the debt now has a repayment path.

    # v73 QF32 EPILOGUE -- a NEW entry, added alongside the scalar IEEE one rather
    # than replacing it. The two describe DIFFERENT arithmetic and both are live:
    # the scalar epilogue is bit-judged, the vector one is envelope-judged.
    #
    # Why this exists: the dequant entry below derives its envelope assuming the
    # inter-block sum runs on scalar IEEE (u=2^-24) and says to re-evaluate "if
    # it moves to qf32 (2^-13)". The committed HVX epilogue was ALREADY doing the
    # sum in qf32, so that entry never applied to it (M5-D0). This is the
    # re-derivation, and it is stated per-element and absolutely:
    #
    #   u_q = 2^-13 (SPECIFICATION, deliberately conservative: M5-D2.0 measured
    #                the qf32 add at ~2^-19 and the multiply at ~2^-23)
    #   gamma(k) = k*u_q / (1 - k*u_q)
    #   S[m,n]   = SUM_d |float32(partial[m,d,n]) * wscale[d,n]|
    #   B[m,n]   = 2*gamma(2D+2)*|ascale[m]|*S[m,n] + 2*ulp32(scalar_ref[m,n])
    #   accept iff |hvx - scalar| <= B
    #
    # The bound is built from the sum of ABSOLUTE term magnitudes, not from the
    # result: under cancellation the result is near zero while the terms are not,
    # and a relative criterion would call an ordinary rounding catastrophic. The
    # 2*ulp32 term keeps B meaningful where S is tiny. 2D+2 counts the roundings
    # (a multiply and an add per K-block, the final scale multiply, the narrowing);
    # the leading 2 is the safety factor and is FIXED -- it may not be raised
    # after looking at a measurement.
    #
    # DOMAIN. Not every input is in scope, and the excluded ones are routed to
    # the scalar path rather than covered by a wider bound:
    #   * subnormal scales, or a subnormal accumulator / final product -- M5-D2.0
    #     measured the qf32 MULTIPLY at rel 2^-2 there (the add is fine at
    #     2^-23), so those lanes are recomputed in the D1 scalar order and are
    #     bit-identical to it by construction;
    #   * non-finite values -- refused up front by the scale contract (240/241)
    #     and by the non-finite-output status (242).
    # Implementation: qf32_envelope.py. Status gate: numerics_status.py.
    "V73_QF32_EPILOGUE": InstrError(
        rounding=2.0**-13,
        margin=2.0,
        note="v73 qf32 vector epilogue (no IEEE fp32 vector mul/add on this "
        "ISA). Per-element ABSOLUTE envelope B = 2*gamma(2D+2,2^-13)*|ascale|*"
        "SUM_d|partial*wscale| + 2*ulp32(scalar_ref); judged against the SCALAR "
        "IEEE epilogue, which is itself bit-judged (M5-D1). HANGS ON: u_q=2^-13 "
        "as a specification (measured better: add ~2^-19, mul ~2^-23, M5-D2.0), "
        "the frozen operation order (ascending d, activation scale applied once "
        "after the sum), -ffp-contract=off, and the subnormal/non-finite domain "
        "being EXCLUDED and routed to scalar. Does NOT supersede the scalar IEEE "
        "entry; both paths exist and are judged differently.",
    ),
    "HEXKL_MATMUL_Q4": InstrError(
        rounding=FP32_UNIT_ROUNDOFF,
        margin=1.0,
        note="int4 SYMMETRIC (Q4_0) dot EXACT after -8*sum(act) correction "
        "(both integer, bit-comparable); error only at per-block scale + "
        "inter-block fp32 sum (dot_product_envelope, same as Q8). Two-layer "
        "judge: integer (raw dot + correction) bit-judged; fp (scale + sum) "
        "envelope-judged -- do NOT bit-judge the fp layer. Contract: uint8 "
        "activation x symmetric int4 weight (nibble-8), weight in [-8,7], nibble "
        "0..15 stored, -8 folded into the epilogue correction. Hangs on int32 "
        "no-overflow (looser than Q8: nibble<=15 vs 127) and Sigma_act's home "
        "(perf account above). MEASURED on v73 silicon (emitted deq-v2 kernel vs "
        "numpy fp64 golden from the SAME quantized int4 weight -- so no quant "
        "error mixed in, only fp arithmetic): max rel err 3.2e-7 (1e-6 range, "
        "below Q8's 7.9e-7 since int4 partials are smaller), 16.8% of the bare "
        "dot_product_envelope (c=1). NOTE: this envelope judges the fp ARITHMETIC "
        "only; the int4 REPRESENTATION loss (rounding weights to [-8,7]) is a "
        "separate contract-internal question with a DIFFERENT reference (fp "
        "weight), never folded into this number.",
    ),
    "HEXKL_MATMUL_Q8": InstrError(
        rounding=FP32_UNIT_ROUNDOFF,
        margin=1.0,
        note="int8 dot EXACT (bit-comparable); error only at dequant + "
        "inter-block fp32 sum (dot_product_envelope). Hangs on int32 no-overflow "
        "(block 256), per-block/per-row scale split, inter-block sum domain "
        "(DSP scalar IEEE u=2^-24, an implementation choice). CONTRACT is "
        "uint8-activation x int8-weight (the vrmpy math on silicon); the slow "
        "golden's scalar dot MUST follow this contract (u8 act), NOT hl.dot's "
        "literal s8 signature -- golden is the semantic reference, and the "
        "semantics is the contract's, else judge-3 compares two different maths. "
        "KNOWN EXTENSIONS (same epilogue mechanism): (ii) s8 "
        "activation needs a `-128*sum(w_col)` correction term (sum(w) host-"
        "precomputed into the pack asset, correction into epilogue) -- exact, "
        "bit-judge still holds, but a NEW part absent on the board path. "
        "CASHED: this offset*sum epilogue-correction mechanism is now LANDED in "
        "int4 v2 (HEXKL_MATMUL_Q4) as its weight-midpoint sibling `-8*sum(act)` "
        "-- see that entry; (ii) for s8 activation reuses the same lowering. "
        "(iii-bias) addmm's bias is an epilogue scalar add (IEEE domain, "
        "envelope-judged), also out of the board microkernel. Both rejected "
        "IN_DOMAIN_UNSUPPORTED (visible) until that epilogue mechanism lands.",
    ),
    # int8-ACTIVATION matmul (vrmpy decode path): uint8 activation x int8 weight,
    # int32-exact accumulate, dequant epilogue -- the PERFORMANCE form of the fp16
    # matmul. TWO SEPARATE QUESTIONS, TWO RULERS (the "envelope judges fp arithmetic
    # only; representation loss is another reference, another question" split):
    #
    #  (A) CORRECTNESS -- "did the board implement the int8 math it should?" Judged
    #      against a SAME-MATH int8 host reference (same per-row scale scheme, same
    #      quant points, same dequant order). Against that reference the int8 dot is
    #      BIT-EXACT and the only residual is the dequant + inter-block fp32 sum ~ u
    #      (the HEXKL_MATMUL_Q8 dot_product_envelope). EXPECTED per-layer ~1e-6, argmax
    #      100%. This is THE gate, machine-judged, RE-OPENED every kernel swap. This
    #      entry's `rounding` is that fp-arithmetic budget (NOT the activation-quant
    #      step -- that belongs to (B)).
    #
    #  (B) QUALITY/representation -- "is 8-bit activation good enough for this model?"
    #      A DIFFERENT question with a DIFFERENT reference (fp16 idealization / the true
    #      model), dominated by U8_ACT_STEP. ALREADY ANSWERED ONCE, filed in the
    #      REPRESENTATION note below -- it is NOT a per-swap acceptance item. Folding it
    #      into (A) would hand every future int8 bug a get-out-of-jail card: a real bug
    #      (scale computed wrong on one row, block offset misaligned) can flip ONLY
    #      low-confidence tokens, which the wide "high-confidence survives" criterion
    #      would wave through. So (B) never gates the implementation.
    "HEXKL_MATMUL_Q8_ACT": InstrError(
        rounding=FP32_UNIT_ROUNDOFF,
        margin=1.0,
        note="CORRECTNESS envelope for the int8-activation matmul, judged against a "
        "SAME-MATH int8 host reference (NOT the fp16 idealization). Against that "
        "reference the uint8xint8 dot is bit-exact and int32 accumulation is exact; "
        "residual is only dequant (per-row/per-block scale) + inter-block fp32 sum -- "
        "the same dot_product_envelope as HEXKL_MATMUL_Q8. GATE: per-layer residual "
        "vs int8 host sim ~1e-6, and argmax 100% agreement vs the int8 sim. Re-open "
        "this every kernel swap (FFN family, then attention family). The activation "
        "8-bit representation loss is a DIFFERENT question -- see the REPRESENTATION "
        "note -- and must never be used to loosen this gate. HANGS ON: per-row scale "
        "scheme (max/127 symmetric), the uint8-vs-int8 activation offset (epilogue "
        "correction, HEXKL_MATMUL_Q8 (ii)), and the Q8_0->q8x4x2 repack being a NEW "
        "layout transform with its own pack/unpack round-trip + version tag (the "
        "converter is its own single source of truth; do not skip its anchor because "
        "both ends are 'validated formats'). THROUGHPUT: the per-row activation scale "
        "(max-reduce + divide, per token per layer) is ON THE CRITICAL PATH -- account "
        "it in the t/s model (same as the Sigma_act home account); do not let the "
        "12-28 t/s prediction omit it. And per the DMA hanging point: with weights "
        "streamed per token the load path may dominate over compute -- re-measure the "
        "load/compute split in the streaming world, do not inherit the 94%-compute "
        "split measured with weights loaded once per layer.",
    ),
    # REPRESENTATION / QUALITY account for 8-bit activation (question (B) above):
    # int8 activation vs the fp16 idealization -- answers "is this precision good
    # enough", NOT "is the kernel correct". FILED ONCE, not a per-swap gate.
    # MEASURED (host sim): single matmul (blk0 Wq, K=2048) max_abs 5.6e-2 vs fp64,
    # closing on the u8*|y|*sqrt(K)/2 ~ 6.7e-2 worst-case bound (~7x the fp16 floor).
    # 16-layer compounding (int8 act vs fp16 act): L0 3.2e-3 -> L15 2.9e-1. NOTE the
    # bound is tight at the single-matmul level (5.6e-2 vs 6.7e-2); my earlier 1e-2
    # guess used a looser random-walk intuition and was ~30x low -- when the board
    # int8 curve is measured, if it tracks ~1e-2 the worst-case bound is loose (mark
    # "sound but loose"), if it tracks 2.9e-1 the closure is tight. QUALITY VERDICT
    # (already answered): argmax agreement 75.3% over 166 positions (1 known + 20
    # random-context prompts) vs fp16; ALL 41 flips have top1-top2 margin < 0.35
    # (median 0.015) -- flips are inherent to int8 decode and confined to low
    # confidence; high-confidence tokens (a factual completion) are stable. The real
    # model's Q8_0 decode already quantizes activations, so the int8 path is CLOSER to
    # the true model than the fp16 path -- this account is "good enough", filed.
    # fp16 ATTENTION path (decode): Q.K^T dot -> softmax -> weighted V, multi-head
    # + GQA. THREE-SEPARATE ops (not fused online); online-softmax filed to backlog.
    # The error is ACTIVATION-REPRESENTATION dominated (fp16 in), NOT fp32-arithmetic
    # dominated -- so it hangs on FP16_UNIT_ROUNDOFF, a different world than the
    # matmul accounts above (those bit-judge the integer dot; here the dot inputs
    # are themselves lossy fp16).
    "HEXKL_ATTN": InstrError(
        rounding=FP16_UNIT_ROUNDOFF,
        margin=1.0,
        note="fp16-activation attention envelope: |dout| <= c * u_fp16 * |out|, "
        "u_fp16 = 2^-11 ~= 4.9e-4, c ~ 1. The output is a convex combination of "
        "V rows (softmax weights sum to 1), so its error is BOUNDED by the fp16 "
        "input floor -- it does not blow up through the chain. MEASURED on v73 "
        "silicon vs numpy fp64 golden (= torch, three-way locked): multi-head "
        "GQA (32 Q / 8 KV, 4:1) max_abs 4.2e-4 = 0.95x the ISOLATED fp16-input "
        "floor (4.41e-4, computed by rounding Q/K/V to fp16 but doing arithmetic "
        "in fp64) -- i.e. the board's qf32-accumulated dots add ~nothing on top "
        "of the representation floor; this is the sigmoid-style 'close the budget "
        "on the number once' handshake. Single-layer capstone (RMS->QKV proj->"
        "RoPE->GQA->out proj->residual) 3.5e-4, within the per-matmul fp16 floor "
        "(9.6e-4 @K=2048). IMPLEMENTATION (honest, differs from the six-point "
        "vectorized-qf32 softmax design): softmax is SCALAR two-pass fp32 libm -- "
        "max-reduce (`>`, NaN-safe) -> exp(arg<=0) -> normalize; exp is fp32 libm "
        "(~1 ulp), NOT vectorized qf32, so the qf32 2^-13 magnitude-mismatch "
        "concern DOES NOT APPLY (it was premised on a qf32 exp). RoPE is scalar "
        "fp32 libm cos/sinf (~1 ulp, NOT the reference 5-term polynomial); its "
        "1.3e-5 rel hangs on libm fp32 + fp16 round. SIX-POINT DEBT STATUS: "
        "(1) two-pass not online -- per the three-separate decision, online in "
        "backlog; (2) |k| extended-domain EXHAUSTIVE cashed -- extreme input "
        "forcing |k|~138 (> the feared 126) gives out 9.5e-7 green: max-subtract "
        "makes exp arg<=0, large-|k| underflows to 0 (correct), structurally no "
        "blow-up; (3) qf32 same-sign tightening, recip wide-range, dual-barrier "
        "LAYERED envelope NOT built -- the scalar fp32 path judges end-to-end and "
        "folds softmax's isolated envelope into the output number, a simplification "
        "the scalar path permits. HANGS ON: fp16 activation contract; scalar libm "
        "exp/cos-sin (if moved to vectorized qf32 / polynomial the six-point "
        "concerns RE-ACTIVATE and this must be re-derived); x V convex-combination "
        "boundedness. The lane-deinterleave of the fp16 widening multiply is a "
        "CORRECTNESS precondition (sum ops immune, order-preserving ops must "
        "reinterleave), not an error term.",
    ),
    # SIGMOID microkernel (stable sign-select form), intercepted at the graph
    # layer before Inductor's naive 1/(1+exp(-a)) decomposition. Composite: wraps
    # HEXKL_EXP_REDUCE + HEXKL_EXP_POLY_DEG5 + HEXKL_RECIP_NEWTON + a sign-select.
    # Measured 2.42e-6 over [-20,20] on v73 silicon, margin x2. THREE
    # preconditions: (1) clamp domain |a|<=88; (2) |dk|<=1 range-correction
    # (exhaustive over 268M fp32); (3) conditioned on the qf32 add -- the stable
    # rewrite is REQUIRED only because naive 1/(1+exp(-a)) is infeasible under
    # qf32's 2^-13 mismatch add (it is fine in IEEE, ~1 ulp + graceful inf
    # saturation); if the fast path's arithmetic moves to IEEE semantics this
    # rewrite downgrades from "must" to "optional optimization" (4th qf32-add
    # hanging point; see GENERAL re-pricing note).
    "HEXKL_SIGMOID": InstrError(
        approx=2.4e-6,
        rounding=2.0e-7,
        margin=2.0,
        note="stable sign-select microkernel. EXHAUSTIVE max rel vs libm over "
        "235M fp32 on v73 silicon: 2.60e-6 in the meaningful domain (|a|<=17); "
        "the saturated tail |a|>17 has higher rel but negligible absolute error "
        "(sigma ~ 0/1 there). Upgraded from a 1M-grid 2.42e-6 that under-sampled "
        "the error surface's narrow peaks -- margin now covers future change, "
        "not sampling variance. Transferred to codegen by a bit-exact compare "
        "(generated native product == hand-written). Hangs on |a|<=88 clamp, "
        "|dk|<=1, qf32-add conditioning, the walker's helper transcription + "
        "compile flags (re-run the bit-compare if _HVX_TRANSCENDENTAL_HELPERS or "
        "the toolchain changes), AND -- 2D context -- on the vector path being "
        "bit-identical to 1D (verified 16x64) while the scalar tail runs libm "
        "(more accurate, within envelope); tail predication will unify these and "
        "is an EXPECTED bit-baseline change, not a regression.",
    ),
    # tanh via the identity tanh(x) = 2*sigmoid(2x) - 1, reusing HEXKL_SIGMOID.
    # Design bound: sigmoid's ~2.6e-6 relative propagates through 2s-1 (absolute
    # error ~2*delta_sigma*sigma; rel is O(1) where tanh is O(1)). Measured on
    # silicon when the tanh kernel is validated (same harness as sigmoid).
    "HEXKL_TANH": InstrError(
        approx=1.8e-6,
        rounding=2.0e-7,
        margin=2.0,
        note="2*sigmoid(2x)-1 reusing HEXKL_SIGMOID. MEASURED on v73 silicon "
        "over [-8,8]: absolute error <= 8.4e-7; meaningful relative ~1.8e-6 "
        "where |tanh| is O(1). Rel blows up near 0 (tanh -> 0) but the absolute "
        "error is negligible there -- same shape as sigmoid's saturated tail.",
    ),
    # Reciprocal via Newton for sigmoid 1/(1+e). MEASURED on silicon *in
    # isolation* (1/x over [1,2] alone): a bit-hack seed needs 3 Newton steps to
    # reach ~3.5e-7; 2 steps plateaus at ~1.2e-5. (An earlier "2 steps suffice"
    # reading was taken inside the full sigmoid while a k-extraction bug's ~2e-4
    # error swamped the 2-vs-3-step difference -- a component's accuracy only
    # measures true in isolation.) Hangs on step count 3 and the seed magic;
    # re-measure if the denominator range widens.
    "HEXKL_RECIP_NEWTON": InstrError(
        approx=3.5e-7,
        margin=2.0,
        note="measured on v73 silicon: 3-step Newton over denom in [1,2]; "
        "2 steps insufficient (~1.2e-5); hangs on step count 3 and seed magic",
    ),
}


def instruction_error(instruction: str) -> InstrError:
    """Typed per-instruction error (rounding and approx kept separate).

    Fails loudly for an unregistered instruction: a new instruction must declare
    its error so the budget can never silently follow a stale default.
    """
    if instruction not in HVX_INSTRUCTION_U:
        raise exc.BackendUnsupported(
            "qualcomm", f"no registered u for HVX instruction {instruction!r}"
        )
    return HVX_INSTRUCTION_U[instruction]


def hvx_instruction_u(instruction: str) -> float:
    """Worst-case total relative error of an emitted HVX instruction.

    Convenience over :func:`instruction_error` for callers that want the single
    summed number; the typed terms remain available for attribution.
    """
    return instruction_error(instruction).total


def dot_product_envelope(
    abs_partial_sum: float, depth: int, c: float = 1.0
) -> float:
    """Per-element absolute tolerance ``c * u * D * sum_b |s_b * P_b|``.

    Args:
        abs_partial_sum: ``sum_b |s_b * P_b|`` for this output element.
        depth: ``D``, the deepest inter-block reduction depth in the schedule.
        c: dimensionless calibration constant (default 1.0 = worst-case bound).
    """
    return c * FP32_UNIT_ROUNDOFF * depth * abs_partial_sum


def _strip_helper_block(csrc: str) -> str:
    """Remove the composite-microkernel helper preamble from the scan.

    The qf32 intrinsics inside those helpers are internal to composite
    instructions whose error is charged at the call site (HEXKL_* markers);
    counting them again would double-count (and pin the budget to the raw qf32
    add's 2^-13 worst case instead of the composite's measured error).
    """
    begin, end = "HEXKL_HELPERS_BEGIN", "HEXKL_HELPERS_END"
    while begin in csrc and end in csrc:
        i = csrc.index(begin)
        j = csrc.index(end, i) + len(end)
        csrc = csrc[:i] + csrc[j:]
    return csrc


def emitted_hvx_instructions(csrc: str) -> list[str]:
    """The registered HVX instructions that appear in generated fast-path C.

    This is the emission record the budget reads from -- the actual instructions
    in the code, not an op's assumed default lowering. The composite-microkernel
    helper preamble is skipped so composites are charged once, at their marker.
    """
    csrc = _strip_helper_block(csrc)
    return sorted(name for name in HVX_INSTRUCTION_U if name in csrc)


def kernel_worst_u(csrc: str) -> float:
    """Worst-case per-op relative error over the instructions a kernel emits.

    A sound (if not always tight) per-op ``u`` for the kernel's error budget:
    the largest ``u`` among the emitted arithmetic instructions. IEEE fp32 when
    nothing lossier than a multiply was emitted.
    """
    emitted = emitted_hvx_instructions(csrc)
    if not emitted:
        return FP32_UNIT_ROUNDOFF
    return max(hvx_instruction_u(name) for name in emitted)


def within_budget(
    impl: np.ndarray, oracle: np.ndarray, budget: np.ndarray
) -> bool:
    """Mechanism: whether ``|impl - oracle| <= budget`` element-wise.

    The check function eats a single per-element budget number; assembling that
    budget is the caller's job (strategy). Multi-term budgets compose here --
    e.g. a downstream stage's budget is (reduction residual x sensitivity) plus
    the stage's own rounding, summed by the caller before calling this. A zero
    budget entry demands bitwise equality. Compared in float64 so the check
    introduces no rounding of its own.
    """
    impl = np.asarray(impl, dtype=np.float64)
    oracle = np.asarray(oracle, dtype=np.float64)
    budget = np.asarray(budget, dtype=np.float64)
    return bool(np.all(np.abs(impl - oracle) <= budget))


def within_envelope(
    impl: np.ndarray,
    oracle: np.ndarray,
    abs_partial_sums: np.ndarray,
    depth: int,
    c: float = 1.0,
) -> bool:
    """Convenience: check against the bare reduction budget
    ``c * u * depth * abs_partial_sums`` (one stage / one scalar barrier).

    For a multi-stage kernel, call :func:`within_budget` per scalar barrier with
    a caller-assembled budget instead of folding stages into one product.
    """
    abs_partial_sums = np.asarray(abs_partial_sums, dtype=np.float64)
    budget = c * FP32_UNIT_ROUNDOFF * depth * abs_partial_sums
    return within_budget(impl, oracle, budget)
