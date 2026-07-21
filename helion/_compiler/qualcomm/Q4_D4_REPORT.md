Q4 D4 -- THE FIDELITY TRAJECTORY, END TO END
=============================================
branch qualcomm-q4-epilogue-fidelity
target QCS8550 Hexagon v73 DSP/HVX, SDK 6.4.0.2, hexagon-clang 19.0.07, -mv73
driver test/qualcomm_d4_board.py, results test/qualcomm_d4_results.json

THE RESULT
----------
Q4 greedy generation on the DSP now produces the SAME 16 tokens as both CPU
references, on all three frozen prompts, with the fidelity kernel running the
whole trajectory. S3-B/B2 is where this started: Q8 matched and Q4 did not,
because the qf32 epilogue's per-step rounding moved an argmax that was already
near-tied, and the divergence then compounded through the KV cache.

  group      tokens == host bridge   tokens == torchao   gap ratio p50/p90/max
  Q4/short          yes                    yes            0.0000 / 0.0000 / 0.0000
  Q4/mid            yes                    yes            0.0000 / 0.0000 / 0.0000
  Q4/long           yes                    yes            0.0000 / 0.0000 / 0.0000
  Q8/short          yes                    yes            0.0278 / 0.1092 / 0.3432
  Q8/mid            yes                    yes            0.0237 / 0.0798 / 0.2054
  Q8/long           yes                    yes            0.0429 / 0.2016 / 0.2860

260 checks, 0 failures, nothing stopped early.

Q4's zeros are not a degenerate reading of the metric: the same metric on the
same runs gives Q8 a max of 0.3432, so it does move. Q4 reads zero because every
logit is bit-identical to the host's, which is the property the scalar IEEE
epilogue was built to have.

WHAT RAN
--------
The WHOLE trajectory is mode 18 -- the prefill that produces token index 0 and
all fifteen M=1 decodes. A mixed trajectory (mode 17 prefill, mode 18 decode)
would seed the recursion with the KV state of the kernel under suspicion, and
the driver refuses a non-uniform configuration before it opens a session; one of
the negative controls is exactly that attempt.

Every call goes through ``HexagonQuantizedLinear`` and the registered custom op
with ``epilogue="scalar_ieee", experimental_numerics=True``. No device helper is
called directly.

Gates, thresholds, the sampling rule and the 16-token window are B2's, imported
rather than restated; a test asserts the driver holds no copies of their numeric
values. Token index 16 is neither generated nor judged.

PER-STEP EVIDENCE (Q4, every step of every prompt)
---------------------------------------------------
  * logits, final hidden state and all 12 layers of KV are BIT-IDENTICAL to the
    host bridge -- not close, identical;
  * KV grows by exactly one per step, shapes and finiteness check out, and the
    J2a context-SHA chain passes;
  * 48 RPC per forward and 16 x 48 = 768 over the gated window;
  * 48/48 resident weight hits, 0 B warm upload, 0 evictions;
  * one session per group, request ids strictly increasing;
  * evidence on every projection: requested and selected epilogue both
    ``scalar_ieee``, ``experimental_numerics`` true, status
    ``q4_fused_scalar_ieee_vtcm_validated_v73_pending_model``,
    ``production_ready`` FALSE;
  * ``model.generate(max_new_tokens=16, do_sample=False, use_cache=True)``
    returns the same tokens as the hand-written loop;
  * lm_head is still a CPU PyTorch Linear.

Q8 is judged the way it always was -- token identity plus V73_QF32_EPILOGUE --
because the qf32 kernel is not supposed to be bit-identical to the scalar order.
Demanding that of it would be inventing a gate B2 never set. Its bit-equality
counts are reported, not gated.

THE DECISIVE-GAP METRIC
------------------------
D1's formula, not re-derived:

    take HOST's top-1/top-2 pair for that decision
    margin    = host[top1] - host[top2]            (asserted > 0 before running)
    gap_error = |(dev[top1] - dev[top2]) - (host[top1] - host[top2])|
    ratio     = gap_error / margin

All 16 decisions of all six groups are reported. Hard gate: global max < 0.5.
Observed global max 0.3432 (Q8/long 0.2860, Q4 all 0.0000). Every host margin
was strictly positive; the run asserts that before it computes anything, because
the ratio is undefined at a tie.

PROJECTION-LEVEL AUDIT
-----------------------
Sampling rule: B2's fixed set {1, 2, 8, 16} plus torchao's tightest-margin step,
decided from the CPU reference before any board work. B2's fixed set includes
step 16, which is the forward BEYOND the gate; D4 is forbidden to run or judge
it, so it is recorded as ``fixed_outside_the_judged_window: [16]`` rather than
quietly dropped or quietly invented. The audited set is therefore {1, 2, 8} plus
the tightest step -- 6 for short and long, 11 for mid, which are two of the three
carriers D1 froze and the step B2 saw flip.

At every audited step, for Q4: 48/48 projections on mode 18 with compiled ==
executed, all 48 names present and unique, every projection bit-identical to the
device's own scalar path, VTCM acquire/release 1/1 each, canaries checked and
intact, ``partial_ddr_bytes = 0``, and 48/48 envelopes pass at max ratio
0.000e+00. Shadow-audit RPCs are counted separately from generation RPCs and
never enter the generation cost.

NEGATIVE CONTROLS -- each on its own gate
------------------------------------------
  scalar_ieee without the experimental authorisation   RoutingUnsupported
  one projection reverted to the default epilogue      MixedTrajectory
  a mixed mode-17 / mode-18 trajectory                 MixedTrajectory
  a duplicated projection in the audit set             MixedTrajectory
  a tampered context SHA in the KV chain               MixedTrajectory

PERFORMANCE -- reported, not gated, and not hidden
---------------------------------------------------
  group     cold preload  warm prefill  decode median (p10/p90)  48 FastRPC  CPU
  Q4/short      4.9 s        1184 ms      586 ms (511/623)         137 ms   448 ms
  Q4/mid          --         2967 ms      631 ms (507/665)         133 ms   497 ms
  Q4/long         --         5340 ms      550 ms (482/613)         121 ms   429 ms
  Q8/short      7.0 s        1809 ms      553 ms (507/651)          85 ms   468 ms
  Q8/mid          --         2272 ms      574 ms (503/606)          88 ms   486 ms
  Q8/long         --         4417 ms      573 ms (515/601)          82 ms   491 ms

  16-token generation wall clock: Q4 11.1 / 12.6 / 15.2 s, Q8 9.3 / 13.4 / 11.8 s.
  Shadow audit, listed separately and never counted as generation: 24.6 .. 33.9 s
  per group.

Mode 18's prefill cost is real and is not hidden here. Against the D2.1
microkernel ratios (M=1 1.512x, M=28 2.114x, prefill + 15 decodes 1.728x) the
model-level picture is milder than the kernel-level one, because the 48 FastRPC
calls are a minority of a decode step: the CPU side (attention, KV, lm_head,
activation quantisation and the correction) dominates at ~429..497 ms against
~121..137 ms of device time. Q4's prefill at the long prompt is 5340 ms against
Q8's 4417 ms; the per-step device time is 121..137 ms against Q8's 82..88 ms,
i.e. about 1.5x on the DSP portion, consistent with D2.1's M=1 1.512x.

Nothing about the decode median should be read as a mode-18 penalty: Q4 and Q8
decode medians overlap because both are dominated by the same CPU-side work.

WHAT THIS DOES NOT DO
----------------------
It does not promote anything. The numerics status is still
``q4_fused_scalar_ieee_vtcm_validated_v73_pending_model``, still absent from
``PRODUCTION_READY_STATUSES``, AUTO still cannot select mode 18, and the default
Q4 path is still mode 17. A test asserts the driver contains no promotion call
at all.

Also unchanged from earlier stages: the 256 KiB VTCM lease is what the resource
scheduler sees on every call, while the partial the algorithm touches is
768 B (D=3) or 3072 B (D=12). Both numbers appear wherever either does.
