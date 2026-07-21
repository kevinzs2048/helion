# S3-B: the contract corrections, and the measurements that forced them

## Part 1 -- B0, host only

B0 is the host-only half of S3-B: greedy token-by-token generation with a KV
cache, judged on token identity, run entirely on the CPU so that the board stage
is cheap and falsifiable before a single FastRPC is spent. Driver:
`test/qualcomm_s3b_host.py`. Guards: `test/test_qualcomm_s3b_judge.py`.

Two things in the S3-B contract turned out to be wrong. Neither was fixed by
moving a number — **no kernel, ABI, protocol or numeric threshold changed** —
and both are recorded here with the red numbers that forced them, because a
correction that only survives in its corrected form is indistinguishable from a
workaround.

## Correction A — the gated activation mapping type

S3-B gates our host bridge against torchao's own CPU quantized model on greedy
token identity. The first host run gated S3-A's configuration, a **symmetric**
per-token int8 activation, and went red in 3 of 6 cells:

| old primary (symmetric) | short | mid | long |
|---|---|---|---|
| **Q8** | **diverges at token 6** | identical through 24 | identical through 24 |
| **Q4** | identical through 24 | **diverges at token 14** | **diverges at token 5** |

The defect was in the comparison, not in the backend. torchao's config declares
`act_mapping_type=ASYMMETRIC`; a symmetric-activation model and torchao's model
are two different quantized models, so asking one to reproduce the other's
greedy tokens was never a test of this backend. The primary is now the
**asymmetric** per-token activation — `HexagonQuantizedLinear`'s own
pre-existing `symmetric` constructor argument, with the rank-one correction
already covering a per-token zero point since S0 §1.

| new primary (asymmetric) | short | mid | long |
|---|---|---|---|
| **Q8** | identical through 16 (refs part at 20) | identical through 24 | identical through 24 |
| **Q4** | identical through 24 | identical through 16 (refs part at 16) | identical through 24 |

`test_the_primary_matches_torchaos_own_activation_semantics` reads the mapping
type out of the config the driver actually constructs, so the two cannot drift
apart again without a test failing.

**S3-A's symmetric results remain valid backend verification** — device against
host, the same configuration on both sides. They are no longer evidence of
semantic agreement with torchao. The symmetric path still runs in B0 on every
prompt and layout and is reported, labelled `diagnostic`.

## Generation length: T=24 is recorded as NOT attained

The hard gate is the pre-registered **T=16**, and nothing beyond token 16 is
claimed. T=24 is unsatisfiable, and not because of the device: the two host
references part company with *each other* at token 21 (Q8 short) and token 17
(Q4 mid), so no device can match both over 24 steps.

**Q4/mid clears the 16-token gate with zero margin** — it diverges at exactly
index 16, the first token past the gate. That is stated rather than smoothed
over.

## Correction B — cache vs full-prefix recompute is not a backend judge

The KV anchor originally required the cached decode to agree with recomputing
the whole prefix under `use_cache=False`, top-1 identical and inside S3-A's
normalized gate. On the host, before any device involvement, 4 of 24 anchors
failed, the worst at rel_RMS 1.398e-01 against a 2e-2 gate.

Two isolations, in the order they were run:

1. **Our path is not M-dependent, bit-exactly.** One projection, `module(X)` for
   `X` of 31 rows against the same rows fed one at a time and stacked:
   `max|Δ| = 0.000e+00` for Q8 and Q4 × symmetric and asymmetric. The M=1 decode
   and the M=L recompute do not differ because of the bridge.
2. **The difference is born in fp32 and amplified by the quantizer.** Per-layer
   `max_abs` between the cached path and the recompute, mid prompt:

```
fp32           L0 1.7e-05  L3 2.1e-05  L11 7.8e-04  ln_f 4.9e-04  logits 8.5e-04
Q4/asymmetric  L0 6.7e-06  L3 9.5e-06  L11 6.1e-05  ln_f 1.5e-05  logits 7.6e-05
Q4/symmetric   L0 0.0e+00  L3 6.5e-03  L4 1.3e-01   L11 1.6e+01   logits 1.7e+01
```

torch's own attention differs by ~1e-5 between M=1 and M=L; the fp32 row shows
that difference never amplifies when no quantizer is in the path. A quantizer is
a step function, and int4's quantum is 16x coarser than int8's, so at layer 3
that 1e-5 crosses a rounding boundary and becomes O(1) in a single layer, then
compounds. torchao's own model shows the same effect (up to 7.169e-03); it
simply did not cross the gate.

So the comparison is ill-posed for judging a backend: it puts two different fp32
computation graphs through a discontinuous function and charges the difference
to whoever is under test. The replacement compares like with like:

| | what | gated in |
|---|---|---|
| **J2a** | KV structure: 12 layers, `[1, 12, L, 64]`, length +1 every step, no cache reused across prompts, context SHA chain intact | B0 + B1 |
| **J2b** | device cached loop vs host bridge cached loop — same prompt, same M per step, same quantization scheme; `final_hidden`/logits under S3-A's normalized gate; greedy tokens identical | B1 |
| **J2c** | device scalar KV bit-identical to host; `fast_fake` bit-identical to scalar; HVX-accumulated KV finite and inside the normalized gate; the projection envelope judged **only** on a common-input shadow, never on host/device streams that have already diverged | B1 |
| **J2d** | cache vs full-prefix recompute, for fp32, host bridge, torchao and device: top-1, rel_RMS and the growth curve are **diagnostics** | never |

J2c's last clause is S3-A's lesson written into the contract: S3-A's judge once
convicted every projection of an error its input carried by comparing outputs
taken from two forwards whose residual streams had already diverged.

## What B0 asserts, green

Three prompts (7 / 28 / 67 tokens) x Q8 and Q4, both activation mapping types,
24 decode steps generated, 16 gated:

* host bridge and torchao produce **identical greedy tokens over the first 16**
  in all six primary cells;
* J2a green in all twelve cells;
* fp32 tokens survive the `Conv1D -> nn.Linear` conversion the torchao reference
  needs, so a divergence can never be blamed on that;
* the 48 packed weights are handle-for-handle the ones S3-A's `swap_all`
  produces, so "the same weights" is checked rather than claimed;
* `lm_head` is quantized in neither reference — N=50257 fails the tile geometry;
* no device runner is ever constructed: B0 touches no SDK and no ADB.

Four negative controls, each with a premise check proving it is green when
nothing is broken, and each accepting only its declared exception type:

| control | result |
|---|---|
| rank-one correction disabled | tokens diverge at step 0; evidence shows all 48 still routed |
| activation zero point 0 instead of 128 | tokens diverge at step 0 |
| forged KV prefix | `KvAnchorError`, on the recorded context SHA |
| one projection left on the PyTorch path | `RouteAuditError` naming `h.7.mlp.c_fc` |

The forged-prefix control is worth its own line: it did **not** fire the first
time. The anchor detected a swapped context only by noticing the top-1 came out
different, and a wrong prefix that happens to predict the same token passed.
The anchor now compares the context SHA recorded during decode, before it looks
at any number, so the case is impossible rather than unlikely.

Stops here, before B1.

---

## Part 2 -- B1, the asymmetric primary on silicon

Driver: `test/qualcomm_s3b_board.py`. Guards: `test/test_qualcomm_s3b_board_judge.py`.
Prompt `mid` (28 tokens), Q8 and Q4, five paths through one generation loop:
torchao CPU, host bridge, device scalar, device `fast_fake`, device HVX.

B1 needed two more corrections, both of the same family as B0's and both found
by a gate going red on the board rather than by inspection. Neither moved a
threshold.

### Correction C -- a numeric gate cannot judge two trajectories that have parted

The first B1 run compared the device's real generation against the host's real
generation numerically. Decode step 1 came back at rel_RMS **6.511e-02** against
the 2e-2 gate while step 2 passed at 6.886e-03. Feeding the device step the
*host's* cache instead put the same step at **6.039e-03**.

The error was not made at step 1. The device's step-1 input is its own step-0
output, which differed from host's by 9.582e-03 — inside the prefill's own gate —
and the quantizer amplified it (layer 1 jumped 6.2e-06 → 7.9e-02). Two recursive
states that have legitimately parted are not the same input.

So J2b became two orthogonal hard gates:

* **J2b-trajectory** — the device generates with its OWN cache, nothing injected;
  every greedy token must equal host bridge AND torchao; KV structure, length,
  finiteness, routing and residency are hard.
* **J2b-shadow** — one audit call per step on host's cache and host's input
  token, its output cache discarded, its RPCs counted separately from generation.

### Correction D -- what the shadow can be gated on

The second run then failed the shadow's whole-model M=1 number too: Q4 step 1 at
rel_RMS **8.544e-02**, while step 2 came back at **1.413e-07**. On the very same
input, all 48 projections passed their own `V73_QF32_EPILOGUE` + correction
envelope with max_ratio **1.876e-04** — three orders of magnitude inside — and
the worst three were `h.6.attn.c_proj`, `h.11.mlp.c_fc`, `h.3.mlp.c_fc`.

The mechanism is **deterministic and input-sensitive, not random**. The integer
core is bit-exact, so HVX and host differ only by the fp32 epilogue's association
order — about 1e-7, which is exactly what the step-2 shadow measures. Whenever
that 1e-7 crosses a quantization rounding boundary in any of the 12 layers, the
output moves by one quantum, and int4's quantum is 16x int8's. The same effect at
M=28 is diluted by aggregating over rows: the Q8 prefill's per-row spread is
p50 8.415e-03 with **one row at 2.257e-02**, above the gate the aggregate
(9.582e-03) passes comfortably.

A whole-model M=1 rel_RMS therefore cannot separate a wrong projection from one
boundary crossing, and it is **never compared to a threshold**. The final decode
contract:

| instrument | status | what it proves |
|---|---|---|
| integer core, scalar vs host, `fast_fake` vs scalar | HARD, bit-exact | the kernel's integer semantics are unchanged |
| all 48 HVX projection envelopes on the shadow input, exactly 48/48 | HARD | **the local envelope proves the HVX projection computation meets the v73 numerical contract under the same input** |
| greedy token identity vs host bridge AND torchao | HARD | **the token gate proves the 16-step real device recursive trajectory is functionally identical to both CPU references** |
| M=28 prefill aggregate `rel_RMS`/corr/max_abs | HARD (S3-A's gate, unchanged) | the prefill's numerics |
| whole-model M=1 rel_RMS/corr/max_abs, margins, per-layer curve | REPORTED | **quantization-boundary sensitivity diagnosis only** |

Nothing here relaxes a kernel gate: bit-exactness, all 48 envelopes, the prefill
aggregate gate and token identity are all still hard, and no threshold moved.

### B1 results, both layouts green

| | Q8 | Q4 |
|---|---|---|
| prefill HVX `final_hidden` / logits rel_RMS | 9.582e-03 / 1.492e-03 | 8.392e-03 / 4.055e-03 |
| prefill per-row `final_hidden` p50 / max | 8.415e-03 / 2.257e-02 @row19 | 7.938e-03 / 1.344e-02 @row18 |
| 48 prefill envelopes (common input) | p50 1.811e-04, max 5.139e-04 | p50 1.813e-04, max 5.043e-04 |
| decode tokens, HVX == host == torchao | 198, 464 | 198, 464 |
| shadow envelopes, step 1 / step 2 | 48/48 max 1.795e-04 / 2.361e-04 | 48/48 max 1.876e-04 / 2.152e-04 |
| shadow whole-model rel_RMS, step 1 / 2 *(reported)* | 6.039e-03 / 3.868e-07 | **8.544e-02** / 1.413e-07 |
| trajectory whole-model rel_RMS, step 1 / 2 *(reported)* | **6.511e-02** / 6.886e-03 | 1.589e-01 / 6.541e-03 |
| scalar vs host, `fast_fake` vs scalar | bit-exact, incl. 12-layer KV | bit-exact, incl. 12-layer KV |
| routing | 48 RPC / 48 hit / 0 B / 0 evict per step, one session, request ids 49..192 | same |

Board time, `mid` prompt, including the adb/FastRPC transport — development
scaffolding, not an optimised number:

| | Q8 | Q4 |
|---|---|---|
| cold preload (48 weights) | 8215 ms | 5272 ms |
| warm prefill, M=28 | 2662 ms | 2319 ms |
| one M=1 decode step | 451 ms | 445 ms |
| of which 48 FastRPC invocations | 61 ms | 82 ms |
| of which CPU side (attention, KV, lm_head, host quantization, correction) | 390 ms | 363 ms |

Shadow audit RPCs (48 per step, plus the envelope's own calls) are counted
separately and are never reported as generation cost. B2's six groups x 16
decode tokens project to ~1.6 minutes of board time; T stays fixed at 16 and is
not adjusted by that estimate.

Stops here, before B2.

---

## Part 3 -- B2, the acceptance run, and a split verdict

Driver: `test/qualcomm_s3b_b2_board.py`. Guards:
`test/test_qualcomm_s3b_b2_judge.py`. Committed results:
`test/qualcomm_s3b_b2_results.json`, validated by
`test/test_qualcomm_s3b_b2_results.py`.

Six groups: short / mid / long x Q8 / Q4, each generating the 16 tokens the
public entry point returns.

### What "16 tokens" counts

The authoritative semantics is `model.generate(max_new_tokens=16)`: **token
indices 0..15**, where index 0 comes from the prefill logits and the other
**15** from M=1 decode forwards. `GENERATED_TOKENS = 16` and
`M1_DECODE_STEPS = 15` carry that in code. One further M=1 forward is run and
index 16 recorded as a **diagnostic** that never enters a verdict or a pass
rate.

This is worth stating plainly because the first B2 work order and the driver
disagreed about it, and the ambiguity landed exactly on a token where B0 had
already measured the two CPU references parting company. A host test recomputes
every verdict from the raw token lists so the slice cannot drift.

### The verdicts

| layout | verdict | evidence |
|---|---|---|
| **Q8** | `greedy16_validated_on_fixed_prompts_v73` | all three prompts, 16/16 tokens identical to the host bridge **and** to torchao; `model.generate` identical to the hand-written loop |
| **Q4** | `greedy16_failed_on_v73` | `short` diverges at index 6, `long` at index 14; `mid` passes |

Q4/mid passing does not soften Q4's verdict, and no pass rate is computed across
the two layouts -- a percentage over Q8 and Q4 together would launder a red
verdict.

### The six groups

| group | 16-token gate | first divergence | audit steps (tightest torchao margin) | 48/48 envelopes |
|---|---|---|---|---|
| Q8/short (7 tok) | **PASS** | — | 1, 2, **6**, 8, 16 (0.1653@6) | all pass, max 2.11e-04 |
| Q8/mid (28) | **PASS** | — | 1, 2, **7**, 8, 16 (0.5597@7) | all pass, max 2.36e-04 |
| Q8/long (67) | **PASS** | — | 1, 2, **7**, 8, 16 (0.0333@7) | all pass, max 3.30e-04 |
| Q4/short (7) | **FAIL** | index 6, then 7..15 | 1, 2, **6**, 8, 16 (0.0797@6) | all pass, max 2.37e-04 |
| Q4/mid (28) | PASS | — | 1, 2, 8, **11**, 16 (0.0637@11) | all pass, max 2.15e-04 |
| Q4/long (67) | **FAIL** | index 14, then 15 | 1, 2, **7**, 8, 16 (0.0649@7) | all pass, max 2.67e-04 |

Both Q4 failures are near-ties. At Q4/short index 6 the device picks 257 with
margin 0.0741 while both CPU references pick 4497 with margins 0.0728 and
0.0797; the top-2 candidates are the same pair in the opposite order. At
Q4/long index 14 the device's margin is 0.0331 against torchao's 0.2800.

### What is still green in Q4, and what is not

The failure is at the model level only, and the instruments that judge the
kernel all hold in the failing groups:

* the device **scalar** path reproduces the host bridge **bit-exactly** -- tokens,
  logits and all 12 layers of KV -- at every one of the 17 forwards, including
  the ones where HVX's token differs. The integer core and the bridge are not
  implicated;
* `fast_fake` is bit-exact against scalar throughout;
* every sampled step carries **48/48** HVX projection envelopes inside
  `V73_QF32_EPILOGUE` + correction, in the failing groups as much as the passing
  ones (max 2.67e-04 across all Q4 samples);
* the common-state shadow at Q4/short's failing step 6 returns **host's** token
  4497 with a top1-top2 gap of 0.0728 against host's 0.0728, and 48/48
  envelopes pass at max 2.374e-04. Given the same recursive state the DSP
  computes the same decision.

So Q4's arithmetic meets its contract step by step, and its 16-token trajectory
still does not: the ~1e-7 fp32-epilogue difference, amplified deterministically
at quantization boundaries and carried through the recursion, moves decisions
whose margin is ~0.03-0.08. **The token gate is the model-level exit, and Q4
does not pass it.** "int4's quantum is coarser, so the token gate does not
apply" is not an argument this project accepts.

### Board accounting

Every group: 816 generation RPCs (17 forwards x 48), 48 resident hits per
forward, 0 B uploaded, 0 evictions, one session per layout round, request ids
strictly increasing. Shadow audits add 720 RPCs per group (5 sampled steps x
(48 audit + 96 envelope)) and are **never** counted as generation cost.

| | Q8 short / mid / long | Q4 short / mid / long |
|---|---|---|
| cold preload (per round) | 6791 ms | 4673 ms |
| warm prefill | 1050 / 2283 / 4535 ms | 1210 / 2591 / 4182 ms |
| decode median (p10/p90) | 446 (429/466) / 460 (442/478) / 441 (429/452) ms | 446 (400/457) / 453 (435/630) / 430 (407/470) ms |
| of which 48 FastRPC | 86 / 81 / 82 ms | 90 / 91 / 86 ms |
| of which CPU side | 360 / 379 / 359 ms | 356 / 362 / 344 ms |
| audit, listed apart | 16.3 / 16.8 / 16.1 s | 17.9 / 18.7 / 17.6 s |
| torchao CPU generation | 1.1 / 1.4 / 1.2 s | 1.2 / 1.3 / 1.2 s |

Wall clock includes the adb/FastRPC transport, which is development scaffolding
and is not an optimised number. The DSP's own invocation time is ~19 % of a
decode step; the rest is the PyTorch-side attention, KV, `lm_head`, host
activation quantization and the rank-one correction.

### Backlog, not implemented

Three ways Q4's model-level gate could plausibly be reached. None is attempted
here, and none is evidence of anything until measured:

1. a scalar IEEE epilogue for Q4, trading throughput for association order;
2. selective scalar epilogue on the layers where amplification starts;
3. a higher-precision HVX epilogue.

Stops here. Nothing beyond the 16 gated tokens is claimed, per-forward fusion is
not attempted, and Gap B -- Helion's compiler emitting Hexagon code -- remains
untouched.
