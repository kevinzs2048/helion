# Phase F-A4 HANDOFF — GPT-2 layer-0 MLP thin-slice, full residency chain

**Track:** Worker-A (compiler emitter / runtime).
**Scope of this doc:** the complete F-A4 sub-chain **A4.1 → A4.2 → A4.3 → A4.4**,
which lands the full GPT-2 layer-0 MLP thin-slice
(`c_fc+bias -> GELU -> requant -> c_proj+bias -> residual`, M=1) as a
seven-kernel resident chain driven through `__torch_dispatch__`, then runs it
as the real F-B5.3 two-arm perf schedule over ONE sealed host-side pool —
board-free.

This is the last implementation milestone before full F-A4 goes to board.
No board run, no push, no Worker-B files touched.

## Ancestry chain (linear, append-only)

| commit | kind | phase |
|--------|------|-------|
| `ff3f743b` | docs | F-A4a design survey (binds F-B5 freeze `bb228da4`) |
| `1fb6b797` | code | **F-A4.1** MLP thin-slice modes 515/516/517/519 + board-free numeric reference |
| `c3b030db` | docs | F-A4.1 HANDOFF |
| `fc0018f7` | code | **F-A4.2** native MLP kernels 515/516/517/519 + DSP dispatcher routing |
| `e01ab4d1` | docs | F-A4.2 HANDOFF |
| `26131ee7` | code | **F-A4.3** 7-kernel MLP dispatcher + resident driver |
| `c484f097` | docs | F-A4.3 HANDOFF |
| `835ae585` | code | **F-A4.4** 7-kernel two-arm soak over one sealed 10-role pool |
| _(this file)_ | docs | **F-A4 total HANDOFF** |

Parent of the F-A4.4 code commit: `c484f097`. Every commit is a plain append;
no amend, no rebase.

## What each sub-phase delivered

**F-A4.1 (`1fb6b797`)** — froze the MLP thin-slice mode bindings
515 (GELU-new), 516 (requant), 517 (c_proj Q8 proj), 519 (residual-add);
514 REUSED for both bias-adds; 518 DELETED. Board-free reproduction of B's
F-B5.2 13-SHA ground truth from an A-owned checkpoint. Key numeric fact: the
c_proj qparam must pack the **U8-domain** zero-point (`azp_s8 + 128 = 12`), not
the s8 `-116` the requant returns.

**F-A4.2 (`fc0018f7`)** — native DSP kernels for 515/516/517/519 plus DSP
dispatcher routing; DSP6 v73 ELF exhibits all four symbols. 0 new failures vs
its parent.

**F-A4.3 (`26131ee7`)** — the seven-kernel chain driven end-to-end through
`HexagonDeviceTensor.__torch_dispatch__` (`run_mlp_residency_chain`). Invoke
order `513 -> 514 -> 515 -> 516 -> 517 -> 514 -> 519`. Resident-arm ledger
2 H2D / 1 D2H / 0 intermediate host bytes. The requant 3080B envelope is two
views of ONE storage (act off0/3072B, qparam off3072/8B). Per-boundary SHAs are
the board-free faithful oracle chain, **not** silicon readback. Introduced the
injectable `pool=` seam.

**F-A4.4 (`835ae585`, this milestone)** — the same seven kernels run as the
real F-B5.3 two-arm perf schedule over ONE sealed 10-role pool.

## F-A4.4 pool manifest — the 10 frozen F-B5.3 roles (12 buckets)

`POOL_ROLES_MLP_TWO_ARM` reserves exactly the frozen F-B5.3
`REQUIRED_POOL_ROLES` — no self-added, no missing role. `host_roundtrip_temp`
carries three shape-buckets (one per distinct baseline bounce shape), so the
role count is 10 while the physical bucket count is 12.

| role | dtype | shape | cap | purpose |
|------|-------|-------|-----|---------|
| `cfc_activation_envelope` | uint8 | (776,) | 1 | H2D input (act u8[1,768] + qparam 8B) |
| `residual_input` | fp32 | (1,768) | 1 | H2D input |
| `cfc_pre_bias` | fp32 | (1,3072) | 1 | K1 (513) output |
| `cfc_post_bias` | fp32 | (1,3072) | 1 | K2 (514) output |
| `gelu_out` | fp32 | (1,3072) | 1 | K3 (515) output |
| `requant_envelope` | uint8 | (3080,) | 1 | K4 (516) output (u8[1,3072]+8B qparams) |
| `cproj_pre_bias` | fp32 | (1,768) | 1 | K5 (517) output |
| `cproj_post_bias` | fp32 | (1,768) | 1 | K6 (514 REUSE) output |
| `residual_out` | fp32 | (1,768) | 1 | K7 (519) output; sole final D2H |
| `host_roundtrip_temp` | fp32 | (1,3072) | 1 | baseline bounce scratch (12288B) |
| `host_roundtrip_temp` | uint8 | (3080,) | 1 | baseline bounce scratch (3080B) |
| `host_roundtrip_temp` | fp32 | (1,768) | 1 | baseline bounce scratch (3072B) |

Reserve + seal happen OUT of the timed window and are the ONLY physical
`buffer_alloc`. Weights/biases (`cfc_blob`/`cfc_bias`/`cproj_blob`/`cproj_bias`)
cold-load once via `copy_from_host`, also out of window.

## Two-arm schedule and ledgers

28 arms total: **4 warmup + 24 measured**, AB/BA counterbalanced (each pair
alternates the leading arm so neither systematically first). Exactly 14
resident (A) + 14 baseline (B).

**Resident arm (A):** 2 H2D (776B c_fc envelope + 3072B residual_in), 7 invokes
in order `513,514,515,516,517,514,519`, 1 D2H (3072B residual_out), and **ZERO
intermediate host bytes** — the six inter-kernel results move only as resident
descriptors (fd + byte_offset reference; no bytes touch the host between
kernels).

**Baseline arm (B):** the SAME seven kernels, but each of the six inter-kernel
boundaries is bounced D2H → pooled host scratch → H2D, giving **8 H2D / 7 D2H**
at the frozen byte counts `[12288,12288,12288,3080,3072,3072]`. Numerically
identical to the resident arm (the byte round-trip is exact), so bit-exact vs
the same frozen golden.

Per-invoke output-role override (`set_next_output_role` /
`take_next_output_role` in `hexagon_torch.py`) routes each kernel to its own
frozen slot while both 514 bias-adds stay on the `__torch_dispatch__` route.

## 28-arm soak window cleanliness

Inside the armed window (after seal, before close), **ZERO** physical churn:

```
buffer_alloc:   0
buffer_release: 0
buffer_mmap:    0
buffer_munmap:  0
pool_miss:      0
```

Pool lifecycle:

```
n_acquire:     336   (28 arms × (2 inputs + 7 outputs + 3 intermediate/bounce))
n_recycle:     336   (= n_acquire; every slot returned)
n_miss:        0     (post-seal unreserved role fails loud)
n_checked_out: 0     (per-chain live count returns to baseline)
high_water:    4     (max simultaneous checked-out slots)
```

Every chain's `residual_out` bit-exact vs B's frozen golden
`fed2f5f4e98ed215f7edf221048434612e0e2c514212cf421f18d2d670575ecc`.

After `close()`, physical storage/mapping = 0 (`live_after_close == 0`).

## Reference lifecycle — no reliance on GC

Every `.view()` and its `HexagonDeviceTensor` wrapper is explicitly `.release()`d
before the underlying storage is `pool.recycle()`d, bringing each storage back
to `refcount == baseline` (1) before recycle.

Example (resident arm, K1 c_fc projection):

```python
v_cfc_act = cfc_env_s.view((_M, _CFC_K), byte_offset=0)           # incref
v_cfc_qparam = cfc_env_s.view((_QPARAM_NBYTES,), byte_offset=768) # incref
cfc_act_dt = ht.HexagonDeviceTensor(v_cfc_act, module)            # NO incref
cfc_qparam_dt = ht.HexagonDeviceTensor(v_cfc_qparam, module)      # NO incref

module.set_next_output_role(ht.POOL_ROLE_CFC_PRE_BIAS)
cfc_pre_dt = torch.ops.helion_hexagon.q8_projection_m1(
    cfc_act_dt, cfc_blob_dt, cfc_qparam_dt, _M, _CFC_N, _CFC_K)

v_cfc_act.release()      # decref
v_cfc_qparam.release()   # decref
# ... later, soak loop after arm completes:
env.release()            # decref -> refcount==1 (pool baseline)
pool.recycle(env.storage)  # accepted; back to free-list
```

The pool's `recycle` **refuses** any storage with `refcount != baseline` and
fails loud: `"a tensor or a view of it is still referenced -- release it before
recycling, no reliance on GC"`.

## Regression vs parent `c484f097` — delta = 0

```
19 failed, 1665 passed, 10 skipped
```

The 19 failures are the **pre-existing branch baseline** (build-identity /
manifest / frozen-descriptor audits requiring the DSP6 cross-compile toolchain
absent from this env). They are byte-identical node IDs to the F-A4.3 baseline
recorded in `PHASE_F_A4_3_HANDOFF.md`.

**Passed count grew by exactly 13** — the new F-A4.4 tests in
`test_qualcomm_hexagon_f_a4_4_two_arm_soak.py`.

**Conclusion: delta = 0 new failures versus parent.**

## Targeted verification — 13/13 F-A4.4 tests PASS

```
pytest test/test_qualcomm_hexagon_f_a4_4_two_arm_soak.py
# -> 13 passed in 8.33s
```

Test coverage:

- **TestScheduleAndRoles:** 4 warmup + 24 measured ABBA, exactly 10 roles,
  reserve+seal covers 10, 28 arms balanced 14/14.
- **TestResidentArmLedger:** 2 H2D / 1 D2H / 0 intermediate / 7 invoke / order
  `[513,514,515,516,517,514,519]`; `via_torch_dispatch == True`,
  `host_numeric_substitution == False`.
- **TestBaselineArmLedger:** 8 H2D / 7 D2H, `roundtrip_boundaries == [12288,
  12288, 12288, 3080, 3072, 3072]`, invoke order.
- **TestWindowClean:** window `buffer_alloc/release/mmap/munmap/pool_miss`
  all 0; `pool_enabled == True`.
- **TestGoldenAndLifecycle:** `all_bitexact == True`, `distinct_out_shas ==
  {golden}`, `n_checked_out == 0`, `n_acquire == n_recycle`, `n_miss == 0`.
- **TestFailLoudOnMiss:** post-seal unreserved role raises
  `ResidentPoolError`, no `buffer_alloc`.

## Files in the F-A4.4 code-only commit (`835ae585`, exactly 3 files)

**Production:**
- `helion/_compiler/qualcomm/device/hexagon_torch.py` (M): 9 new role
  constants + per-invoke output-role override seam (`set_next_output_role` /
  `take_next_output_role`).
- `helion/_compiler/qualcomm/device/resident_mlp_driver.py` (M):
  `POOL_ROLES_MLP_TWO_ARM`, `reserve_mlp_two_arm_pool`,
  `_mlp_two_arm_schedule`, `_run_mlp_resident_arm`, `_run_mlp_baseline_arm`,
  `run_mlp_two_arm_soak`.

**Test:**
- `test/test_qualcomm_hexagon_f_a4_4_two_arm_soak.py` (new): 13 tests driving
  the chain over the faithful off-board 7-mode runner model (reuses F-A4.3's
  `_MLPResidentRunnerModel` / `_load_fixture` / `_GOLDEN` / `_INVOKE_ORDER`
  via sibling import).

**Excluded (not F-A4.4):**
`helion/_compiler/qualcomm/PHASE_F_A3_9_DESIGN_REVIEW.md` (pre-existing
untracked design doc).

## Artifact SHA256 (code-only commit `835ae585`)

```
resident_mlp_driver.py: 9d2501a1317cf0543c272af98386b9b36d8500676a71db2cadae12f28587bf57
hexagon_torch.py:       a09b8a7a9b4e302b1ea449e8c64785fd5fdbc45c94f5a8011095b3636a12bd96
test_..._f_a4_4_two_arm_soak.py: df0476f4706a19b89377b29ef3517f7d74cfe39dd436424a08fc40cbaca7549a
```

## Design decisions and constraints

**Why per-invoke output-role override instead of mode-keyed dispatch?** The
invoke order reuses mode 514 twice (c_fc bias, c_proj bias) — if
`_handle_bias_add` unconditionally acquired `POOL_ROLE_FINAL`, both 514 invokes
would collide on the same slot. The one-shot override (`set_next_output_role`)
arms the role immediately before each op, consumed by `_acquire_output`, giving
each kernel its own frozen slot while staying on the `__torch_dispatch__` route.

**Why 3 shape-buckets under one `host_roundtrip_temp` role?** The baseline arm
bounces six boundaries with three distinct shapes: fp32[1,3072] (K1/K2/K3
outputs, 12288B), uint8[3080] (K4 requant envelope), fp32[1,768] (K5/K6
outputs, 3072B). A pool key is `(role, dtype, shape, strides)` + generation,
so each distinct shape needs its own bucket. All three share the role name
`host_roundtrip_temp` so they logically group, but physically they're three
separate capacity-1 buckets. `per_role_stats()` aggregates by role NAME only
(last bucket wins), while `manifest()` lists every bucket.

**Why release views before recycling storage?** `HexagonTensor.view()` increfs
the storage; `HexagonDeviceTensor` wrapping does NOT. The pool's baseline
refcount is 1 (the slot itself on the free-list). When a slot is acquired,
`HexagonTensor.__init__` increfs → baseline + 1. Every `.view()` of that
tensor is another `HexagonTensor` sharing the same storage (one more incref).
The pool's `recycle` checks `refcount == baseline` and refuses otherwise,
ensuring no live tensor or view escapes back to the free-list. No reliance on
Python GC — explicit `.release()` before every `recycle`.

**Why buffer_copy_h2d instead of copy_from_host for pooled inputs?** Pooled
slots are pre-reserved storage. `copy_from_host` does `buffer_alloc` + H2D;
`buffer_copy_h2d` writes INTO existing storage (no allocation). The soak arms
the two per-chain inputs (cfc_activation_envelope, residual_input) via
`pool.acquire` then fills them with `ctx.buffer_copy_h2d(storage, raw,
byte_offset)` — zero physical alloc on the hot path.

**Why fail loud on pool miss instead of falling back to buffer_alloc?** A
post-seal miss is a sizing bug (an unreserved role, or capacity exhausted),
not a legitimate slow path. Degrading to physical allocation would hide the
bug until the perf trial, where it materializes as unexplained latency spikes.
Failing loud surfaces it immediately in testing.

## Standing constraints honored

- 不上板 (**NO board run**) — entire F-A4 chain is board-free.
- 不 push (**NO push**) — commits remain local on branch `phase-f-device-tensor`.
- 不改 B 文件 (**NO Worker-B files**) — B's worktree `/home/kevin/helion-torch-gapb-verify`
  untouched.
- Linear append only — no amend, no rebase. Every commit is a plain `git commit`.
- CLAUDE.md: no `pip install`, no `git push`, no print() in kernels.
- TDD (RED → GREEN → REFACTOR) — F-A4.4 tests written first (RED),
  implementation followed (GREEN).

## Next

F-A4 is the last implementation milestone before board. If Worker-B returns a
definite finding on this F-A4 total delivery, pause and process it linearly
from this HANDOFF commit. Otherwise, F-A4 awaits B's board trial and perf
adjudication.

**Branch:** `phase-f-device-tensor` at `835ae585` (code) + this HANDOFF (docs).
**No push, no board, no B files.**

