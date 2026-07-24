# Phase F-A5.2 HANDOFF — attention+KV native DSP kernels (modes 520–526)

**Author:** Worker-A (compiler emitter / runtime track)
**Segment:** F-A5.2 — attention/KV native DSP kernel segment (board-free)
**Code commit:** `f25981ad06e71f408b6647f526a45ce44c4ec4ca`
**Parent (tip in):** `e8563e13d50b21da188378af9c6137d22d0a24a6`
**Freeze anchored:** F-B6.1 `72a8edb78dd0023310fbc1b64e7c62b6648a1229`
**Status:** code-only committed, NOT pushed. PAUSED — awaiting Tech-Lead release
before F-A5.3.

---

## 1. Scope (what this segment contains, and what it deliberately does not)

Delivered (board-free native-kernel layer only):

1. Native C kernels for modes 520–526 in a NEW translation unit
   `helion_resident_attention_native.c`.
2. A Python renderer `resident_attention_native.py` that emits that `.c`
   byte-for-byte (GENERATED-DO-NOT-EDIT), driven by the single structured
   `attention_cache_range_ledger()`.
3. Resident dispatcher routing: +7 externs +7 branches (520–526) in the shared
   `helion_resident_kernels.c`; dispatcher signature UNWIDENED.
4. Cross-build source set + fingerprint wiring in `hexagon_cross.py`.
5. Host-native/off-board numeric + artifact tests
   (`test_qualcomm_hexagon_f_a5_2_attention_native.py`, 37 tests).

Deliberately NOT in this segment (later work):

* No PyTorch custom op, no `__torch_dispatch__` handler.
* No full resident driver / chain wiring.
* No session-pool role.
* No real-board execution path.

## 2. Mode operator map (per F-B6.1 `mode_operator_map`, ten-invoke order)

Frozen ten-invoke order: `520 → 514 → 521 → 522 → 523 → 524 → 526 → 525 → 514 → 519`.

| mode | symbol | kind | reuses |
|------|--------|------|--------|
| 520 | `helion_resident_c_attn_q8_projection` | own identity, forward | frozen 513 Q8 core |
| 521 | `helion_resident_kv_append_read` | own native kernel | — |
| 522 | `helion_resident_qk_scaled` | own native kernel | — |
| 523 | `helion_resident_softmax_causal_f32` | own native kernel | — |
| 524 | `helion_resident_v_aggregate` | own native kernel | — |
| 525 | `helion_resident_attn_cproj_q8_projection` | own identity, forward | frozen 513 Q8 core |
| 526 | `helion_resident_ctx_requant_u8` | own identity, forward | frozen 516 requant core |
| 514 | `helion_resident_bias_add` (reused) | frozen | — |
| 519 | `helion_resident_residual_add_f32` (reused) | frozen | — |
| 518 | ABSENT (banned) | — | — |

520/525/526 carry their OWN symbol and OWN build-fingerprint node but the body
byte-exactly forwards to the frozen core, so numeric identity is inherited and
independently proven (byte-exact vs the frozen-core oracle in tests).

## 3. Per-mode cache-range ledger (single structured source, 20 records)

`attention_cache_range_ledger()` is THE source. Renderer, generated C
`#define`s + `_Static_assert`s, dispatcher spans, and every test derive from it
— no duplicated cache constants. Each record:
`{mode, operand, storage_role, direction, offset, span, pre_action,
post_action, storage_bytes}`.

```
mode=520 act_u8    cattn_activation      read  off=0      span=768    pre=invalidate post=none
mode=520 blob      cattn_weight_blob     read  off=0      span=0      pre=invalidate post=none
mode=520 qparam    cattn_qparam          read  off=0      span=8      pre=invalidate post=none
mode=520 pre_bias  cattn_projection_out  write off=0      span=0      pre=none       post=flush
mode=521 k_new     k_slab                write off=18432  span=3072   pre=none       post=flush   bytes=49152
mode=521 v_new     v_slab                write off=18432  span=3072   pre=none       post=flush   bytes=49152
mode=522 q_heads   query                 read  off=0      span=768    pre=invalidate post=none
mode=522 k_read    k_slab                read  off=0      span=21504  pre=invalidate post=none   bytes=49152
mode=522 scores    scores                write off=0      span=0      pre=none       post=flush
mode=523 scores    scores                read  off=0      span=0      pre=invalidate post=none
mode=523 probs     probs                 write off=0      span=0      pre=none       post=flush
mode=524 probs     probs                 read  off=0      span=0      pre=invalidate post=none
mode=524 v_read    v_slab                read  off=0      span=21504  pre=invalidate post=none   bytes=49152
mode=524 ctx       context               write off=0      span=0      pre=none       post=flush
mode=525 ctx_act_u8 cproj_activation     read  off=0      span=0      pre=invalidate post=none
mode=525 blob      cproj_weight_blob     read  off=0      span=0      pre=invalidate post=none
mode=525 qparam    cproj_qparam          read  off=0      span=8      pre=invalidate post=none
mode=525 pre_bias  cproj_projection_out  write off=0      span=0      pre=none       post=flush
mode=526 ctx       context               read  off=0      span=0      pre=invalidate post=none
mode=526 envelope  cproj_activation      write off=0      span=0      pre=none       post=flush
```

K and V are TWO independent storage records (`k_slab` / `v_slab`), each its own
49152-byte slab; 521 writes the append row @18432 span 3072 (flush) for each
separately (NOT merged); 522/524 read span = `logical_len 7 × row_bytes 3072
= 21504` (invalidate). Geometry is single-valued across the ledger and checked
by `_kv_geometry_from_ledger()`.

## 4. Change set (10 files, code-only)

New:
* `helion/_compiler/qualcomm/device/resident_attention_native.py` — renderer +
  ledger (blob `c14d4e982ba4413dc2cb097a7d3824c8e507fc79`)
* `helion/_compiler/qualcomm/device/helion_resident_attention_native.c` —
  generated (blob `3381ecc2a2ab9fa20cae8368ca5ed3fe78b3dad4`, 239 lines)
* `test/test_qualcomm_hexagon_f_a5_2_attention_native.py` — 37 tests

Modified:
* `helion/_compiler/qualcomm/device/helion_resident_kernels.c` — +7 externs
  +7 branches (blob `3e582b3b721379baf15769544a2788e3fd338961`)
* `helion/_compiler/qualcomm/device/hexagon_cross.py` —
  `resident_attention_native_sha256` in `build_fingerprint` + attention TU in
  `cross_compile_skel` sources (blob `32b047d41210c9460d0be59f4593bc53064c228e`)
* 5 pre-existing native-dispatcher harnesses link the attention TU alongside
  q8/mlp native (see §6): `f_a2_6_mode_binding`, `f_a3_4_multiinput_entry`,
  `f_a3_4_native_artifact_gate`, `f_a3_4_native_kernels`, `f_a4_2_native_kernels`.

## 5. Real SDK DSP6 cross artifact

* Toolchain: HEXAGON_SDK 6.5.0.0; resident-only skel build.
* ELF machine: **QUALCOMM DSP6 Processor** (`assert_hexagon_elf` PASS).
* `.so` SHA256 (one build): `7045bed7bc7d729ceb71574eaa9632d8aff60f2b004cbc114e574760929560d5`
  (artifact bytes are timestamp-free per the module's stale-guard model; the
  authoritative identity is the fingerprint, below).
* `resident_attention_native_sha256`:
  `dcaf931cc5a38df3e4da541e1c1c534de1ce499c9c1c5d1e4cf73f35fb8556f8`
* build_id (this build): `8c5996d4fc86917a`
* Symbol table — all 7 attention kernels present as **GLOBAL FUNC**:
  `helion_resident_c_attn_q8_projection`, `helion_resident_kv_append_read`,
  `helion_resident_qk_scaled`, `helion_resident_softmax_causal_f32`,
  `helion_resident_v_aggregate`, `helion_resident_attn_cproj_q8_projection`,
  `helion_resident_ctx_requant_u8`.
* Call graph: 520/525 → `helion_resident_q8_projection`; 526 →
  `helion_resident_requant_u8` (frozen cores, same object).

## 6. Regression delta vs `e8563e13` = **0**

| run | failed | passed | note |
|-----|--------|--------|------|
| baseline `e8563e13` (changes stashed) | 19 | 1760 | pre-existing build-identity/manifest set |
| F-A5.2 tip `f25981ad` | 19 | 1797 | same 19 (byte-identical set); +37 attention |

`comm` diff of the two FAILED sets: NEW = ∅, newly-fixed = ∅ → **delta 0**.

**Root-cause note (systematic-debugging, localized before commit).** The first
changed-tree run showed 69 failed. Investigation (stash baseline → exact
`comm` diff → single-test error capture) found all 50 extra failures were
`OSError: undefined symbol: helion_resident_c_attn_q8_projection` at `dlopen`
in 5 pre-existing native-dispatcher harnesses. Cause: those harnesses compile a
host `.so` from a hand-listed source set; the shared dispatcher now references
520–526 symbols, but the harnesses did not link the new attention TU. This is
the identical F-A4.2 precedent (each already links `q8_native` + `mlp_native`).
Fix = append `helion_resident_attention_native.c` to each `srcs` list (already
carry `-lm`, which covers the softmax `exp`). NOT a fingerprint change: the new
`build_fingerprint` key only reaches builds via `cross_compile_skel`, never the
q4/q8 `build_descriptor` manifest path — confirmed the 19 build-identity
failures are byte-identical before and after.

## 7. Verification gates (all PASS)

* Renderer output == checked-in `.c`: BYTE_IDENTICAL.
* Frozen drift: `q8_native.c` / `mlp_native.c` / `helion_hexagon_abi.h` /
  `abi.py` unmodified (git diff empty). 512–519 / ABI v3 / K3 zero drift.
* Numeric: 520/525/526/521 byte-exact vs frozen-core/oracle; 522/523/524 within
  frozen `2e-3 + 2e-3·|golden|` envelope (double locals, fp32 boundary cast).
* 521 append_pos ≥ capacity → frozen OOB error; K/V independent slabs; in-place
  row write @18432.
* SDK-gated DSP6 ELF/symbol/fingerprint tests actually RAN (6 passed, 0 skipped).
* New suite: 37/37. Combined 5 dispatcher harnesses + attention suite: 133/133.

## 8. Follow-ups / open items for B and Tech-Lead

* This is the native-kernel layer only. Torch op + handler + resident driver +
  pool role + real-board path are subsequent segments (F-A5.3+), held pending
  Tech-Lead release.
* `transfer_ledger` in the F-A5.1.1 host contract remains `deferred_to_f_a5_2`
  as a lifecycle concept; the cache-range ledger here is the native-kernel
  companion (pre/post cache actions per operand), not the host transfer ledger.
* Board bring-up (symbol resolution on silicon, cache-maintenance correctness of
  the 521/522/524 slab ranges) is B's to trial once A ships the driver segment.

**PAUSED after this commit. Do NOT enter F-A5.3 without explicit Tech-Lead
release.**
