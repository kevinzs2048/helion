# Phase F-A3.5 Gate 2 Fix HANDOFF — legacy mode-512 runtime identity is immune to resident-side abi.h edits

**From:** Worker-A (Helion compiler emitter/runtime track)
**Adjudication accepted:** F-B3.5 Gate 2 ruled `STOP / legacy_mode512_runtime_identity_drift`.
Gate 1 (dispatcher path) had PASSED at `7d5b9e79`. This fix is a linear append
atop that tip, board-free, not pushed.
**Code commit:** `5354f0435491f9c199492dcee01cff317827f4ef`
**Parent (Gate 1 PASS tip):** `7d5b9e791d8bb5cf99886706fee72ccbe396d146`
**HANDOFF commit:** `<this file>`
**Branch:** `phase-f-device-tensor` (linear append; no amend/rebase of any
committed SHA). Board-free. Not pushed. No Worker-B file touched.

---

## 1. The finding, and the root cause (confirmed with numbers)

B's Gate 2 finding `legacy_mode512_runtime_identity_drift` proved that the
legacy mode-512 fused (`MODE_Q8_FUSED_PROJECTION_SLOW == 512`) and mode-256
partial (`MODE_Q8_PARTIAL_DEVICE`) **runtime cache/pool identity drifted**
whenever the F-A3 resident evidence widened `helion_hexagon_abi.h`, even though
neither legacy translation unit references any resident-region macro.

Root cause, in `device_jit.py`: both `_q8_fused_build_key` and
`_q8_partial_build_key` computed

```
deps_sha = sha( "abi.h:sha(WHOLE FILE) | pack_format.h:… | q8_partial.h:… [| f32_epilogue.h:…]" )
```

`deps_sha256` folds into `JitBuildKey.cache_id` (`sha256(...)[:32]`), which is:

- the `cid` returned by `_q8_fused_build_key` / `_q8_partial_build_key`;
- the `_builds[cid]` build-cache key;
- `b.build_id`, hence the `pool.acquire(..., b.build_id, ...)` session-pool key
  (`_pool_key` is a pure function of `b.build_id`).

Because the whole `abi.h` was hashed, F-A3.1 (`650d4d87`, resident ABI v3 +
modes 513/514) and F-A3.4 (`b31d19af`, `HELION_RESIDENT_EVIDENCE_*` 112→192 B)
moved the legacy cid on a header region the legacy TU never compiles against.

**B's endorsed remedy (verbatim):** "Scope the fused/partial build-id deps_sha
to only the headers/regions the legacy mode-512 TU actually depends on … the fix
is dependency-hashing scope, not kernel/ABI/native change." Acceptance bar is
**immunity** (`no_consumer_persists_recomputed_cid: true`), not restoration of
the historical literal.

---

## 2. The fix (dependency-hashing scope only)

`device_jit.py` gains two helpers and rewires the two legacy build-key methods:

- `_ABI_RESIDENT_MARKER = b"/* resident FD+offset entrypoint (F-A2.2) */"`
- `_legacy_dep_digest(path)` — for `helion_hexagon_abi.h`, hashes only the bytes
  **before** the marker (the base region: version / in-out counts / `HEX_OK` /
  `HEX_ERR_*`); every other header is hashed whole.
- `_legacy_deps_sha(deps)` — the joined-per-file digest used by both keys.

`_q8_fused_build_key` and `_q8_partial_build_key` now call `_legacy_deps_sha(deps)`
in place of the whole-file hash. **Nothing else changes:** every `.h`/`.c` is
byte-identical, the `cross_compile_skel(dependencies=[…])` list still declares
the whole `abi.h` (build/include correctness), and the resident skel
`build_fingerprint` in `hexagon_cross.py` still folds the whole `abi.h` +
resident sources — so resident-Q8 keeps an INDEPENDENT identity that includes
the new ABI/evidence content (req #3).

Why scoping to the base region is complete and correct: the base region is
byte-stable **`410d49c0` (1073 bytes)** at both the pre-F-A3 baseline
`cf57b575` and HEAD — i.e. the entire F-A3 `abi.h` delta lies in the resident
region. Excluding it therefore drops exactly the bytes no legacy TU depends on.

---

## 3. Before/after key comparison (board-free, real code path)

| key | before (whole-file, at `7d5b9e79`) | after (base-region-scoped) | pre-F-A3 baseline `cf57b575` |
|---|---|---|---|
| FUSED `deps_sha256`   | `96de6a51…` (drifted from `64c5f4a8…`) | `2e70be40…` | `2e70be40…` |
| PARTIAL `deps_sha256` | `ee667553…` (drifted from `5b080e76…`) | `cf5d8b1c…` | `cf5d8b1c…` |
| FUSED `cid`   | drifted (`4955e207…` per B finding) | `33f885ea…` (stable across resident edit) | — |
| PARTIAL `cid` | drifted (`e45a0dbc…` per B finding) | `b077414c…` (stable across resident edit) | — |

The scoped fused/partial `deps_sha` are **identical to their pre-F-A3 values**,
proving F-A3 resident evidence no longer moves them. The `cid`/pool-key are now
provably immune to resident-region edits (regression below), which is the stated
acceptance bar.

`abi.h` whole `848835c4` (HEAD) vs base region `410d49c0`; base region
`410d49c0` at `cf57b575` too → `BASE REGION STABLE PRE/POST F-A3: True`.

---

## 4. Board-free regression (new)

`test/test_qualcomm_hexagon_f_a3_5_legacy_identity.py` (6 tests) drives the REAL
`HelionDeviceJitRunner._q8_fused_build_key` / `_q8_partial_build_key` against
cloned device dirs whose `abi.h` is mutated in the resident vs base region.
It pins the acceptance bar WITHOUT any frozen cid literal (B does not ask to
restore the historical value):

- `test_fused_cid_stable_across_resident_edit` — resident-region edit leaves
  fused `deps_sha256`, `cache_id`, and derived pool key byte-identical.
- `test_partial_cid_stable_across_resident_edit` — same for partial.
- `test_base_region_edit_still_moves_the_legacy_identity` — a base-ABI edit MUST
  still move the identity (scope still covers the real dependency; not a constant).
- `test_resident_identity_still_includes_new_abi_content` — the resident skel
  fingerprint's `abi_header_sha256` DOES change under a resident edit
  (independent identity that includes new evidence).
- `test_canonical_fused_build_id_is_frozen_literal` — `pep.FUSED_BUILD_ID ==
  15483e9e…`, `FUSED_MODE == 512`.
- `test_mode_bindings_are_frozen` — resident ABI v3, ABI v2, modes
  513/514/1/2 unmoved.

---

## 5. Files touched (delivery tree at code commit `5354f043`)

Production:
```
11525462885ebfc3a06c7e5ae3bc8fa885697234045cada0793754ef2ffc5864  helion/_compiler/qualcomm/device_jit.py
```
Tests:
```
2adfa65f934cf60ca97ad743f2ddd1eb3c61738ef3424dc55fc7000636ecc70d  test/test_qualcomm_hexagon_f_a3_5_legacy_identity.py
```
Diffstat: `device_jit.py` +36/−6 (one file), plus 1 new test file.
`git diff --check` clean. No frozen header, native `.c`, ABI, or B-owned file
touched.

---

## 6. Test ledger (board-free; conda env `main`, torch 2.12.0+cpu; SDK present)

```
f_a3_5_legacy_identity        6 passed   (2 immunity, base-edit-moves, resident-independent, 2 frozen-anchor)
f_a3_5_dispatcher            14 passed   (two torch ops, 513/514 invoke, F-A3.5 dispatch trace, Q8 golden bit-exact, fail-loud x5, no-drift x2)
f_a3_3_driver                11 passed
phase_e_fused_device_runtime  4 passed
-----------------------------------------------------------------
targeted bundle:            35 passed
full board-free qualcomm f_a2/f_a3/resident/phase_e sweep: 344 passed, 10 skipped
```

The two custom torch ops, the F-A3.5 dispatch trace, and the Q8 golden are all
green (dispatcher suite). Legacy `.text`, canonical `15483e9e…`, ABI v3, and
modes 1/2 exhibit no drift.

---

## 7. Scope discipline

Not pushed. No board run. No Worker-B file touched (B's frozen worktree
`phase-f-verify` is independent). No amend/rebase of any committed SHA. Fix is
dependency-hashing scope only — every `.h`/`.c`/native artifact is byte-identical.

Awaiting B: clean-worktree Gate 1 re-run at A final commit + independent Gate 2
re-check (fused/partial cid, `_builds` key, session-pool key vs pre-F-A3 frozen
baseline; resident-Q8 hash independent and includes evidence; canonical/`.text`/
mode 1/2 no drift — not just `.text`/manifest literal).
