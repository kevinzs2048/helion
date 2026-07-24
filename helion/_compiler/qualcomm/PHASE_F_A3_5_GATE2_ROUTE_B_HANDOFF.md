# Phase F-A3.5 Gate 2 route (b) HANDOFF — legacy mode-512 runtime identity restored to its pre-F-A3 `cf57b575` value via a compatibility identity projection

**From:** Worker-A (Helion compiler emitter/runtime track)
**Tech-Lead ruling accepted:** route **(b)** — PRESERVE the full pre-F-A3 legacy
runtime identity, do NOT rebaseline. The earlier "three-way tension" does not
hold; a compatibility identity projection satisfies all three requirements at
once. This is a linear append atop the Round-1 fix, board-free, not pushed.
**Code commit:** `ab6411a73e2ecbaf38f165f5135e179b5dc55835`
**Parent (Round-1 HANDOFF tip):** `a1f5a85d9daa73f74833e37e5e5dd37b6be5bd4d`
**HANDOFF commit:** `<this file>`
**Branch:** `phase-f-device-tensor` (linear append; no amend/rebase of any
committed SHA). Board-free. Not pushed. No Worker-B file touched.

---

## 1. What changed, and why route (b) is now exact (not just immune)

Round-1 (`5354f043`/`a1f5a85d`) scoped the legacy abi.h dependency to its BASE
region and delivered **immunity** — but the resulting cid (`33f885ea…` fused /
`b077414c…` partial) did **not** equal the pre-F-A3 `cf57b575` cid. The Tech
Lead ruled route (b): keep the full pre-F-A3 identity.

The remedy is a **legacy ABI compatibility projection**. The legacy fused
(mode 512) / partial (mode 256) `abi.h` dependency digest is now

```
sha256( current_base_region  +  frozen_cf57_resident_suffix )
```

- `current_base_region` = today's `helion_hexagon_abi.h` bytes **before** the
  resident marker `/* resident FD+offset entrypoint (F-A2.2) */` — the bytes a
  legacy TU actually compiles against (version / in-out counts / `HEX_OK` /
  `HEX_ERR_*`).
- `frozen_cf57_resident_suffix` = the marker-to-EOF resident-only region
  captured at the pre-F-A3 baseline `cf57b575`, committed as versioned identity
  material.

Because the base region is **byte-identical** at `cf57b575` and HEAD
(`410d49c0`, 1073 B), `current_base + frozen_suffix` reconstructs the pre-F-A3
whole `abi.h` **byte-for-byte** (`d2ab0aeb…`, 4977 B — verified `== cf57` True).
That restores the full legacy `deps_sha` **and** the final `cid`
(== `build_id` == `_builds[cid]` key == session-pool key) to their exact
pre-F-A3 values. Every other header is hashed whole (unchanged).

Confirmed board-free that all non-deps `JitBuildKey` fields (source, adapter,
launch_spec, toolchain, abi_version=2, mode=512/256, arch=v73) are byte-identical
pre-F-A3 vs HEAD, so restoring `deps_sha` restores `cid` deterministically.

## 2. Cross-3-commit FULL key comparison (board-free, real code path)

Canonical spec M=1, N=`CFC_N`, K=`CFC_K`, "slow"; v73 toolchain; identical
symbols. `cid == build_id == _builds[cid] key`; pool_key =
`dev0|/data/local/tmp/x|2|<cid>|slow|v73`.

| Key | pre-F-A3 `cf57b575` | post-F-A3 `7d5b9e79` (whole-file, drifted) | Round-1 `a1f5a85d` (base-scoped) | **route (b) `ab6411a7` (projection)** |
|---|---|---|---|---|
| FUSED `deps_sha256`   | `64c5f4a8…` | `96de6a51…` | `2e70be40…` | **`64c5f4a8…`** |
| FUSED `cid`           | `33897e46a1dc2ef1ab0823ed46f6c3ed` | `4955e207…` | `33f885ea…` | **`33897e46a1dc2ef1ab0823ed46f6c3ed`** |
| PARTIAL `deps_sha256` | `5b080e76…` | `ee667553…` | `cf5d8b1c…` | **`5b080e76…`** |
| PARTIAL `cid`         | `df07e63cbe2e3223eaec05e84fc3f385` | `b4db52a6…` | `b077414c…` | **`df07e63cbe2e3223eaec05e84fc3f385`** |

Route (b) FUSED/PARTIAL `deps_sha`, `cid`, `_builds` key and session-pool key
are **identical to their pre-F-A3 `cf57b575` values** — the full legacy runtime
identity is preserved, not rebaselined. (`7d5b9e79` FUSED cid `4955e207…` matches
B's recorded `fused_build_id_now_7d5b9e79` — the probe is faithful.)

## 3. Behaviour retained

- **Resident edit → no legacy drift.** Editing the current resident region of
  `abi.h` leaves the projection input (base + frozen suffix) unchanged, so
  fused/partial `deps_sha`/`cid`/pool-key are byte-identical (regression pins it).
- **Base edit → identity still moves.** Editing the base region changes the
  projection input, so a real ABI break is still caught (not a frozen constant).
- **Resident-Q8 independent identity.** `hexagon_cross.build_fingerprint(..,
  resident_only=True)` still folds the WHOLE current `abi.h` via
  `abi_header_sha256`, so resident-Q8 keeps an identity that includes the new
  evidence and changes under a resident edit.
- **Build/include correctness unchanged.** `cross_compile_skel(dependencies=[…])`
  still declares the whole `abi.h`.

## 4. Versioned compatibility material + structural guards

`helion/_compiler/qualcomm/legacy_identity/`:
- `abi_resident_suffix_cf57b575.bin` — the frozen suffix. Source commit
  `cf57b575`, **3904 bytes**, sha256
  **`69c57586edae5a58d389726b6a73cbba6ab9146d6f11c222cb53355d46e61e4c`**, starts
  with the resident marker at offset 0. **Identity material only — never
  compiled, never on the include path.**
- `__init__.py` — loads/validates the material (length + sha256 + marker, fails
  loud on corruption/swap) and provides `split_current_abi`.

Structural guards enforced in `device_jit._legacy_dep_digest`:
1. **Marker exactly once.** `split_current_abi` raises
   `LegacyIdentityMaterialError` if the marker is missing or duplicated.
2. **Current suffix is resident-only.** Every `#define` after the marker must be
   in the resident-only namespace (`HELION_RESIDENT*`, `RESIDENT*`,
   `HEX_ERR_RES_*`). A legacy identifier in the frozen region fails loud
   demanding it move into the base region — no silent drop of a new legacy dep.

Today: 51 suffix `#define`s, all resident-only; no legacy TU
(fused/partial kernel+adapter + `pack_format.h`/`q8_partial.h`/`f32_epilogue.h`)
consumes any suffix macro — the exclusion is semantically sound.

## 5. Files touched (delivery tree at code commit `ab6411a7`)

```
f509abf8427cbf9091e135638d00b01f676d7b0ce3991f382b0f26cdbdd5f1dc  helion/_compiler/qualcomm/device_jit.py
30f6387e02df71d433745f4a1c40c2593a78479f1249708b587cf58abd26d464  helion/_compiler/qualcomm/legacy_identity/__init__.py
69c57586edae5a58d389726b6a73cbba6ab9146d6f11c222cb53355d46e61e4c  helion/_compiler/qualcomm/legacy_identity/abi_resident_suffix_cf57b575.bin
15f00ad5183f1ff4dcddd6ad4ac66748cb2fda5f105467be28029edcaf191880  test/test_qualcomm_hexagon_f_a3_5_legacy_identity.py
```
Diffstat: 4 files, +355/−44. `device_jit.py` +64/−44 net (projection + guards
replacing the base-scoping helper). `git diff --check` clean. No frozen header,
native `.c`, ABI, manifest, canonical `15483e9e…`, B baseline, or B-owned file
touched.

## 6. Test ledger (board-free; conda env `main`, torch 2.12.0+cpu; SDK present)

```
f_a3_5_legacy_identity       12 passed  (2 EQUAL-to-cf57 [fused+partial full deps_sha/cid/pool-key],
                                         2 resident-immunity, base-edit-moves, resident-fingerprint,
                                         4 compat-material+guards [material intact, byte-exact recon,
                                         marker-exactly-once, suffix-resident-only], 2 frozen-anchor)
f_a3_5_dispatcher            14 passed  (two torch ops, 513/514 invoke, dispatch trace, Q8 golden bit-exact,
                                         fail-loud x5, no-drift x2)
f_a3_4_native_artifact_gate  <in bundle> passed
f_a3_3_driver                11 passed
phase_e_fused_device_runtime  4 passed
-----------------------------------------------------------------
TARGETED BUNDLE:            58 passed
FULL BOARD-FREE QUALCOMM F_A2/F_A3/RESIDENT/PHASE_E SWEEP: 384 passed, 3 warnings
  (warnings pre-existing: 1 experimental-backend notice; 2 intentional-overflow
   in test_swapped_order_diverges)
```

Gate 1 dispatcher (two torch ops + F-A3.5 dispatch trace + Q8 golden), native
artifacts, legacy `.text`, canonical `15483e9e…`, ABI v3/v2, and modes 1/2/513/514
all green with no drift.

## 7. Scope discipline

Not pushed. No board run. No Worker-B file touched (B's frozen worktree
`phase-f-verify` is independent). No amend/rebase of any committed SHA. Fix is
dependency-hashing scope only — every `.h`/`.c`/native artifact is byte-identical.
B baseline, canonical `15483e9e…`, and the build manifest are NOT modified to fit
any value; the projection restores the historical value on its own.

Awaiting B: clean-worktree Gate 1 re-run at a final commit + independent Gate 2
re-check confirming the full four key classes (fused/partial `deps_sha`,
`cid`/`build_id`, `_builds` key, session-pool key) equal the pre-F-A3 `cf57b575`
baseline exactly; resident-Q8 hash independent and includes evidence;
canonical/`.text`/mode 1/2 no drift.
