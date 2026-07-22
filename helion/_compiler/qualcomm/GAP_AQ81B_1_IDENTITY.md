A-Q8.1b.1 -- FAST DELIVERY IDENTITY CLOSEOUT (ancestry + SDK/ELF)
=================================================================
Worker-A (compiler emitter track). Closes the two identity items the Tech Lead
raised on A-Q8.1b. No board, no numerics status, no six fast manifests.

1. COMMIT ANCESTRY -- NO REPLAY NEEDED
---------------------------------------
`ddbde32b` (the effective SLOW handoff tip) IS an ancestor of `861f0966` (the
fast emitter commit). Linear chain:

```
ddbde32b  A-Q8.1a.1 (slow identity)      <- slow effective tip / ancestor
   |
4c6fcda3  A-Q8.1b Step 0 (audit)
   |
861f0966  A-Q8.1b (fast emitter)         <- fast emitter source
   |
<this>    A-Q8.1b.1 (identity closeout)  <- effective FAST tip
```

Because ddbde32b is an ancestor, the fast work sits on top of the delivered slow
line -- no non-destructive replay is required. Verified across ddbde32b..861f0966:
the six SLOW manifests (`test/qualcomm_aq81_manifests/`) are byte-unchanged, and
the SLOW build id is still `72575b673d1b6eb6888b62ef4152e108` (the only compiler
change was adding the HVX generator, which the slow path does not use).

Effective fast tip: this closeout commit. Fast buildable source
(`compiler_commit` for any future fast manifest): `861f0966`.

2. SDK CONCLUSION, CORRECTED
----------------------------
The earlier "both SDKs give the same build id" was necessary but not sufficient:
identical ids only prove the KEY does not distinguish them. Direct check of the
dependency CONTENT:

* the compiler binary is **byte-identical** across both SDK dirs --
  `hexagon-clang++` and `hexagon-clang` both SHA256
  `11aab2e99f71918e7782356462b519d9e6d62da6d789c4c04389fb9d46b33a0c` under
  6.5.0.0 AND 6.4.0.2 (both HEXAGON_Tools/19.0.07; clang and clang++ are the same
  driver binary). So the two SDKs ship the SAME toolchain; the equivalence is by
  content, not by an undistinguishing key.

**T4 environment frozen: Hexagon SDK `6.5.0.0`, QuIC LLVM Hexagon Clang
`19.0.07` (binary `11aab2e9...`).** Worker-B must not substitute 6.4.0.2.

The final ELF is **NOT byte-reproducible** -- it differs between two fresh builds
even under one SDK (compiler nondeterminism: embedded temp paths / ordering).
Recorded per build in `toolchain_identity.json`:

```
slow ELF sha256  6.5.0.0: 89ec827db15a...   6.4.0.2: a49f0ebb36df...   (differ)
fast ELF sha256  6.5.0.0: 582ee5909101...   6.4.0.2: ff0a2295bae1...   (differ)
```

This ELF non-identity is nondeterminism, NOT a dependency-content difference, so:

* the SLOW build id is NOT changed -- the direct dependencies (compiler binary,
  headers, flags, source, adapter, spec) are byte-identical across the two SDKs;
* **B must gate on `build_id` (reproducible), never on ELF sha (nondeterministic)**
  -- B's harness already does exactly this.

Known limitation flagged, not fixed (fixing would move the delivered slow id):
the build key folds in the toolchain VERSION string, not the compiler binary
sha256. For this T4 the binary is pinned and recorded (`11aab2e9`); a future
same-version-string-but-different-binary toolchain would not be caught by the key.

3. AUGMENTED FAST EVIDENCE
---------------------------
`test/qualcomm_aq81b_audit/fast_compiler_generated.json` now carries:
`silicon_numerics=not_tested`, `compiler_commit_fast=861f0966`,
`slow_compiler_commit=a08b0168`, `sdk_frozen_for_t4=6.5.0.0`,
`toolchain_version` + `compiler_binary_sha256=11aab2e9...`,
`target_symbol=_hexkl_q8_partial_helion_matmul_u8_i8`, the six
source/adapter/spec/... `hashes`, `fast_build_id=8c440af7...`,
`slow_build_id=72575b673d1b...` (+ `fast_ne_slow_build_id`),
`elf_sha256_this_build` (with the non-reproducibility note), and the full
disassembly instruction counts (`vrmpy 4, vmem 6, qf32/sfadd/sfmpy 0, call 0`).

4. STOP POINT
--------------
Identity closed out. NOT done: six fast manifests (deferred until Worker-B freezes
the disassembly judge), numerics status registration, any board run, any fast
numerical claim. If Worker-B's PATH_SLOW T4 surfaces a compiler defect, the slow
fix takes priority and the fast line pauses. Otherwise the fast manifests follow
once B's disassembly judge is frozen.
