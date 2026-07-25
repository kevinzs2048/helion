# PHASE F-A6.2 — NATIVE LAYERNORM KERNELS 528/527 (docs-only HANDOFF)

Worker-A independent HANDOFF. Board-free native-kernel + wiring layer only.
No board, no push, no F-A6.3 runtime/full-block dispatcher, no pool, no perf.

## Commits (this segment)

| role | SHA (40-hex) |
|------|--------------|
| parent (F-A6.1.1 docs-only final HANDOFF) | `0fd24a4ec2bd1bfb8d8e109e7c774891102e4dd1` |
| code-only (this segment)                  | `3047389fdf37c453827a3adfa2fec03af86345be` |
| docs-only (this HANDOFF)                   | `<THIS COMMIT — filled by the docs-only commit that adds this file>` |

## Bound contracts (authoritative rulers)

| gate | contract SHA256 |
|------|-----------------|
| F-B7 contract            | `00ea31ef3849b294e064e9c87a36e588c01d3b327e52500db4bc44df266fbc8f` |
| F-B7.2 correction        | `8c6f75c8621ca957918a8a716eaab63aa3963e97f4d47104890882b55034a7cf` |
| F-B7.3 native contract   | `78d8f9433258c8c4b5696ad8bf0bc118bcbac525a886ecf7927f6f62cdbf8dc5` |

F-B7.3 freeze commit = `609aa0cf2e8dbf3b1f98438a4ee5cb59f928c5a0` (released A's F-A6.2 GREEN).

## What this segment lands

A native DSP resident LayerNorm layer, single-sourced from a renderer whose
output is byte-identical to the checked-in C, wired into the shared dispatcher,
the fingerprint, and the production cross source set.

* **mode 528 → `helion_resident_layernorm_f32`** — x/gamma/beta three reads,
  y one write; M/N from descriptor/params; **strict-fp32** mean, **biased**
  variance (÷N), `rsqrtf(var+eps)`, normalize, affine; `eps=1e-5`; ONE
  implementation serves ln_1 and ln_2 (gamma/beta are ordinary operands — no
  ln_1/ln_2 constant). Matches the strict-fp32 host oracle within F-B7 fp32
  tolerance (not bit-exact), never fp64-upcast.
* **mode 527 → `helion_resident_ln_requant_u8`** — carries its own symbol but
  FORWARDS ONLY to the frozen 516 core `helion_resident_requant_u8` (no requant
  arithmetic copied); 3072B fp32 in → 776B envelope out.

## Exact file manifest (code-only commit 3047389f)

New files:

| file | sha256 | bytes |
|------|--------|-------|
| `helion/_compiler/qualcomm/device/resident_layernorm_native.py`       | `18104a2f0da6e48fc0cca1c7d34307fa5b4fc6e9c87bdc4b9723a9d7d304744a` | 13017 |
| `helion/_compiler/qualcomm/device/helion_resident_layernorm_native.c` | `fa82cefaba4e68b795a2c8cd16f5247256ae319a8efe9fb46dd5edb590b71177` | 5781  |
| `test/test_qualcomm_hexagon_f_a6_2_layernorm_native.py`               | `07a890af5aa15057fff76f7dc90b11c95d391a54cbd662ca062910848742738f` | 29499 |

Modified files:

| file | sha256 (post-edit) | bytes |
|------|--------------------|-------|
| `helion/_compiler/qualcomm/device/helion_resident_kernels.c` | `880c63d51376038fa8f78120a502ef8f03af57908c1d6b3458064805006c3f13` | 11619 |
| `helion/_compiler/qualcomm/device/hexagon_cross.py`          | `e68846e009c35c3f3eceaa2eb19cc54455d2259d30edfbb84762bc68616b3c94` | 20183 |
| `test/test_qualcomm_hexagon_f_a2_6_mode_binding.py`          | `12b9519c7feb2156ae4734019090002b39404c286e1ea3f3040beb47c1d04eee` | 21142 |
| `test/test_qualcomm_hexagon_f_a3_4_multiinput_entry.py`      | `ca8b7802b142881081ad29a4da8585401730265fbfcf84d425e7e41427022d86` | 17923 |
| `test/test_qualcomm_hexagon_f_a3_4_native_artifact_gate.py`  | `a9bf376abb5cb65e19ff3aea6e08e2eaa2498f225a8d04ab83e7587a326e081e` | 20930 |
| `test/test_qualcomm_hexagon_f_a3_4_native_kernels.py`        | `1d83f2f022b23dd6d6ad8a1f352f8348f64e402aa110cb8151fcd9dc4420564c` | 16168 |
| `test/test_qualcomm_hexagon_f_a4_2_native_kernels.py`        | `51219e73acc0d3c6621c1d3ded654c02cd57472070b8422b7b11015c47559e5d` | 27867 |
| `test/test_qualcomm_hexagon_f_a5_2_attention_native.py`      | `67e6eb23147f0af10085b0963c77714fd95f0af2033bbb84f0f590cfefad2beb` | 39362 |

**Six harness patches (a2_6, a3_4_multiinput, a3_4_artifact_gate,
a3_4_native_kernels, a4_2, a5_2) affect ONLY the test build** — each adds
`helion_resident_layernorm_native.c` to its hand-listed native src set so the
shared dispatcher `.so` links (the dispatcher now references the two new
symbols; undefined-symbol at dlopen otherwise — the F-A6.2 blast-radius, same
class as F-A5.2). **The production source set remains governed solely by
`hexagon_cross.py` (`cross_compile_skel` + `build_fingerprint`).**

## Drift pin

`(device/helion_resident_layernorm_native.c) == render_resident_layernorm_native_c()`
**byte-for-byte** (verified). Regenerate:

```
python -c "from helion._compiler.qualcomm.device import resident_layernorm_native as r; print(r.render_resident_layernorm_native_c(), end='')" > helion/_compiler/qualcomm/device/helion_resident_layernorm_native.c
```

## Canonical cache/range ledger

`json.dumps(layernorm_cache_range_ledger(), sort_keys=True, separators=(",",":"))`
sha256 = **`6ab3ee2d893fd44b4de91e453c91770c6a87e45f04f3020473e74cb6fcbdb579`**

| mode | operand | storage_role | direction | offset | span | pre_action | post_action | storage_bytes |
|------|---------|--------------|-----------|--------|------|------------|-------------|---------------|
| 528 | x        | x           | read  | 0 | 3072 | invalidate | none  | 3072 |
| 528 | gamma    | gamma       | read  | 0 | 3072 | invalidate | none  | 3072 |
| 528 | beta     | beta        | read  | 0 | 3072 | invalidate | none  | 3072 |
| 528 | y        | ln_out      | write | 0 | 3072 | none       | flush | 3072 |
| 527 | ln_out   | ln_out      | read  | 0 | 3072 | invalidate | none  | 3072 |
| 527 | envelope | ln_envelope | write | 0 | 776  | none       | flush | 776  |

The generated C carries the ledger-derived spans (`HELION_LN_ROW_BYTES 3072`,
`HELION_LN_ENVELOPE_BYTES 776`, `_Static_assert(ENVELOPE == ROW_ELEMS + 8)`).

## DSP6 v73 resident ELF (SDK-gated, ran here — HEXAGON_SDK_ROOT present)

Built via `hx.cross_compile_skel(..., resident_only=True, omit_adapter_c=True)`.

* `assert_hexagon_elf` = **`QUALCOMM DSP6 Processor`**
* ELF bytes = 28040, sha256 =
  `8fc182385722b4a9b407cb711e1a8fffe18fec084b1df83486f628fa20598886`
  (build-path-dependent; not a frozen anchor — symbol table below is the
  contract)
* fingerprint `resident_layernorm_native_sha256` =
  `fa82cefaba4e68b795a2c8cd16f5247256ae319a8efe9fb46dd5edb590b71177`
  (== on-disk C sha256), `resident_only` = True

Symbol table (`nm`), all defined TEXT (`T`), none undefined:

| symbol | addr | kind |
|--------|------|------|
| `helion_resident_layernorm_f32`  | `000041a0` | T (528 native) |
| `helion_resident_ln_requant_u8`  | `00004400` | T (527, forwards to 516) |
| `helion_resident_requant_u8`     | `00003890` | T (frozen 516 core, resolved in-object) |
| `helion_resident_kernel_entry`   | `00002de0` | T (dispatcher) |

mode 518 defines no symbol; unknown/518 modes return `HEX_ERR_BAD_MODE`. Frozen
Q8/MLP/attention native source SHAs in the fingerprint unchanged (byte-identical
to on-disk).

## Verification / regression

**Bounded candidate/parent blast-radius diff (same-method).** The full `-k
qualcomm` suite could not reach a terminal state: two background runs were lost
to session teardown before completion (branch-3 of the workorder); the
persistent log of the second retained progress to ~19% (all green through
`test_qualcomm_hexagon_f_a2_5_resident_only`) but no summary line. Per workorder
I stopped re-launching the full suite and executed one bounded diff instead.

Bounded set (board-free, no HF/RPC):
`f_a6_2_layernorm_native`, the six compiling native harnesses
(`f_a3_4_multiinput_entry`, `f_a3_4_native_artifact_gate`, `f_a2_6_mode_binding`,
`f_a4_2_native_kernels`, `f_a3_4_native_kernels`, `f_a5_2_attention_native`),
`f_a6_1_abi`, `f_a5_1_abi`, `f_a5_1_1_contract`, `f_a3_5_legacy_identity`
(phase-D→F legacy artifact identity).

| tree | command scope | result | exit |
|------|---------------|--------|------|
| candidate (working tree = HEAD after code-only) | bounded set incl. F-A6.2 suite | **232 passed** in 34.85s | 0 |
| parent `0fd24a4e` (clean detached worktree)     | same set, minus non-existent F-A6.2 suite | **199 passed** in 25.82s | 0 |

Delta = **+33 = exactly the new F-A6.2 suite** (33 tests). The 10 shared suites
produce an identical 199-pass / **0-fail** set on both trees. **New failures on
the shared set = 0.** Key gates (F-A6.2 + six harnesses + attention-native +
ABI/identity + phase-D legacy identity + DSP6 ELF symbol/fingerprint/drift
gates) re-run green after the code-only commit.

Method note for B: this is a strict same-set candidate/parent diff, NOT a claim
of full-suite delta=0. B should independently re-run the bounded set on both
committed trees, verify the coverage set, the exact pass/fail node-id sets, and
the new-failure count (0) rather than accept this summary.

## 汇流 (join)

A native GREEN delivered (two immutable batons above). Next: B drives A's real
native C with frozen F-B7.3 material for numeric (528 strict-fp32 + 527→516) +
artifact (v73 DSP6 symbols/518-absent/fingerprint) + zero-drift +
candidate/parent regression verification. Only after B's `NATIVE_SEGMENT_PASS`
does the Tech Lead consider F-A6.3. Phase F not concluded.
