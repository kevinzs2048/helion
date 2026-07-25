# Phase F-A6.1.1 HANDOFF — strict-fp32 LayerNorm (F-B7.1 finding fix, final, board-free)

**Worker-A** independent delivery. This HANDOFF **SUPERSEDES** the mixed
code+HANDOFF `PHASE_F_A6_1_HANDOFF.md` embedded in commit
`ec57806109aad7cb561118e54e6d92e5da2d6d20`. Where the two disagree on the
LayerNorm compute dtype or the ln_2/ln2_env/block_out goldens, **this document
governs.** Segment remains **identity + host reference ONLY**: NO native kernel,
NO dispatcher, NO device driver, NO pool, NO board, NO perf claim. **F-A6.2 is
PAUSED.**

## 0. Binding gates (B's frozen rulers)

- Parent single-value contract: F-B7 `470fc8c95b58afc63abbc05e428ae62791627224`
  (froze the **fp32** LayerNorm compute order).
- F-B7.2 append-only envelope judge: commit
  `6637d126ced58d95a688fd50485cf8d98db7b6de` (parent `470fc8c9…`); semantic
  correction SHA
  `8c6f75c8621ca957918a8a716eaab63aa3963e97f4d47104890882b55034a7cf`.
  This RELATIONAL judge (recompute frozen 516 requant on the candidate's OWN LN
  output) is the sole envelope pass gate; the old fixed envelope SHA is a
  fixture only and is NOT chased.
- JSON file SHA
  `288847003f30105426b10d1fe2be99545c761f6bd2634deab70cb8dc336d24d5` is
  **audit-only, NOT a pass gate.**

## 1. The F-B7.1 finding and the fix

F-B7.1 item-3: the `ec578061` production `resident_layernorm` computed fp64
statistics then cast to fp32 (it had inherited the F-A5 softmax fp64
faithfulness discipline). F-B7 froze the **fp32** compute order for LayerNorm;
the softmax fp64 oracle is a per-operator convention that does NOT extrapolate.
The finding is **VALID**.

Fix — the ONE production path, strict fp32 end-to-end
(`resident_layernorm_ref.py`):

```
xf/gf/bf = ascontiguousarray(..., float32); epsf = float32(eps)
mean = xf.mean(axis=-1, dtype=float32, keepdims=True)
centered = (xf - mean).astype(float32)
var  = mean((centered*centered).astype(float32), axis=-1, dtype=float32)  # biased ÷N
inv  = (float32(1.0)/sqrt((var+epsf).astype(float32))).astype(float32)
y    = ((centered*inv)*gf + bf).astype(float32)
```

No fp64 anywhere; explicit reduction dtype on every reduction; board-refusal
unchanged. `resident_ln_requant_u8` (527) and `ln_requant_envelope` are
UNCHANGED — the frozen 516 core already forces its input to fp32, so 527's
forward was already dtype-clean.

## 2. Identity — zero drift (unchanged from F-A6.1)

| kernel-id            | mode | forwards to | notes                                  |
|----------------------|------|-------------|----------------------------------------|
| `f_a6_layernorm_f32` | 528  | (own)       | shape-generic LN, ln_1 & ln_2 reuse    |
| `f_a6_ln_requant_u8` | 527  | 516 core    | own identity; ≠ 516, ≠ 526             |
| `f_a5_ctx_requant_u8`| 526  | 516 core    | UNCHANGED (attention ctx requant)      |
| `f_a4_requant_u8`    | 516  | (own)       | UNCHANGED (frozen requant core)        |
| (`f_a4_...` 518)     | 518  | —           | ABSENT (banned)                        |

512–526 drift = 0; 518 absent; wire ABI_VERSION=2, RESIDENT_ENTRY_ABI_VERSION=3
unchanged. `abi.py` / `helion_hexagon_abi.h` NOT touched by F-A6.1.1.

## 3. Affected goldens — old (fp64-chain) → new (strict-fp32)

Reproduced from A's OWN checkpoint `openai-community/gpt2` rev
`607a30d783dfa663caf39e06633721c8d4cfcd7e`, prompt `"The DSP runs the
projections."`, decode row APPEND_POS=6 (seq_len 7), eps = 1e-5. Content
sha256 = C-order bytes.

| golden    | old (`ec578061`, fp64-chain)                                       | new (F-A6.1.1, strict-fp32)                                        | changed |
|-----------|--------------------------------------------------------------------|--------------------------------------------------------------------|---------|
| x0        | `428e5a20…2bb21039`                                                | `428e5a205c715c08ccf8579d2b43ee471c9e45325304b6e78b98387c2bb21039` | no      |
| ln1_out   | `dc0eca45…3a48ba8d`                                                | `afac98b96874ee73387cb3e15d3da8c015e374593d7a1ddb40b0f209dc5509a8` | **yes** |
| ln1_env   | `564ae172…d9a5b5b2`                                                | `564ae172621ce6c2eeb01686248f8693f8df981c3d872bbe0ecdecd1d9a5b5b2` | no      |
| attn_out  | `e2de6318…c73064f6e`                                               | `e2de63181fe2bd4ec94e7d03f51167c040912d32a703d8f54e27125c73064f6e` | no      |
| ln2_out   | `6b8df277…150f6bab`                                                | `ccaaa5e0daf500dddced9893a280ef4764506c8db0dc6a562774379ea96415f6` | **yes** |
| ln2_env   | `5bd322b9…8175559f`                                                | `86a8f8ecb54e131da7645f416fe2f9507c4b4152e2a932b2c97b726182631528` | **yes** |
| block_out | `72bf52f0…9d0c4b33`                                                | `14dd915f826b8281d7031dc9f8afcac0a614a018fd74c58654a4f48a9e13affe` | **yes** |

**Self-consistency of the delta.** ln_1's tiny fp32-vs-fp64 difference (~1e-6)
rounds into the SAME u8 activation envelope, so `ln1_env` is byte-identical and
`attn_out` is UNCHANGED — still bit-exact equal to the standalone F-A5.4
attention golden `e2de6318…`. ln_2's difference flips at least one u8
quantization bucket, so `ln2_env` changes and `block_out` becomes the new
strict-fp32 golden `14dd915f…`. A emits these for B's F-B7.1 re-cross-check;
nothing is copied from B's freeze dir.

**Envelope verification is RELATIONAL (F-B7.2), not fixed-SHA.** Both 776-byte
envelopes were verified by recomputing the frozen 516 requant on the
candidate's OWN LN output and comparing byte-for-byte:
`ln1_env relational-match = True`, `ln2_env relational-match = True`. The new
`ln2_env` SHA above is the *reported* value; it is NOT a pass gate and was NOT
reached by any fixed correction term.

## 4. Tests (board-free, green)

- `test_qualcomm_hexagon_f_a6_1_abi.py` — 16 passed (identity/drift unchanged).
- `test_qualcomm_hexagon_f_a6_1_layernorm_ref.py` — 12 passed: 8 original
  (torch parity, biased≠unbiased, shape-generic reuse, gamma/beta affine,
  board-refusal, 527→516 byte-identical, 776B envelope, board-refusal) + 4 new
  `TestLayerNormStrictFp32Dtype`:
  - `test_matches_strict_fp32_reference_exactly` — SUT == independent strict-fp32
    reference (`assert_array_equal`).
  - `test_does_not_match_fp64_then_cast_on_wide_input` — on a wide-magnitude row
    the strict-fp32 and fp64-then-cast paths diverge in every lane; SUT is the
    strict-fp32 one (discriminating counterexample, guarded by asserting the two
    references themselves differ).
  - `test_intermediate_reductions_are_fp32` — mean/var/inv dtype == float32; SUT
    output == the fp32-intermediate reconstruction.
  - `test_still_within_torch_tolerance_after_strict_fp32` — torch parity
    atol=3e-5/rtol=1e-5.
- `test_qualcomm_hexagon_f_a6_1_full_block_ref.py` — 12 passed under strict fp32:
  frozen 21-invoke order + split; ln_1 HF parity; ln_2 exact-LN-of-chain-attn_out;
  528 reuse with different gamma/beta; both 776B envelopes byte-exact (relational);
  residual structure exact; chain determinism; complete golden-SHA table. No
  hardcoded fp64 SHA is pinned in this suite — all boundaries are relational /
  parity-at-tolerance, so it passes unchanged under strict fp32.

## 5. Regression delta

Full `test/ -k qualcomm`: **1872 passed, 19 failed, 10 skipped**. The 19
failures (`q4_partial_*`, `q8_partial_*`, `q8_epilogue`, `q4_epilogue_reuse`,
`phase_d_model` artifact-identity, `t1_transport` validator-source) are
build-identity / artifact-rebuild / manifest-hash audits with NO dependency on
`resident_layernorm` or F-A6. Verified by stashing the F-A6.1.1 diff and
re-running exactly those 19 node-ids against parent `ec578061`: **all 19 fail
identically** on the parent. **delta = 0** (same failure set; F-A6.1.1 changed
no legacy behavior).

## 6. Delivery (linear append, code-only + docs-only)

- **Commit 1 (code-only)** `2ce59fcb` — parent `ec57806109aad7cb561118e54e6d92e5da2d6d20`.
  Files: `helion/_compiler/qualcomm/device/resident_layernorm_ref.py`,
  `test/test_qualcomm_hexagon_f_a6_1_layernorm_ref.py`.
- **Commit 2 (docs-only)** — this file
  `helion/_compiler/qualcomm/PHASE_F_A6_1_1_HANDOFF.md`; supersedes the mixed
  `PHASE_F_A6_1_HANDOFF.md` in `ec578061`.

Environment: repo `/home/kevin/helion-torch`, `bash`, python 3.11.15
(`/home/kevin/miniconda3/envs/main/bin/python`), torch/transformers CPU.

## 7. Constraints honored

不上板 (no board), 不 push (no push), 不改 B 文件 (no B files), linear
append-only (no amend/rebase/merge). Code-only + docs-only split. **F-A6.2
PAUSED** — no native LayerNorm until B's F-B7.1 re-review earns SEGMENT_PASS on
the strict-fp32 path.
