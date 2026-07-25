# Phase F-A6.1 HANDOFF — full-block LayerNorm identity + host reference (code-only, board-free)

**Worker-A** independent delivery. F-B7 single-value contract accepted at frozen commit
`470fc8c95b58afc63abbc05e428ae62791627224`. This segment is **identity + host reference ONLY**:
NO native kernel, NO dispatcher, NO device driver, NO pool, NO board, NO perf claim
(all held for F-A6.2+). **F-A6.2 is PAUSED after this commit.**

Nothing here is copied from Worker-B's freeze dir (it is not in A's tree). Every golden below is
reproduced from A's OWN checkpoint; A emits them for B's F-B7.1 independent cross-check.

## 1. Scope delivered

1. **ABI / identity** (`abi.py` + regenerated `helion_hexagon_abi.h`):
   - mode **528** `f_a6_layernorm_f32` — shape-generic fp32 LayerNorm, reused for ln_1 AND ln_2.
   - mode **527** `f_a6_ln_requant_u8` — LN out fp32[1,768] → u8 envelope; **forwards to the frozen
     516 numeric core** (`resident_requant_u8`), carrying its OWN build identity (NOT 516, NOT 526).
   - 526 keeps its attention-ctx identity (`f_a5_ctx_requant_u8`) unchanged.
   - 518 stays ABSENT; modes 512–526 zero drift; wire ABI_VERSION=2, RESIDENT_ENTRY_ABI_VERSION=3
     unchanged.
2. **Host reference** (`resident_layernorm_ref.py`): last dim=768; fp32 mean; **biased** variance
   (÷N); `rsqrt(var+1e-5)`; `(x-mean)*rsqrt*gamma+beta`; gamma/beta as ordinary [N] operands.
   Computed fp64 then cast fp32 (softmax-faithfulness discipline). Board-refusal on every oracle.
3. **Independent material/golden reproduction** — ONE HF forward from A's own checkpoint
   `openai-community/gpt2` rev `607a30d783dfa663caf39e06633721c8d4cfcd7e`, prompt
   `"The DSP runs the projections."`, decode row APPEND_POS=6 (seq_len 7), eps from
   `cfg.layer_norm_epsilon` asserted == 1e-5.
4. **Full-block host reference** (`resident_full_block_ref.py`) in the frozen **21-invoke order**:
   `528 → 527 → [520 514 521 522 523 524 526 525 514 519] → 528 → 527 → [513 514 515 516 517 514 519]`.
   attention output is BOTH the ln_2 input AND the MLP residual addend
   (`x1 = x0 + attn`, `x2 = x1 + mlp`).

## 2. Identity table

| kernel-id            | mode | forwards to | notes                                  |
|----------------------|------|-------------|----------------------------------------|
| `f_a6_layernorm_f32` | 528  | (own)       | shape-generic LN, ln_1 & ln_2 reuse    |
| `f_a6_ln_requant_u8` | 527  | 516 core    | own identity; ≠ 516, ≠ 526             |
| `f_a5_ctx_requant_u8`| 526  | 516 core    | UNCHANGED (attention ctx requant)      |
| `f_a4_requant_u8`    | 516  | (own)       | UNCHANGED (frozen requant core)        |
| (`f_a4_...` 518)     | 518  | —           | ABSENT (banned)                        |

`resident_mode_for("f_a6_layernorm_f32") == 528`, `... ("f_a6_ln_requant_u8") == 527`. 512–526 drift = 0.

## 3. Numeric results

- ln_1 fp32 output vs real HF block ln_1: within F-B7 tolerance atol=3e-5, rtol=1e-5 (PASS).
- ln_2 (mode 528) = **byte-exact** LayerNorm of the chain's own attn_out (`assert_array_equal`).
  It is NOT asserted against HF fp32 x1: attn_out is a quantized-path result (527→516 activation
  envelope + Q8 projections), so it and every downstream boundary legitimately differ from a
  pure-fp32 HF forward. LN faithfulness is proven on its ACTUAL input; the quantized-chain golden
  is A-owned.
- Both 776-byte LN→consumer envelopes: **byte-exact** recomputation from the 516 core
  (u8[1,768] ++ azp int32 U8-domain ++ ascale fp32).
- Residual structure verified EXACTLY (`assert_array_equal`): `attn_out == x0 + attn_pre_res` (519 #1),
  ln_2 consumes attn_out, `block_out == attn_out + mlp_pre_res` (519 #2). Full 21-invoke chain
  deterministic (re-drive reproduces sha256 identically).

## 4. Golden SHA table (A-owned; content sha256 = C-order bytes)

Invoke order: `[528,527,520,514,521,522,523,524,526,525,514,519,528,527,513,514,515,516,517,514,519]`

Material:
```
x0        428e5a205c715c08ccf8579d2b43ee471c9e45325304b6e78b98387c2bb21039
ln1_gamma 87c92a5f0409ab2a8f2b92a9ebbb62ab9215590402d38929402c84357d53e4ae
ln1_beta  5a4a949fb3e7a463e3f1aca6f5285979f5fd330d9432ef9f272adb8d55bfbb2d
ln2_gamma b9e28ffbdfcac5b56ba9a9e8ccd9fe0efcc603f4f0d00685615e1c9cc9994960
ln2_beta  52af0f6c03edf6298c4819da6d63b831cae48de804a0a23b19aca674efadf3b2
ln1_env   564ae172621ce6c2eeb01686248f8693f8df981c3d872bbe0ecdecd1d9a5b5b2  (776B)
ln2_env   5bd322b928fc19c335cf186a0416899b2661e620d91747df7ad1ef6d8175559f  (776B)
```

Boundaries:
```
ln1_out            dc0eca451fd9cb5870e573ece71b6d4b6174555cbe3ec13e46e3bf8f3a48ba8d
ln1_act_u8         7f601d4c5ca04291231005f13be8946e984ce744cf56d7fc563476a6fad80717
cattn_pre_bias     b29c0c0f19c300ad3f464f12fb0c52217a3d405a785ecb9dfc12deccee0af601
qkv                21b998edba63d3328610f6225eae594e41b3a65285d6edfe4f15ef89a0d4ccba
kv_k_read          c0b158b55002edac84bc69d836dfe078885d49febef49deb5884ba175f31f265
kv_v_read          f489377b19549558e5c198f2f796695a7b59e33b7a0c0a4fce41b8c75eaec831
scores             438f89cd5ac53b1b938c50401434445e40c71af0bc4c60e81c147f131e401ae5
probs              46923aee5ca8dd4daa124a3dc92c889f33d7a683a222b3500e94c841dcf92e4d
ctx                898ff345a53989ebcd180067401f5b246ce62aabefdd3ed91259093e308df701
ctx_act_u8         62518ff24f2db5576d76f5b64dbe5050a9111411529a180850be88b066c509b0
cproj_pre_bias     f4c77516d340bc3fc21cbff69f8804a83dd49c314f5f8b085057c17469aa1c11
attn_pre_res       4d1aeebefbcc5a16a60d70555d1a639d79d1c0373428e05fa03903a8e4f6ed91  (519 #1 addend)
attn_out           e2de63181fe2bd4ec94e7d03f51167c040912d32a703d8f54e27125c73064f6e  (= ln_2 in = MLP residual)
ln2_out            6b8df277cacb4dd3f8aa8ccb88f0e5dce953dae384648a9bfc01b3d9150f6bab
ln2_act_u8         b08942e4b06d3c7859586efdbc38ca457c60e643db75efb9636a036b63f74066
cfc_pre_bias       77085e5bfba29b2a3abc6301b5bb2557464a80ea2612cc0aa78bb6e082546817
cfc_final          92da1fe0126db91ff91f24e7ec6ad1151e66f0c5fe5349de351ac7b39ca28d41
gelu_out           803c698165a009f83412736e1096a388b29bce9e2acbcd417234a12a55b896c3
mlp_act_u8         771a9264b9df62f5ced8eb3362fa10cff858647f1b355b31a0b9ae04c17fa0eb
mlp_cproj_pre_bias 038a6ee4753e64df1e0a35ca6cfa95eb200bf1943553be583a38340963fe7613
mlp_cproj_final    085b0035ae3ab454d1ce3a1bebf2329116a6939b25a249f46298c33039502c0b  (519 #2 addend)
block_out          72bf52f0c74c123693a8ecee65d4af3d34cf9cc7475b7cdcf1212a4e9d0c4b33  (A's final golden)
```

Note: `attn_out == e2de6318…` is bit-exact identical to the standalone F-A5.4 attention golden —
even though the full-block activation envelope now originates from the 527→516 LN requant, the
attention subgraph reproduces identically because in-block it is fed by ln_1(x0). `block_out`
(`72bf52f0…`) is A's new full-block golden; B recomputes it independently in F-B7.1.

## 5. Tests (all board-free, all green)

- `test/test_qualcomm_hexagon_f_a6_1_abi.py` — 16 tests: 527/528 1:1 binding, 527≠526, 527≠516,
  three distinct requant modes, 512–526 zero-drift, 518 absent, ABI v3, header drift pin,
  every 21-invoke-order mode bound.
- `test/test_qualcomm_hexagon_f_a6_1_layernorm_ref.py` — 8 tests: torch parity within F-B7 tol,
  biased≠unbiased discriminable counterexample, shape-generic reuse w/ different gamma/beta,
  gamma/beta affine, board-refusal; 527 byte-identical to 516, 776B byte-exact envelope, board-refusal.
- `test/test_qualcomm_hexagon_f_a6_1_full_block_ref.py` — 12 tests: frozen 21-invoke order + split,
  ln_1 HF parity, ln_2 exact-LN-of-chain-attn-out, 528 reuse w/ different gamma/beta, both 776B
  envelopes byte-exact, residual structure exact (x0+attn / attn_out consumed / attn_out+mlp),
  chain determinism, complete golden-SHA table.

Total F-A6.1: **36 tests green**.

## 6. Regression delta

Board-free neighbor gate re-run post-change:
- ABI/mode-binding drift (F-A2.6 + F-A5.1 + F-A6.1 ABI): 60 passed.
- F-A5.1.1 / F-A5.2 / F-A5.3 / F-A5.4 / F-A2: 110 passed.
- **delta = 0** (no legacy behavior changed; 527/528 additions isolated in the resident region).

## 7. Constraints honored

不上板 (no board), 不 push (no push), 不改 B 文件 (no B files), linear append-only (no amend/rebase/merge),
code-only. **F-A6.2 PAUSED.** Awaiting B's F-B7.1 SEGMENT_PASS before native LayerNorm.
