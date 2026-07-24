# Phase F-A4.1 HANDOFF — MLP thin-slice ABI/mode/kernel-id + board-free numeric reference

**Worker-A → Tech Lead / Worker-B**
**Segment:** F-A4.1 (first linear segment of the F-A4 full GPT-2 layer-0 MLP thin-slice)
**Base:** frozen `b7d57ce1`; F-B5.2 single-value contract `d80b137d` (Worker-B worktree)
**Scope of THIS segment:** binding + board-free numeric reference ONLY. Native
kernels (F-A4.2), dispatcher/driver (F-A4.3), pool/lifecycle (F-A4.4) follow.
**Board:** NOT run. **Push:** NOT done. **B files:** NOT touched.

## 1. What this segment delivers

The four NEW resident modes for the seven-kernel chain
`513 → 514 → 515 → 516 → 517 → 514(reuse) → 519`, plus a board-free host oracle
that reproduces ALL of B's frozen F-B5.2 goldens from the A-owned checkpoint.

| mode | kernel-id | kernel |
|------|-----------|--------|
| 515  | `f_a4_gelu_new_f32`             | GELU-new tanh approx, fp32 elementwise |
| 516  | `f_a4_requant_u8`              | fp32[1,N] → u8 + (azp i32, ascale f32) asymmetric |
| 517  | `f_a4_cproj_q8_projection_m1`  | c_proj resident Q8 projection, K=3072/N=768/D=12 |
| 519  | `f_a4_residual_add_f32`        | residual add, fp32 tensor-tensor |

- **514 is REUSED** (shape-generic) for the c_proj bias-add at N=768 — no new bias id.
- **517 carries its OWN identity** — reuses the Q8 packed-blob framework/numeric
  core but NOT the 513 c_fc identity.
- **518 is DELETED** by F-B5.2 — never bound, never rendered.

## 2. Files changed (code-only, NOT pushed)

- `helion/_compiler/qualcomm/device/abi.py` — 4 one-line entries in
  `RESIDENT_KERNEL_MODES` (auto-fans-out to VALID_MODES / resident_mode_for /
  rendered defines). 1:1 table preserved; 1/2/513/514 untouched.
- `helion/_compiler/qualcomm/device/helion_hexagon_abi.h` — REGENERATED from
  abi.py (not hand-edited); 4 new `HELION_RESIDENT_MODE_F_A4_*` defines; 518 absent.
- `helion/_compiler/qualcomm/device/resident_mlp_ref.py` — board-free host oracle
  for the 4 new kernels + `generate_cproj_material_and_goldens()` (checkpoint-driven
  13-SHA reproduction, `verify_against_b_freeze=True`).
- `test/test_qualcomm_hexagon_f_a4_1_abi.py` — 15 tests: mode bindings, 1:1,
  518-never-bound, 514-reuse, 517≠513, header render + drift pin.
- `test/test_qualcomm_hexagon_f_a4_1_numeric_ref.py` — 10 fast tests: GELU joint
  predicate, requant asymmetric/s8-domain, c_proj delegates bit-exact to 513
  core, residual fp32, all four oracles fail-loud under board_path_guard.
- `test/test_qualcomm_hexagon_f_a4_1_goldens.py` — slow gate: full-checkpoint
  13-SHA reproduction (skips if torchao/transformers/checkpoint absent).

## 3. Numeric contracts closed

### 3.1 GELU-new (mode 515)

Formula (F-B5.2 frozen): `0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))`,
computed fp64 then cast fp32 (reference precision).

Frozen joint predicate: `max_abs_err ≤ 2e-3 AND max_rel_err ≤ 2e-3 AND max_ulp ≤ 4`
vs the fp64 golden. Board-free oracle passes; fast test pins it.

### 3.2 Requant (mode 516)

Torchao asymmetric per-token int8[-128,127], u8 carry `q_u8 = q_s8 + 128`.

Formula:
```
scale = (max(x) - min(x)) / 255
zp_s8 = round(-128 - min(x)/scale)
q_s8 = clamp(round(x/scale) + zp_s8, -128, 127)
q_u8 = q_s8 + 128
```

Returns `(q_u8, azp_s8, ascale)`. The **azp return is S8-domain** (frozen -116
for the gelu_out[1,3072] boundary), and the **qparam record fed to a Q8
projection carries the U8-domain zp** (`azp_s8 + 128 = 12`), matching the
u8-activation convention the frozen c_fc fixture established. This aligns with
the canonical F-A3 pack convention (fixture generate.py:111 packs u8 zp).

Frozen qparams (F-B5.2, gelu_out→cproj_act_u8):
- `azp_s8 = -116`
- `ascale = 0.01462831161916256`

### 3.3 c_proj Q8 projection (mode 517)

Reuses the frozen 513 numeric core (D ascending, int64 partial + zp correction,
separate fp32 mul/add, ascale once) at K=3072/N=768/D=12. Packed blob layout
HELION_Q8X4X2_KBLOCK_V1 with K_BLOCK=256. Board-free oracle delegates bit-exact
to `resident_q8_projection`; fast test confirms delegation is identity.

**Carries its OWN kernel-id/mode/build identity** (NOT mode 513). The numeric
contract is the same; the identity-chain link is distinct.

### 3.4 Residual-add (mode 519)

`out[m,n] = x[m,n] + proj[m,n]`, op-by-op fp32 tensor-tensor. No scalar/CPU path.

Board-free oracle is a one-line `(x_f32 + proj_f32).astype(np.float32)`.

## 4. Board-free 13-SHA reproduction (vs B F-B5.2 freeze `d80b137d`)

Reproduced from the A-owned cached checkpoint (openai-community/gpt2 rev
607a30d7) + torchao 0.17, NO Worker-B branch dependency. `c_fc` material consumes
the frozen A-owned F-A3 fixture (`test/qualcomm_f_a3_fixtures/`); c_proj weight/bias
are quantized fresh (same recipe) and SHA-verified. **ALL 13 MATCH BIT-EXACT.**

Seven boundary goldens:

| boundary | content SHA256 |
|----------|----------------|
| cfc_pre_bias  | `fa00950724fb110b0701f2ad7aa1ece51ef2c464abef1d2f0b21c015e26353fe` |
| cfc_final     | `6c26bf5a9db3bfcdf380d4aec901242301acc86f287779135db1164765cfc00c` |
| gelu_out      | `9672196e2d8087e88808c657c5d3261dba90611727184e82fa8fe91cdb7d7957` |
| cproj_act_u8  | `4794824e30d3e15a08e560bcab1021ec891268164326401db9eec83fefa01de3` |
| cproj_pre_bias| `88c36ac1ef56a30ae2073d683bde20f09c80c98d1b1d7c0e5ab13c0899c3d6d3` |
| cproj_final   | `7593b77626da616dc5a555d57105c23ec4bae4a2da83dfdcae3a733a1d7bdff4` |
| residual_out  | `fed2f5f4e98ed215f7edf221048434612e0e2c514212cf421f18d2d670575ecc` |

Plus 4 c_proj material SHAs (blob/bias/wscale/w_logical) + 2 logical inputs
(x_ln2_out/residual_in) + requant qparams (azp_s8=-116, ascale=0.01462831161916256).

Content SHA = `sha256(np.ascontiguousarray(arr).tobytes(order="C"))` (NOT .npy bytes).

## 5. Test results

- `test_qualcomm_hexagon_f_a4_1_abi.py`: 15 passed
- `test_qualcomm_hexagon_f_a4_1_numeric_ref.py`: 10 passed
- `test_qualcomm_hexagon_f_a4_1_goldens.py`: full-checkpoint 13-SHA gate PASS
- Full board-free F-A suite (f_a1/f_a2/f_a3/f_a4, excl. slow golden):
  **385 passed, 10 skipped, 0 failed** — zero F-A3 / legacy-512 drift.

## 6. Root-cause note (systematic debugging)

Initial `cproj_pre_bias` diverged (`61c61cac…` vs golden `88c36ac1…`) while all
three projection inputs were bit-exact. Root cause: the c_proj qparam record was
packed with the S8-domain azp (-116) instead of the U8-domain zp (+128 → 12) the
u8-activation projection core expects. Empirically confirmed: u8-domain (12) →
`88c36ac1…` (golden ✓); s8-domain (-116) → `61c61cac…` (mismatch). Fix aligns
with the canonical F-A3 fixture convention. No other boundary was affected.

## 7. Next (F-A4.2)

Native C kernels 515/516/517/519 via `resident_q8_native.py` renderer →
regenerate `helion_resident_q8_native.c`; pick HEX_KSTAT_* codes in the 250-259
band; keep the drift pin green. 517 may reuse the `helion_resident_q8_projection`
symbol (same fused-projection shape, runtime M/N/K). NOT started in this segment.

