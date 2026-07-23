# Phase F-A3 HANDOFF — real GPT-2 layer-0 `mlp.c_fc` Q8 residency chain (Worker-A → Worker-B)

Board-free freeze of the full F-A3 delivery. This closes the resident **two-kernel
Q8 projection → bias-add chain** for the real GPT-2 layer-0 `mlp.c_fc`
(M=1, K=768, N=3072): K1 (mode 513) runs the resident Q8 fused projection and
leaves the fp32 pre-bias **resident**; K2 (mode 514) reads that same resident
buffer plus the resident bias **by reference** and writes the final — zero
intermediate host bytes, no weight/bias reload in-window. The chain is driven by
an explicit host orchestrator (`resident_q8_driver.py`) because `__torch_dispatch__`
routes aten ops to scalar-broadcast kernels and does not decompose into the custom
Q8 kernels.

Phase F is **not** complete: no silicon bit-exact, no real on-board residency, no
live transport ledger. This is the board-free numeric + residency-contract freeze
only, cross-verified against B's frozen F-B3 judge. A stays off the board and does
not push.

## Scope (exactly what changed, and what did not)

Changed (additive across the F-A3 chain): the shared kernel-id→mode table in
`abi.py` gains `f_a3_q8_projection_m1 → 513` and `f_a3_bias_add_f32 → 514`;
`RESIDENT_ENTRY_ABI_VERSION` bumps 2 → 3; the rendered header gains the two new
mode defines; a resident-Q8 numeric source of truth (`resident_q8_ref.py`); the
host residency driver (`resident_q8_driver.py`); the committed real-material
fixture (blob/bias/envelope + `generate.py` + `manifest.json`); the F-A3.1/2/3
test files; this HANDOFF. **Not** changed: legacy mode-512 error band, the F-A1
resident modes (1, 2), the build identity `15483e9e…`, any Phase-D or Phase-E
file, `pack_format.py`, `weight_pack.py`, `hexagon_cross.py`,
`helion_resident_kernels.c`, the resident descriptor byte layout
(`RESIDENT_OPERAND_DESC_BYTES`), `run_resident`, or the runner control-protocol.
No existing wire field changes meaning.

## Commit chain (full 40-hex, linear; no amend/rebase)

| step | SHA | responsibility |
|------|-----|----------------|
| parent | `cf57b575065848a8e01647012bae5ac31a95b239` | F-A2.6 HANDOFF freeze (prior HEAD) |
| F-A3.1 | `650d4d87970cd826d10a1830fc3f5869a53f672f` | resident ABI v3 + mode 513/514 binding (abi.py + header + tests) |
| F-A3.2 | `cc21f9a42d7e2437a9dfee7fc2ce1f019d7def8a` | resident Q8 projection + bias-add numeric contract (`resident_q8_ref.py` + chain tests) |
| F-A3.3a | `298993d39363252be01bbede69d26db62bcd32ca` | A-owned real-material fixture + torchao-free identity gate |
| F-A3.3b | `15219d66e046c617d244e8eb61285e95c0e8800e` | Q8 residency driver (mode 513 → 514 chain) + driver tests |
| HANDOFF | _(this commit; parent = F-A3.3b)_ | this document |

- **code HEAD:** `15219d66e046c617d244e8eb61285e95c0e8800e`
- **chain parent:** `cf57b575065848a8e01647012bae5ac31a95b239`
- branch `phase-f-device-tensor`; ancestry strictly linear parent → A3.1 → A3.2 →
  A3.3a → A3.3b → HANDOFF.

## Per-commit diffstat (additive; no deletions except the ABI-version bump)

```
F-A3.1  650d4d87   4 files changed, 247 insertions(+),   5 deletions(-)
F-A3.2  cc21f9a4   3 files changed, 598 insertions(+)
F-A3.3a 298993d3   6 files changed, 356 insertions(+)
F-A3.3b 15219d66   3 files changed, 495 insertions(+)
```

The only deletions in the whole chain are in `abi.py` (F-A3.1): the
`RESIDENT_ENTRY_ABI_VERSION` bump 2 → 3 and comment rewording. `git diff
cf57b575..HEAD` over `abi.py` removes **no** line touching `512`, `build_id`, or
`15483e9e`.

## Per-file SHA256 (working-tree content at code HEAD `15219d66`) — F-A3.3 files

```
8e36c3afdd4e3f86b7344c7d1827780d35f85d8e624d79c20c8bbf6fe7d415e1  resident_q8_driver.py
e3a8984aba94e3375ab55554ca3f70966d20f8110de668b38a6fe0cfae4b5db4  resident_q8_ref.py
3dd6ca66ad7da9cca1d0247093f1ca29bcbbb582affdb8ee6f6e187f867e209f  cfc_blob.bin
d71a74a230d32edd0a3e2562ba65a4cbc8ca1d1ff918a5f53468b0d096ad0086  cfc_bias.bin
b58f209917e0c9d433aedac642a993304151d6e6b865201de60a405f3bd6f337  cfc_envelope.bin
df3a835fc493631d2c5ffbc4b78aa882e0f548f95d3cfd33dba62697cd76c5ca  generate.py
08b847a9f2e6d78ea7dfc95f30aeb26ecf06d918df906f33d0a2c43492bab2bd  manifest.json
e78d6c9adbf6292347d3fbafc090ca29f1ae8e17bdfb09aea4b4b5403b12527e  test_qualcomm_hexagon_f_a3_3_driver.py
fbdaa8cfd558e73b71487306e7b8e832a17c1bd739ed87a8a8b7c21de311fb2c  test_qualcomm_hexagon_f_a3_3_fixture.py
```

The fixture bytes — blob `3dd6ca66…`, bias `d71a74a2…`, envelope `b58f2099…` —
hash **exactly** to B's frozen F-B3 ground truth.

## The numeric contract (one source of truth: `resident_q8_ref.py`)

Read by the off-board runner model, the eventual native DSP port, and the
identity checks alike:

- **K1 `resident_q8_projection` (mode 513, `f_a3_q8_projection_m1`):** reads the
  activation (in0, uint8 [M,K]), the packed weight blob (in1), and the qparam
  record (in2 = azp int32[M] + ascale fp32[M]); produces the pre-bias fp32 [M,N].
  Bit-exact vs the frozen Phase-D epilogue: per group `d` **strictly ascending**,
  `corrected = raw_u8_dot − azp·sumw[d,n]` (int64), `acc += fp32(corrected)·wscale[d,n]`
  (separate fp32 multiply then add, no FMA), `ascale` applied **once** at the end.
  The blob is the single packed source — logical weight, per-group scale, and
  per-group weight-sum are all recovered from it; no separate weight tensor is
  threaded.
- **K2 `resident_bias_add` (mode 514, `f_a3_bias_add_f32`):** reads K1's resident
  pre-bias (in0, fp32 [M,N]) and the per-column bias (in1, fp32 [N]); produces the
  final fp32 op-by-op.

## The fixture (real material, committed as opaque bytes)

`test/qualcomm_f_a3_fixtures/` holds the real GPT-2 layer-0 `mlp.c_fc` material so
the driver's tests run **anywhere** — including CI without torchao / transformers /
the checkpoint on disk:

- `cfc_blob.bin` — the packed `helion_q8x4x2_kblock_v1` weight blob (K1 in1), 2 433 152 B.
- `cfc_bias.bin` — the per-column fp32 bias (K2 in1), N=3072, 12 288 B.
- `cfc_envelope.bin` — the 776 B H2D envelope: act_u8 [1,768] (768 B) + azp int32
  (4 B) + ascale fp32 (4 B); K1's in0 + in2 packed as one allocation.

Provenance (`manifest.json`): model `openai-community/gpt2` revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e`, checkpoint sha256
`248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`, state keys
`transformer.h.0.mlp.c_fc.{weight,bias}`, prompt "The DSP runs the projections."
(last-token activation), frozen torchao recipe (`Int8DynamicActivationIntxWeightConfig`,
weight int8 PerGroup(256) symmetric, activation asymmetric int8), packed with the
repo's own `pack_format.build_blob`. `generate.py` regenerates it byte-identically
in a torchao-capable environment.

## Cross-verification against B's frozen F-B3 judge (board-free)

The driver's evidence record was run through B's **actual** frozen judge
(`test/qualcomm_phase_d/phase_f_q8_residency_schema.py`, fetched read-only from
`phase-f-verify`). All board-free gate groups PASS:

```
PASS  assert_kernel_identity
PASS  assert_correctness
PASS  assert_storage_identity
PASS  assert_residency
PASS  assert_resident_ledger
PASS  assert_chain_window
6/6 board-free gate groups PASS
```

Content SHAs equal the frozen golden ground truth:

```
z_output_sha256   6c26bf5a9db3bfcdf380d4aec901242301acc86f287779135db1164765cfc00c   (final)
pre_bias_ref_sha  fa00950724fb110b0701f2ad7aa1ece51ef2c464abef1d2f0b21c015e26353fe   (K1 pre-bias)
weight_sha256     ec6e4c78cf0bd2d4271d4374f9cc48864cbb5b5c68d55086c797db3e24c3a9a4   (logical int8 [K,N])
bias_sha256       d71a74a230d32edd0a3e2562ba65a4cbc8ca1d1ff918a5f53468b0d096ad0086
```

## The frozen residency / transfer / window contract (what the evidence proves)

- **Storage identity:** `k1_out_descriptor == k2_in_descriptor` on every field the
  judge pairs on — `(alloc_id, generation, byte_offset, nbytes, shape, strides,
  dtype, device)` — with `has_cpu_backing = False` and `device ∉ {cpu, host, ""}`.
  K1's output storage **is** K2's input storage.
- **Transfer ledger:** exactly 1 H2D (776 B envelope) + 2 invokes + 1 D2H (12 288 B
  final); `weight_bias_retransfer_in_window = 0`.
- **Residency:** `intermediate_host_bytes = 0`; every host-pull / cpu-fallback /
  pre-bias-exposed flag `False`; weight blob + bias resident after the out-of-window
  preload.
- **Chain window:** opens at `activation_h2d`, closes at `final_d2h`; weight/bias
  cold load accounted **out** of window; `adb_in_window / adb_push_between /
  adb_pull_between / process_spawn_between / weight_reload_in_window /
  bias_reload_in_window / file_exchange_in_window / cpu_path_in_window` all `0`.
- **Envelope:** the activation view and the qparam view name the **same** 776 B
  allocation (equal fd + generation; offsets 0 and 768) — two views, one transfer.

## The pre-bias identity is proven without ever pulling the resident buffer

K2 consumes K1's resident pre-bias by reference. The driver never pulls that
resident fp32 buffer to the host (that would violate `intermediate_host_bytes = 0`).
Instead the pre-bias content SHA is proven from the **fixture** (host source of
truth over the committed material) via `resident_q8_ref.resident_q8_projection`,
and asserted equal to the frozen `pre_bias` golden — so residency and correctness
are proven simultaneously without a host round-trip of the intermediate.

## Test coverage (46 F-A3 tests; board-free)

| file | tests | what it pins |
|------|-------|--------------|
| `test_qualcomm_hexagon_f_a3_1_abi.py` | 16 | ABI v3; mode 513/514 binding unique/explicit; header renders the defines; unset 0 never a valid selector |
| `test_qualcomm_hexagon_f_a3_2_resident_q8.py` + `…_f_a3_2_chain.py` | 14 | K1/K2 numeric contract bit-exact vs the frozen recipe; blob is the single packed source; chain composes |
| `test_qualcomm_hexagon_f_a3_3_fixture.py` | 6 | committed bytes hash to frozen ground truth (lengths + SHAs + manifest + provenance); driving the numeric SoT over the committed bytes reproduces the frozen pre-bias + final — torchao-free |
| `test_qualcomm_hexagon_f_a3_3_driver.py` | 10 | driver evidence: final == frozen golden; kernel identity; transfer ledger; residency; K1.out == K2.in storage; chain window; envelope two-views-one-alloc; **exception paths** — short envelope refused (`DeviceTensorABIError`), unopened session refused (`DeviceDispatchError`), runner refusing mode 513 fails loud (`HEX_ERR_BAD_MODE` → `DeviceDispatchError`) |

The exception-path tests prove the driver **fails loud** at the host before the
wire on every way the residency contract could be violated — no silent host
fallback.

## Verification gates (run on committed code HEAD `15219d66`)

- **F-A3 suite:** 16 + 14 + 16 = **46 passed, 10 skipped** (SDK-gated skips).
- **Full Phase F-A regression:** **162 passed, 10 skipped** (0 failed) —
  `pytest test/ -k "qualcomm_hexagon_f_a"`.
- **Cross-check vs B's frozen judge:** 6/6 board-free gate groups PASS (above).
- **Zero-diff on protected areas:** `git diff --name-only cf57b575..HEAD` touches
  no `mode_512` / `build_id` / `15483e9e` / Phase-D / Phase-E / `pack_format` /
  `weight_pack` / `hexagon_cross` / `helion_resident_kernels.c` file; F-A1 modes
  (1, 2) and legacy paths unchanged.
- **`compileall`** on the changed `.py` sources: **OK**.
- **`git diff --check`:** **clean**. Working tree clean after this HANDOFF commit.
- **`./lint.sh` (ruff/pyrefly):** NOT executed — no ruff/pyrefly module in the
  local `main` env and dependency installation is prohibited. Known gap;
  `compileall` + `git diff --check` stand in locally. Lint enforced at push/CI.

### Note on the broader `-k qualcomm` suite

A broader `pytest test/ -k qualcomm` run shows 18 pre-existing failures in
build-artifact **reproduction** audits (`phase_d_model`, `q4_partial`, `q8_partial`,
`q8_epilogue` — `build_id` / disasm-count / fresh-rebuild-SHA gates). These require
the exact Hexagon SDK toolchain to reproduce byte-identical DSP ELFs and fail
identically at the pre-F-A3 baseline `cf57b575` (verified in a detached worktree).
None of them import `resident_q8_driver` / `resident_q8_ref`, and the entire F-A3
chain touches none of their subject files. They are environmental, independent of
this delivery.

## The three ABI versions (unchanged except the entry bump)

- `RESIDENT_ENTRY_ABI_VERSION = 3` — the entrypoint contract (bumped 2 → 3 for
  F-A3, the multi-input resident path in0/in1/in2 + out).
- `RESIDENT_TENSOR_ABI_VERSION = 2` — the session transport handshake (unchanged);
  the `ready` dict key is lowercase `resident_tensor_abi`.
- `ABI_VERSION = 2` — the pointer wire (unchanged).

## Hand-off to Worker-B

This document + the code HEAD `15219d66…` are the sole trigger. The board-free
numeric + residency contract for the real GPT-2 layer-0 `mlp.c_fc` Q8 chain is
frozen and cross-verified against B's frozen F-B3 judge (6/6 gate groups, all
golden SHAs match). The DSP dispatcher `.c` is **unchanged** by F-A3 (the two new
modes 513/514 are host-side bindings for the eventual native port; the resident
skel ELF does not move on account of this delivery). B owns the silicon bit-exact
verdict: rebuild is unnecessary for the resident skel, and the on-board trial
would drive the same driver (`run_q8_residency_chain`) against a real board session
whose `is_board` is True and which stamps the fd+offset DSP-map evidence the
off-board model cannot claim. A stays off the board and does not push; the working
tree is clean after this HANDOFF commit.
