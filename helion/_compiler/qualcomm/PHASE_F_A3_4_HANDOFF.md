# PHASE F-A3.4 HANDOFF — native resident Q8 path closed; dd94f1da scaffold retired

**From:** Worker-A (Helion compiler emitter/runtime track)
**Baseline adjudicated:** `dd94f1da92725e7c51610c7c669ae5e0200be5c6` — ruled
`NOT_BOARD_READY / native_resident_q8_path_missing` (513/514 existed only as
header defines + a host oracle; the resident C entry carried one input, not
K1's three).
**Delivery HEAD:** `2b3af13d2061e8ba8ba46b38b201e86da3db13a0`
**Branch:** `phase-f-device-tensor` (linear append; NO amend/rebase of any
committed SHA). Board-free. Not pushed.

---

## 1. What the work order asked, and where it is answered

The F-A3.4 order had six items. Each is closed by a linear commit appended
after `dd94f1da`:

| # | Requirement | Commit |
|---|-------------|--------|
| 1 | Resident ABI v3: independent 32-bit mode field; entry threads K1's THREE / K2's TWO inputs; DSP evidence returns per-operand fd/gen/offset/span | `683667f3` (evidence ABI → indexed N-operand array) + `97448bc5` (entry threads all operands) |
| 2 | Native K1 `f_a3_q8_projection_m1` (mode 513) reachable in DSP skel; validates HPK1 blob; verifies packed→logical over FULL K×N; reuses frozen Phase-D/E Q8 core + op ordering; `-ffp-contract=off` | `1fc6afd2` |
| 3 | Native K2 `f_a3_bias_add_f32` (mode 514) on DSP; reads resident pre_bias + resident bias, writes resident final; no host bias-add | `1fc6afd2` |
| 4 | Public dispatcher path; `resident_q8_ref.py` is a board-free ORACLE only and must FAIL loud if reached on a board path | `2da28020` |
| 5 | Native-artifact gate + exception paths; PROVE a pure-Python scaffold cannot pass | `2b3af13d` (this commit) |
| 6 | Linear-append code-only commits + independent HANDOFF from `dd94f1da` | this file |

---

## 2. Commit chain (parents pinned)

```
dd94f1da  (adjudicated NOT_BOARD_READY baseline)
   └─ 683667f3  F-A3.4a: widen resident evidence ABI to indexed N-operand array
        └─ 1fc6afd2  F-A3.4b: native resident Q8 projection (513) + bias-add (514)
             └─ 97448bc5  F-A3.4c: thread K1's 3 inputs / K2's 2 inputs through the resident FD+offset entry
                  └─ 2da28020  F-A3.4d: board residency path never reaches the host oracle
                       └─ 2b3af13d  F-A3.4e: native-artifact gate + entry exception paths
```

Per-commit diffstat:

- `683667f3` — 7 files, +364/−57. abi.py, helion_hexagon_abi.h,
  helion_resident.c/.h, runner.cpp, skel_wrapper.c, +evidence test.
- `1fc6afd2` — 7 files, +785/−30. helion_resident_kernels.c,
  **helion_resident_q8_native.c (+219, new native source)**,
  hexagon_cross.py, resident_q8_native.py (renderer), skel_wrapper.c,
  f_a2_6 mode-binding test, +native_kernels test.
- `97448bc5` — 3 files, +573/−113. runner.cpp, skel_wrapper.c,
  +multiinput_entry test.
- `2da28020` — 3 files, +341/−40. resident_q8_driver.py, resident_q8_ref.py,
  +board_oracle_fence test.
- `2b3af13d` — 1 file, +404. native_artifact_gate test (test-only).

---

## 3. Per-file SHA256 (delivery tree at HEAD)

Production:
```
687ac0fe14e33f3bc43711d2e3919cbda14595748b548d26e6ae2226c02e53c3  abi.py
848835c4a65d6bb357aeec66d86ae6975772fec57130ca4f72daa56c2e398f82  helion_hexagon_abi.h
0111aae51c51448a268d18ccd1e86ea9f579a261428f65b8bfd0ff0623a700bf  helion_resident.c
b282b5c77ce1847e97f96726736a77e39efa1913b3df5fdb97afe605e4a79a40  helion_resident.h
f1b5e44c166b944022a85f4f9008b53802cdb1474a7457cc1fa83fe1e22ff456  helion_resident_kernels.c
16521c69e14a7f85c9aeb765b7bb11abb4c9a35a2849cfd45a4ee5dabc9dd1c0  helion_resident_q8_native.c
81e41b862f214826274fc825df57e513829ed04da41c78aa88357c48f984a827  hexagon_cross.py
6ddcd8eb678a44a1edd5327ffacb11d83d54747a9c162ab9c77cff2505d98983  resident_q8_driver.py
d18b196ba5bba7f05e5f96c3e02d0ccdb17db6fc381f5e58375d03d84762280d  resident_q8_native.py
1b46bcef418430a9ab9f77c4e50b9edb69b73a2b2f89d4120fcb580b101d1d1d  resident_q8_ref.py
3ee7cb6cdc57324838a40f771b6c956038e63eaf84284fe0d7a772d082d44f77  runner.cpp
e4b51062265a68b78d735056c5cd19ea6e94f4ad6826530093a7872041541739  skel_wrapper.c
```
Tests:
```
8fe25374c6cce7789138f2f2d44dda3feafd7ed7be72618a64a09883989de4f7  test_qualcomm_hexagon_f_a2_6_mode_binding.py
9d29bcf068e86e6f5b9e00859b89e85a9fa157628cf0e049eef05e29157b6db8  test_qualcomm_hexagon_f_a3_4_board_oracle_fence.py
f29950f30fe47886b32cf58ccee164543c1aa6633d95790c41683aaa357644a9  test_qualcomm_hexagon_f_a3_4_evidence.py
3b9d011050e689c5620e0b5b292a1ab6300e7f26f60f02201a947e8bbf54f73c  test_qualcomm_hexagon_f_a3_4_multiinput_entry.py
d35202e78e37ac0536942cd83d4c2c1c8c5e3121a4a4b51ebbdc9bc48fa84cd9  test_qualcomm_hexagon_f_a3_4_native_artifact_gate.py
4cce61280e390dccf3ae3b44134edada11269a0177b15f074f80b23a1c87e594  test_qualcomm_hexagon_f_a3_4_native_kernels.py
```

---

## 4. Native resident DSP6 skel — build identity + symbol/call graph

Cross build: `hx.cross_compile_skel(kernel, "", w, omit_adapter_c=True,
resident_only=True)`.

```
compiler:   .../HEXAGON_Tools/19.0.07/Tools/bin/hexagon-clang
dsp_arch:   v73
codegen:    -mhvx -mhvx-length=128B -O2 -ffp-contract=off  (-DHELION_RESIDENT_ONLY=1)
machine:    QUALCOMM DSP6 Processor
resident_only:                True
resident_q8_native_sha256:    16521c69e14a7f85c9aeb765b7bb11abb4c9a35a2849cfd45a4ee5dabc9dd1c0
so_sha256 (this build):       dd0694e491bd58c6fcfc1ab29a972a4ebdf2cfb91e1a5c8c1e432868414e12c1
```
(`so_sha256` is per-build environment-dependent; the *pinned* identity is
`resident_q8_native_sha256`, recorded in the fingerprint.)

Native symbols defined as TEXT (`T`, real code routines) in the DSP6 ELF —
none undefined:
```
T helion_hexagon_run_resident      (resident FD+offset entry)
T helion_resident_kernel_entry     (widened multi-input dispatcher, routes 513/514)
T helion_resident_q8_projection    (mode 513 native K1)
T helion_resident_bias_add         (mode 514 native K2)
T helion_resident_hpk_check        (renamed resident blob validator)
T helion_resident_q8_core          (frozen Phase-D/E projection core)
T helion_resident_pack_evidence    (DSP-authored residency record)
```
`helion_resident_q8_native.c` is linked into EVERY resident skel by
`cross_compile_skel` (unconditional `sources` entry), so the 513/514 call graph
is closed in-object: the dispatcher and both kernels are co-resident code, not
undefined stubs.

---

## 5. Why the dd94f1da scaffold can no longer pass (the gate)

`test_qualcomm_hexagon_f_a3_4_native_artifact_gate.py` centralises the criterion
in `assert_native_resident_artifact(so)`: machine must be DSP6 **and** all seven
native symbols must be DEFINED. Proven non-vacuous on both axes:

- **machine axis** — a HOST-compiled `.so` carrying every native symbol is
  rejected (not DSP6); the Python oracle `resident_q8_ref.py` and the bare
  `helion_resident_q8_native.c` source are rejected (not ELFs). A host result
  never masquerades as a board artifact.
- **symbol axis** — a genuine DSP6 ELF that carries none of the native symbols
  is rejected, naming the missing ones. The symbol criterion is live code, not
  a tautology.

SDK-gated positive: the real resident-only skel passes the gate, its native
symbols are defined (not undefined), the dispatcher + kernels are TEXT routines,
and the fingerprint pins `resident_q8_native_sha256`.

---

## 6. Entry exception paths (item 5), driven through the real entry

All run through `helion_hexagon_run_resident` (the same entry the board links,
host-compiled with the HAP fd→address shim from the multiinput-entry driver):

| Corruption | RC |
|------------|-----|
| mode 0 (UNSET) | `HEX_ERR_BAD_MODE` (1003) |
| unknown mode 999 | `HEX_ERR_BAD_MODE` (1003) |
| K1 missing qparam input | `HEX_KSTAT_ZP_ASCALE_LEN` (249, in-band) |
| activation dtype_code = 99 | `HEX_ERR_RES_BAD_DTYPE` (1107) |
| broken leading stride | `HEX_ERR_RES_BAD_STRIDES` (1106) |
| storage < operand [offset,+bytes) window | `HEX_ERR_RES_OOB` (1103) |
| logical_bytes ≠ numel·itemsize | `HEX_ERR_RES_BAD_SHAPE` (1109) |
| descriptor shorter than DESC_BYTES | `HEX_ERR_IN_TOO_SHORT` (1004) |
| resident-entry ABI skew | `HEX_ERR_ABI_VERSION` (1001) |

Every corrupt call fails in-band; the entry never faults and never reaches the
kernel on a bad operand set.

---

## 7. Test ledger (board-free; conda env `main`, torch 2.12.0+cpu; SDK present)

```
f_a3_4_evidence              11 passed
f_a3_4_native_kernels        16 passed
f_a3_4_multiinput_entry       8 passed
f_a3_4_board_oracle_fence     3 passed
f_a3_4_native_artifact_gate  17 passed   (4 board-free reject + SDK-gated cross build)
f_a2_5_resident_only         14 passed
------------------------------------------------
full qualcomm f_a2/f_a3/resident sweep:  243 passed, 10 skipped
```
`git diff --check` clean. Commit 5 touches zero production files, so the legacy
mode-512 path, the `15483e9e…` build-id invariant (depends only on the three
frozen headers), and the Phase-D/E identity are structurally unmoved.

---

## 8. Scope discipline

Not pushed. No board run. No Worker-B file touched (B's frozen worktree
`phase-f-verify @ b5475e7b` is independent). No amend/rebase of any committed
SHA. The native numeric contract in `resident_q8_ref.py` /
`helion_resident_q8_native.c` reproduces B's frozen golden Z
(`6c26bf5a…`), pre_bias (`fa009507…`), weight (`ec6e4c78…`) and bias
(`d71a74a2…`) bit-exact, board-free.

Awaiting B audit / re-freeze / board trial.
