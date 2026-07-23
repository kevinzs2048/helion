# Phase F-A2.2 Handoff — DSP FD+offset mapping closure

Worker-A track (runtime/compiler). **Code-only; A does not go on the board.**
Worker-B replays the cross-build and validates silicon.

## What F-A2.2 is (and why F-A2 was FAIL)

F-A2 (`2140404e`) built the resident-op protocol, but its `invoke_resident`
handler reached the kernel through the **legacy pointer entrypoint**
`helion_hexagon_run(...)` — allocation base + logical length, with `byte_offset`
folded into M/N/K. There was no genuine device FD+offset entrypoint, so the
Tech Lead correctly held F-A2 as FAIL.

F-A2.2 adds a real resident FastRPC entrypoint and closes it three ways
(IDL/skel ↔ ARM caller ↔ DSP), board-free:

1. A second IDL method `run_resident` carries each operand as an rpcmem **fd** +
   a fixed 112-byte packed descriptor.
2. The ARM runner registers each fd with `fastrpc_mmap` and calls
   `helion_hexagon_run_resident` — never `helion_hexagon_run`.
3. The DSP skel wrapper maps every fd with `HAP_mmap_get`, resolves each operand
   strictly as `dsp_base + byte_offset` through a pure-C resolver
   (`helion_resident_resolve`), and delegates to `helion_resident_kernel_entry`
   (K1/K2 by `mode`). It `HAP_mmap_put`s every fd on the way out.

The fd→address mapping is the thin shim B validates on silicon. The resolver
arithmetic, the three-way closure, the cross-build, and the symbol/call-graph
evidence are all proven here.

## Commit chain (linear, on `phase-f-device-tensor`)

Parent of the series: F-A2.1 `e1455bbdb108b866ef598c03307d49b7360748a9`.

| # | commit (40-hex) | parent |
|---|---|---|
| 1/6 | `3e57f84f9d9e34ebccfd3d41f9e5946852c05aa0` | `e1455bbdb108b866ef598c03307d49b7360748a9` |
| 2/6 | `7686f4fdd73b26e3b8f204ab5b788273333aaa91` | `3e57f84f9d9e34ebccfd3d41f9e5946852c05aa0` |
| 3/6 | `1d834a3414cdc35fd9bdb6444c805c96a1831dbb` | `7686f4fdd73b26e3b8f204ab5b788273333aaa91` |
| 4/6 | `9f1bfdd78511d614c40566676af5f90a363c05ae` | `1d834a3414cdc35fd9bdb6444c805c96a1831dbb` |
| 5/6 | `4ca70cd130834aeefd3aaa3b9443a2db740e039a` | `9f1bfdd78511d614c40566676af5f90a363c05ae` |
| 6/6 | `787413392beb04d4f7aee34f45367ab18b09a231` | `4ca70cd130834aeefd3aaa3b9443a2db740e039a` |

## Files (per-file SHA256 of the delivered state)

New:
- `device/helion_resident.h` `cd698ab0d5896a1d120c14d532cd98df0ae277271ed00fe8cd727387f6d441f3`
- `device/helion_resident.c` `6416aea36eadf641696bb069573f92b8e256484c8276496d5d4b7d9556d074cc`
- `device/helion_resident_kernels.c` `4ddb86a0266cfc77c9582f34a99886d6691a8d63a1286c0a6a514dd2ef127d82`
- `test/test_qualcomm_hexagon_f_a2_2_resident_entry.py` (this suite)
- `PHASE_F_A2_2_HANDOFF.md` (this file)

Modified:
- `device/abi.py` `1d069da623fa67dd46ef366c68e52d62f743056b8330b31563a1237460ff404c`
- `device/helion_hexagon_abi.h` `a173547af98e34710f9910db0a6187759edf8d3b1ba5fa528c477f8897d4b8a9`
- `device/helion_hexagon.idl` `626703240c6d5c8cffe9149cf994a8df68ebc3c732816e9876c69e85ac0b046b`
- `device/helion_hexagon.h` `cf788d1d2a371dc415de4f6ae6d45162f8f1f61d0eeb31d192111890baa58219`
- `device/helion_hexagon_skel.c` `477a975f94a90cd6e9512706af49bf29cbcfe9435c8550b1d9deec009e10c7f2`
- `device/helion_hexagon_stub.c` `dadcf194b4d8e5087c8b8f3c2626678734e8e1dd1a11a211a36d65d6cd4070d8`
- `device/skel_wrapper.c` `92348b4d6105ce199136ed1032baf7e8628ba8c7b20c0f5bcb30d10a5f9a9dcb`
- `device/hexagon_cross.py` `a6cdc8f98b470d6ba1ee7632e8b6441f8434f93dbffbb4384b5813720c46d797`
- `device/runner.cpp` `0680f315a218ad6916795b104f24fb83621e73481d824e4d83029d5bbe828b39`
- `device/hexagon_runner.py` `7b3c1eb2ef819576d1596c30eaa612cc87446b5a33ded9b6a2b54add30007a0b`
- `device/hexagon_device_tensor.py` `87bdd370823157f3a08eb91bb91cc8b700287163ff1fd3cf319813cd7e6dfd5c`

The qaic products (`helion_hexagon.h/_skel.c/_stub.c`) are regenerated from the
IDL, not hand-edited. qaic is deterministic in this SDK: regenerating from the
committed IDL reproduces them byte-for-byte.

## Packed operand descriptor (112 bytes, little-endian)

Fixed by `abi.RESIDENT_OPERAND_DESC_BYTES`. The ARM runner writes it
(`pack_operand_desc` in runner.cpp), the DSP resolver reads it (`_desc_i64` in
skel_wrapper.c):

| offset | size | field |
|---|---|---|
| 0  | i64 | fd |
| 8  | i64 | mapping_generation |
| 16 | i64 | storage_bytes |
| 24 | i64 | byte_offset |
| 32 | i64 | logical_bytes |
| 40 | i32 | dtype_code |
| 44 | i32 | rank |
| 48 | i64×4 | shape[4] |
| 80 | i64×4 | strides[4] |

The device addresses whole bytes by offset+length, so dtype/rank/shape/strides
are zero-filled by the runner today (the host checks them against the byte
fields in `DeviceTensorDesc.__post_init__`); the slots exist so the wire layout
is complete and stable.

## Cross-build fingerprints (SDK 6.5.0.0 + NDK r27c)

- Skel (DSP6): `cross_compile_skel` → `build_id 966925ae68b97a66`, machine
  `QUALCOMM DSP6 Processor`.
- Runner (AArch64): `build_runner` → `runner_id 0ac34531dd9bfea6`, machine
  `AArch64`.

(build_id/runner_id are content hashes of the fingerprint; they are stable
across independent builds of the same sources, per the existing stale-proof
gates in `hexagon_cross.py` / `hexagon_runner.py`.)

## Symbol list (`nm` on the DSP6 skel — all defined text `T`)

```
00000fc0 T helion_hexagon_run_resident   <- resident FD+offset entrypoint
000012b0 T f_a1_k1_add_scalar            <- K1 (y = x + c)
000012d0 T f_a1_k2_mul_scalar            <- K2 (z = x * c)
000012f0 T helion_resident_kernel_entry  <- mode dispatcher
0000124c T helion_resident_resolve       <- dsp_base + byte_offset resolver
```

The three target symbols the gate requires — `helion_hexagon_run_resident`,
`f_a1_k1_add_scalar`, `f_a1_k2_mul_scalar` — are all present and defined.

## Resident call graph (does NOT pass through the legacy pointer entry)

- `helion_hexagon_run_resident` → `HAP_mmap_get` → `helion_resident_resolve` →
  `helion_resident_kernel_entry` → `f_a1_k1_add_scalar` / `f_a1_k2_mul_scalar`.
- It never calls `helion_kernel_entry` (the legacy pointer adapter). Verified by
  `TestResidentSkelCrossBuild.test_resident_call_graph_references_resident_kernel_entry`
  (objdump/nm) and, on the runner side, by
  `TestResidentPathSourceGuard` (the `invoke_resident` block contains
  `helion_hexagon_run_resident` + `fastrpc_mmap`, and does NOT contain
  `helion_hexagon_run(`).

## mode ↔ kernel-id mapping

| host kernel_id | mode | math |
|---|---|---|
| `f_a1_k1_add_scalar` | 1 | `y = x + c` |
| `f_a1_k2_mul_scalar` | 2 | `z = x * c` |

`c` rides in the ABI `eps` float. Two distinct symbols, two ordered
`invoke_resident` → two `run_resident` calls. No fused K12.

## Evidence fields on the invoke_resident reply

A successful resident invoke now emits, and the host records:
- `abi_path`: `"fd_offset_dsp_map"` — the host FAILS LOUD (invalidates the
  session) on rc=0 without this marker, so a silent fallback to the pointer
  path cannot masquerade as a resident result.
- `mapping`: `"hit"|"miss"` — whether every operand fd registered with
  `fastrpc_mmap`.
- `resolved_fd`, `resolved_offset`, `resolved_generation`, `resolved_span` —
  the addressing the DSP used.

## Board-free evidence (this suite)

`test/test_qualcomm_hexagon_f_a2_2_resident_entry.py`:
- `TestResidentEntrypointABI` — ABI version, 112-byte layout, dtype codes,
  error bands, header rendering.
- `TestResidentResolverNative` — the resolver compiled with the host `cc` and
  driven via ctypes: offset 0 addresses base, nonzero offset addresses
  base+offset, stale generation / OOB / storage-skew each rejected with the
  right code. (The DSP compiles the same `helion_resident.c`.)
- `TestResidentIdlClosure` — IDL declares `run_resident`; header + stub + skel
  all expose it; legacy `run` remains (additive).
- `TestResidentSkelCrossBuild` — DSP6 ELF; the three target symbols present;
  the resident call graph references `helion_resident_kernel_entry`.
- `TestResidentRunnerBuild` — the runner cross-compiles to AArch64 and
  references `helion_hexagon_run_resident`.
- `TestResidentPathSourceGuard` — the `invoke_resident` handler uses
  `run_resident` + `fastrpc_mmap`, not the legacy pointer call; ABI bumped to 2.
- `TestHostResidentAbiV2` — host requires resident ABI 2; a rc=0 reply lacking
  the `abi_path` marker invalidates the session (counter-example).

Full F-phase rerun (F-A0/F-A1 host contract via `test_qualcomm_hexagon_device`,
F-A2, F-A2.1, F-A2.2): **73 passed** in this env
(`HEXAGON_SDK_ROOT` + `HELION_HEXAGON_NDK` both set, so the cross-build cases
RUN — they do not skip).

## What Worker-B validates on the v73 board

The board proves the fd→address mapping and the numerics; the code path and its
dataflow are proven above. On silicon:

1. `run_resident` is the entrypoint reached (FastRPC trace shows the
   `run_resident` method, not `run`); the reply carries
   `abi_path=fd_offset_dsp_map`.
2. Each operand fd registers with `fastrpc_mmap`; the DSP `HAP_mmap_get`s it and
   the operand address equals `dsp_base + byte_offset` (both offset 0 and the
   nonzero-offset tail view case).
3. `z == (x+1)*2` bit-exact — `[4,6,8,10]` for `x=[1,2,3,4]`; `[8,10]` for the
   nonzero-offset view.
4. K2 reads the buffer K1 wrote — same fd/offset/generation, no
   `buffer_copy_*`/`buffer_release` of Y between the two invokes.
5. After `context_reset`, a pre-reset descriptor is rejected in the abi-error
   band (`HEX_ERR_RES_STALE_GEN`); a released allocation's mapping does not
   satisfy a later invoke (old generation never hits a new allocation).

## Constraints honored (Worker-A)

- Additive over F-A0/F-A1/F-A2/F-A2.1; those commits untouched (no amend/rebase).
- Legacy `run` entrypoint retained; resident path uses `run_resident` only.
- No board access from this track. All commits are real 40-hex SHAs
  (`git cat-file -t` = commit). `pip`-free, miniconda `main`, no push.
- One incidental fix: a malformed `desc_num` doc-comment committed in F-A2 (never
  cross-built, since A's track had not compiled `runner.cpp` before) is restored
  so the runner cross-build gate passes. Behavior unchanged.


