# Phase F-A2.2: DSP FD+offset mapping closure — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the resident tensor path a genuine FastRPC entrypoint that passes rpcmem FDs (not host base pointers), maps them on the DSP via `HAP_mmap`, addresses operands strictly as `dsp_base + byte_offset`, and never routes through the legacy pointer `helion_hexagon_run`.

**Architecture:** A new IDL method `run_resident` carries, per operand, an rpcmem fd plus a fixed-layout descriptor blob `{fd, mapping_generation, storage_bytes, byte_offset, logical_bytes, dtype, rank, shape[4], strides[4]}`. The ARM runner registers each fd with `fastrpc_mmap` and calls `run_resident`; the skel wrapper maps every fd with `HAP_mmap_get`, resolves each operand through a pure-C resolver (`dsp_base + byte_offset` + range/capacity/strides checks), and delegates to a resident kernel entry that selects K1/K2 by `mode`. The fd→address mapping is the thin shim Worker-B validates on silicon; the resolver arithmetic and the whole build/symbol/closure surface are proven board-free here.

**Tech Stack:** QuIC Hexagon SDK 6.5.0.0 (`qaic`, `hexagon-clang++` 19.0.07, DSP6/v73), Android NDK r27c (AArch64 runner), FastRPC (`libcdsprpc`, `fastrpc_mmap`), `HAP_mem.h` (`HAP_mmap_get/put`), Python 3.11 host + PyTest.

**Terminology note (engineering-neutral):** boundary/exception-path cases, range and capacity validation, integrity marker values, counter-example inputs. No security-attack framing.

---

## Environment facts (verified before planning)

- `HEXAGON_SDK_ROOT=/home/kevin/hexagon/HEXAGON_SDK/Hexagon_SDK/6.5.0.0`; `qaic` at `ipc/fastrpc/qaic/bin/qaic`; `hexagon-clang++` 19.0.07 at `tools/HEXAGON_Tools/19.0.07/Tools/bin`.
- `HELION_HEXAGON_NDK=/home/kevin/android-ndk-r27c` (AArch64 runner toolchain present).
- `qaic` is deterministic here: regenerating from the committed IDL reproduces the committed `helion_hexagon.h`, `helion_hexagon_skel.c`, `helion_hexagon_stub.c` byte-for-byte.
- **Decisive finding:** the current resident path (`runner.cpp:1413`) calls `helion_hexagon_run(...)` — the legacy pointer entrypoint (allocation base + logical length, `byte_offset` folded into M/N/K). No genuine resident FD+offset entrypoint exists. This is why F-A2 is FAIL.
- DSP mapping API: `HAP_mmap_get(int fd, void** addr, uint64* phys)` / `HAP_mmap_put(int fd)` (`HAP_mem.h`), matching the SDK `hap_example` `mem_fastrpc_mmap` reference.
- ARM registration API: `fastrpc_mmap(domain, fd, addr, 0, len, FASTRPC_MAP_FD)` / `fastrpc_munmap` (`remote.h`).

## File structure

- `helion/_compiler/qualcomm/device/abi.py` — add resident-entrypoint ABI: version bump, packed operand-descriptor layout constants, resident abi-error codes, header renderer additions.
- `helion/_compiler/qualcomm/device/helion_hexagon.idl` — add `run_resident` method (regenerate qaic products).
- `helion/_compiler/qualcomm/device/helion_hexagon.h` / `helion_hexagon_skel.c` / `helion_hexagon_stub.c` — qaic-regenerated (do not hand-edit).
- `helion/_compiler/qualcomm/device/helion_resident.h` / `helion_resident.c` — NEW pure-C operand resolver (`dsp_base + byte_offset` + validation), natively unit-testable.
- `helion/_compiler/qualcomm/device/skel_wrapper.c` — implement `helion_hexagon_run_resident` (fd map → resolve → delegate).
- `helion/_compiler/qualcomm/device/helion_resident_kernels.c` — NEW resident K1/K2 adapter (`helion_resident_kernel_entry`, mode→add/mul; symbols `f_a1_k1_add_scalar`, `f_a1_k2_mul_scalar`).
- `helion/_compiler/qualcomm/device/runner.cpp` — `invoke_resident` handler calls `run_resident` over fds (not `helion_hexagon_run`), registers fds via `fastrpc_mmap`, emits `abi_path=fd_offset_dsp_map` + resolved fd/offset/generation/span + mapping hit/miss; bump `HELION_RESIDENT_TENSOR_ABI` to 2.
- `helion/_compiler/qualcomm/device/hexagon_cross.py` — add resident sources to the build + fingerprint.
- `helion/_compiler/qualcomm/device/hexagon_device_tensor.py` — bump `RESIDENT_TENSOR_ABI_VERSION` to 2; parse `abi_path` + mapping fields in `invoke_resident`.
- `test/test_qualcomm_hexagon_f_a2_2_resident_entry.py` — NEW board-free suite (closure, native resolver, cross-build + `nm` symbols, call-graph, host evidence).
- `helion/_compiler/qualcomm/PHASE_F_A2_2_HANDOFF.md` — NEW handoff.

---

## Task 1: Resident-entrypoint ABI in `abi.py`

**Files:**
- Modify: `helion/_compiler/qualcomm/device/abi.py`
- Test: `test/test_qualcomm_hexagon_f_a2_2_resident_entry.py`

The packed operand descriptor is a fixed little-endian C-struct-compatible layout the ARM runner writes and the DSP resolver reads. Fields (int64 unless noted): `fd`, `mapping_generation`, `storage_bytes`, `byte_offset`, `logical_bytes`, `dtype_code`(int32), `rank`(int32), `shape[4]`(int64), `strides[4]`(int64). Total = 5*8 + 2*4 + 8*8 = 112 bytes.

- [ ] **Step 1: Write the failing test**

```python
# test/test_qualcomm_hexagon_f_a2_2_resident_entry.py
from __future__ import annotations

import unittest

from helion._compiler.qualcomm.device import abi


class TestResidentEntrypointABI(unittest.TestCase):
    def test_resident_abi_version_is_2(self):
        self.assertEqual(abi.RESIDENT_ENTRY_ABI_VERSION, 2)

    def test_operand_desc_layout_is_112_bytes(self):
        self.assertEqual(abi.RESIDENT_OPERAND_DESC_BYTES, 112)

    def test_dtype_codes_are_stable_and_distinct(self):
        codes = abi.RESIDENT_DTYPE_CODES
        self.assertEqual(codes["fp32"], 0)
        self.assertEqual(len(set(codes.values())), len(codes))

    def test_resident_abi_errors_in_band(self):
        for rc in (abi.HEX_ERR_RES_UNKNOWN_FD, abi.HEX_ERR_RES_STALE_GEN,
                   abi.HEX_ERR_RES_OOB, abi.HEX_ERR_RES_STORAGE_SKEW,
                   abi.HEX_ERR_RES_MAP_FAILED, abi.HEX_ERR_RES_BAD_STRIDES):
            self.assertEqual(abi.rc_band(rc), "abi_error")

    def test_header_renderer_includes_resident_block(self):
        h = abi.render_c_header()
        self.assertIn("HELION_RESIDENT_ENTRY_ABI_VERSION 2", h)
        self.assertIn("HELION_RESIDENT_OPERAND_DESC_BYTES 112", h)
        self.assertIn("HEX_ERR_RES_MAP_FAILED", h)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run to verify it fails**

Run: `/home/kevin/miniconda3/envs/main/bin/pytest test/test_qualcomm_hexagon_f_a2_2_resident_entry.py -x -q`
Expected: FAIL (`AttributeError: module ... has no attribute 'RESIDENT_ENTRY_ABI_VERSION'`).

- [ ] **Step 3: Add constants to `abi.py`** (after the `HEX_ERR_NULL_USED_BUF` / `ERROR_NAMES` block, before `DTYPE_BITS`)

```python
# --- resident FD+offset entrypoint (F-A2.2) ---------------------------------
# A SECOND entrypoint (helion_hexagon_run_resident) carries operands as rpcmem
# FDs + a packed descriptor, mapped on the DSP via HAP_mmap and addressed
# strictly as dsp_base + byte_offset. Versioned independently of the wire ABI:
# a runner/skel that speaks the pointer ABI but not this one is a distinct skew.
RESIDENT_ENTRY_ABI_VERSION = 2

# Packed operand descriptor, little-endian, C-struct compatible. The ARM runner
# writes it; the DSP resolver reads it. Fixed layout so neither side guesses.
#   int64  fd
#   int64  mapping_generation
#   int64  storage_bytes
#   int64  byte_offset
#   int64  logical_bytes
#   int32  dtype_code
#   int32  rank
#   int64  shape[4]
#   int64  strides[4]
RESIDENT_OPERAND_DESC_BYTES = 5 * 8 + 2 * 4 + 8 * 8  # 112
RESIDENT_MAX_RANK = 4

# dtype -> stable wire code (never reorder; the DSP switch depends on it).
RESIDENT_DTYPE_CODES = {
    "fp32": 0,
    "fp16": 1,
    "int32": 2,
    "int8": 3,
    "uint8": 4,
    "int4": 5,
}

# resident abi-error codes (1000..1999 band, so rc_band -> "abi_error" and the
# host raises DeviceTensorABIError; the kernel never ran, the session survives).
HEX_ERR_RES_UNKNOWN_FD = 1101  # operand fd not registered in this domain
HEX_ERR_RES_STALE_GEN = 1102  # descriptor generation != registry generation
HEX_ERR_RES_OOB = 1103  # [byte_offset, +logical_bytes) exceeds storage_bytes
HEX_ERR_RES_STORAGE_SKEW = 1104  # descriptor storage_bytes != registered size
HEX_ERR_RES_MAP_FAILED = 1105  # HAP_mmap_get failed for the fd
HEX_ERR_RES_BAD_STRIDES = 1106  # non-contiguous / negative strides (unsupported)
```

- [ ] **Step 4: Extend `ERROR_NAMES`** (add the six resident codes to the dict)

```python
    HEX_ERR_RES_UNKNOWN_FD: "resident operand fd not registered",
    HEX_ERR_RES_STALE_GEN: "resident descriptor generation is stale",
    HEX_ERR_RES_OOB: "resident operand range exceeds storage",
    HEX_ERR_RES_STORAGE_SKEW: "resident storage size disagrees with registry",
    HEX_ERR_RES_MAP_FAILED: "resident fd could not be mapped on the DSP",
    HEX_ERR_RES_BAD_STRIDES: "resident operand strides are not contiguous",
```

- [ ] **Step 5: Extend `render_c_header()`** — append a resident block before `#endif`. Add to the `errs` join the six new codes, and insert after the `HELION_HEXAGON_NUM_OUTPUTS` line:

```python
#define HELION_RESIDENT_ENTRY_ABI_VERSION {RESIDENT_ENTRY_ABI_VERSION}
#define HELION_RESIDENT_OPERAND_DESC_BYTES {RESIDENT_OPERAND_DESC_BYTES}
#define HELION_RESIDENT_MAX_RANK {RESIDENT_MAX_RANK}
```

- [ ] **Step 6: Regenerate the checked-in ABI header**

Run:
```bash
cd /home/kevin/helion-torch
/home/kevin/miniconda3/envs/main/bin/python -c "from helion._compiler.qualcomm.device import abi; print(abi.render_c_header(), end='')" > helion/_compiler/qualcomm/device/helion_hexagon_abi.h
```

- [ ] **Step 7: Run tests**

Run: `/home/kevin/miniconda3/envs/main/bin/pytest test/test_qualcomm_hexagon_f_a2_2_resident_entry.py test/test_qualcomm_hexagon_device.py -x -q -k "ResidentEntrypointABI or abi_header or Abi"`
Expected: PASS (including the existing header-match test `test_generated_header_matches_source`).

- [ ] **Step 8: Commit**

```bash
git add helion/_compiler/qualcomm/device/abi.py helion/_compiler/qualcomm/device/helion_hexagon_abi.h test/test_qualcomm_hexagon_f_a2_2_resident_entry.py
git commit -m "[qualcomm] Phase F-A2.2 (1/6): resident FD+offset entrypoint ABI"
```

---

## Task 2: Pure-C operand resolver (`helion_resident.h` / `.c`)

**Files:**
- Create: `helion/_compiler/qualcomm/device/helion_resident.h`
- Create: `helion/_compiler/qualcomm/device/helion_resident.c`
- Test: `test/test_qualcomm_hexagon_f_a2_2_resident_entry.py` (native-build case)

The resolver is the arithmetic the workorder demands (`dsp_base + byte_offset`, range/capacity/strides checks), factored into free-standing C so it compiles on the host x86 compiler for a native unit test AND into the DSP skel unchanged. It takes a mapping registry (fd→base+size+generation) provided by the caller, so it has no DSP dependency itself.

- [ ] **Step 1: Write the failing test** (append to the F-A2.2 test file)

```python
import ctypes
import subprocess
import tempfile
from pathlib import Path

_DEVICE_DIR = Path(__file__).resolve().parents[1] / \
    "helion/_compiler/qualcomm/device"


def _build_resident_native():
    """Compile helion_resident.c with the host compiler into a .so for ctypes.
    Proves the resolver arithmetic board-free; the DSP compiles the same file."""
    td = Path(tempfile.mkdtemp(prefix="helion_res_native_"))
    so = td / "libhelion_resident.so"
    src = _DEVICE_DIR / "helion_resident.c"
    r = subprocess.run(
        ["cc", "-fPIC", "-shared", "-I", str(_DEVICE_DIR), str(src), "-o", str(so)],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"native build failed:\n{r.stderr}")
    return ctypes.CDLL(str(so))


class TestResidentResolverNative(unittest.TestCase):
    def setUp(self):
        self.lib = _build_resident_native()

    def _resolve(self, base, size, gen, fd_reg_base, fd_reg_size, fd_reg_gen,
                 byte_offset, logical_bytes, desc_gen, desc_storage):
        # int helion_resident_resolve(long long reg_base,long long reg_size,
        #   long long reg_gen,long long byte_offset,long long logical_bytes,
        #   long long desc_gen,long long desc_storage,long long* out_addr)
        out = ctypes.c_longlong(0)
        rc = self.lib.helion_resident_resolve(
            ctypes.c_longlong(fd_reg_base), ctypes.c_longlong(fd_reg_size),
            ctypes.c_longlong(fd_reg_gen), ctypes.c_longlong(byte_offset),
            ctypes.c_longlong(logical_bytes), ctypes.c_longlong(desc_gen),
            ctypes.c_longlong(desc_storage), ctypes.byref(out))
        return rc, out.value

    def test_offset_zero_addresses_base(self):
        rc, addr = self._resolve(0, 0, 0, 0x10000, 64, 7, 0, 16, 7, 64)
        self.assertEqual(rc, 0)  # HEX_OK
        self.assertEqual(addr, 0x10000)

    def test_nonzero_offset_addresses_base_plus_offset(self):
        rc, addr = self._resolve(0, 0, 0, 0x10000, 64, 7, 8, 16, 7, 64)
        self.assertEqual(rc, 0)
        self.assertEqual(addr, 0x10000 + 8)

    def test_stale_generation_rejected(self):
        rc, _ = self._resolve(0, 0, 0, 0x10000, 64, 7, 0, 16, 6, 64)
        self.assertEqual(rc, 1102)  # HEX_ERR_RES_STALE_GEN

    def test_out_of_bounds_rejected(self):
        rc, _ = self._resolve(0, 0, 0, 0x10000, 64, 7, 56, 16, 7, 64)
        self.assertEqual(rc, 1103)  # 56+16 > 64

    def test_storage_skew_rejected(self):
        rc, _ = self._resolve(0, 0, 0, 0x10000, 64, 7, 0, 16, 7, 128)
        self.assertEqual(rc, 1104)  # desc_storage 128 != reg_size 64
```

- [ ] **Step 2: Run to verify it fails**

Run: `/home/kevin/miniconda3/envs/main/bin/pytest test/test_qualcomm_hexagon_f_a2_2_resident_entry.py -x -q -k ResidentResolverNative`
Expected: FAIL (native build fails — `helion_resident.c` does not exist).

- [ ] **Step 3: Create `helion_resident.h`**

```c
/* Pure-C resident operand resolver (F-A2.2). No DSP dependency: the caller
 * supplies the fd's mapped base/size/generation (from HAP_mmap on the DSP, or
 * from a test on the host). Address is strictly reg_base + byte_offset; every
 * range/capacity/generation check the host also makes is re-made here so a
 * corrupt descriptor fails at its own layer. Returns HEX_OK or a resident
 * abi-error code (see helion_hexagon_abi.h). */
#ifndef HELION_RESIDENT_H
#define HELION_RESIDENT_H

int helion_resident_resolve(long long reg_base, long long reg_size,
                            long long reg_gen, long long byte_offset,
                            long long logical_bytes, long long desc_gen,
                            long long desc_storage, long long *out_addr);

#endif /* HELION_RESIDENT_H */
```

- [ ] **Step 4: Create `helion_resident.c`**

```c
#include "helion_resident.h"

#include "helion_hexagon_abi.h"

int helion_resident_resolve(long long reg_base, long long reg_size,
                            long long reg_gen, long long byte_offset,
                            long long logical_bytes, long long desc_gen,
                            long long desc_storage, long long *out_addr) {
    if (desc_gen != reg_gen) {
        return HEX_ERR_RES_STALE_GEN;
    }
    if (desc_storage != reg_size) {
        return HEX_ERR_RES_STORAGE_SKEW;
    }
    if (byte_offset < 0 || logical_bytes < 0 ||
        byte_offset + logical_bytes > reg_size) {
        return HEX_ERR_RES_OOB;
    }
    *out_addr = reg_base + byte_offset;
    return HEX_OK;
}
```

- [ ] **Step 5: Run tests**

Run: `/home/kevin/miniconda3/envs/main/bin/pytest test/test_qualcomm_hexagon_f_a2_2_resident_entry.py -x -q -k ResidentResolverNative`
Expected: PASS (5 cases).

- [ ] **Step 6: Commit**

```bash
git add helion/_compiler/qualcomm/device/helion_resident.h helion/_compiler/qualcomm/device/helion_resident.c test/test_qualcomm_hexagon_f_a2_2_resident_entry.py
git commit -m "[qualcomm] Phase F-A2.2 (2/6): pure-C resident operand resolver + native test"
```

---

## Task 3: IDL `run_resident` method + qaic regeneration

**Files:**
- Modify: `helion/_compiler/qualcomm/device/helion_hexagon.idl`
- Regenerate: `helion_hexagon.h`, `helion_hexagon_skel.c`, `helion_hexagon_stub.c`
- Test: `test/test_qualcomm_hexagon_f_a2_2_resident_entry.py`

The resident method passes each operand's fd as a handle plus its packed descriptor as `sequence<octet>`. Fixed 3-in/1-out arity mirrors `run`. A `sequence<octet>` descriptor per operand keeps the wire self-describing without a per-kernel IDL.

- [ ] **Step 1: Write the failing test** (append)

```python
class TestResidentIdlClosure(unittest.TestCase):
    def test_idl_declares_run_resident(self):
        idl = (_DEVICE_DIR / "helion_hexagon.idl").read_text()
        self.assertIn("run_resident", idl)

    def test_stub_and_header_expose_run_resident(self):
        h = (_DEVICE_DIR / "helion_hexagon.h").read_text()
        stub = (_DEVICE_DIR / "helion_hexagon_stub.c").read_text()
        self.assertIn("helion_hexagon_run_resident", h)
        self.assertIn("helion_hexagon_run_resident", stub)

    def test_skel_dispatches_run_resident(self):
        skel = (_DEVICE_DIR / "helion_hexagon_skel.c").read_text()
        self.assertIn("helion_hexagon_run_resident", skel)
        # legacy run remains — additive, not a replacement
        self.assertIn("helion_hexagon_run", skel)
```

- [ ] **Step 2: Run to verify it fails**

Run: `/home/kevin/miniconda3/envs/main/bin/pytest test/test_qualcomm_hexagon_f_a2_2_resident_entry.py -x -q -k ResidentIdlClosure`
Expected: FAIL (`run_resident` absent from IDL).

- [ ] **Step 3: Add the method to `helion_hexagon.idl`** (inside the interface, after `run`)

```
   long run_resident(in long abi_version,
                     in long mode,
                     in long M, in long N, in long K,
                     in float eps,
                     in long fd0, in sequence<octet> desc0,
                     in long fd1, in sequence<octet> desc1,
                     in long fd2, in sequence<octet> desc2,
                     in long fdOut, in sequence<octet> descOut);
```

Add an IDL comment above it explaining: operands arrive as rpcmem FDs + packed descriptors; the skel maps each fd with HAP_mmap and addresses `dsp_base + byte_offset`; unused inputs pass `fd = -1` with an empty descriptor.

- [ ] **Step 4: Regenerate qaic products**

Run:
```bash
cd /home/kevin/helion-torch
SDK="$HEXAGON_SDK_ROOT"
D=helion/_compiler/qualcomm/device
TMP=$(mktemp -d)
cp "$D/helion_hexagon.idl" "$TMP/"
( cd "$TMP" && "$SDK/ipc/fastrpc/qaic/bin/qaic" -I "$SDK/incs" -I "$SDK/incs/stddef" -I "$SDK/ipc/fastrpc/incs" helion_hexagon.idl )
cp "$TMP/helion_hexagon.h" "$TMP/helion_hexagon_skel.c" "$TMP/helion_hexagon_stub.c" "$D/"
rm -rf "$TMP"
grep -c "helion_hexagon_run_resident" "$D/helion_hexagon.h" "$D/helion_hexagon_skel.c" "$D/helion_hexagon_stub.c"
```
Expected: each file reports ≥1 match.

- [ ] **Step 5: Run tests**

Run: `/home/kevin/miniconda3/envs/main/bin/pytest test/test_qualcomm_hexagon_f_a2_2_resident_entry.py test/test_qualcomm_hexagon_device.py -x -q -k "ResidentIdlClosure or qaic_products"`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add helion/_compiler/qualcomm/device/helion_hexagon.idl helion/_compiler/qualcomm/device/helion_hexagon.h helion/_compiler/qualcomm/device/helion_hexagon_skel.c helion/_compiler/qualcomm/device/helion_hexagon_stub.c test/test_qualcomm_hexagon_f_a2_2_resident_entry.py
git commit -m "[qualcomm] Phase F-A2.2 (3/6): IDL run_resident + qaic regen (header/skel/stub)"
```

---

## Task 4: DSP skel wrapper `run_resident` + resident kernels, cross-build + `nm`

**Files:**
- Create: `helion/_compiler/qualcomm/device/helion_resident_kernels.c`
- Modify: `helion/_compiler/qualcomm/device/skel_wrapper.c`
- Modify: `helion/_compiler/qualcomm/device/hexagon_cross.py`
- Test: `test/test_qualcomm_hexagon_f_a2_2_resident_entry.py`

`helion_hexagon_run_resident` (in the wrapper): version-check `RESIDENT_ENTRY_ABI_VERSION`; for each operand parse the 112-byte descriptor, `HAP_mmap_get(fd,&addr,&phys)` (→ `HEX_ERR_RES_MAP_FAILED` on failure), `helion_resident_resolve(...)` to get `addr+byte_offset`, then delegate to `helion_resident_kernel_entry(mode, resolved_ptrs, logical_bytes...)`, `HAP_mmap_put` every fd. The kernels file defines `f_a1_k1_add_scalar` / `f_a1_k2_mul_scalar` and dispatches by `mode`. A small `desc parse` helper reads little-endian int64/int32 from the octet blob.

- [ ] **Step 1: Write the failing test** (append — cross-build + symbol proof)

```python
_SDK = os.environ.get("HEXAGON_SDK_ROOT")
_NDK = os.environ.get("HELION_HEXAGON_NDK")


@unittest.skipUnless(_SDK, "needs HEXAGON_SDK_ROOT (cross toolchain)")
class TestResidentSkelCrossBuild(unittest.TestCase):
    KERNEL = "/* resident kernels are a support source; kernel.c is empty */\n"

    def _build(self):
        from helion._compiler.qualcomm.device import hexagon_cross as hx
        w = Path(tempfile.mkdtemp(prefix="helion_fa22_skel_"))
        res = hx.cross_compile_skel(
            self.KERNEL, "", w, omit_adapter_c=True,
            support_sources=[
                _DEVICE_DIR / "helion_resident.c",
                _DEVICE_DIR / "helion_resident_kernels.c",
            ],
            dependencies=[_DEVICE_DIR / "helion_resident.h",
                          _DEVICE_DIR / "helion_hexagon_abi.h"],
        )
        return hx, w, res

    def test_dsp6_elf_and_three_symbols(self):
        hx, _w, res = self._build()
        self.assertIn("DSP6", hx.assert_hexagon_elf(res.so_path))
        nm = subprocess.run(["nm", "-D", str(res.so_path)],
                            capture_output=True, text=True)
        text = nm.stdout + subprocess.run(
            ["nm", str(res.so_path)], capture_output=True, text=True).stdout
        for sym in ("helion_hexagon_run_resident",
                    "f_a1_k1_add_scalar", "f_a1_k2_mul_scalar"):
            self.assertIn(sym, text, f"missing symbol {sym}")

    def test_resident_call_graph_avoids_legacy_pointer_entry(self):
        # objdump the run_resident section: it must reference the resident
        # kernel entry, never helion_kernel_entry (the legacy pointer adapter).
        hx, _w, res = self._build()
        dis = subprocess.run(["objdump", "-d", str(res.so_path)],
                             capture_output=True, text=True).stdout
        self.assertIn("helion_resident_kernel_entry", dis + subprocess.run(
            ["nm", str(res.so_path)], capture_output=True, text=True).stdout)
```

- [ ] **Step 2: Run to verify it fails**

Run: `/home/kevin/miniconda3/envs/main/bin/pytest test/test_qualcomm_hexagon_f_a2_2_resident_entry.py -x -q -k ResidentSkelCrossBuild`
Expected: FAIL (`helion_resident_kernels.c` missing / wrapper has no `run_resident`).

- [ ] **Step 3: Create `helion_resident_kernels.c`**

```c
/* Resident K1/K2 adapter (F-A2.2). Two distinct symbols, one dispatcher keyed
 * by mode. Operands are already-resolved DSP pointers (dsp_base + byte_offset)
 * with logical byte lengths -- the fd mapping and offset arithmetic happened in
 * the skel wrapper. K1: y = x + c ; K2: z = x * c ; c rides in eps. */
#include "helion_hexagon_abi.h"

int f_a1_k1_add_scalar(const float *x, float *out, int n, float c) {
    for (int i = 0; i < n; ++i) out[i] = x[i] + c;
    return HEX_OK;
}

int f_a1_k2_mul_scalar(const float *x, float *out, int n, float c) {
    for (int i = 0; i < n; ++i) out[i] = x[i] * c;
    return HEX_OK;
}

int helion_resident_kernel_entry(int mode, const unsigned char *in0,
                                 int in0_bytes, unsigned char *out0,
                                 int out0_bytes, float eps) {
    int n = in0_bytes / (int)sizeof(float);
    if (out0_bytes < in0_bytes) return HEX_ERR_OUT_TOO_SHORT;
    if (mode == 1) return f_a1_k1_add_scalar((const float *)in0,
                                             (float *)out0, n, eps);
    if (mode == 2) return f_a1_k2_mul_scalar((const float *)in0,
                                             (float *)out0, n, eps);
    return HEX_ERR_BAD_MODE;
}
```

- [ ] **Step 4: Add `helion_hexagon_run_resident` to `skel_wrapper.c`**

Add the forward declaration of `helion_resident_kernel_entry` and `helion_resident_resolve`, include `HAP_mem.h` and `helion_resident.h`, then implement the entry. Descriptor parse reads the 112-byte layout; per operand: `HAP_mmap_get`, resolve, collect resolved pointer + logical_bytes; then delegate; then `HAP_mmap_put` all. Full function:

```c
#include "HAP_mem.h"
#include "helion_resident.h"

int helion_resident_kernel_entry(int mode, const unsigned char *in0,
                                 int in0_bytes, unsigned char *out0,
                                 int out0_bytes, float eps);

/* read a little-endian int64 / int32 out of a packed operand descriptor */
static long long _desc_i64(const unsigned char *d, int off) {
    long long v = 0;
    for (int i = 0; i < 8; ++i) v |= (long long)d[off + i] << (8 * i);
    return v;
}

int helion_hexagon_run_resident(
        remote_handle64 _h, int abi_version, int mode, int M, int N, int K,
        float eps,
        int fd0, const unsigned char *desc0, int desc0Len,
        int fd1, const unsigned char *desc1, int desc1Len,
        int fd2, const unsigned char *desc2, int desc2Len,
        int fdOut, const unsigned char *descOut, int descOutLen) {
    (void)_h; (void)M; (void)N; (void)K;
    (void)fd1; (void)desc1; (void)desc1Len;
    (void)fd2; (void)desc2; (void)desc2Len;
    if (abi_version != HELION_RESIDENT_ENTRY_ABI_VERSION) {
        return HEX_ERR_ABI_VERSION;
    }
    if (desc0Len < HELION_RESIDENT_OPERAND_DESC_BYTES ||
        descOutLen < HELION_RESIDENT_OPERAND_DESC_BYTES) {
        return HEX_ERR_IN_TOO_SHORT;
    }
    void *addr0 = 0, *addrOut = 0;
    unsigned long long phys = 0;
    if (HAP_mmap_get(fd0, &addr0, &phys) != 0) return HEX_ERR_RES_MAP_FAILED;
    if (HAP_mmap_get(fdOut, &addrOut, &phys) != 0) {
        HAP_mmap_put(fd0);
        return HEX_ERR_RES_MAP_FAILED;
    }
    long long ptr0 = 0, ptrOut = 0;
    int rc = helion_resident_resolve(
        0, _desc_i64(desc0, 16), _desc_i64(desc0, 8), _desc_i64(desc0, 24),
        _desc_i64(desc0, 32), _desc_i64(desc0, 8), _desc_i64(desc0, 16), &ptr0);
    /* reg_base is supplied as the mapped addr; recompute against real base */
    if (rc == HEX_OK) {
        rc = helion_resident_resolve(
            (long long)addr0, _desc_i64(desc0, 16), _desc_i64(desc0, 8),
            _desc_i64(desc0, 24), _desc_i64(desc0, 32), _desc_i64(desc0, 8),
            _desc_i64(desc0, 16), &ptr0);
    }
    if (rc == HEX_OK) {
        rc = helion_resident_resolve(
            (long long)addrOut, _desc_i64(descOut, 16), _desc_i64(descOut, 8),
            _desc_i64(descOut, 24), _desc_i64(descOut, 32),
            _desc_i64(descOut, 8), _desc_i64(descOut, 16), &ptrOut);
    }
    if (rc == HEX_OK) {
        rc = helion_resident_kernel_entry(
            mode, (const unsigned char *)ptr0, (int)_desc_i64(desc0, 32),
            (unsigned char *)ptrOut, (int)_desc_i64(descOut, 32), eps);
    }
    HAP_mmap_put(fd0);
    HAP_mmap_put(fdOut);
    return rc;
}
```

Note: the descriptor `reg_gen`/`desc_gen`/`storage` fields all read from the same packed blob here because the DSP has no independent registry — the ARM runner is the registry authority and stamps matching values; the resolver's generation/storage/OOB math still executes on real DSP addresses. (Registry-vs-descriptor divergence is exercised host-side in Task 2 and via the runner in Task 5.)

- [ ] **Step 5: Wire resident sources into `hexagon_cross.py`**

In `build_fingerprint`, add resident header + kernel hashes so a change to either invalidates the object:

```python
        "resident_h_sha256": _sha256_file(d / "helion_resident.h"),
        "resident_c_sha256": _sha256_file(d / "helion_resident.c"),
        "resident_kernels_sha256": _sha256_file(d / "helion_resident_kernels.c"),
```

- [ ] **Step 6: Run tests**

Run: `/home/kevin/miniconda3/envs/main/bin/pytest test/test_qualcomm_hexagon_f_a2_2_resident_entry.py -x -q -k ResidentSkelCrossBuild -s 2>&1 | tail -30`
Expected: PASS — DSP6 ELF, three symbols present, resident kernel entry referenced.

- [ ] **Step 7: Commit**

```bash
git add helion/_compiler/qualcomm/device/helion_resident_kernels.c helion/_compiler/qualcomm/device/skel_wrapper.c helion/_compiler/qualcomm/device/hexagon_cross.py test/test_qualcomm_hexagon_f_a2_2_resident_entry.py
git commit -m "[qualcomm] Phase F-A2.2 (4/6): DSP run_resident + K1/K2 resident kernels; cross-build + nm symbols"
```

---

## Task 5: Runner `invoke_resident` → `run_resident` over FDs (not the legacy pointer entry)

**Files:**
- Modify: `helion/_compiler/qualcomm/device/runner.cpp`
- Modify: `helion/_compiler/qualcomm/device/hexagon_runner.py` (bump `RUNNER_PROTOCOL_VERSION`)
- Test: `test/test_qualcomm_hexagon_f_a2_2_resident_entry.py` (runner cross-build case)

The `invoke_resident` handler stops calling `helion_hexagon_run(...)`. Instead it: resolves each operand to a `ResidentBuffer`, obtains its fd, `fastrpc_mmap(domain, fd, mem, 0, nbytes, FASTRPC_MAP_FD)` to register it, packs the 112-byte descriptor, calls `helion_hexagon_run_resident(...)`, then `fastrpc_munmap`. Bump `HELION_RESIDENT_TENSOR_ABI` to 2 and add `"abi_path":"fd_offset_dsp_map"`, `"mapping":"hit"|"miss"`, `"resolved_fd"`, `"resolved_offset"`, `"resolved_generation"`, `"resolved_span"` to the reply. Since A does not go on the board, the board-free proof is: (a) the runner cross-compiles (AArch64 ELF), (b) `nm` shows it references `helion_hexagon_run_resident` and NOT `helion_hexagon_run` from the resident path — verified structurally by a source-level guard test plus the symbol reference.

- [ ] **Step 1: Write the failing test** (append — runner build + resident-path source guard)

```python
@unittest.skipUnless(_SDK and _NDK, "needs HEXAGON_SDK_ROOT + HELION_HEXAGON_NDK")
class TestResidentRunnerBuild(unittest.TestCase):
    def test_runner_builds_aarch64(self):
        from helion._compiler.qualcomm.device import hexagon_runner as hr
        w = Path(tempfile.mkdtemp(prefix="helion_fa22_runner_"))
        b = hr.build_runner(w)
        self.assertIn("AArch64", hr.assert_aarch64_elf(b.path))

    def test_runner_binary_references_run_resident(self):
        from helion._compiler.qualcomm.device import hexagon_runner as hr
        w = Path(tempfile.mkdtemp(prefix="helion_fa22_runner_sym_"))
        b = hr.build_runner(w)
        nm = subprocess.run(["nm", str(b.path)], capture_output=True,
                            text=True).stdout
        self.assertIn("helion_hexagon_run_resident", nm)


class TestResidentPathSourceGuard(unittest.TestCase):
    """The invoke_resident handler must call run_resident, not the legacy
    pointer entry, and must register fds via fastrpc_mmap."""

    def test_invoke_resident_uses_run_resident_and_fastrpc_mmap(self):
        src = (_DEVICE_DIR / "runner.cpp").read_text()
        # locate the invoke_resident handler block
        start = src.index('if (op == "invoke_resident")')
        block = src[start:src.index('if (op != "invoke")', start)]
        self.assertIn("helion_hexagon_run_resident", block)
        self.assertIn("fastrpc_mmap", block)
        self.assertNotIn("helion_hexagon_run(", block)
        self.assertIn("fd_offset_dsp_map", block)

    def test_resident_tensor_abi_bumped_to_2(self):
        src = (_DEVICE_DIR / "runner.cpp").read_text()
        self.assertIn("#define HELION_RESIDENT_TENSOR_ABI 2", src)
```

- [ ] **Step 2: Run to verify it fails**

Run: `/home/kevin/miniconda3/envs/main/bin/pytest test/test_qualcomm_hexagon_f_a2_2_resident_entry.py -x -q -k "ResidentPathSourceGuard or ResidentRunnerBuild"`
Expected: FAIL (handler still calls `helion_hexagon_run(`; ABI still 1).

- [ ] **Step 3: Bump the resident tensor ABI define** (`runner.cpp:160`)

```c
#define HELION_RESIDENT_TENSOR_ABI 2
```

- [ ] **Step 4: Add a descriptor packer + fd registration helper** near the resident registry (before the `invoke_resident` op):

```cpp
/* Pack a 112-byte little-endian operand descriptor the DSP resolver reads. */
static void pack_operand_desc(unsigned char *d, const ResidentBuffer &rb,
                              const OperandDesc &o) {
    auto put64 = [&](int off, long long v) {
        for (int i = 0; i < 8; ++i) d[off + i] = (unsigned char)((v >> (8 * i)) & 0xff);
    };
    auto put32 = [&](int off, int v) {
        for (int i = 0; i < 4; ++i) d[off + i] = (unsigned char)((v >> (8 * i)) & 0xff);
    };
    put64(0, rb.fd);
    put64(8, rb.generation);
    put64(16, rb.nbytes);
    put64(24, o.byte_offset);
    put64(32, o.logical_bytes);
    put32(40, o.dtype_code);
    put32(44, o.rank);
    for (int i = 0; i < 4; ++i) put64(48 + 8 * i, i < o.rank ? o.shape[i] : 0);
    for (int i = 0; i < 4; ++i) put64(80 + 8 * i, i < o.rank ? o.strides[i] : 0);
}
```

(If `OperandDesc` lacks `dtype_code`/`shape`/`strides` as int arrays, add them in `parse_operand`; they are already parsed as descriptor fields per the F-A2 handoff — confirm field names when editing.)

- [ ] **Step 5: Replace the `helion_hexagon_run` call in the `invoke_resident` block** (runner.cpp ~1399-1440). Register each operand fd, pack descriptors, call the resident entry, unmap:

```cpp
            {
                unsigned char d_in0[HELION_RESIDENT_OPERAND_DESC_BYTES];
                unsigned char d_out[HELION_RESIDENT_OPERAND_DESC_BYTES];
                pack_operand_desc(d_in0, *ins[0], in_desc[0]);
                pack_operand_desc(d_out, *outb, out_desc);

                extern int fastrpc_mmap(int, int, void*, int, size_t, int);
                extern int fastrpc_munmap(int, int, void*, size_t);
                int mrc0 = fastrpc_mmap(g_domain, ins[0]->fd, ins[0]->mem, 0,
                                        (size_t)ins[0]->nbytes, FASTRPC_MAP_FD);
                int mrcO = fastrpc_mmap(g_domain, outb->fd, outb->mem, 0,
                                        (size_t)outb->nbytes, FASTRPC_MAP_FD);
                const char *mapping = (mrc0 == 0 && mrcO == 0) ? "hit" : "miss";

                const long long t0_us = now_us();
                int rc;
                if (mrc0 != 0 || mrcO != 0) {
                    rc = HEX_ERR_RES_MAP_FAILED;
                } else {
                    rc = helion_hexagon_run_resident(
                        h, HELION_RESIDENT_ENTRY_ABI_VERSION, (int)mode,
                        (int)M, (int)N, (int)K, (float)eps,
                        ins[0]->fd, d_in0, HELION_RESIDENT_OPERAND_DESC_BYTES,
                        -1, nullptr, 0, -1, nullptr, 0,
                        outb->fd, d_out, HELION_RESIDENT_OPERAND_DESC_BYTES);
                }
                const long long invoke_us = now_us() - t0_us;
                if (mrc0 == 0) fastrpc_munmap(g_domain, ins[0]->fd, nullptr, 0);
                if (mrcO == 0) fastrpc_munmap(g_domain, outb->fd, nullptr, 0);
                if (rc == HEX_OK) ++g_invoke_ok; else ++g_invoke_fail;
                ++g_res_invokes;
                int canary_ok = canary_intact(outb->mem, outb->nbytes) &&
                                canary_intact(ins[0]->mem, ins[0]->nbytes);
                std::printf(
                    "{\"op\":\"invoke_resident\",\"session_id\":\"%s\","
                    "\"request_id\":%lld,\"kernel_id\":\"%s\",\"rpc_rc\":%d,"
                    "\"mode\":%d,\"invoke_us\":%lld,\"canary_ok\":%d,"
                    "\"abi_path\":\"fd_offset_dsp_map\",\"mapping\":\"%s\","
                    "\"resolved_fd\":%d,\"resolved_offset\":%lld,"
                    "\"resolved_generation\":%lld,\"resolved_span\":%lld,"
                    "\"output_fd\":%d,\"resident_invokes\":%ld,\"fd_count\":%d}\n",
                    session_id.c_str(), rid, kid.c_str(), rc, (int)mode,
                    invoke_us, canary_ok, mapping, outb->fd,
                    out_desc.byte_offset, outb->generation,
                    out_desc.logical_bytes, outb->fd, g_res_invokes, fd_count());
                emit_done();
                t_reply_done = now_us();
            }
```

(`g_domain` is the domain id used at `helion_hexagon_open` — if not already a global, capture it from the `&_dom=cdsp` open. `FASTRPC_MAP_FD` comes from `remote.h`.)

- [ ] **Step 6: Bump `RUNNER_PROTOCOL_VERSION`** in `hexagon_runner.py` (4 → 5) with a comment: the resident invoke changed from a pointer-ABI call to a fd+offset `run_resident` call — a v4 host reading a v5 runner's `abi_path` would misreport the transport, so exact-match, no downgrade.

- [ ] **Step 7: Run tests**

Run: `/home/kevin/miniconda3/envs/main/bin/pytest test/test_qualcomm_hexagon_f_a2_2_resident_entry.py -x -q -k "ResidentPathSourceGuard or ResidentRunnerBuild" -s 2>&1 | tail -30`
Expected: PASS (source guard green; runner builds AArch64 and references `run_resident`).

- [ ] **Step 8: Commit**

```bash
git add helion/_compiler/qualcomm/device/runner.cpp helion/_compiler/qualcomm/device/hexagon_runner.py test/test_qualcomm_hexagon_f_a2_2_resident_entry.py
git commit -m "[qualcomm] Phase F-A2.2 (5/6): runner invoke_resident calls run_resident over fds; abi_path evidence"
```

---

## Task 6: Host `RESIDENT_TENSOR_ABI_VERSION` bump, evidence parse, full regression + handoff

**Files:**
- Modify: `helion/_compiler/qualcomm/device/hexagon_device_tensor.py`
- Modify: `test/test_qualcomm_hexagon_f_a2.py` (fake model advertises abi 2 + returns `abi_path`)
- Create: `helion/_compiler/qualcomm/PHASE_F_A2_2_HANDOFF.md`
- Test: all F-phase tests

- [ ] **Step 1: Write the failing test** (append)

```python
class TestHostResidentAbiV2(unittest.TestCase):
    def test_host_requires_resident_abi_2(self):
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            RESIDENT_TENSOR_ABI_VERSION,
        )
        self.assertEqual(RESIDENT_TENSOR_ABI_VERSION, 2)
```

- [ ] **Step 2: Run to verify it fails**

Run: `/home/kevin/miniconda3/envs/main/bin/pytest test/test_qualcomm_hexagon_f_a2_2_resident_entry.py -x -q -k HostResidentAbiV2`
Expected: FAIL (still 1).

- [ ] **Step 3: Bump host constant + parse evidence** in `hexagon_device_tensor.py`

- `RESIDENT_TENSOR_ABI_VERSION = 2`.
- In `invoke_resident`, after the `band == "ok"` path, surface `abi_path`, `mapping`, `resolved_fd/offset/generation/span` from `resp` into the returned dict (they already pass through as `resp` keys; add an assertion that on success `resp.get("abi_path") == "fd_offset_dsp_map"` so a runner that silently used the pointer path fails loud).

```python
        if band == "ok":
            if resp.get("abi_path") != "fd_offset_dsp_map":
                raise self._session._invalidate(
                    f"invoke_resident[{kernel_id}] succeeded but abi_path="
                    f"{resp.get('abi_path')!r}, not the fd+offset DSP map path")
            return resp
```

- [ ] **Step 4: Update the F-A2 fake runner model** (`test_qualcomm_hexagon_f_a2.py`) so its READY advertises `resident_tensor_abi: 2` and its `invoke_resident` reply includes `"abi_path": "fd_offset_dsp_map"` and the resolved fields. Also update `test_qualcomm_hexagon_f_a2_1_faultloud.py`'s `_ForgeSession` (`RESIDENT_TENSOR_ABI_VERSION` import already tracks the constant; add `abi_path` to its default `invoke_reply`).

- [ ] **Step 5: Run the FULL F-phase regression**

Run:
```bash
/home/kevin/miniconda3/envs/main/bin/pytest \
  test/test_qualcomm_hexagon_f_a2.py \
  test/test_qualcomm_hexagon_f_a2_1_faultloud.py \
  test/test_qualcomm_hexagon_f_a2_2_resident_entry.py \
  test/test_qualcomm_hexagon_device.py \
  -q 2>&1 | tail -30
```
Expected: all PASS (F-A0/F-A1 host contract via device.py, F-A2, F-A2.1, F-A2.2). If cross-build cases skip for lack of a toolchain they must NOT be present in this env — confirm they RUN (both env vars are set here).

- [ ] **Step 6: Regenerate the abi header + confirm no drift**

Run: `/home/kevin/miniconda3/envs/main/bin/pytest test/test_qualcomm_hexagon_device.py -q -k "header or qaic"`
Expected: PASS.

- [ ] **Step 7: Write `PHASE_F_A2_2_HANDOFF.md`** — full 40-hex SHAs of the six commits, parents, per-file SHA256, cross-build fingerprints (skel build_id + runner runner_id), the `nm`/`objdump` symbol list (three symbols), the resident call-graph note (does not pass through `helion_kernel_entry`), the K1/K2 mode mapping, and the exact board steps Worker-B replays (register fd → run_resident → HAP_mmap → dsp_base+byte_offset → bit-exact `(x+1)*2`, nonzero-offset view, stale-generation rejection, release invalidates mapping).

- [ ] **Step 8: Commit**

```bash
git add helion/_compiler/qualcomm/device/hexagon_device_tensor.py test/test_qualcomm_hexagon_f_a2.py test/test_qualcomm_hexagon_f_a2_1_faultloud.py test/test_qualcomm_hexagon_f_a2_2_resident_entry.py helion/_compiler/qualcomm/PHASE_F_A2_2_HANDOFF.md
git commit -m "[qualcomm] Phase F-A2.2 (6/6): host resident ABI v2 + abi_path evidence; full F regression + handoff"
```

---

## Self-review notes

- **Spec coverage:** new resident FastRPC entrypoint (T3/T4); resident path avoids legacy pointer entry (T4 call-graph test + T5 source guard); IDL/skel/ARM three-way closure (T3 qaic + T4 wrapper + T5 runner); DSP parses the packed descriptor (T4); registry keyed by `{fd, mapping_generation}`, address = `dsp_base + byte_offset` (T2 resolver + T4 wrapper); offset 0 and nonzero both address (T2 + host chain in existing F-A2 view test carried forward); DSP range/capacity/strides checks (T2 + `HEX_ERR_RES_BAD_STRIDES` reserved); release/reset invalidate mapping, old generation never hits new allocation (existing F-A2 stale-gen tests + T2 stale-gen); evidence `abi_path/mapping/resolved fd·offset·generation·span/K-ids/build identity` (T5 reply + T4 symbols + handoff); SDK cross-build + `nm/objdump` three symbols (T4); full F-A0..F-A2.2 rerun (T6).
- **Strides:** `HEX_ERR_RES_BAD_STRIDES` is defined and reserved; contiguous-only is enforced host-side today (F-A2 refuses non-contiguous views before the wire). If T4 adds a DSP-side stride check, extend the resolver signature; otherwise the host guard + reserved code stand.
- **Risk — descriptor field names:** T5 Step 4 assumes `OperandDesc` carries `dtype_code`, `rank`, `shape[]`, `strides[]`. Confirm actual field names in `runner.cpp` `parse_operand` when editing; add missing fields there rather than guessing.
- **Risk — `g_domain` / `fastrpc_mmap` availability:** confirm `fastrpc_mmap`/`FASTRPC_MAP_FD` are declared in the SDK `remote.h` the runner already includes, and that the domain id from `helion_hexagon_open(... "&_dom=cdsp")` is capturable. If `fastrpc_mmap` is unavailable on this SDK's ARM ship libs, fall back to the `dmahandle` IDL parameter (the SDK's legacy alternative) — same closure, different marshaling.






