"""Phase F-A2.2: the resident tensor path gets a genuine FastRPC entrypoint that
carries rpcmem FDs + packed operand descriptors, maps them on the DSP, and
addresses operands strictly as ``dsp_base + byte_offset`` -- never through the
legacy pointer ``helion_hexagon_run``.

Board-free. The fd->address mapping is the thin shim Worker-B validates on
silicon; the resolver arithmetic, the IDL/skel/ARM three-way closure, the
cross-build, and the symbol/call-graph evidence are all proven here.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from helion._compiler.qualcomm.device import abi

_DEVICE_DIR = Path(__file__).resolve().parents[1] / \
    "helion/_compiler/qualcomm/device"


class TestResidentEntrypointABI(unittest.TestCase):
    def test_resident_abi_version_is_3(self):
        # F-A3 bumped the resident-entry contract to v3 (it now consumes
        # in0/in1/in2 + M/N/K). The tensor-transport handshake below is a
        # separate version and stays at 2.
        self.assertEqual(abi.RESIDENT_ENTRY_ABI_VERSION, 3)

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
        self.assertIn("HELION_RESIDENT_ENTRY_ABI_VERSION 3", h)
        self.assertIn("HELION_RESIDENT_OPERAND_DESC_BYTES 112", h)
        self.assertIn("HEX_ERR_RES_MAP_FAILED", h)


class TestHostResidentAbiV2(unittest.TestCase):
    def test_host_requires_resident_abi_2(self):
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            RESIDENT_TENSOR_ABI_VERSION,
        )
        self.assertEqual(RESIDENT_TENSOR_ABI_VERSION, 2)

    def test_rc0_without_abi_path_marker_invalidates_session(self):
        # counter-example: a runner returns success but did NOT travel the
        # FD+offset DSP-map path (marker absent). The host must not record that
        # as a valid resident result -- it invalidates the session.
        from helion._compiler.qualcomm.device import abi as abi_mod
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            DeviceTensorDesc,
            HexagonDeviceContext,
            RESIDENT_TENSOR_ABI_VERSION,
        )
        from helion._compiler.qualcomm.hexagon_device import (
            SessionInvalidatedError,
        )

        class _NoMarkerSession:
            # a BOARD session (is_board=True) that returns rc=0 WITHOUT the
            # DSP-sourced marker: the counter-example the board gate must reject.
            is_board = True

            def __init__(self):
                self.ready = {"resident_tensor_abi": RESIDENT_TENSOR_ABI_VERSION}
                self.invalidated = None
                self._fd = 900

            def _invalidate(self, why):
                self.invalidated = why
                return SessionInvalidatedError("session", 0, why)

            def _request(self, payload, timeout):
                op = payload["op"]
                if op == "buffer_alloc":
                    fd = self._fd
                    self._fd += 1
                    return {"allocation_id": "r0", "fd": fd,
                            "nbytes": payload["nbytes"]}
                if op == "invoke_resident":
                    return {"rpc_rc": abi_mod.HEX_OK}  # no abi_path marker
                raise AssertionError(op)

        session = _NoMarkerSession()
        ctx = HexagonDeviceContext(session)
        storage = ctx.buffer_alloc(16)
        storage.incref()
        d = DeviceTensorDesc(
            fd=storage.fd, byte_offset=0, storage_bytes=storage.nbytes,
            logical_bytes=16, dtype="fp32", rank=1, shape=(4,), strides=(1,),
            mapping_generation=ctx.mapping_generation)
        with self.assertRaises(SessionInvalidatedError):
            ctx.invoke_resident("f_a1_k1_add_scalar", [d], d, mode=1)
        self.assertIsNotNone(session.invalidated)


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

    def _resolve(self, reg_base, reg_size, reg_gen, byte_offset, logical_bytes,
                 desc_gen, desc_storage):
        # int helion_resident_resolve(long long reg_base,long long reg_size,
        #   long long reg_gen,long long byte_offset,long long logical_bytes,
        #   long long desc_gen,long long desc_storage,long long* out_addr)
        out = ctypes.c_longlong(0)
        rc = self.lib.helion_resident_resolve(
            ctypes.c_longlong(reg_base), ctypes.c_longlong(reg_size),
            ctypes.c_longlong(reg_gen), ctypes.c_longlong(byte_offset),
            ctypes.c_longlong(logical_bytes), ctypes.c_longlong(desc_gen),
            ctypes.c_longlong(desc_storage), ctypes.byref(out))
        return rc, out.value

    def test_offset_zero_addresses_base(self):
        rc, addr = self._resolve(0x10000, 64, 7, 0, 16, 7, 64)
        self.assertEqual(rc, 0)  # HEX_OK
        self.assertEqual(addr, 0x10000)

    def test_nonzero_offset_addresses_base_plus_offset(self):
        rc, addr = self._resolve(0x10000, 64, 7, 8, 16, 7, 64)
        self.assertEqual(rc, 0)
        self.assertEqual(addr, 0x10000 + 8)

    def test_stale_generation_rejected(self):
        rc, _ = self._resolve(0x10000, 64, 7, 0, 16, 6, 64)
        self.assertEqual(rc, 1102)  # HEX_ERR_RES_STALE_GEN

    def test_out_of_bounds_rejected(self):
        rc, _ = self._resolve(0x10000, 64, 7, 56, 16, 7, 64)
        self.assertEqual(rc, 1103)  # 56+16 > 64

    def test_storage_skew_rejected(self):
        rc, _ = self._resolve(0x10000, 64, 7, 0, 16, 7, 128)
        self.assertEqual(rc, 1104)  # desc_storage 128 != reg_size 64


_SDK = os.environ.get("HEXAGON_SDK_ROOT")
_NDK = os.environ.get("HELION_HEXAGON_NDK")


@unittest.skipUnless(_SDK, "needs HEXAGON_SDK_ROOT (cross toolchain)")
class TestResidentSkelCrossBuild(unittest.TestCase):
    """The skel cross-compiles to a DSP6 object exposing the resident
    entrypoint and both resident kernel symbols; the resident path references
    the resident kernel entry, not the legacy pointer adapter."""

    KERNEL = "/* resident kernels are fixed skel sources; kernel.c is empty */\n"

    def _build(self):
        from helion._compiler.qualcomm.device import hexagon_cross as hx
        w = Path(tempfile.mkdtemp(prefix="helion_fa22_skel_"))
        res = hx.cross_compile_skel(self.KERNEL, "", w, omit_adapter_c=True,
                                    resident_only=True)
        return hx, w, res

    def test_dsp6_elf_and_three_symbols(self):
        hx, _w, res = self._build()
        self.assertIn("DSP6", hx.assert_hexagon_elf(res.so_path))
        nm = subprocess.run(["nm", str(res.so_path)],
                            capture_output=True, text=True).stdout
        nm += subprocess.run(["nm", "-D", str(res.so_path)],
                             capture_output=True, text=True).stdout
        for sym in ("helion_hexagon_run_resident",
                    "f_a1_k1_add_scalar", "f_a1_k2_mul_scalar"):
            self.assertIn(sym, nm, f"missing symbol {sym}")

    def test_resident_call_graph_references_resident_kernel_entry(self):
        hx, _w, res = self._build()
        dis = subprocess.run(["objdump", "-d", str(res.so_path)],
                             capture_output=True, text=True).stdout
        nm = subprocess.run(["nm", str(res.so_path)],
                            capture_output=True, text=True).stdout
        self.assertIn("helion_resident_kernel_entry", dis + nm)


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
    """The invoke_resident handler must call run_resident, register fds via
    fastrpc_mmap, and NOT call the legacy pointer entry."""

    def _invoke_resident_block(self):
        src = (_DEVICE_DIR / "runner.cpp").read_text()
        start = src.index('if (op == "invoke_resident")')
        return src[start:src.index('if (op != "invoke")', start)]

    def test_invoke_resident_uses_run_resident_and_fastrpc_mmap(self):
        block = self._invoke_resident_block()
        self.assertIn("helion_hexagon_run_resident", block)
        # SUPERSEDED BY F-A3.7: the fd is still registered via fastrpc_mmap, but
        # the map/unmap lifecycle moved OUT of this hot path into the persistent
        # registry (mapped once at buffer_alloc, out of the measurement window).
        # The invoke block now does a map-HIT lookup only; fastrpc_mmap lives at
        # the registry map hook, still present in the runner TU.
        src = (_DEVICE_DIR / "runner.cpp").read_text()
        self.assertIn("fastrpc_mmap", src)
        self.assertIn("helion_resident_registry_lookup", block)
        self.assertNotIn("helion_hexagon_run(", block)
        self.assertIn("fd_offset_dsp_map", block)

    def test_resident_tensor_abi_bumped_to_2(self):
        src = (_DEVICE_DIR / "runner.cpp").read_text()
        self.assertIn("#define HELION_RESIDENT_TENSOR_ABI 2", src)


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
        # legacy run remains -- additive, not a replacement
        self.assertIn("helion_hexagon_run", skel)


if __name__ == "__main__":
    unittest.main()
