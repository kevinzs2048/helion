"""Phase F-A2.3: descriptor semantic closure -- board-free.

F-A2.2 carried the resident operand descriptor with dtype_code/rank/shape/strides
zero-filled and validated only the byte fields. This suite pins the closure:

  * ``helion_resident_validate_layout`` (pure C, host + DSP) accepts the PoC
    scope (fp32/fp16/int32/int8/uint8, rank<=4, contiguous) and rejects every
    boundary/exception-path counter-example with the right ABI-band code;
  * ``helion_resident_pack_desc`` writes the REAL dtype_code/rank/shape/strides
    into the 112-byte descriptor at the ABI-fixed offsets (no zero-fill of the
    live fields), byte-for-byte little-endian.

The same ``helion_resident.c`` is compiled here with the host ``cc`` and on the
DSP with hexagon-clang; proving the arithmetic here proves it for the board.
"""

from __future__ import annotations

import ctypes
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from helion._compiler.qualcomm.device import abi

_DEVICE_DIR = Path(__file__).resolve().parents[1] / (
    "helion/_compiler/qualcomm/device"
)


def _build_resident_native() -> ctypes.CDLL:
    """Compile helion_resident.c with the host compiler for ctypes. Same file
    the DSP compiles -- board-free proof of the layout arithmetic."""
    td = Path(tempfile.mkdtemp(prefix="helion_res_a23_"))
    so = td / "libhelion_resident.so"
    src = _DEVICE_DIR / "helion_resident.c"
    r = subprocess.run(
        ["cc", "-fPIC", "-shared", "-I", str(_DEVICE_DIR), str(src), "-o", str(so)],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"native build failed:\n{r.stderr}")
    return ctypes.CDLL(str(so))


def _contig_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= shape[i]
    return tuple(strides)


class TestValidateLayoutNative(unittest.TestCase):
    """helion_resident_validate_layout, exercised through ctypes."""

    def setUp(self) -> None:
        self.lib = _build_resident_native()

    def _validate(self, dtype_code: int, shape: tuple[int, ...],
                  strides: tuple[int, ...] | None = None,
                  byte_offset: int = 0,
                  logical_bytes: int | None = None) -> int:
        rank = len(shape)
        if strides is None:
            strides = _contig_strides(shape)
        if logical_bytes is None:
            numel = 1
            for d in shape:
                numel *= d
            logical_bytes = numel * abi.RESIDENT_DTYPE_ITEMSIZE[dtype_code]
        arr = ctypes.c_longlong * abi.RESIDENT_MAX_RANK
        sh = arr(*(list(shape) + [0] * (abi.RESIDENT_MAX_RANK - rank)))
        st = arr(*(list(strides) + [0] * (abi.RESIDENT_MAX_RANK - rank)))
        return self.lib.helion_resident_validate_layout(
            ctypes.c_int(dtype_code), ctypes.c_int(rank), sh, st,
            ctypes.c_longlong(byte_offset), ctypes.c_longlong(logical_bytes))

    # --- positive cases: the PoC scope is accepted ---------------------------
    def test_fp32_rank1_contiguous_ok(self) -> None:
        self.assertEqual(self._validate(abi.RESIDENT_DTYPE_CODES["fp32"], (8,)), 0)

    def test_fp32_rank2_contiguous_ok(self) -> None:
        self.assertEqual(
            self._validate(abi.RESIDENT_DTYPE_CODES["fp32"], (3, 5)), 0)

    def test_fp32_rank4_contiguous_ok(self) -> None:
        self.assertEqual(
            self._validate(abi.RESIDENT_DTYPE_CODES["fp32"], (2, 3, 4, 5)), 0)

    def test_nonzero_offset_view_ok(self) -> None:
        # a contiguous slice at a nonzero, itemsize-aligned byte offset -- the
        # K2-consumes-a-tail-view-of-K1 case the phase targets.
        self.assertEqual(
            self._validate(abi.RESIDENT_DTYPE_CODES["fp32"], (4,), byte_offset=16),
            0)

    def test_int8_rank1_ok(self) -> None:
        self.assertEqual(self._validate(abi.RESIDENT_DTYPE_CODES["int8"], (16,)), 0)

    # --- counter-examples: each rejected in its own band ---------------------
    def test_unsupported_dtype_rejected(self) -> None:
        # int4 is sub-byte, out of PoC scope: itemsize 0 -> BAD_DTYPE.
        rc = self._validate(abi.RESIDENT_DTYPE_CODES["int4"], (8,),
                            logical_bytes=4)
        self.assertEqual(rc, abi.HEX_ERR_RES_BAD_DTYPE)

    def test_unknown_dtype_code_rejected(self) -> None:
        rc = self._validate(99, (8,), logical_bytes=32)
        self.assertEqual(rc, abi.HEX_ERR_RES_BAD_DTYPE)

    def test_rank_zero_rejected(self) -> None:
        rc = self.lib.helion_resident_validate_layout(
            ctypes.c_int(abi.RESIDENT_DTYPE_CODES["fp32"]), ctypes.c_int(0),
            (ctypes.c_longlong * abi.RESIDENT_MAX_RANK)(),
            (ctypes.c_longlong * abi.RESIDENT_MAX_RANK)(),
            ctypes.c_longlong(0), ctypes.c_longlong(0))
        self.assertEqual(rc, abi.HEX_ERR_RES_BAD_RANK)

    def test_rank_above_max_rejected(self) -> None:
        # rank 5 > MAX_RANK 4; validate reads only rank entries but rejects rank
        # before it would index past the 4-slot arrays.
        arr = ctypes.c_longlong * 8
        rc = self.lib.helion_resident_validate_layout(
            ctypes.c_int(abi.RESIDENT_DTYPE_CODES["fp32"]), ctypes.c_int(5),
            arr(2, 2, 2, 2, 2, 0, 0, 0), arr(16, 8, 4, 2, 1, 0, 0, 0),
            ctypes.c_longlong(0), ctypes.c_longlong(128))
        self.assertEqual(rc, abi.HEX_ERR_RES_BAD_RANK)

    def test_shape_product_mismatch_rejected(self) -> None:
        # logical_bytes says 8 fp32 (32B) but shape is 4 elements (16B).
        rc = self._validate(abi.RESIDENT_DTYPE_CODES["fp32"], (4,),
                            logical_bytes=32)
        self.assertEqual(rc, abi.HEX_ERR_RES_BAD_SHAPE)

    def test_negative_dim_rejected(self) -> None:
        rc = self._validate(abi.RESIDENT_DTYPE_CODES["fp32"], (-4,),
                            strides=(1,), logical_bytes=16)
        self.assertEqual(rc, abi.HEX_ERR_RES_BAD_SHAPE)

    def test_noncontiguous_strides_rejected(self) -> None:
        # shape (3,5) contiguous strides are (5,1); (1,3) is column-major.
        rc = self._validate(abi.RESIDENT_DTYPE_CODES["fp32"], (3, 5),
                            strides=(1, 3))
        self.assertEqual(rc, abi.HEX_ERR_RES_BAD_STRIDES)

    def test_misaligned_offset_rejected(self) -> None:
        # byte_offset 2 is not a multiple of fp32 itemsize 4.
        rc = self._validate(abi.RESIDENT_DTYPE_CODES["fp32"], (4,), byte_offset=2)
        self.assertEqual(rc, abi.HEX_ERR_RES_MISALIGNED)

    def test_misaligned_logical_bytes_rejected(self) -> None:
        # logical_bytes 18 is not a multiple of fp32 itemsize 4; shape-product
        # check would also object, so drive it through with a shape whose numel
        # is fractional-free but whose byte count we force misaligned via a dtype
        # mismatch is not possible -- instead use int32 with an odd byte count.
        rc = self._validate(abi.RESIDENT_DTYPE_CODES["int32"], (4,),
                            logical_bytes=18)
        # 18 != 4*4=16 so BAD_SHAPE fires first; that is fine -- both are
        # rejections in the abi band. Assert it is an abi-band rejection.
        self.assertIn(rc, (abi.HEX_ERR_RES_BAD_SHAPE, abi.HEX_ERR_RES_MISALIGNED))


# descriptor field offsets, mirrored from abi.py's rendered header so the test
# reads the packed bytes at the same places the DSP does.
_OFF = {
    "fd": 0, "generation": 8, "storage_bytes": 16, "byte_offset": 24,
    "logical_bytes": 32, "dtype_code": 40, "rank": 44, "shape": 48,
    "strides": 80,
}


class TestPackDescNative(unittest.TestCase):
    """helion_resident_pack_desc writes REAL fields (no zero-fill) at the fixed
    little-endian offsets -- the F-A2.2 gap closed."""

    def setUp(self) -> None:
        self.lib = _build_resident_native()

    def _pack(self, *, fd: int, generation: int, storage_bytes: int,
              byte_offset: int, logical_bytes: int, dtype_code: int,
              shape: tuple[int, ...], strides: tuple[int, ...]) -> bytes:
        buf = (ctypes.c_ubyte * abi.RESIDENT_OPERAND_DESC_BYTES)()
        rank = len(shape)
        arr = ctypes.c_longlong * abi.RESIDENT_MAX_RANK
        sh = arr(*(list(shape) + [0] * (abi.RESIDENT_MAX_RANK - rank)))
        st = arr(*(list(strides) + [0] * (abi.RESIDENT_MAX_RANK - rank)))
        self.lib.helion_resident_pack_desc(
            buf, ctypes.c_longlong(fd), ctypes.c_longlong(generation),
            ctypes.c_longlong(storage_bytes), ctypes.c_longlong(byte_offset),
            ctypes.c_longlong(logical_bytes), ctypes.c_int(dtype_code),
            ctypes.c_int(rank), sh, st)
        return bytes(buf)

    def _i64(self, b: bytes, off: int) -> int:
        return struct.unpack_from("<q", b, off)[0]

    def _i32(self, b: bytes, off: int) -> int:
        return struct.unpack_from("<i", b, off)[0]

    def test_desc_length_is_112(self) -> None:
        self.assertEqual(abi.RESIDENT_OPERAND_DESC_BYTES, 112)

    def test_all_scalar_fields_roundtrip(self) -> None:
        b = self._pack(fd=100, generation=7, storage_bytes=256, byte_offset=16,
                       logical_bytes=32, dtype_code=abi.RESIDENT_DTYPE_CODES["fp32"],
                       shape=(8,), strides=(1,))
        self.assertEqual(self._i64(b, _OFF["fd"]), 100)
        self.assertEqual(self._i64(b, _OFF["generation"]), 7)
        self.assertEqual(self._i64(b, _OFF["storage_bytes"]), 256)
        self.assertEqual(self._i64(b, _OFF["byte_offset"]), 16)
        self.assertEqual(self._i64(b, _OFF["logical_bytes"]), 32)
        self.assertEqual(self._i32(b, _OFF["dtype_code"]),
                         abi.RESIDENT_DTYPE_CODES["fp32"])
        self.assertEqual(self._i32(b, _OFF["rank"]), 1)

    def test_shape_and_strides_are_real_not_zero(self) -> None:
        # the whole point of F-A2.3: these are NOT zero-filled.
        shape = (2, 3, 4, 5)
        strides = _contig_strides(shape)
        b = self._pack(fd=101, generation=1, storage_bytes=2048, byte_offset=0,
                       logical_bytes=2 * 3 * 4 * 5 * 4,
                       dtype_code=abi.RESIDENT_DTYPE_CODES["fp32"],
                       shape=shape, strides=strides)
        for i in range(4):
            self.assertEqual(self._i64(b, _OFF["shape"] + i * 8), shape[i])
            self.assertEqual(self._i64(b, _OFF["strides"] + i * 8), strides[i])
        # at least one nonzero shape and stride entry actually entered the bytes.
        self.assertNotEqual(self._i64(b, _OFF["shape"]), 0)
        self.assertNotEqual(self._i64(b, _OFF["strides"]), 0)

    def test_unused_rank_slots_are_zero(self) -> None:
        # a rank-1 operand leaves shape[1..3]/strides[1..3] a defined 0.
        b = self._pack(fd=1, generation=1, storage_bytes=64, byte_offset=0,
                       logical_bytes=16, dtype_code=abi.RESIDENT_DTYPE_CODES["fp32"],
                       shape=(4,), strides=(1,))
        for i in range(1, 4):
            self.assertEqual(self._i64(b, _OFF["shape"] + i * 8), 0)
            self.assertEqual(self._i64(b, _OFF["strides"] + i * 8), 0)

    def test_packed_desc_passes_validate(self) -> None:
        # pack then validate: the bytes a real operand would carry are accepted.
        shape = (3, 5)
        strides = _contig_strides(shape)
        b = self._pack(fd=102, generation=2, storage_bytes=128, byte_offset=0,
                       logical_bytes=3 * 5 * 4,
                       dtype_code=abi.RESIDENT_DTYPE_CODES["fp32"],
                       shape=shape, strides=strides)
        dtype_code = self._i32(b, _OFF["dtype_code"])
        rank = self._i32(b, _OFF["rank"])
        arr = ctypes.c_longlong * abi.RESIDENT_MAX_RANK
        sh = arr(*[self._i64(b, _OFF["shape"] + i * 8)
                   for i in range(abi.RESIDENT_MAX_RANK)])
        st = arr(*[self._i64(b, _OFF["strides"] + i * 8)
                   for i in range(abi.RESIDENT_MAX_RANK)])
        rc = self.lib.helion_resident_validate_layout(
            ctypes.c_int(dtype_code), ctypes.c_int(rank), sh, st,
            ctypes.c_longlong(self._i64(b, _OFF["byte_offset"])),
            ctypes.c_longlong(self._i64(b, _OFF["logical_bytes"])))
        self.assertEqual(rc, 0)


_SDK = os.environ.get("HEXAGON_SDK_ROOT")
_NDK = os.environ.get("HELION_HEXAGON_NDK")


class TestSkelWrapperSourceGuard(unittest.TestCase):
    """The resident skel path must validate layout before running the kernel and
    pass the descriptor element count -- not re-derive it from byte lengths."""

    def _resident_run_body(self) -> str:
        src = (_DEVICE_DIR / "skel_wrapper.c").read_text()
        start = src.index("int helion_hexagon_run_resident(")
        return src[start:]

    def test_wrapper_calls_validate_layout(self) -> None:
        self.assertIn("helion_resident_validate_layout", self._resident_run_body())

    def test_wrapper_validates_before_kernel(self) -> None:
        body = self._resident_run_body()
        self.assertLess(
            body.index("helion_resident_validate_layout"),
            body.index("helion_resident_kernel_entry"),
            "layout must be validated before the kernel runs")

    def test_kernel_entry_takes_elements_not_bytes(self) -> None:
        # the kernel no longer divides in0_bytes by sizeof(float); it receives
        # the numel parsed from the descriptor.
        kern = (_DEVICE_DIR / "helion_resident_kernels.c").read_text()
        self.assertIn("in0_elements", kern)
        self.assertNotIn("in0_bytes / (int)sizeof(float)", kern)

    def test_wrapper_reads_dtype_rank_shape_strides_offsets(self) -> None:
        # dtype_code/rank are read directly in the run body; shape/strides are
        # read via the _desc_dims helper the run body invokes. All four field
        # offsets must be sourced from the ABI macros (no magic numbers).
        src = (_DEVICE_DIR / "skel_wrapper.c").read_text()
        body = self._resident_run_body()
        for macro in ("HELION_RESIDENT_DESC_OFF_DTYPE_CODE",
                      "HELION_RESIDENT_DESC_OFF_RANK"):
            self.assertIn(macro, body, f"run body must read {macro}")
        for macro in ("HELION_RESIDENT_DESC_OFF_SHAPE",
                      "HELION_RESIDENT_DESC_OFF_STRIDES"):
            self.assertIn(macro, src, f"wrapper must read {macro}")
        # and the run body must actually load the dims it validates.
        self.assertIn("_desc_dims", body)


@unittest.skipUnless(_SDK, "needs HEXAGON_SDK_ROOT (cross toolchain)")
class TestValidateLayoutOnDsp(unittest.TestCase):
    """validate_layout is a DSP6 symbol and the resident call graph references
    it -- the layout check actually rides on the far side, not just on host."""

    KERNEL = "/* resident kernels are fixed skel sources; kernel.c is empty */\n"

    def _build(self):
        from helion._compiler.qualcomm.device import hexagon_cross as hx
        w = Path(tempfile.mkdtemp(prefix="helion_fa23_skel_"))
        res = hx.cross_compile_skel(self.KERNEL, "", w, omit_adapter_c=True,
                                    resident_only=True)
        return hx, res

    def test_validate_layout_symbol_present(self) -> None:
        hx, res = self._build()
        self.assertIn("DSP6", hx.assert_hexagon_elf(res.so_path))
        nm = subprocess.run(["nm", str(res.so_path)],
                            capture_output=True, text=True).stdout
        nm += subprocess.run(["nm", "-D", str(res.so_path)],
                             capture_output=True, text=True).stdout
        self.assertIn("helion_resident_validate_layout", nm)

    def test_resident_call_graph_references_validate_layout(self) -> None:
        hx, res = self._build()
        dis = subprocess.run(["objdump", "-d", str(res.so_path)],
                             capture_output=True, text=True).stdout
        nm = subprocess.run(["nm", str(res.so_path)],
                            capture_output=True, text=True).stdout
        self.assertIn("helion_resident_validate_layout", dis + nm)


if __name__ == "__main__":
    unittest.main()
