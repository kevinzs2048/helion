"""Phase F-A3.9: DSP-side cache maintenance (K3) -- board-free.

B's C1-C6 silicon matrix decided the consistency gate: neither the map ORDER
(F-A3.7 map-count) nor the allocation cache FLAG (F-A3.8 uncached) is a
sufficient condition for K1 bit-exactness. The ONLY fully-passing mechanism is
K3: DSP-side cache maintenance in the resident invoke path --

    before the kernel READS an input : invalidate DCache over its range
    after  the kernel WRITES output  : flush/writeback DCache over its range

using the SDK-official DSP primitive ``qurt_mem_cache_clean(addr, size, op,
QURT_MEM_DCACHE)`` (rtos/qurt/computev73/include/qurt/qurt_memory.h). Ops:
INVALIDATE before read, FLUSH after write (verified present in the installed
Hexagon SDK 6.5.0.0, v73 target). There is NO host-side per-range sync API, so
the maintenance MUST run on the DSP -- the uncached alloc flag (F-A3.8) is NOT a
correctness proof and is not relied on here.

This is a PURE C header ``helion_resident_cache_maint.h`` (no fastrpc / rpcmem /
qurt / DSP dependency): the range aggregation + cache-line alignment + strict
op-ordering are unit-testable off-board. The skel wrapper binds one op hook
(``qurt_mem_cache_clean`` on-board, a recorder in these tests) and calls the
layer at the input-invalidate and output-flush seams around the dispatch. The
op codes are header-local (INVALIDATE / FLUSH / FLUSH_INVALIDATE); the ONLY new
ABI error is ``HEX_ERR_RES_CACHE_MAINT`` in the resident-only 1100 band, so
legacy identity is untouched and the wire layout (112B desc / 192B evidence) is
unchanged -- resident ABI stays v3.

Invariants this suite pins:
- ops issued in strict order: input-invalidate(s) -> [kernel] -> output-flush;
- an input-invalidate is INVALIDATE only (never FLUSH); output is FLUSH only;
- alias views into ONE storage (act + qparam in the 776B envelope) merge into a
  single 64B-aligned invalidate range; distinct fds never cross-merge;
- ranges are 64B aligned (start rounded down, end rounded up);
- a cache-maint op failure returns HEX_ERR_RES_CACHE_MAINT (never HEX_OK) and
  stops -- the kernel result is never reported as success on maint failure;
- a logical range exceeding storage is HEX_ERR_RES_OOB, no op issued;
- K1 (513): act+qparam merge, blob separate -> flush pre-bias out;
  K2 (514): invalidate pre-bias + bias -> flush final out;
- the ledger counts DSP cache ops (n_invalidate / n_flush) -- these are DSP
  maintenance, NOT host<->device syncs (a separate ledger from F-A3.8).

RED: the header + abi.HEX_ERR_RES_CACHE_MAINT do not exist yet; this suite
drives them.
"""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path

from helion._compiler.qualcomm.device import abi

_DEVICE_DIR = Path(__file__).resolve().parents[1] / (
    "helion/_compiler/qualcomm/device")
_CM_H = _DEVICE_DIR / "helion_resident_cache_maint.h"

_LEDGER_MAX = 16  # HELION_RESIDENT_CACHE_LEDGER_MAX
_LINE = 64  # SDK DCache maintenance alignment used on this board (bytes)

# header-local op codes (map to QURT_MEM_CACHE_* on the DSP seam)
_OP_INVALIDATE = 1
_OP_FLUSH = 2
_OP_FLUSH_INVALIDATE = 3


# --------------------------------------------------------------------------
# ctypes mirrors of the header structs (little-endian, natural alignment)
# --------------------------------------------------------------------------
class _Range(ctypes.Structure):
    _fields_ = [
        ("fd", ctypes.c_longlong),
        ("addr", ctypes.c_longlong),        # resolved dsp addr = base + offset
        ("byte_offset", ctypes.c_longlong),  # offset within storage (OOB check)
        ("span", ctypes.c_longlong),         # logical bytes
        ("storage_bytes", ctypes.c_longlong),
    ]


class _LedgerEntry(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_int),
        ("addr", ctypes.c_longlong),  # aligned start actually maintained
        ("size", ctypes.c_longlong),  # aligned size actually maintained
    ]


class _Ledger(ctypes.Structure):
    _fields_ = [
        ("entries", _LedgerEntry * _LEDGER_MAX),
        ("n", ctypes.c_int),
        ("n_invalidate", ctypes.c_longlong),
        ("n_flush", ctypes.c_longlong),
    ]


# int op_fn(void *ctx, long long addr, long long size, int op)
_OP_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_longlong,
                          ctypes.c_longlong, ctypes.c_int)

_SHIM_C = """
#define HELION_RESIDENT_CACHE_MAINT_IMPL
#include "helion_resident_cache_maint.h"

void cm_ledger_init(helion_resident_cache_ledger *l) {
    helion_resident_cache_ledger_init(l);
}
int cm_invalidate_inputs(const helion_resident_cache_range *ranges, int n,
                         long long line,
                         helion_resident_cache_op_fn op_fn, void *ctx,
                         helion_resident_cache_ledger *l) {
    return helion_resident_cache_invalidate_inputs(ranges, n, line, op_fn, ctx,
                                                    l);
}
int cm_flush_output(long long fd, long long addr, long long byte_offset,
                    long long span, long long storage_bytes, long long line,
                    helion_resident_cache_op_fn op_fn, void *ctx,
                    helion_resident_cache_ledger *l) {
    return helion_resident_cache_flush_output(fd, addr, byte_offset, span,
                                              storage_bytes, line, op_fn, ctx,
                                              l);
}
"""


def _build_cm_lib() -> ctypes.CDLL:
    td = Path(tempfile.mkdtemp(prefix="helion_f_a3_9_cm_"))
    shim = td / "cm_shim.c"
    shim.write_text(_SHIM_C)
    so = td / "libcm.so"
    r = subprocess.run(
        ["cc", "-std=c11", "-fPIC", "-shared",
         "-I", str(_DEVICE_DIR), str(shim), "-o", str(so)],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"cache-maint shim build failed:\n{r.stderr}")
    lib = ctypes.CDLL(str(so))
    lib.cm_ledger_init.restype = None
    lib.cm_ledger_init.argtypes = [ctypes.POINTER(_Ledger)]
    lib.cm_invalidate_inputs.restype = ctypes.c_int
    lib.cm_invalidate_inputs.argtypes = [
        ctypes.POINTER(_Range), ctypes.c_int, ctypes.c_longlong, _OP_FN,
        ctypes.c_void_p, ctypes.POINTER(_Ledger)]
    lib.cm_flush_output.restype = ctypes.c_int
    lib.cm_flush_output.argtypes = [
        ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong,
        ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong, _OP_FN,
        ctypes.c_void_p, ctypes.POINTER(_Ledger)]
    return lib


class _Maint:
    """Drives the cache-maint layer with a recording op hook."""

    _lib = None

    @classmethod
    def lib(cls):
        if cls._lib is None:
            cls._lib = _build_cm_lib()
        return cls._lib

    def __init__(self):
        self.l = _Ledger()
        self.lib().cm_ledger_init(ctypes.byref(self.l))
        # recorded (addr, size, op) in call order
        self.ops: list[tuple[int, int, int]] = []
        self._fail_after = -1  # index at which the hook starts failing

        def _op(_ctx, addr, size, op):
            i = len(self.ops)
            self.ops.append((addr, size, op))
            return -1 if (self._fail_after >= 0 and i >= self._fail_after) else 0

        self._op_cb = _OP_FN(_op)

    def fail_from(self, i):
        self._fail_after = i

    def invalidate_inputs(self, ranges, line=_LINE):
        arr = (_Range * len(ranges))(*ranges)
        return self.lib().cm_invalidate_inputs(
            arr, len(ranges), line, self._op_cb, None, ctypes.byref(self.l))

    def flush_output(self, fd, addr, byte_offset, span, storage_bytes,
                     line=_LINE):
        return self.lib().cm_flush_output(
            fd, addr, byte_offset, span, storage_bytes, line, self._op_cb,
            None, ctypes.byref(self.l))


def _r(fd, addr, byte_offset, span, storage_bytes):
    return _Range(fd, addr, byte_offset, span, storage_bytes)


# --------------------------------------------------------------------------
# 1. the new resident-only ABI error code
# --------------------------------------------------------------------------
class TestCacheMaintErrorCode(unittest.TestCase):
    def test_error_code_exists_in_resident_band(self):
        # resident-only 1100 band, NOT the legacy 1000-1006 range -> legacy
        # identity untouched.
        self.assertEqual(abi.HEX_ERR_RES_CACHE_MAINT, 1111)
        self.assertTrue(1100 <= abi.HEX_ERR_RES_CACHE_MAINT <= 1199)

    def test_error_code_is_abi_error_band(self):
        # a cache-maint failure is an abi_error (kernel result invalid), not a
        # kernel status: the host raises rather than trusting the output.
        self.assertEqual(abi.rc_band(abi.HEX_ERR_RES_CACHE_MAINT), "abi_error")

    def test_error_code_distinct_from_map_failed(self):
        # NOT overloaded onto HEX_ERR_RES_MAP_FAILED -- a maint failure is a
        # distinct outcome from a mapping failure.
        self.assertNotEqual(abi.HEX_ERR_RES_CACHE_MAINT,
                            abi.HEX_ERR_RES_MAP_FAILED)

    def test_error_code_rendered_into_header(self):
        header = abi.render_c_header()
        self.assertIn("HEX_ERR_RES_CACHE_MAINT", header)
        self.assertIn("1111", header)

    def test_checked_in_header_matches_source(self):
        # the same renderer-vs-file guard the other resident codes live under.
        on_disk = (_DEVICE_DIR / "helion_hexagon_abi.h").read_text()
        self.assertEqual(on_disk, abi.render_c_header())


# --------------------------------------------------------------------------
# 2. input invalidate: op kind, alignment, merge, order, failure
# --------------------------------------------------------------------------
class TestInvalidateInputs(unittest.TestCase):
    def setUp(self):
        self.m = _Maint()

    def test_single_input_one_invalidate(self):
        rc = self.m.invalidate_inputs([_r(20, 0x1000, 0, 512, 4096)])
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(len(self.m.ops), 1)
        addr, size, op = self.m.ops[0]
        self.assertEqual(op, _OP_INVALIDATE)
        self.assertEqual(self.m.l.n_invalidate, 1)
        self.assertEqual(self.m.l.n_flush, 0)

    def test_invalidate_never_flushes(self):
        self.m.invalidate_inputs([_r(20, 0x1000, 0, 512, 4096),
                                  _r(21, 0x2000, 0, 256, 4096)])
        for _addr, _size, op in self.m.ops:
            self.assertEqual(op, _OP_INVALIDATE)
        self.assertEqual(self.m.l.n_flush, 0)

    def test_range_is_64b_aligned(self):
        # offset 100, span 24 -> aligned [64, 128) : start floored, end ceiled.
        rc = self.m.invalidate_inputs([_r(20, 0x1000 + 100, 100, 24, 4096)])
        self.assertEqual(rc, abi.HEX_OK)
        addr, size, _op = self.m.ops[0]
        self.assertEqual(addr % _LINE, 0)
        self.assertEqual(size % _LINE, 0)
        # aligned window must cover the whole logical range
        self.assertLessEqual(addr, 0x1000 + 100)
        self.assertGreaterEqual(addr + size, 0x1000 + 124)

    def test_act_and_qparam_same_fd_merge_to_one(self):
        # the 776B activation envelope: act [0,768) + qparam [768,776) share ONE
        # fd -> a single merged 64B-aligned invalidate.
        base = 0x40000
        rc = self.m.invalidate_inputs([
            _r(20, base + 0, 0, 768, 776),
            _r(20, base + 768, 768, 8, 776),
        ])
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(len(self.m.ops), 1)
        addr, size, op = self.m.ops[0]
        self.assertEqual(op, _OP_INVALIDATE)
        self.assertEqual(addr % _LINE, 0)
        self.assertEqual(size % _LINE, 0)
        # one merged window spans the whole envelope [0, 776)
        self.assertLessEqual(addr, base)
        self.assertGreaterEqual(addr + size, base + 776)
        self.assertEqual(self.m.l.n_invalidate, 1)

    def test_distinct_fds_never_cross_merge(self):
        # act envelope (fd 20) + packed blob (fd 21): two storages, two ops even
        # if addresses were adjacent.
        rc = self.m.invalidate_inputs([
            _r(20, 0x1000, 0, 64, 4096),
            _r(21, 0x1040, 0, 64, 4096),
        ])
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(len(self.m.ops), 2)
        self.assertEqual(self.m.l.n_invalidate, 2)

    def test_oob_range_rejected_no_op(self):
        # logical [offset, offset+span) beyond storage -> OOB, nothing issued.
        rc = self.m.invalidate_inputs([_r(20, 0x1000, 4000, 512, 4096)])
        self.assertEqual(rc, abi.HEX_ERR_RES_OOB)
        self.assertEqual(len(self.m.ops), 0)

    def test_negative_span_rejected(self):
        rc = self.m.invalidate_inputs([_r(20, 0x1000, 0, -1, 4096)])
        self.assertEqual(rc, abi.HEX_ERR_RES_OOB)
        self.assertEqual(len(self.m.ops), 0)

    def test_hook_failure_returns_cache_maint_error(self):
        self.m.fail_from(0)
        rc = self.m.invalidate_inputs([_r(20, 0x1000, 0, 512, 4096)])
        self.assertEqual(rc, abi.HEX_ERR_RES_CACHE_MAINT)

    def test_hook_failure_midway_stops(self):
        # two distinct fds; the SECOND op fails -> stop, report maint error.
        self.m.fail_from(1)
        rc = self.m.invalidate_inputs([
            _r(20, 0x1000, 0, 64, 4096),
            _r(21, 0x2000, 0, 64, 4096),
            _r(22, 0x3000, 0, 64, 4096),
        ])
        self.assertEqual(rc, abi.HEX_ERR_RES_CACHE_MAINT)
        self.assertEqual(len(self.m.ops), 2)  # third never attempted


# --------------------------------------------------------------------------
# 3. output flush: op kind, alignment, failure
# --------------------------------------------------------------------------
class TestFlushOutput(unittest.TestCase):
    def setUp(self):
        self.m = _Maint()

    def test_flush_issues_flush_op(self):
        rc = self.m.flush_output(21, 0x8000, 0, 3072, 4096)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(len(self.m.ops), 1)
        addr, size, op = self.m.ops[0]
        self.assertEqual(op, _OP_FLUSH)
        self.assertEqual(self.m.l.n_flush, 1)
        self.assertEqual(self.m.l.n_invalidate, 0)

    def test_flush_is_64b_aligned(self):
        rc = self.m.flush_output(21, 0x8000 + 12, 12, 100, 4096)
        self.assertEqual(rc, abi.HEX_OK)
        addr, size, _op = self.m.ops[0]
        self.assertEqual(addr % _LINE, 0)
        self.assertEqual(size % _LINE, 0)
        self.assertLessEqual(addr, 0x8000 + 12)
        self.assertGreaterEqual(addr + size, 0x8000 + 112)

    def test_flush_oob_rejected(self):
        rc = self.m.flush_output(21, 0x8000, 4000, 512, 4096)
        self.assertEqual(rc, abi.HEX_ERR_RES_OOB)
        self.assertEqual(len(self.m.ops), 0)

    def test_flush_hook_failure(self):
        self.m.fail_from(0)
        rc = self.m.flush_output(21, 0x8000, 0, 3072, 4096)
        self.assertEqual(rc, abi.HEX_ERR_RES_CACHE_MAINT)


# --------------------------------------------------------------------------
# 4. strict order: input-invalidate(s) -> [kernel] -> output-flush
# --------------------------------------------------------------------------
class TestOrderInvariant(unittest.TestCase):
    def setUp(self):
        self.m = _Maint()

    def test_all_invalidates_precede_flush(self):
        # drive the two seams in wrapper order; the shared ledger must show
        # every INVALIDATE before the single FLUSH.
        rc = self.m.invalidate_inputs([
            _r(20, 0x1000, 0, 768, 776),
            _r(20, 0x1300, 768, 8, 776),
            _r(21, 0x9000, 0, 4096, 4096),
        ])
        self.assertEqual(rc, abi.HEX_OK)
        n_inval = len(self.m.ops)
        rc = self.m.flush_output(22, 0xA000, 0, 3072, 4096)
        self.assertEqual(rc, abi.HEX_OK)
        ops = [op for _a, _s, op in self.m.ops]
        self.assertTrue(all(op == _OP_INVALIDATE for op in ops[:n_inval]))
        self.assertEqual(ops[-1], _OP_FLUSH)
        self.assertEqual(self.m.l.n_flush, 1)


# --------------------------------------------------------------------------
# 5. K1 (513) / K2 (514) operand shapes, alias, shared storage
# --------------------------------------------------------------------------
class TestKernelShapes(unittest.TestCase):
    def setUp(self):
        self.m = _Maint()

    def test_k1_act_qparam_merge_blob_separate(self):
        # K1: in0 act + in2 qparam in the 776B envelope (fd 20), in1 packed blob
        # (fd 21). -> 2 invalidate windows (envelope merged, blob separate).
        base = 0x50000
        rc = self.m.invalidate_inputs([
            _r(20, base + 0, 0, 768, 776),      # in0 activation
            _r(21, 0x60000, 0, 8192, 8192),     # in1 packed blob
            _r(20, base + 768, 768, 8, 776),    # in2 qparam (alias of fd 20)
        ])
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(self.m.l.n_invalidate, 2)

    def test_k1_output_flush(self):
        # K1 writes pre-bias fd 22 -> flush it (device-resident for K2).
        rc = self.m.flush_output(22, 0x70000, 0, 3072, 3072)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(self.m.l.n_flush, 1)
        self.assertEqual(self.m.ops[0][2], _OP_FLUSH)

    def test_k2_invalidate_prebias_and_bias(self):
        # K2: in0 pre-bias (fd 22, K1's output, by reference) + in1 bias (fd 23)
        # -> 2 invalidate windows.
        rc = self.m.invalidate_inputs([
            _r(22, 0x70000, 0, 3072, 3072),  # pre-bias from K1
            _r(23, 0x80000, 0, 3072, 3072),  # bias
        ])
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(self.m.l.n_invalidate, 2)

    def test_input_output_shared_storage_alias(self):
        # an in-place operand: input range and output range in the SAME fd. The
        # input invalidate and the output flush are SEPARATE ops (read before,
        # write after) -- they must not collapse into one.
        rc = self.m.invalidate_inputs([_r(30, 0x90000, 0, 1024, 4096)])
        self.assertEqual(rc, abi.HEX_OK)
        rc = self.m.flush_output(30, 0x90000, 0, 1024, 4096)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(self.m.l.n_invalidate, 1)
        self.assertEqual(self.m.l.n_flush, 1)
        self.assertEqual(self.m.ops[0][2], _OP_INVALIDATE)
        self.assertEqual(self.m.ops[1][2], _OP_FLUSH)


if __name__ == "__main__":
    unittest.main()
