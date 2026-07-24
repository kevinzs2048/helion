"""Phase F-A3.8: storage copy-coherency state machine -- board-free.

B's real-board F-B4.3 finding ``persistent_mapping_copy_coherence_missing``
(SMOKE_FAIL, A-side): F-A3.7 maps a storage fd at ``buffer_alloc`` -- BEFORE
``buffer_copy_h2d`` writes the real bytes -- and both copy ops are plain host
memcpy (``b64_decode`` into ``rb.mem`` on H2D, ``b64_encode`` out of ``rb.mem``
on D2H) with NO DSP cache maintenance. Under alloc-time mapping the DSP reads a
stale/incoherent backing (F-A3.6 mapped at invoke, AFTER H2D, so it never hit
this). K1 ``pre_bias`` diverged, final output not bit-exact.

The fix is an explicit per-storage consistency state machine with SDK cache
maintenance at the copy boundaries -- NOT a per-invoke re-mmap (that would
regress the F-A3.7 perf win). The boundaries:

  | boundary        | must hold                                   |
  |-----------------|---------------------------------------------|
  | after H2D memcpy| host write visible to DSP (host->device)    |
  | after DSP write | device-side content marked updated          |
  | before D2H read | host sees latest DSP content (device->host) |
  | K1 -> K2        | device-only, NO host sync                   |
  | alias view      | shares one storage consistency state        |

SDK REALITY (verified against the installed Hexagon SDK 6.5.0.0, not assumed).
There is NO host-side per-range cache-sync function: ``rpcmem.h`` exports only
``rpcmem_init/deinit/alloc/alloc2/alloc_def/free/to_fd`` and the ARM host RPC
library (``libcdsprpc.so``) exports only ``rpcmem_alloc/alloc2/free/to_fd`` +
``fastrpc_mmap`` -- no ``rpcmem_sync_cache`` / ``RPCMEM_SYNC_*`` exists. The
SDK further documents that a persistent ``FASTRPC_MAP_FD`` mapping (what F-A3.7
holds across invokes) leaves the "user responsible for maintenance of CPU and
DSP caches". The SDK-supported host mechanism for coherency WITHOUT a per-call
sync is therefore the allocation cache flag: the resident buffers are allocated
``RPCMEM_FLAG_UNCACHED`` (== 0), so a host memcpy at the H2D boundary is
immediately DSP-visible and a host read at the D2H boundary sees the latest DSP
content -- coherency by construction, which is exactly why no per-range host
sync API is offered. The state machine itself is a PURE C header
``helion_resident_coherency.h`` (no fastrpc/rpcmem dependency): the runner
supplies the boundary hooks (which, under the uncached alloc, verify a live
backing and are satisfied-by-construction), so the machine is unit-testable
off-board. This is the RED suite; it drives the header + hooks that the GREEN
step supplies.

Fixed ledger the machine must produce over a Q8 activation micro-pipeline:
1 host->device sync per activation H2D, 1 device->host sync per final D2H,
0 K1->K2 sync.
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
_COH_H = _DEVICE_DIR / "helion_resident_coherency.h"

_COH_MAX = 64  # HELION_RESIDENT_COHERENCY_MAX (distinct storages per session)


# --------------------------------------------------------------------------
# ctypes mirror of the header's structs (little-endian, natural alignment)
# --------------------------------------------------------------------------
class _CohEntry(ctypes.Structure):
    _fields_ = [
        ("fd", ctypes.c_longlong),
        ("generation", ctypes.c_longlong),
        ("storage_bytes", ctypes.c_longlong),
        ("host_dirty", ctypes.c_int),
        ("device_dirty", ctypes.c_int),
    ]


class _Coh(ctypes.Structure):
    _fields_ = [
        ("entries", _CohEntry * _COH_MAX),
        ("n_entries", ctypes.c_int),
        # machine ledger
        ("n_h2d_sync", ctypes.c_longlong),
        ("n_d2h_sync", ctypes.c_longlong),
        ("n_device_marks", ctypes.c_longlong),
        ("last_h2d_offset", ctypes.c_longlong),
        ("last_h2d_span", ctypes.c_longlong),
        ("last_d2h_offset", ctypes.c_longlong),
        ("last_d2h_span", ctypes.c_longlong),
    ]


# int sync_fn(void *ctx, long long fd, long long offset, long long span)
_SYNC_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_longlong,
                            ctypes.c_longlong, ctypes.c_longlong)

_SHIM_C = """
#define HELION_RESIDENT_COHERENCY_IMPL
#include "helion_resident_coherency.h"

void hc_init(helion_resident_coherency *c) {
    helion_resident_coherency_init(c);
}
int hc_find(const helion_resident_coherency *c, long long fd) {
    return helion_resident_coherency_find(c, fd);
}
int hc_register(helion_resident_coherency *c, long long fd, long long gen,
                long long storage) {
    return helion_resident_coherency_register(c, fd, gen, storage);
}
int hc_note_h2d(helion_resident_coherency *c, long long fd, long long off,
                long long span, helion_resident_coherency_sync_fn flush,
                void *ctx) {
    return helion_resident_coherency_note_h2d_write(c, fd, off, span, flush,
                                                    ctx);
}
int hc_note_dev(helion_resident_coherency *c, long long fd) {
    return helion_resident_coherency_note_device_write(c, fd);
}
int hc_note_d2h(helion_resident_coherency *c, long long fd, long long off,
                long long span,
                helion_resident_coherency_sync_fn invalidate, void *ctx) {
    return helion_resident_coherency_note_d2h_read(c, fd, off, span,
                                                   invalidate, ctx);
}
int hc_release(helion_resident_coherency *c, long long fd) {
    return helion_resident_coherency_release(c, fd);
}
void hc_reset(helion_resident_coherency *c) {
    helion_resident_coherency_reset(c);
}
"""


def _build_coh_lib() -> ctypes.CDLL:
    td = Path(tempfile.mkdtemp(prefix="helion_f_a3_8_coh_"))
    shim = td / "coh_shim.c"
    shim.write_text(_SHIM_C)
    so = td / "libcoh.so"
    r = subprocess.run(
        ["cc", "-std=c11", "-fPIC", "-shared",
         "-I", str(_DEVICE_DIR), str(shim), "-o", str(so)],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"coherency shim build failed:\n{r.stderr}")
    lib = ctypes.CDLL(str(so))
    lib.hc_init.restype = None
    lib.hc_init.argtypes = [ctypes.POINTER(_Coh)]
    lib.hc_find.restype = ctypes.c_int
    lib.hc_find.argtypes = [ctypes.POINTER(_Coh), ctypes.c_longlong]
    lib.hc_register.restype = ctypes.c_int
    lib.hc_register.argtypes = [ctypes.POINTER(_Coh), ctypes.c_longlong,
                                ctypes.c_longlong, ctypes.c_longlong]
    lib.hc_note_h2d.restype = ctypes.c_int
    lib.hc_note_h2d.argtypes = [ctypes.POINTER(_Coh), ctypes.c_longlong,
                                ctypes.c_longlong, ctypes.c_longlong,
                                _SYNC_FN, ctypes.c_void_p]
    lib.hc_note_dev.restype = ctypes.c_int
    lib.hc_note_dev.argtypes = [ctypes.POINTER(_Coh), ctypes.c_longlong]
    lib.hc_note_d2h.restype = ctypes.c_int
    lib.hc_note_d2h.argtypes = [ctypes.POINTER(_Coh), ctypes.c_longlong,
                                ctypes.c_longlong, ctypes.c_longlong,
                                _SYNC_FN, ctypes.c_void_p]
    lib.hc_release.restype = ctypes.c_int
    lib.hc_release.argtypes = [ctypes.POINTER(_Coh), ctypes.c_longlong]
    lib.hc_reset.restype = None
    lib.hc_reset.argtypes = [ctypes.POINTER(_Coh)]
    return lib


class _Machine:
    """Drives the coherency machine with recording sync stubs."""

    _lib = None

    @classmethod
    def lib(cls):
        if cls._lib is None:
            cls._lib = _build_coh_lib()
        return cls._lib

    def __init__(self):
        self.c = _Coh()
        self.lib().hc_init(ctypes.byref(self.c))
        # recorded (fd, offset, span) in call order, per direction
        self.flushes: list[tuple[int, int, int]] = []
        self.invalidates: list[tuple[int, int, int]] = []
        self._fail_flush = False
        self._fail_invalidate = False

        def _flush(_ctx, fd, off, span):
            self.flushes.append((fd, off, span))
            return -1 if self._fail_flush else 0

        def _invalidate(_ctx, fd, off, span):
            self.invalidates.append((fd, off, span))
            return -1 if self._fail_invalidate else 0

        self._flush_cb = _SYNC_FN(_flush)
        self._inval_cb = _SYNC_FN(_invalidate)

    def register(self, fd, gen, storage):
        return self.lib().hc_register(ctypes.byref(self.c), fd, gen, storage)

    def find(self, fd):
        return self.lib().hc_find(ctypes.byref(self.c), fd)

    def entry(self, fd):
        idx = self.find(fd)
        assert idx >= 0, fd
        return self.c.entries[idx]

    def h2d(self, fd, off, span):
        return self.lib().hc_note_h2d(ctypes.byref(self.c), fd, off, span,
                                      self._flush_cb, None)

    def device_write(self, fd):
        return self.lib().hc_note_dev(ctypes.byref(self.c), fd)

    def d2h(self, fd, off, span):
        return self.lib().hc_note_d2h(ctypes.byref(self.c), fd, off, span,
                                      self._inval_cb, None)

    def release(self, fd):
        return self.lib().hc_release(ctypes.byref(self.c), fd)

    def reset(self):
        self.lib().hc_reset(ctypes.byref(self.c))


class TestCoherencyRegister(unittest.TestCase):
    def setUp(self):
        self.m = _Machine()

    def test_register_starts_clean(self):
        self.assertEqual(self.m.register(10, 1, 4096), abi.HEX_OK)
        e = self.m.entry(10)
        self.assertEqual(e.host_dirty, 0)
        self.assertEqual(e.device_dirty, 0)
        self.assertEqual(e.storage_bytes, 4096)
        self.assertEqual(self.m.c.n_entries, 1)

    def test_register_is_idempotent_same_identity(self):
        self.assertEqual(self.m.register(10, 1, 4096), abi.HEX_OK)
        # a second register of the SAME (fd, gen, storage) is a no-op HIT --
        # the buffer_alloc registry already guarantees single mapping.
        self.assertEqual(self.m.register(10, 1, 4096), abi.HEX_OK)
        self.assertEqual(self.m.c.n_entries, 1)

    def test_register_conflicting_generation_rejects(self):
        self.assertEqual(self.m.register(10, 1, 4096), abi.HEX_OK)
        self.assertEqual(self.m.register(10, 2, 4096),
                         abi.HEX_ERR_RES_STALE_GEN)
        self.assertEqual(self.m.c.n_entries, 1)

    def test_register_conflicting_storage_rejects(self):
        self.assertEqual(self.m.register(10, 1, 4096), abi.HEX_OK)
        self.assertEqual(self.m.register(10, 1, 2048),
                         abi.HEX_ERR_RES_STORAGE_SKEW)
        self.assertEqual(self.m.c.n_entries, 1)


class TestCoherencyH2D(unittest.TestCase):
    """After the H2D memcpy the machine flushes host->device once over the
    written range and leaves the storage NOT host_dirty."""

    def setUp(self):
        self.m = _Machine()
        self.m.register(10, 1, 4096)

    def test_h2d_flushes_host_to_device_over_span(self):
        self.assertEqual(self.m.h2d(10, 0, 4096), abi.HEX_OK)
        self.assertEqual(self.m.flushes, [(10, 0, 4096)])
        self.assertEqual(self.m.c.n_h2d_sync, 1)
        e = self.m.entry(10)
        self.assertEqual(e.host_dirty, 0)  # write made visible

    def test_h2d_records_actual_offset_and_span(self):
        self.assertEqual(self.m.h2d(10, 256, 512), abi.HEX_OK)
        self.assertEqual(self.m.flushes, [(10, 256, 512)])
        self.assertEqual(self.m.c.last_h2d_offset, 256)
        self.assertEqual(self.m.c.last_h2d_span, 512)

    def test_h2d_unknown_fd_rejects(self):
        self.assertEqual(self.m.h2d(999, 0, 16), abi.HEX_ERR_RES_UNKNOWN_FD)
        self.assertEqual(self.m.flushes, [])

    def test_h2d_out_of_bounds_rejects(self):
        # offset+span beyond storage must not flush a bogus range
        self.assertNotEqual(self.m.h2d(10, 4000, 512), abi.HEX_OK)
        self.assertEqual(self.m.flushes, [])

    def test_h2d_sync_failure_surfaces(self):
        self.m._fail_flush = True
        rc = self.m.h2d(10, 0, 4096)
        self.assertNotEqual(rc, abi.HEX_OK)
        # the range was attempted; a failed sync must NOT clear host_dirty
        self.assertEqual(self.m.flushes, [(10, 0, 4096)])


class TestCoherencyDeviceWrite(unittest.TestCase):
    """A DSP write marks the storage device_dirty and does NO host sync -- the
    K1->K2 hand-off stays device-only."""

    def setUp(self):
        self.m = _Machine()
        self.m.register(13, 1, 256)

    def test_device_write_marks_device_dirty_no_sync(self):
        self.assertEqual(self.m.device_write(13), abi.HEX_OK)
        e = self.m.entry(13)
        self.assertEqual(e.device_dirty, 1)
        self.assertEqual(self.m.c.n_device_marks, 1)
        # marking is NOT a sync -- neither direction fired
        self.assertEqual(self.m.flushes, [])
        self.assertEqual(self.m.invalidates, [])
        self.assertEqual(self.m.c.n_h2d_sync, 0)
        self.assertEqual(self.m.c.n_d2h_sync, 0)

    def test_device_write_unknown_fd_rejects(self):
        self.assertEqual(self.m.device_write(999),
                         abi.HEX_ERR_RES_UNKNOWN_FD)


class TestCoherencyD2H(unittest.TestCase):
    """Before the D2H read the machine invalidates device->host once over the
    read range when the storage is device_dirty, and clears device_dirty."""

    def setUp(self):
        self.m = _Machine()
        self.m.register(13, 1, 256)

    def test_d2h_after_device_write_invalidates_once(self):
        self.m.device_write(13)
        self.assertEqual(self.m.d2h(13, 0, 256), abi.HEX_OK)
        self.assertEqual(self.m.invalidates, [(13, 0, 256)])
        self.assertEqual(self.m.c.n_d2h_sync, 1)
        e = self.m.entry(13)
        self.assertEqual(e.device_dirty, 0)  # host now sees latest

    def test_d2h_records_actual_offset_and_span(self):
        self.m.device_write(13)
        self.assertEqual(self.m.d2h(13, 64, 128), abi.HEX_OK)
        self.assertEqual(self.m.invalidates, [(13, 64, 128)])
        self.assertEqual(self.m.c.last_d2h_offset, 64)
        self.assertEqual(self.m.c.last_d2h_span, 128)

    def test_d2h_without_device_write_does_not_invalidate(self):
        # never written by the device -> nothing to pull back; a spurious
        # invalidate would be wasted maintenance (and could drop a pending
        # host write). No device_dirty => no sync.
        self.assertEqual(self.m.d2h(13, 0, 256), abi.HEX_OK)
        self.assertEqual(self.m.invalidates, [])
        self.assertEqual(self.m.c.n_d2h_sync, 0)

    def test_d2h_unknown_fd_rejects(self):
        self.assertEqual(self.m.d2h(999, 0, 16), abi.HEX_ERR_RES_UNKNOWN_FD)
        self.assertEqual(self.m.invalidates, [])

    def test_d2h_out_of_bounds_rejects(self):
        self.m.device_write(13)
        self.assertNotEqual(self.m.d2h(13, 200, 128), abi.HEX_OK)
        self.assertEqual(self.m.invalidates, [])


class TestCoherencyAliasSharesState(unittest.TestCase):
    """Two views of one allocation carry the SAME fd, so they share one
    consistency entry -- a device write via one view is seen by a D2H read via
    the other."""

    def setUp(self):
        self.m = _Machine()
        self.m.register(10, 1, 4096)

    def test_alias_shares_one_entry(self):
        # a second "register" of the same fd (an aliasing view) must not add a
        # second entry
        self.assertEqual(self.m.register(10, 1, 4096), abi.HEX_OK)
        self.assertEqual(self.m.c.n_entries, 1)

    def test_device_write_via_one_view_seen_by_d2h_via_other(self):
        # view A writes on the device; view B reads back -- one shared state,
        # so the D2H (view B, different offset) still invalidates and clears.
        self.m.device_write(10)                 # view A, whole storage
        self.assertEqual(self.m.d2h(10, 2048, 1024), abi.HEX_OK)  # view B slice
        self.assertEqual(self.m.invalidates, [(10, 2048, 1024)])
        self.assertEqual(self.m.entry(10).device_dirty, 0)


class TestCoherencyLifecycleClears(unittest.TestCase):
    """release / reset drop the consistency state so a fresh generation starts
    clean; a new generation after reset is not confused with the old."""

    def setUp(self):
        self.m = _Machine()

    def test_release_drops_entry(self):
        self.m.register(10, 1, 4096)
        self.m.device_write(10)
        self.assertEqual(self.m.release(10), abi.HEX_OK)
        self.assertEqual(self.m.c.n_entries, 0)
        self.assertEqual(self.m.find(10), -1)

    def test_release_unknown_fd_rejects(self):
        self.assertEqual(self.m.release(999), abi.HEX_ERR_RES_UNKNOWN_FD)

    def test_reset_clears_all(self):
        self.m.register(10, 1, 4096)
        self.m.register(11, 1, 8192)
        self.m.device_write(10)
        self.m.reset()
        self.assertEqual(self.m.c.n_entries, 0)

    def test_generation_change_after_reset_starts_clean(self):
        self.m.register(10, 1, 4096)
        self.m.device_write(10)
        self.m.reset()
        # fd 10 reused in a new generation -- fresh clean state
        self.assertEqual(self.m.register(10, 2, 4096), abi.HEX_OK)
        e = self.m.entry(10)
        self.assertEqual(e.device_dirty, 0)
        self.assertEqual(e.generation, 2)


class TestCoherencyFixedChainLedger(unittest.TestCase):
    """The end-to-end Q8 activation micro-pipeline produces the fixed ledger:
    1 host->device per activation H2D, 1 device->host per final D2H, 0 K1->K2
    sync."""

    def test_k1_k2_chain_ledger(self):
        m = _Machine()
        # resident storages: act (in, fd 10), weight/blob (fd 11), qparam view
        # of act (fd 10 alias), k1 output == k2 input (fd 20), k2 output (fd 21)
        m.register(10, 1, 4096)   # activation
        m.register(11, 1, 8192)   # weight blob (static)
        m.register(20, 1, 1024)   # K1 out / K2 in (device-resident)
        m.register(21, 1, 256)    # K2 out (final)

        # H2D: activation + weight loaded from host (2 H2D writes)
        self.assertEqual(m.h2d(10, 0, 4096), abi.HEX_OK)
        self.assertEqual(m.h2d(11, 0, 8192), abi.HEX_OK)

        # K1 runs: reads act+weight, writes fd 20 (device-only)
        self.assertEqual(m.device_write(20), abi.HEX_OK)
        # K2 runs: reads fd 20 (K1->K2, NO host sync), writes fd 21
        self.assertEqual(m.device_write(21), abi.HEX_OK)

        # D2H: final output fd 21 read back to host (1 D2H read)
        self.assertEqual(m.d2h(21, 0, 256), abi.HEX_OK)

        # LEDGER: exactly 2 host->device (the 2 H2D), 1 device->host (final
        # D2H), and ZERO sync between K1 and K2 (fd 20 never synced to host).
        self.assertEqual(m.c.n_h2d_sync, 2)
        self.assertEqual(m.c.n_d2h_sync, 1)
        # fd 20 (K1->K2 hand-off) is device_dirty but NEVER invalidated:
        self.assertEqual(m.entry(20).device_dirty, 1)
        self.assertEqual([f for f, _o, _s in m.invalidates], [21])
        # per activation H2D exactly one flush; nothing flushed the K1->K2 buf
        self.assertEqual([f for f, _o, _s in m.flushes], [10, 11])


class TestCoherencyHeaderExists(unittest.TestCase):
    def test_header_exists(self):
        self.assertTrue(_COH_H.exists(), _COH_H)

    def test_header_documents_sdk_coherency_basis(self):
        # the header must name the REAL SDK mechanism so the coherency claim is
        # auditable (not a bare msync / fence, and not a nonexistent sync call).
        # SDK 6.5.0.0 has NO host per-range sync API; the coherency basis is the
        # uncached rpcmem allocation flag.
        src = _COH_H.read_text()
        self.assertIn("RPCMEM_FLAG_UNCACHED", src)
        self.assertIn("uncached", src.lower())
        # and it must NOT claim the primitive that does not exist in this SDK
        self.assertNotIn("rpcmem_sync_cache", src)
        self.assertNotIn("RPCMEM_SYNC_START", src)
        self.assertNotIn("RPCMEM_SYNC_END", src)


class TestRunnerWiresCoherency(unittest.TestCase):
    """runner.cpp must drive the coherency machine at the copy boundaries:
    flush host->device AFTER the H2D memcpy, invalidate device->host BEFORE the
    D2H read, mark device_dirty on a successful invoke output, and NEVER add a
    K1<->K2 host sync or a re-mmap on the invoke hot path."""

    def _runner_src(self) -> str:
        return (_DEVICE_DIR / "runner.cpp").read_text()

    def _block(self, op: str) -> str:
        src = self._runner_src()
        s = src.index('if (op == "%s")' % op)
        # each op block runs until the next top-level `if (op == ...` / the
        # `if (op != "invoke")` terminal guard
        nxt = src.find('if (op == "', s + 1)
        alt = src.find('if (op != "invoke")', s + 1)
        e = min(x for x in (nxt, alt) if x > 0)
        return src[s:e]

    def test_runner_includes_coherency_header(self):
        self.assertIn("helion_resident_coherency.h", self._runner_src())

    def test_h2d_flushes_host_to_device_after_write(self):
        block = self._block("buffer_copy_h2d")
        # the flush must be driven by the coherency machine, after the decode
        self.assertIn("helion_resident_coherency_note_h2d_write", block)

    def test_d2h_invalidates_device_to_host_before_read(self):
        block = self._block("buffer_copy_d2h")
        self.assertIn("helion_resident_coherency_note_d2h_read", block)

    def test_invoke_marks_device_write_no_host_sync(self):
        block = self._block("invoke_resident")
        # the output fd is marked device_dirty on a successful invoke
        self.assertIn("helion_resident_coherency_note_device_write", block)
        # but the hot path must NOT sync host<->device, and must NOT re-mmap
        self.assertNotIn("rpcmem_sync_cache", block)
        self.assertNotIn("fastrpc_mmap", block)
        self.assertNotIn("fastrpc_munmap", block)

    def test_resident_alloc_is_uncached_for_coherency(self):
        # SDK 6.5.0.0 offers no host per-range cache-sync; the resident buffers
        # that stay FASTRPC_MAP_FD-mapped across invokes are allocated UNCACHED
        # so H2D/D2H host memcpys are coherent with the DSP by construction.
        src = self._runner_src()
        # the single resident alloc chokepoint (rpc_alloc) must allocate uncached
        s = src.index("unsigned char *rpc_alloc(int bytes)")
        e = src.index("}", s)
        rpc_alloc = src[s:e]
        self.assertIn("RPCMEM_FLAG_UNCACHED", rpc_alloc)
        # and the runner must NOT call the nonexistent per-range sync primitive
        self.assertNotIn("rpcmem_sync_cache", src)
        self.assertNotIn("RPCMEM_SYNC_START", src)
        self.assertNotIn("RPCMEM_SYNC_END", src)


if __name__ == "__main__":
    unittest.main()
