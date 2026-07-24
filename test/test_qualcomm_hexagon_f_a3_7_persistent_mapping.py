"""Phase F-A3.7: persistent resident FD mapping lifecycle -- board-free.

F-A3.6 deduped the FastRPC registrations WITHIN one ``invoke_resident`` (each
unique ``(fd, generation)`` mapped once per invoke), and B's real board proved
FD dedup + bit-exact + residency ledger correct -- but the frozen perf trial
was ``NO_PROMOTE`` because every invoke still paid ``fastrpc_mmap`` +
``fastrpc_munmap`` on the hot path.

F-A3.7 moves the registration lifecycle OUT of the per-invoke hot path into a
persistent session/context registry:

* each resident storage is mapped **at most once**, out of the measurement
  window (at ``buffer_alloc``/explicit prepare), never inside ``invoke_resident``;
* ``invoke_resident`` does descriptor validation + a **map-HIT lookup only** --
  zero ``fastrpc_mmap``/``fastrpc_munmap`` in the warm window;
* ``buffer_release`` unmaps a storage exactly once; ``context_reset``/``close``
  unmap every storage and clear the table;
* aliasing views of one allocation share the single mapping (offset/span differ);
* a stale generation or inconsistent storage is an explicit failure (never a
  transparent rebuild);
* a mid-prepare map failure rolls back every mapping that ``prepare`` performed
  (resources zeroed), and the kernel never runs.

The registry is a pure C header ``helion_resident_map_registry.h`` (it reuses
the frozen ``helion_resident_map_plan.h`` for operand dedup + consistency), so
it is unit-testable off-board with no fastrpc/DSP dependency. The runner
supplies the real map/unmap via function-pointer hooks.

This suite pins the machine gate B froze for F-A3.7:
* out-of-window register at most once per storage;
* warm window: map calls == 0, unmap calls == 0, lookup miss == 0;
* release/reset -> mapping count 0;
* alias shares one mapping;
* generation / storage identity mismatch -> explicit reject;
* mid-prepare failure -> full rollback, resources zeroed.

A structural check pins that ``runner.cpp`` prepares out-of-window and that
``invoke_resident`` no longer calls ``fastrpc_mmap`` on the hot path.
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
_REGISTRY_H = _DEVICE_DIR / "helion_resident_map_registry.h"

_MAX = 4          # HELION_RESIDENT_MAP_MAX_OPERANDS (operands per invoke)
_REG_MAX = 64     # HELION_RESIDENT_REGISTRY_MAX (distinct storages per session)


# --------------------------------------------------------------------------
# ctypes mirror of the headers' structs (little-endian, natural alignment)
# --------------------------------------------------------------------------
class _Operand(ctypes.Structure):
    _fields_ = [
        ("fd", ctypes.c_longlong),
        ("generation", ctypes.c_longlong),
        ("storage_bytes", ctypes.c_longlong),
    ]


class _Entry(ctypes.Structure):
    _fields_ = [
        ("fd", ctypes.c_longlong),
        ("generation", ctypes.c_longlong),
        ("storage_bytes", ctypes.c_longlong),
        ("mapped", ctypes.c_int),
    ]


class _Registry(ctypes.Structure):
    _fields_ = [
        ("entries", _Entry * _REG_MAX),
        ("n_entries", ctypes.c_int),
        ("n_map_calls", ctypes.c_longlong),
        ("n_unmap_calls", ctypes.c_longlong),
        ("n_lookup_hit", ctypes.c_longlong),
        ("n_lookup_miss", ctypes.c_longlong),
    ]


_MAP_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_longlong,
                           ctypes.c_longlong)
_UNMAP_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_longlong)

_SHIM_C = """
#define HELION_RESIDENT_MAP_PLAN_IMPL
#define HELION_RESIDENT_MAP_REGISTRY_IMPL
#include "helion_resident_map_registry.h"

void hrr_init(helion_resident_registry *reg) {
    helion_resident_registry_init(reg);
}
int hrr_find(const helion_resident_registry *reg, long long fd) {
    return helion_resident_registry_find(reg, fd);
}
int hrr_prepare(helion_resident_registry *reg,
                const helion_resident_map_operand *ops, int n,
                helion_resident_registry_map_fn map_fn,
                helion_resident_registry_unmap_fn unmap_fn, void *ctx) {
    return helion_resident_registry_prepare(reg, ops, n, map_fn, unmap_fn, ctx);
}
int hrr_lookup(helion_resident_registry *reg,
               const helion_resident_map_operand *ops, int n) {
    return helion_resident_registry_lookup(reg, ops, n);
}
int hrr_release(helion_resident_registry *reg, long long fd,
                helion_resident_registry_unmap_fn unmap_fn, void *ctx) {
    return helion_resident_registry_release(reg, fd, unmap_fn, ctx);
}
void hrr_reset(helion_resident_registry *reg,
               helion_resident_registry_unmap_fn unmap_fn, void *ctx) {
    helion_resident_registry_reset(reg, unmap_fn, ctx);
}
"""


def _build_registry_lib() -> ctypes.CDLL:
    td = Path(tempfile.mkdtemp(prefix="helion_f_a3_7_reg_"))
    shim = td / "registry_shim.c"
    shim.write_text(_SHIM_C)
    so = td / "libregistry.so"
    r = subprocess.run(
        ["cc", "-std=c11", "-fPIC", "-shared",
         "-I", str(_DEVICE_DIR), str(shim), "-o", str(so)],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"registry shim build failed:\n{r.stderr}")
    lib = ctypes.CDLL(str(so))
    lib.hrr_init.restype = None
    lib.hrr_init.argtypes = [ctypes.POINTER(_Registry)]
    lib.hrr_find.restype = ctypes.c_int
    lib.hrr_find.argtypes = [ctypes.POINTER(_Registry), ctypes.c_longlong]
    lib.hrr_prepare.restype = ctypes.c_int
    lib.hrr_prepare.argtypes = [ctypes.POINTER(_Registry),
                                ctypes.POINTER(_Operand), ctypes.c_int,
                                _MAP_FN, _UNMAP_FN, ctypes.c_void_p]
    lib.hrr_lookup.restype = ctypes.c_int
    lib.hrr_lookup.argtypes = [ctypes.POINTER(_Registry),
                               ctypes.POINTER(_Operand), ctypes.c_int]
    lib.hrr_release.restype = ctypes.c_int
    lib.hrr_release.argtypes = [ctypes.POINTER(_Registry), ctypes.c_longlong,
                                _UNMAP_FN, ctypes.c_void_p]
    lib.hrr_reset.restype = None
    lib.hrr_reset.argtypes = [ctypes.POINTER(_Registry), _UNMAP_FN,
                              ctypes.c_void_p]
    return lib


class _Registrar:
    _lib = None

    @classmethod
    def lib(cls):
        if cls._lib is None:
            cls._lib = _build_registry_lib()
        return cls._lib

    def __init__(self):
        self.reg = _Registry()
        self.map_calls: list[int] = []
        self.unmap_calls: list[int] = []
        self.fail_on_call = None
        self._calls_this_prepare = 0
        # keep the CFUNCTYPE trampolines alive for the object's lifetime
        self._mcb = _MAP_FN(self._map)
        self._ucb = _UNMAP_FN(self._unmap)
        self.lib().hrr_init(ctypes.byref(self.reg))

    def _map(self, _ctx, fd, _storage):
        self.map_calls.append(int(fd))
        self._calls_this_prepare += 1
        # fail_on_call is 1-based within the CURRENT prepare call, so a rollback
        # test is unaffected by maps a prior prepare already performed.
        if (self.fail_on_call is not None
                and self._calls_this_prepare == self.fail_on_call):
            return -1
        return 0

    def _unmap(self, _ctx, fd):
        self.unmap_calls.append(int(fd))

    @staticmethod
    def _ops(triples):
        arr = (_Operand * len(triples))(
            *[_Operand(fd, gen, st) for (fd, gen, st) in triples])
        return arr, len(triples)

    def prepare(self, triples, *, fail_on_call=None):
        self.fail_on_call = fail_on_call
        self._calls_this_prepare = 0
        arr, n = self._ops(triples)
        rc = self.lib().hrr_prepare(ctypes.byref(self.reg), arr, n,
                                    self._mcb, self._ucb, None)
        self.fail_on_call = None
        return rc

    def lookup(self, triples):
        arr, n = self._ops(triples)
        return self.lib().hrr_lookup(ctypes.byref(self.reg), arr, n)

    def release(self, fd):
        return self.lib().hrr_release(ctypes.byref(self.reg),
                                      ctypes.c_longlong(fd), self._ucb, None)

    def reset(self):
        self.lib().hrr_reset(ctypes.byref(self.reg), self._ucb, None)

    def find(self, fd):
        return self.lib().hrr_find(ctypes.byref(self.reg),
                                   ctypes.c_longlong(fd))


class TestRegistryPrepareOnce(unittest.TestCase):
    """Out-of-window register: each storage mapped at most once."""

    def test_prepare_maps_each_unique_once(self):
        r = _Registrar()
        rc = r.prepare([(14, 1, 4096), (12, 1, 8192), (13, 1, 256)])
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(r.reg.n_map_calls, 3)
        self.assertEqual(r.reg.n_entries, 3)
        self.assertEqual(r.map_calls, [14, 12, 13])

    def test_prepare_is_idempotent_no_second_map(self):
        # Re-preparing an already-registered storage must NOT re-map it.
        r = _Registrar()
        r.prepare([(14, 1, 4096)])
        r.prepare([(14, 1, 4096)])
        self.assertEqual(r.reg.n_map_calls, 1)
        self.assertEqual(r.reg.n_entries, 1)

    def test_prepare_dedups_aliasing_ops(self):
        # act + qparam share fd 14 in one prepare call -> one map, one entry.
        r = _Registrar()
        rc = r.prepare([(14, 1, 4096), (14, 1, 4096), (12, 1, 8192)])
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(r.reg.n_map_calls, 2)
        self.assertEqual(r.reg.n_entries, 2)


class TestRegistryWarmHotPathZeroMap(unittest.TestCase):
    """The core F-A3.7 guarantee: a warm invoke maps nothing."""

    def test_warm_lookup_maps_nothing(self):
        # Out-of-window: prepare weight(14), blob(12), output(13).
        r = _Registrar()
        r.prepare([(14, 1, 4096), (12, 1, 8192), (13, 1, 256)])
        maps_before = r.reg.n_map_calls
        # Warm K1: [act(14), blob(12), qparam(14), out(13)] -- act/qparam alias.
        rc = r.lookup([(14, 1, 4096), (12, 1, 8192), (14, 1, 4096), (13, 1, 256)])
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(r.reg.n_map_calls, maps_before)   # zero new maps
        self.assertEqual(r.reg.n_unmap_calls, 0)           # zero unmaps
        self.assertEqual(r.reg.n_lookup_miss, 0)           # all hit

    def test_two_warm_invokes_still_zero_map(self):
        # The 513->514 chain is two invokes; neither maps.
        r = _Registrar()
        r.prepare([(14, 1, 4096), (12, 1, 8192), (13, 1, 256)])
        r.lookup([(14, 1, 4096), (12, 1, 8192), (13, 1, 256)])   # 513
        r.lookup([(13, 1, 256), (12, 1, 8192)])                  # 514 reads K1 out
        self.assertEqual(r.reg.n_map_calls, 3)                   # only the prepare
        self.assertEqual(r.reg.n_unmap_calls, 0)
        self.assertEqual(r.reg.n_lookup_miss, 0)


class TestRegistryAliasSharesMapping(unittest.TestCase):
    def test_alias_views_share_one_entry(self):
        r = _Registrar()
        r.prepare([(14, 1, 4096)])
        rc = r.lookup([(14, 1, 4096), (14, 1, 4096)])   # act + qparam
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(r.reg.n_entries, 1)
        self.assertEqual(r.reg.n_lookup_miss, 0)


class TestRegistryReleaseAndReset(unittest.TestCase):
    """release unmaps once; reset/close unmaps all -> mapping count 0."""

    def test_release_unmaps_once(self):
        r = _Registrar()
        r.prepare([(14, 1, 4096), (12, 1, 8192)])
        rc = r.release(14)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(r.reg.n_unmap_calls, 1)
        self.assertEqual(r.unmap_calls, [14])
        self.assertEqual(r.reg.n_entries, 1)
        r.release(12)
        self.assertEqual(r.reg.n_unmap_calls, 2)
        self.assertEqual(r.reg.n_entries, 0)

    def test_release_unknown_fd_fails(self):
        r = _Registrar()
        r.prepare([(14, 1, 4096)])
        rc = r.release(99)   # never registered -> double-free / wrong id
        self.assertEqual(rc, abi.HEX_ERR_RES_UNKNOWN_FD)
        self.assertEqual(r.reg.n_unmap_calls, 0)

    def test_reset_unmaps_all_and_clears(self):
        r = _Registrar()
        r.prepare([(14, 1, 4096), (12, 1, 8192), (13, 1, 256)])
        r.reset()
        self.assertEqual(r.reg.n_unmap_calls, 3)
        self.assertEqual(r.reg.n_entries, 0)

    def test_lookup_after_reset_is_miss(self):
        r = _Registrar()
        r.prepare([(14, 1, 4096)])
        r.reset()
        rc = r.lookup([(14, 1, 4096)])
        self.assertEqual(rc, abi.HEX_ERR_RES_UNKNOWN_FD)
        self.assertEqual(r.reg.n_lookup_miss, 1)


class TestRegistryConsistency(unittest.TestCase):
    """generation / storage identity mismatch -> explicit reject, no rebuild."""

    def test_lookup_stale_generation_rejects(self):
        r = _Registrar()
        r.prepare([(14, 1, 4096)])
        rc = r.lookup([(14, 2, 4096)])   # newer generation than registered
        self.assertEqual(rc, abi.HEX_ERR_RES_STALE_GEN)

    def test_lookup_storage_skew_rejects(self):
        r = _Registrar()
        r.prepare([(14, 1, 4096)])
        rc = r.lookup([(14, 1, 2048)])   # same fd/gen, different storage
        self.assertEqual(rc, abi.HEX_ERR_RES_STORAGE_SKEW)

    def test_prepare_stale_generation_rejects(self):
        r = _Registrar()
        r.prepare([(14, 1, 4096)])
        rc = r.prepare([(14, 2, 4096)])   # re-prepare with a new generation
        self.assertEqual(rc, abi.HEX_ERR_RES_STALE_GEN)
        self.assertEqual(r.reg.n_map_calls, 1)   # the mismatch did not map

    def test_fd_reuse_after_release_is_fresh(self):
        # FD reuse across a release is legal: the old identity is gone.
        r = _Registrar()
        r.prepare([(14, 1, 4096)])
        r.release(14)
        rc = r.prepare([(14, 2, 8192)])   # same fd, new generation + storage
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(r.reg.n_entries, 1)


class TestRegistryPrepareRollback(unittest.TestCase):
    """A mid-prepare map failure rolls back every mapping this call made."""

    def test_second_map_failure_rolls_back_first(self):
        r = _Registrar()
        rc = r.prepare([(10, 1, 4096), (11, 1, 8192), (13, 1, 256)],
                       fail_on_call=2)
        self.assertEqual(rc, abi.HEX_ERR_RES_MAP_FAILED)
        # attempted 10 then 11 (fail); never attempted 13.
        self.assertEqual(r.map_calls, [10, 11])
        # the one that succeeded (fd 10) is released -- resources zeroed.
        self.assertEqual(r.unmap_calls, [10])
        self.assertEqual(r.reg.n_entries, 0)

    def test_first_map_failure_rolls_back_nothing(self):
        r = _Registrar()
        rc = r.prepare([(10, 1, 4096), (11, 1, 8192)], fail_on_call=1)
        self.assertEqual(rc, abi.HEX_ERR_RES_MAP_FAILED)
        self.assertEqual(r.map_calls, [10])
        self.assertEqual(r.unmap_calls, [])
        self.assertEqual(r.reg.n_entries, 0)

    def test_rollback_preserves_prior_registrations(self):
        # A failed prepare must not disturb storages registered EARLIER.
        r = _Registrar()
        r.prepare([(14, 1, 4096)])                       # prior, stays mapped
        rc = r.prepare([(11, 1, 8192), (12, 1, 256)], fail_on_call=1)
        self.assertEqual(rc, abi.HEX_ERR_RES_MAP_FAILED)
        self.assertEqual(r.reg.n_entries, 1)             # only the prior survives
        self.assertEqual(r.find(14), 0)
        self.assertEqual(r.find(11), -1)


class TestRunnerPreparesOutOfWindow(unittest.TestCase):
    """runner.cpp must map at buffer_alloc/prepare and lookup-only in invoke."""

    def _resident_block(self) -> str:
        src = (_DEVICE_DIR / "runner.cpp").read_text()
        s = src.index('if (op == "invoke_resident")')
        e = src.index('if (op != "invoke")', s)
        return src[s:e]

    def test_runner_includes_registry(self):
        src = (_DEVICE_DIR / "runner.cpp").read_text()
        self.assertIn("helion_resident_map_registry.h", src)

    def test_invoke_no_longer_maps_on_hot_path(self):
        block = self._resident_block()
        # The warm path must not call fastrpc_mmap; it looks up the registry.
        self.assertNotIn("fastrpc_mmap", block)
        self.assertIn("helion_resident_registry_lookup", block)

    def test_release_and_reset_unmap_through_registry(self):
        src = (_DEVICE_DIR / "runner.cpp").read_text()
        self.assertIn("helion_resident_registry_release", src)
        self.assertIn("helion_resident_registry_reset", src)

    def test_header_exists(self):
        self.assertTrue(_REGISTRY_H.exists(), _REGISTRY_H)


if __name__ == "__main__":
    unittest.main()
