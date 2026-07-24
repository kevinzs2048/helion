"""Phase F-A3.6: alias-aware resident FD mapping -- board-free.

B's real-board finding: P0 passed, P1 failed on the FIRST K1 call because two
VIEWS of the same resident allocation carry the same ``fd``, and
``runner.cpp::invoke_resident`` mapped EVERY operand fd unconditionally --
``fastrpc_mmap`` once per operand, ``fastrpc_munmap`` once per operand. Two
aliasing operands therefore double-registered (and double-released) the same
fd, which the DSP rejects.

The fix is a GENERIC runner dedup (NOT a driver operand-merge workaround): a
``(fd, mapping_generation)`` unique-mapping table built over ALL input + output
descriptors so each unique fd is ``fastrpc_mmap``-ed exactly once and
``fastrpc_munmap``-ed exactly once, while every descriptor keeps its own
byte_offset/span and per-operand evidence still returns.

The dedup + all-or-rollback registration is factored into the pure C header
``helion_resident_map_plan.h`` so it is unit-testable off-board with no
fastrpc / DSP dependency. This suite pins the planner contract:

* act/qparam share one fd + blob has an independent fd -> 3 operands collapse to
  2 unique fds -> 2 mmap / 2 munmap (the exact P1 K1 shape);
* two fully independent fds -> 2 unique;
* an input and the output sharing one fd -> 1 unique;
* all operands on one fd -> 1 unique;
* same fd + different generation -> hard reject (HEX_ERR_RES_STALE_GEN);
* same fd/generation + inconsistent storage_bytes -> hard reject
  (HEX_ERR_RES_STORAGE_SKEW);
* a unique-fd registration failing part-way -> every already-registered unique
  fd is released (rollback), the kernel does not run, rc = HEX_ERR_RES_MAP_FAILED;
* the operand->unique index map preserves EVERY operand (no operand is dropped
  when it aliases another) so per-operand byte_offset/span/evidence survive.

A structural check pins that ``runner.cpp`` actually routes ``invoke_resident``
through the planner instead of the old per-operand mmap loop.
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
_PLAN_H = _DEVICE_DIR / "helion_resident_map_plan.h"

_MAX = 4  # HELION_RESIDENT_MAP_MAX_OPERANDS (3 inputs + 1 output)


# --------------------------------------------------------------------------
# ctypes mirror of the header's structs (little-endian, natural alignment)
# --------------------------------------------------------------------------
class _Operand(ctypes.Structure):
    _fields_ = [
        ("fd", ctypes.c_longlong),
        ("generation", ctypes.c_longlong),
        ("storage_bytes", ctypes.c_longlong),
    ]


class _Plan(ctypes.Structure):
    _fields_ = [
        ("n_operands", ctypes.c_int),
        ("n_unique", ctypes.c_int),
        ("unique_fd", ctypes.c_longlong * _MAX),
        ("unique_generation", ctypes.c_longlong * _MAX),
        ("unique_storage_bytes", ctypes.c_longlong * _MAX),
        ("unique_operand_index", ctypes.c_int * _MAX),
        ("operand_unique_index", ctypes.c_int * _MAX),
        ("rc", ctypes.c_int),
        ("conflict_operand", ctypes.c_int),
    ]


_MAP_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                           ctypes.c_longlong)
_UNMAP_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int,
                             ctypes.c_longlong)

_SHIM_C = """
#define HELION_RESIDENT_MAP_PLAN_IMPL
#include "helion_resident_map_plan.h"

int hrp_build(const helion_resident_map_operand *ops, int n,
              helion_resident_map_plan *out) {
    return helion_resident_build_map_plan(ops, n, out);
}
int hrp_apply(const helion_resident_map_plan *plan,
              helion_resident_map_fn map_fn,
              helion_resident_unmap_fn unmap_fn,
              void *ctx, int *mapped_ok) {
    return helion_resident_map_plan_apply(plan, map_fn, unmap_fn, ctx,
                                          mapped_ok);
}
"""


def _build_plan_lib() -> ctypes.CDLL:
    td = Path(tempfile.mkdtemp(prefix="helion_f_a3_6_plan_"))
    shim = td / "plan_shim.c"
    shim.write_text(_SHIM_C)
    so = td / "libplan.so"
    r = subprocess.run(
        ["cc", "-std=c11", "-fPIC", "-shared",
         "-I", str(_DEVICE_DIR), str(shim), "-o", str(so)],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"plan shim build failed:\n{r.stderr}")
    lib = ctypes.CDLL(str(so))
    lib.hrp_build.restype = ctypes.c_int
    lib.hrp_build.argtypes = [ctypes.POINTER(_Operand), ctypes.c_int,
                              ctypes.POINTER(_Plan)]
    lib.hrp_apply.restype = ctypes.c_int
    lib.hrp_apply.argtypes = [ctypes.POINTER(_Plan), _MAP_FN, _UNMAP_FN,
                              ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    return lib


class _Planner:
    _lib = None

    @classmethod
    def lib(cls):
        if cls._lib is None:
            cls._lib = _build_plan_lib()
        return cls._lib

    def build(self, ops):
        """ops: list of (fd, generation, storage_bytes) -> _Plan."""
        arr = (_Operand * len(ops))(
            *[_Operand(fd, gen, st) for (fd, gen, st) in ops])
        plan = _Plan()
        rc = self.lib().hrp_build(arr, len(ops), ctypes.byref(plan))
        assert rc == plan.rc, (rc, plan.rc)
        return plan

    def apply(self, plan, *, fail_on_call=None):
        """Drive the all-or-rollback executor with recording stubs.

        fail_on_call=k makes the k-th (1-based) map call return non-zero.
        Returns (rc, mapped_ok, map_calls, unmap_calls) where *_calls are lists
        of (unique_index, fd) in call order.
        """
        map_calls: list[tuple[int, int]] = []
        unmap_calls: list[tuple[int, int]] = []

        def _map(_ctx, ui, fd):
            map_calls.append((ui, fd))
            if fail_on_call is not None and len(map_calls) == fail_on_call:
                return -1
            return 0

        def _unmap(_ctx, ui, fd):
            unmap_calls.append((ui, fd))

        mcb = _MAP_FN(_map)
        ucb = _UNMAP_FN(_unmap)
        mapped_ok = ctypes.c_int(-1)
        rc = self.lib().hrp_apply(ctypes.byref(plan), mcb, ucb, None,
                                  ctypes.byref(mapped_ok))
        return rc, mapped_ok.value, map_calls, unmap_calls


class TestPlanDedup(unittest.TestCase):
    """The unique (fd, generation) table collapses aliasing views but keeps
    every operand addressable."""

    def setUp(self):
        self.p = _Planner()

    def test_act_qparam_share_fd_blob_independent(self):
        # The exact P1 K1 shape: in0=act and in2=qparam are views of one
        # resident allocation (fd 10); in1=blob is its own (fd 11); output
        # fd 13. 4 operands -> act/qparam collapse -> 3 unique fds.
        plan = self.p.build([
            (10, 1, 4096),   # act  (view A of fd 10)
            (11, 1, 8192),   # blob (fd 11)
            (10, 1, 4096),   # qparam (view B of fd 10) -- SAME fd as act
            (13, 1, 256),    # output (fd 13)
        ])
        self.assertEqual(plan.rc, abi.HEX_OK)
        self.assertEqual(plan.n_operands, 4)
        self.assertEqual(plan.n_unique, 3)
        # act and qparam map to the SAME unique slot; blob + out distinct.
        self.assertEqual(plan.operand_unique_index[0],
                         plan.operand_unique_index[2])
        self.assertNotEqual(plan.operand_unique_index[0],
                            plan.operand_unique_index[1])
        self.assertNotEqual(plan.operand_unique_index[0],
                            plan.operand_unique_index[3])
        self.assertEqual({plan.unique_fd[i] for i in range(plan.n_unique)},
                         {10, 11, 13})

    def test_two_independent_fds(self):
        plan = self.p.build([(20, 1, 512), (21, 1, 512), (22, 1, 512)])
        self.assertEqual(plan.rc, abi.HEX_OK)
        self.assertEqual(plan.n_unique, 3)

    def test_input_output_share_fd(self):
        # An input and the output are views of the same allocation.
        plan = self.p.build([
            (30, 1, 4096),   # in0
            (30, 1, 4096),   # out shares fd 30
        ])
        self.assertEqual(plan.rc, abi.HEX_OK)
        self.assertEqual(plan.n_unique, 1)
        self.assertEqual(plan.operand_unique_index[0],
                         plan.operand_unique_index[1])

    def test_all_operands_one_fd(self):
        plan = self.p.build([(40, 2, 4096)] * 4)
        self.assertEqual(plan.rc, abi.HEX_OK)
        self.assertEqual(plan.n_unique, 1)
        self.assertEqual(plan.n_operands, 4)

    def test_single_operand(self):
        plan = self.p.build([(50, 1, 128)])
        self.assertEqual(plan.rc, abi.HEX_OK)
        self.assertEqual(plan.n_unique, 1)


class TestPlanConsistency(unittest.TestCase):
    """Same fd must agree on generation and storage -- a disagreement is a hard
    reject, the kernel never runs."""

    def setUp(self):
        self.p = _Planner()

    def test_same_fd_different_generation_rejects(self):
        plan = self.p.build([
            (60, 1, 4096),
            (61, 1, 512),
            (60, 2, 4096),   # SAME fd, DIFFERENT generation
        ])
        self.assertEqual(plan.rc, abi.HEX_ERR_RES_STALE_GEN)
        self.assertEqual(plan.conflict_operand, 2)

    def test_same_fd_inconsistent_storage_rejects(self):
        plan = self.p.build([
            (70, 1, 4096),
            (70, 1, 2048),   # SAME fd/gen, DIFFERENT storage_bytes
        ])
        self.assertEqual(plan.rc, abi.HEX_ERR_RES_STORAGE_SKEW)
        self.assertEqual(plan.conflict_operand, 1)

    def test_over_capacity_rejects(self):
        plan = self.p.build([(80 + i, 1, 64) for i in range(_MAX + 1)])
        self.assertNotEqual(plan.rc, abi.HEX_OK)


class TestPlanApplyRollback(unittest.TestCase):
    """The all-or-rollback executor: map once per unique fd, and on any single
    registration failure release every already-registered unique fd."""

    def setUp(self):
        self.p = _Planner()

    def test_success_maps_each_unique_once(self):
        # act/qparam share fd 10, blob fd 11, out fd 13 -> 3 unique -> 2 mmap
        # for the two shared-then-distinct... 3 unique -> 3 mmap / 3 munmap.
        plan = self.p.build([
            (10, 1, 4096), (11, 1, 8192), (10, 1, 4096), (13, 1, 256)])
        rc, mapped_ok, maps, unmaps = self.p.apply(plan)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(mapped_ok, 3)
        self.assertEqual([fd for _ui, fd in maps], [10, 11, 13])
        # on success the executor does NOT unmap -- the caller unmaps after the
        # kernel; success path leaves all live.
        self.assertEqual(unmaps, [])

    def test_two_unique_shape_two_maps(self):
        # act/qparam same fd (10) + blob independent (11): 3 operands -> the
        # canonical "2 mmap / 2 munmap" P1 shape (no output in this subcase).
        plan = self.p.build([(10, 1, 4096), (11, 1, 8192), (10, 1, 4096)])
        self.assertEqual(plan.n_unique, 2)
        rc, mapped_ok, maps, _unmaps = self.p.apply(plan)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(len(maps), 2)
        self.assertEqual(mapped_ok, 2)

    def test_second_unique_fd_failure_rolls_back(self):
        # 3 unique fds; the 2nd registration fails -> the 1st is unmapped
        # (rollback), the 3rd is never attempted, kernel must not run.
        plan = self.p.build([(10, 1, 4096), (11, 1, 8192), (13, 1, 256)])
        rc, mapped_ok, maps, unmaps = self.p.apply(plan, fail_on_call=2)
        self.assertEqual(rc, abi.HEX_ERR_RES_MAP_FAILED)
        # attempted 1 then 2 (fail); never attempted the 3rd.
        self.assertEqual([fd for _ui, fd in maps], [10, 11])
        # the one that succeeded (fd 10) is released; resources zeroed.
        self.assertEqual([fd for _ui, fd in unmaps], [10])
        self.assertEqual(mapped_ok, 0)

    def test_first_fd_failure_rolls_back_nothing(self):
        plan = self.p.build([(10, 1, 4096), (11, 1, 8192)])
        rc, mapped_ok, maps, unmaps = self.p.apply(plan, fail_on_call=1)
        self.assertEqual(rc, abi.HEX_ERR_RES_MAP_FAILED)
        self.assertEqual([fd for _ui, fd in maps], [10])
        self.assertEqual(unmaps, [])
        self.assertEqual(mapped_ok, 0)


class TestRunnerRoutesThroughPlanner(unittest.TestCase):
    """runner.cpp must build invoke_resident's mapping through the planner and
    map per UNIQUE fd, not per operand."""

    def _resident_block(self) -> str:
        src = (_DEVICE_DIR / "runner.cpp").read_text()
        s = src.index('if (op == "invoke_resident")')
        e = src.index('if (op != "invoke")', s)
        return src[s:e]

    def test_runner_includes_and_calls_planner(self):
        # SUPERSEDED BY F-A3.7: the per-operand dedup still routes through the
        # frozen planner, but the map/unmap lifecycle moved OUT of the
        # invoke_resident hot path into the persistent registry. The planner is
        # now driven by helion_resident_registry_prepare at buffer_alloc (out of
        # the measurement window); the hot path only does a map-HIT LOOKUP. So
        # the planner include + call survive in the TU, but no longer inside the
        # invoke_resident block. See test_qualcomm_hexagon_f_a3_7_persistent_
        # mapping.py::TestRunnerPreparesOutOfWindow for the current invariant.
        src = (_DEVICE_DIR / "runner.cpp").read_text()
        self.assertIn("helion_resident_map_plan.h", src)
        # The planner is still reached -- now through the registry that reuses it
        # (helion_resident_registry_prepare -> helion_resident_build_map_plan
        # inside the registry header) for per-prepare operand dedup + consistency.
        self.assertIn("helion_resident_registry_prepare", src)

    def test_runner_no_longer_maps_per_operand(self):
        block = self._resident_block()
        # the old code mapped each input in a loop:
        #   m_in[i] = fastrpc_mmap(CDSP_DOMAIN_ID, ins[i]->fd, ...)
        self.assertNotIn("ins[i]->fd, ins[i]->mem", block)

    def test_header_exists(self):
        self.assertTrue(_PLAN_H.exists(), _PLAN_H)


if __name__ == "__main__":
    unittest.main()
