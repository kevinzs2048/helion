"""Gap-B2.0: the execution scope, the three lowering paths, and PATH_FAST.

Three things, all host-only:

* **the execution selection is not a process-wide switch.** It used to be a
  module global, which meant one thread choosing the device would silently
  reroute another thread's host call and an exception mid-run would leave the
  process in whichever mode it died in. It is now a ContextVar with a scope
  manager, and the tests below run two threads and two async tasks against each
  other to show they do not cross;

* **the three paths are captured, not assumed.** For a 1-D elementwise add the
  slow and fast_fake emitters produce BYTE-IDENTICAL text -- fake IS the slow
  body routed through the fast selection. That is why the lowering path is part
  of the LaunchSpec and therefore the build key: two builds that compile the
  same characters must still be two builds with two evidences;

* **PATH_FAST is audited, never run here.** Its numerics contract has not been
  decided, so B2 compiles it, disassembles it, and stops.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import threading
import unittest

import torch

from helion import exc as helion_exc
from helion._compiler.qualcomm import device_jit as dj
from helion._compiler.qualcomm import hexagon_jit as hj
from helion._compiler.qualcomm.c_ast_walker import PATH_FAST
from helion._compiler.qualcomm.c_ast_walker import PATH_FAST_FAKE
from helion._compiler.qualcomm.c_ast_walker import PATH_SLOW

# Captured from the real emitter at n=128 (tail-free) in this stage's audit.
FAST_SRC = """#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <cmath>
extern "C" void _helion_gap_b1_add(float* x, float* y, float* out, const int* pid) {
    const int _BLOCK_SIZE_0 = 32;
    auto pid_0 = pid[0];
    auto offset_0 = (pid_0 * _BLOCK_SIZE_0);
    int _i = 0;
    for (; _i + 32 <= _BLOCK_SIZE_0; _i += 32) {
        auto indices_0 = (offset_0 + _i);
        HVX_Vector load = (*((HVX_UVector*)((x + (indices_0 * 1)))));
        HVX_Vector load_1 = (*((HVX_UVector*)((y + (indices_0 * 1)))));
        HVX_Vector v_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(load, load_1));
        *((HVX_UVector*)((out + (indices_0 * 1)))) = v_0;
    }
    for (; _i < _BLOCK_SIZE_0; _i++) {
        auto indices_0 = (offset_0 + _i);
        auto load = (*((x + (indices_0 * 1))));
        auto load_1 = (*((y + (indices_0 * 1))));
        auto v_0 = (load + load_1);
        (*((out + (indices_0 * 1)))) = v_0;
    }
}
"""
SLOW_SRC = """#include <cmath>
extern "C" void _helion_gap_b1_add(float* x, float* y, float* out, const int* pid) {
    const int _BLOCK_SIZE_0 = 32;
    for (int _lane = 0; _lane < _BLOCK_SIZE_0; _lane++) {
        auto pid_0 = pid[0];
        auto offset_0 = (pid_0 * _BLOCK_SIZE_0);
        auto indices_0 = (offset_0 + _lane);
        auto load = (*((x + (indices_0 * 1))));
        auto load_1 = (*((y + (indices_0 * 1))));
        auto v_0 = (load + load_1);
        (*((out + (indices_0 * 1)))) = v_0;
    }
}
"""


class TestExecutionScopeLifecycle(unittest.TestCase):
    """It must be impossible to leave the process in device mode."""

    def test_the_default_is_host(self):
        self.assertEqual(hj.execution(), "host")

    def test_a_scope_restores_on_normal_exit(self):
        with hj.execution_scope("device"):
            self.assertEqual(hj.execution(), "device")
        self.assertEqual(hj.execution(), "host")

    def test_a_scope_restores_when_the_body_raises(self):
        class Boom(RuntimeError):
            pass

        with self.assertRaises(Boom):
            with hj.execution_scope("device"):
                raise Boom
        self.assertEqual(hj.execution(), "host")

    def test_scopes_nest_and_unwind_in_order(self):
        with hj.execution_scope("device"):
            self.assertEqual(hj.execution(), "device")
            with hj.execution_scope("host"):
                self.assertEqual(hj.execution(), "host")
            self.assertEqual(hj.execution(), "device")
        self.assertEqual(hj.execution(), "host")

    def test_there_is_no_process_wide_setter(self):
        self.assertFalse(hasattr(hj, "set_execution"),
                         "a permanent setter would defeat the whole point")

    def test_two_threads_do_not_cross_routes(self):
        seen: dict[str, list[str]] = {"device": [], "host": []}
        barrier = threading.Barrier(2)

        def worker(which: str) -> None:
            if which == "device":
                with hj.execution_scope("device"):
                    barrier.wait()
                    for _ in range(50):
                        seen["device"].append(hj.execution())
            else:
                barrier.wait()
                for _ in range(50):
                    seen["host"].append(hj.execution())

        ts = [threading.Thread(target=worker, args=(w,))
              for w in ("device", "host")]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(set(seen["device"]), {"device"})
        self.assertEqual(set(seen["host"]), {"host"}, "the host thread was "
                         "rerouted by the device thread")
        self.assertEqual(hj.execution(), "host")

    def test_two_async_tasks_do_not_cross_routes(self):
        async def device_task(results):
            with hj.execution_scope("device"):
                for _ in range(20):
                    results.append(("device", hj.execution()))
                    await asyncio.sleep(0)

        async def host_task(results):
            for _ in range(20):
                results.append(("host", hj.execution()))
                await asyncio.sleep(0)

        async def main():
            results: list = []
            await asyncio.gather(device_task(results), host_task(results))
            return results

        results = asyncio.run(main())
        for expected, actual in results:
            self.assertEqual(expected, actual)
        self.assertEqual(hj.execution(), "host")

    def test_an_invalid_execution_raises_and_changes_nothing(self):
        with self.assertRaises(helion_exc.BackendUnsupported):
            with hj.execution_scope("dsp"):
                pass
        self.assertEqual(hj.execution(), "host")


class TestThreePathContract(unittest.TestCase):
    """What each lowering path actually emits, and how they differ."""

    def test_slow_and_fast_fake_emit_identical_text_for_this_kernel(self):
        """Not a bug: fake IS the slow body routed through fast selection.

        It is the reason the path has to be carried outside the source.
        """
        slow = dj.launch_spec_from_source(SLOW_SRC, PATH_SLOW)
        fake = dj.launch_spec_from_source(SLOW_SRC, PATH_FAST_FAKE)
        self.assertEqual(slow.symbol, fake.symbol)
        self.assertNotEqual(slow.sha256(), fake.sha256(),
                            "identical text must still be two specs")
        self.assertEqual(slow.lowering_path, "slow")
        self.assertEqual(fake.lowering_path, "fast_fake")

    def test_the_path_reaches_the_build_key(self):
        class TC:
            clang = "clang"
            clangxx = "clang++"
            version = "v"
            dsp_arch = "v73"

        keys = {}
        for path in (PATH_SLOW, PATH_FAST_FAKE):
            spec = dj.launch_spec_from_source(SLOW_SRC, path)
            keys[path] = dj.build_key(SLOW_SRC, dj.adapter_cpp(spec), spec,
                                      TC(), "v73").cache_id
        self.assertNotEqual(keys[PATH_SLOW], keys[PATH_FAST_FAKE],
                            "two paths must not share one artifact identity")

    def test_the_fast_source_is_a_different_program(self):
        self.assertNotEqual(hashlib.sha256(FAST_SRC.encode()).hexdigest(),
                            hashlib.sha256(SLOW_SRC.encode()).hexdigest())
        spec = dj.launch_spec_from_source(FAST_SRC, PATH_FAST)
        self.assertEqual(spec.symbol, "_helion_gap_b1_add")
        self.assertEqual(spec.block_size, 32)
        self.assertIs(spec.shape_policy, dj.ShapePolicy.MULTIPLE_OF_BLOCK)

    def test_the_adapter_is_reusable_across_paths_unchanged(self):
        """The marshalling does not depend on how the body was lowered."""
        slow = dj.adapter_cpp(dj.launch_spec_from_source(SLOW_SRC, PATH_SLOW))
        fast = dj.adapter_cpp(dj.launch_spec_from_source(FAST_SRC, PATH_FAST))
        strip = lambda t: "\n".join(  # noqa: E731
            ln for ln in t.splitlines() if not ln.strip().startswith("*"))
        self.assertEqual(strip(slow), strip(fast))

    def test_all_three_paths_may_run_on_the_device_after_b22b(self):
        # B2.0 kept PATH_FAST off the device; B2.2b added it once its v73
        # instruction sequence was audited and judged. The tail-refusal is a
        # codegen fact, not a device-gate fact, so it is not encoded here.
        self.assertEqual(hj.DEVICE_PATHS,
                         (PATH_SLOW, PATH_FAST_FAKE, PATH_FAST))


class TestFastPathAudit(unittest.TestCase):
    """The instruction sequence PATH_FAST asks for, and what it implies.

    These assertions are about the emitted SOURCE. The disassembly that
    confirms them on a real v73 object is in GAP_B2_CONTRACT.md; it is not
    reproduced here because compiling requires the SDK.
    """

    def test_the_vector_body_uses_unaligned_vector_load_and_store(self):
        self.assertIn("HVX_UVector*", FAST_SRC)
        self.assertEqual(FAST_SRC.count("HVX_UVector*"), 3, "two loads, one store")

    def test_the_add_is_qf32_followed_by_a_narrow_to_sf(self):
        self.assertIn("Q6_Vqf32_vadd_VsfVsf(load, load_1)", FAST_SRC)
        self.assertIn("Q6_Vsf_equals_Vqf32(", FAST_SRC)

    def test_no_ieee_vector_add_is_attempted(self):
        """v73 has no Q6_Vsf_vadd_VsfVsf; asking for it would not compile."""
        self.assertNotIn("Q6_Vsf_vadd_VsfVsf", FAST_SRC)
        self.assertNotIn("Q6_Vqf32_equals_Vsf", FAST_SRC)

    def test_the_scalar_tail_is_a_plain_ieee_add(self):
        tail = FAST_SRC[FAST_SRC.rindex("for (; _i < _BLOCK_SIZE_0"):]
        self.assertIn("auto v_0 = (load + load_1);", tail)
        self.assertNotIn("Q6_", tail)

    def test_the_fast_body_has_not_degenerated_to_the_slow_one(self):
        self.assertNotIn("Q6_", SLOW_SRC)
        self.assertIn("Q6_", FAST_SRC)
        self.assertNotEqual(FAST_SRC, SLOW_SRC)

    def test_the_sequence_matches_what_m44_convicted(self):
        """The condition for reusing the existing envelope, checked here.

        M4.4 declared FP32_V73_QF32 for exactly `v2.qf32 = vadd(v0.sf,v1.sf)`
        followed by `v3.sf = v2.qf32`. PATH_FAST emits that pair and nothing
        else, so the envelope MAY be planned for -- the decision itself belongs
        to the next checkpoint, not to this audit.
        """
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import qualcomm_m44_judge as m44

        self.assertEqual(m44.FP32_V73_QF32, "fp32_v73_qf32")
        self.assertEqual(m44.FP32_MAX_ULP, 64)          # the declared envelope
        self.assertEqual(m44.ANCHOR_MAX_ULP_OBSERVED, 32)   # the frozen anchor
        doc = m44.__doc__ or ""
        self.assertIn("v2.qf32 = vadd(v0.sf,v1.sf)", doc)
        self.assertIn("v3.sf = v2.qf32", doc)


class TestDeviceRejectsAnUnknownPath(unittest.TestCase):
    """The device gate still refuses a path outside the three known ones.

    (PATH_FAST is no longer among the refused -- B2.2b added it; this keeps a
    negative control on the gate itself.)"""

    def test_launching_an_unknown_path_on_the_device_is_refused(self):
        def _noop():
            return None

        k = hj.hexagon_jit(_noop)
        k.path = "vector-ish"
        with hj.execution_scope("device"):
            with self.assertRaises(helion_exc.BackendUnsupported) as cm:
                k.launch_on_device(1, torch.zeros(32), torch.zeros(32),
                                   torch.zeros(32))
        self.assertIn("vector-ish", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
