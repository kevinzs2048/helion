"""Gap-B2.2a: the formal lowering-path API, and the PATH_FAST contract audit.

Two host-only concerns:

* **path selection is a real API now, not a test monkeypatch.** B2.1 chose the
  path by patching ``_HexagonKernel.__init__`` from the driver; that was fine as
  historical evidence but must not be how the backend selects a path. The formal
  selection is ``hexagon_jit.path_scope(...)``, a ContextVar override that takes
  precedence over the instance ``.path`` while active, nests, restores on every
  exit, and does not cross between threads or async tasks. The instance ``.path``
  attribute stays supported because the accepted quantized machinery (verify.py,
  the mode 16/17/18 boards) sets it directly. Neither is a module-level mutable
  global.

* **PATH_FAST's generated contract is frozen from the real emitter.** The
  signature, the HVX includes and intrinsics, the LaunchSpec, the tail policy,
  and -- crucially -- the finding that the 1-D HVX emitter REFUSES a masked
  vector access, so PATH_FAST compiles only at the tail-free sizes 32 and 128 and
  raises on 31/33/127/129. That bounds what a PATH_FAST board run can cover and
  is reported rather than worked around here.

No board, no cross-compile in this module (that is the audit driver
``qualcomm_b22a_audit.py``); everything here is the host emitter and the API.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import threading
import unittest

import torch

import helion
import helion.language as hl
from helion import exc as helion_exc
from helion._compiler.qualcomm import device_jit as dj
from helion._compiler.qualcomm import hexagon_jit as hj
from helion._compiler.qualcomm.c_ast_walker import PATH_FAST
from helion._compiler.qualcomm.c_ast_walker import PATH_FAST_FAKE
from helion._compiler.qualcomm.c_ast_walker import PATH_SLOW

BLOCK = 32
SIZES_THAT_COMPILE_FAST = (32, 128)
SIZES_THAT_REFUSE_FAST = (31, 33, 127, 129)
MASK_REFUSAL = "masked vector access"


@helion.kernel(backend="qualcomm", configs=[helion.Config(block_sizes=[BLOCK])])
def b22a_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + y[tile]
    return out


def deterministic_inputs(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(4242 + n)
    return (torch.randn(n, generator=g), torch.randn(n, generator=g))


def kernels_by_size(sizes: tuple[int, ...]) -> dict[int, object]:
    """The compiler's per-shape ``_HexagonKernel`` for each size.

    Reached by running the host path and catching the instance -- so the object
    under test is the one Helion built, not one the test constructed.
    """
    insts: dict[int, object] = {}
    original = hj._HexagonKernel.__call__

    def spy(self, *a):
        insts[a[0].numel()] = self
        return original(self, *a)

    hj._HexagonKernel.__call__ = spy
    try:
        for n in sizes:
            b22a_add(*deterministic_inputs(n))
    finally:
        hj._HexagonKernel.__call__ = original
    return insts


class TestPathScopeLifecycle(unittest.TestCase):
    """The ContextVar override: precedence, nesting, restore, isolation."""

    def test_the_default_selection_is_slow(self):
        self.assertIsNone(hj.path_override())
        self.assertIn(PATH_SLOW, hj.VALID_PATHS)

    def test_a_scope_selects_and_restores_on_normal_exit(self):
        with hj.path_scope(PATH_FAST):
            self.assertEqual(hj.path_override(), PATH_FAST)
        self.assertIsNone(hj.path_override())

    def test_a_scope_restores_when_the_body_raises(self):
        class Boom(RuntimeError):
            pass

        with self.assertRaises(Boom):
            with hj.path_scope(PATH_FAST):
                raise Boom
        self.assertIsNone(hj.path_override())

    def test_scopes_nest_and_unwind_in_order(self):
        with hj.path_scope(PATH_FAST_FAKE):
            self.assertEqual(hj.path_override(), PATH_FAST_FAKE)
            with hj.path_scope(PATH_FAST):
                self.assertEqual(hj.path_override(), PATH_FAST)
            self.assertEqual(hj.path_override(), PATH_FAST_FAKE)
        self.assertIsNone(hj.path_override())

    def test_an_invalid_path_raises_and_changes_nothing(self):
        with self.assertRaises(helion_exc.BackendUnsupported):
            with hj.path_scope("vector-ish"):
                pass
        self.assertIsNone(hj.path_override())

    def test_there_is_no_module_level_mutable_path(self):
        """A plain global would be the very hazard the ContextVar replaces."""
        self.assertFalse(hasattr(hj, "set_path"))
        self.assertFalse(hasattr(hj, "PATH"))
        self.assertFalse(hasattr(hj, "CURRENT_PATH"))

    def test_two_threads_do_not_cross_paths(self):
        seen: dict[str, list] = {"fast": [], "none": []}
        barrier = threading.Barrier(2)

        def worker(which: str) -> None:
            if which == "fast":
                with hj.path_scope(PATH_FAST):
                    barrier.wait()
                    for _ in range(80):
                        seen["fast"].append(hj.path_override())
            else:
                barrier.wait()
                for _ in range(80):
                    seen["none"].append(hj.path_override())

        ts = [threading.Thread(target=worker, args=(w,))
              for w in ("fast", "none")]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(set(seen["fast"]), {PATH_FAST})
        self.assertEqual(set(seen["none"]), {None},
                         "a slow context was rerouted by a concurrent fast one")

    def test_two_async_tasks_do_not_cross_paths(self):
        async def fast_task(results):
            with hj.path_scope(PATH_FAST):
                for _ in range(20):
                    results.append(("fast", hj.path_override()))
                    await asyncio.sleep(0)

        async def slow_task(results):
            for _ in range(20):
                results.append(("none", hj.path_override()))
                await asyncio.sleep(0)

        async def main():
            results: list = []
            await asyncio.gather(fast_task(results), slow_task(results))
            return results

        for tag, val in asyncio.run(main()):
            self.assertEqual(val, PATH_FAST if tag == "fast" else None)


class TestPathSelectionOnKernels(unittest.TestCase):
    """How the selection reaches the shared per-shape kernel object."""

    @classmethod
    def setUpClass(cls):
        cls.k = kernels_by_size((32,))[32]

    def test_the_scope_wins_over_the_instance_attribute(self):
        self.k.path = PATH_SLOW
        with hj.path_scope(PATH_FAST):
            self.assertEqual(self.k.effective_path, PATH_FAST)
        self.assertEqual(self.k.effective_path, PATH_SLOW)

    def test_the_scope_does_not_mutate_the_shared_instance(self):
        """The reason a cached slow instance is never re-labelled fast."""
        self.k.path = PATH_SLOW
        with hj.path_scope(PATH_FAST):
            self.assertEqual(self.k.effective_path, PATH_FAST)
            self.assertEqual(self.k.path, PATH_SLOW,
                             "the scope mutated instance state")
        self.assertEqual(self.k.path, PATH_SLOW)

    def test_the_instance_attribute_still_selects_without_a_scope(self):
        """verify.py and the accepted boards rely on this."""
        self.k.path = PATH_FAST_FAKE
        try:
            self.assertEqual(self.k.effective_path, PATH_FAST_FAKE)
        finally:
            self.k.path = PATH_SLOW

    def test_source_follows_the_selection_at_call_time(self):
        x, y = deterministic_inputs(32)
        self.k.path = PATH_SLOW
        slow = self.k.generate_source(x, y, torch.empty_like(x))
        with hj.path_scope(PATH_FAST):
            fast = self.k.generate_source(x, y, torch.empty_like(x))
        self.assertNotIn("HVX_UVector", slow)
        self.assertIn("HVX_UVector", fast)
        self.assertEqual(self.k.path, PATH_SLOW, "selection leaked into state")


class TestPathFastGeneratedContract(unittest.TestCase):
    """Freeze what the emitter really produces for PATH_FAST, size by size."""

    @classmethod
    def setUpClass(cls):
        cls.k = kernels_by_size(
            SIZES_THAT_COMPILE_FAST + SIZES_THAT_REFUSE_FAST)

    def _fast_source(self, n: int) -> str:
        x, y = deterministic_inputs(n)
        with hj.path_scope(PATH_FAST):
            return self.k[n].generate_source(x, y, torch.empty_like(x))

    def test_the_full_tile_sizes_compile_to_hvx(self):
        for n in SIZES_THAT_COMPILE_FAST:
            src = self._fast_source(n)
            self.assertIn("#include <hexagon_types.h>", src)
            self.assertIn("#include <hexagon_protos.h>", src)
            self.assertIn("HVX_UVector", src)
            self.assertIn("Q6_Vqf32_vadd_VsfVsf", src)
            self.assertIn("Q6_Vsf_equals_Vqf32", src)

    def test_the_tail_sizes_are_refused_by_the_hvx_emitter(self):
        """The 1-D HVX path will not emit a masked vector access.

        Helion bakes a tail mask into every non-multiple-of-32 size; the HVX
        translator refuses it rather than doing an out-of-bounds vector load.
        Pinned so a later change that makes tails compile has to update the
        contract deliberately.
        """
        for n in SIZES_THAT_REFUSE_FAST:
            with self.assertRaises(helion_exc.BackendUnsupported) as cm:
                self._fast_source(n)
            self.assertIn(MASK_REFUSAL, str(cm.exception))

    def test_the_signature_matches_slow(self):
        fast = self._fast_source(128)
        self.assertIn('extern "C" void ', fast)
        spec = dj.launch_spec_from_source(fast, PATH_FAST)
        self.assertEqual(spec.tensor_arity, 3)
        self.assertEqual(spec.pid_param, "pid")
        self.assertEqual(spec.block_size, BLOCK)
        self.assertEqual(spec.shape_policy, dj.ShapePolicy.MULTIPLE_OF_BLOCK)

    def test_the_qf32_narrowing_order_is_the_m44_sequence(self):
        """Vsf inputs -> Q6_Vqf32_vadd_VsfVsf -> Vsf_equals_Vqf32 -> Vsf out.

        The order that governs whether the frozen fp32 envelope may be reused.
        """
        fast = self._fast_source(32)
        add_at = fast.index("Q6_Vqf32_vadd_VsfVsf")
        narrow_at = fast.index("Q6_Vsf_equals_Vqf32")
        # the narrow wraps the add: equals(vadd(load, load_1))
        self.assertLess(narrow_at, add_at,
                        "the narrow must be the OUTER call over the add")
        store_at = fast.index("HVX_UVector*)((out")
        self.assertLess(add_at, store_at)

    def test_32_and_128_emit_identical_fast_text(self):
        import hashlib
        h32 = hashlib.sha256(self._fast_source(32).encode()).hexdigest()
        h128 = hashlib.sha256(self._fast_source(128).encode()).hexdigest()
        self.assertEqual(h32, h128,
                         "full-tile fast sizes differ only by grid")

    def test_fast_source_differs_from_slow_and_fast_fake(self):
        import hashlib
        x, y = deterministic_inputs(128)
        with hj.path_scope(PATH_FAST):
            fast = self.k[128].generate_source(x, y, torch.empty_like(x))
        with hj.path_scope(PATH_SLOW):
            slow = self.k[128].generate_source(x, y, torch.empty_like(x))
        with hj.path_scope(PATH_FAST_FAKE):
            fake = self.k[128].generate_source(x, y, torch.empty_like(x))
        self.assertEqual(hashlib.sha256(slow.encode()).hexdigest(),
                         hashlib.sha256(fake.encode()).hexdigest(),
                         "slow and fast_fake are identical text for this kernel")
        self.assertNotEqual(hashlib.sha256(fast.encode()).hexdigest(),
                            hashlib.sha256(slow.encode()).hexdigest(),
                            "fast must differ from slow -- it has HVX")

    def test_the_scalar_tail_loop_is_present_in_the_source(self):
        """It compiles away at block 32, but the source carries it."""
        fast = self._fast_source(32)
        self.assertEqual(fast.count("for ("), 2,
                         "a vector loop and a scalar tail loop")


class TestPathParticipatesInBuildKey(unittest.TestCase):
    """Path must key the build so a fast result is never a slow artifact."""

    def test_fast_and_slow_specs_of_identical_text_differ(self):
        spec_slow = dj.launch_spec_from_source(_slow_src(), PATH_SLOW)
        spec_fake = dj.launch_spec_from_source(_slow_src(), PATH_FAST_FAKE)
        self.assertNotEqual(spec_slow.sha256(), spec_fake.sha256())

    def test_the_launch_spec_records_the_path(self):
        spec = dj.launch_spec_from_source(_slow_src(), PATH_FAST)
        self.assertEqual(spec.lowering_path, PATH_FAST)


def _slow_src() -> str:
    return (
        '#include <cmath>\n'
        'extern "C" void _helion_gap_b1_add(float* x, float* y, float* out, '
        'const int* pid) {\n'
        '    const int _BLOCK_SIZE_0 = 32;\n'
        '    for (int _lane = 0; _lane < _BLOCK_SIZE_0; _lane++) {\n'
        '        auto indices_0 = ((pid[0] * _BLOCK_SIZE_0) + _lane);\n'
        '        (*((out + indices_0))) = (*((x + indices_0))) + '
        '(*((y + indices_0)));\n'
        '    }\n'
        '}\n'
    )


class TestHistoricalMonkeypatchIsNotTheApi(unittest.TestCase):
    """The B2.1 driver's PathSelection must not be a backend surface."""

    def test_no_backend_module_patches_the_kernel_init(self):
        src = inspect.getsource(hj)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if (isinstance(tgt, ast.Attribute)
                            and tgt.attr == "__init__"):
                        self.fail("hexagon_jit patches __init__ somewhere")


if __name__ == "__main__":
    unittest.main()
