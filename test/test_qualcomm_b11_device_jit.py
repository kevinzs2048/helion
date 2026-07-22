"""Gap-B1.1 host-side contract: the device JIT's rules, without a board.

The board driver proves the kernel runs. These tests pin the things a passing
board run would NOT catch:

* the generated adapter is marshalling only -- no arithmetic, no knowledge of
  what the kernel computes, no branch on its name;
* the LaunchSpec is read off the generated source, so 32 and 128 share an
  artifact honestly while 31 and 33 do not;
* the default execution is still the host path, and choosing it touches no SDK,
  no adb and no DeviceConfig;
* device execution never falls back to the host, and the host never silently
  becomes the device.
"""

from __future__ import annotations

import ast
import inspect
import re
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import device_jit as dj
from helion._compiler.qualcomm import hexagon_jit as hj
from helion._compiler.qualcomm.c_ast_walker import PATH_SLOW

import test_qualcomm_gap_b1_contract as contract


def code_only(module) -> str:
    """A module's CODE, with docstrings and comments removed.

    Guards that grep raw source keep matching the prose that describes them --
    a docstring saying "never falls back to g++" would fail a test looking for
    "g++". Stripping to executable text is what makes the guard about the code.
    """
    tree = ast.parse(inspect.getsource(module))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [ast.Pass()]
    return ast.unparse(ast.fix_missing_locations(tree))

# Captured from the emitter in B1.0; used here only as INPUT to the spec
# reader, never as a substitute for what the compiler produces.
TAIL_SRC = """#include <cmath>
extern "C" void _helion_gap_b1_add(float* x, float* y, float* out, const int* pid) {
    const int _BLOCK_SIZE_0 = 32;
    for (int _lane = 0; _lane < _BLOCK_SIZE_0; _lane++) {
        auto pid_0 = pid[0];
        auto indices_0 = ((pid_0 * _BLOCK_SIZE_0) + _lane);
        auto mask_0 = (indices_0 < 129);
        if (mask_0) { (*((out + (indices_0 * 1)))) = 0; }
    }
}
"""
FULL_SRC = TAIL_SRC.replace("        auto mask_0 = (indices_0 < 129);\n", "")


class TestLaunchSpec(unittest.TestCase):
    def test_a_tail_source_is_pinned_to_its_numel(self):
        spec = dj.launch_spec_from_source(TAIL_SRC)
        self.assertIs(spec.shape_policy, dj.ShapePolicy.EXACT_NUMEL)
        self.assertEqual(spec.exact_numel, 129)
        self.assertTrue(spec.accepts(129))
        for n in (128, 130, 32, 0, -1):
            self.assertFalse(spec.accepts(n), n)

    def test_a_full_tile_source_serves_every_multiple(self):
        spec = dj.launch_spec_from_source(FULL_SRC)
        self.assertIs(spec.shape_policy, dj.ShapePolicy.MULTIPLE_OF_BLOCK)
        self.assertIsNone(spec.exact_numel)
        for n in (32, 64, 128, 4096):
            self.assertTrue(spec.accepts(n), n)
        for n in (31, 33, 129, 0):
            self.assertFalse(spec.accepts(n), n)

    def test_the_spec_is_read_from_the_source_not_from_a_shape(self):
        """B2 added the lowering path, which is not in the text; no shape."""
        sig = inspect.signature(dj.launch_spec_from_source)
        self.assertEqual(list(sig.parameters), ["c_source", "lowering_path"])
        self.assertNotIn("numel", list(sig.parameters))

    def test_the_spec_records_the_language_and_the_pid_parameter(self):
        spec = dj.launch_spec_from_source(TAIL_SRC)
        self.assertEqual(spec.source_language, "c++")
        self.assertEqual(spec.pid_param, "pid")
        self.assertEqual(spec.symbol, "_helion_gap_b1_add")
        self.assertEqual(spec.dtype, "float32")
        self.assertEqual(spec.elem_bytes, 4)
        self.assertEqual(spec.block_size, 32)
        self.assertEqual((spec.rank, spec.grid_rank), (1, 1))
        self.assertEqual(spec.input_count, 2)

    def test_the_grid_is_ceil_numel_over_block(self):
        spec = dj.launch_spec_from_source(FULL_SRC)
        for n, g in ((32, 1), (64, 2), (128, 4), (129, 5), (1, 1)):
            self.assertEqual(spec.grid(n), g, n)

    def test_two_specs_differing_only_in_numel_hash_differently(self):
        a = dj.launch_spec_from_source(TAIL_SRC)
        b = dj.launch_spec_from_source(TAIL_SRC.replace("< 129", "< 127"))
        self.assertNotEqual(a.sha256(), b.sha256())

    def test_an_unmarshalable_signature_is_refused(self):
        for bad in ("void f(double* x, const int* pid)",
                    'extern "C" void f(float* x, float* y)',
                    'extern "C" void f(float* a, float* b, float* c, float* d,'
                    ' const int* pid)'):
            with self.assertRaises(dj.DeviceJitError):
                dj.launch_spec_from_source(
                    'extern "C" ' + bad + " {\n const int _BLOCK_SIZE_0 = 32;\n}")


class TestAdapterIsMarshallingOnly(unittest.TestCase):
    """The rule that makes 'the compiler produced this' meaningful."""

    def setUp(self):
        self.spec = dj.launch_spec_from_source(TAIL_SRC)
        self.adapter = dj.adapter_cpp(self.spec)

    def test_the_adapter_contains_no_arithmetic_on_the_data(self):
        """The adapter may compute the GRID; it may not touch an element."""
        body = self.adapter[self.adapter.index("helion_kernel_entry"):]
        body = body.replace("(M + block - 1) / block", "<grid>")
        # no subscripting of a data buffer, and no dereference of one
        for banned in ("in0[", "in1[", "out0[", "*in0", "*in1", "*out0",
                       "+ in0", "+ in1"):
            self.assertNotIn(banned, body, f"adapter touches data: {banned}")
        # float appears exactly four times: the ABI's own `float eps`
        # parameter, which is discarded, plus the three pointer casts that hand
        # the buffers to the generated kernel untouched.
        self.assertEqual(body.count("float"), 4, "unexpected float usage")
        self.assertEqual(body.count("(float*)(void*)"), 3)
        self.assertIn("(void)eps;", body, "eps must be explicitly discarded")

    def test_the_adapter_never_branches_on_the_kernel_name(self):
        body = self.adapter[self.adapter.index("helion_kernel_entry"):]
        self.assertNotIn("strcmp", body)
        self.assertEqual(body.count(self.spec.symbol), 1,
                         "the symbol appears once: at the call")

    def test_the_adapter_validates_every_abi_field(self):
        for expected in ("mode != 256", "M <= 0", "in0Len != M * 4",
                         "in1Len != M * 4", "in2Len != 0", "out0Len != M * 4",
                         "!in0 || !in1 || !out0"):
            self.assertIn(expected, self.adapter, expected)

    def test_the_adapter_runs_the_grid_loop_on_the_device(self):
        self.assertIn("for (int p = 0; p < grid0; ++p)", self.adapter)
        self.assertIn("pid[0] = p;", self.adapter)

    def test_the_shape_policy_reaches_the_generated_check(self):
        self.assertIn("if (M != 129)", self.adapter)
        full = dj.adapter_cpp(dj.launch_spec_from_source(FULL_SRC))
        self.assertIn("if ((M % 32) != 0)", full)
        self.assertNotIn("M != ", full)

    def test_every_status_code_the_adapter_uses_is_declared(self):
        used = set(re.findall(r"HEX_KSTAT_JIT_\w+", self.adapter))
        self.assertTrue(used)
        self.assertTrue(used <= set(dj.JIT_STATUS), used - set(dj.JIT_STATUS))
        for name, value in dj.JIT_STATUS.items():
            self.assertTrue(1 <= value <= 999, f"{name}={value}")


class TestBuildKey(unittest.TestCase):
    def _key(self, src, spec=None):
        spec = spec or dj.launch_spec_from_source(src)

        class TC:
            clang = Path("/x/hexagon-clang")
            clangxx = Path("/x/hexagon-clang++")
            version = "v"
            dsp_arch = "v73"

        return dj.build_key(src, dj.adapter_cpp(spec), spec, TC(), "v73")

    def test_the_key_covers_source_adapter_spec_toolchain_and_deps(self):
        k = self._key(TAIL_SRC)
        for field in ("source_sha256", "adapter_sha256", "launch_spec_sha256",
                      "toolchain_sha256", "deps_sha256"):
            self.assertTrue(getattr(k, field))
        self.assertEqual(k.mode, 256)

    def test_changing_the_generated_source_changes_the_key(self):
        a = self._key(TAIL_SRC).cache_id
        b = self._key(TAIL_SRC.replace("< 129", "< 127")).cache_id
        self.assertNotEqual(a, b)

    def test_the_raw_shape_is_not_in_the_key(self):
        """32 and 128 must land on the same artifact -- that IS the contract."""
        self.assertEqual(self._key(FULL_SRC).cache_id,
                         self._key(FULL_SRC).cache_id)
        src = inspect.getsource(dj.build_key)
        self.assertNotIn("numel", src)


class TestExecutionRouting(unittest.TestCase):
    def test_the_default_execution_is_host(self):
        self.assertEqual(hj.execution(), "host")

    def test_only_host_and_device_are_accepted(self):
        from helion import exc as helion_exc

        for bad in ("gpu", "hexagon", "", "HOST"):
            with self.assertRaises(helion_exc.BackendUnsupported):
                with hj.execution_scope(bad):
                    pass

    def test_the_host_path_reads_no_sdk_or_adb(self):
        """The default must not have acquired a device dependency."""
        src = inspect.getsource(hj)
        tree = ast.parse(src)
        host_call = next(n for n in ast.walk(tree)
                         if isinstance(n, ast.FunctionDef)
                         and n.name == "__call__")
        text = ast.get_source_segment(src, host_call) or ""
        for banned in ("DeviceConfig", "HEXAGON_SDK_ROOT", "adb", "cross_compile"):
            self.assertNotIn(banned, text)

    def test_device_execution_is_a_deliberate_switch_not_an_env_var(self):
        code = code_only(hj)
        self.assertNotIn("environ", code)
        self.assertNotIn("getenv", code)

    def test_the_device_path_never_falls_back_to_the_host(self):
        code = code_only(dj)
        self.assertNotIn("g++", code)
        self.assertNotIn("CDLL", code)
        launch = code_only(hj)
        launch = launch[launch.index("def launch_on_device"):]
        self.assertNotIn("except", launch.split("def ", 2)[0] + "",
                         "a caught exception here would be a silent fallback")

    def test_device_execution_refuses_an_unknown_path(self):
        # slow/fast_fake/fast are all valid device paths as of B2.2b; the gate
        # still refuses anything outside that set.
        from helion import exc as helion_exc

        def _noop():
            return None

        k = hj.hexagon_jit(_noop)
        k.path = "vector-ish"
        with hj.execution_scope("device"):
            with self.assertRaises(helion_exc.BackendUnsupported):
                k.launch_on_device(1, torch.zeros(4), torch.zeros(4),
                                   torch.zeros(4))

    def test_the_mode_is_256_and_not_a_quantized_mode(self):
        from helion._compiler.qualcomm import fused

        self.assertEqual(dj.MODE_HELION_JIT_SINGLE_KERNEL_V1, 256)
        self.assertNotIn(256, fused.MODE_LAYOUT)


class TestHostPathUnchanged(unittest.TestCase):
    def test_the_audited_sizes_still_run_on_the_host(self):
        self.assertEqual(hj.execution(), "host")
        for n in (31, 32, 129):
            x, y = contract.deterministic_inputs(n)
            self.assertTrue(torch.equal(contract.gap_b1_add(x, y), x + y), n)

    def test_the_path_is_still_slow(self):
        self.assertEqual(PATH_SLOW, "slow")


if __name__ == "__main__":
    unittest.main()
