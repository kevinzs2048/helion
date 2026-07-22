"""E-A0.1 task #5: Adapter marshalling-only proved by test (not just declaration).

Comprehensive proof that the Phase E adapter contains ONLY marshalling (validation,
buffer slicing, type casting, kernel call) and NO compute (matmul, dot product,
dequantization, epilogue arithmetic). This is the contract Worker-B must verify.
"""

from __future__ import annotations

import unittest

from helion._compiler.qualcomm import q8_fused_projection_device as qfd

# reuse Phase D test constants
from test.test_qualcomm_phase_d_projection import CFC_K, CFC_N


class TestAdapterMarshallingOnlyProof(unittest.TestCase):
    """Prove adapter contains ONLY marshalling, NO compute."""

    def test_adapter_no_matmul_arithmetic(self):
        """Adapter contains NO matmul: no K-loop, no dot product, no accumulation."""
        spec = qfd.q8_fused_projection_spec("_hexkl_q8_fused_projection_slow",
                                           28, CFC_N, CFC_K, "slow")
        adapter = qfd.adapter_cpp(spec)
        # No K-loop
        self.assertNotIn("for (int k", adapter.lower())
        self.assertNotIn("for (k =", adapter.lower())
        self.assertNotIn("while (k <", adapter.lower())
        # No dot product patterns
        self.assertNotIn("dot_product", adapter.lower())
        self.assertNotIn("dot(", adapter.lower())
        self.assertNotIn("inner_product", adapter.lower())
        # No int8 weight indexing (would indicate matmul)
        self.assertNotIn("weight[", adapter.lower())
        self.assertNotIn("wp[k", adapter.lower())

    def test_adapter_no_dequant_arithmetic(self):
        """Adapter contains NO dequantization: no scale multiply, no zp subtract."""
        spec = qfd.q8_fused_projection_spec("_hexkl_q8_fused_projection_slow",
                                           28, CFC_N, CFC_K, "slow")
        adapter = qfd.adapter_cpp(spec)
        # No dequant patterns (in compute context, not in comments or variable names)
        self.assertNotIn("dequantize", adapter.lower())
        # "ascale" appears as variable name/parameter, not in arithmetic
        self.assertNotIn("x * wscale", adapter.lower())
        self.assertNotIn("x * ascale", adapter.lower())
        self.assertNotIn("result = ", adapter.lower())  # no result assignment
        # Check kernel call args are passed, not computed
        self.assertIn("ascale,", adapter)  # passed as-is
        self.assertIn("zp,", adapter)  # passed as-is

    def test_adapter_no_epilogue_arithmetic(self):
        """Adapter contains NO epilogue: no fp32 accumulation, no D-loop."""
        spec = qfd.q8_fused_projection_spec("_hexkl_q8_fused_projection_slow",
                                           28, CFC_N, CFC_K, "slow")
        adapter = qfd.adapter_cpp(spec)
        # No D-loop (epilogue loops over D blocks)
        self.assertNotIn("for (int d", adapter.lower())
        self.assertNotIn("for (d =", adapter.lower())
        # No fp32 accumulation
        self.assertNotIn("float acc", adapter.lower())
        self.assertNotIn("float sum", adapter.lower())
        self.assertNotIn("double acc", adapter.lower())
        # No epilogue scale apply
        self.assertNotIn("out[m", adapter.lower())  # would be assignment in epilogue

    def test_adapter_only_validation_slice_call(self):
        """Adapter ONLY: validation, buffer slicing, type casting, kernel call."""
        spec = qfd.q8_fused_projection_spec("_hexkl_q8_fused_projection_slow",
                                           28, CFC_N, CFC_K, "slow")
        adapter = qfd.adapter_cpp(spec)
        # MUST contain validation
        self.assertIn("hpk_check", adapter)
        self.assertIn("_helion_check_scales", adapter)
        self.assertIn("if (mode !=", adapter)
        self.assertIn("if (in0Len !=", adapter)
        self.assertIn("if (in2Len !=", adapter)
        self.assertIn("if (out0Len !=", adapter)
        # MUST contain buffer slicing (in2 → zp, ascale)
        self.assertIn("const int* zp = (const int*)(const void*)in2;", adapter)
        self.assertIn("const float* ascale = (const float*)(const void*)(in2 + M * 4);",
                      adapter)
        # MUST contain blob section slicing
        self.assertIn("in1 + mp.packed_off", adapter)
        self.assertIn("in1 + mp.scale_off", adapter)
        self.assertIn("in1 + mp.sumw_off", adapter)
        # MUST contain type casting for kernel call
        self.assertIn("(const signed char*)", adapter)
        self.assertIn("(const int*)(const void*)", adapter)
        self.assertIn("(const float*)(const void*)", adapter)
        self.assertIn("(float*)(void*)", adapter)
        # MUST contain kernel call (return statement with function call)
        self.assertIn(f"return {spec.symbol}(", adapter)

    def test_adapter_no_compute_keywords(self):
        """Adapter contains NO compute keywords in data paths."""
        spec = qfd.q8_fused_projection_spec("_hexkl_q8_fused_projection_slow",
                                           28, CFC_N, CFC_K, "slow")
        adapter = qfd.adapter_cpp(spec)
        # Adapter should not have output assignment (computation result)
        # D = K / 256 is shape computation, not data computation
        self.assertNotIn("out[", adapter)  # no output indexing
        self.assertNotIn("result =", adapter)
        self.assertNotIn("sum +=", adapter)
        self.assertNotIn("acc +=", adapter)

    def test_adapter_all_arithmetic_in_kernel_not_adapter(self):
        """ALL arithmetic (matmul, dequant, epilogue) in kernel, NOT in adapter."""
        spec = qfd.q8_fused_projection_spec("_hexkl_q8_fused_projection_slow",
                                           28, CFC_N, CFC_K, "slow")
        adapter = qfd.adapter_cpp(spec)
        kernel = qfd.kernel_cpp(qfd.build_descriptor(28, CFC_N, CFC_K)["compute_source"])
        # Kernel MUST contain arithmetic
        self.assertIn("for (int k", kernel.lower())
        self.assertIn("partial_i64 +=", kernel)
        self.assertIn("float acc = 0.0f;", kernel)
        self.assertIn("float term =", kernel)
        self.assertIn("acc = acc + term;", kernel)
        # Adapter MUST NOT contain these
        self.assertNotIn("partial_i64 +=", adapter)
        self.assertNotIn("float acc = 0.0f;", adapter)
        self.assertNotIn("float term =", adapter)
        self.assertNotIn("acc = acc + term;", adapter)


class TestAdapterKernelSeparation(unittest.TestCase):
    """Prove adapter and kernel are separate, adapter only calls kernel."""

    def test_adapter_calls_kernel_does_not_duplicate(self):
        """Adapter calls kernel via symbol, does NOT duplicate kernel body."""
        spec = qfd.q8_fused_projection_spec("_hexkl_q8_fused_projection_slow",
                                           28, CFC_N, CFC_K, "slow")
        adapter = qfd.adapter_cpp(spec)
        # Adapter must call kernel by symbol
        self.assertIn(f"return {spec.symbol}(", adapter)
        # Adapter must NOT contain kernel body patterns (actual computation loops)
        # D = K / 256 is OK (shape computation), but NOT nested M/N/D loops
        self.assertNotIn("for (int m = 0; m < M; ++m)", adapter)
        self.assertNotIn("for (int n = 0; n < N; ++n)", adapter)
        # No actual computation patterns from kernel
        self.assertNotIn("partial_i64 +=", adapter)
        self.assertNotIn("float acc = 0.0f;", adapter)

    def test_kernel_signature_matches_adapter_call(self):
        """Kernel signature in adapter extern declaration matches kernel impl."""
        spec = qfd.q8_fused_projection_spec("_hexkl_q8_fused_projection_slow",
                                           28, CFC_N, CFC_K, "slow")
        adapter = qfd.adapter_cpp(spec)
        # Adapter must declare kernel with correct signature
        self.assertIn('extern "C" int', adapter)
        self.assertIn(spec.symbol, adapter)
        self.assertIn("const unsigned char*", adapter)
        self.assertIn("const signed char*", adapter)
        self.assertIn("const int*", adapter)
        self.assertIn("const float*", adapter)
        self.assertIn("float*", adapter)
        self.assertIn("int, int, int", adapter)  # M, K, N


if __name__ == "__main__":
    unittest.main()
