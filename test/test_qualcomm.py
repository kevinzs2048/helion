from __future__ import annotations

import unittest

import torch

import helion
import helion.language as hl
from helion._compiler.backend import Backend
from helion._compiler.backend_registry import get_backend_class
from helion._compiler.backend_registry import list_backends


class TestQualcommBackendRegistration(unittest.TestCase):
    def test_qualcomm_backend_is_registered(self) -> None:
        self.assertIn("qualcomm", list_backends())

    def test_qualcomm_backend_instantiates_with_name(self) -> None:
        cls = get_backend_class("qualcomm")
        instance = cls()
        self.assertIsInstance(instance, Backend)
        self.assertEqual(instance.name, "qualcomm")


class TestHexagonCWalker(unittest.TestCase):
    def test_name_node_translates_to_identifier(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import translate_expr

        node = ast.parse("pid", mode="eval").body
        self.assertEqual(translate_expr(node), "pid")

    def test_unknown_node_fails_loudly(self) -> None:
        import ast

        from helion import exc
        from helion._compiler.qualcomm.c_ast_walker import translate_expr

        node = ast.parse("lambda: 0", mode="eval").body
        with self.assertRaises(exc.BackendUnsupported):
            translate_expr(node)

    def test_int_constant_translates_to_literal(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import translate_expr

        node = ast.parse("256", mode="eval").body
        self.assertEqual(translate_expr(node), "256")

    def test_add_and_mul_translate_to_parenthesized_infix(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import translate_expr

        add = ast.parse("offset_0 + pid_0", mode="eval").body
        self.assertEqual(translate_expr(add), "(offset_0 + pid_0)")
        mul = ast.parse("pid_0 * 256", mode="eval").body
        self.assertEqual(translate_expr(mul), "(pid_0 * 256)")

    def test_subscript_translates_to_c_index(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import translate_expr

        node = ast.parse("pid[0]", mode="eval").body
        self.assertEqual(translate_expr(node), "pid[0]")

    def test_tl_arange_translates_to_lane_var(self) -> None:
        # In the serial slow path the tile's arange *is* the block loop, so it
        # lowers to the loop index variable.
        import ast

        from helion._compiler.qualcomm.c_ast_walker import translate_expr

        node = ast.parse("tl.arange(0, 256)", mode="eval").body
        self.assertEqual(translate_expr(node, lane_var="_lane"), "_lane")

    def test_tl_arange_without_lane_context_fails_loudly(self) -> None:
        import ast

        from helion import exc
        from helion._compiler.qualcomm.c_ast_walker import translate_expr

        node = ast.parse("tl.arange(0, 256)", mode="eval").body
        with self.assertRaises(exc.BackendUnsupported):
            translate_expr(node)

    def test_tl_load_unmasked_translates_to_deref(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import translate_expr

        node = ast.parse("tl.load(x + indices_0 * 1, None)", mode="eval").body
        self.assertEqual(
            translate_expr(node, lane_var="_lane"), "(*((x + (indices_0 * 1))))"
        )

    def test_broadcast_subscript_is_stripped(self) -> None:
        # At a fixed (m, n) iteration a newaxis broadcast is just the base value.
        import ast

        from helion._compiler.qualcomm.c_ast_walker import translate_expr

        self.assertEqual(
            translate_expr(ast.parse("v_5[:, None]", mode="eval").body), "v_5"
        )
        self.assertEqual(
            translate_expr(ast.parse("load_1[None, :]", mode="eval").body), "load_1"
        )

    def test_static_cast_comparison_chain_translates_to_cpp_cast(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import translate_expr

        node = ast.parse("static_cast < float > x", mode="eval").body
        self.assertEqual(translate_expr(node), "static_cast<float>(x)")

    def test_real_comparison_translates_to_c_infix(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import translate_expr

        node = ast.parse("indices_0 < 500", mode="eval").body
        self.assertEqual(translate_expr(node), "(indices_0 < 500)")

    def test_masked_load_translates_to_ternary(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import translate_expr

        node = ast.parse(
            "tl.load(x + indices_0 * 1, mask_0, other=0)", mode="eval"
        ).body
        self.assertEqual(
            translate_expr(node),
            "(mask_0 ? (*((x + (indices_0 * 1)))) : 0)",
        )

    def test_masked_store_translates_to_guarded_assignment(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import translate_stmt

        node = ast.parse("tl.store(out + indices_0 * 1, load, mask_0)").body[0]
        self.assertEqual(
            translate_stmt(node),
            "if (mask_0) { (*((out + (indices_0 * 1)))) = load; }",
        )

    def test_assign_translates_to_auto_declaration(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import translate_stmt

        node = ast.parse("offset_0 = pid_0 * 256").body[0]
        self.assertEqual(
            translate_stmt(node, lane_var="_lane"), "auto offset_0 = (pid_0 * 256);"
        )

    def test_tl_store_translates_to_deref_assignment(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import translate_stmt

        node = ast.parse("tl.store(out + indices_0 * 1, load, None)").body[0]
        self.assertEqual(
            translate_stmt(node, lane_var="_lane"),
            "(*((out + (indices_0 * 1)))) = load;",
        )

    def test_translate_body_wraps_statements_in_serial_block_loop(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import translate_body

        src = "\n".join(
            [
                "pid_0 = pid[0]",
                "offset_0 = pid_0 * _BLOCK_SIZE_0",
                "indices_0 = offset_0 + tl.arange(0, _BLOCK_SIZE_0)",
                "load = tl.load(x + indices_0 * 1, None)",
                "tl.store(out + indices_0 * 1, load, None)",
            ]
        )
        stmts = ast.parse(src).body
        c = translate_body(stmts, lane_var="_lane", block_size_var="_BLOCK_SIZE_0")
        self.assertIn(
            "for (int _lane = 0; _lane < _BLOCK_SIZE_0; _lane++) {", c
        )
        self.assertIn("auto indices_0 = (offset_0 + _lane);", c)
        self.assertIn("(*((out + (indices_0 * 1)))) = load;", c)

    def test_infer_axes_tags_tile_reduction_broadcast_and_reduce(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import infer_axes

        src = "\n".join(
            [
                "indices_0 = offset_0 + tl.arange(0, _BLOCK_SIZE_0)",
                "indices_1 = tl.arange(0, _RDIM_SIZE_1)",
                "x_tile = tl.load(x + indices_0[:, None] * 32 + "
                "indices_1[None, :] * 1, None)",
                "v_0 = x_tile * x_tile",
                "s = tl.sum(v_0, 1)",
                "v_3 = s + eps",
            ]
        )
        stmts = ast.parse(src).body
        axes = infer_axes(stmts)
        self.assertEqual(axes["indices_0"], frozenset({"M"}))
        self.assertEqual(axes["indices_1"], frozenset({"N"}))
        self.assertEqual(axes["x_tile"], frozenset({"M", "N"}))
        self.assertEqual(axes["v_0"], frozenset({"M", "N"}))
        # tl.sum over dim 1 (N) reduces the N axis away -> per-row scalar (M)
        self.assertEqual(axes["s"], frozenset({"M"}))
        self.assertEqual(axes["v_3"], frozenset({"M"}))

    def test_infer_axes_sees_through_static_cast_wrapped_reduction(self) -> None:
        # Real codegen wraps the reduction in a cast that parses as a Python
        # comparison chain: mean = static_cast<float>(tl.sum(v, 1)).
        import ast

        from helion._compiler.qualcomm.c_ast_walker import infer_axes

        src = "\n".join(
            [
                "indices_0 = tl.arange(0, _BLOCK_SIZE_0)",
                "indices_1 = tl.arange(0, _RDIM_SIZE_1)",
                "v_0 = indices_0[:, None] * indices_1[None, :]",
                "mean = static_cast < float > tl.sum(v_0, 1)",
            ]
        )
        axes = infer_axes(ast.parse(src).body)
        self.assertEqual(axes["v_0"], frozenset({"M", "N"}))
        self.assertEqual(axes["mean"], frozenset({"M"}))

    def test_split_phases_partitions_rms_like_body(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import infer_axes
        from helion._compiler.qualcomm.c_ast_walker import split_phases

        src = "\n".join(
            [
                "pid_0 = pid[0]",
                "offset_0 = pid_0 * _BLOCK_SIZE_0",
                "indices_0 = offset_0 + tl.arange(0, _BLOCK_SIZE_0)",
                "indices_1 = tl.arange(0, _RDIM_SIZE_1)",
                "x_tile = tl.load(x + indices_0[:, None] * 32 + "
                "indices_1[None, :] * 1, None)",
                "v_0 = x_tile * x_tile",
                "mean = static_cast < float > tl.sum(v_0, 1)",
                "v_3 = mean / 32",
                "v_4 = v_3 + eps",
                "v_5 = rsqrt(v_4)",
                "subscript = v_5[:, None]",
                "v_6 = x_tile * subscript",
                "load_1 = tl.load(weight + indices_1 * 1, None)",
                "v_7 = load_1[None, :]",
                "v_8 = v_6 * v_7",
                "tl.store(out + indices_0[:, None] * 32 + "
                "indices_1[None, :] * 1, v_8, None)",
            ]
        )
        stmts = ast.parse(src).body
        ph = split_phases(stmts, infer_axes(stmts))

        def names(bucket: object) -> list[str]:
            out = []
            for s in bucket:  # type: ignore[attr-defined]
                if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name):
                    out.append(s.targets[0].id)
            return out

        self.assertEqual(names(ph.prelude), ["pid_0", "offset_0"])
        self.assertEqual(names(ph.index_defs), ["indices_0", "indices_1"])
        self.assertEqual(names(ph.phase1), ["x_tile", "v_0"])
        self.assertEqual(names(ph.reduction), ["mean"])
        self.assertEqual(names(ph.finalize), ["v_3", "v_4", "v_5", "subscript"])
        self.assertEqual(names(ph.phase2), ["v_6", "load_1", "v_7", "v_8"])
        self.assertEqual(len(ph.store), 1)

    def test_emit_kernel_c_full_compilable_function(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import emit_kernel_c

        src = "\n".join(
            [
                "pid_0 = pid[0]",
                "offset_0 = pid_0 * _BLOCK_SIZE_0",
                "indices_0 = offset_0 + tl.arange(0, _BLOCK_SIZE_0)",
                "load = tl.load(x + indices_0 * 1, None)",
                "tl.store(out + indices_0 * 1, load, None)",
            ]
        )
        stmts = ast.parse(src).body
        c = emit_kernel_c(
            name="_helion_copy_kernel",
            params=[("float*", "x"), ("float*", "out")],
            stmts=stmts,
            block_sizes={"_BLOCK_SIZE_0": 256},
        )
        self.assertIn(
            "void _helion_copy_kernel(float* x, float* out, const int* pid) {", c
        )
        self.assertIn("const int _BLOCK_SIZE_0 = 256;", c)
        self.assertIn("for (int _lane = 0; _lane < _BLOCK_SIZE_0; _lane++) {", c)


class TestHexagonHvxWalker(unittest.TestCase):
    """HVX fast-path lowering: data statements become whole-vector ops
    (32 floats/op via HVX_UVector); index math stays scalar."""

    def test_hvx_load_is_vector_load(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import translate_stmt_hvx

        node = ast.parse("load = tl.load(x + indices_0 * 1, None)").body[0]
        self.assertEqual(
            translate_stmt_hvx(node),
            "HVX_Vector load = (*((HVX_UVector*)((x + (indices_0 * 1)))));",
        )

    def test_hvx_store_is_vector_store(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import translate_stmt_hvx

        node = ast.parse("tl.store(out + indices_0 * 1, load, None)").body[0]
        self.assertEqual(
            translate_stmt_hvx(node),
            "*((HVX_UVector*)((out + (indices_0 * 1)))) = load;",
        )

    def test_emit_kernel_c_hvx_vector_loop_plus_scalar_tail(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import emit_kernel_c_hvx

        src = "\n".join(
            [
                "pid_0 = pid[0]",
                "offset_0 = pid_0 * _BLOCK_SIZE_0",
                "indices_0 = offset_0 + tl.arange(0, _BLOCK_SIZE_0)",
                "load = tl.load(x + indices_0 * 1, None)",
                "load_1 = tl.load(y + indices_0 * 1, None)",
                "v_0 = load + load_1",
                "tl.store(out + indices_0 * 1, v_0, None)",
            ]
        )
        c = emit_kernel_c_hvx(
            "_helion_add",
            [("float*", "x"), ("float*", "y"), ("float*", "out")],
            ast.parse(src).body,
            {"_BLOCK_SIZE_0": 128},
        )
        # vector loop: HVX unaligned load/store + arch-aware qf32 add
        self.assertIn("for (; _i + 32 <= _BLOCK_SIZE_0; _i += 32) {", c)
        self.assertIn(
            "HVX_Vector load = (*((HVX_UVector*)((x + (indices_0 * 1)))));", c
        )
        self.assertIn(
            "HVX_Vector v_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(load, load_1));",
            c,
        )
        self.assertIn("*((HVX_UVector*)((out + (indices_0 * 1)))) = v_0;", c)
        # scalar tail: same body, slow-path lowering
        self.assertIn("for (; _i < _BLOCK_SIZE_0; _i++) {", c)
        self.assertIn("auto v_0 = (load + load_1);", c)

    def test_emit_reduction_hvx_has_accumulate_hreduce_splat_and_map(self) -> None:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import (
            emit_reduction_kernel_c_hvx,
        )

        src = "\n".join(
            [
                "pid_0 = pid[0]",
                "offset_0 = pid_0 * _BLOCK_SIZE_0",
                "indices_0 = offset_0 + tl.arange(0, _BLOCK_SIZE_0)",
                "indices_1 = tl.arange(0, _RDIM_SIZE_1)",
                "xt = tl.load(x + indices_0[:, None] * 64 + "
                "indices_1[None, :] * 1, None)",
                "v_0 = xt * xt",
                "ms = static_cast < float > tl.sum(v_0, 1)",
                "v_3 = ms / 64",
                "v_4 = v_3 + eps",
                "v_5 = rsqrt(v_4)",
                "subscript = v_5[:, None]",
                "v_6 = xt * subscript",
                "load_1 = tl.load(weight + indices_1 * 1, None)",
                "v_7 = load_1[None, :]",
                "v_8 = v_6 * v_7",
                "tl.store(out + indices_0[:, None] * 64 + "
                "indices_1[None, :] * 1, v_8, None)",
            ]
        )
        c = emit_reduction_kernel_c_hvx(
            "_helion_rms",
            [("float*", "x"), ("float*", "weight"), ("float*", "out"),
             ("float", "eps"), ("int", "_RDIM_SIZE_1")],
            ast.parse(src).body,
            {"_BLOCK_SIZE_0": 8},
        )
        # phase-1: vector accumulate + rotate-add horizontal reduce
        self.assertIn("HVX_Vector _vacc_0 = Q6_V_vzero();", c)
        self.assertIn(
            "_vacc_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(_vacc_0, v_0));", c
        )
        self.assertIn("Q6_V_vror_VR(_vacc_0, _b)", c)
        self.assertIn("_acc_0 += ((const float*)&_vacc_0)[0];", c)
        # per-row scalar splat for the map phase
        self.assertIn(
            "HVX_Vector _spl_subscript = Q6_V_vsplat_R(*(const int*)(&subscript));", c
        )
        self.assertIn(
            "HVX_Vector v_6 = Q6_Vsf_equals_Vqf32("
            "Q6_Vqf32_vmpy_VsfVsf(xt, _spl_subscript));",
            c,
        )

    def test_hvx_float_add_uses_v73_qf32_sequence(self) -> None:
        # v73 has no direct sf+sf vector add; float add lowers to qf32 accumulate
        # then convert back to IEEE (arch-aware op mapping).
        import ast

        from helion._compiler.qualcomm.c_ast_walker import translate_stmt_hvx

        node = ast.parse("v = a + b").body[0]
        self.assertEqual(
            translate_stmt_hvx(node),
            "HVX_Vector v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));",
        )


class TestQualcommVerifyHarness(unittest.TestCase):
    def test_fake_fast_path_is_bitwise_zero_vs_slow_at_runtime(self) -> None:
        from helion._compiler.qualcomm.verify import verify_paths

        @helion.kernel(
            backend="qualcomm", configs=[helion.Config(block_sizes=[128])]
        )
        def dbl(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t] + x[t]
            return out

        diff = verify_paths(dbl, (torch.randn(256),))
        self.assertEqual(diff, 0.0)


class TestLoweringPathSelection(unittest.TestCase):
    """fast/slow path selection. The fake-fast-path emits the *same* code as the
    slow path (bitwise-identical) so the verify pipeline can be validated at zero
    residual before real HVX instructions introduce their own error."""

    _RMS_SRC = "\n".join(
        [
            "pid_0 = pid[0]",
            "offset_0 = pid_0 * _BLOCK_SIZE_0",
            "indices_0 = offset_0 + tl.arange(0, _BLOCK_SIZE_0)",
            "indices_1 = tl.arange(0, _RDIM_SIZE_1)",
            "xt = tl.load(x + indices_0[:, None] * 64 + indices_1[None, :] * 1, None)",
            "v_0 = xt * xt",
            "ms = static_cast < float > tl.sum(v_0, 1)",
            "v_3 = ms / 64",
            "v_4 = v_3 + eps",
            "v_5 = rsqrt(v_4)",
            "subscript = v_5[:, None]",
            "v_6 = xt * subscript",
            "load_1 = tl.load(weight + indices_1 * 1, None)",
            "v_7 = load_1[None, :]",
            "v_8 = v_6 * v_7",
            "tl.store(out + indices_0[:, None] * 64 + "
            "indices_1[None, :] * 1, v_8, None)",
        ]
    )
    _PARAMS = [
        ("float*", "x"), ("float*", "weight"), ("float*", "out"),
        ("float", "eps"), ("int", "_RDIM_SIZE_1"),
    ]

    def _emit(self, path: str) -> str:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import emit_for_path

        return emit_for_path(
            path, "_helion_rms", self._PARAMS,
            ast.parse(self._RMS_SRC).body, {"_BLOCK_SIZE_0": 8},
        )

    def test_fake_fast_path_is_bitwise_identical_to_slow(self) -> None:
        self.assertEqual(self._emit("fast_fake"), self._emit("slow"))

    # SwiGLU (1-D): sigmoid is intercepted as a first-class op (not the naive
    # 1/(1+exp(-a)) decomposition), so the walker sees a single sigmoid() call
    # and attaches the dual lowering. The fake-fast path emits the SAME libm
    # golden as slow -- a zero-residual baseline for the verify pipeline before
    # the HVX stable-sigmoid microkernel introduces its own (typed) error.
    _SWIGLU_SRC = "\n".join(
        [
            "pid_0 = pid[0]",
            "offset_0 = pid_0 * _BLOCK_SIZE_0",
            "indices_0 = offset_0 + tl.arange(0, _BLOCK_SIZE_0)",
            "at = tl.load(a + indices_0 * 1, None)",
            "bt = tl.load(b + indices_0 * 1, None)",
            "v_0 = sigmoid(at)",
            "v_1 = at * v_0",
            "v_2 = v_1 * bt",
            "tl.store(out + indices_0 * 1, v_2, None)",
        ]
    )

    def _emit_swiglu(self, path: str) -> str:
        import ast

        from helion._compiler.qualcomm.c_ast_walker import emit_for_path

        params = [("float*", "a"), ("float*", "b"), ("float*", "out")]
        return emit_for_path(
            path, "_helion_swiglu", params,
            ast.parse(self._SWIGLU_SRC).body, {"_BLOCK_SIZE_0": 8},
        )

    def test_swiglu_fake_fast_path_is_bitwise_identical_to_slow(self) -> None:
        slow = self._emit_swiglu("slow")
        self.assertEqual(self._emit_swiglu("fast_fake"), slow)
        # golden uses libm expf, not a polynomial approximation
        self.assertIn("expf(", slow)

    def test_naive_sigmoid_pattern_warns_but_does_not_rewrite(self) -> None:
        import ast
        import warnings

        from helion._compiler.qualcomm.c_ast_walker import emit_for_path

        naive = "\n".join(
            [
                "pid_0 = pid[0]",
                "offset_0 = pid_0 * _BLOCK_SIZE_0",
                "indices_0 = offset_0 + tl.arange(0, _BLOCK_SIZE_0)",
                "at = tl.load(a + indices_0 * 1, None)",
                "v_0 = 1",
                "v_1 = -at",
                "v_2 = exp(v_1)",
                "v_3 = v_0 + v_2",
                "v_4 = v_0 / v_3",
                "tl.store(out + indices_0 * 1, v_4, None)",
            ]
        )
        params = [("float*", "a"), ("float*", "out")]
        # a hand-written 1/(1+exp(-x)) that bypassed interception -> warns...
        with self.assertWarns(UserWarning):
            slow = emit_for_path(
                "slow", "_k", params, ast.parse(naive).body, {"_BLOCK_SIZE_0": 8}
            )
        # ...but is NOT rewritten (still emits the naive libm form, no microkernel)
        self.assertIn("expf(", slow)
        self.assertNotIn("hvx_sigmoid_ps", slow)
        # the intercepted single-op sigmoid must NOT warn
        sw_params = [("float*", "a"), ("float*", "b"), ("float*", "out")]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            emit_for_path(
                "slow", "_k2", sw_params,
                ast.parse(self._SWIGLU_SRC).body, {"_BLOCK_SIZE_0": 8},
            )

    def test_swiglu_fast_path_emits_stable_sigmoid_microkernel(self) -> None:
        from helion._compiler.qualcomm.tolerance import instruction_error
        from helion._compiler.qualcomm.tolerance import kernel_worst_u

        fast = self._emit_swiglu("fast")
        # the stable sign-select microkernel call, with its composite marker, and
        # the helper preamble -- NOT the naive 1/(1+exp(-a)) decomposition
        self.assertIn("hvx_sigmoid_ps(at)", fast)
        self.assertIn("HEXKL_SIGMOID", fast)
        self.assertIn("static inline HVX_Vector hvx_sigmoid_ps", fast)
        # budget is charged the composite's measured error (2.42e-6), NOT the
        # raw qf32-add 2^-13 that appears inside the (skipped) helper preamble
        self.assertEqual(
            kernel_worst_u(fast), instruction_error("HEXKL_SIGMOID").total
        )

    def test_slow_path_is_scalar(self) -> None:
        self.assertNotIn("HVX_Vector", self._emit("slow"))

    def test_fast_path_emits_hvx(self) -> None:
        c = self._emit("fast")
        self.assertIn("HVX_Vector", c)
        self.assertIn("Q6_V_vzero()", c)


class TestHexagonJitSkeleton(unittest.TestCase):
    def test_hexagon_jit_wraps_function_and_exposes_name(self) -> None:
        from helion._compiler.qualcomm.hexagon_jit import hexagon_jit

        def _some_kernel(x: object) -> None:
            pass

        wrapped = hexagon_jit(_some_kernel)
        self.assertEqual(wrapped.name, "_some_kernel")
        # C source is generated lazily on first call, not at decoration time.
        self.assertIsNone(wrapped.c_source)


class TestQualcommHostRun(unittest.TestCase):
    def test_copy_kernel_runs_correctly_on_host(self) -> None:
        @helion.kernel(
            backend="qualcomm", configs=[helion.Config(block_sizes=[256])]
        )
        def copy_kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile]
            return out

        x = torch.arange(512, dtype=torch.float32)
        result = copy_kernel(x)
        torch.testing.assert_close(result, x)

    def test_copy_kernel_with_tail_runs_correctly_on_host(self) -> None:
        # Size not a multiple of the block -> masked (tail) load/store: the
        # masked load's C ternary short-circuits the deref and the masked store
        # is guarded, so the out-of-range tail lanes are neither read nor
        # written.
        @helion.kernel(
            backend="qualcomm", configs=[helion.Config(block_sizes=[256])]
        )
        def copy_kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile]
            return out

        x = torch.arange(500, dtype=torch.float32)
        result = copy_kernel(x)
        torch.testing.assert_close(result, x)

    def test_elementwise_add_kernel_runs_on_host(self) -> None:
        @helion.kernel(
            backend="qualcomm", configs=[helion.Config(block_sizes=[128])]
        )
        def dbl(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + x[tile]
            return out

        x = torch.arange(256, dtype=torch.float32)
        result = dbl(x)
        torch.testing.assert_close(result, 2 * x)

    def test_swiglu_kernel_runs_correctly_on_host(self) -> None:
        # SwiGLU elementwise: silu(a)*b = a*sigmoid(a)*b. sigmoid decomposes
        # (in Inductor) to 1/(1+exp(-a)); the slow-path golden lowers exp to
        # libm expf -- the accurate reference, NOT the fast path's polynomial --
        # so the approximation error will surface in the fast-vs-golden residual
        # later rather than being cancelled by both sides sharing an approx.
        # 1-D here (the decode batch=1 shape, per-token over hidden) isolates the
        # transcendental lowering from 2-D elementwise tiling, which is a
        # separate emit concern handled when the N-loop is built for the HVX path.
        @helion.kernel(backend="qualcomm", configs=[helion.Config(block_sizes=[8])])
        def swiglu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for tile in hl.tile(a.size(0)):
                at = a[tile].to(torch.float32)
                bt = b[tile].to(torch.float32)
                out[tile] = (at * torch.sigmoid(at) * bt).to(out.dtype)
            return out

        torch.manual_seed(0)
        a = torch.randn(128)
        b = torch.randn(128)
        result = swiglu(a, b)
        ref = torch.nn.functional.silu(a) * b
        torch.testing.assert_close(result, ref, rtol=1e-4, atol=1e-5)

    def test_swiglu_2d_kernel_runs_correctly_on_host(self) -> None:
        # 2D elementwise (prefill/batch>1 shape). Shape chosen to expose index
        # confusion: M != N and neither a multiple of the other; N=37 is not a
        # multiple of the block (8) so the column tail is masked; and the data is
        # row/col-asymmetric so a transposed indices_0<->indices_1 would give a
        # different (wrong) answer instead of silently matching.
        @helion.kernel(backend="qualcomm", configs=[helion.Config(block_sizes=[8])])
        def swiglu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for tile in hl.tile(a.size(0)):
                at = a[tile, :].to(torch.float32)
                bt = b[tile, :].to(torch.float32)
                out[tile, :] = (at * torch.sigmoid(at) * bt).to(out.dtype)
            return out

        m_dim, n_dim = 13, 37
        rows = torch.arange(m_dim).float().unsqueeze(1)
        cols = torch.arange(n_dim).float().unsqueeze(0)
        a = 0.1 * rows - 0.05 * cols  # asymmetric in row vs col
        b = torch.cos(0.1 * rows) * torch.sin(0.2 * cols)
        result = swiglu(a, b)
        ref = torch.nn.functional.silu(a) * b
        torch.testing.assert_close(result, ref, rtol=1e-4, atol=1e-5)

    def test_swiglu_2d_fake_fast_skeleton_matches_slow(self) -> None:
        # The 2D HVX skeleton (row loop x N-vector loop + tail) is NOT the slow
        # nesting, so before real HVX we run the skeleton with a SCALAR block
        # body (fake-fast) and require bitwise-zero residual vs the slow 2D path.
        # A nonzero here is a split/index/tail-boundary bug, independent of any
        # vector numerics -- one new thing (the nesting) verified in isolation.
        from helion._compiler.qualcomm.verify import verify_paths

        @helion.kernel(backend="qualcomm", configs=[helion.Config(block_sizes=[8])])
        def swiglu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for tile in hl.tile(a.size(0)):
                at = a[tile, :].to(torch.float32)
                bt = b[tile, :].to(torch.float32)
                out[tile, :] = (at * torch.sigmoid(at) * bt).to(out.dtype)
            return out

        torch.manual_seed(0)
        # the resident 2D regression shape (asymmetric, double-tailed)
        a = torch.randn(13, 37)
        b = torch.randn(13, 37)
        self.assertEqual(verify_paths(swiglu, (a, b)), 0.0)

    def test_tanh_kernel_runs_correctly_on_host(self) -> None:
        # tanh is intercepted like sigmoid; slow-path golden = libm tanhf, fast
        # path (later) = 2*sigmoid(2x)-1. Here we validate the scalar golden.
        @helion.kernel(backend="qualcomm", configs=[helion.Config(block_sizes=[8])])
        def ktanh(a: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for t in hl.tile(a.size(0)):
                out[t] = torch.tanh(a[t].to(torch.float32)).to(out.dtype)
            return out

        a = torch.linspace(-6, 6, 128)
        result = ktanh(a)
        torch.testing.assert_close(result, torch.tanh(a), rtol=1e-4, atol=1e-5)

    def test_gelu_tanh_approx_kernel_runs_correctly_on_host(self) -> None:
        # GELU (tanh approximation): 0.5*x*(1+tanh(x*(k + l*x*x))). Intercepted
        # as _gelu_tanh_approx, lowered to the neutral tanh (libm golden / HVX
        # 2*sigmoid(2x)-1). The erf-exact default F.gelu(x) is BackendUnsupported.
        @helion.kernel(backend="qualcomm", configs=[helion.Config(block_sizes=[8])])
        def kgelu(a: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for t in hl.tile(a.size(0)):
                out[t] = torch.nn.functional.gelu(
                    a[t].to(torch.float32), approximate="tanh"
                ).to(out.dtype)
            return out

        a = torch.linspace(-6, 6, 128)
        result = kgelu(a)
        ref = torch.nn.functional.gelu(a, approximate="tanh")
        torch.testing.assert_close(result, ref, rtol=1e-4, atol=1e-5)

    def test_softmax_kernel_runs_correctly_on_host(self) -> None:
        # softmax = exp(x-max)/sum(exp(x-max)): a reduction SEQUENCE (reduce-max
        # -> map(sub,exp) -> reduce-sum -> map(div)). Validates the multi-
        # reduction slow path (each reduction closes a loop; later loops re-emit
        # the per-element work they consume) against torch.
        @helion.kernel(backend="qualcomm", configs=[helion.Config(block_sizes=[8])])
        def softmax(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                xt = x[tile_m, :].to(torch.float32)
                mx = torch.amax(xt, dim=-1)
                e = torch.exp(xt - mx[:, None])
                s = torch.sum(e, dim=-1)
                out[tile_m, :] = (e / s[:, None]).to(out.dtype)
            return out

        torch.manual_seed(0)
        x = torch.randn(16, 64) * 3.0
        result = softmax(x)
        ref = torch.softmax(x, dim=-1)
        torch.testing.assert_close(result, ref, rtol=1e-4, atol=1e-6)

    def test_rms_kernel_runs_correctly_on_host(self) -> None:
        @helion.kernel(backend="qualcomm", configs=[helion.Config(block_sizes=[8])])
        def rms(
            x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
        ) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                x_tile = x[tile_m, :].to(torch.float32)
                mean_sq = torch.mean(x_tile * x_tile, dim=-1)
                inv = torch.rsqrt(mean_sq + eps)
                out[tile_m, :] = (
                    x_tile * inv[:, None] * weight[:].to(torch.float32)
                ).to(out.dtype)
            return out

        torch.manual_seed(0)
        x = torch.randn(16, 32)
        w = torch.randn(32)
        result = rms(x, w)
        ref = x / torch.sqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5) * w
        torch.testing.assert_close(result, ref, rtol=1e-4, atol=1e-5)

    def test_rms_kernel_with_row_tail_runs_correctly_on_host(self) -> None:
        # M not a multiple of the block -> the tail rows are masked. The mask is
        # M-level setup (mask = indices_0 < M) emitted in source order after the
        # index def; masked rows compute internally but are never stored.
        @helion.kernel(backend="qualcomm", configs=[helion.Config(block_sizes=[8])])
        def rms(
            x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
        ) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                x_tile = x[tile_m, :].to(torch.float32)
                mean_sq = torch.mean(x_tile * x_tile, dim=-1)
                inv = torch.rsqrt(mean_sq + eps)
                out[tile_m, :] = (
                    x_tile * inv[:, None] * weight[:].to(torch.float32)
                ).to(out.dtype)
            return out

        torch.manual_seed(0)
        x = torch.randn(20, 32)  # 20 rows, block 8 -> tail of 4 rows
        w = torch.randn(32)
        result = rms(x, w)
        ref = x / torch.sqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5) * w
        torch.testing.assert_close(result, ref, rtol=1e-4, atol=1e-5)

    def test_rms_kernel_with_reduction_tail_runs_correctly_on_host(self) -> None:
        # Reduction axis N not a power of 2 -> padded and masked. Masked loads
        # yield 0, and 0^2 contributes nothing to the sum of squares; the mean
        # still divides by the true N, so the result matches the reference.
        @helion.kernel(backend="qualcomm", configs=[helion.Config(block_sizes=[8])])
        def rms(
            x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
        ) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                x_tile = x[tile_m, :].to(torch.float32)
                mean_sq = torch.mean(x_tile * x_tile, dim=-1)
                inv = torch.rsqrt(mean_sq + eps)
                out[tile_m, :] = (
                    x_tile * inv[:, None] * weight[:].to(torch.float32)
                ).to(out.dtype)
            return out

        torch.manual_seed(0)
        x = torch.randn(16, 30)  # N=30 -> padded to 32, tail masked
        w = torch.randn(30)
        result = rms(x, w)
        ref = x / torch.sqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5) * w
        torch.testing.assert_close(result, ref, rtol=1e-4, atol=1e-5)

    def test_rms_output_within_numerical_envelope(self) -> None:
        # "Harness meets real numbers": validate the RMSNorm output against an
        # fp64 oracle. The output-level residual is a SUM of two terms (not one
        # product): (a) the reduction-order error S=sum(x^2) propagated through
        # inv=rsqrt(mean+eps) and the map, coefficient |x*w|*0.5*(mean+eps)^-1.5
        # *mean computed from the golden (fp64) values; plus (b) the downstream
        # stage's own float rounding (rsqrt + two multiplies ~ |out|*u each).
        # The generic check (within_budget) eats one per-element budget; the
        # caller assembles the two terms. eps>0 is a precondition: it bounds the
        # rsqrt sensitivity 0.5*(mean+eps)^-1.5 (which would blow up as mean->0).
        import numpy as np

        from helion._compiler.qualcomm.tolerance import FP32_UNIT_ROUNDOFF
        from helion._compiler.qualcomm.tolerance import instruction_error
        from helion._compiler.qualcomm.tolerance import within_budget

        torch.manual_seed(0)
        m_dim, n_dim, eps = 16, 32, 1e-5

        @helion.kernel(backend="qualcomm", configs=[helion.Config(block_sizes=[8])])
        def rms(
            x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
        ) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                x_tile = x[tile_m, :].to(torch.float32)
                mean_sq = torch.mean(x_tile * x_tile, dim=-1)
                inv = torch.rsqrt(mean_sq + eps)
                out[tile_m, :] = (
                    x_tile * inv[:, None] * weight[:].to(torch.float32)
                ).to(out.dtype)
            return out

        x = torch.randn(m_dim, n_dim)
        w = torch.randn(n_dim)
        out = rms(x, w)

        self.assertGreater(eps, 0.0)  # precondition: bounds rsqrt sensitivity
        xd, wd = x.double(), w.double()
        mean = (xd * xd).mean(dim=-1)  # golden reduction scalar (per row)
        inv = torch.rsqrt(mean + eps)
        oracle = xd * inv[:, None] * wd[None, :]

        u, depth, c = FP32_UNIT_ROUNDOFF, n_dim, 4.0
        abs_oracle = np.asarray(oracle.abs())
        # (a) reduction-order error propagated to the output
        coef = (
            xd.abs() * wd.abs()[None, :] * 0.5 * (mean[:, None] + eps) ** -1.5
        ) * mean[:, None]
        term_reduction = c * u * depth * np.asarray(coef)
        # (b) downstream stage's own rounding (rsqrt + two multiplies)
        term_downstream = c * u * 3.0 * abs_oracle
        # (c) rsqrt-Newton convergence residual -- BACK-RECORDED. Previously the
        # rsqrt was implicitly treated as exact (only its output rounding, the
        # 3.0 above, was counted). Its post-convergence approximation residual is
        # now an explicit typed term read from the table, propagated to the
        # output relatively (out is linear in inv). This is a "table change ->
        # budget diff" event: budget rises slightly, so occupancy (actual/budget)
        # falls slightly and the previously-unexplained margin shrinks.
        # RECORDED budget-diff #1 (convention starts here): occupancy 0.0345 ->
        # 0.0341 on this seed -- adding HEXKL_RSQRT_NEWTON does not disturb the
        # existing kernel's accounting (change is small and in the safe
        # direction). Every future table change appends its own before/after.
        newton_approx = instruction_error("HEXKL_RSQRT_NEWTON").approx
        term_newton = newton_approx * abs_oracle
        actual = np.abs(out.double().numpy() - oracle.numpy())
        budget_before = term_reduction + term_downstream
        budget_after = budget_before + term_newton
        occ_before = float(np.max(actual / budget_before))
        occ_after = float(np.max(actual / budget_after))
        # first recorded budget-diff: occupancy must fall (budget only grows) and
        # the check must still hold under the honest (larger) budget.
        self.assertLessEqual(occ_after, occ_before)
        self.assertTrue(
            within_budget(out.double().numpy(), oracle.numpy(), budget_after)
        )
        # occupancy stays in a sane band (not blown, not vacuously tiny)
        self.assertLess(occ_after, 1.0)

    def test_rms_reduction_generated_c_matches_torch(self) -> None:
        import ast
        import ctypes
        import shutil
        import subprocess
        import tempfile
        from pathlib import Path

        from helion._compiler.qualcomm.c_ast_walker import emit_reduction_kernel_c

        if shutil.which("g++") is None:
            self.skipTest("g++ not available")

        @helion.kernel(backend="qualcomm", configs=[helion.Config(block_sizes=[8])])
        def rms(
            x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
        ) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                x_tile = x[tile_m, :].to(torch.float32)
                mean_sq = torch.mean(x_tile * x_tile, dim=-1)
                inv = torch.rsqrt(mean_sq + eps)
                out[tile_m, :] = (
                    x_tile * inv[:, None] * weight[:].to(torch.float32)
                ).to(out.dtype)
            return out

        m_dim, n_dim, block = 16, 32, 8
        code = rms.bind(
            (torch.randn(m_dim, n_dim), torch.randn(n_dim), 1e-5)
        ).to_code()
        device_fn = next(
            n
            for n in ast.walk(ast.parse(code))
            if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion")
        )
        params = [
            ("float*", "x"),
            ("float*", "weight"),
            ("float*", "out"),
            ("float", "eps"),
            ("int", "_RDIM_SIZE_1"),
        ]
        csrc = emit_reduction_kernel_c(
            device_fn.name, params, device_fn.body, {"_BLOCK_SIZE_0": block}
        )

        tmp = Path(tempfile.mkdtemp())
        cpp, so = tmp / "k.cpp", tmp / "k.so"
        cpp.write_text(csrc)
        subprocess.run(
            [
                "g++",
                "-O2",
                "-std=c++17",
                "-Werror=unused-variable",
                "-shared",
                "-fPIC",
                str(cpp),
                "-o",
                str(so),
            ],
            check=True,
            capture_output=True,
        )
        fn = getattr(ctypes.CDLL(str(so)), device_fn.name)
        fn.argtypes = [ctypes.c_void_p] * 3 + [
            ctypes.c_float,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        fn.restype = None

        torch.manual_seed(0)
        x = torch.randn(m_dim, n_dim)
        w = torch.randn(n_dim)
        out = torch.empty(m_dim, n_dim)
        eps = 1e-5
        for pid in range((m_dim + block - 1) // block):
            fn(
                x.data_ptr(),
                w.data_ptr(),
                out.data_ptr(),
                eps,
                n_dim,
                (ctypes.c_int * 1)(pid),
            )
        ref = x / torch.sqrt((x * x).mean(dim=-1, keepdim=True) + eps) * w
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)


class TestQualcommCodegenSmoke(unittest.TestCase):
    def test_trivial_copy_kernel_generates_code(self) -> None:
        @helion.kernel(
            backend="qualcomm", configs=[helion.Config(block_sizes=[256])]
        )
        def copy_kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile]
            return out

        x = torch.randn(512)
        code = copy_kernel.bind((x,)).to_code()
        self.assertIsInstance(code, str)
        self.assertGreater(len(code), 0)


if __name__ == "__main__":
    unittest.main()
