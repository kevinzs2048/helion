"""Host tests for the narrow Qualcomm decode-matmul graph entry.

Verifies the three-valued recognition (MATCH / NOT_MY_DOMAIN /
IN_DOMAIN_UNSUPPORTED) and the versioned layout tag, without needing a device.
The point is the *narrowness*: only a clean 2D int8 matmul is claimed;
everything else falls through to the normal lowering path.
"""

from __future__ import annotations

import unittest

import torch
from torch.fx import Graph

from helion._compiler.qualcomm.matmul_graph_transform import HEXKL_Q8X4X2_V1
from helion._compiler.qualcomm.matmul_graph_transform import MICROKERNEL_META_KEY
from helion._compiler.qualcomm.matmul_graph_transform import MatchResult
from helion._compiler.qualcomm.matmul_graph_transform import recognize_matmul


def _mm_node(a_shape, a_dt, w_shape, w_dt, out_dt, target=None):
    """Build a real fx matmul node with typed meta['val']s."""
    g = Graph()
    a = g.placeholder("a")
    a.meta["val"] = torch.zeros(a_shape, dtype=a_dt)
    w = g.placeholder("w")
    w.meta["val"] = torch.zeros(w_shape, dtype=w_dt)
    mm = g.call_function(target or torch.ops.aten.mm.default, (a, w))
    mm.meta["val"] = torch.zeros((a_shape[0], w_shape[-1]), dtype=out_dt)
    return mm


class TestMatmulEntry(unittest.TestCase):
    def test_clean_int8_matmul_matches(self):
        node = _mm_node((4, 8), torch.uint8, (8, 16), torch.int8, torch.int32)
        result, _ = recognize_matmul(node)
        self.assertIs(result, MatchResult.MATCH)

    def test_addmm_accumulation_matches_via_operand_positions(self):
        # The REAL decode form: `acc = torch.addmm(acc, a, w)` in the tiled-K
        # loop. addmm's args are (accumulator/phi, activation, weight) -- so the
        # matmul operands are args[1] (u8 act) x args[2] (i8 weight), NOT
        # args[0],[1]. args[0] is the running phi accumulator, not a user bias.
        g = Graph()
        acc = g.placeholder("acc")
        acc.meta["val"] = torch.zeros((4, 16), dtype=torch.int32)
        a = g.placeholder("a")
        a.meta["val"] = torch.zeros((4, 8), dtype=torch.uint8)
        w = g.placeholder("w")
        w.meta["val"] = torch.zeros((8, 16), dtype=torch.int8)
        addmm = g.call_function(torch.ops.aten.addmm.default, (acc, a, w))
        addmm.meta["val"] = torch.zeros((4, 16), dtype=torch.int32)
        result, _ = recognize_matmul(addmm)
        self.assertIs(result, MatchResult.MATCH)

    def test_addmm_with_wrong_operand_dtype_is_unsupported(self):
        # If the addmm operand positions were read wrong (e.g. reading args[0]
        # the int32 accumulator as the activation), a genuine u8xi8 addmm would
        # be mis-rejected. This pins that we read args[1]/args[2].
        g = Graph()
        acc = g.placeholder("acc")
        acc.meta["val"] = torch.zeros((4, 16), dtype=torch.int32)
        a = g.placeholder("a")
        a.meta["val"] = torch.zeros((4, 8), dtype=torch.float16)  # bad act
        w = g.placeholder("w")
        w.meta["val"] = torch.zeros((8, 16), dtype=torch.int8)
        addmm = g.call_function(torch.ops.aten.addmm.default, (acc, a, w))
        addmm.meta["val"] = torch.zeros((4, 16), dtype=torch.int32)
        result, reason = recognize_matmul(addmm)
        self.assertIs(result, MatchResult.IN_DOMAIN_UNSUPPORTED)
        self.assertIn("dtype", reason)

    def test_signed_int8_activation_is_in_domain_unsupported(self):
        # Contract is uint8 x int8 (the vrmpy math proven on silicon). Signed
        # int8 activation is DIFFERENT math (needs the 128*sum(w) correction, a
        # deferred contract extension), so it must be visibly rejected -- NOT
        # silently accepted as if it were the same dot-product.
        node = _mm_node((4, 8), torch.int8, (8, 16), torch.int8, torch.int32)
        result, reason = recognize_matmul(node)
        self.assertIs(result, MatchResult.IN_DOMAIN_UNSUPPORTED)
        self.assertIn("dtype", reason)

    def test_elementwise_is_not_my_domain(self):
        # An add node -- not a matmul at all; correct to fall through silently.
        g = Graph()
        a = g.placeholder("a")
        a.meta["val"] = torch.zeros((4, 8), dtype=torch.int8)
        add = g.call_function(torch.ops.aten.add.Tensor, (a, a))
        add.meta["val"] = torch.zeros((4, 8), dtype=torch.int8)
        result, reason = recognize_matmul(add)
        self.assertIs(result, MatchResult.NOT_MY_DOMAIN)
        self.assertIn("not a matmul", reason)

    def test_fp_matmul_is_in_domain_unsupported(self):
        # A matmul, but fp16 -- the microkernel is u8xi8->i32 only. Must be
        # visible (logged), NOT silently claimed and NOT silently identical to
        # a genuine non-matmul fall-through.
        node = _mm_node((4, 8), torch.float16, (8, 16), torch.float16, torch.float16)
        result, reason = recognize_matmul(node)
        self.assertIs(result, MatchResult.IN_DOMAIN_UNSUPPORTED)
        self.assertIn("dtype", reason)

    def test_3d_matmul_is_in_domain_unsupported(self):
        node = _mm_node(
            (2, 4, 8), torch.uint8, (2, 8, 16), torch.int8, torch.int32,
            target=torch.ops.aten.matmul.default,
        )
        result, reason = recognize_matmul(node)
        self.assertIs(result, MatchResult.IN_DOMAIN_UNSUPPORTED)
        self.assertIn("non-2D", reason)

    def test_match_carries_versioned_layout_tag(self):
        # The tag a MATCH would attach; the microkernel preamble asserts on this
        # exact integer so a stale-packed weight fails loud, never miscomputes.
        node = _mm_node((4, 8), torch.uint8, (8, 16), torch.int8, torch.int32)
        result, _ = recognize_matmul(node)
        self.assertIs(result, MatchResult.MATCH)
        # Mirror what rewrite_matmul_graphs attaches.
        tag = {"kernel": "hexkl_matmul", "layout_version": HEXKL_Q8X4X2_V1}
        node.meta[MICROKERNEL_META_KEY] = tag
        self.assertEqual(node.meta[MICROKERNEL_META_KEY]["layout_version"], 1)

    def test_layout_version_is_a_stable_integer(self):
        # Bumping this is a deliberate contract change; guard against accidental
        # drift (the .so preamble asserts against the same literal).
        self.assertEqual(HEXKL_Q8X4X2_V1, 1)


def _addmm_region_shape(k=256, init_fill=0, act_dt=torch.uint8):
    """Build a MatmulRegionShape around an addmm-as-accumulation, for the
    shape-level acceptance checks (zero-init, K%4)."""
    from helion._compiler.matmul_region import MatmulRegionShape

    g = Graph()
    init = g.call_function(_fake_full, ([32, 32], init_fill, torch.int32, None))
    init.meta["val"] = torch.zeros((4, 16), dtype=torch.int32)
    a = g.placeholder("a")
    a.meta["val"] = torch.zeros((4, k), dtype=act_dt)
    w = g.placeholder("w")
    w.meta["val"] = torch.zeros((k, 16), dtype=torch.int8)
    addmm = g.call_function(torch.ops.aten.addmm.default, (init, a, w))
    addmm.meta["val"] = torch.zeros((4, 16), dtype=torch.int32)
    getitem = g.call_function(_fake_getitem, (addmm, 0))
    phi = g.call_function(_fake_phi, (init, getitem))
    for_loop = g.call_function(_fake_for_loop, (0, [0], [k], [phi]))
    return MatmulRegionShape(
        for_loop_node=for_loop,
        getitem_node=getitem,
        mma_node=addmm,
        phi_node=phi,
        k_loop_info=None,
    )


def _fake_full(*a):  # names matched by _traces_to_zero_init via __name__
    return None


_fake_full.__name__ = "full"


def _fake_getitem(*a):
    return None


def _fake_phi(*a):
    return None


def _fake_for_loop(*a):
    return None


class TestRegionShapeAcceptance(unittest.TestCase):
    """Shape-level acceptance (needs graph context): zero-init + K%4 -- the two
    doors that close the 'bias sneaks in' / 'wrong chunk count' failure modes."""

    def test_zero_init_kmod4_addmm_accepts(self):
        from helion._compiler.qualcomm.matmul_graph_transform import (
            accept_matmul_region_shape,
        )

        result, _ = accept_matmul_region_shape(_addmm_region_shape(k=256, init_fill=0))
        self.assertIs(result, MatchResult.MATCH)

    def test_nonzero_acc_init_is_rejected(self):
        # A bias preloaded into acc: recognition would MATCH (u8xi8 addmm) but
        # the mm-only microkernel drops the bias. Must be visibly rejected.
        from helion._compiler.qualcomm.matmul_graph_transform import (
            accept_matmul_region_shape,
        )

        result, reason = accept_matmul_region_shape(
            _addmm_region_shape(k=256, init_fill=5)
        )
        self.assertIs(result, MatchResult.IN_DOMAIN_UNSUPPORTED)
        # confirmed non-zero = user contract error (distinct from "can't confirm")
        self.assertIn("NON-ZERO", reason)
        self.assertIn("user contract error", reason)

    def test_unrecognized_acc_init_is_capability_boundary_not_user_error(self):
        # Init traced through a node the zero-check doesn't understand: reject
        # (conservative), but the text must say "recognizer boundary", NOT
        # "user contract error" -- the answers differ (widen trace vs fix kernel).
        from helion._compiler.matmul_region import MatmulRegionShape
        from helion._compiler.qualcomm.matmul_graph_transform import (
            accept_matmul_region_shape,
        )

        g = Graph()
        # an init that is NOT a recognized full/zeros (e.g. some passthrough)
        mystery = g.call_function(_fake_getitem, ())
        mystery.meta["val"] = torch.zeros((4, 16), dtype=torch.int32)
        a = g.placeholder("a")
        a.meta["val"] = torch.zeros((4, 256), dtype=torch.uint8)
        w = g.placeholder("w")
        w.meta["val"] = torch.zeros((256, 16), dtype=torch.int8)
        addmm = g.call_function(torch.ops.aten.addmm.default, (mystery, a, w))
        addmm.meta["val"] = torch.zeros((4, 16), dtype=torch.int32)
        getitem = g.call_function(_fake_getitem, (addmm, 0))
        phi = g.call_function(_fake_phi, (mystery, getitem))
        for_loop = g.call_function(_fake_for_loop, (0, [0], [256], [phi]))
        shape = MatmulRegionShape(
            for_loop_node=for_loop, getitem_node=getitem, mma_node=addmm,
            phi_node=phi, k_loop_info=None,
        )
        result, reason = accept_matmul_region_shape(shape)
        self.assertIs(result, MatchResult.IN_DOMAIN_UNSUPPORTED)
        self.assertIn("recognizer boundary", reason)
        self.assertNotIn("user contract error", reason)

    def test_k_not_multiple_of_4_is_rejected(self):
        from helion._compiler.qualcomm.matmul_graph_transform import (
            accept_matmul_region_shape,
        )

        result, reason = accept_matmul_region_shape(
            _addmm_region_shape(k=254, init_fill=0)
        )
        self.assertIs(result, MatchResult.IN_DOMAIN_UNSUPPORTED)
        self.assertIn("multiple of 4", reason)


class TestRegionOperandNormalization(unittest.TestCase):
    """Note 2: mm and addmm must normalize to the SAME region structure, so the
    region node (and all three codegen bodies) can't tell the canonical forms
    apart. Run BEFORE plumbing -- it guards plumbing's input contract."""

    def _shape_for(self, target, args):
        from helion._compiler.matmul_region import MatmulRegionShape

        g = Graph()
        nodes = []
        for i, (dt, shp) in enumerate(args):
            p = g.placeholder(f"op{i}")
            p.meta["val"] = torch.zeros(shp, dtype=dt)
            nodes.append(p)
        mma = g.call_function(target, tuple(nodes))
        mma.meta["val"] = torch.zeros((4, 16), dtype=torch.int32)
        return MatmulRegionShape(
            for_loop_node=None, getitem_node=None, mma_node=mma,
            phi_node=None, k_loop_info=None,
        )

    def test_mm_and_addmm_extract_same_act_weight_structure(self):
        from helion._compiler.qualcomm.matmul_graph_transform import (
            extract_region_operands,
        )

        mm_shape = self._shape_for(
            torch.ops.aten.mm.default,
            [(torch.uint8, (4, 8)), (torch.int8, (8, 16))],
        )
        addmm_shape = self._shape_for(
            torch.ops.aten.addmm.default,
            [(torch.int32, (4, 16)), (torch.uint8, (4, 8)), (torch.int8, (8, 16))],
        )
        mm_ops = extract_region_operands(mm_shape)
        addmm_ops = extract_region_operands(addmm_shape)

        # activation and weight are the u8/i8 tensors in BOTH -- same structure.
        self.assertEqual(mm_ops.act_node.meta["val"].dtype, torch.uint8)
        self.assertEqual(addmm_ops.act_node.meta["val"].dtype, torch.uint8)
        self.assertEqual(mm_ops.weight_node.meta["val"].dtype, torch.int8)
        self.assertEqual(addmm_ops.weight_node.meta["val"].dtype, torch.int8)
        # the ONLY structural difference: addmm carries the acc node, mm does not
        # (mm starts from zero implicitly). Everything else is identical.
        self.assertIsNone(mm_ops.acc_node)
        self.assertIsNotNone(addmm_ops.acc_node)
        self.assertEqual(addmm_ops.acc_node.meta["val"].dtype, torch.int32)


class TestSharedPredicateBoundary(unittest.TestCase):
    """The shared structural predicate must not decide ACCEPTANCE for us.

    Fable's negative cases: the predicate's ``is_matmul_target`` says only
    "is this op structurally a matmul output"; whether we can LOWER it (dtype /
    layout) is ``recognize_matmul``'s call, applied afterwards. These pin that
    split so the shared layer never quietly rejects (or accepts) on our behalf.
    """

    def test_target_predicate_is_structure_only_not_acceptance(self):
        from helion._compiler.qualcomm.matmul_graph_transform import (
            _is_qualcomm_matmul_target,
        )

        # matmul targets: yes (structure); a non-matmul K-loop reduction op
        # (sum) and elementwise (add): no -- the predicate filters these out
        # structurally, they never even reach our acceptance policy.
        self.assertTrue(_is_qualcomm_matmul_target(torch.ops.aten.mm.default))
        self.assertTrue(_is_qualcomm_matmul_target(torch.ops.aten.matmul.default))
        self.assertFalse(_is_qualcomm_matmul_target(torch.ops.aten.sum.default))
        self.assertFalse(_is_qualcomm_matmul_target(torch.ops.aten.add.Tensor))

    def test_wide_int_matmul_passes_structure_but_fails_acceptance(self):
        # The probe kernel's shape: a matmul the predicate WOULD structurally
        # yield (target is aten.mm), but our acceptance rejects (int32 operands,
        # not u8xi8). The predicate does not pre-reject it -- acceptance is ours,
        # and it is IN_DOMAIN_UNSUPPORTED (visible), not NOT_MY_DOMAIN (silent).
        from helion._compiler.qualcomm.matmul_graph_transform import (
            _is_qualcomm_matmul_target,
        )

        node = _mm_node((4, 8), torch.int32, (8, 16), torch.int32, torch.int32)
        self.assertTrue(_is_qualcomm_matmul_target(node.target))  # structure: yes
        result, _ = recognize_matmul(node)  # acceptance: no, and loudly
        self.assertIs(result, MatchResult.IN_DOMAIN_UNSUPPORTED)


if __name__ == "__main__":
    unittest.main()
