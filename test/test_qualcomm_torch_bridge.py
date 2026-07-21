"""S0: the int8-activation bridge and the dispatcher boundary, host only.

No board, no SDK, no adb, no resident runner. Everything here runs on the CPU
through ``execution="host"``, which is the same documented semantics the device
implements.

The reference in every numeric test is computed **in float64, directly from the
integer operands**, and never calls the production correction helper -- a test
whose reference shares the code under test proves only that the code agrees with
itself.
"""

from __future__ import annotations

import unittest

import numpy as np
import torch

from helion._compiler.qualcomm import activation_bridge as ab
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import torch_module as tm
from helion._compiler.qualcomm import torch_op

GPT2_C_FC = (768, 3072)      # the real GPT-2 mlp.c_fc shape
SMALL = (512, 128)


def _make_weight(k, n, layout, seed=0):
    g = torch.Generator().manual_seed(seed)
    lo, hi = (-8, 8) if layout == api.LAYOUT_Q4 else (-127, 128)
    w = torch.randint(lo, hi, (k, n), generator=g, dtype=torch.int8)
    ws = (torch.rand(k // pf.K_BLOCK, n, generator=g) * 2e-3 + 1e-5).float()
    return w, ws, api.prepare_hexagon_weight(w, ws, layout=layout)


def _reference_f64(q_s8, ascale, zp_s8, w_i8, wscale):
    """The independent anchor: float64, straight from the integers.

    Deliberately does NOT import or call activation_bridge. It is the definition
    of what the quantized layer means -- sum over K of scale*(q - zp)*wscale*w --
    and nothing else in this file may be used to produce it.
    """
    q = q_s8.numpy().astype(np.float64)
    w = w_i8.numpy().astype(np.float64)
    a = ascale.numpy().astype(np.float64)
    z = zp_s8.numpy().astype(np.float64)
    ws = wscale.numpy().astype(np.float64)
    k, n = w.shape
    d = k // pf.K_BLOCK
    acc = np.zeros((q.shape[0], n), dtype=np.float64)
    for dd in range(d):
        sl = slice(dd * pf.K_BLOCK, (dd + 1) * pf.K_BLOCK)
        acc += ((q[:, sl] - z[:, None]) @ w[sl, :]) * ws[dd]
    return acc * a[:, None]


def _bridged(q_s8, ascale, zp_s8, handle):
    """The production path, host execution."""
    u8, zp_u8 = ab.to_uint8(q_s8, zp_s8)
    raw = api.hexagon_quantized_matmul(u8, ascale, handle, execution="host")
    corr = ab.correction_vector(handle)
    return ab.apply_correction(raw, ascale, zp_u8, corr)


def _act(m, k, symmetric, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(m, k, generator=g)
    return ab.quantize_activation_per_token(x, symmetric=symmetric)


class TestFrozenMathContract(unittest.TestCase):
    def test_symmetric_zero_point_is_exactly_128_after_the_offset(self):
        q = torch.zeros(3, 256, dtype=torch.int8)
        zp = torch.zeros(3, dtype=torch.int32)
        u8, zp_u8 = ab.to_uint8(q, zp)
        self.assertTrue(torch.equal(zp_u8, torch.full((3,), 128, dtype=torch.int32)))
        self.assertTrue(torch.equal(u8, torch.full((3, 256), 128, dtype=torch.uint8)))

    def test_the_offset_is_exact_at_both_ends_of_the_signed_domain(self):
        q = torch.tensor([[-128, 127]], dtype=torch.int8)
        u8, _ = ab.to_uint8(q, torch.zeros(1, dtype=torch.int32))
        self.assertEqual(u8.tolist(), [[0, 255]])

    def test_correction_accumulates_over_d_ascending_in_fp32(self):
        """The order is part of the contract: it mirrors the frozen epilogue."""
        _, ws, h = _make_weight(*SMALL, api.LAYOUT_Q8)
        got = ab.correction_vector(h).numpy()
        geo = pf.blob_geometry(h.layout_id, h.k, h.n)
        sumw = np.frombuffer(h.blob[geo.sumw_off: geo.sumw_off + geo.sumw_bytes],
                             dtype=np.int32).reshape(h.d, h.n)
        wsb = np.frombuffer(h.blob[geo.scale_off: geo.scale_off + geo.scale_bytes],
                            dtype=np.float32).reshape(h.d, h.n)
        acc = np.zeros(h.n, dtype=np.float32)
        for dd in range(h.d):
            acc = (acc + sumw[dd].astype(np.float32) * wsb[dd]).astype(np.float32)
        self.assertTrue(np.array_equal(got, acc), "not the frozen fp32 order")


class TestBridgeNumerics(unittest.TestCase):
    """Q8 and Q4, both zero-point conventions, several M."""

    def _case(self, k, n, layout, m, symmetric):
        w, ws, h = _make_weight(k, n, layout)
        q, a, z = _act(m, k, symmetric)
        ref = _reference_f64(q, a, z, w, ws)
        got = _bridged(q, a, z, h).numpy()
        return ab.BRIDGE_TOLERANCE.passes(got, ref)

    def test_q8_and_q4_across_shapes_zero_points_and_M(self):
        for layout, lname in ((api.LAYOUT_Q8, "Q8"), (api.LAYOUT_Q4, "Q4")):
            for (k, n) in (SMALL, GPT2_C_FC):
                for m in (1, 4, 6):
                    for sym in (True, False):
                        with self.subTest(layout=lname, k=k, n=n, m=m, sym=sym):
                            r = self._case(k, n, layout, m, sym)
                            self.assertTrue(
                                r["passes"],
                                f"{lname} K{k} N{n} M{m} sym={sym}: "
                                f"max_abs={r['max_abs']:.3e} "
                                f"max_rel={r['max_rel']:.3e} "
                                f"rel_rms={r['rel_rms']:.3e}")


class TestNegativeControls(unittest.TestCase):
    """Each must FAIL loudly. A criterion that passes these proves nothing."""

    def setUp(self):
        self.w, self.ws, self.h = _make_weight(*SMALL, api.LAYOUT_Q8)
        self.q, self.a, self.z = _act(4, SMALL[0], symmetric=True)
        self.ref = _reference_f64(self.q, self.a, self.z, self.w, self.ws)

    def _verdict(self, got):
        return ab.BRIDGE_TOLERANCE.passes(got, self.ref)

    def test_no_correction_at_all_fails(self):
        u8, _ = ab.to_uint8(self.q, self.z)
        raw = api.hexagon_quantized_matmul(u8, self.a, self.h, execution="host")
        r = self._verdict(raw.numpy())
        self.assertFalse(r["passes"], "an uncorrected result passed the criterion")
        self.assertGreater(r["max_rel"], 0.1)

    def test_correction_with_the_sign_flipped_fails(self):
        u8, zp_u8 = ab.to_uint8(self.q, self.z)
        raw = api.hexagon_quantized_matmul(u8, self.a, self.h, execution="host")
        corr = ab.correction_vector(self.h)
        wrong = raw + torch.outer(self.a * zp_u8.to(torch.float32), corr)
        self.assertFalse(self._verdict(wrong.numpy())["passes"])

    def test_sumw_indexed_over_the_wrong_axis_fails(self):
        """corr must be per-N. A D-indexed or reversed vector must not pass."""
        u8, zp_u8 = ab.to_uint8(self.q, self.z)
        raw = api.hexagon_quantized_matmul(u8, self.a, self.h, execution="host")
        corr = ab.correction_vector(self.h)
        flipped = torch.flip(corr, dims=(0,))     # same values, wrong columns
        got = ab.apply_correction(raw, self.a, zp_u8, flipped)
        self.assertFalse(self._verdict(got.numpy())["passes"])

    def test_a_D_length_correction_is_refused_by_shape(self):
        u8, zp_u8 = ab.to_uint8(self.q, self.z)
        raw = api.hexagon_quantized_matmul(u8, self.a, self.h, execution="host")
        with self.assertRaises(ab.ActivationBridgeError):
            ab.apply_correction(raw, self.a, zp_u8, torch.zeros(self.h.d))


class TestTheCriterionHasResolution(unittest.TestCase):
    """The gate must be able to FAIL. This is the test that guards the gate.

    The first version of BridgeTolerance judged per-element relative error and
    passed a case whose max_rel was 4.675e-01, because atol dominated. A
    criterion nothing can fail is not a criterion, so the discrimination is
    pinned here: a correction wrong by one part in 100,000 must be caught.
    """

    def test_a_1e5_error_in_the_correction_is_caught(self):
        w, ws, h = _make_weight(*GPT2_C_FC, api.LAYOUT_Q8)
        q, a, z = _act(4, GPT2_C_FC[0], symmetric=True)
        ref = _reference_f64(q, a, z, w, ws)
        u8, zp_u8 = ab.to_uint8(q, z)
        raw = api.hexagon_quantized_matmul(u8, a, h, execution="host")
        corr = ab.correction_vector(h)
        good = ab.apply_correction(raw, a, zp_u8, corr)
        self.assertTrue(ab.BRIDGE_TOLERANCE.passes(good.numpy(), ref)["passes"])
        for frac in (1e-2, 1e-4, 1e-5):
            with self.subTest(frac=frac):
                bad = ab.apply_correction(raw, a, zp_u8, corr * (1 + frac))
                self.assertFalse(
                    ab.BRIDGE_TOLERANCE.passes(bad.numpy(), ref)["passes"],
                    f"a correction off by {frac} passed the gate")

    def test_headroom_over_measured_noise_is_bounded(self):
        """Not so tight it is flaky, not so loose it is decorative."""
        worst = 0.0
        for layout in (api.LAYOUT_Q8, api.LAYOUT_Q4):
            for (k, n) in (SMALL, GPT2_C_FC):
                w, ws, h = _make_weight(k, n, layout)
                q, a, z = _act(6, k, symmetric=False)
                ref = _reference_f64(q, a, z, w, ws)
                r = ab.BRIDGE_TOLERANCE.passes(_bridged(q, a, z, h).numpy(), ref)
                worst = max(worst, r["abs_over_full_scale"])
        headroom = ab.BRIDGE_TOLERANCE.rtol_fs / worst
        self.assertGreater(headroom, 2.0, f"gate is flaky-tight: {headroom:.1f}x")
        self.assertLess(headroom, 100.0, f"gate is decorative: {headroom:.1f}x")


class TestGpt2Audit(unittest.TestCase):
    """The real local GPT-2, by shape. Config-only: no weights are loaded."""

    def setUp(self):
        try:
            from transformers import GPT2Config, GPT2LMHeadModel
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"transformers unavailable: {e}")
        try:
            cfg = GPT2Config.from_pretrained("openai-community/gpt2")
        except Exception as e:                        # pragma: no cover
            self.skipTest(f"gpt2 config not in the local cache: {e}")
        torch.manual_seed(0)
        self.model = GPT2LMHeadModel(cfg)
        self.rows = tm.audit_model(self.model)

    def test_every_conv1d_projection_is_accepted(self):
        conv = [r for r in self.rows if r.module_type == "Conv1D"]
        self.assertEqual(len(conv), 48, "expected 12 layers x 4 projections")
        self.assertTrue(all(r.accepted for r in conv))
        self.assertTrue(all(not r.needs_transpose for r in conv),
                        "Conv1D stores [K, N] already -- it must not be transposed")

    def test_the_four_projection_shapes_are_what_the_kernel_expects(self):
        want = {"transformer.h.0.attn.c_attn": (768, 2304),
                "transformer.h.0.attn.c_proj": (768, 768),
                "transformer.h.0.mlp.c_fc": (768, 3072),
                "transformer.h.0.mlp.c_proj": (3072, 768)}
        by_name = {r.name: r for r in self.rows}
        for name, (k, n) in want.items():
            with self.subTest(name=name):
                r = by_name[name]
                self.assertEqual((r.k, r.n), (k, n))
                self.assertEqual(k % pf.K_BLOCK, 0)
                self.assertEqual(n % pf.N_TILE, 0)

    def test_lm_head_is_refused_and_says_why(self):
        r = next(r for r in self.rows if r.name == "lm_head")
        self.assertEqual(r.module_type, "Linear")
        self.assertTrue(r.needs_transpose, "nn.Linear stores [N, K]")
        self.assertFalse(r.accepted)
        self.assertIn("50257", r.reason)
        self.assertIn(str(pf.N_TILE), r.reason)
        self.assertNotEqual(50257 % pf.N_TILE, 0)


class TestFailLoudInputs(unittest.TestCase):
    def test_uint8_activation_is_refused(self):
        """Already-offset input would be offset twice -- a silent 128 bias."""
        with self.assertRaises(ab.ActivationBridgeError):
            ab.to_uint8(torch.zeros(2, 256, dtype=torch.uint8),
                        torch.zeros(2, dtype=torch.int32))

    def test_zero_point_outside_the_signed_domain_is_refused(self):
        for bad in (200, -200):
            with self.subTest(zp=bad):
                with self.assertRaises(ab.ActivationBridgeError):
                    ab.to_uint8(torch.zeros(2, 256, dtype=torch.int8),
                                torch.full((2,), bad, dtype=torch.int32))

    def test_zero_point_shape_mismatch_is_refused(self):
        with self.assertRaises(ab.ActivationBridgeError):
            ab.to_uint8(torch.zeros(4, 256, dtype=torch.int8),
                        torch.zeros(3, dtype=torch.int32))

    def test_non_finite_scale_is_refused(self):
        _, _, h = _make_weight(*SMALL, api.LAYOUT_Q8)
        raw = torch.zeros(2, h.n)
        for bad in (float("nan"), float("inf")):
            with self.subTest(v=bad):
                with self.assertRaises(ab.ActivationBridgeError):
                    ab.apply_correction(raw, torch.tensor([1.0, bad]),
                                        torch.full((2,), 128, dtype=torch.int32),
                                        torch.zeros(h.n))

    def test_scale_shape_mismatch_is_refused(self):
        _, _, h = _make_weight(*SMALL, api.LAYOUT_Q8)
        with self.assertRaises(ab.ActivationBridgeError):
            ab.apply_correction(torch.zeros(4, h.n), torch.ones(3),
                                torch.full((4,), 128, dtype=torch.int32),
                                torch.zeros(h.n))


class TestDispatcherBoundary(unittest.TestCase):
    def test_the_op_is_registered_and_callable(self):
        self.assertTrue(hasattr(torch.ops.helion_hexagon, "quantized_linear"))

    def test_op_matches_the_direct_bridge(self):
        w, ws, h = _make_weight(*SMALL, api.LAYOUT_Q8)
        q, a, z = _act(4, SMALL[0], symmetric=True)
        torch_op.REGISTRY.register(h)
        via_op = torch.ops.helion_hexagon.quantized_linear(
            q, a, z.to(torch.int32), h.cache_id, h.n, "host", "auto")
        direct = _bridged(q, a, z, h)
        self.assertTrue(torch.equal(via_op, direct))

    def test_fake_impl_needs_neither_registry_nor_device(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            q = torch.zeros(5, 512, dtype=torch.int8)
            out = torch.ops.helion_hexagon.quantized_linear(
                q, torch.ones(5), torch.zeros(5, dtype=torch.int32),
                "never-registered-id", 128, "host", "auto")
            self.assertEqual(tuple(out.shape), (5, 128))
            self.assertEqual(out.dtype, torch.float32)

    def test_unregistered_handle_id_fails_loudly(self):
        q = torch.zeros(2, 512, dtype=torch.int8)
        with self.assertRaises(torch_op.HandleRegistryError):
            torch.ops.helion_hexagon.quantized_linear(
                q, torch.ones(2), torch.zeros(2, dtype=torch.int32),
                "no-such-handle", 128, "host", "auto")

    def test_handle_id_is_content_keyed_so_it_survives_a_round_trip(self):
        _, _, h1 = _make_weight(*SMALL, api.LAYOUT_Q8, seed=3)
        _, _, h2 = _make_weight(*SMALL, api.LAYOUT_Q8, seed=3)
        self.assertIsNot(h1, h2)
        self.assertEqual(h1.cache_id, h2.cache_id)
        self.assertEqual(torch_op.REGISTRY.register(h1),
                         torch_op.REGISTRY.register(h2))


class TestOrientationAnchor(unittest.TestCase):
    """Prove (k, n) is not swapped anywhere between the module and the blob."""

    def _coord_weight(self, k, n):
        """w[k,n] carries its own coordinates, so a swap cannot look plausible."""
        kk = torch.arange(k).view(k, 1)
        nn_ = torch.arange(n).view(1, n)
        return ((kk * 7 + nn_ * 3) % 15 - 7).to(torch.float32)

    def test_conv1d_is_not_transposed_and_linear_is(self):
        from transformers.pytorch_utils import Conv1D

        k, n = 512, 128
        conv = Conv1D(n, k)                      # stores [K, N]
        self.assertEqual(tuple(conv.weight.shape), (k, n))
        self.assertEqual(tm._kn_of(conv), (k, n, False))
        lin = torch.nn.Linear(k, n)              # stores [N, K]
        self.assertEqual(tuple(lin.weight.shape), (n, k))
        self.assertEqual(tm._kn_of(lin), (k, n, True))

    def test_the_same_kn_element_survives_pack_and_unpack(self):
        from transformers.pytorch_utils import Conv1D
        from helion._compiler.qualcomm.weight_pack import unpack_q8x4x2

        k, n = 512, 128
        w = self._coord_weight(k, n)
        conv = Conv1D(n, k)
        with torch.no_grad():
            conv.weight.copy_(w)
        lin = torch.nn.Linear(k, n)
        with torch.no_grad():
            lin.weight.copy_(w.t())              # same maths, other storage

        for mod in (conv, lin):
            kn = tm.weight_kn(mod)
            self.assertEqual(tuple(kn.shape), (k, n))
            self.assertTrue(torch.equal(kn, w), f"{type(mod).__name__} orientation")
            q, scale = tm.quantize_weight_groupwise(kn, layout_id=api.LAYOUT_Q8)
            h = api.prepare_hexagon_weight(q, scale, layout=api.LAYOUT_Q8)
            geo = pf.blob_geometry(h.layout_id, k, n)
            body = h.blob[geo.packed_off: geo.packed_off + geo.packed_bytes]
            back = unpack_q8x4x2(
                torch.frombuffer(bytearray(body), dtype=torch.int8), k, n)
            self.assertTrue(torch.equal(back, q),
                            f"{type(mod).__name__}: (k,n) swapped by pack/unpack")
            # and a non-square spot check, so a transpose cannot hide in symmetry
            self.assertEqual(int(back[3, 70]), int(q[3, 70]))


class TestFeatureIsOffByDefault(unittest.TestCase):
    def test_importing_does_not_need_sdk_adb_or_a_board(self):
        import os
        import subprocess
        import sys
        from pathlib import Path

        repo = Path(__file__).resolve().parent.parent
        code = (
            "import os\n"
            "for k in list(os.environ):\n"
            "    if 'HEXAGON' in k or 'ADB' in k: del os.environ[k]\n"
            "from helion._compiler.qualcomm import torch_module, torch_op\n"
            "import torch\n"
            "print('OK', hasattr(torch.ops.helion_hexagon, 'quantized_linear'))\n"
        )
        r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, cwd=repo, env={**os.environ})
        self.assertIn("OK True", r.stdout, r.stderr[-800:])


class TestSwappedModuleEndToEndOnHost(unittest.TestCase):
    """A real Conv1D -> HexagonQuantizedLinear, judged against an f64 anchor.

    This is the whole module path in one go -- orientation, group-wise weight
    quantization, packing, the registry, the op and the bias -- with the board
    left out. The anchor is built from the quantized operands independently, so
    it measures the PATH, not the quantizer's choice of scales.
    """

    def test_conv1d_swapped_module_matches_an_independent_reference(self):
        from transformers.pytorch_utils import Conv1D

        torch.manual_seed(7)
        k, n, m = 768, 3072, 4                       # the real c_fc shape
        conv = Conv1D(n, k)
        with torch.no_grad():
            conv.weight.normal_(0, 0.02)
            conv.bias.normal_(0, 0.01)

        swapped = tm.HexagonQuantizedLinear.from_module(
            conv, layout_id=api.LAYOUT_Q8, execution="host")
        x = torch.randn(m, k)
        got = swapped(x)
        self.assertEqual(tuple(got.shape), (m, n))
        self.assertEqual(got.dtype, torch.float32)

        # independent anchor: quantize the same way, then f64 arithmetic
        w_kn = tm.weight_kn(conv)
        q_w, w_scale = tm.quantize_weight_groupwise(w_kn, layout_id=api.LAYOUT_Q8)
        q_x, a, z = ab.quantize_activation_per_token(x, symmetric=True)
        ref = _reference_f64(q_x, a, z, q_w, w_scale) + conv.bias.detach().numpy()
        r = ab.BRIDGE_TOLERANCE.passes(got.detach().numpy(), ref)
        self.assertTrue(r["passes"], f"module path: max_abs={r['max_abs']:.3e} "
                                     f"bound={r['bound']:.3e}")

    def test_a_swapped_module_rebuilds_itself_after_the_registry_is_cleared(self):
        """S0a made this self-recovery rather than a manual re-register."""
        import copy
        from transformers.pytorch_utils import Conv1D

        torch.manual_seed(8)
        conv = Conv1D(128, 512)
        swapped = tm.HexagonQuantizedLinear.from_module(conv, execution="host")
        x = torch.randn(2, 512)
        want = swapped(x)
        clone = copy.deepcopy(swapped)
        torch_op.REGISTRY.clear()                  # simulate a fresh process
        self.assertEqual(len(torch_op.REGISTRY), 0)
        self.assertTrue(torch.equal(clone(x), want))


class TestSwapPolicy(unittest.TestCase):
    def test_auto_keeps_an_unsupported_layer_and_force_refuses_it(self):
        model = torch.nn.Module()
        model.bad = torch.nn.Linear(100, 50)       # K=100: not a multiple of 256
        kept = tm.swap_layers(model, ["bad"], strict=False)
        self.assertEqual(kept, {})
        self.assertIsInstance(model.bad, torch.nn.Linear)
        with self.assertRaises(tm.ModuleSwapError):
            tm.swap_layers(model, ["bad"], strict=True)


if __name__ == "__main__":
    unittest.main()
