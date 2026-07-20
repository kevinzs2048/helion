"""M5-F1: the explicit quantized API, its handle, and the two caches."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

from helion._compiler.qualcomm import f32_epilogue as ep
from helion._compiler.qualcomm import fused
from helion._compiler.qualcomm import numerics_status as ns
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import routing as rt

sys.path.insert(0, str(Path(__file__).parent))

from qualcomm_pack_reference import coord_weight  # noqa: E402

K, N, M = 512, 128, 4
D = K // pf.K_BLOCK


def _w8():
    return torch.from_numpy(coord_weight(K, N))


def _w4():
    return torch.from_numpy(
        np.clip(coord_weight(K, N).astype(np.int16), -8, 7).astype(np.int8))


def _ws(seed=3):
    rng = np.random.default_rng(seed)
    return torch.from_numpy(
        (np.abs(rng.standard_normal((D, N))) * 1e-3 + 1e-6).astype(np.float32))


def _act():
    rng = np.random.default_rng(5)
    return torch.from_numpy(rng.integers(0, 256, (M, K)).astype(np.uint8))


def _as(seed=9):
    rng = np.random.default_rng(seed)
    return torch.from_numpy((np.abs(rng.standard_normal(M)) + 0.5).astype(np.float32))


class TestPrepare(unittest.TestCase):
    def test_q8_and_q4_handles_carry_their_identity(self):
        for w, layout, name in ((_w8(), api.LAYOUT_Q8, "HELION_Q8X4X2_KBLOCK_V1"),
                                (_w4(), api.LAYOUT_Q4, "HELION_Q4X4X2_KBLOCK_V1")):
            h = api.prepare_hexagon_weight(w, _ws(), layout=layout)
            self.assertEqual(h.layout_name, name)
            self.assertEqual((h.k, h.n, h.d), (K, N, D))
            self.assertEqual(h.format_version, pf.PACK_FORMAT_VERSION)
            for f in ("blob_sha256", "weight_sha256", "scale_sha256", "cache_id"):
                self.assertTrue(getattr(h, f))
            h.validate()

    def test_uses_the_production_packer(self):
        h = api.prepare_hexagon_weight(_w8(), _ws(), layout=api.LAYOUT_Q8)
        self.assertEqual(h.blob, pf.build_blob(_w8(), _ws(), layout_id=api.LAYOUT_Q8))

    def test_q4_body_is_half(self):
        h8 = api.prepare_hexagon_weight(_w8(), _ws(), layout=api.LAYOUT_Q8)
        h4 = api.prepare_hexagon_weight(_w4(), _ws(), layout=api.LAYOUT_Q4)
        self.assertLess(len(h4.blob), len(h8.blob))

    def test_rejects_bad_inputs(self):
        bad = [
            (torch.zeros(K, N, dtype=torch.float32), _ws(), api.LAYOUT_Q8),
            (torch.zeros(K + 1, N, dtype=torch.int8), _ws(), api.LAYOUT_Q8),
            (torch.zeros(K, N + 1, dtype=torch.int8), _ws(), api.LAYOUT_Q8),
            (_w8(), torch.zeros(D + 1, N), api.LAYOUT_Q8),
            (_w8(), _ws(), 999),
            (torch.full((K, N), 9, dtype=torch.int8), _ws(), api.LAYOUT_Q4),
        ]
        for w, s, layout in bad:
            with self.subTest(layout=layout), self.assertRaises(api.QuantizedApiError):
                api.prepare_hexagon_weight(w, s, layout=layout)

    def test_scale_rules(self):
        for bad, why in ((np.nan, "nan"), (np.inf, "inf"),
                         (-1.0, "negative"), (-0.0, "minus zero")):
            s = _ws().clone()
            s[0, 0] = bad
            with self.subTest(why=why), self.assertRaises(api.QuantizedApiError):
                api.prepare_hexagon_weight(_w8(), s, layout=api.LAYOUT_Q8)
        s = _ws().clone()
        s[:] = 0.0  # +0.0 is legal
        api.prepare_hexagon_weight(_w8(), s, layout=api.LAYOUT_Q8)

    def test_handle_is_a_snapshot_not_a_view(self):
        """Mutating the source tensor must not change an existing handle."""
        w = _w8().clone()
        h1 = api.prepare_hexagon_weight(w, _ws(), layout=api.LAYOUT_Q8)
        before = h1.blob
        w[0, 0] = 111
        self.assertEqual(h1.blob, before)
        h2 = api.prepare_hexagon_weight(w, _ws(), layout=api.LAYOUT_Q8)
        self.assertNotEqual(h1.cache_id, h2.cache_id)

    def test_tampered_handle_fails_validation(self):
        h = api.prepare_hexagon_weight(_w8(), _ws(), layout=api.LAYOUT_Q8)
        bad = bytearray(h.blob)
        bad[pf.HEADER_BYTES] ^= 0x01
        import dataclasses

        t = dataclasses.replace(h, blob=bytes(bad))
        with self.assertRaises(api.QuantizedApiError):
            t.validate()


class TestLoadPacked(unittest.TestCase):
    def test_runs_the_full_validator(self):
        h = api.prepare_hexagon_weight(_w8(), _ws(), layout=api.LAYOUT_Q8)
        got = api.load_packed_weight(h.blob, k=K, n=N, layout=api.LAYOUT_Q8)
        self.assertEqual(got.blob_sha256, h.blob_sha256)

    def test_arbitrary_bytes_are_refused(self):
        with self.assertRaises(api.QuantizedApiError):
            api.load_packed_weight(b"\x00" * 4096, k=K, n=N, layout=api.LAYOUT_Q8)

    def test_layout_is_passed_not_guessed(self):
        h4 = api.prepare_hexagon_weight(_w4(), _ws(), layout=api.LAYOUT_Q4)
        with self.assertRaises(api.QuantizedApiError):
            api.load_packed_weight(h4.blob, k=K, n=N, layout=api.LAYOUT_Q8)


class TestPackedWeightCache(unittest.TestCase):
    def test_same_content_same_id(self):
        a = api.prepare_hexagon_weight(_w8(), _ws(), layout=api.LAYOUT_Q8)
        b = api.prepare_hexagon_weight(_w8(), _ws(), layout=api.LAYOUT_Q8)
        self.assertEqual(a.cache_id, b.cache_id)

    def test_one_weight_byte_invalidates(self):
        w = _w8().clone()
        a = api.prepare_hexagon_weight(w, _ws(), layout=api.LAYOUT_Q8)
        w[3, 7] = torch.tensor(int(w[3, 7]) ^ 1, dtype=torch.int8)
        b = api.prepare_hexagon_weight(w, _ws(), layout=api.LAYOUT_Q8)
        self.assertNotEqual(a.cache_id, b.cache_id)

    def test_one_scale_value_invalidates(self):
        s = _ws().clone()
        a = api.prepare_hexagon_weight(_w8(), s, layout=api.LAYOUT_Q8)
        s[0, 1] = s[0, 1] * 2
        b = api.prepare_hexagon_weight(_w8(), s, layout=api.LAYOUT_Q8)
        self.assertNotEqual(a.cache_id, b.cache_id)

    def test_q8_and_q4_never_share(self):
        a = api.prepare_hexagon_weight(_w4(), _ws(), layout=api.LAYOUT_Q8)
        b = api.prepare_hexagon_weight(_w4(), _ws(), layout=api.LAYOUT_Q4)
        self.assertNotEqual(a.cache_id, b.cache_id)

    def test_m_is_not_part_of_the_key(self):
        """The weight does not depend on M, so changing M must not repack."""
        h = api.prepare_hexagon_weight(_w8(), _ws(), layout=api.LAYOUT_Q8)
        for m in (1, 4, 64):
            act = torch.from_numpy(
                np.random.default_rng(m).integers(0, 256, (m, K)).astype(np.uint8))
            a = torch.ones(m, dtype=torch.float32)
            api.hexagon_quantized_matmul(act, a, h, execution="host")
        self.assertEqual(h.cache_id, api.prepare_hexagon_weight(
            _w8(), _ws(), layout=api.LAYOUT_Q8).cache_id)


class TestKernelBuildCache(unittest.TestCase):
    def test_key_excludes_runtime_shape(self):
        """The generated C is a runtime loop -- M/N/K do not change the source,
        so putting them in the key would only cause spurious rebuilds."""
        k1 = api.kernel_build_key(fused.MODE_Q8_FUSED_U8_F32_V1)
        fields = k1.__dataclass_fields__
        for banned in ("m", "n", "k", "shape"):
            self.assertNotIn(banned, fields)

    def test_q8_and_q4_do_not_share_a_build(self):
        a = api.kernel_build_key(fused.MODE_Q8_FUSED_U8_F32_V1)
        b = api.kernel_build_key(fused.MODE_Q4_FUSED_U8_F32_V1)
        self.assertNotEqual(a.cache_id, b.cache_id)

    def test_arch_and_numerics_invalidate(self):
        base = api.kernel_build_key(fused.MODE_Q8_FUSED_U8_F32_V1)
        import dataclasses

        self.assertNotEqual(
            base.cache_id, dataclasses.replace(base, arch="v75").cache_id)
        self.assertNotEqual(
            base.cache_id,
            dataclasses.replace(base, numerics_contract=ns.UNKNOWN).cache_id)

    def test_scalar_and_hvx_builds_differ(self):
        a = api.kernel_build_key(fused.MODE_Q8_FUSED_U8_F32_V1, hvx=True)
        b = api.kernel_build_key(fused.MODE_Q8_FUSED_U8_F32_V1, hvx=False)
        self.assertNotEqual(a.cache_id, b.cache_id)

    def test_same_key_is_stable_across_calls(self):
        self.assertEqual(api.kernel_build_key(fused.MODE_Q8_FUSED_U8_F32_V1).cache_id,
                         api.kernel_build_key(fused.MODE_Q8_FUSED_U8_F32_V1).cache_id)


class TestExecution(unittest.TestCase):
    def _h(self, layout=api.LAYOUT_Q8):
        w = _w8() if layout == api.LAYOUT_Q8 else _w4()
        return api.prepare_hexagon_weight(w, _ws(), layout=layout)

    def test_host_returns_a_real_float32_tensor(self):
        out = api.hexagon_quantized_matmul(_act(), _as(), self._h())
        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(tuple(out.shape), (M, N))

    def test_host_matches_the_documented_semantics(self):
        h = self._h()
        out = api.hexagon_quantized_matmul(_act(), _as(), h).numpy()
        geo = pf.blob_geometry(api.LAYOUT_Q8, K, N)
        ws = np.frombuffer(h.blob[geo.scale_off:geo.scale_off + geo.scale_bytes],
                           np.float32).reshape(D, N)
        from helion._compiler.qualcomm import q8_partial as q8m

        want = ep.reference_fp32_ops(
            q8m.reference_partial(_act().numpy(), _w8().numpy()), ws, _as().numpy())
        np.testing.assert_array_equal(out.view(np.uint32), want.view(np.uint32))

    def test_q4_and_q8_agree_on_equivalent_weights(self):
        w4 = _w4()
        h8 = api.prepare_hexagon_weight(w4, _ws(), layout=api.LAYOUT_Q8)
        h4 = api.prepare_hexagon_weight(w4, _ws(), layout=api.LAYOUT_Q4)
        o8 = api.hexagon_quantized_matmul(_act(), _as(), h8).numpy()
        o4 = api.hexagon_quantized_matmul(_act(), _as(), h4).numpy()
        np.testing.assert_array_equal(o8.view(np.uint32), o4.view(np.uint32))

    def test_route_evidence_is_attached(self):
        out = api.hexagon_quantized_matmul(_act(), _as(), self._h(), path="auto")
        e = out.helion_route_evidence
        self.assertEqual(e["selected_path"], "fast")
        self.assertEqual(e["mode"], fused.MODE_Q8_FUSED_U8_F32_V1)
        self.assertEqual(e["layout_name"], "HELION_Q8X4X2_KBLOCK_V1")
        self.assertTrue(e["production_ready"])
        self.assertIn("packed", e)


class TestApiNegativeControls(unittest.TestCase):
    def _h(self):
        return api.prepare_hexagon_weight(_w8(), _ws(), layout=api.LAYOUT_Q8)

    def test_missing_activation_scale(self):
        with self.assertRaises(api.QuantizedApiError):
            api.hexagon_quantized_matmul(_act(), None, self._h())

    def test_wrong_activation_scale_shape(self):
        with self.assertRaises(api.QuantizedApiError):
            api.hexagon_quantized_matmul(_act(), torch.ones(M + 1), self._h())

    def test_signed_activation(self):
        with self.assertRaises(api.QuantizedApiError):
            api.hexagon_quantized_matmul(
                torch.zeros(M, K, dtype=torch.int8), _as(), self._h())

    def test_activation_k_must_match_the_handle(self):
        with self.assertRaises(api.QuantizedApiError):
            api.hexagon_quantized_matmul(
                torch.zeros(M, K + 256, dtype=torch.uint8), _as(), self._h())

    def test_raw_bytes_are_not_a_handle(self):
        with self.assertRaises(api.QuantizedApiError):
            api.hexagon_quantized_matmul(_act(), _as(), self._h().blob)

    def test_nonfinite_activation_scale(self):
        for bad in (np.nan, np.inf, -1.0, -0.0):
            s = _as().clone()
            s[0] = bad
            with self.subTest(bad=bad), self.assertRaises(api.QuantizedApiError):
                api.hexagon_quantized_matmul(_act(), s, self._h())

    def test_force_fast_on_wrong_arch_fails_loud(self):
        with self.assertRaises(rt.RoutingUnsupported):
            api.hexagon_quantized_matmul(_act(), _as(), self._h(),
                                         path="fast", arch="v75")

    def test_device_without_a_runner_refuses_rather_than_falling_back(self):
        """A silent host fallback would report device numbers for host work."""
        with self.assertRaises(api.QuantizedApiError) as cm:
            api.hexagon_quantized_matmul(_act(), _as(), self._h(),
                                         execution="device")
        self.assertIn("must not silently fall back", str(cm.exception))

    def test_tampered_handle_is_refused_at_execution(self):
        import dataclasses

        h = self._h()
        bad = bytearray(h.blob)
        bad[-1] ^= 0xFF
        with self.assertRaises(api.QuantizedApiError):
            api.hexagon_quantized_matmul(
                _act(), _as(), dataclasses.replace(h, blob=bytes(bad)))


class TestDefaultsUnchanged(unittest.TestCase):
    def test_graph_transform_untouched_by_this_api(self):
        """The bare mm path stays LEGACY; this API is the only fused entry."""
        from helion._compiler.qualcomm import matmul_graph_transform as gt

        src = Path(gt.__file__).read_text()
        self.assertNotIn("quantized_api", src)
        self.assertNotIn("hexagon_quantized_matmul", src)

    def test_host_execution_touches_no_sdk_or_adb(self):
        import os

        saved = {k: os.environ.pop(k, None)
                 for k in ("HEXAGON_SDK_ROOT", "HELION_HEXAGON_ADB")}
        try:
            api.hexagon_quantized_matmul(_act(), _as(), api.prepare_hexagon_weight(
                _w8(), _ws(), layout=api.LAYOUT_Q8))
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
