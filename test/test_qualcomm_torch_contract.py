"""S0a: the hardened contract -- identity, recovery, types, and a real bound.

Host only. Complements ``test_qualcomm_torch_bridge.py`` (S0), which is kept as
the DEVELOPMENT corpus. Nothing here reuses S0's cases to justify a threshold.

Three things S0 got away with and this file does not:

* the correction was an *argument*, so weight A's handle could be paired with
  weight B's correction and every check would pass;
* a content-stable id was mistaken for a recoverable object -- it is not, and a
  module that persisted only the id dies on the first forward in a fresh process;
* the acceptance threshold came from the worst error on the very cases it judged.
"""

from __future__ import annotations

import copy
import io
import unittest

import numpy as np
import torch

from helion._compiler.qualcomm import activation_bridge as ab
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import torch_module as tm
from helion._compiler.qualcomm import torch_op


# --------------------------------------------------------------- helpers ----

def _pack(w_i8, wscale, layout):
    return api.prepare_hexagon_weight(w_i8, wscale, layout=layout)


def _reference_f64(q_s8, ascale, zp_s8, w_i8, wscale):
    """float64, straight from the integers. Shares nothing with production."""
    q = q_s8.numpy().astype(np.float64)
    w = w_i8.numpy().astype(np.float64)
    a = ascale.numpy().astype(np.float64)
    z = zp_s8.numpy().astype(np.float64)
    ws = wscale.numpy().astype(np.float64)
    k, n = w.shape
    acc = np.zeros((q.shape[0], n), dtype=np.float64)
    for dd in range(k // pf.K_BLOCK):
        sl = slice(dd * pf.K_BLOCK, (dd + 1) * pf.K_BLOCK)
        acc += ((q[:, sl] - z[:, None]) @ w[sl, :]) * ws[dd]
    return acc * a[:, None]


def _partial_and_sumw(q_s8, zp_s8, w_i8):
    """The integer quantities the bound needs, computed independently."""
    u8 = (q_s8.to(torch.int16) + 128).numpy().astype(np.float64)
    w = w_i8.numpy().astype(np.float64)
    k, n = w.shape
    d = k // pf.K_BLOCK
    partial = np.zeros((u8.shape[0], d, n), dtype=np.float64)
    for dd in range(d):
        sl = slice(dd * pf.K_BLOCK, (dd + 1) * pf.K_BLOCK)
        partial[:, dd, :] = u8[:, sl] @ w[sl, :]
    sumw = w.reshape(d, pf.K_BLOCK, n).sum(axis=1)
    return partial, sumw


def _run_host(q_s8, ascale, zp_s8, handle):
    hid = torch_op.REGISTRY.register(handle)
    return torch.ops.helion_hexagon.quantized_linear(
        q_s8.contiguous(), ascale.contiguous(),
        zp_s8.to(torch.int32).contiguous(), hid, handle.n, "host", "auto")


# ------------------------------------------------------- held-out corpus ----

def _heldout_cases():
    """Deliberately NOT the S0 cases: different weight patterns, cancellation,
    extreme zero points, and D = 1, 2, 3, 8, 12.

    None of these took any part in choosing the bound's safety factor, which was
    frozen at 2.0 on the S0 corpus beforehand.
    """
    g = torch.Generator().manual_seed(20260721)
    cases = []
    for d, n, layout, pattern, zmode in (
        (1, 64, api.LAYOUT_Q8, "uniform", "sym"),
        (2, 128, api.LAYOUT_Q8, "bimodal", "extreme_lo"),
        (3, 3072, api.LAYOUT_Q8, "sparse", "extreme_hi"),
        (8, 192, api.LAYOUT_Q8, "cancelling", "asym"),
        (12, 64, api.LAYOUT_Q8, "alternating", "sym"),
        (1, 64, api.LAYOUT_Q4, "uniform", "extreme_hi"),
        (2, 128, api.LAYOUT_Q4, "cancelling", "asym"),
        (3, 192, api.LAYOUT_Q4, "alternating", "extreme_lo"),
        (8, 128, api.LAYOUT_Q4, "sparse", "sym"),
        (12, 64, api.LAYOUT_Q4, "bimodal", "asym"),
    ):
        k = d * pf.K_BLOCK
        hi = 8 if layout == api.LAYOUT_Q4 else 128
        lo = -8 if layout == api.LAYOUT_Q4 else -128
        if pattern == "uniform":
            w = torch.randint(lo, hi, (k, n), generator=g, dtype=torch.int8)
        elif pattern == "bimodal":
            w = torch.where(torch.rand(k, n, generator=g) < 0.5,
                            torch.full((k, n), lo + 1), torch.full((k, n), hi - 1)
                            ).to(torch.int8)
        elif pattern == "sparse":
            w = (torch.randint(lo, hi, (k, n), generator=g)
                 * (torch.rand(k, n, generator=g) < 0.05)).to(torch.int8)
        elif pattern == "cancelling":
            # +v, -v in adjacent rows: sumw ~ 0, so the correction nearly
            # vanishes and any error in it is exposed rather than masked
            base = torch.randint(1, hi, (k // 2, n), generator=g)
            w = torch.stack([base, -base], dim=1).reshape(k, n).to(torch.int8)
        else:                                     # alternating sign by column
            base = torch.randint(1, hi, (k, n), generator=g)
            sign = torch.where(torch.arange(n) % 2 == 0, 1, -1)
            w = (base * sign).to(torch.int8)
        ws = (torch.rand(d, n, generator=g) * 5e-3 + 1e-6).float()
        m = int(torch.randint(1, 9, (1,), generator=g))
        q = torch.randint(-128, 128, (m, k), generator=g, dtype=torch.int8)
        a = (torch.rand(m, generator=g) * 2.0 + 0.05).float()
        if zmode == "sym":
            z = torch.zeros(m, dtype=torch.int32)
        elif zmode == "extreme_lo":
            z = torch.full((m,), -128, dtype=torch.int32)
        elif zmode == "extreme_hi":
            z = torch.full((m,), 127, dtype=torch.int32)
        else:
            z = torch.randint(-128, 128, (m,), generator=g, dtype=torch.int32)
        cases.append((f"D{d}_N{n}_{pattern}_{zmode}_"
                      f"{'Q4' if layout == api.LAYOUT_Q4 else 'Q8'}",
                      w, ws, layout, q, a, z))
    return cases


class TestIndependentErrorBound(unittest.TestCase):
    """|error| / B on a corpus that took no part in choosing B."""

    def test_held_out_corpus_stays_within_the_derived_bound(self):
        rows = []
        for name, w, ws, layout, q, a, z in _heldout_cases():
            with self.subTest(case=name):
                h = _pack(w, ws, layout)
                got = _run_host(q, a, z, h).numpy()
                ref = _reference_f64(q, a, z, w, ws)
                partial, sumw = _partial_and_sumw(q, z, w)
                B = ab.error_bound(partial, ws.numpy(), sumw, a.numpy(),
                                   (z + 128).numpy(), ref)
                r = ab.bound_report(got, ref, B)
                rows.append((name, r))
                self.assertTrue(
                    r["within_bound"],
                    f"{name}: |err|/B max={r['max']:.4f} p99={r['p99']:.4f}")
        worst = max(r["max"] for _, r in rows)
        self.assertLessEqual(worst, 1.0)
        # and the bound must not be vacuous: something has to approach it
        self.assertGreater(worst, 1e-3, f"bound looks vacuous: worst={worst:.2e}")

    def test_an_injected_correction_error_breaks_the_bound(self):
        # The case MUST be one where the correction actually carries weight.
        # The first draft injected into the "cancelling" corpus, where sumw ~ 0
        # and therefore corr ~ 0: a *relative* perturbation of a near-zero vector
        # is a near-zero perturbation, so the control passed while proving
        # nothing. Pick the case with the largest correction and assert that
        # premise before relying on it.
        cases = _heldout_cases()
        best, best_mag = None, 0.0
        for c in cases:
            _, w_, ws_, layout_, q_, a_, z_ = c
            h_ = _pack(w_, ws_, layout_)
            mag = float(ab.correction_vector(h_).abs().max())
            if mag > best_mag:
                best, best_mag = c, mag
        self.assertGreater(best_mag, 1.0,
                           "no held-out case has a correction big enough to "
                           "make this control meaningful")
        name, w, ws, layout, q, a, z = best
        h = _pack(w, ws, layout)
        hid = torch_op.REGISTRY.register(h)
        entry = torch_op.REGISTRY.entry(hid)
        ref = _reference_f64(q, a, z, w, ws)
        partial, sumw = _partial_and_sumw(q, z, w)
        B = ab.error_bound(partial, ws.numpy(), sumw, a.numpy(),
                           (z + 128).numpy(), ref)
        u8, zp_u8 = ab.to_uint8(q, z)
        raw = api.hexagon_quantized_matmul(u8, a, h, execution="host")
        for frac in (1e-3, 1e-5):
            with self.subTest(frac=frac):
                bad = ab.apply_correction(raw, a, zp_u8,
                                          entry.correction * (1.0 + frac))
                self.assertFalse(
                    ab.bound_report(bad.numpy(), ref, B)["within_bound"])

    def test_summing_D_in_the_wrong_order_is_detectable(self):
        """Descending d is a different, and detectable, computation."""
        _, w, ws, layout, q, a, z = _heldout_cases()[4]      # D=12
        h = _pack(w, ws, layout)
        geo = pf.blob_geometry(h.layout_id, h.k, h.n)
        sumw_b = np.frombuffer(
            h.blob[geo.sumw_off: geo.sumw_off + geo.sumw_bytes],
            dtype=np.int32).reshape(h.d, h.n)
        wsb = np.frombuffer(
            h.blob[geo.scale_off: geo.scale_off + geo.scale_bytes],
            dtype=np.float32).reshape(h.d, h.n)
        asc = np.zeros(h.n, dtype=np.float32)
        for dd in range(h.d):
            asc = (asc + sumw_b[dd].astype(np.float32) * wsb[dd]).astype(np.float32)
        desc = np.zeros(h.n, dtype=np.float32)
        for dd in reversed(range(h.d)):
            desc = (desc + sumw_b[dd].astype(np.float32) * wsb[dd]).astype(np.float32)
        self.assertTrue(np.array_equal(ab.correction_vector(h).numpy(), asc))
        self.assertFalse(np.array_equal(asc, desc),
                         "D=12 with these scales must expose the order")


class TestCorrectionIsBoundToTheHandle(unittest.TestCase):
    """The op has no correction argument, so a mismatched pair cannot be built."""

    def test_the_op_takes_no_correction_argument(self):
        """Judged on the registered SCHEMA, which is what callers can pass."""
        schema = str(torch.ops.helion_hexagon.quantized_linear.default._schema)
        self.assertNotIn("correction", schema, schema)
        for want in ("x_q", "x_scale", "x_zero_point", "handle_id", "n",
                     "execution", "path"):
            self.assertIn(want, schema, schema)

    def test_correction_is_derived_at_registration_from_the_blob(self):
        g = torch.Generator().manual_seed(5)
        w = torch.randint(-127, 128, (512, 128), generator=g, dtype=torch.int8)
        ws = (torch.rand(2, 128, generator=g) * 2e-3 + 1e-5).float()
        h = _pack(w, ws, api.LAYOUT_Q8)
        hid = torch_op.REGISTRY.register(h)
        entry = torch_op.REGISTRY.entry(hid)
        self.assertTrue(torch.equal(entry.correction, ab.correction_vector(h)))
        self.assertEqual(entry.correction_sha256,
                         torch_op._sha256_tensor(ab.correction_vector(h)))

    def test_two_weights_get_two_different_corrections_and_identities(self):
        g = torch.Generator().manual_seed(6)
        ws = (torch.rand(2, 128, generator=g) * 2e-3 + 1e-5).float()
        wa = torch.randint(-127, 128, (512, 128), generator=g, dtype=torch.int8)
        wb = torch.randint(-127, 128, (512, 128), generator=g, dtype=torch.int8)
        ha, hb = _pack(wa, ws, api.LAYOUT_Q8), _pack(wb, ws, api.LAYOUT_Q8)
        ea = torch_op.REGISTRY.entry(torch_op.REGISTRY.register(ha))
        eb = torch_op.REGISTRY.entry(torch_op.REGISTRY.register(hb))
        self.assertNotEqual(ea.correction_sha256, eb.correction_sha256)
        self.assertNotEqual(ea.identity, eb.identity)

    def test_a_tampered_registry_correction_is_caught(self):
        g = torch.Generator().manual_seed(7)
        w = torch.randint(-127, 128, (512, 128), generator=g, dtype=torch.int8)
        ws = (torch.rand(2, 128, generator=g) * 2e-3 + 1e-5).float()
        h = _pack(w, ws, api.LAYOUT_Q8)
        hid = torch_op.REGISTRY.register(h)
        entry = torch_op.REGISTRY.entry(hid)
        entry.correction[0] += 1.0                       # tamper in place
        q = torch.zeros(2, 512, dtype=torch.int8)
        with self.assertRaises(torch_op.RouteContractError):
            torch.ops.helion_hexagon.quantized_linear(
                q, torch.ones(2), torch.zeros(2, dtype=torch.int32),
                hid, h.n, "host", "auto")

    def test_wrong_n_is_refused(self):
        g = torch.Generator().manual_seed(8)
        w = torch.randint(-127, 128, (512, 128), generator=g, dtype=torch.int8)
        ws = (torch.rand(2, 128, generator=g) * 2e-3 + 1e-5).float()
        h = _pack(w, ws, api.LAYOUT_Q8)
        hid = torch_op.REGISTRY.register(h)
        q = torch.zeros(2, 512, dtype=torch.int8)
        with self.assertRaises(torch_op.RouteContractError):
            torch.ops.helion_hexagon.quantized_linear(
                q, torch.ones(2), torch.zeros(2, dtype=torch.int32),
                hid, 64, "host", "auto")

    def test_wrong_handle_id_is_refused(self):
        q = torch.zeros(2, 512, dtype=torch.int8)
        with self.assertRaises(torch_op.HandleRegistryError):
            torch.ops.helion_hexagon.quantized_linear(
                q, torch.ones(2), torch.zeros(2, dtype=torch.int32),
                "not-a-handle", 128, "host", "auto")


class TestFrozenOperandTypes(unittest.TestCase):
    """No implicit cast, broadcast, silent copy or wrong device."""

    def setUp(self):
        g = torch.Generator().manual_seed(9)
        w = torch.randint(-127, 128, (512, 128), generator=g, dtype=torch.int8)
        ws = (torch.rand(2, 128, generator=g) * 2e-3 + 1e-5).float()
        self.h = _pack(w, ws, api.LAYOUT_Q8)
        self.hid = torch_op.REGISTRY.register(self.h)
        self.q = torch.zeros(4, 512, dtype=torch.int8)
        self.s = torch.ones(4, dtype=torch.float32)
        self.z = torch.zeros(4, dtype=torch.int32)

    def _call(self, q=None, s=None, z=None):
        return torch.ops.helion_hexagon.quantized_linear(
            self.q if q is None else q, self.s if s is None else s,
            self.z if z is None else z, self.hid, self.h.n, "host", "auto")

    def test_accepts_the_frozen_types(self):
        out = self._call()
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(tuple(out.shape), (4, self.h.n))
        self.assertTrue(out.is_contiguous())

    def test_uint8_activation_is_refused(self):
        with self.assertRaises(Exception):
            self._call(q=self.q.to(torch.uint8))

    def test_float64_scale_is_refused(self):
        with self.assertRaises(torch_op.RouteContractError):
            self._call(s=self.s.to(torch.float64))

    def test_int64_zero_point_is_refused(self):
        with self.assertRaises(torch_op.RouteContractError):
            self._call(z=self.z.to(torch.int64))

    def test_non_contiguous_activation_is_refused(self):
        wide = torch.zeros(4, 1024, dtype=torch.int8)[:, ::2]
        self.assertFalse(wide.is_contiguous())
        with self.assertRaises(torch_op.RouteContractError):
            self._call(q=wide)

    def test_broadcastable_but_wrong_shape_scale_is_refused(self):
        for bad in (torch.ones(1, dtype=torch.float32),
                    torch.ones(4, 1, dtype=torch.float32)):
            with self.subTest(shape=tuple(bad.shape)):
                with self.assertRaises(torch_op.RouteContractError):
                    self._call(s=bad)

    def test_zero_point_outside_the_signed_domain_is_refused(self):
        with self.assertRaises(ab.ActivationBridgeError):
            self._call(z=torch.full((4,), 200, dtype=torch.int32))

    def test_invalid_path_and_execution_are_refused(self):
        for path in ("turbo", "", "FAST"):
            with self.subTest(path=path):
                with self.assertRaises(torch_op.RouteContractError):
                    torch.ops.helion_hexagon.quantized_linear(
                        self.q, self.s, self.z, self.hid, self.h.n, "host", path)
        with self.assertRaises(torch_op.RouteContractError):
            torch.ops.helion_hexagon.quantized_linear(
                self.q, self.s, self.z, self.hid, self.h.n, "gpu", "auto")


class TestStateDictRecovery(unittest.TestCase):
    """A module must rebuild from its own persisted tensors, not from a registry."""

    def _module(self, seed=11):
        from transformers.pytorch_utils import Conv1D

        torch.manual_seed(seed)
        conv = Conv1D(128, 512)
        with torch.no_grad():
            conv.weight.normal_(0, 0.02)
            conv.bias.normal_(0, 0.01)
        return tm.HexagonQuantizedLinear.from_module(conv, execution="host")

    def test_state_dict_carries_what_is_needed_to_rebuild(self):
        sd = self._module().state_dict()
        self.assertIn("q_weight", sd)
        self.assertIn("w_scale", sd)
        self.assertEqual(sd["q_weight"].dtype, torch.int8)
        self.assertEqual(sd["w_scale"].dtype, torch.float32)

    def test_full_round_trip_through_a_cleared_registry(self):
        mod = self._module()
        x = torch.randn(4, 512)
        before = mod(x)
        id_before = mod.handle_id
        corr_before = mod.correction_sha256

        buf = io.BytesIO()
        torch.save(mod.state_dict(), buf)
        buf.seek(0)
        sd = torch.load(buf, weights_only=True)

        # every trace of the old process's registry goes away
        torch_op.REGISTRY.clear()
        self.assertEqual(len(torch_op.REGISTRY), 0)

        fresh = tm.HexagonQuantizedLinear(
            torch.zeros_like(sd["q_weight"]), torch.zeros_like(sd["w_scale"]),
            torch.zeros_like(sd["bias"]), layout_id=api.LAYOUT_Q8,
            execution="host")
        fresh.load_state_dict(sd)
        after = fresh(x)                       # must lazily rebuild + register

        self.assertTrue(torch.equal(before, after))
        self.assertEqual(fresh.handle_id, id_before)
        self.assertEqual(fresh.correction_sha256, corr_before)

    def test_deepcopy_then_cleared_registry_still_works(self):
        mod = self._module(seed=12)
        x = torch.randn(2, 512)
        want = mod(x)
        clone = copy.deepcopy(mod)
        torch_op.REGISTRY.clear()
        self.assertTrue(torch.equal(clone(x), want))

    def test_loading_different_weights_drops_the_stale_identity(self):
        a = self._module(seed=13)
        b = self._module(seed=14)
        self.assertNotEqual(a.handle_id, b.handle_id)
        old_id = a.handle_id
        a.load_state_dict(b.state_dict())
        self.assertEqual(a.handle_id, b.handle_id)
        self.assertNotEqual(a.handle_id, old_id)


class TestRouteEvidenceIsObservable(unittest.TestCase):
    """S1 must read the route, not infer it from timing or output."""

    def test_evidence_is_reported_from_the_torch_entry(self):
        from transformers.pytorch_utils import Conv1D

        torch.manual_seed(15)
        conv = Conv1D(128, 512)
        mod = tm.HexagonQuantizedLinear.from_module(conv, execution="host",
                                                    path="auto")
        mod(torch.randn(3, 512))
        ev = mod.last_route_evidence
        for key in ("execution", "requested_path", "selected_path", "mode",
                    "handle_id", "correction_sha256", "registry_identity",
                    "session_id", "request_id", "rpc_count", "fallback_lanes"):
            self.assertIn(key, ev, f"route evidence is missing {key!r}")
        self.assertEqual(ev["execution"], "host")
        self.assertEqual(ev["requested_path"], "auto")
        self.assertEqual(ev["handle_id"], mod.handle_id)
        self.assertEqual(ev["correction_sha256"], mod.correction_sha256)

    def test_the_requested_path_is_recorded_verbatim(self):
        from transformers.pytorch_utils import Conv1D

        torch.manual_seed(16)
        conv = Conv1D(128, 512)
        for path in ("slow", "auto"):
            with self.subTest(path=path):
                mod = tm.HexagonQuantizedLinear.from_module(
                    conv, execution="host", path=path)
                mod(torch.randn(2, 512))
                self.assertEqual(mod.last_route_evidence["requested_path"], path)


if __name__ == "__main__":
    unittest.main()
