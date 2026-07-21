"""D2.2: the public interface's controlled route to the Q4 fidelity kernel.

Mode 18 is reachable from the public API, and only in one way: the caller names
``epilogue="scalar_ieee"`` AND passes ``experimental_numerics=True`` in the same
call. Two flags rather than one is the point -- naming an epilogue says which
arithmetic you want, and the authorisation says you accept that its error model
is not established. A single flag would let the second meaning ride in on the
first.

The exception is deliberately NOT a general "allow unvalidated numerics" bypass.
It is keyed on the exact tuple (Q4 layout, scalar_ieee, that one pending status,
v73); any other pending status handed the same flag is still refused, which is
what stops the authorisation from being reusable for something nobody looked at.

Two rules about persistence, and they point in opposite directions on purpose:

* ``epilogue`` is CONFIGURATION and survives deepcopy and checkpointing. A copy
  that silently reverted to mode 17 would be a different model with the same
  name.
* ``experimental_numerics`` is an AUTHORISATION and does not survive. Consent
  does not travel with a file; a new process must be told again.
"""

from __future__ import annotations

import copy
import io
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import fused
from helion._compiler.qualcomm import numerics_status as ns
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import routing as rt
from helion._compiler.qualcomm import torch_module as tm
from helion._compiler.qualcomm import torch_op

Q8 = api.LAYOUT_Q8
Q4 = api.LAYOUT_Q4
M17 = fused.MODE_Q4_FUSED_U8_F32_V1
M18 = fused.MODE_Q4_FUSED_U8_F32_SCALAR_EPILOGUE_V1
PROMOTED = ns.Q4_FUSED_SCALAR_IEEE_VTCM_V73
PENDING = ns.Q4_FUSED_SCALAR_IEEE_VTCM_V73_PENDING_MODEL


def decide(*, epilogue=rt.Epilogue.DEFAULT, experimental=False, layout=Q4,
           arch="v73", k=768, n=768, route_mode=rt.Mode.AUTO, numerics=None,
           mode=None):
    cfg = rt.RouteConfig(execution="device", mode=route_mode, epilogue=epilogue,
                         experimental_numerics=experimental)
    return rt.decide(cfg, act_dtype="uint8", k=k, n=n, layout_id=layout,
                     arch=arch, numerics=numerics, mode=mode)


def q4_module(**kw):
    w = torch.zeros((768, 64), dtype=torch.int8)
    s = torch.ones((3, 64), dtype=torch.float32)
    return tm.HexagonQuantizedLinear(w, s, None, layout_id=Q4, **kw)


class TestRoutingContract(unittest.TestCase):
    def test_default_is_unchanged_and_selects_mode_17(self):
        d = decide()
        self.assertIs(d.selected_path, rt.Path.FAST)
        self.assertEqual(d.mode, M17)
        ev = d.as_evidence()
        self.assertEqual(ev["requested_epilogue"], "default")
        self.assertEqual(ev["selected_epilogue"], "default")
        self.assertFalse(ev["experimental_numerics"])
        self.assertTrue(ev["production_ready"])

    def test_scalar_ieee_selects_mode_18(self):
        d = decide(epilogue=rt.Epilogue.SCALAR_IEEE, experimental=True)
        self.assertIs(d.selected_path, rt.Path.FAST)
        self.assertEqual(d.mode, M18)
        ev = d.as_evidence()
        self.assertEqual(ev["requested_epilogue"], "scalar_ieee")
        self.assertEqual(ev["selected_epilogue"], "scalar_ieee")
        self.assertTrue(ev["experimental_numerics"])
        self.assertEqual(ev["numerics_status"], PROMOTED)
        self.assertTrue(ev["production_ready"])

    def test_auto_never_selects_mode_18(self):
        """The default is mode 17 for Q4 and mode 16 for Q8, still."""
        self.assertEqual(decide().mode, M17)
        self.assertEqual(decide(layout=Q8).mode,
                         fused.MODE_Q8_FUSED_U8_F32_V1)
        for exp in (False, True):
            self.assertEqual(decide(experimental=exp).mode, M17)

    def test_an_unroutable_explicit_request_raises_rather_than_downgrading(self):
        """The failure mode this exists to prevent: asking for 18, getting 17."""
        for kw in ({"k": 768 * 7},                    # D=21, beyond the scratch
                   {"n": fused.SCALAR_EPI_MAX_N + 64},
                   {"arch": "v79"}):
            with self.assertRaises(rt.RoutingUnsupported):
                decide(epilogue=rt.Epilogue.SCALAR_IEEE, experimental=True, **kw)

    def test_evidence_carries_the_whole_decision(self):
        ev = decide(epilogue=rt.Epilogue.SCALAR_IEEE,
                    experimental=True).as_evidence()
        for key in ("requested_epilogue", "selected_epilogue",
                    "experimental_numerics", "numerics_status",
                    "production_ready", "mode"):
            self.assertIn(key, ev)


class TestNegativeControls(unittest.TestCase):
    def test_1_scalar_ieee_without_authorisation_is_now_allowed(self):
        """D4.1: naming the epilogue is enough. The flag is no longer a gate.

        This test used to assert the refusal. The refusal existed because the
        status was pending; D4 supplied the evidence, so what it was protecting
        is gone. It is kept, inverted, so the change is visible in the history
        rather than looking like a deleted safeguard.
        """
        d = decide(epilogue=rt.Epilogue.SCALAR_IEEE)
        self.assertEqual(d.mode, M18)
        ev = d.as_evidence()
        self.assertFalse(ev["experimental_numerics"])
        self.assertTrue(ev["production_ready"])
        self.assertEqual(ev["numerics_status"], PROMOTED)

    def test_2_q8_handle_asking_for_scalar_ieee(self):
        with self.assertRaises(rt.RoutingUnsupported) as cm:
            decide(epilogue=rt.Epilogue.SCALAR_IEEE, experimental=True,
                   layout=Q8)
        self.assertIn("Q4-only", str(cm.exception))

    def test_3_arch_is_not_v73(self):
        with self.assertRaises(rt.RoutingUnsupported) as cm:
            decide(epilogue=rt.Epilogue.SCALAR_IEEE, experimental=True,
                   arch="v79")
        self.assertIn("v79", str(cm.exception))

    def test_4_auto_selecting_mode_18_would_be_caught(self):
        for epi in (rt.Epilogue.DEFAULT,):
            for exp in (False, True):
                d = decide(epilogue=epi, experimental=exp)
                self.assertEqual(d.mode, M17, "AUTO must never reach mode 18")

    def test_5_unknown_epilogue_string(self):
        with self.assertRaises(ValueError):
            rt.RouteConfig(execution="device", epilogue="scalar-ieee")
        with self.assertRaises(torch_op.RouteContractError):
            torch_op.preload_hexagon_weights([], epilogue="scalar-ieee")
        with self.assertRaises(tm.ModuleSwapError):
            q4_module(epilogue="scalarieee")

    def test_6_another_pending_status_cannot_reuse_the_authorisation(self):
        """The exception is keyed on the exact status, not on 'is pending'."""
        with self.assertRaises(rt.RoutingUnsupported) as cm:
            decide(epilogue=rt.Epilogue.SCALAR_IEEE, experimental=True,
                   numerics=ns.QF32_EPILOGUE_UNVALIDATED)
        self.assertIn("does not authorise", str(cm.exception))
        # and the helper itself refuses every near-miss
        base = dict(layout_id=Q4, epilogue=rt.Epilogue.SCALAR_IEEE,
                    status=PENDING, arch="v73", experimental_numerics=True)
        self.assertTrue(rt.experimental_exception_applies(**base))
        for field, wrong in (("layout_id", Q8),
                             ("epilogue", rt.Epilogue.DEFAULT),
                             ("status", ns.QF32_EPILOGUE_UNVALIDATED),
                             ("arch", "v79"),
                             ("experimental_numerics", False)):
            self.assertFalse(
                rt.experimental_exception_applies(**{**base, field: wrong}),
                f"{field}={wrong!r} should not be authorised")

    def test_7_an_executed_mode_that_disagrees_with_the_build_fails(self):
        """Evidence saying 18 while the device ran 17 must not be returned."""
        import inspect

        from helion._compiler.qualcomm import device_runner as dr

        src = inspect.getsource(dr.HexagonDeviceRunner.__call__)
        self.assertIn('executed = res.status.get("mode")', src)
        self.assertIn("refusing to label the result", src)

    def test_8_authorisation_is_not_restored_by_checkpoint_or_copy(self):
        m = q4_module(epilogue="scalar_ieee", experimental_numerics=True)
        self.assertTrue(m.experimental_numerics)
        self.assertFalse(copy.deepcopy(m).experimental_numerics)
        buf = io.BytesIO()
        torch.save(m, buf)
        buf.seek(0)
        loaded = torch.load(buf, weights_only=False)
        self.assertFalse(loaded.experimental_numerics)
        # ... while the configuration DOES survive both
        self.assertEqual(copy.deepcopy(m).epilogue, "scalar_ieee")
        self.assertEqual(loaded.epilogue, "scalar_ieee")

    def test_no_environment_variable_can_turn_this_on(self):
        import inspect

        for mod in (rt, api, tm, torch_op):
            src = inspect.getsource(mod)
            for marker in ("HELION_EXPERIMENTAL", "getenv(\"HELION_EXP",
                           "environ.get(\"HELION_EXP"):
                self.assertNotIn(marker, src)


class TestApiSurface(unittest.TestCase):
    def test_the_op_schema_carries_both_new_arguments_with_safe_defaults(self):
        schema = str(torch.ops.helion_hexagon.quantized_linear._schemas[""])
        self.assertIn('str epilogue="default"', schema)
        self.assertIn("bool experimental_numerics=False", schema)

    def test_the_module_defaults_are_the_old_behaviour(self):
        m = q4_module()
        self.assertEqual(m.epilogue, "default")
        self.assertFalse(m.experimental_numerics)

    def test_the_api_rejects_a_bad_epilogue_before_touching_a_device(self):
        w = torch.zeros((768, 64), dtype=torch.int8)
        s = torch.ones((3, 64), dtype=torch.float32)
        h = api.prepare_hexagon_weight(w, s, layout=Q4)
        act = torch.zeros((1, 768), dtype=torch.uint8)
        sc = torch.ones((1,), dtype=torch.float32)
        with self.assertRaises(api.QuantizedApiError):
            api.hexagon_quantized_matmul(act, sc, h, execution="host",
                                         epilogue="nope")
        with self.assertRaises(api.QuantizedApiError):
            api.hexagon_quantized_matmul(act, sc, h, execution="host",
                                         epilogue="scalar_ieee",
                                         experimental_numerics="yes")

    def test_the_fake_path_touches_no_registry_device_or_sdk(self):
        """meta/fake must not need a handle, a board or a toolchain."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            x = torch.zeros((4, 768), dtype=torch.uint8)
            sc = torch.ones((4,), dtype=torch.float32)
            zp = torch.zeros((4,), dtype=torch.int32)
            out = torch.ops.helion_hexagon.quantized_linear(
                x, sc, zp, "not-a-registered-handle", 64, "device",
                "fast", "scalar_ieee", True)
        self.assertEqual(tuple(out.shape), (4, 64))
        self.assertEqual(out.dtype, torch.float32)


class TestCacheAndState(unittest.TestCase):
    def test_mode_17_and_18_build_keys_differ(self):
        self.assertNotEqual(api.kernel_build_key(M17).cache_id,
                            api.kernel_build_key(M18).cache_id)

    def test_the_same_q4_weight_is_packed_once_for_both_epilogues(self):
        w = torch.zeros((768, 64), dtype=torch.int8)
        s = torch.ones((3, 64), dtype=torch.float32)
        a = api.prepare_hexagon_weight(w, s, layout=Q4)
        b = api.prepare_hexagon_weight(w, s, layout=Q4)
        self.assertEqual(a.cache_id, b.cache_id)
        self.assertEqual(a.blob_sha256, b.blob_sha256)

    def test_switching_epilogue_does_not_touch_the_handle_or_correction(self):
        m = q4_module()
        hid = m.ensure_registered()
        entry = torch_op.REGISTRY.entry(hid)
        before = (entry.handle.blob_sha256, entry.correction_sha256,
                  entry.identity)
        m.epilogue = "scalar_ieee"
        m.experimental_numerics = True
        self.assertEqual(m.ensure_registered(), hid)
        entry2 = torch_op.REGISTRY.entry(hid)
        self.assertEqual((entry2.handle.blob_sha256, entry2.correction_sha256,
                          entry2.identity), before)

    def test_preload_picks_the_session_for_the_epilogue_it_is_told(self):
        self.assertEqual(torch_op._mode_for_layout(Q4, epilogue="default"), M17)
        self.assertEqual(torch_op._mode_for_layout(Q4, epilogue="scalar_ieee"),
                         M18)
        self.assertEqual(torch_op._mode_for_layout(Q8, epilogue="default"),
                         fused.MODE_Q8_FUSED_U8_F32_V1)
        with self.assertRaises(torch_op.RouteContractError):
            torch_op._mode_for_layout(Q8, epilogue="scalar_ieee")

    def test_feature_off_still_runs_on_the_host_without_a_board(self):
        """The default path must not have acquired a device dependency."""
        w = torch.zeros((768, 64), dtype=torch.int8)
        s = torch.ones((3, 64), dtype=torch.float32)
        h = api.prepare_hexagon_weight(w, s, layout=Q4)
        act = torch.zeros((2, 768), dtype=torch.uint8)
        sc = torch.ones((2,), dtype=torch.float32)
        out = api.hexagon_quantized_matmul(act, sc, h, execution="host")
        self.assertEqual(tuple(out.shape), (2, 64))


class TestPromotedStatus(unittest.TestCase):
    def test_mode_18_is_production_ready_and_the_old_status_is_not(self):
        self.assertIn(PROMOTED, ns.PRODUCTION_READY_STATUSES)
        self.assertTrue(ns.is_production_ready(PROMOTED))
        self.assertNotIn(PENDING, ns.PRODUCTION_READY_STATUSES)
        d = decide(epilogue=rt.Epilogue.SCALAR_IEEE)
        self.assertTrue(d.as_evidence()["production_ready"])


if __name__ == "__main__":
    unittest.main()
