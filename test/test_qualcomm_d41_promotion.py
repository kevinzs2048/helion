"""D4.1: what promotion changed, and what it must NOT have changed.

Promotion is a statement about evidence, not about code. So the two halves of
this file pull in opposite directions on purpose:

* the STATUS moved -- mode 18 carries ``q4_fused_scalar_ieee_vtcm_validated_v73``,
  that status is production-ready, the old pending one is produced by nothing,
  and the numerics contract is part of the build key so the artifact gets a new
  build id;
* the ARITHMETIC did not -- mode 18's generated C is byte-identical to what D4
  ran, and modes 16/17's are byte-identical to what they were before mode 18
  existed. A promotion that also changed the kernel would be a promotion of
  something other than the thing that was measured.

And the routing default is pinned hard, because "it got faster by itself" is the
regression this whole line of work has been avoiding: Q4 stays on mode 17 and Q8
on mode 16 unless a caller names the fidelity epilogue.
"""

from __future__ import annotations

import hashlib
import inspect
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import device_runner as dr
from helion._compiler.qualcomm import fused
from helion._compiler.qualcomm import numerics_status as ns
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import routing as rt
from helion._compiler.qualcomm import torch_module as tm
from helion._compiler.qualcomm import torch_op

Q4, Q8 = api.LAYOUT_Q4, api.LAYOUT_Q8
M16 = fused.MODE_Q8_FUSED_U8_F32_V1
M17 = fused.MODE_Q4_FUSED_U8_F32_V1
M18 = fused.MODE_Q4_FUSED_U8_F32_SCALAR_EPILOGUE_V1
PROMOTED = ns.Q4_FUSED_SCALAR_IEEE_VTCM_V73
PENDING = ns.Q4_FUSED_SCALAR_IEEE_VTCM_V73_PENDING_MODEL

# Generated C recorded from the D4 run's HEAD (d924e55c). The kernel text must
# not move across promotion; only the contract attached to it does.
GOLD_C = {
    16: "d99e228dbb6081fc104a83007928c6f6a2851ee01e0d75faeea498bd541f6f1a",
    17: "f32fc99a23e3917622aa3967423c0518ae5b69e0a89430f9bb540bf3648f9c80",
    18: "5610d6e38a652e794b9d9f9297c01fc2c7abdb6a4936bb5166a8232659cd2744",
}
# Build key mode 18 carried while its status was pending, i.e. during D4.
D4_MODE18_CACHE_ID = "cd1319dd5e51c3afb650054ad921bc62"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def decide(*, epilogue=rt.Epilogue.DEFAULT, experimental=False, layout=Q4,
           arch="v73", k=768, n=768, route_mode=rt.Mode.AUTO):
    cfg = rt.RouteConfig(execution="device", mode=route_mode, epilogue=epilogue,
                         experimental_numerics=experimental)
    return rt.decide(cfg, act_dtype="uint8", k=k, n=n, layout_id=layout,
                     arch=arch)


class TestStatusPromotion(unittest.TestCase):
    def test_mode_18_carries_the_promoted_status(self):
        self.assertEqual(rt.NUMERICS_FOR_MODE[M18], PROMOTED)
        self.assertIn(PROMOTED, ns.PRODUCTION_READY_STATUSES)
        self.assertTrue(ns.is_production_ready(PROMOTED))
        ns.assert_production_ready(PROMOTED, "mode 18")

    def test_the_pending_status_survives_for_history_but_is_unreachable(self):
        self.assertIn(PENDING, ns.ALL_STATUSES)           # old reports parse
        self.assertNotIn(PENDING, ns.PRODUCTION_READY_STATUSES)
        self.assertNotIn(PENDING, rt.NUMERICS_FOR_MODE.values())
        self.assertIn(PENDING, ns.STATUS_REASONS)

    def test_the_committed_d4_results_still_parse_and_still_say_pending(self):
        """The promotion must not rewrite what the run actually reported."""
        import json

        f = Path(__file__).resolve().parent / "qualcomm_d4_results.json"
        if not f.is_file():
            self.skipTest("no committed D4 results")
        rep = json.loads(f.read_text())
        q4 = [g for n, g in rep["groups"].items() if n.startswith("Q4/")]
        self.assertTrue(q4)
        for g in q4:
            self.assertEqual(g["per_step"][0]["numerics_status"], PENDING)
            self.assertFalse(g["per_step"][0]["production_ready"])

    def test_the_contract_change_gives_a_new_build_id(self):
        key = api.kernel_build_key(M18)
        self.assertEqual(key.numerics_contract, PROMOTED)
        self.assertNotEqual(key.cache_id, D4_MODE18_CACHE_ID)

    def test_16_and_17_build_keys_did_not_move(self):
        for mode in (M16, M17):
            self.assertEqual(api.kernel_build_key(mode).numerics_contract,
                             rt.NUMERICS_FOR_MODE[mode])
        self.assertNotEqual(api.kernel_build_key(M17).cache_id,
                            api.kernel_build_key(M18).cache_id)


class TestArithmeticDidNotMove(unittest.TestCase):
    def test_generated_c_is_byte_identical_to_the_d4_run(self):
        for mode, want in GOLD_C.items():
            got = _sha(fused.kernel_c(mode) + fused.adapter_c(mode))
            self.assertEqual(got, want, f"mode {mode} generated C moved")

    def test_the_codegen_flags_are_unchanged(self):
        from helion._compiler.qualcomm.device import hexagon_cross as hx

        self.assertIn("-ffp-contract=off", hx.CODEGEN_FLAGS)
        self.assertIn("-mhvx", hx.CODEGEN_FLAGS)

    def test_mode_18s_epilogue_is_still_scalar_ieee(self):
        fn = fused.scalar_epi_kernel_fn()
        epi = fn[fn.index("for (int j = 0; j < 64; ++j) {"):]
        self.assertNotIn("qf32", epi)
        self.assertIn("acc = acc + term;", epi)


class TestDefaultRoutingCannotRegress(unittest.TestCase):
    def test_default_q4_is_mode_17_and_default_q8_is_mode_16(self):
        self.assertEqual(decide(layout=Q4).mode, M17)
        self.assertEqual(decide(layout=Q8).mode, M16)
        for exp in (False, True):
            self.assertEqual(decide(layout=Q4, experimental=exp).mode, M17)

    def test_scalar_ieee_q4_is_mode_18_without_any_authorisation(self):
        d = decide(epilogue=rt.Epilogue.SCALAR_IEEE)
        self.assertEqual(d.mode, M18)
        ev = d.as_evidence()
        self.assertEqual(ev["requested_epilogue"], "scalar_ieee")
        self.assertEqual(ev["selected_epilogue"], "scalar_ieee")
        self.assertEqual(ev["numerics_status"], PROMOTED)
        self.assertTrue(ev["production_ready"])
        self.assertFalse(ev["experimental_numerics"])

    def test_the_refusals_that_must_survive_promotion(self):
        with self.assertRaises(rt.RoutingUnsupported):      # Q8 has no mode 18
            decide(epilogue=rt.Epilogue.SCALAR_IEEE, layout=Q8)
        with self.assertRaises(rt.RoutingUnsupported):      # not v73
            decide(epilogue=rt.Epilogue.SCALAR_IEEE, arch="v79")
        with self.assertRaises(rt.RoutingUnsupported):      # D beyond the scratch
            decide(epilogue=rt.Epilogue.SCALAR_IEEE, k=768 * 7)
        with self.assertRaises(rt.RoutingUnsupported):      # N beyond the array
            decide(epilogue=rt.Epilogue.SCALAR_IEEE,
                   n=fused.SCALAR_EPI_MAX_N + 64)

    def test_nothing_switches_mode_on_m_prefill_decode_or_margin(self):
        """No adaptive selection exists. Asserted on the source, not hoped for."""
        for mod in (rt, api, dr, torch_op, tm):
            src = inspect.getsource(mod)
            for banned in ("if m == 1", "if M == 1", "prefill", "margin",
                           "decode_step", "adaptive"):
                self.assertNotIn(banned, src,
                                 f"{mod.__name__} mentions {banned!r}")
        # and the mode really is a pure function of (layout, epilogue)
        self.assertEqual(set(rt.MODE_FOR_LAYOUT_EPILOGUE), {
            (Q8, rt.Epilogue.DEFAULT), (Q4, rt.Epilogue.DEFAULT),
            (Q4, rt.Epilogue.SCALAR_IEEE)})

    def test_the_experimental_flag_authorises_nothing_any_more(self):
        """It is kept for D4 asset reproducibility and grants nothing."""
        self.assertFalse(rt.experimental_exception_applies(
            layout_id=Q4, epilogue=rt.Epilogue.SCALAR_IEEE, status=PROMOTED,
            arch="v73", experimental_numerics=True))
        self.assertNotIn(rt.EXPERIMENTAL_EXCEPTION["status"],
                         rt.NUMERICS_FOR_MODE.values())
        with self.assertRaises(rt.RoutingUnsupported):
            rt.decide(rt.RouteConfig(execution="device", mode=rt.Mode.AUTO,
                                     epilogue=rt.Epilogue.SCALAR_IEEE,
                                     experimental_numerics=True),
                      act_dtype="uint8", k=768, n=768, layout_id=Q4,
                      numerics=ns.QF32_EPILOGUE_UNVALIDATED)


class TestModuleSurface(unittest.TestCase):
    def test_a_module_needs_only_the_epilogue_now(self):
        w = torch.zeros((768, 64), dtype=torch.int8)
        s = torch.ones((3, 64), dtype=torch.float32)
        m = tm.HexagonQuantizedLinear(w, s, None, layout_id=Q4,
                                      epilogue="scalar_ieee")
        self.assertEqual(m.epilogue, "scalar_ieee")
        self.assertFalse(m.experimental_numerics)
        self.assertEqual(torch_op._mode_for_layout(Q4, epilogue="scalar_ieee"),
                         M18)
        self.assertEqual(torch_op._mode_for_layout(Q4, epilogue="default"), M17)

    def test_the_default_module_is_untouched(self):
        w = torch.zeros((768, 64), dtype=torch.int8)
        s = torch.ones((3, 64), dtype=torch.float32)
        m = tm.HexagonQuantizedLinear(w, s, None, layout_id=Q4)
        self.assertEqual(m.epilogue, "default")
        self.assertFalse(m.experimental_numerics)


if __name__ == "__main__":
    unittest.main()
