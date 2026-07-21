"""Guards on the S3-B generation judge. Host only, no board, no model download.

S3-A's lesson was that a judge can be wrong in a way the board cannot reveal, so
the contract is asserted here rather than described in a comment. S3-B adds two
failure modes of its own, and both already happened in development:

* the KV anchor first detected a swapped context only by noticing the top-1 came
  out different. A forged prefix that happens to predict the same token slipped
  through the negative control, which is exactly the false green this project
  keeps catching. The anchor now compares a recorded context hash, structurally;
* a divergence has a *margin* attached to it, and a margin is a very tempting
  thing to turn into a threshold. It is diagnostic only. These tests fail if a
  near-tie is ever allowed to convert a divergence into a pass.
"""

from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


class _Layer:
    def __init__(self, k, v):
        self.keys, self.values = k, v


class _Cache:
    def __init__(self, layers, length):
        self.layers, self._n = layers, length

    def get_seq_length(self):
        return self._n


def _load():
    import qualcomm_s3b_host as s3b
    return s3b


class TestGatesAreImportedNotCopied(unittest.TestCase):
    """A copied constant is how a gate drifts while both files look deliberate."""

    def setUp(self):
        try:
            self.s3b = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")

    def test_numeric_gates_are_the_same_objects_as_s3a(self):
        import qualcomm_s3a_board as s3a
        self.assertEqual(self.s3b.GATE_REL_RMS, s3a.GATE_REL_RMS)
        self.assertEqual(self.s3b.GATE_CORR, s3a.GATE_CORR)
        self.assertEqual(self.s3b.GATE_MAX_ABS_RTOL, s3a.GATE_MAX_ABS_RTOL)
        self.assertEqual(self.s3b.GATE_MAX_ABS_ATOL, s3a.GATE_MAX_ABS_ATOL)

    def test_the_source_does_not_redefine_them(self):
        src = Path(self.s3b.__file__).read_text()
        for name in ("GATE_REL_RMS", "GATE_CORR", "GATE_MAX_ABS_RTOL",
                     "GATE_MAX_ABS_ATOL"):
            self.assertNotIn(f"\n{name} =", src,
                             f"{name} must be imported from S3-A, not restated")

    def test_the_s3a_gates_still_hold_their_original_values(self):
        self.assertEqual(self.s3b.GATE_REL_RMS, 2e-2)
        self.assertEqual(self.s3b.GATE_CORR, 0.995)
        self.assertEqual(self.s3b.GATE_MAX_ABS_RTOL, 5e-2)
        self.assertEqual(self.s3b.GATE_MAX_ABS_ATOL, 1e-4)

    def test_the_pre_registered_generation_lengths_do_not_drift(self):
        self.assertEqual(self.s3b.GATE_FIRST_N, 16)
        self.assertEqual(self.s3b.TARGET_N, 24)


class TestOneLoopForEveryReference(unittest.TestCase):
    def setUp(self):
        try:
            self.s3b = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")

    def test_the_loop_cannot_be_handed_a_cache(self):
        """No ``past_key_values`` parameter: a cache cannot cross prompts."""
        params = list(inspect.signature(self.s3b.greedy_generate).parameters)
        for banned in ("past_key_values", "past", "cache"):
            self.assertNotIn(banned, params)
        self.assertIn("past = None", inspect.getsource(self.s3b.greedy_generate))

    def test_the_loop_checks_the_cache_every_step(self):
        src = inspect.getsource(self.s3b.greedy_generate)
        self.assertIn("_check_cache", src)
        self.assertIn("expect_len=p_len + i", src)

    def test_cache_structure_check_rejects_a_wrong_length(self):
        import torch
        lay = [_Layer(torch.zeros(1, 12, 5, 64), torch.zeros(1, 12, 5, 64))
               for _ in range(12)]
        self.s3b._check_cache(_Cache(lay, 5), expect_len=5, where="t")
        with self.assertRaises(self.s3b.KvAnchorError):
            self.s3b._check_cache(_Cache(lay, 6), expect_len=6, where="t")

    def test_cache_structure_check_rejects_a_wrong_layer_count(self):
        import torch
        lay = [_Layer(torch.zeros(1, 12, 5, 64), torch.zeros(1, 12, 5, 64))
               for _ in range(11)]
        with self.assertRaises(self.s3b.KvAnchorError):
            self.s3b._check_cache(_Cache(lay, 5), expect_len=5, where="t")

    def test_greedy_is_argmax_with_no_sampling_knob(self):
        src = inspect.getsource(self.s3b.greedy_generate)
        for banned in ("do_sample", "temperature", "top_p", "top_k=",
                       "multinomial", "model.generate"):
            self.assertNotIn(banned, src)


class TestJ2Contract(unittest.TestCase):
    """J2a/J2b/J2c are gates; J2d is a diagnostic, and the split is enforced."""

    def setUp(self):
        try:
            self.s3b = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")

    def test_every_clause_is_present_and_says_where_it_is_gated(self):
        c = self.s3b.J2_CONTRACT
        self.assertEqual(sorted(c),
                         ["J2a", "J2b-diagnostic", "J2b-shadow",
                          "J2b-trajectory", "J2c", "J2d"])
        self.assertIn("B0", c["J2a"]["gated_in"])
        self.assertEqual(c["J2b-trajectory"]["gated_in"], "B1")
        self.assertEqual(c["J2b-shadow"]["gated_in"], "B1")
        self.assertEqual(c["J2c"]["gated_in"], "B1")
        for reported in ("J2d", "J2b-diagnostic"):
            self.assertIn("never", c[reported]["gated_in"])

    def test_the_trajectory_and_shadow_clauses_cannot_collapse_into_one(self):
        c = self.s3b.J2_CONTRACT
        self.assertIn("OWN KV cache", c["J2b-trajectory"]["what"])
        self.assertIn("no host state injected", c["J2b-trajectory"]["what"])
        self.assertIn("cache discarded", c["J2b-shadow"]["what"])
        self.assertIn("48/48", c["J2b-shadow"]["what"])

    def test_the_m1_whole_model_number_is_declared_unusable_as_a_gate(self):
        what = self.s3b.J2_CONTRACT["J2b-diagnostic"]["what"]
        self.assertIn("never compared to a threshold", what)
        self.assertIn("deterministic", what,
                      "input-sensitive boundary crossing is not randomness")

    def test_j2c_forbids_judging_the_envelope_on_diverged_streams(self):
        what = self.s3b.J2_CONTRACT["J2c"]["what"]
        self.assertIn("common-input shadow", what)
        self.assertIn("never", what)
        self.assertIn("bit-identical", what)

    def test_j2d_is_never_gated_in_the_run(self):
        src = inspect.getsource(self.s3b.main)
        self.assertIn("kv_anchors_J2d_reported_not_gated", src)
        self.assertNotIn('check(LC, f"[{tag} {k} {who}] cache==recompute', src)
        self.assertIn("J2d report", src)

    def test_j2a_structure_is_a_hard_check_and_can_fail(self):
        import torch
        s3b = self.s3b
        good = s3b.GenResult(
            prompt_key="t", input_ids=torch.tensor([[1, 2, 3]]),
            steps=[s3b.Step(index=i, token_id=10 + i, top1=10 + i, top2=0,
                            margin=1.0, kv_len=3 + i,
                            ctx_sha=s3b.context_sha([1, 2, 3]
                                                    + [10 + j for j in range(i)]))
                   for i in range(4)])
        self.assertTrue(s3b.j2a_structure(good, 4)["passes"])

        broken_len = s3b.GenResult(
            prompt_key="t", input_ids=good.input_ids,
            steps=[s3b.Step(**{**vars(s), "kv_len": 99}) if s.index == 2 else s
                   for s in good.steps])
        v = s3b.j2a_structure(broken_len, 4)
        self.assertFalse(v["passes"])
        self.assertFalse(v["kv_len_plus_one"])

        broken_chain = s3b.GenResult(
            prompt_key="t", input_ids=good.input_ids,
            steps=[s3b.Step(**{**vars(s), "ctx_sha": "deadbeef"})
                   if s.index == 3 else s for s in good.steps])
        v = s3b.j2a_structure(broken_chain, 4)
        self.assertFalse(v["passes"])
        self.assertFalse(v["context_sha_chain"])


class TestKvAnchorIsStructural(unittest.TestCase):
    def setUp(self):
        try:
            self.s3b = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")

    def test_the_anchor_compares_a_recorded_context_hash(self):
        src = inspect.getsource(self.s3b.kv_recompute_anchor)
        self.assertIn("ctx_sha", src)
        self.assertIn("is not the context that was decoded", src)
        # and it does so BEFORE it looks at any number
        self.assertLess(src.index("ctx_sha"), src.index("rel_rms"))

    def test_a_step_records_the_context_that_produced_it(self):
        self.assertIn("ctx_sha", self.s3b.Step.__dataclass_fields__)

    def test_top1_identity_is_still_required_to_pass(self):
        """Recorded instead of raised, but never dropped from the verdict."""
        src = inspect.getsource(self.s3b.kv_recompute_anchor)
        self.assertIn("top1_match", src)
        self.assertIn("bool(top1_match and", src,
                      "top-1 identity must remain a conjunct of `passes`")


class TestNoRelaxationOfTokenIdentity(unittest.TestCase):
    def setUp(self):
        try:
            self.s3b = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")
        self.src = Path(self.s3b.__file__).read_text()

    def test_the_gate_is_exact_sequence_equality(self):
        self.assertIn("verdict = div16 is None", self.src)

    def test_the_margin_never_appears_in_a_verdict(self):
        """A near-tie is diagnostic. It must not sit in a boolean."""
        for line in self.src.splitlines():
            if "margin" not in line:
                continue
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith("*"):
                continue
            for op in (" > ", " < ", " >= ", " <= "):
                self.assertNotIn(
                    op, line,
                    f"a margin comparison would turn a divergence into a pass: "
                    f"{stripped}")

    def test_no_partial_credit_vocabulary(self):
        for banned in ("top5", "top_5", "in top", "allow_diverge",
                       "tolerate", "close_enough", "near_tie_ok"):
            self.assertNotIn(banned, self.src)

    def test_first_divergence_is_exact(self):
        fd = self.s3b.first_divergence
        self.assertIsNone(fd([1, 2, 3], [1, 2, 3]))
        self.assertEqual(fd([1, 2, 3], [1, 9, 3]), 1)
        self.assertEqual(fd([1, 2], [1, 2, 3]), 2)
        self.assertEqual(fd([5], [6]), 0)


class TestBothActivationModesAreMeasured(unittest.TestCase):
    """The primary is not chosen after seeing which one passed."""

    def setUp(self):
        try:
            self.s3b = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")

    def test_both_mapping_types_are_run(self):
        self.assertEqual(sorted(a for _, a in self.s3b.ACT_MODES),
                         ["asymmetric", "symmetric"])
        self.assertEqual(len(self.s3b.ACT_MODES), 2)

    def test_the_primary_matches_torchaos_own_activation_semantics(self):
        """Read from the reference's configuration, not from a preference.

        The primary exists to make J1 a test of the backend. If the gated model
        quantizes activations one way and the reference quantizes them another,
        J1 measures the difference between two quantization schemes instead --
        which is what the first S3-B host run actually measured. So the rule is
        tied to torchao's declared ``act_mapping_type`` and cannot be set by
        hand: change one and this fails.
        """
        import re

        from torchao.quantization import Int8DynamicActivationIntxWeightConfig
        from torchao.quantization.quant_primitives import MappingType

        src = inspect.getsource(self.s3b.torchao_cpu_model)
        m = re.search(r"act_mapping_type=MappingType\.(\w+)", src)
        self.assertIsNotNone(
            m, "the reference must state its activation mapping type")
        declared = getattr(MappingType, m.group(1))
        self.assertIn("act_mapping_type",
                      inspect.signature(
                          Int8DynamicActivationIntxWeightConfig).parameters,
                      "the kwarg must be real torchao configuration, not prose")
        self.assertEqual(self.s3b.PRIMARY_ACT_SYMMETRIC,
                         declared == MappingType.SYMMETRIC,
                         "the gated activation mapping type must be the one "
                         "the torchao reference actually uses")

    def test_the_primary_is_not_s3a_default_and_says_why(self):
        """The move away from S3-A's default is recorded, not silent."""
        from helion._compiler.qualcomm import torch_module as tm
        s3a_default = inspect.signature(
            tm.HexagonQuantizedLinear.__init__).parameters["symmetric"].default
        self.assertTrue(s3a_default, "S3-A ran the symmetric activation")
        self.assertNotEqual(self.s3b.PRIMARY_ACT_SYMMETRIC, s3a_default)
        src = Path(self.s3b.__file__).read_text()
        self.assertIn("no kernel change", src)
        self.assertIn("S3-A's symmetric results remain valid BACKEND "
                      "verification", src)

    def test_t24_is_recorded_as_not_attained(self):
        self.assertFalse(self.s3b.T24_ATTAINED)
        src = Path(self.s3b.__file__).read_text()
        self.assertIn("Nothing beyond token 16 is claimed", src)
        self.assertIn("ZERO margin", src)

    def test_nothing_is_gated_on_the_diagnostic_horizon(self):
        src = inspect.getsource(self.s3b.main)
        self.assertIn("div16 is None", src)
        self.assertNotIn("verdict = div_full is None", src)

    def test_only_the_primary_is_gated(self):
        src = inspect.getsource(self.s3b.main)
        self.assertIn("if primary:", src)
        self.assertIn('"gated": False', src)


class TestNegativeControlsNameTheirException(unittest.TestCase):
    def setUp(self):
        try:
            self.s3b = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")
        self.src = inspect.getsource(self.s3b.main)

    def test_controls_catch_declared_types_only(self):
        self.assertIn("except KvAnchorError", self.src)
        self.assertIn("except RouteAuditError", self.src)
        self.assertNotIn("except Exception", self.src)
        self.assertNotIn("except:", self.src)

    def test_every_control_has_a_falsifiable_premise(self):
        for premise in ("premise: the control model reproduces the graded run",
                        "NC1 premise: the run still routed all 48",
                        "NC4 premise: restoring it makes the audit pass again"):
            self.assertIn(premise, self.src)

    def test_the_declared_error_types_are_distinct_and_assertion_shaped(self):
        for cls in (self.s3b.KvAnchorError, self.s3b.RouteAuditError,
                    self.s3b.AssetDriftError):
            self.assertTrue(issubclass(cls, AssertionError))
        self.assertIsNot(self.s3b.KvAnchorError, self.s3b.RouteAuditError)


class TestB0StaysOffTheBoard(unittest.TestCase):
    def setUp(self):
        try:
            self.s3b = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")
        self.src = Path(self.s3b.__file__).read_text()

    def test_no_device_execution_anywhere(self):
        """Checked on the code, not on the prose that says so."""
        import ast
        tree = ast.parse(self.src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                continue                      # docstrings may discuss the board
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [a.name for a in node.names]
                for banned in ("device_runner", "hexagon_device",
                               "hexagon_runner", "subprocess"):
                    self.assertNotIn(banned, mod + " " + " ".join(names))
        code_lines = [ln for ln in self.src.splitlines()
                      if not ln.lstrip().startswith(("#", "*"))]
        body = "\n".join(code_lines)
        self.assertNotIn('execution="device"', body)
        self.assertNotIn("HexagonDeviceRunner", body)
        self.assertNotIn('path="fast"', body)

    def test_the_run_proves_no_runner_was_built(self):
        self.assertIn("no device runner was ever constructed", self.src)
        self.assertIn("torch_op.runner_count() == 0", self.src)


class TestAssetsArePinned(unittest.TestCase):
    def setUp(self):
        try:
            self.s3b = _load()
        except ImportError as e:                      # pragma: no cover
            self.skipTest(f"driver not importable: {e}")

    def test_the_asset_file_exists_and_pins_the_inputs(self):
        import json
        self.assertTrue(self.s3b.ASSETS.exists(),
                        "the committed asset file is what stops a run from "
                        "choosing its own prompts")
        a = json.loads(self.s3b.ASSETS.read_text())
        self.assertEqual(a["model_id"], "openai-community/gpt2")
        self.assertEqual(a["gate_first_n"], self.s3b.GATE_FIRST_N)
        self.assertEqual(a["target_n"], self.s3b.TARGET_N)
        self.assertEqual(len(a["model_fingerprint_sha256"]), 64)
        self.assertEqual(len(a["tokenizer_fingerprint_sha256"]), 64)
        for k, v in a["prompts"].items():
            self.assertTrue(v["text"] and v["token_ids"], k)

    def test_the_prompts_are_s3a_prompts(self):
        import json
        import qualcomm_s3a_board as s3a
        a = json.loads(self.s3b.ASSETS.read_text())
        self.assertEqual({k: v["text"] for k, v in a["prompts"].items()},
                         dict(s3a.PROMPTS))

    def test_a_drifted_asset_file_is_refused(self):
        self.assertIn("raise AssetDriftError",
                      inspect.getsource(self.s3b.check_assets))


if __name__ == "__main__":
    unittest.main()
