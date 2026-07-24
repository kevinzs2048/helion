"""Phase F-A4.5: session-portable telemetry for the 7-kernel MLP two-arm soak.

F-A4.4 delivered the real two-arm perf schedule over one sealed pool, but its
window instrumentation read churn via ``session.ops.count(op)`` -- and ``.ops``
is a plain ``list[str]`` only the in-process FakeSession runner models provide.
The real ``ResidentSession`` has no ``.ops``, so the soak entry was not
board-runnable against a plain session (B had to add a one-off op-recording
subclass -- the F-B5.7 reproducibility seam).

F-A4.5 makes the soak entry session-portable by giving BOTH the real
``ResidentSession`` and the FakeSession the SAME named observation contract
(``ObservableSessionMixin`` + ``RequestEventLog``, host-side only). Counts come
from ACTUAL request events, split into in-window vs out-of-window by event
index; when the contract is absent the soak REFUSES explicitly instead of
fabricating zero counts. No runner op / protocol field / ABI is added, and the
7-kernel compute, pool, golden, schedule, and perf ruler are all unchanged.

These tests single-source the F-B5.8 telemetry-gate predicates (frozen at
``83750cb9`` in ``phase_f_b58_telemetry_gate``, on B's branch -- read-only, not
copied into this tree) as local constants citing that authority. They FAIL
until ``run_mlp_two_arm_soak`` reads counts from the shared observation contract
and emits an F-B5.8 telemetry evidence bundle (TDD RED).
"""

from __future__ import annotations

import unittest
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).parent))

from helion._compiler.qualcomm.device.hexagon_session_observe import (
    ObservableSessionMixin,
    OBSERVATION_CONTRACT_NAME,
    OBSERVATION_HOOK_NAME,
    RequestEventLog,
)
from helion._compiler.qualcomm.device.resident_mlp_driver import (
    run_mlp_two_arm_soak,
    telemetry_evidence_bundle,
    TelemetryObservationUnavailable,
)

from test_qualcomm_hexagon_f_a4_3_driver import (
    _MLPResidentRunnerModel,
    _load_fixture,
    _GOLDEN,
    _INVOKE_ORDER,
)

# --- FROZEN F-B5.8 predicates, single-sourced from 83750cb9 (read-only; B's
# branch, not in this tree) -- encoded as local constants citing that authority.
_SOAK_CHAINS = 28
_INVOKE_TOTAL = 7 * _SOAK_CHAINS  # 196
_WINDOW_CHURN_OPS = ("buffer_alloc", "buffer_release", "buffer_mmap",
                     "buffer_munmap", "pool_miss")
_FORBIDDEN_MODE = 518


def _soak(n_arms: int = _SOAK_CHAINS) -> dict:
    return run_mlp_two_arm_soak(_MLPResidentRunnerModel(), _load_fixture(),
                                n_arms=n_arms)


class _PlainResidentLikeSession(ObservableSessionMixin):
    """A session with the shared observation contract but NO ``.ops`` attribute
    -- the shape a plain production ``ResidentSession`` presents. It proves the
    soak reads counts from the shared event log, not from ``.ops``. The faithful
    transport is delegated to an inner model by composition, so the F-A4.3
    runner model is not modified; the inner model's own ``.ops`` is never read
    by the soak (the soak only ever sees this outer session).
    """

    def __init__(self) -> None:
        self._init_observation()
        self._inner = _MLPResidentRunnerModel()
        self.is_board = self._inner.is_board
        self.ready = self._inner.ready

    def _request(self, payload: dict, timeout: float | None = None) -> dict:
        self.record_request_event(payload["op"])
        return self._inner._request(payload, timeout)


class TestSharedObservationContract(unittest.TestCase):
    def test_one_named_contract_on_both_session_shapes(self) -> None:
        # The SAME named contract + the SAME hook object on both the FakeSession
        # (in-process model + mixin) and a plain resident-like session.
        self.assertEqual(OBSERVATION_CONTRACT_NAME, "resident_request_event_log_v1")
        s = _PlainResidentLikeSession()
        self.assertEqual(s.OBSERVATION_CONTRACT, OBSERVATION_CONTRACT_NAME)
        self.assertTrue(hasattr(s, OBSERVATION_HOOK_NAME))
        # Same hook object -- one contract, not two parallel ones.
        self.assertIs(
            ObservableSessionMixin.record_request_event,
            type(s).record_request_event)

    def test_counts_come_from_request_events_not_ops_attr(self) -> None:
        s = _PlainResidentLikeSession()
        self.assertFalse(hasattr(s, "ops"))
        run_mlp_two_arm_soak(s, _load_fixture(), n_arms=_SOAK_CHAINS)
        # Every recorded event is a real request op; replay reconstructs totals.
        log = s.event_log
        self.assertEqual(log.count("invoke_resident"), _INVOKE_TOTAL)
        self.assertGreater(log.count("buffer_copy_h2d"), 0)


class TestEventLog(unittest.TestCase):
    def test_window_slice_count_is_a_real_event_slice(self) -> None:
        log = RequestEventLog()
        for op in ("buffer_alloc", "invoke_resident", "invoke_resident"):
            log.record(op)
        arm = log.mark()
        log.record("invoke_resident")
        disarm = log.mark()
        self.assertEqual(log.count("invoke_resident", arm, disarm), 1)
        self.assertEqual(log.count("invoke_resident"), 3)

    def test_illegal_span_raises_not_zero(self) -> None:
        log = RequestEventLog()
        log.record("invoke_resident")
        with self.assertRaises(ValueError):
            log.count("invoke_resident", 0, 5)
        with self.assertRaises(ValueError):
            log.count("invoke_resident", 2, 1)


class TestSoakDrivesPlainSession(unittest.TestCase):
    def test_soak_runs_on_plain_resident_like_session(self) -> None:
        s = _PlainResidentLikeSession()
        ev = run_mlp_two_arm_soak(s, _load_fixture(), n_arms=_SOAK_CHAINS)
        self.assertIs(ev["all_bitexact"], True)
        self.assertEqual(ev["distinct_out_shas"], {_GOLDEN["residual_out"]})

    def test_soak_refuses_session_without_observation_contract(self) -> None:
        # A bare object with a `_request` but NO observation contract must be
        # refused loudly -- never silently treated as zero activity.
        inner = _MLPResidentRunnerModel()

        class _NoContract:
            is_board = False
            ready = inner.ready

            def _request(self, payload, timeout=None):
                return inner._request(payload, timeout)

        with self.assertRaises(TelemetryObservationUnavailable):
            run_mlp_two_arm_soak(_NoContract(), _load_fixture(), n_arms=2)


class TestTelemetryEvidenceBundle(unittest.TestCase):
    def test_bundle_split_window_wellformed_and_in_range(self) -> None:
        s = _PlainResidentLikeSession()
        soak = run_mlp_two_arm_soak(s, _load_fixture(), n_arms=_SOAK_CHAINS)
        ev = telemetry_evidence_bundle(s, soak)
        w = ev["window"]
        self.assertLessEqual(0, w["arm_event_index"])
        self.assertLessEqual(w["arm_event_index"], w["disarm_event_index"])
        self.assertLessEqual(w["disarm_event_index"], w["total_events"])
        self.assertEqual(w["in_window_event_count"],
                         w["disarm_event_index"] - w["arm_event_index"])
        for op, c in ev["op_counts"].items():
            self.assertTrue(0 <= c["in_window"] <= c["total"])
            self.assertEqual(c["out_window"], c["total"] - c["in_window"])

    def test_bundle_ledger_still_closes(self) -> None:
        s = _PlainResidentLikeSession()
        soak = run_mlp_two_arm_soak(s, _load_fixture(), n_arms=_SOAK_CHAINS)
        ev = telemetry_evidence_bundle(s, soak)
        counts = ev["op_counts"]
        for op in _WINDOW_CHURN_OPS:
            self.assertEqual(counts.get(op, {}).get("in_window", 0), 0,
                             f"window churn {op} must be zero in-window")
        inv = counts["invoke_resident"]
        self.assertEqual(inv["total"], _INVOKE_TOTAL)
        self.assertEqual(inv["in_window"], _INVOKE_TOTAL)
        self.assertEqual(inv["out_window"], 0)
        self.assertEqual(ev["distinct_out_shas"], [_GOLDEN["residual_out"]])

    def test_bundle_absence_behavior_is_raise(self) -> None:
        s = _PlainResidentLikeSession()
        soak = run_mlp_two_arm_soak(s, _load_fixture(), n_arms=2)
        ev = telemetry_evidence_bundle(s, soak)
        ab = ev["absence_behavior"]
        self.assertEqual(ab["on_missing_observation"], "raise")
        self.assertIs(ab["fabricates_zero_on_absent"], False)
        self.assertIs(ab["refusal_is_explicit"], True)

    def test_bundle_no_protocol_abi_or_compute_change(self) -> None:
        s = _PlainResidentLikeSession()
        soak = run_mlp_two_arm_soak(s, _load_fixture(), n_arms=_SOAK_CHAINS)
        ev = telemetry_evidence_bundle(s, soak)
        inv = ev["invariants"]
        self.assertEqual(list(inv["invoke_order"]), list(_INVOKE_ORDER))
        self.assertNotIn(_FORBIDDEN_MODE, inv["invoke_order"])
        self.assertIs(inv["observation_hook_is_runner_op"], False)
        self.assertEqual(inv["new_runner_ops"], [])
        for flag in ("compute_unchanged", "pool_unchanged", "golden_unchanged",
                     "schedule_unchanged", "perf_ruler_unchanged"):
            self.assertIs(inv[flag], True)

    def test_bundle_plain_resident_session_no_subclass(self) -> None:
        s = _PlainResidentLikeSession()
        soak = run_mlp_two_arm_soak(s, _load_fixture(), n_arms=2)
        ev = telemetry_evidence_bundle(s, soak)
        se = ev["soak_entry"]
        self.assertIs(se["drives_plain_resident_session"], True)
        self.assertIs(se["requires_bside_session_subclass"], False)


class TestProductionResidentSessionContract(unittest.TestCase):
    """Production ResidentSession (hexagon_runner.py) must carry the SAME
    observation contract as FakeSession -- not a parallel one, the identical hook.
    """

    def test_production_resident_session_has_observation_contract(self) -> None:
        from helion._compiler.qualcomm.device.hexagon_runner import ResidentSession
        # The REAL production session class must expose the named contract.
        self.assertEqual(
            getattr(ResidentSession, "OBSERVATION_CONTRACT", None),
            OBSERVATION_CONTRACT_NAME)
        self.assertTrue(hasattr(ResidentSession, OBSERVATION_HOOK_NAME))
        self.assertTrue(hasattr(ResidentSession, "event_log"))

    def test_production_and_fake_share_identical_hook(self) -> None:
        from helion._compiler.qualcomm.device.hexagon_runner import ResidentSession
        # The hook must be the SAME method object (method identity), not two
        # separate implementations -- one contract, defined once on the mixin.
        self.assertIs(
            ObservableSessionMixin.record_request_event,
            ResidentSession.record_request_event)
        self.assertIs(
            ObservableSessionMixin.record_request_event,
            _MLPResidentRunnerModel.record_request_event)

    def test_production_records_one_event_per_request(self) -> None:
        # A real ResidentSession instance, if it could be constructed and driven,
        # would record exactly one event per _request call. This test uses the
        # class's presence of _init_observation + record_request_event to confirm
        # the wiring is in place (the full integration test awaits real board).
        from helion._compiler.qualcomm.device.hexagon_runner import ResidentSession
        # Structural contract: _init_observation callable + record_request_event
        # callable means the wiring is present. (The runner test would exercise
        # real calls, but requires adb/device -- beyond board-free scope.)
        self.assertTrue(callable(getattr(ResidentSession, "_init_observation", None)))
        self.assertTrue(callable(getattr(ResidentSession, "record_request_event", None)))


class TestEvidenceBundleDerivation(unittest.TestCase):
    """Evidence fields must derive from actual class capabilities + method
    identity, not hardcoded assumptions -- so the bundle reports what's real.
    """

    def test_same_hook_both_sessions_derived_from_method_identity(self) -> None:
        from helion._compiler.qualcomm.device.hexagon_runner import ResidentSession
        s = _PlainResidentLikeSession()
        soak = run_mlp_two_arm_soak(s, _load_fixture(), n_arms=2)
        ev = telemetry_evidence_bundle(s, soak)
        # same_hook_both_sessions must be TRUE when ResidentSession +
        # FakeSession both carry the identical method object from the mixin.
        self.assertIs(ev["observation_contract"]["same_hook_both_sessions"], True)
        # Verify it's derived: the hook on ResidentSession IS the mixin's hook.
        self.assertIs(
            ObservableSessionMixin.record_request_event,
            ResidentSession.record_request_event)

    def test_implemented_by_includes_both_session_classes(self) -> None:
        # Drive the real FakeSession model; the implementer list is derived from
        # the two CANONICAL role classes (FakeSession + ResidentSession) by mixin
        # + hook identity -- NOT from the running instance's private type. This
        # is the F-A4.5.2 fix for B's F-B5.10 finding: the frozen F-B5.8 gate
        # requires the literal role names "FakeSession" and "ResidentSession",
        # and forbids smuggling in a runtime type like "_MLPResidentRunnerModel".
        s = _MLPResidentRunnerModel()
        soak = run_mlp_two_arm_soak(s, _load_fixture(), n_arms=2)
        ev = telemetry_evidence_bundle(s, soak)
        impl = ev["observation_contract"]["implemented_by"]
        self.assertIn("FakeSession", impl)
        self.assertIn("ResidentSession", impl)
        # the running instance's private class name is NOT in the canonical set.
        self.assertNotIn("_MLPResidentRunnerModel", impl)

    def test_resident_session_class_is_canonical_current_is_runtime(self) -> None:
        # F-A4.5.2: resident_session_class is the CANONICAL production class
        # ("ResidentSession"), while a new current_session_class carries the
        # runtime instance -- distinct semantics so a FakeSession run cannot be
        # confused for the canonical class (the frozen gate pins the former).
        s = _PlainResidentLikeSession()
        soak = run_mlp_two_arm_soak(s, _load_fixture(), n_arms=2)
        ev = telemetry_evidence_bundle(s, soak)
        se = ev["soak_entry"]
        self.assertEqual(se["resident_session_class"], "ResidentSession")
        self.assertEqual(se["current_session_class"], type(s).__name__)


class TestNoDriftVsFrozenSoak(unittest.TestCase):
    def test_fakesession_ops_path_still_matches_golden(self) -> None:
        # The legacy in-process FakeSession (WITH .ops) still produces the same
        # frozen golden and clean window -- zero drift for the F-A4.4 test.
        ev = _soak()
        self.assertIs(ev["all_bitexact"], True)
        self.assertEqual(ev["distinct_out_shas"], {_GOLDEN["residual_out"]})
        for op in ("buffer_alloc", "release", "mmap", "munmap", "pool_miss"):
            self.assertEqual(ev["window"][op], 0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
