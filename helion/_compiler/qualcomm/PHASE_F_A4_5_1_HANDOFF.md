# Phase F-A4.5.1 HANDOFF — production ResidentSession carries the observation contract

**Track:** Worker-A (compiler emitter / runtime).
**Kind:** production code + board-free tests; telemetry contract wiring only.
**Status:** delivered (code-only commit + this independent handoff).

## 0. What shipped (2026-07-25)

**Anchor commit:** `cfddde10` (parent `9534221b`, the docs-only F-A5.1 handoff).

F-A4.5.1 closes the F-B5.9 finding that the **production** `ResidentSession`
(`hexagon_runner.py`) never carried the F-A4.5 session-portable telemetry
observation contract — only the in-process FakeSession runner models did, so a
plain production session failed the frozen F-B5.8 gate and the two-arm soak
still needed a B-authored op-recording subclass (the F-B5.7 reproducibility
seam). This segment makes the production session carry the SAME contract.

## 1. Wiring (production `ResidentSession`)

* `ResidentSession(ObservableSessionMixin)` — mixes in the ONE named contract
  `resident_request_event_log_v1`; the hook `record_request_event` is the single
  method object defined on the mixin (shared, not a parallel re-implementation).
* `__init__` calls `self._init_observation()` right after `session_id` is set,
  creating the per-session `RequestEventLog`.
* `_request` calls `self.record_request_event(payload["op"])` at the TOP (same
  timepoint as the FakeSession), before the `_request_id` bump and the stdin
  write, so each request is recorded exactly once with its own `op` name.

**Invariants held:** host-side only — NO new runner op, NO control-protocol
field, NO ABI surface (the DSP never sees it). The wire payload is unchanged;
request order, return values, and exception propagation (`_invalidate` paths,
`BrokenPipeError`, `JSONDecodeError`, out-of-order/foreign-session) are all
byte-for-byte the same. The recorded op is the payload's existing `op` key.

## 2. Evidence-field derivation (`telemetry_evidence_bundle`)

Two fields that were hardcoded are now DERIVED from actual class capabilities:

* `implemented_by` — sorted names of the production `ResidentSession` plus the
  runtime session's own class (so it includes both the FakeSession and the
  production session, from real class facts).
* `same_hook_both_sessions` — TRUE only when BOTH the production session class
  and the runtime session carry the mixin's single shared
  `record_request_event` method object (method identity via
  `_carries_shared_hook`). If either side lost the shared hook this would be
  False, not a hardcoded True.
* `resident_session_class` (in `soak_entry`) stays the runtime `type(session)`
  name — already derived; when driving a plain production `ResidentSession` it
  reports `"ResidentSession"`.

Contract absence still RAISES `TelemetryObservationUnavailable`
(`_require_observation`) — never interpreted as zero activity.

## 3. Tests

`test/test_qualcomm_hexagon_f_a4_5_session_telemetry.py` (12 → 18 tests):

* **New** `TestProductionResidentSessionContract` (3): production
  `ResidentSession` exposes the named contract + `event_log`; its
  `record_request_event` IS the mixin's method object (identical to the
  FakeSession's); `_init_observation`/`record_request_event` wiring present.
* **New** `TestEvidenceBundleDerivation` (3): `same_hook_both_sessions` derived
  from method identity; `implemented_by` includes both `_MLPResidentRunnerModel`
  and `ResidentSession`; `resident_session_class` is the runtime type name.
* **Preserved:** shared-contract, event-log slice/illegal-span, plain-session
  soak, absence-raises, evidence-bundle window/ledger/absence/invariants, and
  the no-drift-vs-frozen-soak tests.

The production-session tests are structural (contract presence + method
identity + wiring) because constructing a live `ResidentSession` requires
adb/FastRPC to a device — beyond board-free scope. The full request-recording
integration is exercised through the shared mixin by the plain-session soak.

## 4. Test summary

* **F-A4.5 telemetry:** 18 passed (12 original + 6 new).
* **F-A4.3 driver + F-A4.4 two-arm soak:** 26 passed (zero drift).
* **Full qualcomm regression:** 1721 passed, 19 failed, 10 skipped.
  delta = **0 new failures**. 1721 = 1715 baseline + 6 new F-A4.5.1 tests. The
  19 failures are the pre-existing q8-partial stress audit/handoff +
  t1_transport validator baseline (identical to tip `9534221b`); none touch
  `hexagon_runner`, `resident_mlp_driver`, or the telemetry tests.

## 5. SHAs and evidence

**Code-only commit:** `cfddde10` (parent `9534221b`).

**Files modified:**
* `helion/_compiler/qualcomm/device/hexagon_runner.py` (+import, class base,
  `_init_observation()` in `__init__`, `record_request_event` in `_request`)
* `helion/_compiler/qualcomm/device/resident_mlp_driver.py`
  (`_carries_shared_hook` + `_observation_contract_evidence`; bundle uses them)
* `test/test_qualcomm_hexagon_f_a4_5_session_telemetry.py` (+6 tests)

**Standing constraints honored:** 不上板 / 不 push / 不改 B 文件 / linear append.

**Next:** F-A4.5.1 complete. Proceed to F-A5.1.1 (attention contract补齐:
re-anchor `8cb53c7e` → `72a8edb7`; carry + test `kv_slab_descriptor`,
`head_layout`, `attention_range`, `mode_operator_map`; `transfer_ledger`
deferred to F-A5.2), linear from `cfddde10`. Then continue HOLD; do NOT start
F-A5.2 native attention/KV until F-B5.10 PORTABLE_TELEMETRY_PASS + F-B6.2
SEGMENT_PASS both hold and the Tech Lead releases. Phase F NOT concluded.
