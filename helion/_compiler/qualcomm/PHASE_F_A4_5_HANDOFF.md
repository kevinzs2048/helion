# Phase F-A4.5 HANDOFF — session-portable telemetry

**Track:** Worker-A (compiler emitter / runtime).  
**Kind:** production code + board-free tests; closes the F-B5.7 `.ops` seam.  
**Status:** DELIVERED (code-only commit + this independent HANDOFF).

## 0. What shipped (2026-07-25)

**Anchor commit:** `c1bf2877` (parent `1a89881a` docs-only F-A5a survey).

F-A4.5 makes the 7-kernel MLP soak entry **session-portable** by replacing the
FakeSession-only `.ops` list attribute with ONE named, host-side observation
contract (`ObservableSessionMixin` + `RequestEventLog`) shared by BOTH the
in-process faithful runner models (FakeSession) and a plain production
`ResidentSession`. The soak now reads window op-counts from ACTUAL request
events (event-index slice `[arm, disarm)`) and refuses a session without the
contract (`TelemetryObservationUnavailable`) rather than fabricating zero
activity. No new runner op, protocol field, or ABI; the 7-kernel compute, pool,
golden, schedule, and perf ruler are all unchanged — honoring every F-B5.8
invariant. Board-free, not pushed.

### Files added

* **helion/_compiler/qualcomm/device/hexagon_session_observe.py** (100 lines, production)  
  The shared observation contract: `OBSERVATION_CONTRACT_NAME =
  "resident_request_event_log_v1"`, `OBSERVATION_HOOK_NAME =
  "record_request_event"`, `RequestEventLog` (ordered event log with
  `.record(op)`, `.total()`, `.mark()`, `.count(op, start, end)`,
  `.distinct_ops()`), and `ObservableSessionMixin` (the mixin both sessions
  inherit; provides `OBSERVATION_CONTRACT`, `_init_observation()`,
  `record_request_event(op)`, and `.event_log` property).

* **test/test_qualcomm_hexagon_f_a4_5_session_telemetry.py** (226 lines, 12 tests)  
  TDD RED → GREEN suite covering: shared contract name / hook on both session
  shapes; counts from request events (not `.ops`); event-log window slicing;
  illegal-span refusal; soak drives a plain ResidentSession without `.ops`;
  soak refuses sessions without the contract; telemetry bundle split
  (in-window / out-of-window / wellformed); ledger still closes (28-arm
  window: 0 churn ops in-window, 196 invokes all in-window, acquire==recycle,
  live_after_close=0, one distinct sha == golden); absence behavior is
  `raise`; no protocol / ABI / compute / pool / golden / schedule / perf
  change; soak drives plain ResidentSession (no B subclass); zero drift on
  frozen F-A4.4 golden + window.

### Files modified

* **helion/_compiler/qualcomm/device/resident_mlp_driver.py** (+91 lines)  
  Added imports (`OBSERVATION_CONTRACT_NAME`, `OBSERVATION_HOOK_NAME`),
  `TelemetryObservationUnavailable` exception, `_require_observation(session)`
  (checks named contract + hook + event_log, raises on absence),
  `_event_count(session, op, start, end)` (replaces legacy `_sess_count`),
  and `telemetry_evidence_bundle(session, soak)` (assembles the F-B5.8 report:
  observation_contract, event_derivation, window, op_counts
  (total/in_window/out_window), absence_behavior, soak_entry, invariants,
  pool_ledger, distinct_out_shas, lifecycle_evidence). `run_mlp_two_arm_soak`
  calls `_require_observation(session)` at entry, arms/disarms the window via
  `session.event_log.mark()`, and computes window op-counts via `_event_count`
  over the `[arm_index, disarm_index)` slice. The soak return dict carries
  `_telemetry_arm_index` / `_telemetry_disarm_index` so the bundle can split
  counts. Removed legacy `_sess_count` (the `.ops.count(op)` reach-in).

* **test/test_qualcomm_hexagon_f_a4_3_driver.py** (+6 lines)  
  `_MLPResidentRunnerModel` now mixes in `ObservableSessionMixin`: calls
  `_init_observation()` in `__init__`, `record_request_event(op)` in
  `_request` before appending to `.ops`. The legacy `.ops` list is retained
  (additive change) so the F-A4.4 `TestFailLoudOnMiss` test that directly
  reads `session.ops.count("buffer_alloc")` is unaffected. Docstring updated.

### Test summary

* **F-A4.5 suite:** 12 tests, 12 passed, 0 failed (new GREEN).
* **F-A4.3 driver:** 13 tests, 13 passed, 0 failed (zero drift).
* **F-A4.4 two-arm soak:** 13 tests, 13 passed, 0 failed (zero drift).
* **Full qualcomm F-A regression:** 1677 passed, 19 failed, 10 skipped.  
  Delta = **0 new failures**. The 19 failures are pre-existing
  q4/q8-partial/epilogue build-identity/manifest/disasm audits and t1_transport
  validator (verified on clean tip `1a89881a` stash), none related to
  `resident_mlp_driver`, `hexagon_session_observe`, or F-A4.x driver/soak.

## 1. The F-B5.7 `.ops` seam and the F-A4.5 fix

### Root cause

F-A4.4 delivered the real 7-kernel two-arm soak over a sealed 10-role pool
(commit `cdcbd3f7`) and its window instrumentation read churn via
`session.ops.count(op)` — where `.ops` was a plain `list[str]` only the
in-process FakeSession faithful runner models provided. The real
`ResidentSession` had no `.ops`, so the soak entry was not board-runnable
against a plain session; Worker-B had to add a one-off op-recording subclass
(the F-B5.7 reproducibility seam noted in the final PROMOTE commit `f36c18e8`
harness finding).

### The F-A4.5 solution

ONE named, host-side observation contract (`ObservableSessionMixin` +
`RequestEventLog`, contract name `"resident_request_event_log_v1"`, hook name
`"record_request_event"`) implemented by BOTH the FakeSession and the real
`ResidentSession`. Counts derive from ACTUAL request events (the op of every
`_request` call appended to an ordered in-process log), window boundaries are
event indices (`mark()`), and an in-window count is a slice count of real
events — never a fabricated or `.ops`-scraped number. A session that does not
implement this contract is refused loudly (`TelemetryObservationUnavailable`)
rather than silently treated as "zero activity".

## 2. Design constraints honored

* **Host-side only.** The observer is a plain in-process list of op names
  appended on the session's real `_request` path. It adds NO runner op, NO
  control-protocol field, and NO ABI surface — the DSP never sees it.
* **Counts derive from request EVENTS.** `RequestEventLog` records the op of
  every request the session actually issues, in order. Window boundaries are
  event indices (`mark()`), so an in-window count is a slice count of real
  events — never a fabricated or attribute-scraped number.
* **Same hook, both sessions.** `record_request_event` is defined ONCE on the
  mixin; `ResidentSession` and every FakeSession inherit the identical method
  object, so there is a single contract, not two parallel ones.
* **Absence is loud.** A session that does not implement this contract is not
  silently treated as "zero activity"; the driver refuses it explicitly (see
  `_require_observation`).
* **No runner op / protocol / ABI change.** The observation contract is
  host-side only; the DSP sees no change. The 7-kernel compute, pool, golden,
  schedule, and perf ruler are unchanged.

## 3. The telemetry evidence bundle (F-B5.8 gate keys)

`telemetry_evidence_bundle(session, soak)` assembles the F-B5.8 evidence report
from a completed soak. Counts are recomputed from the session's REAL
request-event log, split into in-window vs out-of-window by the `[arm, disarm)`
event-index span the soak recorded. Nothing is fabricated: an op's in-window
count is a slice count of actual request events, and `out_window` is the honest
remainder.

**Bundle keys:**

* **observation_contract** — name, implemented_by, hook, same_hook_both_sessions,
  counts_source=="request_events", derived_from_ops_list_attribute==False.
* **event_derivation** — counts_match_event_replay (sum of per-op totals ==
  total_events), total_events, sum_of_op_counts.
* **window** — arm_event_index, disarm_event_index, total_events,
  in_window_event_count (disarm - arm).
* **op_counts** — per-op dict of {total, in_window, out_window}.
* **absence_behavior** — on_missing_observation=="raise",
  fabricates_zero_on_absent==False, refusal_is_explicit==True.
* **soak_entry** — drives_plain_resident_session==True,
  requires_bside_session_subclass==False, resident_session_class (type name).
* **invariants** — runner_protocol_version (5), resident_abi_version (3),
  new_runner_ops (empty list), observation_hook_is_runner_op==False,
  invoke_order (list), compute_unchanged/pool_unchanged/golden_unchanged/
  schedule_unchanged/perf_ruler_unchanged (all True), pool_roles (sorted list).
* **pool_ledger** — the `per_role_stats` dict from the soak.
* **distinct_out_shas** — sorted list (not set) of all distinct final SHAs.
* **lifecycle_evidence** — live_after_close, pool_stats.

## 4. Board-free test coverage

The F-A4.5 suite (`test_qualcomm_hexagon_f_a4_5_session_telemetry.py`, 12
tests, 226 lines) covers all F-B5.8 predicates and counterexamples:

* **TestSharedObservationContract** — one named contract on both session shapes;
  same hook object (not two parallel ones); counts from request events (not
  `.ops` attribute).
* **TestEventLog** — window slice count is a real event slice; illegal span
  raises (not zero).
* **TestSoakDrivesPlainSession** — soak runs on plain resident-like session (no
  `.ops`); soak refuses session without observation contract.
* **TestTelemetryEvidenceBundle** — bundle split window wellformed and in range;
  ledger still closes (window churn 0, 196 invokes all in-window, one distinct
  sha == golden); absence behavior is `raise`; no protocol/ABI/compute/pool/
  golden/schedule/perf change; soak drives plain ResidentSession (no B
  subclass).
* **TestNoDriftVsFrozenSoak** — FakeSession `.ops` path still matches frozen
  F-A4.4 golden and clean window (zero drift).

## 5. Regression and board status

**Regression:** Delta = 0 new failures. The frozen F-A4.3 driver (13 tests) and
F-A4.4 two-arm soak (13 tests) suites are still 26/26 green. Full qualcomm F-A
regression: 1677 passed, 19 failed, 10 skipped. The 19 failures are pre-existing
q4/q8-partial/epilogue build-identity/manifest/disasm audits and
t1_transport validator (verified on clean tip `1a89881a` via stash), none
related to `resident_mlp_driver`, `hexagon_session_observe`, or F-A4.x
driver/soak tests.

**Board status:** Board-free; not pushed. Per the standing F-A constraints,
Worker-A does NOT run board trials. Worker-B's F-B5.8 gate freeze (`83750cb9`,
append-only on F-B5.7 `f36c18e8`) pre-froze the predicates this F-A4.5 delivery
honors. Board re-verify is deferred to Worker-B after this delivery.

## 6. What changed vs F-A4.4 (cdcbd3f7)

**Added:** `hexagon_session_observe.py` (shared observation contract),
`test_qualcomm_hexagon_f_a4_5_session_telemetry.py` (12 TDD tests).

**Modified:**
* `resident_mlp_driver.py`: replaced `_sess_count(session, op)` with
  `_require_observation(session)` + `_event_count(session, op, start, end)`;
  added `TelemetryObservationUnavailable` exception; added
  `telemetry_evidence_bundle(session, soak)`; `run_mlp_two_arm_soak` calls
  `_require_observation` at entry, arms/disarms window via
  `session.event_log.mark()`, computes window dict via `_event_count` slices;
  soak return dict carries `_telemetry_arm_index` / `_telemetry_disarm_index`.
* `test_qualcomm_hexagon_f_a4_3_driver.py`: `_MLPResidentRunnerModel` mixes in
  `ObservableSessionMixin`, calls `_init_observation()` + `record_request_event(op)`;
  `.ops` retained (additive).

**Unchanged:** 7-kernel compute path (modes 513/514/515/516/517/514/519 in
order), pool (10 roles, seal miss fails loud), golden (one distinct SHA ==
F-B5.2 frozen residual_out), schedule (28-arm AB/BA), perf ruler (resident vs
baseline ledgers), runner protocol (v5), resident ABI (v3). No new runner op,
protocol field, or ABI surface.

## 7. SHAs and evidence

**Code-only commit:** `c1bf2877` (parent `1a89881a` docs-only F-A5a survey).

**Test evidence (board-free):**
* F-A4.5: 12/12 passed (new GREEN).
* F-A4.3 driver: 13/13 passed (zero drift).
* F-A4.4 two-arm soak: 13/13 passed (zero drift).
* Full qualcomm F-A: 1677 passed, 19 failed (delta=0 new), 10 skipped.

**Files:**
* `helion/_compiler/qualcomm/device/hexagon_session_observe.py` (new, 100 lines)
* `helion/_compiler/qualcomm/device/resident_mlp_driver.py` (modified, +91 lines)
* `test/test_qualcomm_hexagon_f_a4_3_driver.py` (modified, +6 lines)
* `test/test_qualcomm_hexagon_f_a4_5_session_telemetry.py` (new, 226 lines, 12 tests)

**Next phase:** F-A4.5 delivery COMPLETE. Continue HOLD. Worker-B has NOT
frozen or released F-B6 (attention/KV ground-truth + judge). Do NOT implement
attention/KV mode, kernel, dispatcher, op, handler, pool-role, fixture, or
golden until Worker-B explicitly releases F-B6.
