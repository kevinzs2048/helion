# Phase F-A4.5.2 HANDOFF — telemetry evidence 收口 for the frozen F-B5.8 gate

**Track:** Worker-A (compiler emitter / runtime).
**Kind:** production code + board-free tests; telemetry-evidence bundle shape only.
**Status:** delivered (code-only commit + this independent handoff).

## 0. What shipped (2026-07-25)

**Anchor commit:** `0581247e` (parent `822977d9`, the docs-only F-A5.1.1 handoff tip).
**Branch:** `phase-f-device-tensor`. Board-free, NOT pushed.

F-A4.5.1 gave the production `ResidentSession` the same observation contract as
the FakeSession. B's **F-B5.10** off-board audit then ruled A's telemetry
evidence bundle **NOT OFFBOARD_PASS**: it failed **4 of the 8** frozen F-B5.8
predicates (gate `83750cb9`, read-only on B's branch) because the bundle
described the contract loosely. F-A4.5.2 closes exactly those four, plus one
composed-gate defect the audit's top-level run surfaced.

## 1. The four B-diffs (each maps 1:1 to a frozen predicate)

1. **`implemented_by` — canonical roles, not a running instance's type.**
   `_observation_contract_evidence` now derives the implementer set from the two
   canonical role CLASS objects `(ResidentSession, FakeSession)` by mixin + hook
   identity, never from `type(session)`. It always names literal `FakeSession` +
   `ResidentSession` and never smuggles in the private runtime name
   `_MLPResidentRunnerModel`. → `assert_shared_observation_contract`.

2. **`resident_session_class` canonical + new `current_session_class`.**
   `soak_entry.resident_session_class` is now the constant
   `_CANONICAL_RESIDENT_SESSION_CLASS == "ResidentSession"` (what the gate pins).
   A NEW field `current_session_class = type(session).__name__` carries the
   runtime instance, so a FakeSession run cannot be confused for the canonical
   class. → `assert_plain_resident_session_no_subclass`.

3. **Full `perf_ruler` dict in invariants.**
   `invariants.perf_ruler` is the COMPLETE dict, single-sourced from the frozen
   authority as the local constant `_PERF_RULER` (`warmups_per_arm=2`,
   `paired_trials=12`, `alternation="ABBA"`, `bootstrap_seed=20260723`,
   `min_median_gain=0.20`, `min_ci95_speedup_lb=1.0`). The boolean
   `perf_ruler_unchanged: True` is retained alongside. **No perf param changed.**
   → `assert_no_protocol_abi_or_compute_change`.

4. **Complete `op_counts` window table + top-level `pool_ledger`.**
   - `op_counts` now iterates `all_ops = sorted(set(ops_seen) | _WINDOW_CHURN_OPS)`
     so every frozen window-churn op (`buffer_alloc`, `buffer_release`,
     `buffer_mmap`, `buffer_munmap`, `pool_miss`) has a row. Never-seen ops get an
     HONEST zero from an empty-slice `log.count(...)` — not a fabricated value,
     the count still comes from the event log, it is simply 0. The event-replay
     identity (`total_events == sum_of_op_counts`) is unperturbed (zero rows
     contribute nothing).
   - `pool_ledger` changed from the role-keyed `soak["per_role_stats"]` to a
     top-level aggregate `{n_acquire, n_recycle, n_miss, high_water,
     live_after_close, per_role}` composed from `soak["pool_stats"]` +
     `soak["live_after_close"]`. The per-role breakdown is preserved under
     `per_role`. → `assert_ledger_still_closes`.

## 2. Composed-gate fix (surfaced by the authoritative top-level run)

The frozen top-level `assert_f_b58_telemetry` composes the prior **F-B4.7**
single-arm lifecycle gate on `ev["lifecycle_evidence"]` **iff that key is
present**. B's own canonical bundle OMITS the key (composition is then a no-op —
`test_canonical_omits_lifecycle_evidence_and_passes`). The parent bundle carried
a 2-key partial (`{live_after_close, pool_stats}`) that is NOT a valid F-B4.7
single-arm soak record, so the composed prior gate raised
`Q8ResidencySchemaViolation: soak must run in ONE session, got None`.

A two-arm MLP soak produces an F-A4 two-arm schema, not an F-B4.7 single-arm
lifecycle record — there is nothing valid to supply. Fix: **omit the
`lifecycle_evidence` key**, matching B's canonical bundle shape. The 8 core
predicates were already green before this; this makes the *top-level* gate green.

## 3. New canonical `FakeSession` role class

`hexagon_session_observe.py` gains a `FakeSession(ObservableSessionMixin)` class.
It exists because diff #1 requires the literal role name `"FakeSession"` in
`implemented_by`, but the only in-process sessions were PRIVATE test classes
(`_MLPResidentRunnerModel`). `FakeSession` is a stable, importable role whose
`record_request_event` IS the mixin's single shared hook object, so the bundle
derives `implemented_by` from real class objects. **Host-side only — NO runner
op, NO protocol field, NO ABI surface.** The in-process runner models still
subclass `ObservableSessionMixin`, so they satisfy the same contract.

## 4. Tests

* **New** `test/test_qualcomm_hexagon_f_a4_5_2_telemetry_evidence.py` (17 tests,
  7 classes): drives a FakeSession (`_MLPResidentRunnerModel`) AND a plain
  production-shaped `ResidentSession` (`_PlainResidentLikeSession`) separately;
  asserts implementer set + hook identity; canonical-vs-current class fields;
  complete perf ruler; complete window-churn table with honest zeros; top-level
  pool ledger closes; and (new) the bundle OMITS `lifecycle_evidence`. Local
  frozen predicates single-sourced citing `83750cb9`.
* **Updated** `test/test_qualcomm_hexagon_f_a4_5_session_telemetry.py`: two
  `TestEvidenceBundleDerivation` tests re-encoded to the fixed semantics
  (`implemented_by` holds both canonical roles + NOT `_MLPResidentRunnerModel`;
  `resident_session_class` canonical + `current_session_class` runtime).

## 5. Authoritative verification against the REAL frozen gate

Ran the regenerated bundle through the **actual** frozen `83750cb9`
`assert_f_b58_telemetry` (extracted read-only to `/tmp`, B's worktree untouched),
for BOTH roles:

```
FROZEN F-B5.8 GATE PASS (FakeSession(_MLPResidentRunnerModel))
FROZEN F-B5.8 GATE PASS (_PlainResidentLikeSession)
```

All 8 predicates + the composed F-B4.7 no-op pass end-to-end.

## 6. Invariants held

No change to the production request path, the 7-kernel compute, the pool, the
golden, the schedule, or the F-A4 `f36c18e8` PROMOTE. No new runner op / protocol
field / ABI. Modes unchanged (`[513,514,515,516,517,514,519]`, 518 banned, ABI
v3, protocol v5, 10 pool roles). The evidence bundle is a host-side report only.

## 7. Regression

Full board-free Qualcomm regression: **19 failed, 1760 passed, 10 skipped,
2832 deselected** — delta **0** vs the 19-failing pre-existing baseline
(q4/q8-partial + t1_transport + phase_d_model). No telemetry / F-A4.5 /
F-A5 test among the 19.

## 8. Files

* `helion/_compiler/qualcomm/device/hexagon_session_observe.py` — `FakeSession` role.
* `helion/_compiler/qualcomm/device/resident_mlp_driver.py` — 4 diffs + omit key.
* `test/test_qualcomm_hexagon_f_a4_5_2_telemetry_evidence.py` — new (17 tests).
* `test/test_qualcomm_hexagon_f_a4_5_session_telemetry.py` — 2 tests re-encoded.

## 9. Confluence / HOLD

Closes the F-B5.10 OFFBOARD finding on A's side. Awaits B's F-B5.10 re-verify
(now a genuine OFFBOARD_PASS candidate, not a board-deferral). Tech-Lead
both-pass commit gate: F-B6.2 SEGMENT_PASS + F-B5.10 OFFBOARD_PASS must both hold
before F-A5.2 releases. **F-A5.2 native attention/KV stays PAUSED. Phase F NOT
concluded.**
