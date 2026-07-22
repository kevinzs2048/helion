A-Q4.1a (v2 re-issue) -- int4 PATH_SLOW manifests on schema v2
=============================================================
Worker-A. Manifest-only re-issue after Worker-B versioned the frozen int4
correction contract into `gapb.q4_partial_artifact.v2` (`14624d22`, resolving the
`815de2b8` in-place-on-v1 violation). No compiler source, build id, or canonical
hash changes; the emitter (`0296e7b2`) and the historical v1 handoff (`3f8c0bcd`)
are NOT amended.

WHAT CHANGED
------------
* `q4_partial_jit.emit_manifest` now emits schema `gapb.q4_partial_artifact.v2`
  with the REQUIRED `correction` block declared VERBATIM as B's frozen
  `CORRECTION_CONTRACT` -- exactly seven keys, no aliases (the old
  `owner`/`formula`/`logical_plus_8` names are gone), no extras:
  ```
  logical_range=[-8,7]  stored_nibble="logical+8"  body_length="K*N/2"
  correction_owner="partial_kernel"  correction="-8*sum_act_per_m_d"
  partial_is_logical_int32=true  blob_sumw_consumed=false
  ```
* Six v2 manifests (S0/S1/S2 x coord/extreme) in the formal board directory
  `test/qualcomm_aq41a_v2_manifests/` (v2 ONLY). The historical v1 directory
  `test/qualcomm_aq41a_manifests/` is untouched -- parseable history, refused at
  B's v2-only T4 silicon gate.

WHAT DID NOT CHANGE (identity-invariant vs the v1 handoff)
---------------------------------------------------------
```
compiler_commit  0296e7b223513641075fcd788c56edbc63057222
Q4 slow build_id d2e31b54a5176705df3e07bc3043a144   (!= q8 slow/fast + epilogue)
layout id        2          body length   K*N/2
```
The six hashes, `generated_symbol`, canonical full/body/scale/sumw blob hashes,
the slow source/adapter/spec, and the public API
`run_q4_partial(act, full_blob, N, path="slow")` are byte-for-byte the same as the
v1 handoff (build-derived, not manifest-derived). Only the schema string and the
correction block move.

GATES (all green)
-----------------
Against Worker-B's REAL validators (loaded read-only from `14624d22`):
* all six pass `validate_q4_manifest_v2` AND `validate_for_q4_t4` (the v2-only
  silicon gate);
* the historical v1 manifest is refused at the T4 gate;
* v1-impersonating-v2 (schema flipped, correction missing) rejected;
* missing correction block rejected; any correction field drift rejected
  (owner=epilogue, sign-reversed, sumw consumed, unsigned partial, mis-decode,
  unsigned range); an unknown extra correction key rejected;
* board directory holds v2 only.
Host-only; B's silicon judge remains the numeric authority.

EFFECTIVE Q4-slow v2 tip: this commit. Board directory:
`test/qualcomm_aq41a_v2_manifests/`. No board, no FAST manifest, no numerics
status. Stop here per the work order.
