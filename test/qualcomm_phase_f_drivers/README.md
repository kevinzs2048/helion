# Phase F measurement drivers

These are the load-bearing measurement drivers for the Phase F resident-tensor
work. They were previously kept only in `/tmp`, which made the F-A12.5 governed
sweep — the run the requirement-two `BLOCKED` adjudication rests on —
impossible to reproduce from a clean archive.

* `a119_hostref.py` — A's host Q8 reference arm (GPT-2 with the 48 projections
  replaced by the production quantized path). Independent of Worker-B's own
  bridge; B uses `phase_d_model_ref.py` in its own tree.
* `a124_sweep.py` — the FB10.15-governed robustness sweep driver.
* `a1313_forward_checks_with_controls.py` — re-derives every figure in A's
  handover from its source artifact, resolves every citation, and re-checks the
  two source pointers corrected in F-A13.11. Each check carries a **positive
  control** with a known non-zero answer: without one, "0 problems found" and
  "the checker is broken" are the same output. The suite is mutation-tested —
  corrupting a figure, or inserting a bare Worker-B citation or an unresolvable
  path, each makes it fail, and the intact document still passes.

  It detects a broken checker and a document that disagrees with its sources.
  It cannot detect a figure that is wrong *in the source* and faithfully copied
  into the handover — the source is the reference, so agreement with it is not
  a proof of it.

* `a1320_out_keys_extractor.py` — AST-based extractor for every literal key a
  driver may write into a dict named `OUT` (`OUT = {...}`, `OUT["k"] = ...`,
  `OUT.update({...})`). It is **self-test-gated**: `self_test()` reproduces the
  known-attributed pair `a124_sweep.py -> sweep_out.json` (8/8) and `sys.exit(2)`
  if it does not. A regex predecessor silently missed dict-literal keys three
  times across three review rounds; the gate makes an extractor regression an
  abort, not a wrong answer. `classify()` reports `OUT_KEYS_EXACT` (key sets
  equal) vs `OUT_KEYS_SUBSET` (artifact keys are a strict subset — the driver
  can write conditional keys, e.g. an `except`-branch, that a success run
  omits). EXACT and SUBSET are **different strengths and are never summed.**
* `a1320_rerun.py` — runs the self-test, then reports the attribution of
  `f_a11_8/raw/run4_out.json` (the carrier of the trace summary the
  mode-attribution ruling pins) and the whole run corpus. run4 is
  `OUT_KEYS_SUBSET` of `a118b.py`: its keys are `a118b.py`'s 16 minus exactly
  `{fatal, traceback, bound_by}` (the `except` branch at `a118b.py:313-315`,
  never written by a success run), with **no key from outside the driver**
  (`in-run4-not-in-driver: []`). Its output goes to `/tmp` so the written-path
  test cannot apply; this structural test is its only strong-attribution route.
* `a1320_resolve_ambiguous.py` — resolves basename-only citations by path: an
  ambiguous artifact is `RESOLVED` **only** when a document in its own round
  directory names its basename. Cross-round-only citations stay `UNRESOLVED`.
  No name-uniqueness rule and no "whichever reading shrinks the residue" — 8 of
  22 resolve, 14 stay unresolved, reported as-is. The 8 resolved all lack
  strong structural attribution; that judgment call is Worker-B's, not made here.

All resolve the repository root from `__file__` and the evidence root from
`PHASE_F_A_EVIDENCE_ROOT`, so they run correctly from a clean-archive
extraction rather than only against one live worktree.

Worker-B's frozen fixtures live in a separate checkout. Their paths default to
the usual location and are overridable so a clean-archive run can point at a
B archive:

    PHASE_D_MANIFEST     path to model_golden/manifest.json
    PHASE_F_B10_FREEZE   path to phase_f_b10_freeze/
    FB10_15_CORPUS       path to FB10_15_ROBUSTNESS_PROMPT_CORPUS.json

The handover-check driver reads A's evidence tree, which lives outside this
repository. Its location is overridable for the same clean-archive reason:

    PHASE_F_A_EVIDENCE_ROOT   path to worker-a/ (default: the relay checkout)
    PHASE_F_B_REPO            path to Worker-B's worktree
    PHASE_F_A13_13_OUT        where forward_checks.json is written
