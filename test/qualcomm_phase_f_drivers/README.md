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

All three resolve the repository root from `__file__` rather than a hardcoded
live worktree, so they run correctly from a `git archive` extraction.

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
