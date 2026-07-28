# Phase F measurement drivers

These are the load-bearing measurement drivers for the Phase F resident-tensor
work. They were previously kept only in `/tmp`, which made the F-A12.5 governed
sweep — the run the requirement-two `BLOCKED` adjudication rests on —
impossible to reproduce from a clean archive.

* `a119_hostref.py` — A's host Q8 reference arm (GPT-2 with the 48 projections
  replaced by the production quantized path). Independent of Worker-B's own
  bridge; B uses `phase_d_model_ref.py` in its own tree.
* `a124_sweep.py` — the FB10.15-governed robustness sweep driver.

Both resolve the repository root from `__file__` rather than a hardcoded live
worktree, so they run correctly from a `git archive` extraction.

Worker-B's frozen fixtures live in a separate checkout. Their paths default to
the usual location and are overridable so a clean-archive run can point at a
B archive:

    PHASE_D_MANIFEST     path to model_golden/manifest.json
    PHASE_F_B10_FREEZE   path to phase_f_b10_freeze/
    FB10_15_CORPUS       path to FB10_15_ROBUSTNESS_PROMPT_CORPUS.json
