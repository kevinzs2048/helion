"""F-A13.20: AST-based OUT-dict key extractor with a mandatory positive-control
self-test, plus per-artifact structural attribution over the A-side run corpus.

Purpose (Tech Lead work order, this round, task (a)):
  * Replace the regex OUT-key extractor (which missed dict-literal keys three
    times across three rounds) with an AST walker.
  * The extractor MUST pass a positive control before ANY result is trusted:
    a124_sweep.py -> sweep_out.json is a known-attributed 8/8 pair. If the
    extractor fails on it, the extractor is broken, not the artifact.
  * Re-run OUT_KEYS attribution over the corpus and report EXACT vs SUBSET.
  * Specially report f_a11_8/raw/run4_out.json (the carrier of the summary
    that mode-attribution rulings pin). Its driver a118b.py:317 writes to
    /tmp, so the written-path test cannot apply to it; the structural test
    (do the OUT keys match?) is its only strong attribution route.

Evidence-honesty: EXACT and SUBSET are DIFFERENT strengths and are NEVER
merged into one count. A key set the driver *can* write but a given success
run omitted (e.g. an except-branch key) makes the run a strict SUBSET of the
driver, which is correct, not a defect and not extractor failure.
"""
from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

# The A-side run artifacts and drivers live outside this repo. Overridable so
# the script is runnable from a clean archive rather than only against one live
# worktree -- the HOSTREF_NEVER_COMMITTED / LIVE_WORKTREE_ON_SYS_PATH lesson.
_REL_ROOT = Path(os.environ.get(
    "PHASE_F_A_EVIDENCE_ROOT",
    "/home/kevin/helion-int8-relay/team2/worker-a"))


def out_keys(driver_path: Path) -> set[str]:
    """Every literal top-level key the driver may write into a dict named OUT.

    Handles:
      * OUT = {"k": ...}          (dict-literal assignment)
      * OUT["k"] = ...            (subscript assignment)
      * OUT.update({"k": ...})    (update with a dict literal)
    Non-literal keys (OUT[var]=...) are ignored: they are not statically knowable
    and must not silently shrink or pad the set.
    """
    tree = ast.parse(driver_path.read_text())
    keys: set[str] = set()
    for node in ast.walk(tree):
        # OUT = {...}
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "OUT" and isinstance(
                    node.value, ast.Dict
                ):
                    for k in node.value.keys:
                        if isinstance(k, ast.Constant) and isinstance(k.value, str):
                            keys.add(k.value)
                # OUT["k"] = ...
                if (
                    isinstance(tgt, ast.Subscript)
                    and isinstance(tgt.value, ast.Name)
                    and tgt.value.id == "OUT"
                    and isinstance(tgt.slice, ast.Constant)
                    and isinstance(tgt.slice.value, str)
                ):
                    keys.add(tgt.slice.value)
        # OUT.update({...})
        if isinstance(node, ast.Call):
            f = node.func
            if (
                isinstance(f, ast.Attribute)
                and f.attr == "update"
                and isinstance(f.value, ast.Name)
                and f.value.id == "OUT"
            ):
                for arg in node.args:
                    if isinstance(arg, ast.Dict):
                        for k in arg.keys:
                            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                                keys.add(k.value)
    return keys


def classify(driver_keys: set[str], artifact_keys: set[str]) -> str:
    if driver_keys == artifact_keys:
        return "OUT_KEYS_EXACT"
    if artifact_keys <= driver_keys:
        return "OUT_KEYS_SUBSET"
    return "MISMATCH"  # artifact has keys the driver never writes -> not this driver


SELF_TEST_DRIVER = _REL_ROOT / "f_a12_5" / "a124_sweep.py"
SELF_TEST_ARTIFACT = _REL_ROOT / "f_a12_10" / "raw" / "sweep_out.json"


def self_test() -> None:
    """Gate: extractor must reproduce a known-attributed pair exactly."""
    dk = out_keys(SELF_TEST_DRIVER)
    ak = set(json.load(open(SELF_TEST_ARTIFACT)).keys())
    verdict = classify(dk, ak)
    print("=== SELF-TEST (must be OUT_KEYS_EXACT or all results are void) ===")
    print(f"  {SELF_TEST_DRIVER.name} -> {SELF_TEST_ARTIFACT.name}")
    print(f"    driver keys={len(dk)}  artifact keys={len(ak)}  verdict={verdict}")
    if verdict != "OUT_KEYS_EXACT":
        print(f"    driver-only={sorted(dk - ak)}  artifact-only={sorted(ak - dk)}")
        print("  SELF-TEST FAILED -> extractor is broken; results discarded.")
        sys.exit(2)
    print("  SELF-TEST PASSED\n")


if __name__ == "__main__":
    self_test()
