"""F-A13.13 — the four handover-facing checks, re-run with positive controls.

F-A13.11 produced 14 checks and 0 assertions. Three of them would have printed
the same output had the check silently broken. Per the forward/backward axis I
argued in F-A13.11 §3b, only the checks a SUCCESSOR acts on need repairing:
those feeding A_SIDE_HANDOVER. The rest stay registered.

Each check below is paired with a control whose answer is known non-zero. If a
control comes back empty the check is broken and its result is void — that is
the distinction "0 found" / "I stopped looking" cannot otherwise make.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

# The evidence this checks lives outside the repo. Overridable so the script is
# runnable from a clean archive rather than only against one live worktree --
# the HOSTREF_NEVER_COMMITTED / LIVE_WORKTREE_ON_SYS_PATH lesson of F-A13.1.
A_ROOT = Path(os.environ.get(
    "PHASE_F_A_EVIDENCE_ROOT",
    "/home/kevin/helion-int8-relay/team2/worker-a"))
HANDOVER = A_ROOT / "f_a13_9/A_SIDE_HANDOVER.md"
B_REPO = Path(os.environ.get(
    "PHASE_F_B_REPO", "/home/kevin/helion-torch-gapb-verify"))

results: dict[str, dict] = {}


def check_1_figures() -> None:
    """Re-derive handover figures; control = a value known NOT to match."""
    w = json.loads((A_ROOT / "f_a11_8/raw/run3_out.json").read_text())
    s = json.loads((A_ROOT / "f_a12_10/raw/sweep_out.json").read_text())
    c = json.loads((A_ROOT / "f_a13_3/raw/search_out.json").read_text())
    ta = w["transfer_accounting"]
    pr = s["prompt_results"]
    dec = [d for p in pr for d in p["decisions"]]
    derived = {
        "window_requests": w["adb_hot_window"]["request_count"],
        "boundary_h2d": ta["boundary"]["h2d_calls"],
        "boundary_d2h": ta["boundary"]["d2h_calls"],
        "intermediate_h2d": ta["intermediate_activation"]["h2d_calls"],
        "intermediate_d2h": ta["intermediate_activation"]["d2h_calls"],
        "registry_capacity": w["registry"]["capacity"],
        "prompts": len(pr),
        "decisions": len(dec),
        "kv_exact": sum(1 for p in pr if p["kv_exact"]),
        "divergent": sum(d["divergent"] for d in dec),
        "cert_positive": sum(d["certificate_strictly_positive"] for d in dec),
        "coordinates": c["coordinates_evaluated"],
        "discriminating": c["total_discriminating_hits"],
        "bitexact_baseline": c["producer_bitexact_baseline"],
    }
    doc = HANDOVER.read_text()
    present = {k: (str(v) in doc) for k, v in derived.items()}

    # CONTROL: a figure that is deliberately wrong must be reported absent.
    control_absent = str(derived["window_requests"] + 7) not in doc
    assert control_absent, ("control failed: a wrong value was 'found' in the "
                            "handover, so presence-testing proves nothing")
    # and a figure known present must be found
    assert present["window_requests"], "control failed: 1214 not found in handover"

    missing = [k for k, ok in present.items() if not ok]
    results["figures"] = {"derived": derived, "missing_from_handover": missing,
                          "control_wrong_value_correctly_absent": control_absent}
    print("check 1  figures re-derived: %d, absent from handover: %s"
          % (len(derived), missing or "none"))
    print("         control (wrong value must NOT be found): PASSED")
    assert not missing, missing


def check_2_citations() -> None:
    """Every backticked artifact path in the handover resolves."""
    doc = HANDOVER.read_text()
    cites = sorted(set(re.findall(r"`([A-Za-z0-9_./]+\.(?:json|txt|md|py|c|h))`", doc)))
    assert cites, "control failed: no citations extracted at all"

    def resolves(c: str) -> bool:
        return any((r / c).exists() for r in
                   (A_ROOT, A_ROOT / "f_a13_9", _REPO_ROOT, B_REPO)) \
            or bool(list(A_ROOT.rglob(Path(c).name))) \
            or bool(list((B_REPO / "test").rglob(Path(c).name)))

    # CONTROL: a path that certainly does not exist must fail to resolve.
    assert not resolves("f_a99_9/raw/definitely_not_here.json"), \
        "control failed: resolver accepts a nonexistent path, so 'all resolve' is vacuous"
    unresolved = [c for c in cites if not resolves(c)]
    results["citations"] = {"cited": len(cites), "unresolved": unresolved}
    print("check 2  citations: %d, unresolved: %s" % (len(cites), unresolved or "none"))
    print("         control (nonexistent path must NOT resolve): PASSED")
    assert not unresolved, unresolved


def check_3_high_water() -> None:
    """The 61 figure comes from the files the handover now names."""
    src = [A_ROOT / "f_a11_9/raw/e2e_run1_out.json",
           A_ROOT / "f_a11_9/raw/e2e_run2_out.json"]
    found = []
    for p in src:
        t = p.read_text()
        m = set(re.findall(r'"registry_high_water_observed":\s*(\d+)', t))
        found.append(sorted(m))
    # CONTROL: the file the handover USED to cite must NOT contain it.
    old = (A_ROOT / "f_a12_10/raw/sweep_out.json").read_text()
    assert "high_water" not in old, \
        "control failed: the previously-cited file does contain the field after all"
    assert all(f == ["61"] for f in found), found
    results["high_water"] = {"sources": [p.name for p in src], "values": found,
                             "previously_cited_file_lacks_field": True}
    print("check 3  high-water 61 in both e2e runs: %s" % found)
    print("         control (previously-cited file must LACK the field): PASSED")


def check_4_bside_citations() -> None:
    """No bare B-side filename remains in the handover."""
    doc = HANDOVER.read_text()
    tok = re.findall(r"`([^`\n]{1,120})`", doc)
    bside = [h for h in tok if re.search(r"(FB\d+_|phase_f_b\d)", h) and h.endswith(".json")]
    bare = [h for h in bside if "/" not in h]
    # CONTROL: the detector must flag a bare name when one is present.
    probe = "FB10_99_NOT_A_REAL_FILE.json"
    assert re.search(r"(FB\d+_|phase_f_b\d)", probe) and "/" not in probe, \
        "control failed: the bare-name detector would not flag an obviously bare name"
    assert bside, "control failed: no B-side citations found at all — pattern is broken"
    results["bside"] = {"bside_citations": len(bside), "bare": bare}
    print("check 4  B-side citations: %d, still bare: %s" % (len(bside), bare or "none"))
    print("         control (detector flags a synthetic bare name): PASSED")
    assert not bare, bare


def main() -> int:
    for fn in (check_1_figures, check_2_citations, check_3_high_water,
               check_4_bside_citations):
        fn()
    out = Path(os.environ.get("PHASE_F_A13_13_OUT", A_ROOT / "f_a13_13/raw"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "forward_checks.json").write_text(json.dumps(results, indent=2))
    print("wrote %s" % (out / "forward_checks.json"))
    print("\nall four handover-facing checks passed WITH their controls")
    return 0


if __name__ == "__main__":
    sys.exit(main())
