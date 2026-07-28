"""F-A13.20 runner: self-test-gated corpus rerun of OUT-key attribution.

Imports the extractor from a1320_out_keys_extractor (does NOT re-type it).
Runs the self-test first; if it fails the process exits non-zero and nothing
below runs. Then:
  1. Reports the TL-flagged f_a11_8/raw/run4_out.json in full detail.
  2. Re-runs EXACT/SUBSET attribution over every *_out.json / result json
     under worker-a, pairing each artifact with a same-round driver *.py.
"""
from __future__ import annotations

import json
from pathlib import Path

from a1320_out_keys_extractor import _REL_ROOT, classify, out_keys, self_test

self_test()  # GATE

# ---- 1. the TL-flagged carrier -------------------------------------------
DRIVER = _REL_ROOT / "f_a11_8" / "a118b.py"
ART = _REL_ROOT / "f_a11_8" / "raw" / "run4_out.json"
dk = out_keys(DRIVER)
ak = set(json.load(open(ART)).keys())
print("=== TL-flagged: f_a11_8/raw/run4_out.json  (carrier of the pinned trace summary) ===")
print(f"  driver a118b.py writes {len(dk)} literal OUT keys")
print(f"  run4_out.json has {len(ak)} keys")
print(f"  verdict: {classify(dk, ak)}")
print(f"  in-driver-not-in-run4: {sorted(dk - ak)}")
print(f"  in-run4-not-in-driver: {sorted(ak - dk)}")
print("  NOTE a118b.py:317 writes /tmp/a118b_out.json -> written-path test N/A;")
print("       structural test is the only strong-attribution route for this file.\n")

# ---- 2. corpus rerun ------------------------------------------------------
# Pair each result artifact with a driver .py in the SAME round directory.
arts = sorted(
    p for p in _REL_ROOT.glob("f_a*/**/*.json")
    if p.name.endswith("_out.json") or p.name in {"forward_checks.json", "redo_out.json"}
)
exact = subset = mismatch = none = unparse = 0
exact_list, subset_list = [], []
for art in arts:
    # round dir = the f_aXX* segment
    parts = art.relative_to(_REL_ROOT).parts
    round_dir = _REL_ROOT / parts[0]
    try:
        a_keys = set(json.load(open(art)).keys())
    except Exception:
        unparse += 1
        continue
    best = None
    for drv in round_dir.glob("*.py"):
        try:
            d_keys = out_keys(drv)
        except Exception:
            continue
        if not d_keys:
            continue
        v = classify(d_keys, a_keys)
        if v == "OUT_KEYS_EXACT":
            best = ("OUT_KEYS_EXACT", drv.name)
            break
        if v == "OUT_KEYS_SUBSET" and best is None:
            best = ("OUT_KEYS_SUBSET", drv.name)
    rel = art.relative_to(_REL_ROOT)
    if best is None:
        none += 1
    elif best[0] == "OUT_KEYS_EXACT":
        exact += 1
        exact_list.append((str(rel), best[1]))
    else:
        subset += 1
        subset_list.append((str(rel), best[1]))

print("=== corpus attribution (same-round driver pairing) ===")
print(f"  artifacts examined: {len(arts)}")
print(f"  OUT_KEYS_EXACT   {exact}")
print(f"  OUT_KEYS_SUBSET  {subset}   (driver may write conditional keys not fired)")
print(f"  NONE             {none}")
print(f"  unparseable json {unparse}")
print("  --- SUBSET pairs (weaker than exact, kept separate) ---")
for rel, drv in subset_list:
    print(f"    {rel}  <- {drv}")
