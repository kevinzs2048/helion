"""F-A13.20 task (b): resolve the 22 basename-only citations BY PATH.

Rule (Tech Lead): resolve an ambiguous artifact ONLY when a document in the
SAME round directory as the artifact cites its basename. Cross-round-only
citations stay UNRESOLVED. Do NOT use "whichever reading shrinks the residue".

An artifact whose basename is unique across the corpus is trivially resolved
(one candidate). The genuinely ambiguous ones (e.g. run1_out.json appears in
7 rounds) can only be resolved if their OWN round contains a citing doc.
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path

_REL_ROOT = Path(os.environ.get(
    "PHASE_F_A_EVIDENCE_ROOT",
    "/home/kevin/helion-int8-relay/team2/worker-a"))

AMBIGUOUS = json.load(open(_REL_ROOT / "f_a13_15" / "reverse_enumeration.json"))[
    "citation_ambiguous"
]

# Build basename -> set of round dirs that physically contain a file of that name.
basename_rounds: dict[str, set[str]] = defaultdict(set)
for p in _REL_ROOT.glob("f_a*/**/*"):
    if p.is_file():
        basename_rounds[p.name].add(p.relative_to(_REL_ROOT).parts[0])

# Build round_dir -> set of basenames cited by any doc in that round.
DOC_EXT = {".md", ".txt"}
round_cites: dict[str, set[str]] = defaultdict(set)
name_re = re.compile(r"[\w./-]+\.json")
for doc in _REL_ROOT.glob("f_a*/**/*"):
    if not (doc.is_file() and doc.suffix in DOC_EXT):
        continue
    rnd = doc.relative_to(_REL_ROOT).parts[0]
    text = doc.read_text(errors="replace")
    for m in name_re.findall(text):
        round_cites[rnd].add(Path(m).name)

resolved, unresolved = [], []
for art in AMBIGUOUS:
    rnd = Path(art).parts[0]
    base = Path(art).name
    same_round_cites = base in round_cites.get(rnd, set())
    n_rounds_with_file = len(basename_rounds.get(base, set()))
    if same_round_cites:
        resolved.append((art, n_rounds_with_file))
    else:
        unresolved.append((art, n_rounds_with_file))

print("=== resolve 22 basename-only citations BY PATH (same-round doc cites basename) ===")
print(f"  resolved:   {len(resolved)}")
print(f"  unresolved: {len(unresolved)}\n")
print("  --- RESOLVED (a doc in the artifact's own round names its basename) ---")
for art, n in resolved:
    print(f"    {art}   (basename exists in {n} round(s))")
print("  --- UNRESOLVED (only other-round docs cite the basename) ---")
for art, n in unresolved:
    print(f"    {art}   (basename exists in {n} round(s))")

# Judgment risk: which RESOLVED ones still lack STRONG structural attribution?
# Strong = OUT_KEYS EXACT/SUBSET from the extractor. Identity/buildid probe
# artifacts and non-OUT drivers cannot pass the structural test.
STRONG = set(
    json.load(open(_REL_ROOT / "f_a13_15" / "reverse_enumeration.json"))[
        "cited_attributable"
    ]
)
print("\n=== judgment risk: RESOLVED-by-citation but NOT structurally strong ===")
weak_resolved = [a for a, _ in resolved if a not in STRONG]
for a in weak_resolved:
    print(f"    {a}")
print(f"  count: {len(weak_resolved)} of {len(resolved)} resolved lack strong attribution")
