"""F-A13.20 FACT-3 payload deriver: scan run ② artifacts for the four
requirement-three evidence families.

The requirement-three verdict (③) came from run ① (a118b.py, device_runner).
The production entry point (torch_op.ResidentModelExecution) was board-driven
only in run ② (f_a10_2, a102_driver_v2.py, is_board=True). This script is the
reproducible payload behind the fact that run ②'s artifacts carry NONE of the
four evidence families the production route stamps NOT_MEASURED:
identity / residency / adb / reply_stats.

IMPORTANT -- "ABSENT" here means the *stamped opt-in evidence family* is
absent, NOT that the artifact contains no identity content at all. The
run (2) blobs DO carry identity-triple *component telemetry* scattered in
ordinary request/reply/invocation fields: allocation_id, generation,
mapping_generation, and descriptor._raw_desc_fields. That component
telemetry is NOT the same thing as a stamped `identity` evidence family,
and its mere presence does NOT prove residency-identity. Component-present
!= family-stamped != residency-identity-proven; this scanner only reports
the stamped-family axis (leaf-exact family names), never the component axis.

Run with no arguments to scan the two committed run ② fixtures under
run2_products/; pass explicit paths to scan other artifacts.

The `adb` family here means the requirement-three structural evidence family,
NOT the `adb_hot_window.*` timing-window process sampling that happens to share
the substring. The scan matches the leaf token EXACTLY against each family name
so `adb_hot_window` is not counted as an `adb` hit; the substring hits are
printed separately and labelled "may be unrelated".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_FIXTURES = _HERE / "run2_products"
DEFAULT_INPUTS = [_FIXTURES / "driver1_out.json", _FIXTURES / "driver2_out.json"]

FAMILIES = {
    "identity": ["identity"],
    "residency": ["residency"],
    "adb": ["adb"],  # the evidence family, distinct from adb_hot_window
    "reply_stats": ["reply_stats", "reply_field", "reply_stat"],
}


def walk(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else k
            yield key
            yield from walk(v, key)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, f"{prefix}[{i}]")


def leaf(k: str) -> str:
    return k.split(".")[-1].split("[")[0]


def scan(fname) -> dict[str, str]:
    d = json.load(open(fname))
    allkeys = list(walk(d))
    print(f"=== {fname} — {len(allkeys)} total keys (all depths) ===")
    verdicts = {}
    for fam, needles in FAMILIES.items():
        hits = [k for k in allkeys if any(n in leaf(k) for n in needles)]
        exact = [k for k in allkeys if any(leaf(k) == n for n in needles)]
        status = "PRESENT" if exact else "ABSENT"
        verdicts[fam] = status
        print(f"  {fam:12} {status}")
        if hits:
            print(f"      leaf-substring hits (may be unrelated): {hits[:6]}")
    return verdicts


def main() -> int:
    inputs = [Path(p) for p in sys.argv[1:]] or DEFAULT_INPUTS
    all_absent = True
    for fname in inputs:
        v = scan(fname)
        all_absent &= all(s == "ABSENT" for s in v.values())
    print("\nall four families ABSENT in every scanned artifact:", all_absent)
    return 0


if __name__ == "__main__":
    sys.exit(main())
