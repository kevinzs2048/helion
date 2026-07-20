"""Regenerate the committed packed-weight fixtures.

Run: ``python test/qualcomm_pack_fixtures/generate.py``

The fixtures are what lets CI check the layout WITHOUT the prototype repo on
disk. Provenance is recorded in the manifest -- both repos' commits and the
packer source hashes -- so a fixture can always be traced back to the two
implementations it was agreed between. Weights and scales are coordinate-derived
(no seed, no RNG version dependence): the same inputs are reconstructible from
the manifest alone.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))

import torch  # noqa: E402

from helion._compiler.qualcomm import pack_format as pf  # noqa: E402
from qualcomm_pack_reference import coord_weight  # noqa: E402
from qualcomm_pack_reference import reference_pack_helion_q8  # noqa: E402
from qualcomm_pack_reference import reference_pack_prototype_q8  # noqa: E402
from qualcomm_pack_reference import reference_sumw  # noqa: E402

PROTO_REPO = Path("/home/kevin/hexagon-decode-prototype")

# Shapes: the two smallest carry a committed blob; the rest carry hashes only,
# so the repo does not grow a megabyte of binary to assert a permutation.
SHAPES = ((256, 64), (256, 128), (512, 64), (512, 128), (2048, 512))
BLOB_SHAPES = {(256, 64), (512, 128)}


def coord_scales(k: int, n: int) -> np.ndarray:
    """Exactly-representable fp32 scales -- /256 so no rounding enters a hash."""
    gb = np.arange(k // pf.K_BLOCK, dtype=np.int64)[:, None]
    col = np.arange(n, dtype=np.int64)[None, :]
    return (((gb * 7 + col * 13) % 251 - 125) / 256.0).astype(np.float32)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _git_head(repo: Path) -> str | None:
    if not (repo / ".git").exists():
        return None
    r = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    return r.stdout.strip() if r.returncode == 0 else None


def main() -> None:
    helion_pack_src = (
        HERE.parent.parent / "helion/_compiler/qualcomm/weight_pack.py"
    ).read_bytes()
    fmt_src = (HERE.parent.parent / "helion/_compiler/qualcomm/pack_format.py").read_bytes()
    proto_src = PROTO_REPO / "gen/common.py"

    manifest: dict[str, object] = {
        "note": (
            "Fixtures for HELION_Q8X4X2_KBLOCK_V1. Weights/scales are "
            "coordinate-derived, not random -- reconstructible from this file."
        ),
        "format_version": pf.PACK_FORMAT_VERSION,
        "layout_id": pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1,
        "layout_name": pf.LAYOUT_NAMES[pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1],
        "provenance": {
            "helion_commit": _git_head(HERE.parent.parent),
            "helion_weight_pack_sha256": _sha(helion_pack_src),
            "helion_pack_format_sha256": _sha(fmt_src),
            "prototype_repo": str(PROTO_REPO),
            "prototype_commit": _git_head(PROTO_REPO),
            "prototype_gen_common_sha256": (
                _sha(proto_src.read_bytes()) if proto_src.is_file() else None
            ),
            "prototype_layout_name": pf.LAYOUT_NAMES[pf.LAYOUT_PROTO_Q8X4X2_NBLOCK_V1],
        },
        "cases": [],
    }

    for k, n in SHAPES:
        w = coord_weight(k, n)
        sc = coord_scales(k, n)
        blob = pf.build_blob(torch.from_numpy(w), torch.from_numpy(sc))
        geo = pf.blob_geometry(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, k, n)
        helion_body = reference_pack_helion_q8(w)
        proto_body = reference_pack_prototype_q8(w)
        case = {
            "k": k,
            "n": n,
            "weight_pattern": "coord_weight",
            "scale_pattern": "coord_scales",
            "total_bytes": geo.total_bytes,
            "sha256": {
                "blob": _sha(blob),
                "header": _sha(blob[: pf.HEADER_BYTES]),
                "packed": _sha(blob[geo.packed_off : geo.packed_off + geo.packed_bytes]),
                "scale": _sha(blob[geo.scale_off : geo.scale_off + geo.scale_bytes]),
                "sumw": _sha(blob[geo.sumw_off : geo.sumw_off + geo.sumw_bytes]),
                "prototype_body": _sha(proto_body.tobytes()),
            },
            # The recorded cross-repo relationship. K==256 is a DEGENERATE
            # coincidence of two different nesting orders, not evidence of a
            # shared format -- recorded so nobody re-reads it as agreement.
            "helion_body_equals_prototype_body": bool(
                np.array_equal(helion_body, proto_body)
            ),
            "sumw_checksum": int(reference_sumw(w).sum()),
        }
        if (k, n) in BLOB_SHAPES:
            name = f"q8_k{k}_n{n}.blob"
            (HERE / name).write_bytes(blob)
            case["blob_file"] = name
        manifest["cases"].append(case)

    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["provenance"], indent=2))
    for c in manifest["cases"]:
        print(
            f"K={c['k']:5d} N={c['n']:4d} total={c['total_bytes']:8d} "
            f"blob={c['sha256']['blob'][:16]} "
            f"proto_body_equal={c['helion_body_equals_prototype_body']}"
        )


if __name__ == "__main__":
    main()
