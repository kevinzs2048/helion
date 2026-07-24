"""Regenerate the committed Phase F-A4 real-material fixture (c_proj + residual).

Run (in a torchao-capable environment with the cached GPT-2 checkpoint):
``python test/qualcomm_f_a4_fixtures/generate.py``

Why a committed fixture: the F-A4.3 MLP thin-slice residency driver runs the
REAL GPT-2 layer-0 MLP subsegment (c_fc+bias -> GELU -> requant -> c_proj+bias
-> residual, M=1), but the driver's tests must run anywhere -- including CI
without torchao, transformers, or the checkpoint on disk. So the c_proj-stage
material is materialized ONCE here and committed as opaque bytes:

* ``cproj_blob.bin``   -- the packed HELION_Q8X4X2_KBLOCK_V1 c_proj weight blob
                          (mode 517's in1), K=3072/N=768/D=12.
* ``cproj_bias.bin``   -- the per-column fp32 c_proj bias (mode 514's in1), N=768.
* ``residual_in.bin``  -- the SECOND logical input (fp32[1,768], the pre-ln_2
                          residual stream last token) the residual add (519)
                          consumes. Not device-derivable, so it is a genuine H2D.

The c_fc-stage material (blob/bias/envelope) is REUSED unchanged from
``../qualcomm_f_a3_fixtures``; this fixture only adds the c_proj weight/bias and
the residual input.

All bytes are reproduced by ``resident_mlp_ref.generate_cproj_material_and_goldens``
from the cached checkpoint (openai-community/gpt2 rev 607a30d7) + torchao 0.17,
with ``verify_against_b_freeze=True`` so every committed byte is asserted equal
to Worker-B's frozen F-B5.2 ground truth (d80b137d) before it is written. The
manifest's file SHAs are the frozen identity; the fixture identity test refuses
any drift.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from helion._compiler.qualcomm.device import resident_mlp_ref as mlp

_HERE = Path(__file__).resolve().parent


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    r = mlp.generate_cproj_material_and_goldens(verify_against_b_freeze=True)
    (_HERE / "cproj_blob.bin").write_bytes(r["cproj_blob"])
    (_HERE / "cproj_bias.bin").write_bytes(r["cproj_bias"])
    residual_in = np.ascontiguousarray(r["residual_in"], dtype=np.float32)
    (_HERE / "residual_in.bin").write_bytes(residual_in.tobytes(order="C"))
    for name in ("cproj_blob.bin", "cproj_bias.bin", "residual_in.bin"):
        print(name, _sha_file(_HERE / name))


if __name__ == "__main__":
    main()
