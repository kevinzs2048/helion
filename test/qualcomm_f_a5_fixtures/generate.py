"""Regenerate the committed Phase F-A5 real-material fixture (attention + KV).

Run (in a torchao-capable environment with the cached GPT-2 checkpoint):
``python test/qualcomm_f_a5_fixtures/generate.py``

Why a committed fixture: the F-A5.3 attention+KV residency driver runs the REAL
GPT-2 layer-0 M=1 attention subsegment (c_attn+bias -> KV append/read -> QK^T*scale
-> softmax -> V-agg -> ctx requant -> attn c_proj+bias -> residual), but the
driver's tests must run anywhere -- including CI without torchao, transformers,
or the checkpoint on disk. So the material is materialized ONCE here and committed
as opaque bytes:

* ``cattn_envelope.bin`` -- the 776B c_attn activation envelope: u8[1,768] quantized
                            ln_1 output ++ qparam (azp int32[1] ++ ascale fp32[1]).
                            Mode 520's in0. Two VIEWS of one storage, not two H2D.
* ``cattn_blob.bin``     -- packed HELION_Q8X4X2_KBLOCK_V1 c_attn weight blob
                            (mode 520's in1), K=768 / N=2304 / D=3.
* ``cattn_bias.bin``     -- per-column fp32 c_attn bias (first 514's in1), N=2304.
* ``cproj_blob.bin``     -- packed attn c_proj weight blob (mode 525's in1),
                            K=768 / N=768 / D=3.
* ``cproj_bias.bin``     -- per-column fp32 attn c_proj bias (second 514's in1), N=768.
* ``residual_in.bin``    -- the pre-attn residual stream last token (fp32[1,768]),
                            mode 519's in0. Not device-derivable, a genuine H2D.
* ``k_slab_init.bin``    -- the initial K slab fp32[16,12,64] (past 6 rows + zeros),
                            H2D'd once out of window; mode 521 appends the decode row.
* ``v_slab_init.bin``    -- the initial V slab fp32[16,12,64], a SEPARATE storage.

All bytes are reproduced by ``resident_attention_ref.generate_attn_material_and_goldens``
from the cached checkpoint (openai-community/gpt2 rev 607a30d7) + torchao, with
``verify_against_b_freeze=True`` so every array is asserted equal to Worker-B's
frozen F-B6 ground truth (72a8edb7) before it is written. The manifest's file SHAs
are the frozen identity; the fixture identity test refuses any drift.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from helion._compiler.qualcomm.device import resident_attention_ref as attn

_HERE = Path(__file__).resolve().parent


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    r = attn.generate_attn_material_and_goldens(verify_against_b_freeze=True)

    # c_attn envelope: u8 activation ++ qparam (azp int32 ++ ascale fp32), the
    # exact 776B two-view layout mode 520 consumes.
    envelope = (np.ascontiguousarray(r["cattn_act_u8"], dtype=np.uint8).tobytes()
                + r["cattn_qparam"])
    (_HERE / "cattn_envelope.bin").write_bytes(envelope)
    (_HERE / "cattn_blob.bin").write_bytes(r["cattn_blob"])
    (_HERE / "cattn_bias.bin").write_bytes(
        np.ascontiguousarray(r["cattn_bias"], dtype=np.float32).tobytes())
    (_HERE / "cproj_blob.bin").write_bytes(r["cproj_blob"])
    (_HERE / "cproj_bias.bin").write_bytes(
        np.ascontiguousarray(r["cproj_bias"], dtype=np.float32).tobytes())
    (_HERE / "residual_in.bin").write_bytes(
        np.ascontiguousarray(r["residual_in"], dtype=np.float32).tobytes())
    (_HERE / "k_slab_init.bin").write_bytes(
        np.ascontiguousarray(r["k_slab_init"], dtype=np.float32).tobytes())
    (_HERE / "v_slab_init.bin").write_bytes(
        np.ascontiguousarray(r["v_slab_init"], dtype=np.float32).tobytes())

    for name in ("cattn_envelope.bin", "cattn_blob.bin", "cattn_bias.bin",
                 "cproj_blob.bin", "cproj_bias.bin", "residual_in.bin",
                 "k_slab_init.bin", "v_slab_init.bin"):
        print(name, _sha_file(_HERE / name))


if __name__ == "__main__":
    main()
