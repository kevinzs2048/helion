"""Regenerate the committed Phase F-A3 real-material fixture.

Run (in a torchao-capable environment with the cached GPT-2 checkpoint):
``python test/qualcomm_f_a3_fixtures/generate.py``

Why a committed fixture: the F-A3.3 Q8 residency driver runs the REAL GPT-2
layer-0 ``mlp.c_fc`` projection chain, but the driver's tests must run anywhere
-- including CI without torchao, transformers, or the checkpoint on disk. So the
real material is materialized ONCE here and committed as opaque bytes:

* ``cfc_blob.bin``     -- the packed HELION_Q8X4X2_KBLOCK_V1 weight blob (in1).
* ``cfc_bias.bin``     -- the per-column fp32 bias (K2's in1), N=3072.
* ``cfc_envelope.bin`` -- the 776B H2D envelope: act_u8 [1,768] + azp int32 +
                          ascale fp32 (K1's in0 + in2 packed as one allocation).

The material is the last-token activation of the prompt "The DSP runs the
projections." through the real layer-0 ``mlp.c_fc``, quantized with the frozen
torchao recipe (Int8DynamicActivationIntxWeightConfig, weight int8 PerGroup(256)
SYMMETRIC, activation ASYMMETRIC int8), and packed with the repo's own
``pack_format.build_blob``. Provenance (model id/revision, checkpoint sha,
state-dict keys, packer source shas) is recorded in the manifest so every
committed byte traces back to the real checkpoint and the frozen recipe.

The manifest's content SHAs are the frozen F-B3.1/F-B3.2 ground truth; the
identity test (``test_qualcomm_hexagon_f_a3_3_fixture.py``) refuses any drift.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from helion._compiler.qualcomm import pack_format as pf  # noqa: E402

MODEL_ID = "openai-community/gpt2"
MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
WEIGHT_STATE_KEY = "transformer.h.0.mlp.c_fc.weight"
BIAS_STATE_KEY = "transformer.h.0.mlp.c_fc.bias"
PROMPT = "The DSP runs the projections."
K_BLOCK = pf.K_BLOCK  # 256
_LAYOUT = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1
_M, _K, _N = 1, 768, 3072


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _file_sha(p: Path) -> str:
    return _sha(p.read_bytes())


def _materialize() -> dict:
    """Run the real model + frozen torchao recipe; return blob/bias/envelope
    bytes and the derived arrays for provenance."""
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    from torchao.quantization import (
        Int8DynamicActivationIntxWeightConfig, quantize_)
    from torchao.quantization.granularity import PerGroup
    from torchao.quantization.quant_primitives import (
        MappingType, choose_qparams_affine, quantize_affine)

    model = GPT2LMHeadModel.from_pretrained(MODEL_ID).eval()
    tok = GPT2TokenizerFast.from_pretrained(MODEL_ID)
    blk = model.transformer.h[0]
    w_kn = blk.mlp.c_fc.weight.detach()
    bias = blk.mlp.c_fc.bias.detach()

    grab: dict = {}
    h = blk.mlp.c_fc.register_forward_pre_hook(
        lambda m, i: grab.__setitem__("x", i[0].detach()))
    with torch.no_grad():
        model(tok([PROMPT], return_tensors="pt").input_ids)
    h.remove()
    x1 = grab["x"][0][-1:].contiguous()  # [1,768] last-token activation

    # weight quant: int8 PerGroup(256) SYMMETRIC.
    lin = torch.nn.Linear(_K, _N, bias=False)
    with torch.no_grad():
        lin.weight.copy_(w_kn.t())
    holder = torch.nn.Sequential(lin)
    quantize_(holder, Int8DynamicActivationIntxWeightConfig(
        weight_dtype=torch.int8, weight_granularity=PerGroup(K_BLOCK),
        weight_mapping_type=MappingType.SYMMETRIC,
        act_mapping_type=MappingType.ASYMMETRIC))
    qw = holder[0].weight
    w_logical = qw.qdata.detach().to(torch.int64).t().contiguous().numpy()
    wscale = qw.scale.detach().t().contiguous().numpy().astype(np.float32)

    # activation quant: ASYMMETRIC int8 -> u8 (+128).
    bs = (1, x1.shape[1])
    sc, zp = choose_qparams_affine(
        x1, MappingType.ASYMMETRIC, bs, torch.int8, -128, 127)
    q = quantize_affine(x1, bs, sc, zp, torch.int8, -128, 127)
    qi = q.to(torch.int64).numpy()
    a_u8 = (qi + 128).astype(np.uint8)
    ascale = sc.reshape(-1).numpy().astype(np.float32)
    zp_u8 = (zp.reshape(-1).numpy() + 128).astype(np.int32)
    biasn = bias.numpy().astype(np.float32)

    blob = pf.build_blob(
        torch.from_numpy(w_logical.astype(np.int8)),
        torch.from_numpy(wscale), _LAYOUT)
    envelope = (a_u8.tobytes() + zp_u8.astype(np.int32).tobytes()
                + ascale.astype(np.float32).tobytes())
    return {
        "blob": bytes(blob), "bias": biasn.tobytes(), "envelope": envelope,
    }


def _git_head(repo: Path) -> str | None:
    r = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def _checkpoint_path() -> Path:
    base = Path.home() / ".cache/huggingface/hub"
    snap = (base / f"models--{MODEL_ID.replace('/', '--')}"
            / "snapshots" / MODEL_REVISION)
    return snap / "model.safetensors"


def main() -> None:
    mat = _materialize()
    (HERE / "cfc_blob.bin").write_bytes(mat["blob"])
    (HERE / "cfc_bias.bin").write_bytes(mat["bias"])
    (HERE / "cfc_envelope.bin").write_bytes(mat["envelope"])

    repo = HERE.parent.parent
    ckpt = _checkpoint_path()
    manifest = {
        "note": ("Phase F-A3 real GPT-2 layer-0 mlp.c_fc Q8 residency material. "
                 "Bytes are opaque; reconstructible via generate.py from the "
                 "cached checkpoint + the frozen torchao recipe + pack_format."),
        "schema": "phase_f.a3.fixture.v1",
        "model_case": "gpt2.layer0.mlp.c_fc",
        "shape": {"M": _M, "K": _K, "N": _N, "k_block": K_BLOCK},
        "layout_name": "LAYOUT_HELION_Q8X4X2_KBLOCK_V1",
        "prompt": PROMPT,
        "files": {
            "blob": "cfc_blob.bin", "bias": "cfc_bias.bin",
            "envelope": "cfc_envelope.bin",
        },
        "nbytes": {
            "blob": len(mat["blob"]), "bias": len(mat["bias"]),
            "envelope": len(mat["envelope"]),
        },
        "sha256": {
            "blob": _sha(mat["blob"]),
            "bias": _sha(mat["bias"]),
            "envelope": _sha(mat["envelope"]),
            "pre_bias":
                "fa00950724fb110b0701f2ad7aa1ece51ef2c464abef1d2f0b21c015e26353fe",
            "final":
                "6c26bf5a9db3bfcdf380d4aec901242301acc86f287779135db1164765cfc00c",
        },
        "provenance": {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "checkpoint_sha256": _file_sha(ckpt) if ckpt.exists() else None,
            "weight_state_key": WEIGHT_STATE_KEY,
            "bias_state_key": BIAS_STATE_KEY,
            "helion_commit": _git_head(repo),
            "helion_pack_format_sha256": _file_sha(
                repo / "helion/_compiler/qualcomm/pack_format.py"),
            "helion_weight_pack_sha256": _file_sha(
                repo / "helion/_compiler/qualcomm/weight_pack.py"),
            "resident_q8_ref_sha256": _file_sha(
                repo / "helion/_compiler/qualcomm/device/resident_q8_ref.py"),
        },
    }
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("wrote fixture:", {k: manifest["sha256"][k]
                             for k in ("blob", "bias", "envelope")})


if __name__ == "__main__":
    main()
