"""Phase F-A4.1: host source of truth for the full GPT-2 layer-0 MLP thin-slice
resident chain (7 kernels, resident ABI v3, F-B5.2 single-value contract d80b137d).

Adds four new numeric contracts on top of the frozen F-A3 513/514:

* ``resident_gelu_new`` (mode 515, ``f_a4_gelu_new_f32``): GELU-new tanh
  approximation, fp32 elementwise. Formula ``0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))``,
  computed fp64 then cast fp32. Frozen joint predicate: max_abs ≤ 2e-3 AND
  max_rel ≤ 2e-3 AND max_ulp ≤ 4 vs the fp64-derived golden.
* ``resident_requant_u8`` (mode 516, ``f_a4_requant_u8``): requant fp32[1,N]
  → u8[1,N] + (azp int32, ascale fp32), torchao asymmetric per-token(1,N),
  int8[-128,127] → u8 via +128. Frozen qparams (F-B5.2): azp_s8 = -116,
  ascale = 0.01462831161916256.
* ``resident_cproj_q8_projection`` (mode 517, ``f_a4_cproj_q8_projection_m1``):
  c_proj resident Q8 fused projection, K=3072 / N=768 / D=12. Reuses the frozen
  Q8 numeric core (D ascending, int64 partial, separate fp32 mul/add, ascale
  once) but carries its OWN kernel-id/mode/build identity (NOT mode 513).
* ``resident_residual_add`` (mode 519, ``f_a4_residual_add_f32``): residual
  add fp32 tensor-tensor, ``out[m,n] = x[m,n] + proj[m,n]``, op-by-op fp32.

Mode 514 ``resident_bias_add`` (shape-generic) is REUSED for the c_proj bias-add
at N=768; no new bias kernel. Mode 518 is DELETED by F-B5.2 and never bound.

The reference reproduces all seven boundaries from the A-owned GPT-2 checkpoint
(cached HuggingFace ``openai-community/gpt2`` rev 607a30d7, torchao 0.17) and
asserts against B's frozen F-B5.2 goldens as targets. c_fc material reuses the
frozen F-A3 fixture; c_proj weight/bias are generated here and SHA-verified.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch

from .. import pack_format as pf
from . import resident_q8_ref as q8ref

_LAYOUT = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1
_K_BLOCK = pf.K_BLOCK  # 256


def _sha(arr: np.ndarray) -> str:
    """Content SHA: sha256(contiguous-C-order .tobytes()), NOT .npy bytes."""
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes(order="C")).hexdigest()


def resident_gelu_new(x: np.ndarray) -> np.ndarray:
    """Mode 515: GELU-new (tanh approx) fp32 elementwise.

    Formula (F-B5.2 frozen): ``0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))``.
    Computed fp64 then cast fp32 (reference precision). Frozen joint predicate:
    max_abs_err ≤ 2e-3 AND max_rel_err ≤ 2e-3 AND max_ulp ≤ 4 vs the fp64 golden.
    """
    q8ref._refuse_on_board("resident_gelu_new")
    x64 = np.ascontiguousarray(x, dtype=np.float64)
    sqrt_2_over_pi = np.sqrt(2.0 / np.pi)
    y64 = 0.5 * x64 * (1.0 + np.tanh(sqrt_2_over_pi * (x64 + 0.044715 * x64**3)))
    return y64.astype(np.float32)


def resident_requant_u8(x: np.ndarray, *, M: int, N: int) -> tuple[np.ndarray, int, float]:
    """Mode 516: requant fp32[M,N] → u8[M,N] + (azp int32, ascale fp32).

    Torchao asymmetric per-token(M,N) int8[-128,127], u8 carry q_u8 = q_s8 + 128.
    Formula (asymmetric):
      scale = (max(x) - min(x)) / 255
      zp_s8 = round(-128 - min(x)/scale)
      q_s8 = clamp(round(x/scale) + zp_s8, -128, 127)
      q_u8 = q_s8 + 128

    Returns (q_u8 [M,N] uint8, azp_s8 int32 scalar, ascale fp32 scalar).
    F-B5.2 frozen qparams for the gelu_out[1,3072] boundary: azp_s8 = -116,
    ascale = 0.01462831161916256.
    """
    q8ref._refuse_on_board("resident_requant_u8")
    x_flat = np.ascontiguousarray(x, dtype=np.float32).reshape(M, N)
    xmin = x_flat.min()
    xmax = x_flat.max()
    scale = (xmax - xmin) / 255.0
    zp_s8 = int(np.round(-128.0 - xmin / scale))
    q_s8 = np.clip(np.round(x_flat / scale) + zp_s8, -128, 127).astype(np.int8)
    q_u8 = (q_s8.astype(np.int64) + 128).astype(np.uint8)
    return q_u8, zp_s8, np.float32(scale)


def resident_cproj_q8_projection(act_u8: np.ndarray, blob: bytes, in2: bytes, *,
                                  M: int, N: int, K: int) -> np.ndarray:
    """Mode 517: c_proj resident Q8 fused projection (K=3072 / N=768 / D=12).

    Reuses the frozen Q8 numeric core (D ascending, int64 partial + zp correction,
    separate fp32 mul/add, ascale once) but carries its OWN kernel-id/mode/build
    identity (NOT mode 513 c_fc). The packed blob layout is HELION_Q8X4X2_KBLOCK_V1
    with K_BLOCK=256 → D=K/256=12 groups.
    """
    q8ref._refuse_on_board("resident_cproj_q8_projection")
    # Delegate to the frozen Q8 projection core — the numeric contract is identical,
    # only the shape (K=3072, N=768) and identity differ.
    return q8ref.resident_q8_projection(act_u8, blob, in2, M=M, N=N, K=K)


def resident_residual_add(x: np.ndarray, proj: np.ndarray) -> np.ndarray:
    """Mode 519: residual add fp32 tensor-tensor, out = x + proj, op-by-op fp32."""
    q8ref._refuse_on_board("resident_residual_add")
    x_f32 = np.ascontiguousarray(x, dtype=np.float32)
    proj_f32 = np.ascontiguousarray(proj, dtype=np.float32)
    return (x_f32 + proj_f32).astype(np.float32)


# ---- c_proj material generation (A-owned checkpoint, bit-exact vs B frozen SHAs) ----


def generate_cproj_material_and_goldens(model_id: str = "openai-community/gpt2",
                                        model_revision: str = "607a30d783dfa663caf39e06633721c8d4cfcd7e",
                                        prompt: str = "The DSP runs the projections.",
                                        verify_against_b_freeze: bool = True):
    """Generate c_proj weight/bias + all 7 boundary goldens from the A-owned checkpoint.

    Reproduces B's F-B5.2 frozen material/goldens (d80b137d) from the cached
    HuggingFace GPT-2 checkpoint + torchao, with NO Worker-B branch dependency.
    Asserts all goldens match B's frozen SHAs if ``verify_against_b_freeze=True``.

    Returns a dict with keys:
      - cproj_blob (bytes), cproj_bias/wscale/w_logical (bytes)
      - x_ln2_out, residual_in (fp32 [1,768] np arrays, the two logical inputs)
      - cfc_pre_bias, cfc_final, gelu_out, cproj_act_u8, cproj_pre_bias,
        cproj_final, residual_out (the seven boundary np arrays)
      - requant_azp_s8 (int), requant_ascale (float)
      - sha256 (dict of all content SHAs)
    """
    from pathlib import Path

    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    from torchao.quantization import Int8DynamicActivationIntxWeightConfig, quantize_
    from torchao.quantization.granularity import PerGroup
    from torchao.quantization.quant_primitives import MappingType

    # ---- c_fc stage: consume the FROZEN, A-owned F-A3 fixture (bit-exact vs
    # cfc_pre_bias fa009507.../cfc_final 6c26bf5a...). Recomputing the c_fc quant
    # fresh diverges subtly from the committed material, so we read the frozen
    # bytes and drive the same 513/514 oracle the F-A3 driver uses. ----
    fx = Path(__file__).resolve().parents[4] / "test/qualcomm_f_a3_fixtures"
    cfc_envelope = (fx / "cfc_envelope.bin").read_bytes()  # 776B: act_u8 + azp + ascale
    cfc_blob = (fx / "cfc_blob.bin").read_bytes()
    bias_cfc = np.frombuffer((fx / "cfc_bias.bin").read_bytes(), dtype=np.float32)
    cfc_act_u8 = np.frombuffer(cfc_envelope[:768], dtype=np.uint8)
    cfc_qparam = cfc_envelope[768:776]  # azp int32[1] + ascale fp32[1]

    # c_fc chain: 513 projection → 514 bias
    cfc_pre_bias = q8ref.resident_q8_projection(cfc_act_u8, cfc_blob, cfc_qparam,
                                                 M=1, N=3072, K=768)
    cfc_final = q8ref.resident_bias_add(cfc_pre_bias, bias_cfc)

    # ---- model is needed only for the two logical inputs (x_ln2_out golden +
    # residual_in, consumed at the residual add) and the c_proj weight/bias. ----
    model = GPT2LMHeadModel.from_pretrained(model_id, revision=model_revision).eval()
    tok = GPT2TokenizerFast.from_pretrained(model_id)
    blk = model.transformer.h[0]

    grab: dict = {}
    def _pre_ln2(m, i):
        grab["residual_in"] = i[0].detach()
    def _post_ln2(m, i, o):
        grab["x_ln2_out"] = o.detach()

    h_ln2 = blk.ln_2.register_forward_pre_hook(_pre_ln2)
    h_ln2_post = blk.ln_2.register_forward_hook(_post_ln2)

    with torch.no_grad():
        model(tok([prompt], return_tensors="pt").input_ids)

    h_ln2.remove()
    h_ln2_post.remove()

    x_ln2_out = grab["x_ln2_out"][0][-1:].contiguous().numpy().astype(np.float32)
    residual_in = grab["residual_in"][0][-1:].contiguous().numpy().astype(np.float32)

    # 515 GELU
    gelu_out = resident_gelu_new(cfc_final)

    # 516 requant
    cproj_act_u8, requant_azp_s8, requant_ascale = resident_requant_u8(
        gelu_out, M=1, N=3072)

    # Quantize c_proj weight/bias (same recipe, K=3072 N=768 D=12)
    w_cproj_kn = blk.mlp.c_proj.weight.detach()
    bias_cproj = blk.mlp.c_proj.bias.detach().numpy().astype(np.float32)
    lin_cproj = torch.nn.Linear(3072, 768, bias=False)
    with torch.no_grad():
        lin_cproj.weight.copy_(w_cproj_kn.t())
    holder_cproj = torch.nn.Sequential(lin_cproj)
    quantize_(holder_cproj, Int8DynamicActivationIntxWeightConfig(
        weight_dtype=torch.int8, weight_granularity=PerGroup(_K_BLOCK),
        weight_mapping_type=MappingType.SYMMETRIC,
        act_mapping_type=MappingType.ASYMMETRIC))
    qw_cproj = holder_cproj[0].weight
    w_cproj_logical = qw_cproj.qdata.detach().to(torch.int64).t().contiguous().numpy().astype(np.int8)
    wscale_cproj = qw_cproj.scale.detach().t().contiguous().numpy().astype(np.float32)
    cproj_blob = bytes(pf.build_blob(
        torch.from_numpy(w_cproj_logical), torch.from_numpy(wscale_cproj), _LAYOUT))

    # c_proj activation qparam from requant output. The qparam record carries the
    # zero-point in the U8 DOMAIN (zp_s8 + 128), matching the u8 activation and the
    # frozen F-A3 c_fc envelope convention (fixture generate.py packs zp_u8, and the
    # projection core's correction raw_u8_dot - azp*sumw expects the u8-domain zp).
    # resident_requant_u8 returns azp in the s8 domain (B-freeze value -116), so the
    # record adds 128 -> 12. Passing the raw s8 zp here diverges from B's golden.
    cproj_azp_u8 = int(requant_azp_s8) + 128
    cproj_qparam = np.array([cproj_azp_u8], dtype=np.int32).tobytes() + np.array([requant_ascale], dtype=np.float32).tobytes()

    # 517 c_proj projection → 514 c_proj bias
    cproj_pre_bias = resident_cproj_q8_projection(cproj_act_u8, cproj_blob, cproj_qparam,
                                                   M=1, N=768, K=3072)
    cproj_final = q8ref.resident_bias_add(cproj_pre_bias, bias_cproj)

    # 519 residual add
    residual_out = resident_residual_add(residual_in, cproj_final)

    result = {
        "cproj_blob": cproj_blob,
        "cproj_bias": bias_cproj.tobytes(),
        "cproj_wscale": wscale_cproj.tobytes(),
        "cproj_w_logical": w_cproj_logical.tobytes(),
        "x_ln2_out": x_ln2_out,
        "residual_in": residual_in,
        "cfc_pre_bias": cfc_pre_bias,
        "cfc_final": cfc_final,
        "gelu_out": gelu_out,
        "cproj_act_u8": cproj_act_u8,
        "cproj_pre_bias": cproj_pre_bias,
        "cproj_final": cproj_final,
        "residual_out": residual_out,
        "requant_azp_s8": requant_azp_s8,
        "requant_ascale": requant_ascale,
        "sha256": {
            "cproj_blob": _sha(np.frombuffer(cproj_blob, dtype=np.uint8)),
            "cproj_bias": _sha(bias_cproj),
            "cproj_wscale": _sha(wscale_cproj),
            "cproj_w_logical": _sha(w_cproj_logical),
            "x_ln2_out": _sha(x_ln2_out),
            "residual_in": _sha(residual_in),
            "cfc_pre_bias": _sha(cfc_pre_bias),
            "cfc_final": _sha(cfc_final),
            "gelu_out": _sha(gelu_out),
            "cproj_act_u8": _sha(cproj_act_u8),
            "cproj_pre_bias": _sha(cproj_pre_bias),
            "cproj_final": _sha(cproj_final),
            "residual_out": _sha(residual_out),
        },
    }

    if verify_against_b_freeze:
        # F-B5.2 frozen goldens (d80b137d, Worker-B freeze in separate worktree)
        B_FREEZE = {
            "cproj_blob": "985bec1037f0b4c30fc389bd3f3ffc43901fa22a4ee2e4399c454624c4ddf71d",
            "cproj_bias": "10a0e86f0d29a95ba16fa1a2cf5cca3ccc9b8c5cc21e82ed3169f40101e459be",
            "cproj_wscale": "7879c000f28be825888673eec24c306ee9d9507fc07ae71902eb9de3e9058ccc",
            "cproj_w_logical": "2d2a3cb262bd1676aa7556a313b5c73e7d34e3f9cd45617aef29ffc687041476",
            "x_ln2_out": "5f84fb701b12f45a67c8dea7d9614ee7e4d3aa001a3c1c948029c3b68bc6132e",
            "residual_in": "64797fadb4c246500373b085075f342b9b32430e2bb0172a1cd931a3eb214b9b",
            "cfc_pre_bias": "fa00950724fb110b0701f2ad7aa1ece51ef2c464abef1d2f0b21c015e26353fe",
            "cfc_final": "6c26bf5a9db3bfcdf380d4aec901242301acc86f287779135db1164765cfc00c",
            "gelu_out": "9672196e2d8087e88808c657c5d3261dba90611727184e82fa8fe91cdb7d7957",
            "cproj_act_u8": "4794824e30d3e15a08e560bcab1021ec891268164326401db9eec83fefa01de3",
            "cproj_pre_bias": "88c36ac1ef56a30ae2073d683bde20f09c80c98d1b1d7c0e5ab13c0899c3d6d3",
            "cproj_final": "7593b77626da616dc5a555d57105c23ec4bae4a2da83dfdcae3a733a1d7bdff4",
            "residual_out": "fed2f5f4e98ed215f7edf221048434612e0e2c514212cf421f18d2d670575ecc",
        }
        # Frozen requant qparams (F-B5.2, FB5_FREEZE.json:91-94)
        B_FREEZE_REQUANT_AZP_S8 = -116
        B_FREEZE_REQUANT_ASCALE = 0.01462831161916256

        for key, expected in B_FREEZE.items():
            actual = result["sha256"][key]
            if actual != expected:
                raise AssertionError(
                    f"Golden SHA mismatch for {key}:\n"
                    f"  expected (B freeze): {expected}\n"
                    f"  actual (A-owned):    {actual}"
                )

        if requant_azp_s8 != B_FREEZE_REQUANT_AZP_S8:
            raise AssertionError(
                f"Requant azp_s8 mismatch: expected {B_FREEZE_REQUANT_AZP_S8}, got {requant_azp_s8}"
            )
        if not np.isclose(requant_ascale, B_FREEZE_REQUANT_ASCALE, rtol=0, atol=1e-15):
            raise AssertionError(
                f"Requant ascale mismatch: expected {B_FREEZE_REQUANT_ASCALE}, got {requant_ascale}"
            )

    return result
