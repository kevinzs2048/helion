"""Phase F-A5.1: host source of truth for the GPT-2 layer-0 M=1 attention + KV
residency thin-slice (resident ABI v3, F-B6 single-value contract
72a8edb78dd0023310fbc1b64e7c62b6648a1229).

Adds seven NEW numeric contracts on top of the frozen F-A3/F-A4 identities. The
frozen ten-invoke order is:

    520 c_attn Q8 proj -> 514 c_attn bias -> 521 KV append+read -> 522 QK^T*scale
      -> 523 causal fp32 softmax -> 524 V-aggregate -> 526 ctx->u8 requant
      -> 525 attn c_proj Q8 proj -> 514 c_proj bias (REUSE) -> 519 residual-add

* ``resident_c_attn_q8_projection`` (mode 520, ``f_a5_c_attn_q8_projection_m1``):
  c_attn resident Q8 fused projection, K=768 / N=2304 / D=3. Reuses the frozen
  Q8 numeric core but carries its OWN kernel-id/mode/identity (NOT 513/517).
* ``resident_kv_append_read`` (mode 521, ``f_a5_kv_append_read``): append the
  decode token's k/v into a fixed-capacity fp32 slab [C,H,d] at ``append_pos``
  (in place, NOT a growing buffer) and return the logical read [T+1,H,d].
* ``resident_qk_scaled`` (mode 522, ``f_a5_qk_scaled``): per-head QK^T * scale
  -> scores [H,M,T+1], fp64 accumulate then cast fp32.
* ``resident_softmax_causal_f32`` (mode 523, ``f_a5_softmax_causal_f32``): causal
  fp32 softmax over the key axis (max-subtract -> exp -> sum-normalise). Causal
  mask is a no-op for M=1 seeing all past keys.
* ``resident_v_aggregate`` (mode 524, ``f_a5_v_aggregate``): probs @ V per head
  -> context [1,H*d], fp64 accumulate then cast fp32.
* ``resident_ctx_requant_u8`` (mode 526, ``f_a5_ctx_requant_u8``): requant the
  fp32 context [1,768] -> u8 + (azp int32, ascale fp32). Reuses the frozen 516
  requant core; a distinct mode/identity because it is a separate invoke.
* ``resident_attn_cproj_q8_projection`` (mode 525,
  ``f_a5_attn_cproj_q8_projection_m1``): attention c_proj resident Q8 projection,
  K=768 / N=768 / D=3. Own identity, distinct from the mlp c_proj (517).

Mode 514 (bias-add) and 519 (residual-add) are SHAPE-GENERIC and are REUSED via
``resident_q8_ref`` / ``resident_mlp_ref``; no new bias/residual kernel-id. Mode
518 stays DELETED and is never bound.

The reference reproduces all 26 F-B6 material/golden SHAs from the A-owned GPT-2
checkpoint (cached HuggingFace ``openai-community/gpt2`` rev 607a30d7, torchao
0.17) with NO Worker-B branch dependency, and asserts them against B's frozen
F-B6 SHAs as targets. Past K/V come from the REAL c_attn forward output; only the
decode token's k/v come from the quantized qkv -- matching the frozen recipe.
"""

from __future__ import annotations

import numpy as np
import torch

from .. import pack_format as pf
from . import resident_mlp_ref as mlpref
from . import resident_q8_ref as q8ref

_LAYOUT = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1
_K_BLOCK = pf.K_BLOCK  # 256

# Complete F-B6 freeze authority. F-A5.1 seg1 cited the abbreviated ``8cb53c7e``;
# F-A5.1.1 re-anchors every authoritative reference to the full 40-hex commit.
FB6_FREEZE_COMMIT = "72a8edb78dd0023310fbc1b64e7c62b6648a1229"

# F-B6 frozen scenario (single-value, commit 72a8edb7). Single-sourced here as
# module constants; the B freeze dir is NOT in A's tree, so nothing is copied.
HEADS = 12
HEAD_DIM = 64
HIDDEN = 768
QKV_FANOUT = 2304
PAST_LEN = 6
KV_CAPACITY = 16
APPEND_POS = 6
DECODE_M = 1
SCALE = float(1.0 / np.sqrt(np.float64(HEAD_DIM)))  # 0.125, config-derived

# The ten frozen invokes, in F-B6 order, keyed by invoke (NOT by mode -- the two
# 514 bias-adds are distinct invokes). Each entry names the operator, its input
# and output roles, and the golden key(s) the mode's boundary output reproduces.
_MODE_OPERATOR_MAP = (
    {"invoke_index": 0, "mode": 520, "operator": "resident_c_attn_q8_projection",
     "input": "cattn_act_u8", "output": "cattn_pre_bias",
     "golden_key": "cattn_pre_bias"},
    {"invoke_index": 1, "mode": 514, "operator": "resident_bias_add",
     "input": "cattn_pre_bias", "output": "qkv", "golden_key": "qkv"},
    {"invoke_index": 2, "mode": 521, "operator": "resident_kv_append_read",
     "input": "qkv", "output": "kv_read",
     "golden_key": ("kv_k_read", "kv_v_read")},
    {"invoke_index": 3, "mode": 522, "operator": "resident_qk_scaled",
     "input": "kv_read", "output": "scores", "golden_key": "scores"},
    {"invoke_index": 4, "mode": 523, "operator": "resident_softmax_causal_f32",
     "input": "scores", "output": "probs", "golden_key": "probs"},
    {"invoke_index": 5, "mode": 524, "operator": "resident_v_aggregate",
     "input": "probs", "output": "ctx", "golden_key": "ctx"},
    {"invoke_index": 6, "mode": 526, "operator": "resident_ctx_requant_u8",
     "input": "ctx", "output": "ctx_act_u8", "golden_key": "ctx_act_u8"},
    {"invoke_index": 7, "mode": 525,
     "operator": "resident_attn_cproj_q8_projection",
     "input": "ctx_act_u8", "output": "cproj_pre_bias",
     "golden_key": "cproj_pre_bias"},
    {"invoke_index": 8, "mode": 514, "operator": "resident_bias_add",
     "input": "cproj_pre_bias", "output": "attn_pre_res",
     "golden_key": "attn_pre_res"},
    {"invoke_index": 9, "mode": 519, "operator": "resident_residual_add",
     "input": "attn_pre_res", "output": "attn_out", "golden_key": "attn_out"},
)


def attention_kv_host_contract() -> dict:
    """The structured attention+KV contract the future device path must satisfy.

    These are CONTRACTS the device path must honour -- NOT claims of observing a
    real fd or real board lifecycle. Every field is derived from the frozen
    F-B6.1 scenario constants (single-sourced above), so the map stays 1:1 with
    the freeze. ``transfer_ledger`` is explicitly a DEFERRED F-A5.2 runtime/pool
    verification item and is never faked as device evidence here.
    """
    itemsize = 4  # float32
    shape = (KV_CAPACITY, HEADS, HEAD_DIM)
    byte_strides = (shape[1] * shape[2] * itemsize, shape[2] * itemsize, itemsize)
    bytes_per_slab = shape[0] * shape[1] * shape[2] * itemsize
    return {
        "freeze_authority": FB6_FREEZE_COMMIT,
        "kv_slab_descriptor": {
            "separate_storage": True,
            "storages": ("k", "v"),
            "offset": 0,
            "shape": shape,
            "byte_strides": byte_strides,
            "dtype": "float32",
            "bytes_per_slab": bytes_per_slab,
            "capacity": KV_CAPACITY,
            "append_pos": APPEND_POS,
            "append_byte_offset": APPEND_POS * byte_strides[0],
        },
        "head_layout": {
            "heads": HEADS,
            "head_dim": HEAD_DIM,
            "qkv": {"shape": (DECODE_M, QKV_FANOUT), "dtype": "float32"},
            "q": {"shape": (HEADS, HEAD_DIM), "dtype": "float32"},
            "k": {"shape": (HEADS, HEAD_DIM), "dtype": "float32"},
            "v": {"shape": (HEADS, HEAD_DIM), "dtype": "float32"},
            "scores": {"shape": (HEADS, DECODE_M, APPEND_POS + 1),
                       "dtype": "float32"},
            "probs": {"shape": (HEADS, DECODE_M, APPEND_POS + 1),
                      "dtype": "float32"},
            "ctx": {"shape": (DECODE_M, HIDDEN), "dtype": "float32"},
        },
        "attention_range": {
            "query_position": APPEND_POS,
            "valid_keys_start": 0,
            "valid_keys_end": APPEND_POS + 1,
            "logical_len_before": APPEND_POS,
            "logical_len_after": APPEND_POS + 1,
            "causal_mask_noop": True,
        },
        "mode_operator_map": tuple(dict(e) for e in _MODE_OPERATOR_MAP),
        "transfer_ledger": {
            "status": "deferred_to_f_a5_2",
            "faked_as_device_evidence": False,
            "observed_on_board": False,
            "note": "H2D/D2H transfer ledger is an F-A5.2 runtime/pool segment "
                    "verification item, not host-reference ground truth.",
        },
    }


def _sha(arr: np.ndarray) -> str:
    """Content SHA: sha256(contiguous-C-order .tobytes()), NOT .npy bytes."""
    return mlpref._sha(arr)


def resident_c_attn_q8_projection(act_u8: np.ndarray, blob: bytes, in2: bytes, *,
                                  M: int, N: int, K: int) -> np.ndarray:
    """Mode 520: c_attn resident Q8 fused projection (K=768 / N=2304 / D=3).

    Reuses the frozen Q8 numeric core; own identity, distinct from 513/517.
    """
    q8ref._refuse_on_board("resident_c_attn_q8_projection")
    return q8ref.resident_q8_projection(act_u8, blob, in2, M=M, N=N, K=K)


def resident_attn_cproj_q8_projection(act_u8: np.ndarray, blob: bytes, in2: bytes,
                                      *, M: int, N: int, K: int) -> np.ndarray:
    """Mode 525: attention c_proj resident Q8 projection (K=768 / N=768 / D=3).

    Reuses the frozen Q8 numeric core; own identity, distinct from 513/517/520.
    """
    q8ref._refuse_on_board("resident_attn_cproj_q8_projection")
    return q8ref.resident_q8_projection(act_u8, blob, in2, M=M, N=N, K=K)


def make_kv_slab(past: np.ndarray) -> np.ndarray:
    """A fixed-capacity fp32 slab [C,H,d] pre-loaded with the past rows only.

    Reserved slots (``past_len``..``capacity-1``) are zero. This is the initial
    slab that is H2D'd once, out of window; the decode token is appended by the
    mode-521 kernel, NOT baked into the input material.
    """
    slab = np.zeros((KV_CAPACITY, HEADS, HEAD_DIM), dtype=np.float32)
    slab[:PAST_LEN] = np.ascontiguousarray(past, dtype=np.float32)
    return slab


def resident_kv_append_read(slab: np.ndarray, new_row: np.ndarray, *,
                            append_pos: int) -> tuple[np.ndarray, np.ndarray]:
    """Mode 521: append ``new_row`` [H,d] into the fixed slab at ``append_pos``
    (in place) and return (updated_slab, read [append_pos+1, H, d]).

    The slab is a fixed-role [C,H,d] buffer, NOT a growing buffer: the write is a
    single-row overwrite, the logical length grows to ``append_pos+1``, and the
    read is the leading logical prefix. Capacity invariant: append_pos < C.
    """
    q8ref._refuse_on_board("resident_kv_append_read")
    if append_pos >= slab.shape[0]:
        raise ValueError(
            f"append_pos {append_pos} exceeds KV capacity {slab.shape[0]}")
    out = np.ascontiguousarray(slab, dtype=np.float32).copy()
    out[append_pos] = np.ascontiguousarray(new_row, dtype=np.float32)
    logical_len = append_pos + 1
    return out, out[:logical_len].copy()


def resident_qk_scaled(q_heads: np.ndarray, k_read: np.ndarray, *,
                       scale: float, return_fp64: bool = False) -> np.ndarray:
    """Mode 522: per-head QK^T * scale -> scores [H, M, T+1].

    ``q_heads`` is [H, d] (M=1 query), ``k_read`` is [T+1, H, d]. fp64 accumulate;
    the mode-522 boundary golden is the fp32 cast. ``return_fp64=True`` yields the
    fp64 accumulator instead -- the softmax (mode 523) consumes the fp64 scores in
    the frozen F-B6 oracle (probs is derived from the pre-cast fp64 scores, while
    the scores golden is the fp32 cast of the same accumulator).
    """
    q8ref._refuse_on_board("resident_qk_scaled")
    h, _d = q_heads.shape
    t1 = k_read.shape[0]
    out_dtype = np.float64 if return_fp64 else np.float32
    scores = np.zeros((h, DECODE_M, t1), dtype=out_dtype)
    for hi in range(h):
        qh = np.ascontiguousarray(q_heads[hi], dtype=np.float64)      # [d]
        kh = np.ascontiguousarray(k_read[:, hi, :], dtype=np.float64)  # [T+1,d]
        sc = (qh @ kh.T) * np.float64(scale)                          # [T+1] fp64
        scores[hi, 0] = sc if return_fp64 else sc.astype(np.float32)
    return scores


def resident_softmax_causal_f32(scores: np.ndarray) -> np.ndarray:
    """Mode 523: causal fp32 softmax over the key axis -> probs [H, M, T+1].

    Standard max-subtract -> exp -> sum-normalise in fp64 then cast fp32. The
    causal mask is a no-op for the M=1 decode token, which attends to all past
    keys 0..T.
    """
    q8ref._refuse_on_board("resident_softmax_causal_f32")
    out = np.zeros_like(scores, dtype=np.float32)
    h, m, _t1 = scores.shape
    for hi in range(h):
        for mi in range(m):
            s = np.ascontiguousarray(scores[hi, mi], dtype=np.float64)
            s = s - s.max()
            e = np.exp(s)
            out[hi, mi] = (e / e.sum()).astype(np.float32)
    return out


def resident_v_aggregate(probs: np.ndarray, v_read: np.ndarray) -> np.ndarray:
    """Mode 524: per-head probs @ V -> context [1, H*d].

    ``probs`` is [H, M, T+1], ``v_read`` is [T+1, H, d]. fp64 accumulate then cast
    fp32; heads are merged in order into the [1, H*d] context row.
    """
    q8ref._refuse_on_board("resident_v_aggregate")
    h, m, _t1 = probs.shape
    d = v_read.shape[2]
    ctx = np.zeros((h, m, d), dtype=np.float32)
    for hi in range(h):
        vh = np.ascontiguousarray(v_read[:, hi, :], dtype=np.float64)  # [T+1,d]
        for mi in range(m):
            pr = np.ascontiguousarray(probs[hi, mi], dtype=np.float64)
            ctx[hi, mi] = (pr @ vh).astype(np.float32)
    return ctx.reshape(m, h * d).astype(np.float32)


def resident_ctx_requant_u8(ctx: np.ndarray, *, M: int, N: int
                            ) -> tuple[np.ndarray, int, float]:
    """Mode 526: requant fp32 context [M,N] -> u8 + (azp int32, ascale fp32).

    Reuses the frozen 516 requant core (asymmetric per-token int8[-128,127] carried
    to u8 via +128); a distinct mode/identity because it is a separate invoke.
    """
    q8ref._refuse_on_board("resident_ctx_requant_u8")
    return mlpref.resident_requant_u8(ctx, M=M, N=N)


# ---- material generation (A-owned checkpoint, bit-exact vs B F-B6 SHAs) ----


def _quantize_weight_blob(w_conv1d: torch.Tensor, K: int, N: int):
    """Quantize a Conv1D weight [K,N] with the frozen torchao recipe (PerGroup
    256, SYMMETRIC weights) and pack the HELION_Q8X4X2_KBLOCK_V1 blob.

    Returns (blob bytes, w_logical int8 [K,N], wscale fp32 [D,N]).
    """
    from torchao.quantization import (
        Int8DynamicActivationIntxWeightConfig, quantize_)
    from torchao.quantization.granularity import PerGroup
    from torchao.quantization.quant_primitives import MappingType

    lin = torch.nn.Linear(K, N, bias=False)
    with torch.no_grad():
        lin.weight.copy_(w_conv1d.t())
    holder = torch.nn.Sequential(lin)
    quantize_(holder, Int8DynamicActivationIntxWeightConfig(
        weight_dtype=torch.int8, weight_granularity=PerGroup(_K_BLOCK),
        weight_mapping_type=MappingType.SYMMETRIC,
        act_mapping_type=MappingType.ASYMMETRIC))
    qw = holder[0].weight
    w_logical = qw.qdata.detach().to(torch.int64).t().contiguous().numpy().astype(
        np.int8)
    wscale = qw.scale.detach().t().contiguous().numpy().astype(np.float32)
    blob = bytes(pf.build_blob(
        torch.from_numpy(w_logical), torch.from_numpy(wscale), _LAYOUT))
    return blob, w_logical, wscale


def _quantize_activation_u8(x_row: np.ndarray, *, K: int):
    """Quantize one fp32 activation row [1,K] to u8 with the frozen torchao
    asymmetric per-token recipe, carried to the u8 domain (+128).

    Returns (a_u8 uint8 [1,K], azp_u8 int, ascale float, qparam bytes). The
    qparam record carries the U8-domain zero-point (zp_s8 + 128): the projection
    core's correction (raw_u8_dot - azp*sumw) expects the u8-domain zp, matching
    the frozen F-A3 c_fc envelope convention and F-A4.1's fix.
    """
    import torchao.quantization.quant_primitives as qp
    from torchao.quantization.quant_primitives import MappingType

    xt = torch.from_numpy(np.ascontiguousarray(x_row, dtype=np.float32)).reshape(
        1, K)
    sc, zp = qp.choose_qparams_affine(
        xt, MappingType.ASYMMETRIC, (1, K), torch.int8, -128, 127)
    q_s8 = qp.quantize_affine(xt, (1, K), sc, zp, torch.int8, -128, 127)
    a_u8 = (q_s8.numpy().astype(np.int64) + 128).astype(np.uint8)
    azp_u8 = int(zp.reshape(-1)[0].item()) + 128
    ascale = float(sc.reshape(-1)[0].item())
    qparam = (np.array([azp_u8], dtype=np.int32).tobytes()
              + np.array([ascale], dtype=np.float32).tobytes())
    return a_u8, azp_u8, ascale, qparam


def generate_attn_material_and_goldens(
        model_id: str = "openai-community/gpt2",
        model_revision: str = "607a30d783dfa663caf39e06633721c8d4cfcd7e",
        prompt: str = "The DSP runs the projections.",
        verify_against_b_freeze: bool = True) -> dict:
    """Reproduce all 26 F-B6 material/golden SHAs from the A-owned checkpoint.

    Drives the full ten-invoke attention+KV chain through the A-side host oracles
    (520/514/521/522/523/524/526/525/514/519) and reproduces B's frozen F-B6
    material/goldens (72a8edb7) with NO Worker-B branch dependency. Asserts every
    SHA + the two requant qparams against the frozen values when
    ``verify_against_b_freeze=True``.

    Returns a dict with the material arrays, boundary goldens, the KV-slab
    initial/read states, the two qparam triples, and a ``sha256`` dict of all 26
    content SHAs.
    """
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    model = GPT2LMHeadModel.from_pretrained(
        model_id, revision=model_revision).eval()
    tok = GPT2TokenizerFast.from_pretrained(model_id)
    cfg = model.config
    blk = model.transformer.h[0]

    # config-derived attention semantics (asserted, NOT guessed)
    assert cfg.n_head == HEADS and cfg.n_embd == HIDDEN
    assert getattr(cfg, "scale_attn_weights", True) is True
    assert getattr(cfg, "scale_attn_by_inverse_layer_idx", False) is False
    assert getattr(cfg, "reorder_and_upcast_attn", False) is False

    # one real forward: residual-in, ln_1 out, and the real fp32 c_attn output
    grab: dict = {}
    h1 = blk.ln_1.register_forward_pre_hook(
        lambda m, i: grab.__setitem__("residual_in", i[0].detach()))
    h2 = blk.ln_1.register_forward_hook(
        lambda m, i, o: grab.__setitem__("ln1_out", o.detach()))
    h3 = blk.attn.c_attn.register_forward_hook(
        lambda m, i, o: grab.__setitem__("cattn_out", o.detach()))
    with torch.no_grad():
        ids = tok([prompt], return_tensors="pt").input_ids
        model(ids)
    h1.remove()
    h2.remove()
    h3.remove()

    seq_len = int(ids.shape[1])
    assert seq_len == PAST_LEN + DECODE_M, (seq_len, PAST_LEN, DECODE_M)

    residual_in = grab["residual_in"][0][APPEND_POS:APPEND_POS + 1] \
        .contiguous().numpy().astype(np.float32)                     # [1,768]
    ln1_out = grab["ln1_out"][0][APPEND_POS:APPEND_POS + 1] \
        .contiguous().numpy().astype(np.float32)                     # [1,768]

    cattn_out = grab["cattn_out"][0].numpy().astype(np.float32)      # [seq,2304]
    hf_k = cattn_out[:, HIDDEN:2 * HIDDEN]                           # [seq,768]
    hf_v = cattn_out[:, 2 * HIDDEN:3 * HIDDEN]
    past_k = hf_k[:PAST_LEN].reshape(PAST_LEN, HEADS, HEAD_DIM)      # [6,12,64]
    past_v = hf_v[:PAST_LEN].reshape(PAST_LEN, HEADS, HEAD_DIM)

    # quantize c_attn (K768/N2304) and attn c_proj (K768/N768) weights + c_attn act
    bias_cattn = blk.attn.c_attn.bias.detach().numpy().astype(np.float32)
    cattn_blob, cattn_wl, cattn_ws = _quantize_weight_blob(
        blk.attn.c_attn.weight.detach(), HIDDEN, QKV_FANOUT)
    cattn_act_u8, cattn_azp_u8, cattn_ascale, cattn_qparam = \
        _quantize_activation_u8(ln1_out, K=HIDDEN)

    bias_cproj = blk.attn.c_proj.bias.detach().numpy().astype(np.float32)
    cproj_blob, cproj_wl, cproj_ws = _quantize_weight_blob(
        blk.attn.c_proj.weight.detach(), HIDDEN, HIDDEN)

    return _run_attn_chain(
        residual_in=residual_in, ln1_out=ln1_out, past_k=past_k, past_v=past_v,
        bias_cattn=bias_cattn, cattn_blob=cattn_blob, cattn_wl=cattn_wl,
        cattn_ws=cattn_ws, cattn_act_u8=cattn_act_u8, cattn_azp_u8=cattn_azp_u8,
        cattn_ascale=cattn_ascale, cattn_qparam=cattn_qparam,
        bias_cproj=bias_cproj, cproj_blob=cproj_blob, cproj_wl=cproj_wl,
        cproj_ws=cproj_ws, verify_against_b_freeze=verify_against_b_freeze)


def _run_attn_chain(*, residual_in, ln1_out, past_k, past_v, bias_cattn,
                    cattn_blob, cattn_wl, cattn_ws, cattn_act_u8, cattn_azp_u8,
                    cattn_ascale, cattn_qparam, bias_cproj, cproj_blob, cproj_wl,
                    cproj_ws, verify_against_b_freeze):
    """Drive the ten-invoke chain over the host oracles and assemble the SHAs."""
    # 520 c_attn projection -> pre_bias [1,2304]
    cattn_pre_bias = resident_c_attn_q8_projection(
        cattn_act_u8, cattn_blob, cattn_qparam, M=1, N=QKV_FANOUT, K=HIDDEN)
    # 514 c_attn bias-add (REUSE) -> qkv [1,2304]
    qkv = q8ref.resident_bias_add(cattn_pre_bias, bias_cattn)

    # head split (views, no mode)
    q_heads = qkv[0, 0:HIDDEN].reshape(HEADS, HEAD_DIM).astype(np.float32)
    k_new = qkv[0, HIDDEN:2 * HIDDEN].reshape(HEADS, HEAD_DIM).astype(np.float32)
    v_new = qkv[0, 2 * HIDDEN:3 * HIDDEN].reshape(HEADS, HEAD_DIM).astype(np.float32)

    # 521 KV append + read: fixed-capacity fp32 slabs [16,12,64]
    k_slab_init = make_kv_slab(past_k)
    v_slab_init = make_kv_slab(past_v)
    _k_slab, k_read = resident_kv_append_read(k_slab_init, k_new, append_pos=APPEND_POS)
    _v_slab, v_read = resident_kv_append_read(v_slab_init, v_new, append_pos=APPEND_POS)

    # 522 QK^T*scale -> 523 softmax -> 524 V-agg
    scores = resident_qk_scaled(q_heads, k_read, scale=SCALE)  # fp32 boundary golden
    # The softmax (523) consumes the fp64 QK^T accumulator, matching the frozen
    # F-B6 oracle: probs is the softmax of the pre-cast fp64 scores, while the
    # scores golden above is the fp32 cast of the SAME accumulator.
    scores_fp64 = resident_qk_scaled(q_heads, k_read, scale=SCALE, return_fp64=True)
    probs = resident_softmax_causal_f32(scores_fp64)
    ctx = resident_v_aggregate(probs, v_read)                        # [1,768]

    # 526 ctx requant -> u8 activation for attn c_proj
    ctx_act_u8, ctx_azp_s8, ctx_ascale = resident_ctx_requant_u8(ctx, M=1, N=HIDDEN)
    ctx_azp_u8 = int(ctx_azp_s8) + 128
    ctx_qparam = (np.array([ctx_azp_u8], dtype=np.int32).tobytes()
                  + np.array([ctx_ascale], dtype=np.float32).tobytes())

    # 525 attn c_proj projection -> 514 c_proj bias (REUSE) -> 519 residual (REUSE)
    cproj_pre_bias = resident_attn_cproj_q8_projection(
        ctx_act_u8, cproj_blob, ctx_qparam, M=1, N=HIDDEN, K=HIDDEN)
    attn_pre_res = q8ref.resident_bias_add(cproj_pre_bias, bias_cproj)
    attn_out = mlpref.resident_residual_add(residual_in, attn_pre_res)

    sha = {
        "residual_in": _sha(residual_in),
        "ln1_out": _sha(ln1_out),
        "cattn_blob": _sha(np.frombuffer(cattn_blob, dtype=np.uint8)),
        "cattn_bias": _sha(bias_cattn),
        "cattn_wscale": _sha(cattn_ws),
        "cattn_w_logical": _sha(cattn_wl),
        "cproj_blob": _sha(np.frombuffer(cproj_blob, dtype=np.uint8)),
        "cproj_bias": _sha(bias_cproj),
        "cproj_wscale": _sha(cproj_ws),
        "cproj_w_logical": _sha(cproj_wl),
        "cattn_act_u8": _sha(cattn_act_u8),
        "cattn_qparam": _sha(np.frombuffer(cattn_qparam, dtype=np.uint8)),
        "ctx_act_u8": _sha(ctx_act_u8),
        "cattn_pre_bias": _sha(cattn_pre_bias),
        "qkv": _sha(qkv),
        "scores": _sha(scores),
        "probs": _sha(probs),
        "ctx": _sha(ctx),
        "cproj_pre_bias": _sha(cproj_pre_bias),
        "attn_pre_res": _sha(attn_pre_res),
        "attn_out": _sha(attn_out),
        "kv_k_read": _sha(k_read),
        "kv_v_read": _sha(v_read),
        "k_slab_init": _sha(k_slab_init),
        "v_slab_init": _sha(v_slab_init),
    }

    result = {
        "residual_in": residual_in, "ln1_out": ln1_out,
        "cattn_blob": cattn_blob, "cattn_bias": bias_cattn,
        "cattn_wscale": cattn_ws, "cattn_w_logical": cattn_wl,
        "cproj_blob": cproj_blob, "cproj_bias": bias_cproj,
        "cproj_wscale": cproj_ws, "cproj_w_logical": cproj_wl,
        "cattn_act_u8": cattn_act_u8, "cattn_qparam": cattn_qparam,
        "cattn_azp_u8": cattn_azp_u8, "cattn_ascale": cattn_ascale,
        "ctx_act_u8": ctx_act_u8, "ctx_qparam": ctx_qparam,
        "ctx_azp_u8": ctx_azp_u8, "ctx_ascale": ctx_ascale,
        "cattn_pre_bias": cattn_pre_bias, "qkv": qkv, "scores": scores,
        "probs": probs, "ctx": ctx, "cproj_pre_bias": cproj_pre_bias,
        "attn_pre_res": attn_pre_res, "attn_out": attn_out,
        "kv_k_read": k_read, "kv_v_read": v_read,
        "k_slab_init": k_slab_init, "v_slab_init": v_slab_init,
        "logical_len_after": APPEND_POS + 1,
        "sha256": sha,
    }

    if verify_against_b_freeze:
        _verify_b_freeze(result)
    return result


# F-B6 frozen material/goldens (commit 72a8edb7, Worker-B freeze in a separate
# worktree). Single-sourced here as target constants; the B freeze dir is NOT in
# A's tree, so these are recomputation targets, never a copied dependency.
_B_FREEZE_SHA = {
    # s1 real-model material
    "residual_in": "428e5a205c715c08ccf8579d2b43ee471c9e45325304b6e78b98387c2bb21039",
    "ln1_out": "879c260a6b960135210821e1a2f3c7b4447b6a88576e2eaa909135eca8300d54",
    "cattn_blob": "15aef0974f9d723cb72ae8e018889a770b508af6e0d039ff9d668a338eb9bd6a",
    "cattn_bias": "ef36c6f4fcc7f15fdb5882316834dc7e304ae5f9e8ae32673108c6efa441f787",
    "cattn_wscale": "32ef7f52f15e14788e0f82f2a4b4cc4cf601e5f6b2b862e600bf1e16789720f5",
    "cattn_w_logical": "49403e7fba2d42ed04b692a8853678cdd5ab70f31ab7f299ad41894512898a9c",
    "cproj_blob": "c587c43202c2d9d8053b442a1b295585f27bb30470d7c731ae4d30610189b30e",
    "cproj_bias": "52c55de1fa9685a50e5bd91c5741fc9ad80c03671c1eec71d92010194140e9a7",
    "cproj_wscale": "11286f7995aaba8f1b81afed5df365dc8395082eeaae9282e59fb9307535f4f5",
    "cproj_w_logical": "229bb2009b551f87b39ac20ab67ae71228d4bb669e19727862b7429a1d234af8",
    "cattn_act_u8": "7f601d4c5ca04291231005f13be8946e984ce744cf56d7fc563476a6fad80717",
    "cattn_qparam": "607844c01a3a84a351791f74d1f0e9a8d9932803d50059c919f760eae4af3681",
    # s2 numeric-chain goldens
    "ctx_act_u8": "62518ff24f2db5576d76f5b64dbe5050a9111411529a180850be88b066c509b0",
    "cattn_pre_bias": "b29c0c0f19c300ad3f464f12fb0c52217a3d405a785ecb9dfc12deccee0af601",
    "qkv": "21b998edba63d3328610f6225eae594e41b3a65285d6edfe4f15ef89a0d4ccba",
    "scores": "438f89cd5ac53b1b938c50401434445e40c71af0bc4c60e81c147f131e401ae5",
    "probs": "46923aee5ca8dd4daa124a3dc92c889f33d7a683a222b3500e94c841dcf92e4d",
    "ctx": "898ff345a53989ebcd180067401f5b246ce62aabefdd3ed91259093e308df701",
    "cproj_pre_bias": "f4c77516d340bc3fc21cbff69f8804a83dd49c314f5f8b085057c17469aa1c11",
    "attn_pre_res": "4d1aeebefbcc5a16a60d70555d1a639d79d1c0373428e05fa03903a8e4f6ed91",
    "attn_out": "e2de63181fe2bd4ec94e7d03f51167c040912d32a703d8f54e27125c73064f6e",
    "kv_k_read": "c0b158b55002edac84bc69d836dfe078885d49febef49deb5884ba175f31f265",
    "kv_v_read": "f489377b19549558e5c198f2f796695a7b59e33b7a0c0a4fce41b8c75eaec831",
    # s3b KV slab lifecycle
    "k_slab_init": "da47c6675dd3bd1c225732eaf2f3dbb87bd459ef7a13057899199ececcd64c5f",
    "v_slab_init": "8fd367b36710785f11cc6df8ad9817ae0b5dc49d130591d2e4633ef941ee9047",
}
# Frozen requant qparams (F-B6 FB6_FREEZE.json)
_B_FREEZE_CATTN_AZP_U8 = 110
_B_FREEZE_CATTN_ASCALE = 0.0046742158010602
_B_FREEZE_CTX_AZP_U8 = 80
_B_FREEZE_CTX_ASCALE = 0.007384728640317917


def _verify_b_freeze(result: dict) -> None:
    """Assert every reproduced SHA + the two requant qparams match F-B6."""
    for key, expected in _B_FREEZE_SHA.items():
        actual = result["sha256"][key]
        if actual != expected:
            raise AssertionError(
                f"F-B6 golden SHA mismatch for {key}:\n"
                f"  expected (B freeze 72a8edb7): {expected}\n"
                f"  actual (A-owned):             {actual}")
    if result["cattn_azp_u8"] != _B_FREEZE_CATTN_AZP_U8:
        raise AssertionError(
            f"c_attn azp_u8 mismatch: expected {_B_FREEZE_CATTN_AZP_U8}, "
            f"got {result['cattn_azp_u8']}")
    if not np.isclose(result["cattn_ascale"], _B_FREEZE_CATTN_ASCALE,
                      rtol=0, atol=1e-12):
        raise AssertionError(
            f"c_attn ascale mismatch: expected {_B_FREEZE_CATTN_ASCALE}, "
            f"got {result['cattn_ascale']}")
    if result["ctx_azp_u8"] != _B_FREEZE_CTX_AZP_U8:
        raise AssertionError(
            f"ctx azp_u8 mismatch: expected {_B_FREEZE_CTX_AZP_U8}, "
            f"got {result['ctx_azp_u8']}")
    if not np.isclose(result["ctx_ascale"], _B_FREEZE_CTX_ASCALE,
                      rtol=0, atol=1e-12):
        raise AssertionError(
            f"ctx ascale mismatch: expected {_B_FREEZE_CTX_ASCALE}, "
            f"got {result['ctx_ascale']}")
