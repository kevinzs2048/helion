"""Phase F-A6.1: host source of truth for the full GPT-2 layer-0 block decode
(F-B7 single-value contract, frozen commit
``470fc8c95b58afc63abbc05e428ae62791627224``).

Joins the accepted attention (F-A5) and MLP (F-A4) slices into ONE transformer
block decode, adding the two new glue kernels (528 LayerNorm, 527 LN requant).
The frozen 21-invoke order (F-B7) is:

    528 ln_1 -> 527 requant -> [520 514 521 522 523 524 526 525 514 519]
      -> 528 ln_2 -> 527 requant -> [513 514 515 516 517 514 519]

Block residual structure (GPT-2):

    x1 = x0 + attn(ln_1(x0))       # attn_out: BOTH the ln_2 input AND the MLP
                                   #   residual addend (519 #1)
    x2 = x1 + mlp(ln_2(x1))        # block_out (519 #2)

Board-free host reference ONLY -- no native kernel, no dispatcher, no device
driver (F-A6.2+). Every numeric boundary is produced by the accepted A-side host
oracles; the two LN boundaries requant through mode 527 (forwarding to the frozen
516 core), NOT the standalone slices' torchao/fixture activation envelopes. The
block therefore reproduces its OWN goldens from the A-owned checkpoint with NO
Worker-B branch dependency: A emits the block goldens here and B cross-checks
them in F-B7.1. Nothing is copied from B's freeze dir (it is not in A's tree).
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch

from . import resident_attention_ref as attnref
from . import resident_layernorm_ref as lnref
from . import resident_mlp_ref as mlpref
from . import resident_q8_ref as q8ref

HIDDEN = attnref.HIDDEN            # 768
QKV_FANOUT = attnref.QKV_FANOUT    # 2304
MLP_INNER = 3072
HEADS = attnref.HEADS              # 12
HEAD_DIM = attnref.HEAD_DIM        # 64
PAST_LEN = attnref.PAST_LEN        # 6
APPEND_POS = attnref.APPEND_POS    # 6
SCALE = attnref.SCALE              # 0.125
LN_EPS = lnref.LN_EPS              # 1e-5

# the frozen 21-invoke mode order (F-B7), single-sourced as a module constant.
BLOCK_INVOKE_ORDER = (
    528, 527, 520, 514, 521, 522, 523, 524, 526, 525, 514, 519,
    528, 527, 513, 514, 515, 516, 517, 514, 519,
)


def _sha(arr: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(arr).tobytes(order="C")).hexdigest()


def _u8_qparam(u8: np.ndarray, azp_s8: int, ascale: float) -> bytes:
    """Pack the projection qparam record: azp int32 (U8 domain) + ascale fp32."""
    azp_u8 = int(azp_s8) + 128
    return (np.array([azp_u8], dtype=np.int32).tobytes()
            + np.array([ascale], dtype=np.float32).tobytes())


def _attention_subgraph(*, ln1_out, past_k, past_v, bias_cattn, cattn_blob,
                        bias_cproj, cproj_blob, residual_in, sha, out,
                        append_pos=APPEND_POS):
    """Invokes 3..12 of the block: the 10-invoke attention chain, fed by the
    527 requant of ln_1 (NOT the standalone slice's torchao envelope).

    ``residual_in`` (= x0 row) is the 519 addend, so ``attn_out = x0 + cproj``.
    Records every boundary into ``sha``/``out``. Returns attn_out fp32[1,768].

    ``append_pos`` (default 6) is the fixed-slab write row: ``past_k``/``past_v``
    hold rows [0, append_pos) and the decode row lands at ``append_pos`` -> a
    ``append_pos+1`` read view. The default reproduces the frozen single-token
    path byte-for-byte; F-A6.5 t1 passes append_pos=7 with a 7-row carried past.
    """
    # 527: ln_1 out -> u8 envelope (forwards to 516 core). This REPLACES the
    # standalone attention slice's _quantize_activation_u8 torchao envelope.
    a_u8, a_azp_s8, a_ascale = lnref.resident_ln_requant_u8(
        ln1_out, M=1, N=HIDDEN)
    a_qparam = _u8_qparam(a_u8, a_azp_s8, a_ascale)
    out["ln1_env"] = lnref.ln_requant_envelope(ln1_out, M=1, N=HIDDEN)
    sha["ln1_act_u8"] = _sha(a_u8)

    # 520 c_attn proj -> 514 bias
    cattn_pre_bias = attnref.resident_c_attn_q8_projection(
        a_u8, cattn_blob, a_qparam, M=1, N=QKV_FANOUT, K=HIDDEN)
    qkv = q8ref.resident_bias_add(cattn_pre_bias, bias_cattn)
    q_h = qkv[0, 0:HIDDEN].reshape(HEADS, HEAD_DIM).astype(np.float32)
    k_new = qkv[0, HIDDEN:2 * HIDDEN].reshape(HEADS, HEAD_DIM).astype(np.float32)
    v_new = qkv[0, 2 * HIDDEN:3 * HIDDEN].reshape(HEADS, HEAD_DIM).astype(
        np.float32)

    # 521 KV append+read. The fixed-capacity slab holds ``append_pos`` past rows
    # (6 HF rows for t0; t0's device-appended 7-row read view for t1) then the
    # decode row lands at ``append_pos``.
    cap = attnref.KV_CAPACITY
    k_slab0 = np.zeros((cap, HEADS, HEAD_DIM), dtype=np.float32)
    v_slab0 = np.zeros((cap, HEADS, HEAD_DIM), dtype=np.float32)
    k_slab0[:append_pos] = np.ascontiguousarray(past_k, dtype=np.float32)
    v_slab0[:append_pos] = np.ascontiguousarray(past_v, dtype=np.float32)
    k_read = attnref.resident_kv_append_read(
        k_slab0, k_new, append_pos=append_pos)[1]
    v_read = attnref.resident_kv_append_read(
        v_slab0, v_new, append_pos=append_pos)[1]

    # 522 QK^T*scale -> 523 softmax -> 524 V-agg
    scores = attnref.resident_qk_scaled(q_h, k_read, scale=SCALE)
    scores_fp64 = attnref.resident_qk_scaled(
        q_h, k_read, scale=SCALE, return_fp64=True)
    probs = attnref.resident_softmax_causal_f32(scores_fp64)
    ctx = attnref.resident_v_aggregate(probs, v_read)

    # 526 ctx requant -> 525 attn c_proj -> 514 bias -> 519 residual
    ctx_u8, ctx_azp_s8, ctx_ascale = attnref.resident_ctx_requant_u8(
        ctx, M=1, N=HIDDEN)
    ctx_qparam = _u8_qparam(ctx_u8, ctx_azp_s8, ctx_ascale)
    cproj_pre_bias = attnref.resident_attn_cproj_q8_projection(
        ctx_u8, cproj_blob, ctx_qparam, M=1, N=HIDDEN, K=HIDDEN)
    attn_pre_res = q8ref.resident_bias_add(cproj_pre_bias, bias_cproj)
    attn_out = mlpref.resident_residual_add(residual_in, attn_pre_res)

    for k, v in (("cattn_pre_bias", cattn_pre_bias), ("qkv", qkv),
                 ("scores", scores), ("probs", probs), ("ctx", ctx),
                 ("ctx_act_u8", ctx_u8), ("cproj_pre_bias", cproj_pre_bias),
                 ("attn_pre_res", attn_pre_res), ("attn_out", attn_out),
                 ("kv_k_read", k_read), ("kv_v_read", v_read)):
        sha[k] = _sha(v)
    out["attn_out"] = attn_out
    out["attn_pre_res"] = attn_pre_res   # the 519 #1 projected addend
    out["kv_k_read"] = k_read            # [append_pos+1, H, d] residency view
    out["kv_v_read"] = v_read
    return attn_out


def _mlp_subgraph(*, ln2_out, cfc_blob, bias_cfc, cproj_blob, bias_cproj,
                  residual_in, sha, out):
    """Invokes 15..21 of the block: the 7-invoke MLP chain, fed by the 527
    requant of ln_2 (NOT the standalone slice's frozen c_fc fixture envelope).

    ``residual_in`` (= x1 = attn_out) is the 519 addend, so
    ``block_out = x1 + mlp_cproj``. Returns block_out fp32[1,768].
    """
    # 527: ln_2 out -> u8 envelope (forwards to 516 core). REPLACES the
    # standalone MLP slice's frozen c_fc fixture envelope.
    a_u8, a_azp_s8, a_ascale = lnref.resident_ln_requant_u8(
        ln2_out, M=1, N=HIDDEN)
    a_qparam = _u8_qparam(a_u8, a_azp_s8, a_ascale)
    out["ln2_env"] = lnref.ln_requant_envelope(ln2_out, M=1, N=HIDDEN)
    sha["ln2_act_u8"] = _sha(a_u8)

    # 513 c_fc proj -> 514 bias
    cfc_pre_bias = q8ref.resident_q8_projection(
        a_u8, cfc_blob, a_qparam, M=1, N=MLP_INNER, K=HIDDEN)
    cfc_final = q8ref.resident_bias_add(cfc_pre_bias, bias_cfc)

    # 515 GELU -> 516 requant
    gelu_out = mlpref.resident_gelu_new(cfc_final)
    cproj_u8, cproj_azp_s8, cproj_ascale = mlpref.resident_requant_u8(
        gelu_out, M=1, N=MLP_INNER)
    cproj_qparam = _u8_qparam(cproj_u8, cproj_azp_s8, cproj_ascale)

    # 517 c_proj proj -> 514 bias -> 519 residual
    cproj_pre_bias = mlpref.resident_cproj_q8_projection(
        cproj_u8, cproj_blob, cproj_qparam, M=1, N=HIDDEN, K=MLP_INNER)
    cproj_final = q8ref.resident_bias_add(cproj_pre_bias, bias_cproj)
    block_out = mlpref.resident_residual_add(residual_in, cproj_final)

    for k, v in (("cfc_pre_bias", cfc_pre_bias), ("cfc_final", cfc_final),
                 ("gelu_out", gelu_out), ("mlp_act_u8", cproj_u8),
                 ("mlp_cproj_pre_bias", cproj_pre_bias),
                 ("mlp_cproj_final", cproj_final), ("block_out", block_out)):
        sha[k] = _sha(v)
    out["block_out"] = block_out
    out["mlp_pre_res"] = cproj_final     # the 519 #2 projected addend
    return block_out


def generate_full_block_material_and_goldens(
        model_id: str = "openai-community/gpt2",
        model_revision: str = "607a30d783dfa663caf39e06633721c8d4cfcd7e",
        prompt: str = "The DSP runs the projections.") -> dict:
    """Reproduce the full-block material + goldens from the A-owned checkpoint.

    ONE real forward grabs the block input ``x0`` (the ln_1 pre-hook input row),
    both LayerNorm gamma/beta pairs, and every weight/bias. The block is then
    driven host-side through the frozen 21-invoke order, with the two LN
    boundaries requantized via mode 527. Returns material arrays, the ln_1/ln_2
    fp32 outputs, the two 776B envelopes, every boundary golden, and a
    ``sha256`` dict. NO Worker-B dependency: these are A's own goldens.
    """
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    model = GPT2LMHeadModel.from_pretrained(
        model_id, revision=model_revision).eval()
    tok = GPT2TokenizerFast.from_pretrained(model_id)
    cfg = model.config
    blk = model.transformer.h[0]
    assert cfg.n_head == HEADS and cfg.n_embd == HIDDEN
    eps = float(cfg.layer_norm_epsilon)
    assert eps == LN_EPS, (eps, LN_EPS)

    grab: dict = {}
    h0 = blk.ln_1.register_forward_pre_hook(
        lambda m, i: grab.__setitem__("x0", i[0].detach()))
    h1 = blk.attn.c_attn.register_forward_hook(
        lambda m, i, o: grab.__setitem__("cattn_out", o.detach()))
    with torch.no_grad():
        ids = tok([prompt], return_tensors="pt").input_ids
        model(ids)
    h0.remove()
    h1.remove()
    assert int(ids.shape[1]) == PAST_LEN + 1

    x0 = grab["x0"][0][APPEND_POS:APPEND_POS + 1].contiguous().numpy().astype(
        np.float32)                                                  # [1,768]
    cattn_out = grab["cattn_out"][0].numpy().astype(np.float32)
    past_k = cattn_out[:PAST_LEN, HIDDEN:2 * HIDDEN].reshape(
        PAST_LEN, HEADS, HEAD_DIM)
    past_v = cattn_out[:PAST_LEN, 2 * HIDDEN:3 * HIDDEN].reshape(
        PAST_LEN, HEADS, HEAD_DIM)

    g1 = blk.ln_1.weight.detach().numpy().astype(np.float32)
    b1 = blk.ln_1.bias.detach().numpy().astype(np.float32)
    g2 = blk.ln_2.weight.detach().numpy().astype(np.float32)
    b2 = blk.ln_2.bias.detach().numpy().astype(np.float32)

    bias_cattn = blk.attn.c_attn.bias.detach().numpy().astype(np.float32)
    cattn_blob = attnref._quantize_weight_blob(
        blk.attn.c_attn.weight.detach(), HIDDEN, QKV_FANOUT)[0]
    bias_acproj = blk.attn.c_proj.bias.detach().numpy().astype(np.float32)
    acproj_blob = attnref._quantize_weight_blob(
        blk.attn.c_proj.weight.detach(), HIDDEN, HIDDEN)[0]

    bias_cfc = blk.mlp.c_fc.bias.detach().numpy().astype(np.float32)
    cfc_blob = attnref._quantize_weight_blob(
        blk.mlp.c_fc.weight.detach(), HIDDEN, MLP_INNER)[0]
    bias_mcproj = blk.mlp.c_proj.bias.detach().numpy().astype(np.float32)
    mcproj_blob = attnref._quantize_weight_blob(
        blk.mlp.c_proj.weight.detach(), MLP_INNER, HIDDEN)[0]

    out = _run_block_chain(
        x0=x0, past_k=past_k, past_v=past_v, g1=g1, b1=b1, g2=g2, b2=b2,
        bias_cattn=bias_cattn, cattn_blob=cattn_blob, bias_acproj=bias_acproj,
        acproj_blob=acproj_blob, bias_cfc=bias_cfc, cfc_blob=cfc_blob,
        bias_mcproj=bias_mcproj, mcproj_blob=mcproj_blob, eps=eps)

    # Additively expose the raw material arrays + the two built KV slabs so the
    # committed F-A6 fixture generator can materialize the block operands (the
    # F-A5 ref exposes its material the same way). This adds NO numeric boundary
    # and does NOT touch any golden/SHA already assembled above. k_slab_init /
    # v_slab_init are the full 16-row slabs (make_kv_slab: past 6 rows + zeros),
    # H2D'd once out of window; mode 521 appends the decode row into each.
    out["cattn_blob"] = cattn_blob
    out["cattn_bias"] = bias_cattn
    out["acproj_blob"] = acproj_blob
    out["acproj_bias"] = bias_acproj
    out["cfc_blob"] = cfc_blob
    out["cfc_bias"] = bias_cfc
    out["mcproj_blob"] = mcproj_blob
    out["mcproj_bias"] = bias_mcproj
    out["k_slab_init"] = attnref.make_kv_slab(past_k).astype(np.float32)
    out["v_slab_init"] = attnref.make_kv_slab(past_v).astype(np.float32)
    return out


def generate_two_token_material_and_goldens(
        model_id: str = "openai-community/gpt2",
        model_revision: str = "607a30d783dfa663caf39e06633721c8d4cfcd7e",
        prompt: str = "The DSP runs the projections.") -> dict:
    """F-A6.5: reproduce the CONSECUTIVE two-token decode material + goldens.

    Adds the position-7 block input (``x0_t1``) and the token-1 goldens on top of
    the frozen single-token F-A6 material, board-free. GPT-2 is causal, so the
    layer-0 block input at positions 0..6 is identical for the 7- and 8-token
    sequences; the greedy argmax of the 7-token prompt's last-position logits is
    appended to form the 8-token decode sequence, whose position-7 block input is
    ``x0_t1`` (an INDEPENDENT hidden row, not t0's block_out).

    KV residency chain across the token boundary (the whole point of the loop):
      * t0: past = HF c_attn K/V rows 0..5, append the decode row at append_pos=6
        -> 7-row read view.
      * t1: past = t0's 7-row read view (rows 0..5 HF + row 6 = t0's device
        decode K/V), append at append_pos=7 -> 8-row read view. t1's past row 6
        is t0's appended row -- residency carried, NOT recomputed from HF.

    ``t0`` MUST reproduce the frozen single-token anchors (consistency proof).
    Returns the frozen F-A6 material dict augmented with ``x0_t1`` and a ``t1``
    sub-dict (goldens + ``sha256``). Frozen functions are untouched.
    """
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    model = GPT2LMHeadModel.from_pretrained(
        model_id, revision=model_revision).eval()
    tok = GPT2TokenizerFast.from_pretrained(model_id)
    cfg = model.config
    blk = model.transformer.h[0]
    assert cfg.n_head == HEADS and cfg.n_embd == HIDDEN
    eps = float(cfg.layer_norm_epsilon)
    assert eps == LN_EPS, (eps, LN_EPS)

    # Capture from BOTH passes separately. The single-token F-A6 fixture (the
    # frozen k_slab_init/v_slab_init/x0) is grabbed from the 7-token forward, so
    # t0's material (past_k/past_v, x0_t0) MUST come from the 7-token pass too --
    # t0 IS the frozen single-token case. GPT-2 is causal, so positions 0..6 are
    # mathematically identical for the 7- and 8-token sequences, but c_attn's
    # M=7 vs M=8 GEMM tiling rounds the shared rows differently in fp32 (rows 4/5
    # drift ~6e-6). That noise is erased by the block chain's int8 K/V quant (so
    # the quantized goldens are unaffected) but NOT by the raw fp32 KV-slab bytes
    # -- grabbing past_k from the 8-token pass would silently drift the frozen
    # slab SHAs. Only x0_t1 (position 7) is genuinely new and must come from ids8.
    grab7: dict = {}
    grab8: dict = {}
    h0 = blk.ln_1.register_forward_pre_hook(
        lambda m, i: grab7.__setitem__("blk_in", i[0].detach()))
    h1 = blk.attn.c_attn.register_forward_hook(
        lambda m, i, o: grab7.__setitem__("cattn_out", o.detach()))
    with torch.no_grad():
        ids7 = tok([prompt], return_tensors="pt").input_ids
        assert int(ids7.shape[1]) == PAST_LEN + 1
        logits = model(ids7).logits                # 7-token pass: t0 material
        next_id = int(torch.argmax(logits[0, -1]).item())   # greedy 8th token
    h0.remove()
    h1.remove()
    h0b = blk.ln_1.register_forward_pre_hook(
        lambda m, i: grab8.__setitem__("blk_in", i[0].detach()))
    with torch.no_grad():
        ids8 = torch.cat([ids7, torch.tensor([[next_id]])], dim=1)
        assert int(ids8.shape[1]) == PAST_LEN + 2
        model(ids8)                       # 8-token pass: block input position 7
    h0b.remove()

    blk_in7 = grab7["blk_in"][0].numpy().astype(np.float32)         # [7,768]
    blk_in8 = grab8["blk_in"][0].numpy().astype(np.float32)         # [8,768]
    cattn_out = grab7["cattn_out"][0].numpy().astype(np.float32)    # [7,2304]
    x0_t0 = blk_in7[APPEND_POS:APPEND_POS + 1].copy()             # [1,768] frozen
    x0_t1 = blk_in8[APPEND_POS + 1:APPEND_POS + 2].copy()         # [1,768] new
    assert _sha(x0_t0) != _sha(x0_t1), "x0_t1 must be an independent input"

    past_k = cattn_out[:PAST_LEN, HIDDEN:2 * HIDDEN].reshape(
        PAST_LEN, HEADS, HEAD_DIM)
    past_v = cattn_out[:PAST_LEN, 2 * HIDDEN:3 * HIDDEN].reshape(
        PAST_LEN, HEADS, HEAD_DIM)

    g1 = blk.ln_1.weight.detach().numpy().astype(np.float32)
    b1 = blk.ln_1.bias.detach().numpy().astype(np.float32)
    g2 = blk.ln_2.weight.detach().numpy().astype(np.float32)
    b2 = blk.ln_2.bias.detach().numpy().astype(np.float32)
    bias_cattn = blk.attn.c_attn.bias.detach().numpy().astype(np.float32)
    cattn_blob = attnref._quantize_weight_blob(
        blk.attn.c_attn.weight.detach(), HIDDEN, QKV_FANOUT)[0]
    bias_acproj = blk.attn.c_proj.bias.detach().numpy().astype(np.float32)
    acproj_blob = attnref._quantize_weight_blob(
        blk.attn.c_proj.weight.detach(), HIDDEN, HIDDEN)[0]
    bias_cfc = blk.mlp.c_fc.bias.detach().numpy().astype(np.float32)
    cfc_blob = attnref._quantize_weight_blob(
        blk.mlp.c_fc.weight.detach(), HIDDEN, MLP_INNER)[0]
    bias_mcproj = blk.mlp.c_proj.bias.detach().numpy().astype(np.float32)
    mcproj_blob = attnref._quantize_weight_blob(
        blk.mlp.c_proj.weight.detach(), MLP_INNER, HIDDEN)[0]

    common = dict(
        g1=g1, b1=b1, g2=g2, b2=b2, bias_cattn=bias_cattn, cattn_blob=cattn_blob,
        bias_acproj=bias_acproj, acproj_blob=acproj_blob, bias_cfc=bias_cfc,
        cfc_blob=cfc_blob, bias_mcproj=bias_mcproj, mcproj_blob=mcproj_blob,
        eps=eps)

    # t0: past = HF rows 0..5, append_pos 6 (reuses the frozen chain exactly).
    t0 = _run_block_chain(x0=x0_t0, past_k=past_k, past_v=past_v, **common)
    # Residency carrier: t1 past = t0's 7-row device-appended read views (rows
    # 0..5 HF + row 6 = t0's decode K/V). NOT re-taken from HF -- t0's row
    # persists into t1. append_pos 7 lands t1's decode row at slab row 7.
    t1 = _run_block_chain(
        x0=x0_t1, past_k=t0["kv_k_read"], past_v=t0["kv_v_read"],
        append_pos=APPEND_POS + 1, **common)

    out = dict(
        x0=x0_t0, x0_t1=x0_t1, greedy_next_token_id=next_id,
        ln1_gamma=g1, ln1_beta=b1, ln2_gamma=g2, ln2_beta=b2,
        cattn_blob=cattn_blob, cattn_bias=bias_cattn,
        acproj_blob=acproj_blob, acproj_bias=bias_acproj,
        cfc_blob=cfc_blob, cfc_bias=bias_cfc,
        mcproj_blob=mcproj_blob, mcproj_bias=bias_mcproj,
        k_slab_init=attnref.make_kv_slab(past_k).astype(np.float32),
        v_slab_init=attnref.make_kv_slab(past_v).astype(np.float32),
        t0=t0, t1=t1)
    out["sha256"] = dict(t0["sha256"])
    out["sha256"]["x0_t1"] = _sha(x0_t1)
    out["t1_sha256"] = t1["sha256"]
    return out


def _grab_layer_weights(blk) -> dict:
    """Per-layer LN gamma/beta + every quantized weight blob/bias for one GPT-2
    block (block-0 or block-1). Same packing as the single-block material."""
    return dict(
        g1=blk.ln_1.weight.detach().numpy().astype(np.float32),
        b1=blk.ln_1.bias.detach().numpy().astype(np.float32),
        g2=blk.ln_2.weight.detach().numpy().astype(np.float32),
        b2=blk.ln_2.bias.detach().numpy().astype(np.float32),
        bias_cattn=blk.attn.c_attn.bias.detach().numpy().astype(np.float32),
        cattn_blob=attnref._quantize_weight_blob(
            blk.attn.c_attn.weight.detach(), HIDDEN, QKV_FANOUT)[0],
        bias_acproj=blk.attn.c_proj.bias.detach().numpy().astype(np.float32),
        acproj_blob=attnref._quantize_weight_blob(
            blk.attn.c_proj.weight.detach(), HIDDEN, HIDDEN)[0],
        bias_cfc=blk.mlp.c_fc.bias.detach().numpy().astype(np.float32),
        cfc_blob=attnref._quantize_weight_blob(
            blk.mlp.c_fc.weight.detach(), HIDDEN, MLP_INNER)[0],
        bias_mcproj=blk.mlp.c_proj.bias.detach().numpy().astype(np.float32),
        mcproj_blob=attnref._quantize_weight_blob(
            blk.mlp.c_proj.weight.detach(), MLP_INNER, HIDDEN)[0],
    )


def generate_cross_layer_material_and_goldens(
        model_id: str = "openai-community/gpt2",
        model_revision: str = "607a30d783dfa663caf39e06633721c8d4cfcd7e",
        prompt: str = "The DSP runs the projections.") -> dict:
    """F-A6.6: reproduce the single-token TWO-LAYER (layer-0 -> layer-1) decode
    material + goldens, board-free, from the A-owned checkpoint.

    ONE real forward grabs BOTH blocks' block input + c_attn output at the fixed
    prompt. layer-0 runs the frozen 21-invoke chain over its own KV past
    (append_pos 6) and MUST reproduce the frozen single-token anchors (14dd915f /
    e2de6318). layer-1 then runs the SAME frozen chain over its OWN KV past
    (append_pos 6 into its OWN slabs), taking as its x0 the QUANTIZED, device-
    semantics layer-0 block_out (``r0["block_out"]``) -- NOT the pure-HF layer-1
    hidden state. The negative control ``x0_l1_hf`` (the block-1 pre-hook input at
    this position) is close but byte-DIFFERENT, forbidding a future impl from
    silently substituting the HF path.

    This mirrors ``generate_full_block_material_and_goldens`` twice with layer-
    specific weights / LN params / KV past, and additively exposes the layer-1
    weight material + KV slabs so the F-A6 fixture generator can materialize the
    ``l1_*`` operands. Frozen functions are untouched. NO Worker-B dependency: A
    emits its OWN cross-layer goldens here; B cross-checks in F-B7.7."""
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    model = GPT2LMHeadModel.from_pretrained(
        model_id, revision=model_revision).eval()
    tok = GPT2TokenizerFast.from_pretrained(model_id)
    cfg = model.config
    assert cfg.n_head == HEADS and cfg.n_embd == HIDDEN
    eps = float(cfg.layer_norm_epsilon)
    assert eps == LN_EPS, (eps, LN_EPS)
    blk0 = model.transformer.h[0]
    blk1 = model.transformer.h[1]

    grab: dict = {}
    hooks = [
        blk0.ln_1.register_forward_pre_hook(
            lambda m, i: grab.__setitem__("l0_in", i[0].detach())),
        blk0.attn.c_attn.register_forward_hook(
            lambda m, i, o: grab.__setitem__("l0_cattn", o.detach())),
        blk1.ln_1.register_forward_pre_hook(
            lambda m, i: grab.__setitem__("l1_in_hf", i[0].detach())),
        blk1.attn.c_attn.register_forward_hook(
            lambda m, i, o: grab.__setitem__("l1_cattn", o.detach())),
    ]
    with torch.no_grad():
        ids = tok([prompt], return_tensors="pt").input_ids
        assert int(ids.shape[1]) == PAST_LEN + 1
        model(ids)
    for h in hooks:
        h.remove()

    l0_in = grab["l0_in"][0].numpy().astype(np.float32)          # [7,768]
    l0_cattn = grab["l0_cattn"][0].numpy().astype(np.float32)    # [7,2304]
    l1_cattn = grab["l1_cattn"][0].numpy().astype(np.float32)    # [7,2304]
    x0_l0 = l0_in[APPEND_POS:APPEND_POS + 1].copy()             # [1,768]

    def _kv_rows(cattn):
        k = cattn[:PAST_LEN, HIDDEN:2 * HIDDEN].reshape(PAST_LEN, HEADS, HEAD_DIM)
        v = cattn[:PAST_LEN, 2 * HIDDEN:3 * HIDDEN].reshape(
            PAST_LEN, HEADS, HEAD_DIM)
        return k, v
    past_k0, past_v0 = _kv_rows(l0_cattn)
    past_k1, past_v1 = _kv_rows(l1_cattn)

    w0 = _grab_layer_weights(blk0)
    w1 = _grab_layer_weights(blk1)

    # layer-0: frozen chain over its own KV past; MUST hit the frozen anchors.
    r0 = _run_block_chain(x0=x0_l0, past_k=past_k0, past_v=past_v0, eps=eps, **w0)
    # CROSS-LAYER: layer-1 x0 == layer-0 block_out (the quantized device output).
    x0_l1 = r0["block_out"].copy()                               # [1,768]
    assert _sha(x0_l1) == r0["sha256"]["block_out"]
    # layer-1: frozen chain over its OWN KV past + weights.
    r1 = _run_block_chain(x0=x0_l1, past_k=past_k1, past_v=past_v1, eps=eps, **w1)
    # NEGATIVE CONTROL: pure-HF layer-1 input at this position (byte-different).
    x0_l1_hf = grab["l1_in_hf"][0].numpy().astype(np.float32)[
        APPEND_POS:APPEND_POS + 1].copy()

    out = dict(
        x0=x0_l0, x0_l1=x0_l1, x0_l1_hf=x0_l1_hf,
        # layer-0 operands (== the single-block F-A6 fixture material).
        ln1_gamma=w0["g1"], ln1_beta=w0["b1"],
        ln2_gamma=w0["g2"], ln2_beta=w0["b2"],
        cattn_blob=w0["cattn_blob"], cattn_bias=w0["bias_cattn"],
        acproj_blob=w0["acproj_blob"], acproj_bias=w0["bias_acproj"],
        cfc_blob=w0["cfc_blob"], cfc_bias=w0["bias_cfc"],
        mcproj_blob=w0["mcproj_blob"], mcproj_bias=w0["bias_mcproj"],
        k_slab_init=attnref.make_kv_slab(past_k0).astype(np.float32),
        v_slab_init=attnref.make_kv_slab(past_v0).astype(np.float32),
        # layer-1 operands (NEW, additive).
        l1_ln1_gamma=w1["g1"], l1_ln1_beta=w1["b1"],
        l1_ln2_gamma=w1["g2"], l1_ln2_beta=w1["b2"],
        l1_cattn_blob=w1["cattn_blob"], l1_cattn_bias=w1["bias_cattn"],
        l1_acproj_blob=w1["acproj_blob"], l1_acproj_bias=w1["bias_acproj"],
        l1_cfc_blob=w1["cfc_blob"], l1_cfc_bias=w1["bias_cfc"],
        l1_mcproj_blob=w1["mcproj_blob"], l1_mcproj_bias=w1["bias_mcproj"],
        l1_k_slab_init=attnref.make_kv_slab(past_k1).astype(np.float32),
        l1_v_slab_init=attnref.make_kv_slab(past_v1).astype(np.float32),
        r0=r0, r1=r1)
    out["l0_sha256"] = r0["sha256"]
    out["l1_sha256"] = r1["sha256"]
    out["x0_l1_sha"] = _sha(x0_l1)
    out["x0_l1_hf_sha"] = _sha(x0_l1_hf)
    out["cross_layer_alias"] = _sha(x0_l1) == r0["sha256"]["block_out"]
    out["device_layer1_input_ne_pure_hf"] = (
        out["x0_l1_hf_sha"] != r0["sha256"]["block_out"])
    return out


def _run_block_chain(*, x0, past_k, past_v, g1, b1, g2, b2, bias_cattn,
                     cattn_blob, bias_acproj, acproj_blob, bias_cfc, cfc_blob,
                     bias_mcproj, mcproj_blob, eps, append_pos=APPEND_POS):
    """Drive the frozen 21-invoke order over the host oracles, assemble goldens.

        528 ln_1 -> 527 -> [attention 10] -> 528 ln_2 -> 527 -> [MLP 7]

    attn_out is BOTH the ln_2 input AND the MLP residual addend (519 #2); x0 is
    the attention residual addend (519 #1). ``append_pos`` (default 6) is the KV
    write row; the default reproduces the frozen single-token goldens exactly.
    """
    sha: dict = {}
    out: dict = {}

    # 528 #1: ln_1(x0)
    ln1_out = lnref.resident_layernorm(x0, g1, b1, eps=eps)
    sha["x0"] = _sha(x0)
    sha["ln1_out"] = _sha(ln1_out)
    out["x0"] = x0
    out["ln1_out"] = ln1_out

    # invokes 2..12: 527 requant + attention 10 -> attn_out (= x1)
    x1 = _attention_subgraph(
        ln1_out=ln1_out, past_k=past_k, past_v=past_v, bias_cattn=bias_cattn,
        cattn_blob=cattn_blob, bias_cproj=bias_acproj, cproj_blob=acproj_blob,
        residual_in=x0, sha=sha, out=out, append_pos=append_pos)

    # 528 #2: ln_2(x1) -- SAME kernel, DIFFERENT gamma/beta
    ln2_out = lnref.resident_layernorm(x1, g2, b2, eps=eps)
    sha["ln2_out"] = _sha(ln2_out)
    out["ln2_out"] = ln2_out

    # invokes 14..21: 527 requant + MLP 7 -> block_out (= x2)
    x2 = _mlp_subgraph(
        ln2_out=ln2_out, cfc_blob=cfc_blob, bias_cfc=bias_cfc,
        cproj_blob=mcproj_blob, bias_cproj=bias_mcproj, residual_in=x1,
        sha=sha, out=out)

    out["sha256"] = sha
    out["invoke_order"] = BLOCK_INVOKE_ORDER
    out["ln1_gamma"] = g1
    out["ln1_beta"] = b1
    out["ln2_gamma"] = g2
    out["ln2_beta"] = b2
    return out




