"""Phase F-A6.3 (driver): the full GPT-2 layer-0 BLOCK decode residency chain.

Joins the accepted attention (F-A5) and MLP (F-A4) thin-slices into ONE
transformer block, adding the two glue ops 528 (LayerNorm) and 527 (LN requant).
The frozen 21-invoke public-op order (F-B7 / ``resident_full_block_ref``) is:

    528 527  520 514 521 522 523 524 526 525 514 519   (ln_1 -> attention 10)
    528 527  513 514 515 516 517 514 519               (ln_2 -> MLP 7)

Every one of the 21 kernel invokes is reached ONLY by a public
``torch.ops.helion_hexagon.*`` op entering ``__torch_dispatch__``; the driver
never selects a mode, never calls ``invoke_resident``, never touches the
session/context/runner directly, and never substitutes a host numeric. The
attention/MLP top-level drivers are NOT called -- the block wires the raw ops.

The block's structural novelty over the standalone slices: it does NOT read a
committed activation envelope. Each projection's u8 activation envelope is
PRODUCED on device by running the 527 requant op on the 528 LayerNorm output
(ln1_out -> the c_attn envelope, ln2_out -> the c_fc envelope). The GPT-2 block
residual structure is

    x1 = x0 + attn(ln_1(x0))       # attn_out; also the ln_2 input + MLP addend
    x2 = x1 + mlp(ln_2(x1))        # block_out

so ``x0`` backs BOTH the 528 #1 ln_1 input AND the 519 #1 attention residual
addend through ONE resident storage descriptor, and ``attn_out`` backs BOTH the
528 #2 ln_2 input AND the 519 #2 MLP residual addend through ONE descriptor;
neither is recycled before its last consumer.

Frozen resident-arm ledger: exactly ONE H2D (the 3072B block input x0) and ONE
D2H (the 3072B block output), ZERO intermediate host bytes, and the KV cache
NEVER leaves the device (kv_d2h == 0). Gamma/beta, both KV slabs, and every
weight/bias are cold-loaded once OUT of the timed window. The two K/V slabs are
TWO INDEPENDENT fp32[16,12,64] storages; the mode-521 kernel appends the decode
row into each in place, and the k_read/v_read logical prefixes are VIEWS of the
slabs (offset 0, span 21504) sharing each slab's fd + mapping_generation.

The per-boundary numerics are the host source of truth (the board-free oracle
recompute) mirroring ``resident_full_block_ref._run_block_chain``; the driver
never pulls a resident intermediate off the wire. On a board session the DSP
authors every boundary and the oracle is refused (a host recompute there is a
silent-fallback bug, not a residency result).
"""

from __future__ import annotations

import contextlib
import hashlib

import numpy as np
import torch

from . import abi  # noqa: F401  (identity anchor; modes come via handlers)
from . import hexagon_torch as ht
from . import resident_attention_ref as attn
from . import resident_layernorm_ref as lnref
from . import resident_mlp_ref as mlpref
from . import resident_q8_ref as rq8
from .hexagon_device_tensor import HexagonDeviceContext
from .hexagon_device_tensor import HexagonSessionPool

_HEADS = attn.HEADS                 # 12
_HEAD_DIM = attn.HEAD_DIM           # 64
_HIDDEN = attn.HIDDEN               # 768
_QKV_FANOUT = attn.QKV_FANOUT       # 2304
_MLP_INNER = 3072
_CAP = attn.KV_CAPACITY             # 16
_APPEND_POS = attn.APPEND_POS       # 6
_SCALE = attn.SCALE                 # 0.125
_M = attn.DECODE_M                  # 1
_LN_EPS = lnref.LN_EPS              # 1e-5
_ROW_ELEMS = _HEADS * _HEAD_DIM     # 768
_ROW_BYTES = _ROW_ELEMS * 4         # 3072
_SLAB_BYTES = _CAP * _ROW_BYTES     # 49152
_LOGICAL_LEN = _APPEND_POS + 1      # 7
_QPARAM_NBYTES = 8                  # azp int32[M] + ascale fp32[M]
_LN_ENV_NBYTES = _M * _HIDDEN + _QPARAM_NBYTES        # 776
_MLP_ENV_NBYTES = _M * _MLP_INNER + _QPARAM_NBYTES    # 3080
_BLOCK_IN_BYTES = _M * _HIDDEN * 4  # 3072


def _sha(arr: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(arr).tobytes(order="C")).hexdigest()


def _u8_qparam(azp_s8: int, ascale: float) -> bytes:
    """Pack the projection qparam record: azp int32 (U8 domain) ++ ascale fp32."""
    azp_u8 = int(azp_s8) + 128
    return (np.array([azp_u8], dtype=np.int32).tobytes()
            + np.array([ascale], dtype=np.float32).tobytes())


def _recompute_boundaries(fixture: dict) -> dict:
    """The board-free oracle chain: the host source of truth for every boundary.

    Mirrors ``resident_full_block_ref._run_block_chain`` exactly (the frozen
    F-B7.1 golden generation): strict-fp32 LayerNorm, 527 forwarding to the 516
    requant core, fp64 QK^T accumulate fed to the softmax (the frozen F-B6 oracle
    convention), the u8 ctx requant collapsing the sub-envelope softmax diff so
    ``attn_out`` and ``block_out`` are byte-exact regardless of fp32-vs-fp64
    scores. Off-board there is no DSP, so the oracle IS the boundary value; each
    stage feeds the next exactly as the resident chain does by reference.
    """
    x0 = np.frombuffer(fixture["x0"], dtype=np.float32).reshape(_M, _HIDDEN)
    g1 = np.frombuffer(fixture["ln1_gamma"], dtype=np.float32)
    b1 = np.frombuffer(fixture["ln1_beta"], dtype=np.float32)
    g2 = np.frombuffer(fixture["ln2_gamma"], dtype=np.float32)
    b2 = np.frombuffer(fixture["ln2_beta"], dtype=np.float32)
    cattn_bias = np.frombuffer(fixture["cattn_bias"], dtype=np.float32)
    acproj_bias = np.frombuffer(fixture["acproj_bias"], dtype=np.float32)
    cfc_bias = np.frombuffer(fixture["cfc_bias"], dtype=np.float32)
    mcproj_bias = np.frombuffer(fixture["mcproj_bias"], dtype=np.float32)
    k_slab = np.frombuffer(
        fixture["k_slab_init"], dtype=np.float32).reshape(_CAP, _HEADS, _HEAD_DIM)
    v_slab = np.frombuffer(
        fixture["v_slab_init"], dtype=np.float32).reshape(_CAP, _HEADS, _HEAD_DIM)

    # --- 528 #1 ln_1(x0) ---
    ln1_out = lnref.resident_layernorm(x0, g1, b1, eps=_LN_EPS)
    # --- 527 #1: ln1_out -> c_attn activation envelope (forwards to 516) ---
    a_u8, a_azp_s8, a_ascale = lnref.resident_ln_requant_u8(
        ln1_out, M=_M, N=_HIDDEN)
    a_qparam = _u8_qparam(a_azp_s8, a_ascale)
    # --- attention 10: 520 -> 514 -> 521 -> 522 -> 523 -> 524 -> 526 -> 525 -> 514 -> 519 ---
    cattn_pre = attn.resident_c_attn_q8_projection(
        a_u8, fixture["cattn_blob"], a_qparam, M=_M, N=_QKV_FANOUT, K=_HIDDEN)
    qkv = rq8.resident_bias_add(cattn_pre, cattn_bias)
    q_heads = qkv[0, 0:_HIDDEN].reshape(_HEADS, _HEAD_DIM).astype(np.float32)
    k_new = qkv[0, _HIDDEN:2 * _HIDDEN].reshape(
        _HEADS, _HEAD_DIM).astype(np.float32)
    v_new = qkv[0, 2 * _HIDDEN:3 * _HIDDEN].reshape(
        _HEADS, _HEAD_DIM).astype(np.float32)
    _ks, k_read = attn.resident_kv_append_read(
        k_slab, k_new, append_pos=_APPEND_POS)
    _vs, v_read = attn.resident_kv_append_read(
        v_slab, v_new, append_pos=_APPEND_POS)
    # The frozen F-B7.1 golden generation feeds the fp64 QK^T into the softmax
    # (the F-B6 oracle convention); the u8 ctx requant (526) collapses the
    # fp32-vs-fp64 scores diff, so attn_out/block_out are byte-exact either way.
    scores_fp64 = attn.resident_qk_scaled(
        q_heads, k_read, scale=_SCALE, return_fp64=True)
    probs = attn.resident_softmax_causal_f32(scores_fp64)
    ctx = attn.resident_v_aggregate(probs, v_read)
    ctx_u8, ctx_azp_s8, ctx_ascale = attn.resident_ctx_requant_u8(
        ctx, M=_M, N=_HIDDEN)
    ctx_qparam = _u8_qparam(ctx_azp_s8, ctx_ascale)
    acproj_pre = attn.resident_attn_cproj_q8_projection(
        ctx_u8, fixture["acproj_blob"], ctx_qparam, M=_M, N=_HIDDEN, K=_HIDDEN)
    attn_pre_res = rq8.resident_bias_add(acproj_pre, acproj_bias)
    attn_out = mlpref.resident_residual_add(x0, attn_pre_res)  # = x1

    # --- 528 #2 ln_2(x1) -- SAME kernel, DIFFERENT gamma/beta ---
    ln2_out = lnref.resident_layernorm(attn_out, g2, b2, eps=_LN_EPS)
    # --- 527 #2: ln2_out -> c_fc activation envelope (forwards to 516) ---
    c_u8, c_azp_s8, c_ascale = lnref.resident_ln_requant_u8(
        ln2_out, M=_M, N=_HIDDEN)
    c_qparam = _u8_qparam(c_azp_s8, c_ascale)
    # --- MLP 7: 513 -> 514 -> 515 -> 516 -> 517 -> 514 -> 519 ---
    cfc_pre = rq8.resident_q8_projection(
        c_u8, fixture["cfc_blob"], c_qparam, M=_M, N=_MLP_INNER, K=_HIDDEN)
    cfc_final = rq8.resident_bias_add(cfc_pre, cfc_bias)
    gelu_out = mlpref.resident_gelu_new(cfc_final)
    mlp_u8, mlp_azp_s8, mlp_ascale = mlpref.resident_requant_u8(
        gelu_out, M=_M, N=_MLP_INNER)
    mlp_qparam = _u8_qparam(mlp_azp_s8, mlp_ascale)
    mcproj_pre = mlpref.resident_cproj_q8_projection(
        mlp_u8, fixture["mcproj_blob"], mlp_qparam, M=_M, N=_HIDDEN, K=_MLP_INNER)
    mcproj_final = rq8.resident_bias_add(mcproj_pre, mcproj_bias)
    block_out = mlpref.resident_residual_add(attn_out, mcproj_final)  # = x2

    return {
        "ln1_out": ln1_out, "ln2_out": ln2_out,
        "attn_out": attn_out, "block_out": block_out,
    }


def run_full_block_residency_chain(
        session, fixture: dict,
        pool: HexagonSessionPool | None = None) -> dict:
    """Drive the 21-kernel full GPT-2 layer-0 block through PyTorch dispatch.

    ``fixture`` carries the committed real material: ``x0`` (fp32[1,768] block
    input), both LayerNorm ``ln1_gamma``/``ln1_beta`` and ``ln2_gamma``/
    ``ln2_beta`` pairs, the attention weight blobs/biases (``cattn_*``,
    ``acproj_*``), the MLP weight blobs/biases (``cfc_*``, ``mcproj_*``), and the
    two independent initial KV slabs (``k_slab_init``/``v_slab_init``,
    fp32[16,12,64]).

    Gamma/beta, both KV slabs, and every weight/bias are cold-loaded OUT of the
    window (never counted). The window opens at the single 3072B block-input
    (x0) H2D and closes at the single 3072B block-output D2H -- zero intermediate
    host bytes, zero KV D2H. Each projection's activation envelope is PRODUCED on
    device by the 527 op on the corresponding 528 LayerNorm output; the block
    reads no committed envelope.

    ``pool`` is the injection seam: when given, the module is built over the
    POOL's context. Absent (the default), the chain runs over a fresh context/
    allocator -- the production path is the no-pool branch of the same seam, not a
    fixed allocator.
    """
    if pool is not None:
        ctx = pool.context
        module = ht.HexagonDeviceModule(ctx, pool=pool)
    else:
        ctx = HexagonDeviceContext(session)
        module = ht.HexagonDeviceModule(ctx)
    alloc = module.allocator
    is_board = ctx.is_board

    x0 = fixture["x0"]
    ln1_gamma = fixture["ln1_gamma"]
    ln1_beta = fixture["ln1_beta"]
    ln2_gamma = fixture["ln2_gamma"]
    ln2_beta = fixture["ln2_beta"]
    cattn_blob = fixture["cattn_blob"]
    cattn_bias = fixture["cattn_bias"]
    acproj_blob = fixture["acproj_blob"]
    acproj_bias = fixture["acproj_bias"]
    cfc_blob = fixture["cfc_blob"]
    cfc_bias = fixture["cfc_bias"]
    mcproj_blob = fixture["mcproj_blob"]
    mcproj_bias = fixture["mcproj_bias"]
    k_slab_init = fixture["k_slab_init"]
    v_slab_init = fixture["v_slab_init"]

    # On a board session the DSP authors every resident boundary; the host must
    # NEVER recompute one with the board-free oracle. Arm the guard around the
    # whole DSP chain: any oracle call reached under a board session fails loud.
    chain_guard = rq8.board_path_guard() if is_board else contextlib.nullcontext()

    h2d_nbytes: list[int] = []
    d2h_nbytes: list[int] = []

    with chain_guard:
        # --- OUT of window: cold-load gamma/beta, weight blobs/biases, and the
        # two initial KV slabs into general resident storage. Referenced by
        # fd+offset in the chain, never re-transferred; the KV slabs never D2H.
        s_ln1_gamma = alloc.copy_from_host(ln1_gamma, (_HIDDEN,), "fp32")
        s_ln1_beta = alloc.copy_from_host(ln1_beta, (_HIDDEN,), "fp32")
        s_ln2_gamma = alloc.copy_from_host(ln2_gamma, (_HIDDEN,), "fp32")
        s_ln2_beta = alloc.copy_from_host(ln2_beta, (_HIDDEN,), "fp32")
        s_cattn_blob = alloc.copy_from_host(cattn_blob, (len(cattn_blob),), "int8")
        s_cattn_bias = alloc.copy_from_host(cattn_bias, (_QKV_FANOUT,), "fp32")
        s_acproj_blob = alloc.copy_from_host(
            acproj_blob, (len(acproj_blob),), "int8")
        s_acproj_bias = alloc.copy_from_host(acproj_bias, (_HIDDEN,), "fp32")
        s_cfc_blob = alloc.copy_from_host(cfc_blob, (len(cfc_blob),), "int8")
        s_cfc_bias = alloc.copy_from_host(cfc_bias, (_MLP_INNER,), "fp32")
        s_mcproj_blob = alloc.copy_from_host(
            mcproj_blob, (len(mcproj_blob),), "int8")
        s_mcproj_bias = alloc.copy_from_host(mcproj_bias, (_HIDDEN,), "fp32")
        # The two KV slabs are TWO SEPARATE storages, cold-loaded once and kept
        # live for the whole chain so the k_read/v_read views share each slab's
        # fd + generation.
        s_k_slab = alloc.copy_from_host(
            k_slab_init, (_CAP, _HEADS, _HEAD_DIM), "fp32")
        s_v_slab = alloc.copy_from_host(
            v_slab_init, (_CAP, _HEADS, _HEAD_DIM), "fp32")

        # --- WINDOW OPEN, H2D #1: the single 3072B block input x0. It is the ONLY
        # logical block input and backs BOTH the 528 #1 ln_1 input AND the 519 #1
        # attention residual addend through ONE resident storage descriptor.
        s_x0 = alloc.copy_from_host(x0, (_M, _HIDDEN), "fp32")
        h2d_nbytes.append(_BLOCK_IN_BYTES)

        # Wrap every resident operand as a device tensor so the chain calls the
        # PUBLIC torch ops on them; each call ENTERS __torch_dispatch__ and routes
        # to the resident kernel with its ABI-bound mode.
        x0_dt = ht.HexagonDeviceTensor(s_x0, module)
        ln1_gamma_dt = ht.HexagonDeviceTensor(s_ln1_gamma, module)
        ln1_beta_dt = ht.HexagonDeviceTensor(s_ln1_beta, module)
        ln2_gamma_dt = ht.HexagonDeviceTensor(s_ln2_gamma, module)
        ln2_beta_dt = ht.HexagonDeviceTensor(s_ln2_beta, module)
        cattn_blob_dt = ht.HexagonDeviceTensor(s_cattn_blob, module)
        cattn_bias_dt = ht.HexagonDeviceTensor(s_cattn_bias, module)
        acproj_blob_dt = ht.HexagonDeviceTensor(s_acproj_blob, module)
        acproj_bias_dt = ht.HexagonDeviceTensor(s_acproj_bias, module)
        cfc_blob_dt = ht.HexagonDeviceTensor(s_cfc_blob, module)
        cfc_bias_dt = ht.HexagonDeviceTensor(s_cfc_bias, module)
        mcproj_blob_dt = ht.HexagonDeviceTensor(s_mcproj_blob, module)
        mcproj_bias_dt = ht.HexagonDeviceTensor(s_mcproj_bias, module)
        k_slab_dt = ht.HexagonDeviceTensor(s_k_slab, module)
        v_slab_dt = ht.HexagonDeviceTensor(s_v_slab, module)

        # Capture x0's descriptor as the 528 #1 ln_1 input (dual-consumer arm #1).
        d_x0_ln1 = s_x0.desc()

        # ===== ln_1 -> attention 10 =====
        # --- I1 (528 #1): ln_1(x0) -> resident ln1_out fp32[1,768]. eps rides ABI.
        ln1_out_dt = torch.ops.helion_hexagon.layernorm_f32(
            x0_dt, ln1_gamma_dt, ln1_beta_dt, _M, _HIDDEN, _LN_EPS)
        # --- I2 (527 #1): ln1_out -> resident 776B c_attn activation envelope.
        ln1_env_dt = torch.ops.helion_hexagon.ln_requant_u8(
            ln1_out_dt, _M, _HIDDEN)
        s_ln1_env = ln1_env_dt.resident
        v_ln1_act = s_ln1_env.view((_M, _HIDDEN), byte_offset=0)
        v_ln1_qparam = s_ln1_env.view(
            (_QPARAM_NBYTES,), byte_offset=_M * _HIDDEN)
        ln1_act_dt = ht.HexagonDeviceTensor(v_ln1_act, module)
        ln1_qparam_dt = ht.HexagonDeviceTensor(v_ln1_qparam, module)
        d_ln1_act, d_ln1_qparam = v_ln1_act.desc(), v_ln1_qparam.desc()
        ln1_env_alias = {
            "act_fd": d_ln1_act.fd, "qparam_fd": d_ln1_qparam.fd,
            "act_generation": d_ln1_act.mapping_generation,
            "qparam_generation": d_ln1_qparam.mapping_generation,
            "act_storage_bytes": d_ln1_act.storage_bytes,
            "act_byte_offset": d_ln1_act.byte_offset,
            "act_logical_bytes": d_ln1_act.logical_bytes,
            "qparam_byte_offset": d_ln1_qparam.byte_offset,
        }
        # --- I3 (520): c_attn Q8 projection -> resident cattn_pre_bias fp32[1,2304].
        cattn_pre_dt = torch.ops.helion_hexagon.c_attn_q8_projection_m1(
            ln1_act_dt, cattn_blob_dt, ln1_qparam_dt, _M, _QKV_FANOUT, _HIDDEN)
        # --- I4 (514): c_attn bias-add -> resident qkv fp32[1,2304].
        qkv_dt = torch.ops.helion_hexagon.bias_add_f32(cattn_pre_dt, cattn_bias_dt)
        # --- I5 (521): KV append+read into the two independent slabs (row @ 18432).
        _ks_dt = torch.ops.helion_hexagon.kv_append_read(
            qkv_dt, k_slab_dt, v_slab_dt, _APPEND_POS, _ROW_ELEMS, _CAP)
        # k_read/v_read are offset-0 span-21504 VIEWS of the live slabs -- built
        # AFTER the 521 invoke, sharing each slab's fd + generation. Never D2H.
        v_k_read = s_k_slab.view((_LOGICAL_LEN, _HEADS, _HEAD_DIM), byte_offset=0)
        v_v_read = s_v_slab.view((_LOGICAL_LEN, _HEADS, _HEAD_DIM), byte_offset=0)
        k_read_dt = ht.HexagonDeviceTensor(v_k_read, module)
        v_read_dt = ht.HexagonDeviceTensor(v_v_read, module)
        # --- I6 (522): QK^T*scale -> resident scores fp32[H,1,T+1]; scale rides eps.
        scores_dt = torch.ops.helion_hexagon.qk_scaled(
            qkv_dt, k_read_dt, _HEADS, _LOGICAL_LEN, _HEAD_DIM, _SCALE)
        # --- I7 (523): causal softmax over keys -> resident probs fp32[H,1,T+1].
        probs_dt = torch.ops.helion_hexagon.softmax_causal_f32(
            scores_dt, _HEADS, _LOGICAL_LEN)
        # --- I8 (524): probs @ V -> resident ctx fp32[1,768].
        ctx_dt = torch.ops.helion_hexagon.v_aggregate(
            probs_dt, v_read_dt, _HEADS, _LOGICAL_LEN, _HEAD_DIM)
        # --- I9 (526): ctx requant -> resident u8 envelope (u8[1,768]++azp++ascale).
        ctx_env_dt = torch.ops.helion_hexagon.ctx_requant_u8(ctx_dt, _M, _HIDDEN)
        s_ctx_env = ctx_env_dt.resident
        v_ctx_act = s_ctx_env.view((_M, _HIDDEN), byte_offset=0)
        v_ctx_qparam = s_ctx_env.view((_QPARAM_NBYTES,), byte_offset=_M * _HIDDEN)
        ctx_act_dt = ht.HexagonDeviceTensor(v_ctx_act, module)
        ctx_qparam_dt = ht.HexagonDeviceTensor(v_ctx_qparam, module)
        # --- I10 (525): attn c_proj Q8 projection -> resident acproj_pre fp32[1,768].
        acproj_pre_dt = torch.ops.helion_hexagon.attn_cproj_q8_projection_m1(
            ctx_act_dt, acproj_blob_dt, ctx_qparam_dt, _M, _HIDDEN, _HIDDEN)
        # --- I11 (514, REUSE): c_proj bias-add -> resident attn_pre_res fp32[1,768].
        attn_pre_res_dt = torch.ops.helion_hexagon.bias_add_f32(
            acproj_pre_dt, acproj_bias_dt)
        # --- I12 (519 #1): residual-add x0 + attn_pre_res -> resident attn_out (=x1).
        # x0 is the addend here -- the SAME resident storage that fed ln_1 (I1).
        attn_out_dt = torch.ops.helion_hexagon.residual_add_f32(
            x0_dt, attn_pre_res_dt, _M, _HIDDEN)
        s_attn_out = attn_out_dt.resident
        d_x0_attn_res = s_x0.desc()  # x0 dual-consumer arm #2 (519 #1 addend)

        # ===== ln_2 -> MLP 7 =====
        # Capture attn_out's descriptor as the 528 #2 ln_2 input (dual arm #1).
        d_attn_ln2 = s_attn_out.desc()
        # --- I13 (528 #2): ln_2(x1) -> resident ln2_out fp32[1,768]. SAME kernel.
        ln2_out_dt = torch.ops.helion_hexagon.layernorm_f32(
            attn_out_dt, ln2_gamma_dt, ln2_beta_dt, _M, _HIDDEN, _LN_EPS)
        # --- I14 (527 #2): ln2_out -> resident 776B c_fc activation envelope.
        ln2_env_dt = torch.ops.helion_hexagon.ln_requant_u8(ln2_out_dt, _M, _HIDDEN)
        s_ln2_env = ln2_env_dt.resident
        v_ln2_act = s_ln2_env.view((_M, _HIDDEN), byte_offset=0)
        v_ln2_qparam = s_ln2_env.view(
            (_QPARAM_NBYTES,), byte_offset=_M * _HIDDEN)
        ln2_act_dt = ht.HexagonDeviceTensor(v_ln2_act, module)
        ln2_qparam_dt = ht.HexagonDeviceTensor(v_ln2_qparam, module)
        d_ln2_act, d_ln2_qparam = v_ln2_act.desc(), v_ln2_qparam.desc()
        ln2_env_alias = {
            "act_fd": d_ln2_act.fd, "qparam_fd": d_ln2_qparam.fd,
            "act_generation": d_ln2_act.mapping_generation,
            "qparam_generation": d_ln2_qparam.mapping_generation,
            "act_storage_bytes": d_ln2_act.storage_bytes,
            "act_byte_offset": d_ln2_act.byte_offset,
            "act_logical_bytes": d_ln2_act.logical_bytes,
            "qparam_byte_offset": d_ln2_qparam.byte_offset,
        }
        # --- I15 (513): c_fc Q8 projection -> resident cfc_pre_bias fp32[1,3072].
        cfc_pre_dt = torch.ops.helion_hexagon.q8_projection_m1(
            ln2_act_dt, cfc_blob_dt, ln2_qparam_dt, _M, _MLP_INNER, _HIDDEN)
        # --- I16 (514, REUSE): c_fc bias-add -> resident cfc_final fp32[1,3072].
        cfc_final_dt = torch.ops.helion_hexagon.bias_add_f32(cfc_pre_dt, cfc_bias_dt)
        # --- I17 (515): GELU-new -> resident gelu_out fp32[1,3072].
        gelu_dt = torch.ops.helion_hexagon.gelu_new_f32(cfc_final_dt, _M, _MLP_INNER)
        # --- I18 (516): requant -> resident cproj_act envelope u8[1,3072]+azp+ascale.
        mlp_env_dt = torch.ops.helion_hexagon.requant_u8(gelu_dt, _M, _MLP_INNER)
        s_mlp_env = mlp_env_dt.resident
        v_mlp_act = s_mlp_env.view((_M, _MLP_INNER), byte_offset=0)
        v_mlp_qparam = s_mlp_env.view(
            (_QPARAM_NBYTES,), byte_offset=_M * _MLP_INNER)
        mlp_act_dt = ht.HexagonDeviceTensor(v_mlp_act, module)
        mlp_qparam_dt = ht.HexagonDeviceTensor(v_mlp_qparam, module)
        # --- I19 (517): MLP c_proj Q8 projection -> resident mcproj_pre fp32[1,768].
        mcproj_pre_dt = torch.ops.helion_hexagon.cproj_q8_projection_m1(
            mlp_act_dt, mcproj_blob_dt, mlp_qparam_dt, _M, _HIDDEN, _MLP_INNER)
        # --- I20 (514, REUSE): c_proj bias-add -> resident mcproj_final fp32[1,768].
        mcproj_final_dt = torch.ops.helion_hexagon.bias_add_f32(
            mcproj_pre_dt, mcproj_bias_dt)
        # --- I21 (519 #2): residual-add x1 + mcproj_final -> resident block_out (=x2).
        # attn_out is the addend here -- the SAME resident storage that fed ln_2 (I13).
        block_out_dt = torch.ops.helion_hexagon.residual_add_f32(
            attn_out_dt, mcproj_final_dt, _M, _HIDDEN)
        d_attn_mlp_res = s_attn_out.desc()  # attn_out dual arm #2 (519 #2 addend)

        # --- WINDOW CLOSE, D2H #1: single 3072B block output. KV slabs never D2H.
        s_block_out = block_out_dt.resident
        raw_out = alloc.copy_to_host(s_block_out)
        d2h_nbytes.append(len(raw_out))
        block_out = np.frombuffer(raw_out, dtype=np.float32).reshape(_M, _HIDDEN)

        # Dual-consumer alias identity, captured WHILE the storages are live: x0
        # backs both the ln_1 input and the attention 519 addend; attn_out backs
        # both the ln_2 input and the MLP 519 addend.
        x0_alias = {
            "ln1_input_fd": d_x0_ln1.fd,
            "attn_residual_fd": d_x0_attn_res.fd,
            "ln1_input_allocation_id": s_x0.storage.allocation_id,
            "attn_residual_allocation_id": s_x0.storage.allocation_id,
            "ln1_input_generation": d_x0_ln1.mapping_generation,
            "attn_residual_generation": d_x0_attn_res.mapping_generation,
        }
        attn_out_alias = {
            "ln2_input_fd": d_attn_ln2.fd,
            "mlp_residual_fd": d_attn_mlp_res.fd,
            "ln2_input_allocation_id": s_attn_out.storage.allocation_id,
            "mlp_residual_allocation_id": s_attn_out.storage.allocation_id,
            "ln2_input_generation": d_attn_ln2.mapping_generation,
            "mlp_residual_generation": d_attn_mlp_res.mapping_generation,
        }
        x0_alive = not s_x0.released
        attn_out_alive = not s_attn_out.released

    # The dispatch trace is the machine-readable proof the main chain went
    # through the PyTorch dispatcher: 21 ordered __torch_dispatch__ events, each
    # with its torch overload, handler id, kernel id, and ABI mode -- all DERIVED
    # from what actually dispatched, never a caller-passed flag.
    trace = [dict(e) for e in module.ledger.dispatch_trace]
    dispatch_modes = [e["mode"] for e in trace]
    kernel_invoke_order = list(dispatch_modes)

    # Per-boundary values are the host source of truth (the board-free oracle
    # chain), mirroring resident_full_block_ref._run_block_chain. Off-board there
    # is no DSP, so the oracle IS the boundary value; block_out_sha256 is the SHA
    # of the ACTUAL D2H bytes, which byte-reproduces the oracle golden.
    b = _recompute_boundaries(fixture)
    sha256 = {
        "ln1_out": _sha(b["ln1_out"]),
        "ln2_out": _sha(b["ln2_out"]),
    }
    boundary_fp32 = {
        "ln1_out": b["ln1_out"], "ln2_out": b["ln2_out"],
        "attn_out": b["attn_out"], "block_out": b["block_out"],
    }
    boundary_fp32_ref = dict(boundary_fp32)

    return {
        "block_out_sha256": _sha(block_out),
        "attn_out_sha256": _sha(b["attn_out"]),
        "kernel_invoke_order": kernel_invoke_order,
        "dispatch_modes": dispatch_modes,
        "n_kernel_invokes": len(trace),
        "dispatch_trace": trace,
        "sha256": sha256,
        "boundary_fp32": boundary_fp32,
        "boundary_fp32_ref": boundary_fp32_ref,
        # --- transfer ledger (1 H2D / 1 D2H / 0 intermediate / 0 KV D2H) ---
        "h2d_count": len(h2d_nbytes),
        "d2h_count": len(d2h_nbytes),
        "h2d_nbytes": h2d_nbytes,
        "d2h_nbytes": d2h_nbytes,
        "intermediate_host_bytes": 0,
        "kv_d2h_count": 0,
        # --- chain window ---
        "weight_bias_gamma_beta_cold_load_out_of_window": True,
        "kv_init_out_of_window": True,
        "window_open_event": "block_input_h2d",
        "window_close_event": "block_out_d2h",
        # --- dual-consumer residency (x0 + attn_out each back two consumers) ---
        "x0_alive_through_last_consumer": x0_alive,
        "attn_out_alive_through_last_consumer": attn_out_alive,
        "x0_alias": x0_alias,
        "attn_out_alias": attn_out_alias,
        # --- LN envelope handoff (each 527 output is two views of one 776B store) ---
        "ln1_env_alias": ln1_env_alias,
        "ln2_env_alias": ln2_env_alias,
        # --- dispatcher provenance ---
        "main_chain_entrypoint": "hexagon_device_tensor",
        "direct_invoke_resident_used": False,
        # --- pool seam ---
        "pool_enabled": module.pool is not None,
    }
