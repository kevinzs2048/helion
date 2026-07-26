"""Phase F-A6.3a (RED): board-free full GPT-2 layer-0 BLOCK decode residency
chain -- the runtime/dispatcher layer that joins the accepted attention (F-A5)
and MLP (F-A4) slices into ONE transformer block, adding the two glue ops 528
(LayerNorm) and 527 (LN requant).

These are RED tests: ``run_full_block_residency_chain`` and the 528/527 public
torch ops do NOT exist yet, and the committed ``qualcomm_f_a6_fixtures/`` bytes
land with GREEN, so every test here FAILS today. That is the intended RED state
for the F-A6.3a segment (design + red only; GREEN is gated on Worker-B's F-B7.4
runtime freeze). The driver import is LAZY (inside ``_run``) so each test reports
its own failure rather than a module-collection error.

What the tests lock (design doc PHASE_F_A6_3A_FULL_BLOCK_RUNTIME_DESIGN.md §6):

* the frozen 21-invoke public-op order
    528 527  520 514 521 522 523 524 526 525 514 519  528 527  513 514 515 516 517 514 519
  DERIVED from ``module.ledger.dispatch_trace``, never driver-prefilled;
* mode 518 never appears;
* ONE block-input H2D (fp32[1,768]/3072B), ONE block-output D2H (3072B),
  intermediate host bytes = 0, KV D2H = 0; weights/bias/gamma/beta + KV slabs
  cold-loaded OUT of window;
* attn_out is BOTH the ln_2 (528 #2) input AND the MLP residual addend (519 #2);
  x0 is BOTH the ln_1 (528 #1) input AND the attention residual addend (519 #1);
  both dual-consumer aliases stay live through their last consumer;
* each LN 527 envelope's act view + qparam view are two views of ONE 776B
  resident storage (offset 0 and offset M*N);
* entrypoint is HexagonDeviceTensor, no direct invoke_resident, no host numeric
  substitute; the optional pool= seam defaults to no fixed pool;
* per-boundary numerics reproduce the frozen F-B7.1 goldens
  (block_out 14dd915f, attn_out e2de6318, ln1_out afac98b9, ln2_out ccaaa5e0);
* ZERO drift on the existing attention/MLP dispatcher, the ABI mode map, and the
  resident valid-mode set.

Off-board a faithful in-process runner model (``_FullBlockResidentRunnerModel``)
resolves every operand by fd+byte_offset and dispatches by mode through the host
source of truth (the same oracles the accepted slices use), extended with the
528/527 LayerNorm branches. It carries fp32 across every ABI boundary.
"""

from __future__ import annotations

import base64
import hashlib
import unittest
from pathlib import Path

import numpy as np

from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device import resident_attention_ref as attn
from helion._compiler.qualcomm.device import resident_layernorm_ref as lnref
from helion._compiler.qualcomm.device import resident_mlp_ref as mlp
from helion._compiler.qualcomm.device import resident_q8_ref as rq8
from helion._compiler.qualcomm.device.hexagon_session_observe import (
    ObservableSessionMixin,
)

_A6_FIX = Path(__file__).resolve().parent / "qualcomm_f_a6_fixtures"

_HEADS = 12
_HEAD_DIM = 64
_HIDDEN = 768
_QKV_FANOUT = 2304
_MLP_INNER = 3072
_CAP = 16
_APPEND_POS = 6
_ROW_ELEMS = _HEADS * _HEAD_DIM              # 768
_ROW_BYTES = _ROW_ELEMS * 4                  # 3072
_SLAB_BYTES = _CAP * _ROW_BYTES              # 49152
_APPEND_BYTE_OFFSET = _APPEND_POS * _ROW_BYTES   # 18432
_LOGICAL_LEN = _APPEND_POS + 1               # 7
_KV_READ_BYTES = _LOGICAL_LEN * _ROW_BYTES   # 21504
_SCALE = 0.125
_LN_EPS = lnref.LN_EPS                        # 1e-5
_BLOCK_IN_BYTES = _HIDDEN * 4                 # 3072
_LN_ENV_BYTES = _HIDDEN + 8                   # 776
_ENV_AB, _ENV_REL = 2e-3, 2e-3

# The frozen 21-invoke public-op order (F-B7 / resident_full_block_ref).
_INVOKE_ORDER = (
    528, 527, 520, 514, 521, 522, 523, 524, 526, 525, 514, 519,
    528, 527, 513, 514, 515, 516, 517, 514, 519,
)

# Frozen F-B7.1 boundary goldens (strict-fp32 LN). attn_out + ln1_env UNCHANGED
# from F-A5; ln1_out / ln2_out / ln2_env / block_out are the F-A6.1.1 values.
_BLOCK_OUT_SHA = "14dd915f826b8281d7031dc9f8afcac0a614a018fd74c58654a4f48a9e13affe"
_ATTN_OUT_SHA = "e2de63181fe2bd4ec94e7d03f51167c040912d32a703d8f54e27125c73064f6e"
_LN1_OUT_SHA = "afac98b96874ee73387cb3e15d3da8c015e374593d7a1ddb40b0f209dc5509a8"
_LN2_OUT_SHA = "ccaaa5e0daf500dddced9893a280ef4764506c8db0dc6a562774379ea96415f6"


def _sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _envelope_ok(got, golden) -> bool:
    g = np.ascontiguousarray(golden, dtype=np.float64)
    d = np.abs(np.ascontiguousarray(got, dtype=np.float64) - g)
    return bool(np.all(d <= _ENV_AB + _ENV_REL * np.abs(g)))


def _load_fixture() -> dict:
    """Load the committed F-A6 block fixture (lands with GREEN, absent in RED).

    Mirrors qualcomm_f_a5_fixtures/: x0 block input, both LN gamma/beta pairs,
    attention + MLP weight blobs/biases, two independent KV slab inits.
    """
    def _b(name: str) -> bytes:
        return (_A6_FIX / f"{name}.bin").read_bytes()

    return {
        "x0": _b("x0"),
        "ln1_gamma": _b("ln1_gamma"), "ln1_beta": _b("ln1_beta"),
        "ln2_gamma": _b("ln2_gamma"), "ln2_beta": _b("ln2_beta"),
        "cattn_blob": _b("cattn_blob"), "cattn_bias": _b("cattn_bias"),
        "acproj_blob": _b("acproj_blob"), "acproj_bias": _b("acproj_bias"),
        "cfc_blob": _b("cfc_blob"), "cfc_bias": _b("cfc_bias"),
        "mcproj_blob": _b("mcproj_blob"), "mcproj_bias": _b("mcproj_bias"),
        "k_slab_init": _b("k_slab_init"), "v_slab_init": _b("v_slab_init"),
        # F-A6.5 two-token loop: the position-7 block input (an independent
        # hidden row, NOT t0's block_out). Absent in the single-token F-A6.3/4
        # paths, additive here so the loop driver can source t1's H2D from it.
        "x0_t1": _b("x0_t1"),
        # F-A6.6 cross-layer: layer-1's own weights / LN params / KV past, so the
        # cross-layer runner can run the frozen 21-invoke chain a SECOND time for
        # layer-1. There is NO l1_x0 -- layer-1's x0 is layer-0's device
        # block_out threaded across the seam (no H2D). These keys are additive;
        # the single-layer F-A6.3/4/5 driver paths never read them.
        "l1_ln1_gamma": _b("l1_ln1_gamma"), "l1_ln1_beta": _b("l1_ln1_beta"),
        "l1_ln2_gamma": _b("l1_ln2_gamma"), "l1_ln2_beta": _b("l1_ln2_beta"),
        "l1_cattn_blob": _b("l1_cattn_blob"),
        "l1_cattn_bias": _b("l1_cattn_bias"),
        "l1_acproj_blob": _b("l1_acproj_blob"),
        "l1_acproj_bias": _b("l1_acproj_bias"),
        "l1_cfc_blob": _b("l1_cfc_blob"), "l1_cfc_bias": _b("l1_cfc_bias"),
        "l1_mcproj_blob": _b("l1_mcproj_blob"),
        "l1_mcproj_bias": _b("l1_mcproj_bias"),
        "l1_k_slab_init": _b("l1_k_slab_init"),
        "l1_v_slab_init": _b("l1_v_slab_init"),
    }


class _FullBlockResidentRunnerModel(ObservableSessionMixin):
    """Faithful off-board 21-invoke full-block runner: resolves every operand by
    fd+byte_offset, dispatches by mode through the host source of truth, leaves
    output resident. Merges the accepted attention (520-526, 514, 519, 521) and
    MLP (513, 515, 516, 517) mode branches, and adds the two NEW glue branches:

    * mode 528 -> lnref.resident_layernorm(x, gamma, beta, eps=eps)  (LN, 3 in)
    * mode 527 -> lnref.resident_ln_requant_u8(x, M, N) -> 776B envelope

    ONE 528 kernel serves ln_1 AND ln_2 (gamma/beta ordinary operands). eps rides
    the ABI eps/scalar field exactly as the mode-522 scale does. Carries fp32
    across EVERY ABI boundary (no fp64 crosses the wire).

    is_board = False -- an in-process numeric model may not claim the DSP FD
    marker, so it returns rc=0 WITHOUT the board evidence record. Mixes in the
    F-A4.5 ObservableSessionMixin so a FakeSession carries the SAME named
    request-event contract as a production ResidentSession.
    """

    is_board = False

    def __init__(self) -> None:
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            RESIDENT_TENSOR_ABI_VERSION,
        )
        self._init_observation()
        self.ready = {"resident_tensor_abi": RESIDENT_TENSOR_ABI_VERSION}
        self.ops: list[str] = []
        self.payloads: list[dict] = []
        self._by_id: dict[str, dict] = {}
        self._by_fd: dict[int, str] = {}
        self._next_id = 0
        self._next_fd = 500
        self._generation = 1

    def _resolve(self, desc: dict) -> dict:
        aid = self._by_fd.get(desc["fd"])
        if aid is None:
            raise AssertionError(f"unknown-fd {desc['fd']}")
        rb = self._by_id[aid]
        if desc["mapping_generation"] != rb["generation"]:
            raise AssertionError("stale-gen")
        if desc["storage_bytes"] != rb["nbytes"]:
            raise AssertionError("storage-skew")
        end = desc["byte_offset"] + desc["logical_bytes"]
        if desc["byte_offset"] < 0 or desc["logical_bytes"] < 0 or end > rb["nbytes"]:
            raise AssertionError("oob")
        return rb

    def _view(self, desc: dict) -> memoryview:
        rb = self._resolve(desc)
        off = desc["byte_offset"]
        return memoryview(rb["mem"])[off:off + desc["logical_bytes"]]

    def _f32(self, desc, shape):
        return np.frombuffer(bytes(self._view(desc)), dtype=np.float32).reshape(shape)

    def _apply(self, payload: dict) -> None:
        mode = payload.get("mode", 0)
        m, n, k = payload["M"], payload["N"], payload["K"]
        eps = payload.get("eps", 0.0)
        ins = payload["inputs"]
        out = payload["output"]

        if mode == 528:  # LayerNorm (shape-generic, REUSED for ln_1 AND ln_2)
            x = self._f32(ins[0], (m, n))
            gamma = np.frombuffer(bytes(self._view(ins[1])), dtype=np.float32)
            beta = np.frombuffer(bytes(self._view(ins[2])), dtype=np.float32)
            r = lnref.resident_layernorm(x, gamma, beta, eps=float(eps))
            payload_bytes = r.astype(np.float32).tobytes()
        elif mode == 527:  # LN out fp32[M,N] -> 776B u8 envelope (forwards to 516)
            x = self._f32(ins[0], (m, n))
            q_u8, azp_s8, ascale = lnref.resident_ln_requant_u8(x, M=m, N=n)
            azp_u8 = np.array([int(azp_s8) + 128], dtype=np.int32)
            asc = np.array([ascale], dtype=np.float32)
            payload_bytes = q_u8.tobytes() + azp_u8.tobytes() + asc.tobytes()
        elif mode == 520:  # c_attn Q8 projection -> pre_bias [1,2304]
            act = np.frombuffer(bytes(self._view(ins[0])), dtype=np.uint8)
            blob = bytes(self._view(ins[1]))
            q = bytes(self._view(ins[2]))
            r = attn.resident_c_attn_q8_projection(act, blob, q, M=m, N=n, K=k)
            payload_bytes = r.astype(np.float32).tobytes()
        elif mode == 514:  # bias-add (shape-generic, REUSED 5x)
            pre = self._f32(ins[0], (m, n))
            bias = np.frombuffer(bytes(self._view(ins[1])), dtype=np.float32)
            r = rq8.resident_bias_add(pre, bias)
            payload_bytes = r.astype(np.float32).tobytes()
        elif mode == 521:  # KV append: append decode row into each fixed slab
            qkv = self._f32(ins[0], (1, _QKV_FANOUT))
            append_pos = m
            k_new = qkv[0, _HIDDEN:2 * _HIDDEN].reshape(_HEADS, _HEAD_DIM)
            v_new = qkv[0, 2 * _HIDDEN:3 * _HIDDEN].reshape(_HEADS, _HEAD_DIM)
            rbv = self._resolve(ins[1])
            v_slab = np.frombuffer(bytes(rbv["mem"]), dtype=np.float32).reshape(
                _CAP, _HEADS, _HEAD_DIM).copy()
            v_slab[append_pos] = np.ascontiguousarray(v_new, dtype=np.float32)
            rbv["mem"][:] = v_slab.astype(np.float32).tobytes()
            rbk = self._resolve(out)
            k_slab = np.frombuffer(bytes(rbk["mem"]), dtype=np.float32).reshape(
                _CAP, _HEADS, _HEAD_DIM).copy()
            k_slab[append_pos] = np.ascontiguousarray(k_new, dtype=np.float32)
            payload_bytes = k_slab.astype(np.float32).tobytes()
        elif mode == 522:  # QK^T*scale -> scores [H,1,T+1]; scale rides eps
            qkv = self._f32(ins[0], (1, _QKV_FANOUT))
            q_heads = qkv[0, 0:_HIDDEN].reshape(_HEADS, _HEAD_DIM)
            logical = n
            k_read = self._f32(ins[1], (logical, _HEADS, _HEAD_DIM))
            r = attn.resident_qk_scaled(q_heads, k_read, scale=float(eps))
            payload_bytes = r.astype(np.float32).tobytes()
        elif mode == 523:  # causal softmax over keys -> probs [H,1,T+1]
            scores = self._f32(ins[0], (m, 1, n))
            r = attn.resident_softmax_causal_f32(scores)
            payload_bytes = r.astype(np.float32).tobytes()
        elif mode == 524:  # probs @ V -> ctx [1,H*d]; in1 = kv_read (v_read half)
            probs = self._f32(ins[0], (m, 1, n))
            logical = n
            v_read = self._f32(ins[1], (logical, _HEADS, _HEAD_DIM))
            r = attn.resident_v_aggregate(probs, v_read)
            payload_bytes = r.astype(np.float32).tobytes()
        elif mode == 526:  # ctx requant -> u8 envelope (776B)
            ctx = self._f32(ins[0], (m, n))
            q_u8, azp_s8, ascale = attn.resident_ctx_requant_u8(ctx, M=m, N=n)
            azp_u8 = np.array([int(azp_s8) + 128], dtype=np.int32)
            asc = np.array([ascale], dtype=np.float32)
            payload_bytes = q_u8.tobytes() + azp_u8.tobytes() + asc.tobytes()
        elif mode == 525:  # attn c_proj Q8 projection -> pre_bias [1,768]
            act = np.frombuffer(bytes(self._view(ins[0])), dtype=np.uint8)
            blob = bytes(self._view(ins[1]))
            q = bytes(self._view(ins[2]))
            r = attn.resident_attn_cproj_q8_projection(act, blob, q, M=m, N=n, K=k)
            payload_bytes = r.astype(np.float32).tobytes()
        elif mode == 513:  # MLP c_fc Q8 projection -> pre_bias [1,3072]
            act = np.frombuffer(bytes(self._view(ins[0])), dtype=np.uint8)
            blob = bytes(self._view(ins[1]))
            q = bytes(self._view(ins[2]))
            r = rq8.resident_q8_projection(act, blob, q, M=m, N=n, K=k)
            payload_bytes = r.astype(np.float32).tobytes()
        elif mode == 515:  # GELU-new -> [1,3072]
            x = self._f32(ins[0], (m, n))
            r = mlp.resident_gelu_new(x)
            payload_bytes = r.astype(np.float32).tobytes()
        elif mode == 516:  # MLP requant -> 3080B envelope
            x = self._f32(ins[0], (m, n))
            q_u8, azp_s8, ascale = mlp.resident_requant_u8(x, M=m, N=n)
            azp_u8 = np.array([int(azp_s8) + 128], dtype=np.int32)
            asc = np.array([ascale], dtype=np.float32)
            payload_bytes = q_u8.tobytes() + azp_u8.tobytes() + asc.tobytes()
        elif mode == 517:  # MLP c_proj Q8 projection -> pre_bias [1,768]
            act = np.frombuffer(bytes(self._view(ins[0])), dtype=np.uint8)
            blob = bytes(self._view(ins[1]))
            q = bytes(self._view(ins[2]))
            r = mlp.resident_cproj_q8_projection(act, blob, q, M=m, N=n, K=k)
            payload_bytes = r.astype(np.float32).tobytes()
        elif mode == 519:  # residual add -> [1,768] (reused for attn_out AND block_out)
            x = self._f32(ins[0], (m, n))
            proj = self._f32(ins[1], (m, n))
            r = mlp.resident_residual_add(x, proj)
            payload_bytes = r.astype(np.float32).tobytes()
        else:
            raise AssertionError(f"unknown-mode {mode}")

        rb = self._resolve(out)
        off = out["byte_offset"]
        rb["mem"][off:off + len(payload_bytes)] = payload_bytes

    def _request(self, payload: dict, timeout: float | None = None) -> dict:
        op = payload["op"]
        self.record_request_event(op)
        self.ops.append(op)
        self.payloads.append(payload)
        if op == "buffer_alloc":
            aid = f"blk{self._next_id}"
            fd = self._next_fd
            self._next_id += 1
            self._next_fd += 1
            nbytes = payload["nbytes"]
            self._by_id[aid] = {"fd": fd, "mem": bytearray(nbytes),
                                "nbytes": nbytes, "generation": self._generation}
            self._by_fd[fd] = aid
            return {"allocation_id": aid, "fd": fd, "nbytes": nbytes}
        if op == "buffer_copy_h2d":
            rb = self._by_id[payload["allocation_id"]]
            data = base64.b64decode(payload["data_b64"])
            off = payload["byte_offset"]
            rb["mem"][off:off + len(data)] = data
            return {"copied": len(data)}
        if op == "buffer_copy_d2h":
            rb = self._by_id[payload["allocation_id"]]
            off = payload["byte_offset"]
            n = payload["nbytes"]
            data = bytes(rb["mem"][off:off + n])
            return {"data_b64": base64.b64encode(data).decode("ascii")}
        if op == "buffer_release":
            rb = self._by_id.pop(payload["allocation_id"], None)
            if rb is not None:
                self._by_fd.pop(rb["fd"], None)
            return {"released": 1}
        if op == "invoke_resident":
            self._apply(payload)
            return {"rpc_rc": 0, "abi_path": "in_process_model"}
        raise AssertionError(f"unknown op {op!r}")


def _run(pool=None) -> dict:
    """Drive the full-block chain through the (not-yet-existent) public driver.

    The import is LAZY so this raises ImportError in RED (driver absent) rather
    than failing module collection; every test that calls it reports its own
    failure. At GREEN it resolves to the real board-free driver.
    """
    from helion._compiler.qualcomm.device.resident_full_block_driver import (
        run_full_block_residency_chain,
    )
    return run_full_block_residency_chain(
        _FullBlockResidentRunnerModel(), _load_fixture(), pool=pool)


class TestFullBlockInvokeOrderDerived(unittest.TestCase):
    """(1)+(2) The 21-invoke public-op order is exactly the frozen sequence and
    is DERIVED from the live dispatch trace, not driver-prefilled."""

    def test_invoke_order_exactly_twentyone_kernels(self) -> None:
        ev = _run()
        self.assertEqual(tuple(ev["kernel_invoke_order"]), _INVOKE_ORDER)
        self.assertEqual(tuple(ev["dispatch_modes"]), _INVOKE_ORDER)
        self.assertEqual(ev["n_kernel_invokes"], 21)

    def test_dispatch_trace_is_derived_not_asserted(self) -> None:
        ev = _run()
        trace = ev["dispatch_trace"]
        self.assertEqual(len(trace), 21)
        self.assertEqual([e["mode"] for e in trace], list(_INVOKE_ORDER))

    def test_suborder_split_matches_ref(self) -> None:
        ev = _run()
        o = tuple(ev["kernel_invoke_order"])
        self.assertEqual(o[0:2], (528, 527))       # ln_1 -> requant
        self.assertEqual(o[2:12],
                         (520, 514, 521, 522, 523, 524, 526, 525, 514, 519))
        self.assertEqual(o[12:14], (528, 527))     # ln_2 -> requant
        self.assertEqual(o[14:21], (513, 514, 515, 516, 517, 514, 519))

    def test_528_reused_for_ln1_and_ln2_one_kernel_id(self) -> None:
        ev = _run()
        trace = ev["dispatch_trace"]
        self.assertEqual(trace[0]["mode"], 528)
        self.assertEqual(trace[12]["mode"], 528)
        self.assertEqual(trace[0]["kernel_id"], "f_a6_layernorm_f32")
        self.assertEqual(trace[12]["kernel_id"], "f_a6_layernorm_f32")

    def test_527_reused_for_both_ln_boundaries_one_kernel_id(self) -> None:
        ev = _run()
        trace = ev["dispatch_trace"]
        self.assertEqual(trace[1]["mode"], 527)
        self.assertEqual(trace[13]["mode"], 527)
        self.assertEqual(trace[1]["kernel_id"], "f_a6_ln_requant_u8")
        self.assertEqual(trace[13]["kernel_id"], "f_a6_ln_requant_u8")


class TestFullBlockNoBannedMode(unittest.TestCase):
    """(3) Mode 518 (deleted) never appears in modes or trace."""

    def test_mode_518_never_appears(self) -> None:
        ev = _run()
        self.assertNotIn(518, ev["dispatch_modes"])
        self.assertNotIn(518, ev["kernel_invoke_order"])
        self.assertNotIn(518, [e["mode"] for e in ev["dispatch_trace"]])


class TestFullBlockTransferLedger(unittest.TestCase):
    """(4)+(5) ONE block-input H2D, ONE block-output D2H, zero intermediate host
    bytes, KV never D2H, cold-loads out of window."""

    def test_single_h2d_single_d2h_zero_intermediate(self) -> None:
        ev = _run()
        self.assertEqual(ev["h2d_count"], 1)
        self.assertEqual(tuple(ev["h2d_nbytes"]), (_BLOCK_IN_BYTES,))
        self.assertEqual(ev["d2h_count"], 1)
        self.assertEqual(tuple(ev["d2h_nbytes"]), (_BLOCK_IN_BYTES,))
        self.assertEqual(ev["intermediate_host_bytes"], 0)
        self.assertEqual(ev["kv_d2h_count"], 0)

    def test_cold_load_out_of_window(self) -> None:
        ev = _run()
        self.assertIs(ev["weight_bias_gamma_beta_cold_load_out_of_window"], True)
        self.assertIs(ev["kv_init_out_of_window"], True)
        self.assertEqual(ev["window_open_event"], "block_input_h2d")
        self.assertEqual(ev["window_close_event"], "block_out_d2h")


class TestFullBlockDualConsumerAliases(unittest.TestCase):
    """(6)+(7) x0 is BOTH ln_1 input AND attention residual addend; attn_out is
    BOTH ln_2 input AND MLP residual addend; both stay live through their last
    consumer with a stable fd/generation/offset/span alias."""

    def test_x0_alive_through_attention_residual(self) -> None:
        ev = _run()
        self.assertIs(ev["x0_alive_through_last_consumer"], True)

    def test_attn_out_alive_through_mlp_residual(self) -> None:
        ev = _run()
        self.assertIs(ev["attn_out_alive_through_last_consumer"], True)

    def test_attn_out_is_ln2_input_and_mlp_addend_same_storage(self) -> None:
        ev = _run()
        a = ev["attn_out_alias"]
        # the ln_2 (528 #2) input desc and the MLP 519 addend desc share
        # attn_out's fd + allocation_id + mapping_generation.
        self.assertEqual(a["ln2_input_fd"], a["mlp_residual_fd"])
        self.assertEqual(a["ln2_input_allocation_id"], a["mlp_residual_allocation_id"])
        self.assertEqual(a["ln2_input_generation"], a["mlp_residual_generation"])

    def test_x0_is_ln1_input_and_attn_addend_same_storage(self) -> None:
        ev = _run()
        a = ev["x0_alias"]
        self.assertEqual(a["ln1_input_fd"], a["attn_residual_fd"])
        self.assertEqual(a["ln1_input_allocation_id"], a["attn_residual_allocation_id"])
        self.assertEqual(a["ln1_input_generation"], a["attn_residual_generation"])


class TestFullBlockEnvelopeHandoff(unittest.TestCase):
    """(8) Each LN 527 envelope's act view + qparam view are two views of ONE
    776B resident storage (offset 0 and offset M*N)."""

    def test_ln1_envelope_two_views_one_storage(self) -> None:
        ev = _run()
        a = ev["ln1_env_alias"]
        self.assertEqual(a["act_fd"], a["qparam_fd"])
        self.assertEqual(a["act_generation"], a["qparam_generation"])
        self.assertEqual(a["act_storage_bytes"], _LN_ENV_BYTES)
        self.assertEqual(a["act_byte_offset"], 0)
        self.assertEqual(a["act_logical_bytes"], _HIDDEN)
        self.assertEqual(a["qparam_byte_offset"], _HIDDEN)

    def test_ln2_envelope_two_views_one_storage(self) -> None:
        ev = _run()
        a = ev["ln2_env_alias"]
        self.assertEqual(a["act_fd"], a["qparam_fd"])
        self.assertEqual(a["act_generation"], a["qparam_generation"])
        self.assertEqual(a["act_storage_bytes"], _LN_ENV_BYTES)
        self.assertEqual(a["act_byte_offset"], 0)
        self.assertEqual(a["act_logical_bytes"], _HIDDEN)
        self.assertEqual(a["qparam_byte_offset"], _HIDDEN)


class TestFullBlockEntrypoint(unittest.TestCase):
    """(9) Entry is HexagonDeviceTensor; no direct invoke_resident, no host
    numeric substitute on any path."""

    def test_main_chain_entrypoint_hexagon_device_tensor(self) -> None:
        ev = _run()
        self.assertEqual(ev["main_chain_entrypoint"], "hexagon_device_tensor")
        self.assertIs(ev["direct_invoke_resident_used"], False)


class TestFullBlockNumerics(unittest.TestCase):
    """(10) Per-boundary numerics reproduce the frozen F-B7.1 goldens."""

    def test_final_block_out_matches_frozen_golden(self) -> None:
        ev = _run()
        self.assertEqual(ev["block_out_sha256"], _BLOCK_OUT_SHA)

    def test_attn_out_matches_frozen_golden(self) -> None:
        ev = _run()
        self.assertEqual(ev["attn_out_sha256"], _ATTN_OUT_SHA)

    def test_ln_outputs_match_frozen_goldens(self) -> None:
        ev = _run()
        self.assertEqual(ev["sha256"]["ln1_out"], _LN1_OUT_SHA)
        self.assertEqual(ev["sha256"]["ln2_out"], _LN2_OUT_SHA)

    def test_fp32_boundaries_under_frozen_envelope(self) -> None:
        ev = _run()
        for key in ("ln1_out", "ln2_out", "attn_out", "block_out"):
            got = ev["boundary_fp32"][key]
            golden = ev["boundary_fp32_ref"][key]
            self.assertTrue(_envelope_ok(got, golden),
                            f"{key} outside 2e-3/2e-3 envelope")


class TestFullBlockPoolSeam(unittest.TestCase):
    """(11) pool= is an OPTIONAL seam; this segment implements NO fixed pool."""

    def test_pool_kwarg_optional_defaults_none(self) -> None:
        ev = _run(pool=None)
        self.assertEqual(ev["block_out_sha256"], _BLOCK_OUT_SHA)
        self.assertIs(ev["pool_enabled"], False)


class TestFullBlockZeroDrift(unittest.TestCase):
    """(12) The existing attention/MLP ABI mode map and valid-mode set are
    unchanged by the new 528/527 ops. This is a stability pin: it must hold both
    before and after the new ops land."""

    def test_existing_mode_bindings_unchanged(self) -> None:
        # The accepted attention (F-A5) and MLP (F-A4) kernel-ids still resolve to
        # their frozen modes, and 518 stays unbound.
        self.assertEqual(abi.resident_mode_for("f_a3_bias_add_f32"), 514)
        self.assertEqual(abi.resident_mode_for("f_a5_c_attn_q8_projection_m1"), 520)
        self.assertEqual(abi.resident_mode_for("f_a5_attn_cproj_q8_projection_m1"), 525)
        self.assertEqual(abi.resident_mode_for("f_a4_cproj_q8_projection_m1"), 517)
        self.assertNotIn(518, abi.RESIDENT_VALID_MODES)

    def test_new_glue_modes_bound_but_isolated(self) -> None:
        self.assertEqual(abi.resident_mode_for("f_a6_layernorm_f32"), 528)
        self.assertEqual(abi.resident_mode_for("f_a6_ln_requant_u8"), 527)
        self.assertIn(528, abi.RESIDENT_VALID_MODES)
        self.assertIn(527, abi.RESIDENT_VALID_MODES)


class TestFullBlockFixture(unittest.TestCase):
    """The committed F-A6 fixture dir lands with GREEN; absent in RED."""

    def test_fixture_files_present(self) -> None:
        for name in ("x0", "ln1_gamma", "ln1_beta", "ln2_gamma", "ln2_beta",
                     "cattn_blob", "cattn_bias", "acproj_blob", "acproj_bias",
                     "cfc_blob", "cfc_bias", "mcproj_blob", "mcproj_bias",
                     "k_slab_init", "v_slab_init"):
            self.assertTrue((_A6_FIX / f"{name}.bin").exists(),
                            f"{name}.bin missing")

    def test_fixture_sha256_matches_manifest(self) -> None:
        import json
        manifest = json.loads((_A6_FIX / "manifest.json").read_text())
        for name, expected in manifest["sha256_file"].items():
            actual = hashlib.sha256(
                (_A6_FIX / f"{name}.bin").read_bytes()).hexdigest()
            self.assertEqual(actual, expected, f"{name} SHA mismatch")

    def test_kv_slabs_are_separate_storage_bytes(self) -> None:
        k = (_A6_FIX / "k_slab_init.bin").read_bytes()
        v = (_A6_FIX / "v_slab_init.bin").read_bytes()
        self.assertEqual(len(k), _SLAB_BYTES)
        self.assertEqual(len(v), _SLAB_BYTES)
        self.assertNotEqual(_sha(np.frombuffer(k, dtype=np.uint8)),
                            _sha(np.frombuffer(v, dtype=np.uint8)))


if __name__ == "__main__":
    unittest.main()
