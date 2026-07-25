"""Phase F-A5.3 board-free attention/KV dispatcher + resident driver tests.

The GPT-2 layer-0 M=1 attention thin-slice
(c_attn+bias -> KV append/read -> QK^T*scale -> softmax -> V-agg -> ctx requant
-> attn c_proj+bias -> residual) driven end-to-end through
``HexagonDeviceTensor.__torch_dispatch__``. Ten kernel invokes in the frozen
F-B6 order (520 -> 514 -> 521 -> 522 -> 523 -> 524 -> 526 -> 525 -> 514 -> 519);
mode 518 never appears; mode 514 is REUSED for both bias-adds (distinct invoke,
distinct shape). Off-board a faithful in-process runner model resolves every
operand by fd+byte_offset and carries fp32 across every ABI boundary (no fp64
crosses the wire), so the u8 boundaries stay byte-exact and the fp32 boundaries
match the frozen F-B6 goldens under the 2e-3+2e-3|golden| envelope.
"""

from __future__ import annotations

import base64
import hashlib
import unittest
from pathlib import Path

import numpy as np

from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device import resident_attention_ref as attn
from helion._compiler.qualcomm.device import resident_mlp_ref as mlp
from helion._compiler.qualcomm.device import resident_q8_ref as rq8
from helion._compiler.qualcomm.device.hexagon_session_observe import (
    ObservableSessionMixin,
)
from helion._compiler.qualcomm.device.resident_attention_driver import (
    run_attention_residency_chain,
)

_A5_FIX = Path(__file__).resolve().parent / "qualcomm_f_a5_fixtures"

_HEADS = 12
_HEAD_DIM = 64
_HIDDEN = 768
_QKV_FANOUT = 2304
_CAP = 16
_APPEND_POS = 6
_ROW_ELEMS = _HEADS * _HEAD_DIM          # 768
_ROW_BYTES = _ROW_ELEMS * 4              # 3072
_SLAB_BYTES = _CAP * _ROW_BYTES          # 49152
_APPEND_BYTE_OFFSET = _APPEND_POS * _ROW_BYTES   # 18432
_LOGICAL_LEN = _APPEND_POS + 1           # 7
_KV_READ_BYTES = _LOGICAL_LEN * _ROW_BYTES       # 21504
_SCALE = 0.125
_ENV_AB, _ENV_REL = 2e-3, 2e-3


def _sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _envelope_ok(got, golden) -> bool:
    g = np.ascontiguousarray(golden, dtype=np.float64)
    d = np.abs(np.ascontiguousarray(got, dtype=np.float64) - g)
    return bool(np.all(d <= _ENV_AB + _ENV_REL * np.abs(g)))


def _load_fixture() -> dict:
    return {
        "cattn_envelope": (_A5_FIX / "cattn_envelope.bin").read_bytes(),
        "cattn_blob": (_A5_FIX / "cattn_blob.bin").read_bytes(),
        "cattn_bias": (_A5_FIX / "cattn_bias.bin").read_bytes(),
        "cproj_blob": (_A5_FIX / "cproj_blob.bin").read_bytes(),
        "cproj_bias": (_A5_FIX / "cproj_bias.bin").read_bytes(),
        "residual_in": (_A5_FIX / "residual_in.bin").read_bytes(),
        "k_slab_init": (_A5_FIX / "k_slab_init.bin").read_bytes(),
        "v_slab_init": (_A5_FIX / "v_slab_init.bin").read_bytes(),
    }


class _AttnResidentRunnerModel(ObservableSessionMixin):
    """Faithful off-board ten-invoke attention/KV runner: resolves every operand
    by fd+byte_offset, dispatches by mode through the host source of truth
    (resident_attention_ref + resident_q8_ref + resident_mlp_ref oracles), leaves
    output resident. Carries fp32 across EVERY ABI boundary -- the fp32 scores are
    fed straight into the softmax (no fp64 accumulator shortcut crosses the wire),
    which still byte-reproduces ctx_act_u8 and matches every fp32 boundary under
    the frozen 2e-3/2e-3 envelope.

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

        if mode == 520:  # c_attn Q8 projection -> pre_bias [1,2304]
            act = np.frombuffer(bytes(self._view(ins[0])), dtype=np.uint8)
            blob = bytes(self._view(ins[1]))
            q = bytes(self._view(ins[2]))
            r = attn.resident_c_attn_q8_projection(act, blob, q, M=m, N=n, K=k)
            payload_bytes = r.astype(np.float32).tobytes()
        elif mode == 514:  # bias-add (shape-generic, REUSED for both bias invokes)
            pre = self._f32(ins[0], (m, n))
            bias = np.frombuffer(bytes(self._view(ins[1])), dtype=np.float32)
            r = rq8.resident_bias_add(pre, bias)
            payload_bytes = r.astype(np.float32).tobytes()
        elif mode == 521:  # KV append: append decode row into each fixed slab
            # in0 = qkv [1,2304] (the full c_attn+bias output). M encodes append_pos.
            # in1 = V slab (own storage, mutated in place). out = K slab (own
            # storage, appended in place). Both slabs keep their fd/generation --
            # only append_pos's row changes; the reads are slab VIEWS the driver
            # builds after this invoke (offset 0, span 21504), NOT a fresh buffer.
            qkv = self._f32(ins[0], (1, _QKV_FANOUT))
            append_pos = m
            k_new = qkv[0, _HIDDEN:2 * _HIDDEN].reshape(_HEADS, _HEAD_DIM)
            v_new = qkv[0, 2 * _HIDDEN:3 * _HIDDEN].reshape(_HEADS, _HEAD_DIM)
            # V slab (input, own storage): append in place.
            rbv = self._resolve(ins[1])
            v_slab = np.frombuffer(bytes(rbv["mem"]), dtype=np.float32).reshape(
                _CAP, _HEADS, _HEAD_DIM).copy()
            v_slab[append_pos] = np.ascontiguousarray(v_new, dtype=np.float32)
            rbv["mem"][:] = v_slab.astype(np.float32).tobytes()
            # K slab (output, own storage): append in place. The generic tail
            # rewrites the full slab bytes at offset 0 (idempotent for rows != 6).
            rbk = self._resolve(out)
            k_slab = np.frombuffer(bytes(rbk["mem"]), dtype=np.float32).reshape(
                _CAP, _HEADS, _HEAD_DIM).copy()
            k_slab[append_pos] = np.ascontiguousarray(k_new, dtype=np.float32)
            payload_bytes = k_slab.astype(np.float32).tobytes()
        elif mode == 522:  # QK^T*scale -> scores [H,1,T+1]; scale rides eps
            # in0 = qkv (for q heads), in1 = kv_read (k_read half). M=H,N=T+1,K=d.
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
        elif mode == 526:  # ctx requant -> u8 envelope (u8[1,768] ++ azp i32 ++ ascale f32)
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
        elif mode == 519:  # residual add -> attn_out [1,768]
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
            aid = f"attn{self._next_id}"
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


_INVOKE_ORDER = (520, 514, 521, 522, 523, 524, 526, 525, 514, 519)

# The frozen F-B6 boundary goldens the ten-invoke chain reproduces. u8 boundaries
# are byte-exact SHAs; fp32 boundaries are judged under the 2e-3/2e-3 envelope
# against resident_attention_ref._B_FREEZE_SHA (recompute) -- see the envelope
# test below. attn_out is the single D2H result.
_FROZEN = attn._B_FREEZE_SHA
_ATTN_OUT_SHA = "e2de63181fe2bd4ec94e7d03f51167c040912d32a703d8f54e27125c73064f6e"
_CTX_ACT_U8_SHA = "62518ff24f2db5576d76f5b64dbe5050a9111411529a180850be88b066c509b0"


class TestAttentionResidencyDriver(unittest.TestCase):
    def _run(self):
        return run_attention_residency_chain(
            _AttnResidentRunnerModel(), _load_fixture())

    def test_final_attn_out_matches_frozen_golden(self) -> None:
        ev = self._run()
        self.assertEqual(ev["attn_out_sha256"], _ATTN_OUT_SHA)

    def test_invoke_order_exactly_ten_kernels(self) -> None:
        ev = self._run()
        self.assertEqual(tuple(ev["kernel_invoke_order"]), _INVOKE_ORDER)
        self.assertEqual(tuple(ev["dispatch_modes"]), _INVOKE_ORDER)
        self.assertEqual(ev["n_kernel_invokes"], 10)

    def test_dispatch_trace_is_derived_not_asserted(self) -> None:
        ev = self._run()
        trace = ev["dispatch_trace"]
        self.assertEqual(len(trace), 10)
        self.assertEqual([e["mode"] for e in trace], list(_INVOKE_ORDER))

    def test_mode_518_never_appears(self) -> None:
        ev = self._run()
        self.assertNotIn(518, ev["dispatch_modes"])
        self.assertNotIn(518, ev["kernel_invoke_order"])

    def test_two_514_bias_adds_reuse_op_distinct_shapes(self) -> None:
        ev = self._run()
        trace = ev["dispatch_trace"]
        # invoke #1 (c_attn bias) and invoke #8 (c_proj bias) both route the SAME
        # public op and dispatch mode 514, but are distinct invokes with distinct
        # shapes (N=2304 vs N=768).
        self.assertEqual(trace[1]["mode"], 514)
        self.assertEqual(trace[8]["mode"], 514)
        self.assertEqual(trace[1]["kernel_id"], "f_a3_bias_add_f32")
        self.assertEqual(trace[8]["kernel_id"], "f_a3_bias_add_f32")
        shapes = ev["bias_add_shapes"]
        self.assertEqual(tuple(shapes[0]), (1, _QKV_FANOUT))
        self.assertEqual(tuple(shapes[1]), (1, _HIDDEN))

    def test_projections_carry_own_identity(self) -> None:
        ev = self._run()
        trace = ev["dispatch_trace"]
        self.assertEqual(trace[0]["mode"], 520)
        self.assertEqual(trace[0]["kernel_id"], "f_a5_c_attn_q8_projection_m1")
        self.assertEqual(trace[7]["mode"], 525)
        self.assertEqual(trace[7]["kernel_id"], "f_a5_attn_cproj_q8_projection_m1")
        self.assertNotEqual(trace[0]["kernel_id"], trace[7]["kernel_id"])

    def test_transfer_ledger_two_h2d_one_d2h_zero_intermediate(self) -> None:
        ev = self._run()
        # Window opens at c_attn envelope H2D + residual H2D; only final attn_out
        # 3072B D2H. KV never D2H, intermediates never touch the host.
        self.assertEqual(ev["h2d_count"], 2)
        self.assertEqual(ev["d2h_count"], 1)
        self.assertEqual(tuple(ev["h2d_nbytes"]), (776, 3072))
        self.assertEqual(tuple(ev["d2h_nbytes"]), (3072,))
        self.assertEqual(ev["intermediate_host_bytes"], 0)
        self.assertEqual(ev["kv_d2h_count"], 0)

    def test_kv_slabs_are_two_independent_storages(self) -> None:
        ev = self._run()
        kv = ev["kv_residency"]
        # K and V are SEPARATE storages: distinct fds, distinct allocation ids.
        self.assertNotEqual(kv["k_slab_fd"], kv["v_slab_fd"])
        self.assertNotEqual(kv["k_slab_allocation_id"], kv["v_slab_allocation_id"])
        self.assertEqual(kv["k_slab_bytes"], _SLAB_BYTES)
        self.assertEqual(kv["v_slab_bytes"], _SLAB_BYTES)

    def test_521_append_writes_own_row_at_append_byte_offset(self) -> None:
        ev = self._run()
        kv = ev["kv_residency"]
        self.assertEqual(kv["append_byte_offset"], _APPEND_BYTE_OFFSET)
        self.assertEqual(kv["append_pos"], _APPEND_POS)

    def test_521_reads_share_fd_generation_offset_span_with_slab(self) -> None:
        ev = self._run()
        kv = ev["kv_residency"]
        # k_read shares fd + mapping_generation with the K slab, offset=0, span=21504.
        self.assertEqual(kv["k_read_fd"], kv["k_slab_fd"])
        self.assertEqual(kv["k_read_generation"], kv["k_slab_generation"])
        self.assertEqual(kv["k_read_byte_offset"], 0)
        self.assertEqual(kv["k_read_logical_bytes"], _KV_READ_BYTES)
        # v_read shares fd + mapping_generation with the V slab, offset=0, span=21504.
        self.assertEqual(kv["v_read_fd"], kv["v_slab_fd"])
        self.assertEqual(kv["v_read_generation"], kv["v_slab_generation"])
        self.assertEqual(kv["v_read_byte_offset"], 0)
        self.assertEqual(kv["v_read_logical_bytes"], _KV_READ_BYTES)

    def test_kv_slab_not_recycled_while_live_view_unreleased(self) -> None:
        ev = self._run()
        kv = ev["kv_residency"]
        self.assertIs(kv["slab_alive_through_read"], True)

    def test_weights_bias_kv_cold_load_out_of_window(self) -> None:
        ev = self._run()
        self.assertIs(ev["weight_bias_cold_load_out_of_window"], True)
        self.assertIs(ev["kv_init_out_of_window"], True)
        self.assertEqual(ev["window_open_event"], "cattn_activation_h2d")
        self.assertEqual(ev["window_close_event"], "attn_out_d2h")

    def test_main_chain_entrypoint_hexagon_device_tensor(self) -> None:
        ev = self._run()
        self.assertEqual(ev["main_chain_entrypoint"], "hexagon_device_tensor")
        self.assertIs(ev["direct_invoke_resident_used"], False)

    def test_u8_boundaries_byte_exact_vs_b_freeze(self) -> None:
        ev = self._run()
        self.assertEqual(ev["sha256"]["ctx_act_u8"], _CTX_ACT_U8_SHA)

    def test_fp32_boundaries_under_frozen_envelope(self) -> None:
        ev = self._run()
        # Every fp32 boundary matches the frozen F-B6 golden under 2e-3/2e-3. The
        # driver carries fp32 across every ABI boundary; the recomputed reference
        # values are judged against the frozen SHAs' underlying arrays.
        for key in ("cattn_pre_bias", "qkv", "scores", "probs", "ctx",
                    "cproj_pre_bias", "attn_pre_res", "attn_out",
                    "kv_k_read", "kv_v_read"):
            got = ev["boundary_fp32"][key]
            golden = ev["boundary_fp32_ref"][key]
            self.assertTrue(_envelope_ok(got, golden),
                            f"{key} outside 2e-3/2e-3 envelope")

    def test_all_frozen_shas_reproduced(self) -> None:
        ev = self._run()
        for key, expected in _FROZEN.items():
            if key in ev["sha256"]:
                self.assertEqual(ev["sha256"][key], expected,
                                 f"{key} SHA drift vs F-B6 freeze")


class TestAttentionResidencyPoolSeam(unittest.TestCase):
    def test_pool_kwarg_is_optional_and_defaults_none(self) -> None:
        # F-A5.4 reserves an OPTIONAL pool= seam; this segment does NOT implement
        # the real fixed pool. Absent, the chain must run over a fresh
        # context/allocator (NOT silently adopt a host allocator).
        ev = run_attention_residency_chain(
            _AttnResidentRunnerModel(), _load_fixture(), pool=None)
        self.assertEqual(ev["attn_out_sha256"], _ATTN_OUT_SHA)
        self.assertIs(ev["pool_enabled"], False)


class TestAttentionFixtureIdentity(unittest.TestCase):
    def test_fixture_files_present(self) -> None:
        for name in ("cattn_envelope", "cattn_blob", "cattn_bias", "cproj_blob",
                     "cproj_bias", "residual_in", "k_slab_init", "v_slab_init"):
            self.assertTrue((_A5_FIX / f"{name}.bin").exists())

    def test_fixture_sha256_matches_manifest(self) -> None:
        import json
        manifest = json.loads((_A5_FIX / "manifest.json").read_text())
        for name, expected in manifest["sha256_file"].items():
            actual = hashlib.sha256(
                (_A5_FIX / f"{name}.bin").read_bytes()).hexdigest()
            self.assertEqual(actual, expected, f"{name} SHA mismatch")

    def test_kv_slabs_are_separate_storage_bytes(self) -> None:
        # The two initial slabs are separate storages; their bytes DIFFER.
        k = (_A5_FIX / "k_slab_init.bin").read_bytes()
        v = (_A5_FIX / "v_slab_init.bin").read_bytes()
        self.assertEqual(len(k), _SLAB_BYTES)
        self.assertEqual(len(v), _SLAB_BYTES)
        self.assertNotEqual(_sha(np.frombuffer(k, dtype=np.uint8)),
                            _sha(np.frombuffer(v, dtype=np.uint8)))


if __name__ == "__main__":
    unittest.main()


