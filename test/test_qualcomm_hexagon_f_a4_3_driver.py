"""Phase F-A4.3 (driver): the full GPT-2 layer-0 MLP thin-slice residency chain
runs its SEVEN kernels through ``__torch_dispatch__`` and emits the evidence the
frozen F-B5.2 single-value judge (d80b137d) reads.

The chain (F-B5.2 invoke order ``513 -> 514 -> 515 -> 516 -> 517 -> 514 -> 519``):

* K1 513 c_fc Q8 projection      : act_u8[1,768] + cfc_blob + cfc_qparam -> cfc_pre_bias fp32[1,3072]
* K2 514 c_fc bias-add           : cfc_pre_bias + cfc_bias -> cfc_final fp32[1,3072]
* K3 515 GELU-new                : cfc_final -> gelu_out fp32[1,3072]
* K4 516 requant                 : gelu_out -> cproj_act envelope u8[3072]+azp+ascale (3080B)
* K5 517 c_proj Q8 projection    : cproj_act_u8 + cproj_blob + cproj_qparam -> cproj_pre_bias fp32[1,768]
* K6 514 c_proj bias-add (REUSE) : cproj_pre_bias + cproj_bias -> cproj_final fp32[1,768]
* K7 519 residual-add            : residual_in + cproj_final -> residual_out fp32[1,768]

Frozen resident-arm ledger (F-B5.2 c1): exactly 2 H2D (776B c_fc envelope +
3072B residual_in) and 1 D2H (3072B residual_out), ZERO intermediate host bytes
-- every inter-kernel boundary moves by fd+offset reference. mode 518 never
appears. These tests drive the chain over a faithful off-board 7-mode runner
model (resolves resident bytes by fd+byte_offset, computes via the host source
of truth) and assert the invoke order, the ledger, per-boundary bit-exactness vs
B's frozen goldens, and that the dispatch trace is DERIVED, not asserted.
"""

from __future__ import annotations

import base64
import unittest
from pathlib import Path

import numpy as np

from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device import resident_mlp_ref as mlp
from helion._compiler.qualcomm.device import resident_q8_ref as rq8
from helion._compiler.qualcomm.device.hexagon_session_observe import (
    ObservableSessionMixin,
)
from helion._compiler.qualcomm.device.resident_mlp_driver import (
    run_mlp_residency_chain,
)

_A3_FIX = Path(__file__).resolve().parent / "qualcomm_f_a3_fixtures"
_A4_FIX = Path(__file__).resolve().parent / "qualcomm_f_a4_fixtures"
_M = 1
_CFC_K, _CFC_N = 768, 3072
_CPROJ_K, _CPROJ_N = 3072, 768

_GOLDEN = {
    "cfc_pre_bias": "fa00950724fb110b0701f2ad7aa1ece51ef2c464abef1d2f0b21c015e26353fe",
    "cfc_final": "6c26bf5a9db3bfcdf380d4aec901242301acc86f287779135db1164765cfc00c",
    "gelu_out": "9672196e2d8087e88808c657c5d3261dba90611727184e82fa8fe91cdb7d7957",
    "cproj_act_u8": "4794824e30d3e15a08e560bcab1021ec891268164326401db9eec83fefa01de3",
    "cproj_pre_bias": "88c36ac1ef56a30ae2073d683bde20f09c80c98d1b1d7c0e5ab13c0899c3d6d3",
    "cproj_final": "7593b77626da616dc5a555d57105c23ec4bae4a2da83dfdcae3a733a1d7bdff4",
    "residual_out": "fed2f5f4e98ed215f7edf221048434612e0e2c514212cf421f18d2d670575ecc",
}
_INVOKE_ORDER = (513, 514, 515, 516, 517, 514, 519)


def _load_fixture() -> dict:
    return {
        "cfc_blob": (_A3_FIX / "cfc_blob.bin").read_bytes(),
        "cfc_bias": (_A3_FIX / "cfc_bias.bin").read_bytes(),
        "cfc_envelope": (_A3_FIX / "cfc_envelope.bin").read_bytes(),
        "cproj_blob": (_A4_FIX / "cproj_blob.bin").read_bytes(),
        "cproj_bias": (_A4_FIX / "cproj_bias.bin").read_bytes(),
        "residual_in": (_A4_FIX / "residual_in.bin").read_bytes(),
    }


def _sha(arr: np.ndarray) -> str:
    return mlp._sha(arr)


class _MLPResidentRunnerModel(ObservableSessionMixin):
    """Faithful off-board 7-mode runner: resolves every operand by fd+byte_offset,
    dispatches by mode through the host source of truth (resident_mlp_ref +
    resident_q8_ref oracles), leaves output resident.

    is_board = False -- an in-process numeric model may not claim the DSP
    FD+offset marker, so it returns rc=0 WITHOUT the board evidence record.

    It mixes in the F-A4.5 ``ObservableSessionMixin`` so a FakeSession carries the
    SAME named request-event contract as a production ``ResidentSession``. The
    legacy ``.ops`` list is retained (additive) so the F-A4.4 fail-loud test that
    reads ``session.ops`` is unaffected.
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

    def _apply(self, payload: dict) -> None:
        mode = payload.get("mode", 0)
        m, n, k = payload["M"], payload["N"], payload["K"]
        ins = payload["inputs"]
        out = payload["output"]

        if mode == 513:  # c_fc Q8 projection
            act = np.frombuffer(bytes(self._view(ins[0])), dtype=np.uint8)
            blob = bytes(self._view(ins[1]))
            in2 = bytes(self._view(ins[2]))
            result = rq8.resident_q8_projection(act, blob, in2, M=m, N=n, K=k)
            payload_bytes = result.astype(np.float32).tobytes()
        elif mode == 514:  # bias-add (shape-generic, reused)
            pre = np.frombuffer(bytes(self._view(ins[0])), dtype=np.float32).reshape(m, n)
            bias = np.frombuffer(bytes(self._view(ins[1])), dtype=np.float32)
            result = rq8.resident_bias_add(pre, bias)
            payload_bytes = result.astype(np.float32).tobytes()
        elif mode == 515:  # GELU-new
            x = np.frombuffer(bytes(self._view(ins[0])), dtype=np.float32).reshape(m, n)
            result = mlp.resident_gelu_new(x)
            payload_bytes = result.astype(np.float32).tobytes()
        elif mode == 516:  # requant -> full 3080B envelope
            x = np.frombuffer(bytes(self._view(ins[0])), dtype=np.float32).reshape(m, n)
            q_u8, azp_s8, ascale = mlp.resident_requant_u8(x, M=m, N=n)
            # Pack the full envelope: u8[M,N] + azp_u8 int32[M] + ascale fp32[M]
            azp_u8 = np.array([azp_s8 + 128], dtype=np.int32)
            ascale_arr = np.array([ascale], dtype=np.float32)
            payload_bytes = q_u8.tobytes() + azp_u8.tobytes() + ascale_arr.tobytes()
        elif mode == 517:  # c_proj Q8 projection (own identity, delegates to 513 core)
            act = np.frombuffer(bytes(self._view(ins[0])), dtype=np.uint8)
            blob = bytes(self._view(ins[1]))
            in2 = bytes(self._view(ins[2]))
            result = mlp.resident_cproj_q8_projection(act, blob, in2, M=m, N=n, K=k)
            payload_bytes = result.astype(np.float32).tobytes()
        elif mode == 519:  # residual add
            x = np.frombuffer(bytes(self._view(ins[0])), dtype=np.float32).reshape(m, n)
            proj = np.frombuffer(bytes(self._view(ins[1])), dtype=np.float32).reshape(m, n)
            result = mlp.resident_residual_add(x, proj)
            payload_bytes = result.astype(np.float32).tobytes()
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
            aid = f"mlp{self._next_id}"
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


class TestMLPResidencyDriver(unittest.TestCase):
    def _run(self):
        ctx_session = _MLPResidentRunnerModel()
        return run_mlp_residency_chain(ctx_session, _load_fixture())

    def test_final_residual_out_matches_frozen_golden(self) -> None:
        ev = self._run()
        self.assertEqual(ev["residual_out_sha256"], _GOLDEN["residual_out"])

    def test_invoke_order_exactly_seven_kernels(self) -> None:
        ev = self._run()
        self.assertEqual(tuple(ev["kernel_invoke_order"]), _INVOKE_ORDER)
        self.assertEqual(tuple(ev["dispatch_modes"]), _INVOKE_ORDER)
        self.assertEqual(ev["n_kernel_invokes"], 7)

    def test_resident_arm_ledger_two_h2d_one_d2h_zero_intermediate(self) -> None:
        ev = self._run()
        self.assertEqual(ev["h2d_count"], 2)
        self.assertEqual(ev["d2h_count"], 1)
        self.assertEqual(tuple(ev["h2d_nbytes"]), (776, 3072))
        self.assertEqual(tuple(ev["d2h_nbytes"]), (3072,))
        self.assertEqual(ev["intermediate_host_bytes"], 0)

    def test_per_boundary_bitexact_vs_b_freeze(self) -> None:
        ev = self._run()
        for key in ("cfc_pre_bias", "cfc_final", "gelu_out", "cproj_act_u8",
                    "cproj_pre_bias", "cproj_final"):
            self.assertEqual(ev["sha256"][key], _GOLDEN[key])

    def test_mode_518_never_appears(self) -> None:
        ev = self._run()
        self.assertNotIn(518, ev["dispatch_modes"])
        self.assertNotIn(518, ev["kernel_invoke_order"])

    def test_dispatch_trace_derived_not_asserted(self) -> None:
        ev = self._run()
        trace = ev["dispatch_trace"]
        self.assertEqual(len(trace), 7)
        self.assertEqual([e["mode"] for e in trace], list(_INVOKE_ORDER))
        # The c_fc and c_proj bias-adds both route through the SAME public op
        # (bias_add_f32), both dispatch mode 514, but are distinct in invoke order.
        k_ids = [e["kernel_id"] for e in trace]
        self.assertEqual(k_ids[1], "f_a3_bias_add_f32")  # c_fc bias
        self.assertEqual(k_ids[5], "f_a3_bias_add_f32")  # c_proj bias (REUSE)

    def test_requant_envelope_full_3080B(self) -> None:
        ev = self._run()
        # requant produces the FULL envelope: u8[1,3072] + azp int32 + ascale fp32 = 3080B
        self.assertEqual(ev["requant_envelope_nbytes"], 3080)
        self.assertEqual(ev["requant_azp_u8"], 12)  # u8-domain (s8 -116 + 128)

    def test_requant_two_views_share_one_storage_disjoint_spans(self) -> None:
        ev = self._run()
        a = ev["requant_alias_view"]
        # SAME backing: one fd, one mapping_generation, one 3080B storage.
        self.assertEqual(a["act_fd"], a["qparam_fd"])
        self.assertEqual(a["act_generation"], a["qparam_generation"])
        self.assertEqual(a["act_storage_bytes"], a["qparam_storage_bytes"])
        self.assertEqual(a["act_storage_bytes"], 3080)
        # DISTINCT spans: act = u8[1,3072] at offset 0; qparam = 8B at offset 3072.
        self.assertEqual(a["act_byte_offset"], 0)
        self.assertEqual(a["act_logical_bytes"], 3072)
        self.assertEqual(a["qparam_byte_offset"], 3072)
        self.assertEqual(a["qparam_logical_bytes"], 8)
        # Disjoint: act span ends exactly where qparam span begins, no overlap.
        self.assertEqual(
            a["act_byte_offset"] + a["act_logical_bytes"], a["qparam_byte_offset"])
        self.assertLessEqual(
            a["qparam_byte_offset"] + a["qparam_logical_bytes"],
            a["act_storage_bytes"])

    def test_cproj_projection_carries_own_identity_not_513(self) -> None:
        ev = self._run()
        trace = ev["dispatch_trace"]
        # mode 517 (c_proj projection) is distinct from mode 513 (c_fc projection)
        self.assertIn(513, [e["mode"] for e in trace])
        self.assertIn(517, [e["mode"] for e in trace])
        self.assertNotEqual(trace[0]["kernel_id"], trace[4]["kernel_id"])
        self.assertEqual(trace[4]["kernel_id"], "f_a4_cproj_q8_projection_m1")

    def test_weight_bias_cold_load_out_of_window(self) -> None:
        ev = self._run()
        self.assertIs(ev["weight_bias_cold_load_out_of_window"], True)
        self.assertEqual(ev["window_open_event"], "cfc_activation_h2d")
        self.assertEqual(ev["window_close_event"], "residual_out_d2h")

    def test_main_chain_entrypoint_hexagon_device_tensor(self) -> None:
        ev = self._run()
        self.assertEqual(ev["main_chain_entrypoint"], "hexagon_device_tensor")
        self.assertIs(ev["direct_invoke_resident_used"], False)


class TestMLPResidencyDriverFixture(unittest.TestCase):
    def test_fixture_files_present(self) -> None:
        for name in ("cfc_blob.bin", "cfc_bias.bin", "cfc_envelope.bin"):
            self.assertTrue((_A3_FIX / name).exists())
        for name in ("cproj_blob.bin", "cproj_bias.bin", "residual_in.bin"):
            self.assertTrue((_A4_FIX / name).exists())

    def test_fixture_sha256_matches_manifest(self) -> None:
        import hashlib
        import json
        manifest = json.loads((_A4_FIX / "manifest.json").read_text())
        for name, expected in manifest["sha256_file"].items():
            actual = hashlib.sha256((_A4_FIX / f"{name}.bin").read_bytes()).hexdigest()
            self.assertEqual(actual, expected, f"{name} SHA mismatch")

