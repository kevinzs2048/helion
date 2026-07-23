"""Phase F-A3.3 (driver): the Q8 residency driver runs the real GPT-2 layer-0
``mlp.c_fc`` chain over the committed real material and emits the evidence record
the frozen F-B3 judge reads -- mode 513 -> resident pre_bias -> mode 514 -> final.

The driver is the host orchestration the aten dispatcher cannot express (aten
does not decompose into the custom Q8 kernels): it preloads the weight blob and
bias OUT of the chain window into general resident storage, opens the window at
the single 776B activation H2D (activation + qparam as two views of one
allocation), invokes K1 (mode 513) leaving the pre_bias resident, invokes K2
(mode 514) reading that resident pre_bias and the resident bias by reference,
pulls the final home in one D2H, and closes the window -- with ZERO intermediate
host bytes and no weight/bias re-transfer in-window.

These tests drive it over a faithful off-board runner model (addresses resident
bytes by fd+byte_offset, computes via the host source of truth) and assert:

* the final result is bit-exact vs the frozen F-B3 golden Z sha;
* the transfer ledger is exactly 1 H2D (776B) + 2 invokes + 1 D2H (12288B);
* K1.out and K2.in are the SAME resident storage (fd/generation/offset/span);
* intermediate host bytes are 0 and no host-pull path was taken;
* the chain window opens at activation_h2d and closes at final_d2h, with the
  weight/bias cold load accounted OUT of window and 0 reload in-window.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from helion._compiler.qualcomm.device import resident_q8_ref as rq8
from helion._compiler.qualcomm.device.resident_q8_driver import (
    run_q8_residency_chain,
)

_FIXTURE_DIR = Path(__file__).resolve().parent / "qualcomm_f_a3_fixtures"
_M, _K, _N = 1, 768, 3072
_GOLDEN_Z_SHA = (
    "6c26bf5a9db3bfcdf380d4aec901242301acc86f287779135db1164765cfc00c")
_PRE_BIAS_SHA = (
    "fa00950724fb110b0701f2ad7aa1ece51ef2c464abef1d2f0b21c015e26353fe")
_WEIGHT_SHA = (
    "ec6e4c78cf0bd2d4271d4374f9cc48864cbb5b5c68d55086c797db3e24c3a9a4")
_BIAS_SHA = (
    "d71a74a230d32edd0a3e2562ba65a4cbc8ca1d1ff918a5f53468b0d096ad0086")


def _load_fixture() -> dict:
    blob = (_FIXTURE_DIR / "cfc_blob.bin").read_bytes()
    bias = (_FIXTURE_DIR / "cfc_bias.bin").read_bytes()
    envelope = (_FIXTURE_DIR / "cfc_envelope.bin").read_bytes()
    return {"blob": blob, "bias": bias, "envelope": envelope}


class _Q8ResidentRunnerModel:
    """Faithful off-board runner: resolves every operand by fd+byte_offset,
    dispatches by mode through the host source of truth, leaves output resident.

    is_board is False -- an in-process numeric model may not claim the DSP
    FD+offset marker, so it returns rc=0 WITHOUT the board evidence record.
    """

    is_board = False

    def __init__(self) -> None:
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            RESIDENT_TENSOR_ABI_VERSION,
        )
        self.ready = {"resident_tensor_abi": RESIDENT_TENSOR_ABI_VERSION}
        self.ops: list[str] = []
        self.payloads: list[dict] = []
        self._by_id: dict[str, dict] = {}
        self._by_fd: dict[int, str] = {}
        self._next_id = 0
        self._next_fd = 400
        self._generation = 1

    def _resolve(self, desc: dict) -> dict:
        aid = self._by_fd.get(desc["fd"])
        if aid is None:
            raise AssertionError("unknown-fd")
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
        from helion._compiler.qualcomm.device import abi
        mode = payload.get("mode", 0)
        m, n, k = payload["M"], payload["N"], payload["K"]
        ins = payload["inputs"]
        out = payload["output"]
        if mode == abi.RESIDENT_KERNEL_MODES["f_a3_q8_projection_m1"]:
            act = np.frombuffer(bytes(self._view(ins[0])), dtype=np.uint8)
            blob = bytes(self._view(ins[1]))
            in2 = bytes(self._view(ins[2]))
            pre = rq8.resident_q8_projection(act, blob, in2, M=m, N=n, K=k)
            payload_bytes = pre.astype(np.float32).tobytes()
        elif mode == abi.RESIDENT_KERNEL_MODES["f_a3_bias_add_f32"]:
            pre = np.frombuffer(
                bytes(self._view(ins[0])), dtype=np.float32).reshape(m, n)
            bias = np.frombuffer(bytes(self._view(ins[1])), dtype=np.float32)
            final = rq8.resident_bias_add(pre, bias)
            payload_bytes = final.astype(np.float32).tobytes()
        else:
            raise AssertionError("bad-mode")
        rb = self._resolve(out)
        off = out["byte_offset"]
        rb["mem"][off:off + len(payload_bytes)] = payload_bytes

    def _request(self, payload: dict, timeout: float | None = None) -> dict:
        op = payload["op"]
        self.ops.append(op)
        self.payloads.append(payload)
        if op == "buffer_alloc":
            aid = f"q{self._next_id}"
            fd = self._next_fd
            self._next_id += 1
            self._next_fd += 1
            nbytes = payload["nbytes"]
            self._by_id[aid] = {"fd": fd, "mem": bytearray(nbytes),
                                "nbytes": nbytes, "generation": self._generation}
            self._by_fd[fd] = aid
            return {"allocation_id": aid, "fd": fd, "nbytes": nbytes}
        if op == "buffer_copy_h2d":
            import base64
            rb = self._by_id[payload["allocation_id"]]
            data = base64.b64decode(payload["data_b64"])
            off = payload["byte_offset"]
            rb["mem"][off:off + len(data)] = data
            return {"copied": len(data)}
        if op == "buffer_copy_d2h":
            import base64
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


class TestQ8ResidencyDriver(unittest.TestCase):
    def _run(self):
        ctx_session = _Q8ResidentRunnerModel()
        return run_q8_residency_chain(ctx_session, _load_fixture())

    def test_final_matches_frozen_golden(self) -> None:
        ev = self._run()
        self.assertEqual(ev["z_output_sha256"], _GOLDEN_Z_SHA)
        self.assertEqual(ev["pre_bias_ref_sha256"], _PRE_BIAS_SHA)

    def test_kernel_identity(self) -> None:
        ev = self._run()
        self.assertEqual(ev["model_case"], "gpt2.layer0.mlp.c_fc")
        self.assertEqual(tuple(ev["kernel_ids"]),
                         ("f_a3_q8_projection_m1", "f_a3_bias_add_f32"))
        self.assertEqual(tuple(ev["kernel_invoke_order"]),
                         ("f_a3_q8_projection_m1", "f_a3_bias_add_f32"))
        self.assertEqual(ev["resident_entry_abi_version"], 3)
        self.assertEqual(ev["kernel_modes"]["f_a3_q8_projection_m1"], 513)
        self.assertEqual(ev["kernel_modes"]["f_a3_bias_add_f32"], 514)
        self.assertIs(ev["legacy_mode_used"], False)
        self.assertIs(ev["legacy_invoke_used"], False)
        self.assertIs(ev["host_bias_used"], False)
        self.assertEqual(ev["output_delivery"], "device_storage")
        self.assertEqual(ev["weight_sha256"], _WEIGHT_SHA)
        self.assertEqual(ev["bias_sha256"], _BIAS_SHA)
        self.assertEqual(ev["golden_z_sha256"], _GOLDEN_Z_SHA)

    def test_transfer_ledger(self) -> None:
        ev = self._run()
        self.assertEqual(ev["h2d_count"], 1)
        self.assertEqual(ev["d2h_count"], 1)
        self.assertEqual(ev["n_kernel_invokes"], 2)
        self.assertEqual(ev["h2d_envelope_nbytes"], 776)
        self.assertEqual(ev["d2h_nbytes"], 12288)
        self.assertEqual(ev["weight_bias_retransfer_in_window"], 0)

    def test_residency(self) -> None:
        ev = self._run()
        self.assertIs(ev["weight_resident_after_preload"], True)
        self.assertIs(ev["bias_resident_after_preload"], True)
        self.assertEqual(ev["intermediate_host_bytes"], 0)
        for flag in ("cpu_pull_used", "numpy_pull_used", "bytes_pull_used",
                     "file_pull_used", "implicit_cpu_fallback",
                     "pre_bias_value_exposed"):
            self.assertIs(ev[flag], False, flag)

    def test_k1_out_is_k2_in_same_storage(self) -> None:
        ev = self._run()
        k1_out = ev["k1_out_descriptor"]
        k2_in = ev["k2_in_descriptor"]
        for f in ("alloc_id", "generation", "byte_offset", "nbytes",
                  "shape", "strides", "dtype", "device"):
            self.assertEqual(k1_out[f], k2_in[f], f)
        self.assertNotIn(k1_out["device"], ("cpu", "host", ""))
        self.assertIs(k1_out["has_cpu_backing"], False)
        self.assertIs(k2_in["has_cpu_backing"], False)

    def test_chain_window(self) -> None:
        ev = self._run()
        self.assertIs(ev["weight_bias_cold_load_out_of_window"], True)
        self.assertEqual(ev["window_open_event"], "activation_h2d")
        self.assertEqual(ev["window_close_event"], "final_d2h")
        for f in ("adb_in_window", "adb_push_between", "adb_pull_between",
                  "process_spawn_between", "weight_reload_in_window",
                  "bias_reload_in_window", "file_exchange_in_window",
                  "cpu_path_in_window"):
            self.assertEqual(ev[f], 0, f)

    def test_activation_and_qparam_share_one_allocation(self) -> None:
        ev = self._run()
        env = ev["envelope_descriptor"]
        # act view and qparam view name the SAME storage (one 776B allocation).
        self.assertEqual(env["act_fd"], env["qparam_fd"])
        self.assertEqual(env["act_generation"], env["qparam_generation"])
        self.assertEqual(env["storage_nbytes"], 776)
        self.assertEqual(env["act_byte_offset"], 0)
        self.assertEqual(env["qparam_byte_offset"], 768)

    def test_main_chain_went_through_the_dispatcher(self) -> None:
        # The provenance is DERIVED from the recorded dispatch trace, not a flag:
        # two ordered __torch_dispatch__ events at the two public torch
        # overloads, modes 513 then 514, and no direct invoke_resident.
        ev = self._run()
        self.assertEqual(ev["main_chain_entrypoint"], "hexagon_device_tensor")
        self.assertIs(ev["direct_invoke_resident_used"], False)
        self.assertEqual(ev["dispatch_event_count"], 2)
        self.assertEqual(tuple(ev["dispatch_kernel_ids"]),
                         ("f_a3_q8_projection_m1", "f_a3_bias_add_f32"))
        self.assertEqual(tuple(ev["dispatch_modes"]), (513, 514))
        self.assertEqual(tuple(ev["dispatch_handler_ids"]),
                         ("q8_projection_m1", "bias_add_f32"))
        overloads = ev["dispatch_overloads"]
        self.assertEqual(len(overloads), 2)
        self.assertIn("helion_hexagon.q8_projection_m1", overloads[0])
        self.assertIn("helion_hexagon.bias_add_f32", overloads[1])
        # the trace list mirrors the derived tuples entry-for-entry
        trace = ev["dispatch_trace"]
        self.assertEqual([e["mode"] for e in trace], [513, 514])


class TestQ8DriverExceptionPaths(unittest.TestCase):
    """The driver fails loud on every way the residency contract could be
    violated, at the host before the wire -- no silent host fallback."""

    def test_short_envelope_refused(self) -> None:
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            DeviceTensorABIError,
        )
        fx = _load_fixture()
        fx["envelope"] = fx["envelope"][:-1]  # 775B, not the frozen 776
        with self.assertRaises(DeviceTensorABIError):
            run_q8_residency_chain(_Q8ResidentRunnerModel(), fx)

    def test_unopened_session_refused(self) -> None:
        from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError
        session = _Q8ResidentRunnerModel()
        session.ready = {}  # runner does not advertise the resident-tensor ABI
        with self.assertRaises(DeviceDispatchError):
            run_q8_residency_chain(session, _load_fixture())

    def test_runner_refusing_mode_513_fails_loud(self) -> None:
        from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError

        class _BadModeRunner(_Q8ResidentRunnerModel):
            def _apply(self, payload: dict) -> None:
                raise AssertionError("bad-mode")

            def _request(self, payload: dict, timeout: float | None = None):
                if payload["op"] == "invoke_resident":
                    self.ops.append("invoke_resident")
                    self.payloads.append(payload)
                    from helion._compiler.qualcomm.device import abi
                    return {"rpc_rc": abi.HEX_ERR_BAD_MODE,
                            "abi_path": "in_process_model"}
                return super()._request(payload, timeout)

        with self.assertRaises(DeviceDispatchError):
            run_q8_residency_chain(_BadModeRunner(), _load_fixture())


if __name__ == "__main__":
    unittest.main()
