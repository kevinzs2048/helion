"""F-A7.1: audit residency at the production PyTorch entry, board-free.

This test intentionally drives ``swap_layers`` and an ordinary ``nn.Module``
forward.  The production call then crosses ``HexagonQuantizedLinear.forward``,
the registered torch custom op, ``HexagonDeviceRunner.__call__``, and the
session's legacy inline ``invoke``.  No Phase-F proof driver participates.

The observation session can measure only the host-side call shape: inline
payload counts, byte counts, dtypes, and logical shapes.  Its
``HexagonStorage`` objects are observer-local scaffolding whose UUID allocation
ids, tempfile fds, and generation are synthesized, so their identities are
explicitly marked ``SIMULATED_NOT_EVIDENCE``.  This harness cannot measure
backend allocation identity, residency, or adb behavior.
"""

from __future__ import annotations

import inspect
import json
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from helion._compiler.qualcomm import device_runner as dr
from helion._compiler.qualcomm import phase_d_model
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import torch_module
from helion._compiler.qualcomm import torch_op
from helion._compiler.qualcomm.device import hexagon_runner as hr
from helion._compiler.qualcomm.device.hexagon_device_tensor import HexagonStorage
from helion._compiler.qualcomm.device.hexagon_device_tensor import HexagonTensor
from helion._compiler.qualcomm.hexagon_device import DeviceConfig

SIMULATED_IDENTITY_KEY = "identity_SIMULATED_NOT_EVIDENCE"
SIMULATED_IDENTITY_NOTE = (
    "observer UUID allocation_id, tempfile fd, and local generation are "
    "constructed; equality or inequality is not measurement evidence"
)
ADB_NOT_MEASURED = (
    "NOT_MEASURED (board UNSET; harness structurally cannot emit adb)"
)


def _identity(tensor: HexagonTensor) -> dict[str, object]:
    storage = tensor.storage
    return {
        "fd": storage.fd,
        "allocation_id": storage.allocation_id,
        "generation": storage.generation,
    }


def _descriptor(tensor: HexagonTensor) -> dict[str, object]:
    desc = tensor.desc()
    return {
        "fd": desc.fd,
        "offset": desc.byte_offset,
        "bytes": desc.logical_bytes,
        "shape": desc.shape,
        "strides": desc.strides,
    }


def _record(tensor: HexagonTensor) -> dict[str, object]:
    return {
        "dtype": tensor.dtype,
        SIMULATED_IDENTITY_KEY: _identity(tensor),
        "descriptor": _descriptor(tensor),
        "descriptor_evidence_scope": (
            "CALL_SHAPE_ONLY; fd is observer-local and is not backend evidence"
        ),
    }


def _logical_call_shape(descriptor: dict[str, object]) -> dict[str, object]:
    return {
        key: descriptor[key] for key in ("offset", "bytes", "shape", "strides")
    }


class _ReleaseSink:
    def buffer_release(self, storage: HexagonStorage) -> None:
        pass


class _ObservationSession:
    """Model the allocations implied by the production inline byte protocol."""

    def __init__(self) -> None:
        self.session_id = "f-a7-1-observation"
        self.device_weights: dict[str, str] = {}
        self.invocations: list[dict[str, object]] = []
        self._pending_h2d: list[dict[str, object]] = []
        self._files = []
        self._generation = 1
        self._release_sink = _ReleaseSink()

    def resident_device_id(self, host_id: str) -> str | None:
        return self.device_weights.get(host_id)

    def put_weight(
        self,
        host_id: str,
        blob: bytes,
        layout: int,
        k: int,
        n: int,
    ) -> str:
        device_id = f"observed-weight-{host_id}"
        self.device_weights[host_id] = device_id
        self._pending_h2d.append({"kind": "weight", "bytes": len(blob)})
        return device_id

    def _tensor(self, shape: tuple[int, ...], dtype: str) -> HexagonTensor:
        numel = 1
        for dim in shape:
            numel *= dim
        itemsize = {"uint8": 1, "fp32": 4}[dtype]
        nbytes = numel * itemsize
        backing = tempfile.TemporaryFile()
        backing.truncate(nbytes)
        self._files.append(backing)
        storage = HexagonStorage(
            ctx=self._release_sink,
            allocation_id=f"observation-{uuid.uuid4().hex}",
            fd=backing.fileno(),
            nbytes=nbytes,
            generation=self._generation,
        )
        return HexagonTensor(storage, dtype, shape)

    def invoke(
        self,
        run_id: str,
        inputs,
        out_bytes: int,
        local_out: Path,
        *,
        mode: int,
        M: int,
        N: int,
        K: int,
        timeout: float,
        inline_out: bool,
    ) -> hr.RunResult:
        assert inline_out is True
        activation = self._tensor((M, K), "uint8")
        scale = self._tensor((M,), "fp32")
        output = self._tensor((M, N), "fp32")

        invoke_h2d = [
            {"kind": "activation", "bytes": len(inputs[0][0])},
            {"kind": "activation_scale", "bytes": len(inputs[2][0])},
        ]
        raw_h2d = [*self._pending_h2d, *invoke_h2d]
        self._pending_h2d.clear()
        raw_d2h = [{"kind": "output", "bytes": out_bytes}]
        self.invocations.append(
            {
                "run_id": run_id,
                "activation": _record(activation),
                "activation_scale": _record(scale),
                "output": _record(output),
                "invoke_h2d_count": len(invoke_h2d),
                "invoke_h2d_bytes": sum(int(e["bytes"]) for e in invoke_h2d),
                "raw_h2d_count": len(raw_h2d),
                "raw_h2d_bytes": sum(int(e["bytes"]) for e in raw_h2d),
                "raw_h2d": raw_h2d,
                "raw_d2h_count": len(raw_d2h),
                "raw_d2h_bytes": sum(int(e["bytes"]) for e in raw_d2h),
                "raw_d2h": raw_d2h,
                "invoke_round_trip_count": 1,
                "invoke_round_trip_bytes": sum(
                    int(e["bytes"]) for e in [*invoke_h2d, *raw_d2h]
                ),
                "adb": ADB_NOT_MEASURED,
            }
        )

        raw = np.zeros((M, N), dtype=np.float32).tobytes()
        assert len(raw) == out_bytes
        result = hr.RunResult(
            rpc_rc=0,
            output_path=local_out,
            output_bytes=out_bytes,
            build_id="f-a7-1-observation-build",
            run_id=run_id,
            remote_dir="",
            status={
                "rpc_rc": 0,
                "mode": mode,
                "request_id": run_id,
                "device_weight_cache_hit": True,
                "cache_evictions": 0,
                "cache_entries": len(self.device_weights),
                "cache_bytes": sum(
                    int(e["bytes"])
                    for invocation in self.invocations
                    for e in invocation["raw_h2d"]
                    if e["kind"] == "weight"
                ),
                "cache_capacity": None,
            },
        )
        result.inline_output = raw
        return result

    def close(self) -> None:
        for backing in self._files:
            backing.close()
        self._files.clear()


class _ObservationRunner(dr.HexagonDeviceRunner):
    def __init__(self, workdir: Path) -> None:
        super().__init__(
            cfg=DeviceConfig(
                sdk_root="/observation",
                adb="/observation/no-adb",
                device="observation",
                remote_dir="/observation",
            ),
            workdir=workdir,
            counters=False,
        )
        self.observation_session = _ObservationSession()
        self._observation_build = SimpleNamespace(
            build_id="f-a7-1-observation-build",
            cache_id="f-a7-1-observation-cache",
        )

    def build_for(self, mode: int, *, hvx: bool = True, fast_fake: bool = False):
        if self.stats["kernel_builds"] == 0:
            self.stats["kernel_builds"] = 1
        else:
            self.stats["kernel_cache_hits"] += 1
        return self._observation_build

    def _session(self, build):
        if self.stats["sessions_opened"] == 0:
            self.stats["sessions_opened"] = 1
        else:
            self.stats["session_reuses"] += 1
        return self.observation_session


def _run_production_entry(tmp_path: Path, monkeypatch) -> dict[str, object]:
    monkeypatch.setenv("HEXAGON_SDK_ROOT", "/observation")
    monkeypatch.setenv("HELION_HEXAGON_ADB", "/observation/no-adb")
    monkeypatch.setenv("HELION_HEXAGON_DEVICE", "observation")
    model = nn.Sequential(
        nn.Linear(256, 256, bias=False),
        nn.Linear(256, 256, bias=False),
        nn.Linear(256, 256, bias=False),
    ).eval()
    with torch.no_grad():
        model[0].weight.zero_()
        model[1].weight.fill_(1.0)
        model[2].weight.fill_(2.0)

    swapped = torch_module.swap_layers(
        model, ["0", "1", "2"], layout_id=api.LAYOUT_Q8, execution="device"
    )
    runner = _ObservationRunner(tmp_path)
    torch_op.set_device_runner(runner)
    try:
        with torch.no_grad():
            output = model(torch.ones((1, 256), dtype=torch.float32))
        invocations = runner.observation_session.invocations
        seams = []
        for producer_index, consumer_index in ((0, 1), (1, 2)):
            producer = invocations[producer_index]["output"]
            consumer = invocations[consumer_index]["activation"]
            producer_descriptor = producer["descriptor"]
            consumer_descriptor = consumer["descriptor"]
            seams.append(
                {
                    "producer_invoke": producer_index,
                    "consumer_invoke": consumer_index,
                    SIMULATED_IDENTITY_KEY: {
                        "producer": producer[SIMULATED_IDENTITY_KEY],
                        "consumer": consumer[SIMULATED_IDENTITY_KEY],
                        "constructed_equal": (
                            producer[SIMULATED_IDENTITY_KEY]
                            == consumer[SIMULATED_IDENTITY_KEY]
                        ),
                        "note": SIMULATED_IDENTITY_NOTE,
                    },
                    "descriptor": {
                        "producer": producer_descriptor,
                        "consumer": consumer_descriptor,
                        "logical_call_shape_equal": (
                            _logical_call_shape(producer_descriptor)
                            == _logical_call_shape(consumer_descriptor)
                        ),
                        "evidence_scope": (
                            "CALL_SHAPE_ONLY; descriptor fds are observer-local"
                        ),
                    },
                    "requantize": {
                        "producer_dtype": producer["dtype"],
                        "producer_bytes": producer_descriptor["bytes"],
                        "consumer_dtype": consumer["dtype"],
                        "consumer_bytes": consumer_descriptor["bytes"],
                        "host_conversion": "fp32 output -> uint8 activation",
                        "on_device_requantize_required_for_residency": True,
                    },
                }
            )
        return {
            "entry": "torch nn.Module.forward after torch_module.swap_layers",
            "swapped_layers": sorted(swapped),
            "output_shape": tuple(output.shape),
            "evidence_boundary": {
                "proves": ["host_side_call_shape", "inline_payload_counts_and_bytes"],
                "does_not_prove": ["allocation_identity", "residency", "adb"],
                "identity": f"SIMULATED_NOT_EVIDENCE: {SIMULATED_IDENTITY_NOTE}",
                "adb": ADB_NOT_MEASURED,
            },
            "invocations": invocations,
            "seams": seams,
        }
    finally:
        torch_op.close_device_runner()
        torch_op.REGISTRY.clear()


def test_phase_d_evidence_wrapper_is_not_a_model_forward() -> None:
    assert "forward" not in phase_d_model.GPT2CompilerBackend.__dict__
    assert not (Path(__file__).resolve().parent / "qualcomm_phase_d").exists()


def test_production_entry_reaches_legacy_inline_session_invoke() -> None:
    module_forward = inspect.getsource(torch_module.HexagonQuantizedLinear.forward)
    custom_op = Path(torch_op.__file__).read_text()
    runner_call = inspect.getsource(dr.HexagonDeviceRunner.__call__)
    session_invoke = inspect.getsource(hr.ResidentSession.invoke)
    runner_cpp = Path(hr.__file__).with_name("runner.cpp").read_text()

    assert "torch.ops.helion_hexagon.quantized_linear" in module_forward
    assert "quantize_activation_per_token" in module_forward
    assert "api.hexagon_quantized_matmul" in custom_op
    assert "out = ab.apply_correction" in custom_op
    assert "return out.contiguous()" in custom_op
    assert "sess.invoke(" in runner_call
    assert "dtype=np.float32" in runner_call
    assert "invoke_resident" not in runner_call
    assert "in{i}_b64" in session_invoke
    assert "out0_inline" in session_invoke
    assert "load_input_inline(in[i]" in runner_cpp
    assert "out.mem = rpc_alloc" in runner_cpp
    assert "if (!from_slot[i]) rpc_free(in[i].mem)" in runner_cpp
    assert "rpc_free(out.mem)" in runner_cpp


def test_three_layer_production_forward_exposes_two_requantize_seams(
    tmp_path: Path, monkeypatch
) -> None:
    ledger = _run_production_entry(tmp_path, monkeypatch)

    assert ledger["swapped_layers"] == ["0", "1", "2"]
    assert ledger["output_shape"] == (1, 256)
    assert len(ledger["invocations"]) == 3
    assert ledger["evidence_boundary"]["does_not_prove"] == [
        "allocation_identity",
        "residency",
        "adb",
    ]

    for invocation in ledger["invocations"]:
        assert invocation["invoke_h2d_count"] == 2
        assert invocation["invoke_h2d_bytes"] == 260
        assert invocation["raw_h2d_count"] == 3
        assert invocation["raw_h2d_bytes"] == 67972
        assert invocation["raw_d2h_count"] == 1
        assert invocation["raw_d2h_bytes"] == 1024
        assert invocation["invoke_round_trip_count"] == 1
        assert invocation["invoke_round_trip_bytes"] == 1284
        assert invocation["adb"] == ADB_NOT_MEASURED

    assert len(ledger["seams"]) == 2
    for seam in ledger["seams"]:
        simulated_identity = seam[SIMULATED_IDENTITY_KEY]
        assert set(simulated_identity["producer"]) == {
            "fd",
            "allocation_id",
            "generation",
        }
        assert "not measurement evidence" in simulated_identity["note"]
        assert set(seam["descriptor"]["producer"]) == {
            "fd",
            "offset",
            "bytes",
            "shape",
            "strides",
        }
        assert "generation" not in seam["descriptor"]["producer"]
        assert seam["descriptor"]["producer"]["bytes"] == 1024
        assert seam["descriptor"]["consumer"]["bytes"] == 256
        assert seam["descriptor"]["logical_call_shape_equal"] is False
        assert seam["requantize"] == {
            "producer_dtype": "fp32",
            "producer_bytes": 1024,
            "consumer_dtype": "uint8",
            "consumer_bytes": 256,
            "host_conversion": "fp32 output -> uint8 activation",
            "on_device_requantize_required_for_residency": True,
        }

    print("F_A7_1_1_LEDGER=" + json.dumps(ledger, sort_keys=True))
