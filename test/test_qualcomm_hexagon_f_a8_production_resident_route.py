"""F-A8 board-free structural coverage for the production resident route.

This file does not measure a board.  Its fake transport records only host-side
protocol construction; no fd/allocation value it returns participates in an
identity, residency, adb, or reply-stat verdict.
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from helion._compiler.qualcomm import device_runner as dr
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import torch_module
from helion._compiler.qualcomm import torch_op
from helion._compiler.qualcomm.hexagon_device import DeviceConfig
from helion._compiler.qualcomm.device.hexagon_device_tensor import ABI_PATH_MODEL
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    EXECUTOR_KIND_MODEL,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    RESIDENT_TENSOR_ABI_VERSION,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    HexagonDeviceContext,
)


ROOT = Path(__file__).resolve().parents[1]
RUNNER_CPP = ROOT / "helion/_compiler/qualcomm/device/runner.cpp"
DEVICE_RUNNER = ROOT / "helion/_compiler/qualcomm/device_runner.py"
K = N = 256
M = 1


class _StructuralSession:
    """Record generic-resident call shape without simulating device results."""

    is_board = False

    def __init__(self) -> None:
        self.ready = {"resident_tensor_abi": RESIDENT_TENSOR_ABI_VERSION}
        self.payloads: list[dict[str, object]] = []
        self._next_allocation = 1
        self._buffers: dict[str, bytearray] = {}
        self._fd_to_allocation: dict[int, str] = {}
        self.live_high_water = 0

    def _invalidate(self, why: str) -> AssertionError:
        return AssertionError(why)

    def _request(
        self, payload: dict[str, object], _timeout: float
    ) -> dict[str, object]:
        self.payloads.append(payload)
        op = payload["op"]
        if op == "buffer_alloc":
            ordinal = self._next_allocation
            self._next_allocation += 1
            allocation_id = f"structural-{ordinal}"
            fd = 1000 + ordinal
            self._buffers[allocation_id] = bytearray(payload["nbytes"])
            self._fd_to_allocation[fd] = allocation_id
            self.live_high_water = max(
                self.live_high_water, len(self._buffers)
            )
            return {
                "allocation_id": allocation_id,
                "fd": fd,
                "nbytes": payload["nbytes"],
            }
        if op == "buffer_copy_h2d":
            data = base64.b64decode(payload["data_b64"])
            buffer = self._buffers[payload["allocation_id"]]
            offset = payload["byte_offset"]
            buffer[offset : offset + len(data)] = data
            return {"copied": payload["nbytes"]}
        if op == "buffer_copy_d2h":
            buffer = self._buffers[payload["allocation_id"]]
            offset = payload["byte_offset"]
            nbytes = payload["nbytes"]
            return {
                "data_b64": base64.b64encode(
                    bytes(buffer[offset : offset + nbytes])
                ).decode("ascii")
            }
        if op == "buffer_release":
            allocation_id = payload["allocation_id"]
            self._buffers.pop(allocation_id)
            stale_fds = [
                fd
                for fd, candidate in self._fd_to_allocation.items()
                if candidate == allocation_id
            ]
            for fd in stale_fds:
                self._fd_to_allocation.pop(fd)
            return {"released": 1}
        if op == "invoke_resident":
            if payload["mode"] == 516:
                output = payload["output"]
                allocation_id = self._fd_to_allocation[output["fd"]]
                buffer = self._buffers[allocation_id]
                m, n = payload["M"], payload["N"]
                q_end = m * n
                zp_end = q_end + m * 4
                buffer[:q_end] = bytes([110]) * q_end
                buffer[q_end:zp_end] = np.full(
                    (m,), 110, dtype=np.int32
                ).tobytes()
                buffer[zp_end : zp_end + m * 4] = np.ones(
                    (m,), dtype=np.float32
                ).tobytes()
            return {
                "rpc_rc": 0,
                "abi_path": ABI_PATH_MODEL,
                "executor_kind": EXECUTOR_KIND_MODEL,
            }
        if op == "context_reset":
            self._buffers.clear()
            self._fd_to_allocation.clear()
            return {"ok": True}
        raise AssertionError(f"unexpected structural op {op!r}")


def _handle() -> api.PackedWeightHandle:
    qweight = torch.zeros((K, N), dtype=torch.int8)
    scale = torch.ones((K // pf.K_BLOCK, N), dtype=torch.float32)
    return api.prepare_hexagon_weight(qweight, scale, layout=api.LAYOUT_Q8)


def _runner() -> tuple[dr.HexagonDeviceRunner, _StructuralSession]:
    session = _StructuralSession()
    runner = dr.HexagonDeviceRunner(
        cfg=DeviceConfig("UNSET", "UNSET", "UNSET", "/structural"),
        resident_context=HexagonDeviceContext(session)
    )
    return runner, session


def _resident_module(
    execution: torch_op.ResidentModelExecution, marker: int
) -> torch_module.HexagonQuantizedLinear:
    qweight = torch.zeros((K, N), dtype=torch.int8)
    qweight[0, 0] = marker
    scale = torch.ones((K // pf.K_BLOCK, N), dtype=torch.float32)
    bias = torch.full((N,), marker / 128.0, dtype=torch.float32)
    return torch_module.HexagonQuantizedLinear(
        qweight,
        scale,
        bias,
        layout_id=api.LAYOUT_Q8,
        execution="device",
        symmetric=False,
        resident_execution=execution,
    )


def _invokes(payloads: list[dict[str, object]]) -> list[dict[str, object]]:
    return [payload for payload in payloads if payload["op"] == "invoke_resident"]


def test_a8_0_close_and_eof_call_one_teardown_sequence() -> None:
    source = RUNNER_CPP.read_text()
    helper = source.split(
        "void teardown_resident_session(remote_handle64 h) {", 1
    )[1].split("\n}", 1)[0]
    ordered = [
        "cache_clear();",
        "helion_resident_registry_reset(&g_map_registry, registry_unmap_hook, nullptr);",
        "helion_resident_coherency_reset(&g_coherency);",
        "resident_clear();",
        "helion_hexagon_close(h);",
        "++g_domain_closes;",
    ]
    positions = [helper.index(statement) for statement in ordered]
    assert positions == sorted(positions)
    assert source.count("teardown_resident_session(h);") == 2

    explicit_close = source.split('if (op == "close") {', 1)[1].split(
        'if (op == "weight_drop")', 1
    )[0]
    eof = source.split(
        "/* EOF without an explicit close is the same teardown event as close. */",
        1,
    )[1].split("return 0;", 1)[0]
    assert explicit_close.count("teardown_resident_session(h);") == 1
    assert eof.count("teardown_resident_session(h);") == 1
    for duplicated_step in ordered:
        assert duplicated_step not in explicit_close
        assert duplicated_step not in eof


def test_a8_1_opt_in_runs_513_514_516_with_descriptor_only_invokes() -> None:
    runner, session = _runner()
    handle = _handle()
    activation = np.arange(M * K, dtype=np.uint8).reshape(M, K)
    scale = np.array([0.03125], dtype=np.float32)
    zp_u8 = np.array([110], dtype=np.int32)
    bias = np.zeros((N,), dtype=np.float32)

    out = runner(
        activation,
        handle,
        scale,
        None,
        resident=dr.ResidentRoute(zero_point_u8=zp_u8, bias=bias),
    )
    assert isinstance(out, dr.ResidentActivation)
    assert not out.released

    invokes = _invokes(session.payloads)
    assert [payload["mode"] for payload in invokes] == [513, 514, 516]
    assert [payload["kernel_id"] for payload in invokes] == [
        "f_a3_q8_projection_m1",
        "f_a3_bias_add_f32",
        "f_a4_requant_u8",
    ]
    for payload in invokes:
        assert "data_b64" not in payload
        assert "out0_b64" not in payload
        assert "inline_out" not in payload
        assert all("data_b64" not in desc for desc in payload["inputs"])
        assert "data_b64" not in payload["output"]
    assert not any(payload["op"] == "buffer_copy_d2h" for payload in session.payloads)

    # The first activation ingress is one envelope: u8 activation followed by
    # asymmetric azp_u8 then fp32 scale. This is a host call-shape assertion,
    # not a device numeric result.
    h2d = [payload for payload in session.payloads if payload["op"] == "buffer_copy_h2d"]
    ingress_payload = next(
        payload for payload in h2d if payload["nbytes"] == M * K + M * 8
    )
    ingress = base64.b64decode(ingress_payload["data_b64"])
    assert ingress[: M * K] == activation.tobytes()
    assert ingress[M * K : M * K + 4] == zp_u8.tobytes()
    assert ingress[M * K + 4 :] == scale.tobytes()


def test_a8_1_consecutive_call_consumes_prior_output_without_host_transfer() -> None:
    runner, session = _runner()
    handle = _handle()
    bias = np.zeros((N,), dtype=np.float32)
    first = runner(
        np.zeros((M, K), dtype=np.uint8),
        handle,
        np.ones((M,), dtype=np.float32),
        None,
        resident=dr.ResidentRoute(
            zero_point_u8=np.array([110], dtype=np.int32), bias=bias
        ),
    )
    before = len(session.payloads)
    second = runner(
        first,
        handle,
        None,
        None,
        resident=dr.ResidentRoute(bias=bias),
    )
    warm = session.payloads[before:]
    assert isinstance(second, dr.ResidentActivation)
    assert not first.released
    assert not second.released
    assert [payload["mode"] for payload in _invokes(warm)] == [513, 514, 516]
    assert not any(
        payload["op"] in ("buffer_copy_h2d", "buffer_copy_d2h")
        for payload in warm
    )
    projection = _invokes(warm)[0]
    assert projection["inputs"][0]["shape"] == [M, K]
    assert projection["inputs"][0]["logical_bytes"] == M * K
    assert projection["inputs"][1]["logical_bytes"] == len(handle.blob)
    assert projection["inputs"][2]["byte_offset"] == M * K
    assert projection["inputs"][2]["logical_bytes"] == M * 8

    all_invokes = _invokes(session.payloads)
    warm_invokes = _invokes(warm)
    warm_h2d_calls = sum(
        payload["op"] == "buffer_copy_h2d" for payload in warm
    )
    warm_d2h_calls = sum(
        payload["op"] == "buffer_copy_d2h" for payload in warm
    )
    warm_inline_activation_bytes = sum(
        len(base64.b64decode(value))
        for payload in warm_invokes
        for key, value in payload.items()
        if key.startswith("in") and key.endswith("_b64")
    )
    warm_inline_output_bytes = sum(
        len(base64.b64decode(value))
        for payload in warm_invokes
        for key, value in payload.items()
        if key.startswith("out") and key.endswith("_b64")
    )
    ledger = {
        "stage": "F-A8.1",
        "board_binding": "UNSET",
        "evidence_level": "STRUCTURAL",
        "route": "EXPLICIT_OPT_IN",
        "quantization": "ASYMMETRIC_MODE_516",
        "consecutive_invokes": sum(
            payload["mode"] == 516 for payload in all_invokes
        ),
        "resident_kernel_invokes": len(all_invokes),
        "warm_h2d_calls": warm_h2d_calls,
        "warm_d2h_calls": warm_d2h_calls,
        "warm_inline_activation_bytes": warm_inline_activation_bytes,
        "warm_inline_output_bytes": warm_inline_output_bytes,
        "identity": "NOT_MEASURED",
        "residency": "NOT_MEASURED",
        "adb": "NOT_MEASURED",
        "reply_stats": "NOT_MEASURED",
    }
    assert ledger["resident_kernel_invokes"] == 6
    assert ledger["consecutive_invokes"] == 2
    assert ledger["warm_h2d_calls"] == 0
    assert ledger["warm_d2h_calls"] == 0
    assert ledger["warm_inline_activation_bytes"] == 0
    assert ledger["warm_inline_output_bytes"] == 0
    print("F_A8_STRUCTURAL_LEDGER=" + json.dumps(ledger, sort_keys=True))


def test_legacy_default_block_is_byte_pinned_and_opt_in_is_absent_by_default() -> None:
    source = DEVICE_RUNNER.read_text()
    start = source.index("        if decision.selected_path is rt.Path.LEGACY:")
    end = source.index("        return t\n", start) + len("        return t\n")
    legacy = source[start:end]
    assert hashlib.sha256(legacy.encode()).hexdigest() == (
        "80bda4158224e8e6b63a0f584ccf78c40d6a53429d90ff43ae971e8dfcd11144"
    )
    assert "resident: ResidentRoute | None = None" in source
    assert "if resident is not None:" in source


def test_resident_route_refuses_q4_instead_of_falling_back() -> None:
    runner, _session = _runner()
    qweight = torch.zeros((K, N), dtype=torch.int8)
    scale = torch.ones((K // pf.K_BLOCK, N), dtype=torch.float32)
    q4 = api.prepare_hexagon_weight(qweight, scale, layout=api.LAYOUT_Q4)
    with np.testing.assert_raises_regex(
        dr.DeviceRunnerError, "Q4 has no resident projection binding"
    ):
        runner(
            np.zeros((M, K), dtype=np.uint8),
            q4,
            np.ones((M,), dtype=np.float32),
            None,
            resident=dr.ResidentRoute(
                zero_point_u8=np.array([110], dtype=np.int32)
            ),
        )


def test_a8_2_public_modules_reach_route_and_owner_performs_terminal_d2h() -> None:
    runner, session = _runner()
    execution = torch_op.ResidentModelExecution(runner)
    model = torch.nn.Sequential(
        torch.nn.Linear(K, N),
        torch.nn.Linear(N, N),
    )
    swapped = torch_module.swap_layers(
        model,
        ["0", "1"],
        execution="device",
        symmetric=False,
        resident_execution=execution,
    )
    assert tuple(swapped) == ("0", "1")
    first_module = model[0]
    second_module = model[1]
    cpu_input = torch.linspace(-1.0, 1.0, K).reshape(M, K)

    first = first_module(cpu_input)
    assert isinstance(first, dr.ResidentActivation)
    assert not any(
        payload["op"] == "buffer_copy_d2h" for payload in session.payloads
    )
    second = second_module(first)
    assert first.released
    assert execution.current is second
    assert not any(
        payload["op"] == "buffer_copy_d2h" for payload in session.payloads
    )

    host = torch_module.materialize_resident_output(execution, second)
    assert tuple(host.shape) == (M, N)
    assert torch.count_nonzero(host) == 0
    assert second.released
    assert execution.current is None
    assert execution.layer_invocations == 2
    assert execution.terminal_d2h_count == 1
    assert sum(
        payload["op"] == "buffer_copy_d2h" for payload in session.payloads
    ) == 1
    assert torch_op.route_evidence(second_module.handle_id) == {
        "execution": "device",
        "route": "resident_explicit_opt_in",
        "evidence_level": "STRUCTURAL",
        "quantization": "asymmetric_mode_516",
        "identity": "NOT_MEASURED",
        "residency": "NOT_MEASURED",
        "adb": "NOT_MEASURED",
        "reply_stats": "NOT_MEASURED",
    }


def test_a8_2_resident_opt_in_requires_asymmetric_q8_and_explicit_owner() -> None:
    runner, _session = _runner()
    execution = torch_op.ResidentModelExecution(runner)
    qweight = torch.zeros((K, N), dtype=torch.int8)
    scale = torch.ones((K // pf.K_BLOCK, N), dtype=torch.float32)
    with np.testing.assert_raises_regex(
        torch_module.ModuleSwapError, "pass symmetric=False explicitly"
    ):
        torch_module.HexagonQuantizedLinear(
            qweight,
            scale,
            None,
            layout_id=api.LAYOUT_Q8,
            execution="device",
            resident_execution=execution,
        )
    with np.testing.assert_raises_regex(
        torch_module.ModuleSwapError, "no resident Q4 projection ABI exists"
    ):
        torch_module.HexagonQuantizedLinear(
            qweight,
            scale,
            None,
            layout_id=api.LAYOUT_Q4,
            execution="device",
            symmetric=False,
            resident_execution=execution,
        )


def test_a8_2_gpt2_48_projection_capacity_and_warm_ownership_bound() -> None:
    runner, session = _runner()
    execution = torch_op.ResidentModelExecution(runner)
    modules = [
        _resident_module(execution, marker)
        for marker in range(dr.GPT2_PROJECTION_COUNT)
    ]

    def run_model():
        value = torch.linspace(-1.0, 1.0, K).reshape(M, K)
        for module in modules:
            value = module(value)
        return torch_module.materialize_resident_output(execution, value)

    run_model()
    warm_start = len(session.payloads)
    host = run_model()
    warm = session.payloads[warm_start:]
    warm_invokes = _invokes(warm)
    assert tuple(host.shape) == (M, N)

    registry_header = (
        ROOT
        / "helion/_compiler/qualcomm/device/helion_resident_map_registry.h"
    ).read_text()
    capacity = int(
        registry_header.split("#define HELION_RESIDENT_REGISTRY_MAX ", 1)[1]
        .splitlines()[0]
    )
    bound = dr.resident_capacity_bound(len(modules))
    byte_bound = dr.resident_gpt2_byte_bound(M)
    ledger = {
        "stage": "F-A8.2",
        "board_binding": "UNSET",
        "evidence_level": "STRUCTURAL",
        "projection_count": len(modules),
        "parameter_bundle_buffers": len(runner._resident_parameters),
        "resident_buffer_high_water": session.live_high_water,
        "registry_capacity": capacity,
        "registry_headroom": capacity - session.live_high_water,
        "parameter_bundle_bytes": byte_bound["parameter_bundle_bytes"],
        "max_parameter_bundle_bytes": byte_bound[
            "max_parameter_bundle_bytes"
        ],
        "max_inline_bytes": byte_bound["max_inline_bytes"],
        "max_inline_headroom": byte_bound["max_inline_headroom"],
        "transient_bytes_high_water": byte_bound[
            "transient_bytes_high_water"
        ],
        "resident_bytes_high_water": byte_bound["resident_bytes_high_water"],
        "warm_h2d_calls": sum(
            payload["op"] == "buffer_copy_h2d" for payload in warm
        ),
        "warm_d2h_calls": sum(
            payload["op"] == "buffer_copy_d2h" for payload in warm
        ),
        "warm_inline_activation_bytes": sum(
            len(base64.b64decode(value))
            for payload in warm_invokes
            for key, value in payload.items()
            if key.startswith("in") and key.endswith("_b64")
        ),
        "warm_inline_output_bytes": sum(
            len(base64.b64decode(value))
            for payload in warm_invokes
            for key, value in payload.items()
            if key.startswith("out") and key.endswith("_b64")
        ),
        "terminal_d2h_owner": "ResidentModelExecution.materialize",
        "identity": "NOT_MEASURED",
        "residency": "NOT_MEASURED",
        "adb": "NOT_MEASURED",
        "reply_stats": "NOT_MEASURED",
    }
    assert bound["resident_buffer_high_water"] == ledger[
        "resident_buffer_high_water"
    ]
    assert bound["projection_count"] == ledger["projection_count"]
    assert bound["parameter_bundle_buffers"] == ledger[
        "parameter_bundle_buffers"
    ]
    assert bound["registry_capacity"] == ledger["registry_capacity"]
    assert bound["registry_headroom"] == ledger["registry_headroom"]
    assert byte_bound["M"] == M
    assert ledger["projection_count"] == 48
    assert ledger["parameter_bundle_buffers"] == 48
    assert ledger["resident_buffer_high_water"] == 51
    assert ledger["registry_capacity"] == 64
    assert ledger["registry_headroom"] == 13
    assert ledger["parameter_bundle_bytes"] == 87_926_784
    assert ledger["max_parameter_bundle_bytes"] == 2_445_440
    assert ledger["max_inline_bytes"] == 4_194_304
    assert ledger["max_inline_headroom"] == 1_748_864
    assert ledger["transient_bytes_high_water"] == 25_352
    assert ledger["resident_bytes_high_water"] == 87_952_136
    # One genuine model ingress and one terminal egress. There is no transfer at
    # any of the 47 cross-projection seams in the warm full-model call.
    assert ledger["warm_h2d_calls"] == 1
    assert ledger["warm_d2h_calls"] == 1
    assert ledger["warm_inline_activation_bytes"] == 0
    assert ledger["warm_inline_output_bytes"] == 0
    print("F_A8_2_CAPACITY_LEDGER=" + json.dumps(ledger, sort_keys=True))

    runner.close()
    assert len(session._buffers) == 0
