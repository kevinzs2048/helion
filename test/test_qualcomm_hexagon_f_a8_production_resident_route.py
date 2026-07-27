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
            return {
                "allocation_id": f"structural-{ordinal}",
                "fd": 1000 + ordinal,
                "nbytes": payload["nbytes"],
            }
        if op == "buffer_copy_h2d":
            return {"copied": payload["nbytes"]}
        if op == "buffer_release":
            return {"released": 1}
        if op == "invoke_resident":
            return {
                "rpc_rc": 0,
                "abi_path": ABI_PATH_MODEL,
                "executor_kind": EXECUTOR_KIND_MODEL,
            }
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

    ledger = {
        "stage": "F-A8.1",
        "board_binding": "UNSET",
        "evidence_level": "STRUCTURAL",
        "route": "EXPLICIT_OPT_IN",
        "quantization": "ASYMMETRIC_MODE_516",
        "consecutive_invokes": 2,
        "resident_kernel_invokes": 6,
        "warm_h2d_calls": 0,
        "warm_d2h_calls": 0,
        "warm_inline_activation_bytes": 0,
        "warm_inline_output_bytes": 0,
        "identity": "NOT_MEASURED",
        "residency": "NOT_MEASURED",
        "adb": "NOT_MEASURED",
        "reply_stats": "NOT_MEASURED",
    }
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
