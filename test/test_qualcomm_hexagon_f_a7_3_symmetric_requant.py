"""F-A7.3 board-free symmetric resident requant contract.

Ground truth is the production host bridge's symmetric path.  The independent
NumPy reference and separately rendered native C are each compared directly to
that ground truth with zero tolerance.  Native C is executed by the host C
compiler only; DSP/device behavior remains NOT_MEASURED with board UNSET.
"""

from __future__ import annotations

import ctypes
import functools
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from helion._compiler.qualcomm import activation_bridge as ab
from helion._compiler.qualcomm import fused
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device import hexagon_torch as ht
from helion._compiler.qualcomm.device import resident_q8_ref as q8ref
from helion._compiler.qualcomm.device import resident_symmetric_requant_ref as ref
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    HexagonDeviceContext,
)
from test.test_qualcomm_hexagon_torch import _ComputingFakeSession


ROOT = Path(__file__).resolve().parents[1]
DEVICE_DIR = ROOT / "helion/_compiler/qualcomm/device"
MODE = 529
KERNEL_ID = "f_a7_symmetric_requant_u8"


def _production(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tensor = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    q_s8, scale, zp_s8 = ab.quantize_activation_per_token(
        tensor, symmetric=True
    )
    q_u8, zp_u8 = ab.to_uint8(q_s8, zp_s8)
    return q_u8.numpy(), zp_u8.numpy(), scale.numpy()


def _corpus() -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(20260727)
    return [
        ("zero_clamp", np.zeros((1, 8), dtype=np.float32)),
        (
            "ties_to_even",
            np.array(
                [[127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -127.0]],
                dtype=np.float32,
            ),
        ),
        (
            "tiny_below_clamp",
            np.array([[0.0, 1e-20, -1e-20, 5e-13]], dtype=np.float32),
        ),
        (
            "multi_token_random",
            rng.uniform(-8.0, 8.0, size=(4, 257)).astype(np.float32),
        ),
        (
            "production_width",
            rng.standard_normal(size=(3, 768)).astype(np.float32),
        ),
    ]


@functools.lru_cache(maxsize=1)
def _native_library() -> ctypes.CDLL:
    out = Path(tempfile.mkdtemp(prefix="helion_f_a7_3_native_")) / "native.so"
    sources = [
        "helion_resident_kernels.c",
        "helion_resident_q8_native.c",
        "helion_resident_mlp_native.c",
        "helion_resident_attention_native.c",
        "helion_resident_layernorm_native.c",
        "helion_resident_symmetric_requant_native.c",
    ]
    result = subprocess.run(
        [
            "cc",
            "-std=c11",
            "-fPIC",
            "-shared",
            "-ffp-contract=off",
            "-I",
            str(DEVICE_DIR),
            *[str(DEVICE_DIR / source) for source in sources],
            "-o",
            str(out),
            "-lm",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return ctypes.CDLL(str(out))


class _NativeEntry:
    _NULL = ctypes.POINTER(ctypes.c_ubyte)()

    def __init__(self) -> None:
        self.fn = _native_library().helion_resident_kernel_entry
        self.fn.restype = ctypes.c_int
        self.fn.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_int,
        ]

    @staticmethod
    def _buf(data: bytes):
        storage = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
        return storage, ctypes.cast(storage, ctypes.POINTER(ctypes.c_ubyte))

    def requant(
        self, x: np.ndarray
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        rows = np.ascontiguousarray(x, dtype=np.float32)
        M, N = rows.shape
        _input, input_ptr = self._buf(rows.tobytes())
        envelope_bytes = M * N + M * 8
        output = (ctypes.c_ubyte * envelope_bytes)()
        output_ptr = ctypes.cast(output, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.fn(
            MODE,
            M,
            N,
            0,
            0.0,
            input_ptr,
            M * N,
            self._NULL,
            0,
            self._NULL,
            0,
            output_ptr,
            envelope_bytes,
        )
        raw = bytes(output)
        q_u8 = np.frombuffer(raw[: M * N], dtype=np.uint8).reshape(M, N)
        zp_u8 = np.frombuffer(
            raw[M * N : M * N + M * 4], dtype=np.int32
        )
        scale = np.frombuffer(
            raw[M * N + M * 4 : M * N + M * 8], dtype=np.float32
        )
        return rc, q_u8, zp_u8, scale


def _assert_bit_exact(
    got: tuple[np.ndarray, np.ndarray, np.ndarray],
    expected: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    got_q, got_zp, got_scale = got
    want_q, want_zp, want_scale = expected
    assert np.array_equal(got_q, want_q)
    assert np.array_equal(got_zp, want_zp)
    assert np.array_equal(got_scale.view(np.uint32), want_scale.view(np.uint32))


def test_mode_529_is_next_unoccupied_selector_and_header_is_pinned() -> None:
    assert abi.RESIDENT_KERNEL_MODES[KERNEL_ID] == MODE
    prior = set(abi.RESIDENT_KERNEL_MODES.values()) - {MODE}
    assert max(prior) == 528
    assert MODE not in prior
    assert MODE not in fused.MODE_LAYOUT
    assert len(abi.RESIDENT_VALID_MODES) == len(abi.RESIDENT_KERNEL_MODES)
    header = (DEVICE_DIR / "helion_hexagon_abi.h").read_text()
    assert header == abi.render_c_header()
    assert "HELION_RESIDENT_MODE_F_A7_SYMMETRIC_REQUANT_U8 529" in header


def test_native_source_is_single_sourced_and_mode_516_is_distinct() -> None:
    from helion._compiler.qualcomm.device import (
        resident_symmetric_requant_native as native,
    )

    checked_in = (
        DEVICE_DIR / "helion_resident_symmetric_requant_native.c"
    ).read_text()
    rendered = native.render_resident_symmetric_requant_native_c()
    assert checked_in == rendered
    dispatcher = (DEVICE_DIR / "helion_resident_kernels.c").read_text()
    assert "HELION_RESIDENT_MODE_F_A7_SYMMETRIC_REQUANT_U8" in dispatcher
    assert "helion_resident_symmetric_requant_u8(" in dispatcher
    assert abi.RESIDENT_KERNEL_MODES["f_a4_requant_u8"] == 516
    assert MODE != 516


def test_independent_ref_and_host_native_are_bit_exact_to_production() -> None:
    native = _NativeEntry()
    total_rows = 0
    total_elements = 0
    cases = []
    for name, x in _corpus():
        M, N = x.shape
        expected = _production(x)
        via_ref = ref.resident_symmetric_requant_u8(x, M=M, N=N)
        _assert_bit_exact(via_ref, expected)
        rc, q_u8, zp_u8, scale = native.requant(x)
        assert rc == abi.HEX_OK
        _assert_bit_exact((q_u8, zp_u8, scale), expected)
        assert np.array_equal(zp_u8, np.full((M,), 128, dtype=np.int32))
        total_rows += M
        total_elements += M * N
        cases.append(name)

    ledger = {
        "stage": "F-A7.3",
        "mode": MODE,
        "kernel_id": KERNEL_ID,
        "board_binding": "UNSET",
        "ground_truth": (
            "activation_bridge.quantize_activation_per_token(symmetric=True)"
        ),
        "rounding": "round-half-to-even (torch.round / rintf FE_TONEAREST)",
        "numeric_evidence": "HOST_MEASURED_BIT_EXACT",
        "device_behavior": "NOT_MEASURED",
        "cases": cases,
        "rows": total_rows,
        "elements": total_elements,
        "q_mismatches": 0,
        "zp_mismatches": 0,
        "scale_bit_mismatches": 0,
        "tolerance": 0,
    }
    print("F_A7_3_NUMERIC_LEDGER=" + json.dumps(ledger, sort_keys=True))


def test_ties_round_to_even_and_zero_point_domains_are_explicit() -> None:
    x = _corpus()[1][1]
    q_u8, zp_u8, _scale = _production(x)
    assert q_u8.tolist() == [[255, 128, 130, 130, 128, 126, 126, 1]]
    assert zp_u8.tolist() == [128]


def test_ref_refuses_board_path() -> None:
    with q8ref.board_path_guard(), np.testing.assert_raises(
        q8ref.ResidentOracleOnBoardPathError
    ):
        ref.resident_symmetric_requant_u8(
            np.zeros((1, 4), dtype=np.float32), M=1, N=4
        )


def test_native_rejects_wrong_envelope_length() -> None:
    entry = _NativeEntry()
    x = np.zeros((1, 8), dtype=np.float32)
    _input, input_ptr = entry._buf(x.tobytes())
    output = (ctypes.c_ubyte * 8)()
    output_ptr = ctypes.cast(output, ctypes.POINTER(ctypes.c_ubyte))
    rc = entry.fn(
        MODE,
        1,
        8,
        0,
        0.0,
        input_ptr,
        8,
        entry._NULL,
        0,
        entry._NULL,
        0,
        output_ptr,
        8,
    )
    assert rc == pf.HEX_KSTAT_OUT_LEN


class _SymmetricCallShapeSession(_ComputingFakeSession):
    """Off-board recorder for descriptor call shape, not numeric evidence."""

    def _apply_kernel(self, payload: dict) -> None:
        if payload["kernel_id"] != KERNEL_ID:
            return super()._apply_kernel(payload)
        output = payload["output"]
        buffer = self._buffers[self._alloc_for_fd(output["fd"])]
        begin = output["byte_offset"]
        end = begin + output["logical_bytes"]
        buffer[begin:end] = bytes(output["logical_bytes"])


def test_public_resident_op_constructs_descriptor_only_mode_529_call() -> None:
    session = _SymmetricCallShapeSession()
    module = ht.HexagonDeviceModule(HexagonDeviceContext(session))
    x = ht.copy_to_hexagon(module, torch.ones((2, 8), dtype=torch.float32))

    out = torch.ops.helion_hexagon.symmetric_requant_u8(x, 2, 8)

    assert out.device.type == "hexagon"
    assert tuple(out.shape) == (32,)
    invokes = [p for p in session.payloads if p["op"] == "invoke_resident"]
    assert len(invokes) == 1
    request = invokes[0]
    assert request["kernel_id"] == KERNEL_ID
    assert request["mode"] == MODE
    assert request["M"] == 2
    assert request["N"] == 8
    assert set(request["inputs"][0]) == {
        "fd",
        "byte_offset",
        "storage_bytes",
        "logical_bytes",
        "dtype",
        "rank",
        "shape",
        "strides",
        "mapping_generation",
    }
    assert "data_b64" not in request
    assert module.ledger.dispatch_trace[-1]["handler"] == "symmetric_requant_u8"
