"""Phase F-A3.4d: the board residency path never reaches the host oracle, and
the oracle fails loud if it is reached there -- board-free.

Work-order item 4: ``resident_q8_ref.py`` is a board-free ORACLE only. On the
real board the DSP produces the resident pre_bias (K1) and the resident final
(K2); the host must NEVER recompute either with the oracle, or it would be a
silent host substitution masquerading as a residency result. Yet
``run_q8_residency_chain`` called ``rq8.resident_q8_projection`` unconditionally
(driver line ~132) to stamp ``pre_bias_ref_sha256`` -- on a board session that
is exactly the forbidden host fallback.

This suite pins the fence:

* on a board session (``is_board = True``) the chain drives K1/K2 over the DSP
  simulator and NEVER calls the oracle -- ``pre_bias``/``final`` identity comes
  from the DSP-resident result + the frozen fixture SHA, not a host recompute;
* the oracle itself fails loud when entered under the board-path guard -- so a
  future silent fallback trips immediately instead of returning plausible bytes;
* the off-board numeric model path STILL uses the oracle (no regression): with
  no DSP, addressing resident bytes and computing via the host source of truth
  is the whole point of the model.

The board session double here stands in for the DSP by writing PRE-COMPUTED
resident bytes -- it does not call the oracle. So the oracle module is reachable
ONLY through a host-side fallback, and the tripwire on it detects that fallback
unambiguously.
"""

from __future__ import annotations

import base64
import unittest
from pathlib import Path

import numpy as np

from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device import resident_q8_ref as rq8
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    RESIDENT_TENSOR_ABI_VERSION,
)
from helion._compiler.qualcomm.device.resident_q8_driver import (
    run_q8_residency_chain,
)

_FIXTURE_DIR = Path(__file__).resolve().parent / "qualcomm_f_a3_fixtures"
_M, _K, _N = 1, 768, 3072
_GOLDEN_Z_SHA = (
    "6c26bf5a9db3bfcdf380d4aec901242301acc86f287779135db1164765cfc00c")
_PRE_BIAS_SHA = (
    "fa00950724fb110b0701f2ad7aa1ece51ef2c464abef1d2f0b21c015e26353fe")


def _load_fixture() -> dict:
    blob = (_FIXTURE_DIR / "cfc_blob.bin").read_bytes()
    bias = (_FIXTURE_DIR / "cfc_bias.bin").read_bytes()
    envelope = (_FIXTURE_DIR / "cfc_envelope.bin").read_bytes()
    return {"blob": blob, "bias": bias, "envelope": envelope}


def _precompute_dsp_bytes(fx: dict) -> dict:
    """Reference bytes the DSP simulator will write -- computed ONCE here, so the
    board double never touches the oracle at chain time."""
    act = np.frombuffer(fx["envelope"][:_M * _K], dtype=np.uint8)
    in2 = fx["envelope"][_M * _K:]
    pre = rq8.resident_q8_projection(act, fx["blob"], in2, M=_M, N=_N, K=_K)
    bias = np.frombuffer(fx["bias"], dtype=np.float32)
    final = rq8.resident_bias_add(pre, bias)
    return {"pre": pre.astype(np.float32).tobytes(),
            "final": final.astype(np.float32).tobytes()}


class _BoardSessionDouble:
    """A faithful DSP stand-in: is_board = True, authors the DSP evidence record,
    and writes PRE-COMPUTED resident bytes by mode -- it does NOT call the oracle.
    """

    is_board = True

    def __init__(self, dsp_bytes: dict) -> None:
        self.ready = {"resident_tensor_abi": RESIDENT_TENSOR_ABI_VERSION}
        self._dsp = dsp_bytes
        self._by_id: dict[str, dict] = {}
        self._by_fd: dict[int, str] = {}
        self._next_id = 0
        self._next_fd = 700
        self._generation = 1

    def _operand(self, desc: dict) -> dict:
        rb = self._by_id[self._by_fd[desc["fd"]]]
        return {
            "fd": desc["fd"], "generation": rb["generation"],
            "byte_offset": desc["byte_offset"], "span": desc["logical_bytes"],
            "dsp_addr": 0x60000000 + desc["fd"] * 0x1000 + desc["byte_offset"],
        }

    def _write_out(self, out: dict, payload_bytes: bytes) -> None:
        rb = self._by_id[self._by_fd[out["fd"]]]
        off = out["byte_offset"]
        rb["mem"][off:off + len(payload_bytes)] = payload_bytes

    def _request(self, payload: dict, timeout: float | None = None) -> dict:
        op = payload["op"]
        if op == "buffer_alloc":
            aid = f"b{self._next_id}"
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
            return {"data_b64": base64.b64encode(
                bytes(rb["mem"][off:off + n])).decode("ascii")}
        if op == "buffer_release":
            rb = self._by_id.pop(payload["allocation_id"], None)
            if rb is not None:
                self._by_fd.pop(rb["fd"], None)
            return {"released": 1}
        if op == "invoke_resident":
            mode = payload.get("mode", 0)
            if mode == abi.RESIDENT_KERNEL_MODES["f_a3_q8_projection_m1"]:
                self._write_out(payload["output"], self._dsp["pre"])
            elif mode == abi.RESIDENT_KERNEL_MODES["f_a3_bias_add_f32"]:
                self._write_out(payload["output"], self._dsp["final"])
            else:
                return {"rpc_rc": abi.HEX_ERR_BAD_MODE,
                        "abi_path": "fd_offset_dsp_map"}
            evidence = {
                "magic": abi.RESIDENT_EVIDENCE_ABI_TAG,
                "abi_version": abi.RESIDENT_ENTRY_ABI_VERSION,
                "rc": abi.HEX_OK, "mapping_status": abi.HEX_OK,
                "mode": mode,
                "n_operands": len(payload["inputs"]) + 1,
                "in0": self._operand(payload["inputs"][0]),
                "out": self._operand(payload["output"]),
            }
            return {"rpc_rc": 0, "abi_path": "fd_offset_dsp_map",
                    "evidence": evidence}
        raise AssertionError(f"unknown op {op!r}")


class TestBoardPathNeverReachesOracle(unittest.TestCase):
    def test_board_chain_does_not_call_oracle(self) -> None:
        fx = _load_fixture()
        session = _BoardSessionDouble(_precompute_dsp_bytes(fx))
        calls: list[str] = []
        real_proj = rq8.resident_q8_projection
        real_bias = rq8.resident_bias_add

        def trip_proj(*a, **k):
            calls.append("projection")
            return real_proj(*a, **k)

        def trip_bias(*a, **k):
            calls.append("bias_add")
            return real_bias(*a, **k)

        rq8.resident_q8_projection = trip_proj
        rq8.resident_bias_add = trip_bias
        try:
            ev = run_q8_residency_chain(session, fx)
        finally:
            rq8.resident_q8_projection = real_proj
            rq8.resident_bias_add = real_bias

        self.assertEqual(calls, [],
                         f"board path fell back to the host oracle: {calls}")
        # The board result still matches the frozen golden -- from the resident
        # DSP bytes + the frozen fixture SHA, not a host recompute.
        self.assertEqual(ev["z_output_sha256"], _GOLDEN_Z_SHA)
        self.assertEqual(ev["pre_bias_ref_sha256"], _PRE_BIAS_SHA)

    def test_oracle_fails_loud_under_board_guard(self) -> None:
        fx = _load_fixture()
        act = np.frombuffer(fx["envelope"][:_M * _K], dtype=np.uint8)
        in2 = fx["envelope"][_M * _K:]
        pre = rq8.resident_q8_projection(act, fx["blob"], in2, M=_M, N=_N, K=_K)
        bias = np.frombuffer(fx["bias"], dtype=np.float32)
        with rq8.board_path_guard():
            with self.assertRaises(rq8.ResidentOracleOnBoardPathError):
                rq8.resident_q8_projection(act, fx["blob"], in2,
                                           M=_M, N=_N, K=_K)
            with self.assertRaises(rq8.ResidentOracleOnBoardPathError):
                rq8.resident_bias_add(pre, bias)
        # Outside the guard the oracle works again (off-board coverage).
        again = rq8.resident_bias_add(pre, bias)
        self.assertEqual(again.shape, (_M, _N))


class TestOffboardStillUsesOracle(unittest.TestCase):
    """The off-board numeric model must keep computing via the oracle -- there is
    no DSP, so the host source of truth is the point. The board fence must not
    regress it."""

    def test_offboard_chain_calls_oracle(self) -> None:
        from test.test_qualcomm_hexagon_f_a3_3_driver import (
            _Q8ResidentRunnerModel,
        )

        session = _Q8ResidentRunnerModel()
        calls: list[str] = []
        real_proj = rq8.resident_q8_projection

        def trip_proj(*a, **k):
            calls.append("projection")
            return real_proj(*a, **k)

        rq8.resident_q8_projection = trip_proj
        try:
            ev = run_q8_residency_chain(session, _load_fixture())
        finally:
            rq8.resident_q8_projection = real_proj

        self.assertTrue(calls, "off-board path did not use the host oracle")
        self.assertEqual(ev["z_output_sha256"], _GOLDEN_Z_SHA)


if __name__ == "__main__":
    unittest.main()
