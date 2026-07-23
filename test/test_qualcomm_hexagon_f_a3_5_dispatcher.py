"""Phase F-A3.5: the Q8 residency chain reaches the resident kernels THROUGH the
PyTorch dispatcher -- the path B found missing (``pytorch_dispatcher_path_missing``).

F-A3.4 landed the native resident Q8 projection (mode 513) and bias-add (mode
514) and threaded K1's three / K2's two inputs through the resident entry. But
the only way to REACH those kernels from Python was ``run_q8_residency_chain``
calling ``HexagonDeviceContext.invoke_resident`` directly -- there was no torch
op, so ``__torch_dispatch__`` never routed the Q8 chain. A real model that emits
``torch.ops.helion_hexagon.q8_projection_m1`` / ``bias_add_f32`` had nothing to
dispatch to.

This suite pins the closure, board-free:

* two REAL torch custom ops, ``helion_hexagon::q8_projection_m1`` (act + packed
  blob + qparam -> resident pre_bias, mode 513) and ``helion_hexagon::bias_add_f32``
  (pre_bias + bias -> resident final, mode 514), each ENTERING
  ``HexagonDeviceTensor.__torch_dispatch__`` when called on device tensors;
* the dispatch handler validates operands, allocates a resident output, and
  reaches the frozen ``invoke_resident`` with the ABI-bound mode -- no CPU
  fallback, no host tensor backing;
* the two-op chain produces the mode 513 -> 514 trace with exactly two invokes,
  K1's resident output becoming K2's resident input by fd + generation + offset;
* the result is bit-exact vs the board-free oracle (``resident_q8_ref``).

The kernels' numerics are the runner's (fake here, real Helion codegen on the
board). What is proven board-free is that the DISPATCHER PATH exists and routes
the Q8 chain through ``__torch_dispatch__`` to the resident kernels.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device import hexagon_torch as ht
from helion._compiler.qualcomm.device import resident_q8_ref as rq8
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    HexagonDeviceContext,
)
from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError

# The board-free runner model that resolves operands by fd+byte_offset and
# dispatches by mode through the host oracle -- reused verbatim from the F-A3.3
# driver suite so this suite proves the SAME numerics reached through dispatch.
from test.test_qualcomm_hexagon_f_a3_3_driver import _Q8ResidentRunnerModel

_FIXTURE_DIR = Path(__file__).resolve().parent / "qualcomm_f_a3_fixtures"
_LAYOUT = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1
_K_BLOCK = pf.K_BLOCK  # 256

_Q8_PROJECTION = "q8_projection_m1"
_BIAS_ADD = "bias_add_f32"
_K1_KERNEL_ID = "f_a3_q8_projection_m1"
_K2_KERNEL_ID = "f_a3_bias_add_f32"


def _module():
    session = _Q8ResidentRunnerModel()
    ctx = HexagonDeviceContext(session)
    return ht.HexagonDeviceModule(ctx), session


def _synth_q8(seed: int, M: int, K: int, N: int) -> dict:
    """Deterministic small Q8 case (same recipe as F-A3.4's native tests)."""
    rng = np.random.RandomState(seed)
    D = K // _K_BLOCK
    w_logical = rng.randint(-127, 128, size=(K, N)).astype(np.int8)
    wscale = (rng.rand(D, N).astype(np.float32) * 0.03 + 0.001)
    blob = pf.build_blob(torch.from_numpy(w_logical), torch.from_numpy(wscale),
                         _LAYOUT)
    act_u8 = rng.randint(0, 256, size=(M, K)).astype(np.uint8)
    azp = rng.randint(-20, 20, size=(M,)).astype(np.int32)
    ascale = (rng.rand(M).astype(np.float32) * 0.02 + 0.001)
    bias = (rng.rand(N).astype(np.float32) * 2.0 - 1.0).astype(np.float32)
    return dict(blob=bytes(blob), act_u8=act_u8, azp=azp, ascale=ascale,
                bias=bias, M=M, N=N, K=K, D=D)


def _qparam(azp: np.ndarray, ascale: np.ndarray) -> bytes:
    return (np.asarray(azp, dtype=np.int32).tobytes()
            + np.asarray(ascale, dtype=np.float32).tobytes())


def _to_hex(module, arr: np.ndarray, dtype: torch.dtype):
    return ht.copy_to_hexagon(module, torch.from_numpy(
        np.ascontiguousarray(arr).copy()).to(dtype))


def _proj_op():
    return getattr(torch.ops.helion_hexagon, _Q8_PROJECTION)


def _bias_op():
    return getattr(torch.ops.helion_hexagon, _BIAS_ADD)


class TestQ8ProjectionOpRoutesThroughDispatch(unittest.TestCase):
    """Mode 513: the projection op enters __torch_dispatch__ and reaches the
    resident kernel, bit-exact vs the oracle."""

    def test_projection_op_is_registered(self):
        # the public torch op must exist under the helion_hexagon namespace
        self.assertTrue(hasattr(torch.ops.helion_hexagon, _Q8_PROJECTION))

    def test_projection_enters_dispatch_and_invokes_mode_513(self):
        c = _synth_q8(3, M=1, K=768, N=64)
        module, session = _module()
        act = _to_hex(module, c["act_u8"], torch.uint8)
        blob = _to_hex(module, np.frombuffer(c["blob"], dtype=np.int8),
                       torch.int8)
        qp = _qparam(c["azp"], c["ascale"])
        qparam = _to_hex(module, np.frombuffer(qp, dtype=np.uint8), torch.uint8)

        pre = _proj_op()(act, blob, qparam, c["M"], c["N"], c["K"])

        # it stayed on the hexagon device -- no CPU materialization
        self.assertEqual(pre.device.type, "hexagon")
        self.assertEqual(tuple(pre.shape), (c["M"], c["N"]))
        # exactly one resident invoke, and it carried mode 513
        invokes = [p for p in session.payloads if p["op"] == "invoke_resident"]
        self.assertEqual(len(invokes), 1)
        self.assertEqual(invokes[0]["mode"],
                         abi.RESIDENT_KERNEL_MODES[_K1_KERNEL_ID])
        self.assertEqual(invokes[0]["kernel_id"], _K1_KERNEL_ID)

    def test_projection_result_bitexact_vs_oracle(self):
        c = _synth_q8(4, M=1, K=512, N=128)
        module, _ = _module()
        act = _to_hex(module, c["act_u8"], torch.uint8)
        blob = _to_hex(module, np.frombuffer(c["blob"], dtype=np.int8),
                       torch.int8)
        qp = _qparam(c["azp"], c["ascale"])
        qparam = _to_hex(module, np.frombuffer(qp, dtype=np.uint8), torch.uint8)

        pre = _proj_op()(act, blob, qparam, c["M"], c["N"], c["K"])
        got = ht.copy_to_cpu(pre).numpy().reshape(c["M"], c["N"])
        want = rq8.resident_q8_projection(
            c["act_u8"], c["blob"], qp, M=c["M"], N=c["N"], K=c["K"])
        np.testing.assert_array_equal(got, want)


class TestBiasAddOpRoutesThroughDispatch(unittest.TestCase):
    """Mode 514: the bias-add op enters __torch_dispatch__ and reaches the
    resident kernel, bit-exact vs the oracle."""

    def test_bias_add_op_is_registered(self):
        self.assertTrue(hasattr(torch.ops.helion_hexagon, _BIAS_ADD))

    def test_bias_add_enters_dispatch_and_invokes_mode_514(self):
        rng = np.random.RandomState(9)
        M, N = 1, 3072
        pre = (rng.rand(M, N).astype(np.float32) * 4 - 2).astype(np.float32)
        bias = (rng.rand(N).astype(np.float32) * 2 - 1).astype(np.float32)
        module, session = _module()
        i_pre = _to_hex(module, pre, torch.float32)
        i_bias = _to_hex(module, bias, torch.float32)

        final = _bias_op()(i_pre, i_bias)

        self.assertEqual(final.device.type, "hexagon")
        invokes = [p for p in session.payloads if p["op"] == "invoke_resident"]
        self.assertEqual(len(invokes), 1)
        self.assertEqual(invokes[0]["mode"],
                         abi.RESIDENT_KERNEL_MODES[_K2_KERNEL_ID])
        self.assertEqual(invokes[0]["kernel_id"], _K2_KERNEL_ID)
        got = ht.copy_to_cpu(final).numpy().reshape(M, N)
        want = rq8.resident_bias_add(pre, bias)
        np.testing.assert_array_equal(got, want)


class TestTwoOpChainThroughDispatch(unittest.TestCase):
    """The full K1->K2 chain, both hops through __torch_dispatch__: mode 513
    then 514, exactly two invokes, K1.out becoming K2.in by reference."""

    def test_chain_trace_is_513_then_514_two_invokes(self):
        c = _synth_q8(5, M=1, K=768, N=256)
        module, session = _module()
        act = _to_hex(module, c["act_u8"], torch.uint8)
        blob = _to_hex(module, np.frombuffer(c["blob"], dtype=np.int8),
                       torch.int8)
        qp = _qparam(c["azp"], c["ascale"])
        qparam = _to_hex(module, np.frombuffer(qp, dtype=np.uint8), torch.uint8)
        bias = _to_hex(module, c["bias"][:c["N"]], torch.float32)

        pre = _proj_op()(act, blob, qparam, c["M"], c["N"], c["K"])
        final = _bias_op()(pre, bias)

        invokes = [p for p in session.payloads if p["op"] == "invoke_resident"]
        self.assertEqual([p["mode"] for p in invokes],
                         [abi.RESIDENT_KERNEL_MODES[_K1_KERNEL_ID],
                          abi.RESIDENT_KERNEL_MODES[_K2_KERNEL_ID]])
        # K1's resident output IS K2's resident input, by reference
        k1, k2 = invokes
        self.assertEqual(k1["output"]["fd"], k2["inputs"][0]["fd"])
        self.assertEqual(k1["output"]["byte_offset"],
                         k2["inputs"][0]["byte_offset"])
        self.assertEqual(k1["output"]["mapping_generation"],
                         k2["inputs"][0]["mapping_generation"])
        self.assertEqual(final.device.type, "hexagon")

    def test_chain_result_bitexact_vs_oracle(self):
        c = _synth_q8(6, M=1, K=768, N=256)
        module, _ = _module()
        act = _to_hex(module, c["act_u8"], torch.uint8)
        blob = _to_hex(module, np.frombuffer(c["blob"], dtype=np.int8),
                       torch.int8)
        qp = _qparam(c["azp"], c["ascale"])
        qparam = _to_hex(module, np.frombuffer(qp, dtype=np.uint8), torch.uint8)
        bias = _to_hex(module, c["bias"][:c["N"]], torch.float32)

        pre = _proj_op()(act, blob, qparam, c["M"], c["N"], c["K"])
        final = _bias_op()(pre, bias)
        got = ht.copy_to_cpu(final).numpy().reshape(c["M"], c["N"])

        want_pre = rq8.resident_q8_projection(
            c["act_u8"], c["blob"], qp, M=c["M"], N=c["N"], K=c["K"])
        want = rq8.resident_bias_add(want_pre, c["bias"][:c["N"]])
        np.testing.assert_array_equal(got, want)


class TestDispatchFailsLoud(unittest.TestCase):
    """Every illegal operand set fails loud at the dispatcher, no CPU fallback."""

    def test_projection_on_cpu_tensors_does_not_reach_resident(self):
        c = _synth_q8(7, M=1, K=512, N=64)
        module, session = _module()
        # CPU tensors -> the op body would run (fake registration), never the
        # resident dispatch handler; assert no resident invoke happened.
        act = torch.from_numpy(c["act_u8"])
        blob = torch.from_numpy(np.frombuffer(c["blob"], dtype=np.int8).copy())
        qparam = torch.from_numpy(
            np.frombuffer(_qparam(c["azp"], c["ascale"]), dtype=np.uint8).copy())
        with self.assertRaises(Exception):
            _proj_op()(act, blob, qparam, c["M"], c["N"], c["K"])
        self.assertEqual(
            [p for p in session.payloads if p["op"] == "invoke_resident"], [])

    def test_projection_wrong_activation_dtype_fails_loud(self):
        c = _synth_q8(8, M=1, K=512, N=64)
        module, _ = _module()
        # activation as fp32 instead of uint8 -- a wrong-dtype operand set
        act = _to_hex(module, c["act_u8"].astype(np.float32), torch.float32)
        blob = _to_hex(module, np.frombuffer(c["blob"], dtype=np.int8),
                       torch.int8)
        qparam = _to_hex(module, np.frombuffer(
            _qparam(c["azp"], c["ascale"]), dtype=np.uint8), torch.uint8)
        with self.assertRaises(DeviceDispatchError):
            _proj_op()(act, blob, qparam, c["M"], c["N"], c["K"])

    def test_projection_declared_shape_mismatch_fails_loud(self):
        # activation is [M,K] but the caller declares a different K: the handler
        # refuses rather than reading past / short of the resident bytes.
        c = _synth_q8(11, M=1, K=512, N=64)
        module, session = _module()
        act = _to_hex(module, c["act_u8"], torch.uint8)
        blob = _to_hex(module, np.frombuffer(c["blob"], dtype=np.int8),
                       torch.int8)
        qparam = _to_hex(module, np.frombuffer(
            _qparam(c["azp"], c["ascale"]), dtype=np.uint8), torch.uint8)
        with self.assertRaises(DeviceDispatchError):
            _proj_op()(act, blob, qparam, c["M"], c["N"], c["K"] + 256)
        self.assertEqual(
            [p for p in session.payloads if p["op"] == "invoke_resident"], [])

    def test_bias_add_wrong_bias_length_fails_loud(self):
        # bias must be exactly [N]; a [N-1] bias is a different operand set and
        # is refused before the wire.
        rng = np.random.RandomState(12)
        M, N = 1, 256
        pre = (rng.rand(M, N).astype(np.float32) * 4 - 2).astype(np.float32)
        bias = (rng.rand(N - 1).astype(np.float32) * 2 - 1).astype(np.float32)
        module, session = _module()
        i_pre = _to_hex(module, pre, torch.float32)
        i_bias = _to_hex(module, bias, torch.float32)
        with self.assertRaises(DeviceDispatchError):
            _bias_op()(i_pre, i_bias)
        self.assertEqual(
            [p for p in session.payloads if p["op"] == "invoke_resident"], [])

    def test_projection_mixed_context_fails_loud(self):
        # activation and weight from two SEPARATE modules (two contexts) name
        # fds in different mapping tables; meeting them in one kernel is refused.
        c = _synth_q8(13, M=1, K=512, N=64)
        module_a, session_a = _module()
        module_b, _ = _module()
        act = _to_hex(module_a, c["act_u8"], torch.uint8)
        blob = _to_hex(module_b, np.frombuffer(c["blob"], dtype=np.int8),
                       torch.int8)
        qparam = _to_hex(module_a, np.frombuffer(
            _qparam(c["azp"], c["ascale"]), dtype=np.uint8), torch.uint8)
        with self.assertRaises(DeviceDispatchError):
            _proj_op()(act, blob, qparam, c["M"], c["N"], c["K"])
        self.assertEqual(
            [p for p in session_a.payloads if p["op"] == "invoke_resident"], [])


class TestNoDrift(unittest.TestCase):
    """The dispatcher closure must not move any frozen invariant: the mode
    bindings, the ABI version, and the F-A1 scalar-broadcast kernels stay put."""

    def test_mode_bindings_are_frozen(self):
        self.assertEqual(abi.RESIDENT_ENTRY_ABI_VERSION, 3)
        self.assertEqual(abi.RESIDENT_KERNEL_MODES[_K1_KERNEL_ID], 513)
        self.assertEqual(abi.RESIDENT_KERNEL_MODES[_K2_KERNEL_ID], 514)
        # the F-A1 scalar kernels keep modes 1 and 2 -- the Q8 chain did not
        # renumber or displace them.
        self.assertEqual(abi.RESIDENT_KERNEL_MODES["f_a1_k1_add_scalar"], 1)
        self.assertEqual(abi.RESIDENT_KERNEL_MODES["f_a1_k2_mul_scalar"], 2)

    def test_f_a1_scalar_kernels_still_route_through_dispatch(self):
        # the F-A1 add/mul path (modes 1/2) is untouched by the Q8 ops: an
        # aten.add on a device tensor still reaches the resident kernel. Driven
        # over the F-A1 computing session (which honors modes 1/2), proving the
        # Q8 closure did not displace the scalar-broadcast path.
        from test.test_qualcomm_hexagon_torch import _ComputingFakeSession
        rng = np.random.RandomState(14)
        x = (rng.rand(1, 16).astype(np.float32)).astype(np.float32)
        session = _ComputingFakeSession()
        ctx = HexagonDeviceContext(session)
        module = ht.HexagonDeviceModule(ctx)
        xt = _to_hex(module, x, torch.float32)
        y = xt + 2.0
        self.assertEqual(y.device.type, "hexagon")
        invokes = [p for p in session.payloads if p["op"] == "invoke_resident"]
        self.assertEqual(len(invokes), 1)
        self.assertEqual(invokes[0]["mode"],
                         abi.RESIDENT_KERNEL_MODES["f_a1_k1_add_scalar"])


if __name__ == "__main__":
    unittest.main()
