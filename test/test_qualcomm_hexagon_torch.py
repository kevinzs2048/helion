"""Phase F-A1: the PyTorch hexagon dispatcher & two-kernel residency proof.

The board proves the numerics on silicon; what is pinned HERE, board-free, is the
DATAFLOW the whole phase rests on: a genuine ``device.type == "hexagon"`` tensor
whose bytes never touch the host between kernels, K1's resident output BECOMING
K2's resident input by fd + allocation + generation + offset, and every op that
the residency layer cannot honor failing loud instead of silently going through
the CPU.

The session is faked -- it keeps "device memory" in host bytearrays and computes
K1 (``x + c``) and K2 (``x * c``) on those bytearrays so a test can check exact
float32 results -- but every transfer still goes through the real F-A0 protocol,
so the ledger's forbidden counters (host materialization, adb, inline output,
file I/O, rpcmem realloc, CPU fallback) mean exactly what they say.
"""

from __future__ import annotations

import base64
import struct
import unittest

import torch

from helion._compiler.qualcomm.device import hexagon_torch as ht
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    ABI_PATH_MODEL,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    EXECUTOR_KIND_MODEL,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    HexagonDeviceContext,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    RESIDENT_TENSOR_ABI_VERSION,
)
from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError


class _ComputingFakeSession:
    """A fake runner that stores resident buffers AND computes K1/K2 on them.

    Unlike the F-A0 fake (which only shuttles bytes), this one runs the two
    kernels on the host-side bytearray so a test can assert exact float32
    numerics. Crucially it computes IN PLACE on the resident buffers addressed by
    fd + byte_offset -- it never sends bytes back for a kernel invoke, so a test
    that inspects ``payloads`` sees only descriptors on invoke_resident, never a
    data payload.
    """

    # off-board numeric model: computes on host bytearrays addressed by
    # fd+byte_offset. It is NOT the board, so it declares is_board=False and
    # returns the off-board executor marker -- never the DSP FD+offset marker.
    is_board = False

    def __init__(self, abi_version: int = RESIDENT_TENSOR_ABI_VERSION) -> None:
        self.ready = {"resident_tensor_abi": abi_version}
        self.ops: list[str] = []
        self.payloads: list[dict] = []
        self._buffers: dict[str, bytearray] = {}
        self._fd_to_alloc: dict[int, str] = {}
        self._next_id = 0
        self._next_fd = 100
        self.invalidated: str | None = None

    def _invalidate(self, why: str) -> DeviceDispatchError:
        self.invalidated = why
        return DeviceDispatchError("invalidated", 0, why)

    def _alloc_for_fd(self, fd: int) -> str:
        return self._fd_to_alloc[fd]

    def _apply_kernel(self, payload: dict) -> None:
        # both K1 and K2 are elementwise scalar ops over float32; the scalar
        # rides in "eps". add vs mul is the kernel_id.
        kid = payload["kernel_id"]
        scalar = payload["eps"]
        src = payload["inputs"][0]
        dst = payload["output"]
        sbuf = self._buffers[self._alloc_for_fd(src["fd"])]
        dbuf = self._buffers[self._alloc_for_fd(dst["fd"])]
        n = src["logical_bytes"] // 4
        vals = struct.unpack_from(f"<{n}f", sbuf, src["byte_offset"])
        if kid == ht.K1_KERNEL_ID:
            out = [v + scalar for v in vals]
        elif kid == ht.K2_KERNEL_ID:
            out = [v * scalar for v in vals]
        else:
            raise AssertionError(f"fake runner got unknown kernel {kid!r}")
        struct.pack_into(f"<{n}f", dbuf, dst["byte_offset"], *out)

    def _request(self, payload: dict, timeout: float) -> dict:
        op = payload["op"]
        self.ops.append(op)
        self.payloads.append(payload)
        if op == "buffer_alloc":
            alloc_id = f"alloc{self._next_id}"
            fd = self._next_fd
            self._next_id += 1
            self._next_fd += 1
            self._buffers[alloc_id] = bytearray(payload["nbytes"])
            self._fd_to_alloc[fd] = alloc_id
            return {"allocation_id": alloc_id, "fd": fd, "nbytes": payload["nbytes"]}
        if op == "buffer_copy_h2d":
            buf = self._buffers[payload["allocation_id"]]
            data = base64.b64decode(payload["data_b64"])
            off = payload["byte_offset"]
            buf[off:off + len(data)] = data
            return {"copied": len(data)}
        if op == "buffer_copy_d2h":
            buf = self._buffers[payload["allocation_id"]]
            off = payload["byte_offset"]
            n = payload["nbytes"]
            data = bytes(buf[off:off + n])
            return {"data_b64": base64.b64encode(data).decode("ascii")}
        if op == "buffer_release":
            self._buffers.pop(payload["allocation_id"], None)
            return {"released": 1}
        if op == "invoke_resident":
            self._apply_kernel(payload)
            return {"rpc_rc": 0, "abi_path": ABI_PATH_MODEL,
                    "executor_kind": EXECUTOR_KIND_MODEL}
        if op == "context_reset":
            self._buffers.clear()
            return {"ok": True}
        raise AssertionError(f"fake session got unknown op {op!r}")


def _module():
    session = _ComputingFakeSession()
    ctx = HexagonDeviceContext(session)
    return ht.HexagonDeviceModule(ctx), session


class TestRealDeviceSurface(unittest.TestCase):
    """The wrapper must be a genuine hexagon tensor, not a disguised CPU one."""

    def test_device_type_is_hexagon(self):
        module, _ = _module()
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        X = ht.copy_to_hexagon(module, x)
        self.assertIsInstance(X, torch.Tensor)
        self.assertEqual(X.device.type, "hexagon")
        self.assertEqual(tuple(X.shape), (4,))
        self.assertEqual(X.dtype, torch.float32)

    def test_wrapper_holds_no_cpu_activation_storage(self):
        # the activation bytes live in the resident buffer; the wrapper carries a
        # descriptor, not a CPU copy of the data.
        module, _ = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        self.assertTrue(hasattr(X, "resident"))
        self.assertEqual(X.resident.desc().dtype, "fp32")


class TestTwoKernelResidencyChain(unittest.TestCase):
    """K1(X)->Y ; K2(Y)->Z, entirely resident. The heart of Phase F."""

    def test_add_then_mul_exact_float32(self):
        module, _ = _module()
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        X = ht.copy_to_hexagon(module, x)
        Y = X + 1.0          # K1: aten.add.Tensor
        Z = Y * 2.0          # K2: aten.mul.Tensor
        z = ht.copy_to_cpu(Z)
        expected = (x + 1.0) * 2.0
        self.assertTrue(torch.equal(z, expected))

    def test_k1_output_is_k2_input_by_reference(self):
        # the proof: K1's output descriptor and K2's input descriptor name the
        # SAME fd / allocation / generation / offset -- the buffer did not move.
        module, session = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        Y = X + 1.0
        Z = Y * 2.0
        invokes = [p for p in session.payloads if p["op"] == "invoke_resident"]
        self.assertEqual(len(invokes), 2)
        k1, k2 = invokes
        self.assertEqual(k1["kernel_id"], ht.K1_KERNEL_ID)
        self.assertEqual(k2["kernel_id"], ht.K2_KERNEL_ID)
        # K1 wrote its output to the buffer K2 then reads as input
        self.assertEqual(k1["output"]["fd"], k2["inputs"][0]["fd"])
        self.assertEqual(k1["output"]["byte_offset"], k2["inputs"][0]["byte_offset"])
        self.assertEqual(
            k1["output"]["mapping_generation"],
            k2["inputs"][0]["mapping_generation"])
        # and it is the Y tensor's own storage
        self.assertEqual(k1["output"]["fd"], Y.resident.desc().fd)
        self.assertEqual(Z.device.type, "hexagon")

    def test_k1_and_k2_are_distinct_kernels_two_invokes(self):
        module, session = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([2.0, 4.0]))
        Z = (X + 1.0) * 2.0
        del Z
        self.assertEqual(module.ledger.k1_invokes, 1)
        self.assertEqual(module.ledger.k2_invokes, 1)
        self.assertNotEqual(ht.K1_KERNEL_ID, ht.K2_KERNEL_ID)
        invokes = [p for p in session.payloads if p["op"] == "invoke_resident"]
        self.assertEqual([p["kernel_id"] for p in invokes],
                         [ht.K1_KERNEL_ID, ht.K2_KERNEL_ID])


class TestNonzeroOffsetViewConsumption(unittest.TestCase):
    """K2 consuming a nonzero-offset view of K1's output, still by reference."""

    def test_k2_consumes_tail_view_of_k1_output(self):
        module, session = _module()
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        X = ht.copy_to_hexagon(module, x)
        Y = X + 1.0                                  # [2,3,4,5]
        tail = torch.as_strided(Y, (2,), (1,), 2)    # view at element offset 2
        Z = tail * 2.0                               # K2 on the view -> [8,10]
        z = ht.copy_to_cpu(Z)
        self.assertTrue(torch.equal(z, torch.tensor([8.0, 10.0])))

    def test_view_shares_producer_fd_at_nonzero_offset(self):
        module, session = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        Y = X + 1.0
        tail = torch.as_strided(Y, (2,), (1,), 2)
        self.assertEqual(tail.resident.desc().fd, Y.resident.desc().fd)
        self.assertEqual(tail.resident.desc().byte_offset, 2 * 4)
        self.assertEqual(
            tail.resident.desc().mapping_generation,
            Y.resident.desc().mapping_generation)

    def test_view_creation_is_free_on_the_wire(self):
        module, session = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        Y = X + 1.0
        session.ops.clear()
        torch.as_strided(Y, (2,), (1,), 2)
        self.assertEqual(session.ops, [])


class TestFailLoudNoCpuFallback(unittest.TestCase):
    def test_unsupported_op_raises_no_fallback(self):
        module, _ = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        # sin is not registered; it must fail loud, never go to CPU
        with self.assertRaises(DeviceDispatchError):
            torch.sin(X)
        self.assertTrue(module.ledger.unsupported_ops)
        self.assertEqual(module.ledger.cpu_fallbacks, 0)

    def test_tensor_tensor_add_is_refused(self):
        module, _ = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0]))
        Y = ht.copy_to_hexagon(module, torch.tensor([3.0, 4.0]))
        with self.assertRaises(DeviceDispatchError):
            X + Y

    def test_noncontiguous_view_fails_loud(self):
        module, _ = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        Y = X + 1.0
        # a strided (non-contiguous) as_strided is a gather the kernel won't do
        with self.assertRaises(DeviceDispatchError):
            torch.as_strided(Y, (2,), (2,), 0)


class TestResidencyLedgerCounters(unittest.TestCase):
    """Everything residency forbids between H2D and D2H stays exactly zero."""

    def test_full_chain_ledger_is_clean(self):
        module, session = _module()
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        X = ht.copy_to_hexagon(module, x)
        Y = X + 1.0
        Z = Y * 2.0
        ht.copy_to_cpu(Z)
        led = module.ledger.snapshot()
        # exactly one genuine input in, one genuine output out
        self.assertEqual(led["h2d_count"], 1)
        self.assertEqual(led["d2h_count"], 1)
        self.assertEqual(led["k1_invokes"], 1)
        self.assertEqual(led["k2_invokes"], 1)
        # the forbidden set, all zero
        self.assertEqual(led["host_materializations"], 0)
        self.assertEqual(led["cpu_fallbacks"], 0)
        self.assertEqual(led["unsupported_ops"], [])

    def test_only_the_two_copies_carry_data_not_the_invokes(self):
        # data crosses the wire on exactly two ops: the H2D ingress (data rides
        # OUT in the request) and the D2H egress (data rides BACK in the reply).
        # The two invokes in between carry descriptors only -- no bytes at all.
        module, session = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        Z = (X + 1.0) * 2.0
        ht.copy_to_cpu(Z)
        # request side: the only outbound data payload is the H2D input
        req_with_data = [p["op"] for p in session.payloads if "data_b64" in p]
        self.assertEqual(req_with_data, ["buffer_copy_h2d"])
        # the D2H egress happened exactly once (its bytes come back in the reply)
        self.assertEqual(session.ops.count("buffer_copy_d2h"), 1)
        # neither invoke smuggled a payload in its descriptors
        for p in session.payloads:
            if p["op"] == "invoke_resident":
                self.assertNotIn("data_b64", p)
                self.assertNotIn("data_b64", p["inputs"][0])
                self.assertNotIn("data_b64", p["output"])

    def test_no_transfers_between_the_two_invokes(self):
        # between K1 and K2 there must be NO buffer_copy op at all -- the buffer
        # stays put, so the op stream shows the two invokes adjacent (modulo the
        # output alloc for Z, which carries no data).
        module, session = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        session.ops.clear()
        session.payloads.clear()
        Z = (X + 1.0) * 2.0
        del Z
        between = session.ops
        self.assertNotIn("buffer_copy_h2d", between)
        self.assertNotIn("buffer_copy_d2h", between)
        self.assertEqual(between.count("invoke_resident"), 2)


if __name__ == "__main__":
    unittest.main()
