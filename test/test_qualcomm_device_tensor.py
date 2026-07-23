"""Phase F-A0: the device-tensor residency ABI & lifecycle, board-free.

The board proves the bytes actually stay on the DSP; what is pinned HERE is the
host-side contract that must hold before any silicon is involved: that a resident
buffer is passed to a kernel by reference (fd + offset + generation, no payload),
that a view shares its producer's allocation instead of copying, that a stale or
released reference fails loud with no auto-retransmit and no CPU fallback, and
that the only bytes that ever move are the ones an explicit copy put on the wire.

The session is faked. It records every op it is handed and answers with the
minimal shape the context expects, so a test can assert exactly which ops
crossed the (fake) wire -- and, crucially, that the ones residency is supposed to
eliminate never did.
"""

from __future__ import annotations

import base64
import struct
import unittest

from helion._compiler.qualcomm.device import hexagon_device_tensor as dt
from helion._compiler.qualcomm.device.hexagon_device_tensor import HexagonAllocator
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    HexagonDeviceContext,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    RESIDENT_TENSOR_ABI_VERSION,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import DeviceTensorABIError
from helion._compiler.qualcomm.device.hexagon_device_tensor import ReleasedBufferError
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    StaleDeviceTensorError,
)
from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError


class _FakeSession:
    """A stand-in runner that keeps resident buffers in a host-side dict.

    It exists to answer the six resident-tensor ops with the shape the context
    expects and to RECORD every op, so a test can assert what crossed the wire.
    It is not a device: the "device memory" is a bytearray per allocation, which
    is fine because these tests check the protocol and the lifecycle, not the
    numerics (the board does that).
    """

    # off-board: no DSP transport, so is_board is False and a resident success
    # carries the off-board model marker, never the board FD+offset marker.
    is_board = False

    def __init__(self, abi_version: int = RESIDENT_TENSOR_ABI_VERSION) -> None:
        self.ready = {"resident_tensor_abi": abi_version}
        self.ops: list[str] = []
        self.payloads: list[dict] = []
        self._buffers: dict[str, bytearray] = {}
        self._next_id = 0
        self._next_fd = 100
        self.invalidated: str | None = None

    def _invalidate(self, why: str) -> DeviceDispatchError:
        # mirror ResidentSession._invalidate: record why and RETURN the error the
        # caller raises (it does not raise itself).
        self.invalidated = why
        return DeviceDispatchError("invalidated", 0, why)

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
            return {"rpc_rc": 0, "abi_path": dt.ABI_PATH_MODEL,
                    "executor_kind": dt.EXECUTOR_KIND_MODEL}
        if op == "context_reset":
            self._buffers.clear()
            return {"ok": True}
        raise AssertionError(f"fake session got unknown op {op!r}")


def _ctx(abi_version: int = RESIDENT_TENSOR_ABI_VERSION):
    session = _FakeSession(abi_version)
    return HexagonDeviceContext(session), session


class TestResidentTensorSupport(unittest.TestCase):
    def test_runner_without_support_is_refused_up_front(self):
        # a runner that does not advertise the resident-tensor ABI is refused on
        # the first op, not sent a buffer_alloc it would abort on
        ctx, session = _ctx(abi_version=0)
        with self.assertRaises(DeviceDispatchError):
            ctx.buffer_alloc(16)
        self.assertEqual(session.ops, [])

    def test_supported_runner_allocates(self):
        ctx, session = _ctx()
        storage = ctx.buffer_alloc(16)
        self.assertEqual(session.ops, ["buffer_alloc"])
        self.assertEqual(storage.nbytes, 16)
        self.assertEqual(storage.generation, ctx.mapping_generation)


class TestZeroCopyResidency(unittest.TestCase):
    """The heart of the phase: K1's output becomes K2's input by reference."""

    def test_view_shares_producers_allocation(self):
        ctx, _ = _ctx()
        alloc = HexagonAllocator(ctx)
        produced = alloc.empty((4,), "fp32")
        # a consumer takes a view -- no allocation, same fd and allocation
        consumer = produced.view((2,), byte_offset=2 * 4)
        self.assertIs(consumer.storage, produced.storage)
        pd = produced.desc()
        cd = consumer.desc()
        self.assertEqual(pd.fd, cd.fd)
        self.assertEqual(pd.mapping_generation, cd.mapping_generation)
        self.assertEqual(cd.byte_offset, 8)
        self.assertEqual(cd.logical_bytes, 8)

    def test_view_allocates_nothing_on_the_wire(self):
        ctx, session = _ctx()
        alloc = HexagonAllocator(ctx)
        produced = alloc.empty((4,), "fp32")
        session.ops.clear()
        produced.view((2,), byte_offset=2 * 4)
        self.assertEqual(session.ops, [])

    def test_invoke_carries_only_descriptors_no_payload(self):
        ctx, session = _ctx()
        alloc = HexagonAllocator(ctx)
        x = alloc.empty((4,), "fp32")
        y = alloc.empty((4,), "fp32")
        session.ops.clear()
        ctx.invoke_resident("K1", [x.desc()], y.desc(), mode=1)
        self.assertEqual(session.ops, ["invoke_resident"])
        # what crossed the wire is fds + offsets, not bytes: no base64 payload
        # of any kind rode along with the kernel dispatch
        sent = session.payloads[-1]
        self.assertNotIn("data_b64", sent)
        self.assertNotIn("data_b64", sent["inputs"][0])
        self.assertNotIn("data_b64", sent["output"])
        self.assertEqual(sent["inputs"][0]["fd"], x.desc().fd)
        self.assertEqual(sent["output"]["fd"], y.desc().fd)


class TestExplicitCopyIsTheOnlyTransfer(unittest.TestCase):
    def test_h2d_then_d2h_roundtrips_exact_bytes(self):
        ctx, _ = _ctx()
        alloc = HexagonAllocator(ctx)
        vals = [1.0, 2.0, 3.0, 4.0]
        host = struct.pack("<4f", *vals)
        tensor = alloc.copy_from_host(host, (4,), "fp32")
        out = alloc.copy_to_host(tensor)
        self.assertEqual(out, host)

    def test_copy_from_host_rejects_wrong_length(self):
        ctx, _ = _ctx()
        alloc = HexagonAllocator(ctx)
        with self.assertRaises(DeviceTensorABIError):
            alloc.copy_from_host(b"\x00" * 3, (4,), "fp32")

    def test_d2h_of_a_view_returns_only_the_slice(self):
        ctx, _ = _ctx()
        alloc = HexagonAllocator(ctx)
        host = struct.pack("<4f", 10.0, 20.0, 30.0, 40.0)
        tensor = alloc.copy_from_host(host, (4,), "fp32")
        tail = tensor.view((2,), byte_offset=2 * 4)
        self.assertEqual(alloc.copy_to_host(tail), struct.pack("<2f", 30.0, 40.0))


class TestGenerationFailsLoud(unittest.TestCase):
    def test_reset_makes_prior_tensors_stale(self):
        ctx, _ = _ctx()
        alloc = HexagonAllocator(ctx)
        stale = alloc.empty((4,), "fp32")
        ctx.context_reset()
        with self.assertRaises(StaleDeviceTensorError):
            ctx.invoke_resident("K1", [stale.desc()], stale.desc(), mode=1)

    def test_reset_advances_generation(self):
        ctx, _ = _ctx()
        before = ctx.mapping_generation
        ctx.context_reset()
        self.assertEqual(ctx.mapping_generation, before + 1)

    def test_no_auto_retransmit_after_reset(self):
        # a stale copy must be refused, NOT silently re-uploaded
        ctx, session = _ctx()
        alloc = HexagonAllocator(ctx)
        stale = alloc.empty((4,), "fp32")
        ctx.context_reset()
        session.ops.clear()
        with self.assertRaises(StaleDeviceTensorError):
            ctx.buffer_copy_h2d(stale.storage, b"\x00" * 16)
        self.assertEqual(session.ops, [])

    def test_release_of_stale_storage_does_not_reach_transport(self):
        ctx, session = _ctx()
        alloc = HexagonAllocator(ctx)
        stale = alloc.empty((4,), "fp32")
        ctx.context_reset()
        session.ops.clear()
        stale.release()
        self.assertEqual(session.ops, [])


class TestRefcountLifecycle(unittest.TestCase):
    def test_last_reference_releases_the_buffer(self):
        ctx, session = _ctx()
        alloc = HexagonAllocator(ctx)
        tensor = alloc.empty((4,), "fp32")
        self.assertEqual(tensor.storage.refcount, 1)
        session.ops.clear()
        tensor.release()
        self.assertEqual(session.ops, ["buffer_release"])
        self.assertTrue(tensor.storage.released)

    def test_view_holds_the_buffer_until_last_reference(self):
        ctx, session = _ctx()
        alloc = HexagonAllocator(ctx)
        tensor = alloc.empty((4,), "fp32")
        view = tensor.view((2,), byte_offset=2 * 4)
        self.assertEqual(tensor.storage.refcount, 2)
        session.ops.clear()
        tensor.release()
        # one reference remains (the view): nothing freed yet
        self.assertEqual(session.ops, [])
        self.assertFalse(view.storage.released)
        view.release()
        self.assertEqual(session.ops, ["buffer_release"])
        self.assertTrue(view.storage.released)

    def test_use_after_release_is_refused(self):
        ctx, _ = _ctx()
        alloc = HexagonAllocator(ctx)
        tensor = alloc.empty((4,), "fp32")
        tensor.release()
        with self.assertRaises(ReleasedBufferError):
            tensor.desc()

    def test_release_is_idempotent(self):
        ctx, session = _ctx()
        alloc = HexagonAllocator(ctx)
        tensor = alloc.empty((4,), "fp32")
        tensor.release()
        session.ops.clear()
        tensor.release()  # second release is a local no-op
        self.assertEqual(session.ops, [])


class TestLayoutFailsLoud(unittest.TestCase):
    def test_non_contiguous_strides_refused(self):
        ctx, _ = _ctx()
        alloc = HexagonAllocator(ctx)
        tensor = alloc.empty((2, 3), "fp32")
        # a transpose is a gather the resident kernel does not do
        with self.assertRaises(DeviceTensorABIError):
            tensor.view((3, 2), strides=(1, 3))

    def test_view_past_end_of_storage_refused(self):
        ctx, _ = _ctx()
        alloc = HexagonAllocator(ctx)
        tensor = alloc.empty((4,), "fp32")
        with self.assertRaises(DeviceTensorABIError):
            tensor.view((4,), byte_offset=4)  # 4..20 > 16-byte storage

    def test_sub_byte_dtype_refused(self):
        ctx, _ = _ctx()
        alloc = HexagonAllocator(ctx)
        with self.assertRaises(DeviceTensorABIError):
            alloc.empty((8,), "int4")


class TestDescriptorBounds(unittest.TestCase):
    def test_span_past_storage_refused_at_descriptor(self):
        with self.assertRaises(DeviceTensorABIError):
            dt.DeviceTensorDesc(
                fd=1, byte_offset=8, storage_bytes=16, logical_bytes=16,
                dtype="fp32", rank=1, shape=(4,), strides=(1,),
                mapping_generation=1)

    def test_rank_shape_mismatch_refused(self):
        with self.assertRaises(DeviceTensorABIError):
            dt.DeviceTensorDesc(
                fd=1, byte_offset=0, storage_bytes=16, logical_bytes=16,
                dtype="fp32", rank=2, shape=(4,), strides=(1,),
                mapping_generation=1)


if __name__ == "__main__":
    unittest.main()
