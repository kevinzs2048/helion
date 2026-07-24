"""Phase F-A3.10: host-side session-scoped resident storage pool -- board-free.

F-A3.7 made the FastRPC mapping persist across invokes (map once at alloc, warm
lookup-only). F-A3.8/F-A3.9 made the resident bytes coherent (uncached rpcmem +
DSP dcache maintenance). What is STILL churning per chain is the physical
storage itself: every K1 pre_bias output, every K2 final output, and every
host-roundtrip baseline temp is a fresh ``buffer_alloc`` (one rpcmem_alloc +
fastrpc_mmap + coherency_register) and, on last-reference, a physical
``buffer_release`` (munmap + rpc_free). Over a 28-chain soak that is 28x
alloc/free per output role -- the exact per-chain overhead that sank the
F-A3.6/F-A3.7 perf trials.

F-A3.10 removes that churn with a PURE HOST-SIDE pool. No new runner op, no
protocol bump: the physical buffer and its mapping already persist within the
session, so returning a *logical* tensor only needs host-side allocator
bookkeeping.

* ``reserve(role, dtype, shape, count)`` -- called BEFORE warmup, uses the
  EXISTING ``buffer_alloc`` to physically allocate + map ``count`` slots for a
  role. This is the ONLY place physical allocation happens.
* ``seal()`` -- freezes the pool. After it, a pool miss FAILS LOUD; there is no
  degrading to a fresh physical allocation on the hot path.
* ``acquire(role, dtype, shape)`` -- pops a free slot from the HOST free-list and
  wraps it in a tensor. Sends NO runner request.
* ``recycle(storage)`` -- returns a slot to the HOST free-list. Does NOT call
  ``buffer_release`` and does NOT fake coherency clean. A slot whose handed-out
  tensor/view is still live (refcount above the pool baseline) is NOT recyclable.
* ``close()`` -- releases every reserved physical storage ONCE via the existing
  ``buffer_release``; ``context_reset`` invalidates the pool the same way.

The pool key is ``(role, dtype, shape, strides, capacity, generation)`` -- NOT
just nbytes. ``pre_bias``, ``final`` and ``baseline_temp`` are distinct roles
even though all three are fp32[1,3072] (12288 bytes): a role must NEVER hand out
another role's slot.

This suite is board-free: it drives the pool over an in-process ``_FakeSession``
that records every op, so a test can assert EXACTLY which ops crossed the (fake)
wire -- and, crucially, that ``buffer_alloc``/``buffer_release`` never do inside
the warm window.
"""

from __future__ import annotations

import unittest

from helion._compiler.qualcomm.device import hexagon_device_tensor as dt
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    HexagonAllocator,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    HexagonDeviceContext,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    HexagonSessionPool,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    ResidentPoolError,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    RESIDENT_TENSOR_ABI_VERSION,
)


# The three roles the Q8 residency chain churns, all fp32[1,3072] = 12288B.
# Identical footprint on purpose: it is what makes role-in-the-key load-bearing.
_ROLE_SHAPE = (1, 3072)
_ROLE_DTYPE = "fp32"
_ROLE_NBYTES = 1 * 3072 * 4  # 12288


class _FakeSession:
    """In-process runner: keeps resident buffers in a host dict, records ops.

    Mirrors ``test_qualcomm_device_tensor._FakeSession`` -- off-board, answers
    the resident-tensor ops with the minimal shape the context expects, and
    appends every op so a test can assert what crossed the wire.
    """

    is_board = False

    def __init__(self, abi_version: int = RESIDENT_TENSOR_ABI_VERSION) -> None:
        self.ready = {"resident_tensor_abi": abi_version}
        self.ops: list[str] = []
        self.payloads: list[dict] = []
        self._buffers: dict[str, bytearray] = {}
        self._next_id = 0
        self._next_fd = 100
        self.invalidated: str | None = None

    def _invalidate(self, why: str):
        self.invalidated = why
        return dt.DeviceDispatchError("invalidated", 0, why)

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
        if op == "buffer_release":
            self._buffers.pop(payload["allocation_id"], None)
            return {"released": 1}
        if op == "context_reset":
            self._buffers.clear()
            return {"ok": True}
        raise AssertionError(f"fake session got unexpected op {op!r}")

    # -- convenience for the soak assertions --
    def count(self, op: str) -> int:
        return self.ops.count(op)


def _pool():
    """A fresh (context, allocator, pool, session) quad for a test."""
    session = _FakeSession()
    ctx = HexagonDeviceContext(session)
    alloc = HexagonAllocator(ctx)
    pool = HexagonSessionPool(alloc)
    return ctx, alloc, pool, session


class TestReserveIsTheOnlyPhysicalAllocation(unittest.TestCase):
    def test_reserve_before_seal_does_physical_buffer_alloc(self):
        ctx, _, pool, session = _pool()
        pool.reserve(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        # reserve is the ONE place physical allocation happens: exactly one
        # buffer_alloc crossed the wire, sized to the role footprint.
        self.assertEqual(session.ops, ["buffer_alloc"])
        self.assertEqual(session.payloads[-1]["nbytes"], _ROLE_NBYTES)
        # ...and the physical storage is now live in the context registry.
        self.assertEqual(len(ctx.live_allocation_ids()), 1)

    def test_reserve_count_allocates_that_many_slots(self):
        _, _, pool, session = _pool()
        pool.reserve(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=3)
        self.assertEqual(session.count("buffer_alloc"), 3)

    def test_reserve_after_seal_is_refused(self):
        _, _, pool, _ = _pool()
        pool.reserve(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.seal()
        # The pool is fixed at seal: no growing it (which would be a physical
        # alloc) once the measurement window is armed.
        with self.assertRaises(ResidentPoolError):
            pool.reserve(role="final", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)


class TestAcquireRecycleTouchNoWire(unittest.TestCase):
    def test_acquire_sends_no_runner_request(self):
        _, _, pool, session = _pool()
        pool.reserve(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.seal()
        session.ops.clear()
        t = pool.acquire(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)
        # acquire is pure host bookkeeping: nothing crossed the wire.
        self.assertEqual(session.ops, [])
        self.assertEqual(t.shape, _ROLE_SHAPE)
        self.assertEqual(t.dtype, _ROLE_DTYPE)

    def test_recycle_sends_no_runner_request(self):
        _, _, pool, session = _pool()
        pool.reserve(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.seal()
        t = pool.acquire(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)
        session.ops.clear()
        t.release()
        pool.recycle(t.storage)
        # recycle returns to the host free-list ONLY: no buffer_release.
        self.assertEqual(session.ops, [])

    def test_acquire_after_recycle_reuses_the_same_physical_storage(self):
        _, _, pool, session = _pool()
        pool.reserve(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.seal()
        t1 = pool.acquire(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)
        fd1 = t1.storage.fd
        alloc1 = t1.storage.allocation_id
        t1.release()
        pool.recycle(t1.storage)
        t2 = pool.acquire(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)
        # The second acquire handed back the SAME physical slot -- reuse, not a
        # fresh allocation.
        self.assertEqual(t2.storage.fd, fd1)
        self.assertEqual(t2.storage.allocation_id, alloc1)
        self.assertEqual(session.count("buffer_alloc"), 1)


class TestSealedPoolMissFailsLoud(unittest.TestCase):
    def test_acquire_over_capacity_when_sealed_fails_loud(self):
        _, _, pool, session = _pool()
        pool.reserve(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.seal()
        pool.acquire(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)
        session.ops.clear()
        # The one slot is checked out; a second acquire is a pool miss. It MUST
        # fail loud, NOT degrade to a physical allocation on the hot path.
        with self.assertRaises(ResidentPoolError):
            pool.acquire(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)
        self.assertEqual(session.ops, [])

    def test_acquire_unreserved_role_when_sealed_fails_loud(self):
        _, _, pool, session = _pool()
        pool.reserve(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.seal()
        session.ops.clear()
        with self.assertRaises(ResidentPoolError):
            pool.acquire(role="final", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)
        self.assertEqual(session.ops, [])


class TestPoolKeyIsRoleDtypeLayoutCapacityGeneration(unittest.TestCase):
    def test_distinct_roles_never_cross_reuse(self):
        # pre_bias and final are byte-identical (fp32[1,3072]) but MUST NOT share
        # a slot: recycling pre_bias leaves final's free-list untouched.
        _, _, pool, _ = _pool()
        pool.reserve(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.reserve(role="final", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.seal()
        pre = pool.acquire(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)
        fin = pool.acquire(role="final", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)
        self.assertNotEqual(pre.storage.fd, fin.storage.fd)
        pre.release()
        pool.recycle(pre.storage)
        # final is still checked out; a second final acquire is a miss even
        # though a pre_bias slot is free -- roles do not cross.
        with self.assertRaises(ResidentPoolError):
            pool.acquire(role="final", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)
        # ...but pre_bias reuse works.
        pre2 = pool.acquire(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)
        self.assertEqual(pre2.storage.fd, pre.storage.fd)

    def test_dtype_mismatch_is_a_miss(self):
        _, _, pool, _ = _pool()
        pool.reserve(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.seal()
        with self.assertRaises(ResidentPoolError):
            pool.acquire(role="pre_bias", dtype="int8", shape=_ROLE_SHAPE)

    def test_shape_mismatch_is_a_miss(self):
        _, _, pool, _ = _pool()
        pool.reserve(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.seal()
        with self.assertRaises(ResidentPoolError):
            pool.acquire(role="pre_bias", dtype=_ROLE_DTYPE, shape=(1, 4096))

    def test_generation_mismatch_after_reset_invalidates_the_pool(self):
        ctx, _, pool, session = _pool()
        pool.reserve(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.seal()
        # A context reset rebuilds the domain and advances the generation. The
        # reserved slots were minted in the OLD generation; they must not be
        # handed out into the new one -- acquire fails loud.
        ctx.context_reset()
        with self.assertRaises(ResidentPoolError):
            pool.acquire(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)


class TestOwnershipNoGcNoEscape(unittest.TestCase):
    def test_recycle_of_unreleased_tensor_is_refused(self):
        # The handed-out tensor still holds a reference (refcount above the pool
        # baseline): it is live, so it is NOT recyclable. No Python GC reliance.
        _, _, pool, _ = _pool()
        pool.reserve(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.seal()
        t = pool.acquire(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)
        with self.assertRaises(ResidentPoolError):
            pool.recycle(t.storage)

    def test_recycle_with_live_view_is_refused(self):
        # A view escaped: even after the base tensor is released, the view still
        # references the storage. An escaped/live tensor MUST NOT enter the
        # free-list.
        _, _, pool, _ = _pool()
        pool.reserve(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.seal()
        t = pool.acquire(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)
        v = t.view((3072,), byte_offset=0)
        t.release()
        with self.assertRaises(ResidentPoolError):
            pool.recycle(t.storage)
        # Only once the view is also released does the slot become recyclable.
        v.release()
        pool.recycle(t.storage)

    def test_recycle_of_foreign_storage_is_refused(self):
        # A storage the pool never reserved cannot be recycled into it.
        _, alloc, pool, _ = _pool()
        pool.reserve(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.seal()
        foreign = alloc.empty(_ROLE_SHAPE, _ROLE_DTYPE)
        with self.assertRaises(ResidentPoolError):
            pool.recycle(foreign.storage)

    def test_double_recycle_is_refused(self):
        _, _, pool, _ = _pool()
        pool.reserve(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.seal()
        t = pool.acquire(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)
        t.release()
        pool.recycle(t.storage)
        # It is already back on the free-list; recycling it again is a bug.
        with self.assertRaises(ResidentPoolError):
            pool.recycle(t.storage)


class TestCloseReleasesAllPhysicalOnce(unittest.TestCase):
    def test_close_releases_every_reserved_storage_once(self):
        ctx, _, pool, session = _pool()
        pool.reserve(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.reserve(role="final", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.reserve(role="baseline_temp", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE,
                     count=1)
        pool.seal()
        # exercise a chain then recycle everything
        for role in ("pre_bias", "final", "baseline_temp"):
            t = pool.acquire(role=role, dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)
            t.release()
            pool.recycle(t.storage)
        session_release_before = session.count("buffer_release")
        pool.close()
        # Exactly one buffer_release per reserved storage; physical storage and
        # mapping go to zero.
        self.assertEqual(session.count("buffer_release") - session_release_before, 3)
        self.assertEqual(len(ctx.live_allocation_ids()), 0)

    def test_close_with_outstanding_checkout_is_refused(self):
        # Closing while a slot is still checked out would strand a live tensor.
        _, _, pool, _ = _pool()
        pool.reserve(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.seal()
        pool.acquire(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)
        with self.assertRaises(ResidentPoolError):
            pool.close()


class TestTwentyEightChainSoak(unittest.TestCase):
    """The invariant that makes F-A3.10 a perf fix: over a 28-chain soak the
    warm window has ZERO physical alloc/free, ZERO pool miss, constant
    high-water, and nothing live after close."""

    def test_soak_has_no_physical_churn_in_the_warm_window(self):
        ctx, _, pool, session = _pool()
        # Reserve a fixed pool: one slot per role, then seal BEFORE the window.
        for role in ("pre_bias", "final", "baseline_temp"):
            pool.reserve(role=role, dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE, count=1)
        pool.seal()

        reserved_after_seal = len(ctx.live_allocation_ids())
        session.ops.clear()  # arm the measurement window

        for _ in range(28):
            pre = pool.acquire(role="pre_bias", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)
            fin = pool.acquire(role="final", dtype=_ROLE_DTYPE, shape=_ROLE_SHAPE)
            tmp = pool.acquire(role="baseline_temp", dtype=_ROLE_DTYPE,
                               shape=_ROLE_SHAPE)
            for t in (pre, fin, tmp):
                t.release()
            for t in (pre, fin, tmp):
                pool.recycle(t.storage)

        stats = pool.stats()
        # warm window: no physical alloc/free of any kind crossed the wire.
        self.assertEqual(session.count("buffer_alloc"), 0)
        self.assertEqual(session.count("buffer_release"), 0)
        # host-side traffic happened, but no pool miss and high-water is the
        # fixed reserved set (3), never more.
        self.assertEqual(stats["n_acquire"], 28 * 3)
        self.assertEqual(stats["n_recycle"], 28 * 3)
        self.assertEqual(stats["n_miss"], 0)
        self.assertEqual(stats["high_water"], reserved_after_seal)
        self.assertEqual(stats["high_water"], 3)

        # after close: physical storage / mapping go to zero.
        pool.close()
        self.assertEqual(len(ctx.live_allocation_ids()), 0)


if __name__ == "__main__":
    unittest.main()
