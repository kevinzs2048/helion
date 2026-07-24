"""Phase F-A0: Hexagon device-tensor residency -- ABI & lifecycle layer.

Phase E killed operator fusion for the wrong reason to keep chasing: the FastRPC
round trip, not the kernel, owned the wall clock (0.07 tok/s with adb in the hot
path). The way out is not a faster kernel -- it is to stop moving the tensor. A
tensor produced by K1 must stay in device memory and be consumed by K2 by
reference, so the only bytes that cross the wire are the model's genuine input
and its genuine output.

This module is the HOST side of that contract. It owns none of the device
memory itself: allocation, the persistent rpcmem buffer, and the FastRPC mapping
all live on the Android runner (Worker-B's silicon domain, compiled and
validated on the board). What lives here is the lifecycle and the ABI:

* a **mapping generation** that ties every buffer to the domain it was allocated
  in. Rebuild the domain (a reset, a dead session) and the generation advances;
  any tensor carrying the old one fails loud on next use. There is NO
  auto-retransmit and NO CPU fallback -- a stale reference is a bug to surface,
  not a slow path to hide it behind;
* a fixed **per-operand tensor ABI** -- ``{fd, byte_offset, storage_bytes,
  logical_bytes, dtype, rank, shape, strides, mapping_generation}`` -- carrying
  exactly what the device adapter needs to look the buffer up by FD and address
  ``dsp_base + byte_offset`` without ever seeing a host virtual address;
* **Storage / Tensor / Allocator**: storage owns the allocation, views only
  reoffset it (no copy, no allocation), refcount is shared, and a buffer returns
  to the allocator only when its last reference is gone -- which, because the
  queue is synchronous, is necessarily after its last kernel completed.

The ops (``buffer_alloc`` / ``buffer_copy_h2d`` / ``buffer_copy_d2h`` /
``buffer_release`` / ``invoke_resident`` / ``context_reset``) layer ADDITIVELY on
the v4 resident-session transport: they are new JSON ops on the same stdin/stdout
channel, so no session-protocol bump is needed, and a runner that does not
advertise resident-tensor support is refused up front rather than sent an op it
would abort on.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass

from . import abi
from .hexagon_runner import MAX_INLINE_BYTES
from .hexagon_runner import MAX_REPLY_BYTES
from ..hexagon_device import DeviceDispatchError

# The resident-tensor ops are versioned separately from the session control
# protocol: they change for their own reasons, and a runner advertises the
# version it implements in its READY line. An exact match is required -- there is
# no negotiated downgrade, for the same reason the session protocol has none.
RESIDENT_TENSOR_ABI_VERSION = 2

# Executor provenance. A resident success must declare WHICH executor produced
# it, and the two executors are not interchangeable:
#
#   * ABI_PATH_BOARD ("fd_offset_dsp_map") is DSP-sourced -- the runner only
#     transcribes it after the far side actually mapped every fd and resolved
#     dsp_base+byte_offset. A real board session (is_board=True) accepts ONLY
#     this marker; a missing/other marker means the runner did not travel the
#     FD+offset entrypoint and the result is not a residency claim we record.
#   * ABI_PATH_MODEL ("in_process_model") is the off-board numeric model
#     (is_board=False): it computes on host bytearrays addressed by
#     fd+byte_offset for correctness coverage, but there is no DSP, so it may
#     NEVER present the board marker. An off-board reply that carries the board
#     marker is provenance forgery and invalidates the session.
#
# Same descriptor structure travels both paths; provenance is what keeps them
# from being confused for one another.
ABI_PATH_BOARD = "fd_offset_dsp_map"
ABI_PATH_MODEL = "in_process_model"
EXECUTOR_KIND_BOARD = "dsp_board"
EXECUTOR_KIND_MODEL = "off_board_model"

OP_BUFFER_ALLOC = "buffer_alloc"
OP_BUFFER_COPY_H2D = "buffer_copy_h2d"
OP_BUFFER_COPY_D2H = "buffer_copy_d2h"
OP_BUFFER_RELEASE = "buffer_release"
OP_INVOKE_RESIDENT = "invoke_resident"
OP_CONTEXT_RESET = "context_reset"


# --- fail-loud conditions ----------------------------------------------------
# All three are DeviceDispatchError subclasses, so a caller that already handles
# device-dispatch failure catches them, but each names a DISTINCT bug the
# residency layer must never paper over with a retransmit or a CPU copy.


class StaleDeviceTensorError(DeviceDispatchError):
    """A tensor was used after the domain it was allocated in was rebuilt.

    Its ``mapping_generation`` predates the context's. The buffer it named is
    gone with the old domain; there is deliberately no auto-retransmit, because
    a silent re-upload would turn a lifecycle bug (a tensor outliving a reset,
    or surviving a session death) into a slow, correct-looking pass instead of
    the loud failure that points at the bug.
    """

    def __init__(self, detail: str) -> None:
        super().__init__("stale-tensor", 0, detail)


class ReleasedBufferError(DeviceDispatchError):
    """A tensor addressed storage that was already released (use-after-free).

    Distinct from staleness: the generation still matches, but the last
    reference to this allocation is gone and the allocator has handed it back.
    """

    def __init__(self, detail: str) -> None:
        super().__init__("released-buffer", 0, detail)


class DeviceTensorABIError(DeviceDispatchError):
    """A tensor descriptor is internally inconsistent or out of bounds.

    A span past the end of storage, a rank that disagrees with shape/strides, a
    sub-byte dtype the residency layer does not address, or an unsupported
    layout. All are caught HERE, before any operand reaches the device, because
    on the device the same mistake is an out-of-bounds DSP access.
    """

    def __init__(self, detail: str) -> None:
        super().__init__("tensor-abi", 0, detail)


class DeviceKernelError(DeviceDispatchError):
    """A kernel RAN on the device and reported a non-zero status (1..999).

    Distinct from :class:`DeviceTensorABIError`: the marshaling succeeded and the
    kernel executed -- it is the kernel's own outcome that failed (e.g. a VTCM
    acquire). The session is still usable, so this does NOT invalidate it, but it
    is never swallowed: a residency chain that silently continued past a failed
    kernel would carry forward whatever garbage the output buffer held.
    """

    def __init__(self, rc: int, detail: str) -> None:
        super().__init__("kernel-status", rc, detail)


class ResidentPoolError(DeviceDispatchError):
    """A host-side session-pool contract was violated.

    Distinct from the storage-level errors above: nothing on the device is
    wrong: the misuse is in the HOST pool that recycles resident storage across
    a residency chain. Every one of these names a bug the pool must never paper
    over by degrading to a fresh physical allocation on the hot path:

    * ``reserve`` after ``seal`` (the pool is fixed once the window is armed);
    * an ``acquire`` that misses -- no free slot for that role, an unreserved
      role, a dtype/layout the role never reserved, or a stale generation;
    * a ``recycle`` of storage that is still live (its tensor or a view of it
      holds a reference), was never reserved by this pool, or is already free;
    * a ``close`` while a slot is still checked out.

    A pool miss is a sizing bug to surface before the perf trial, not a slow
    path to hide behind a runtime ``buffer_alloc``.
    """

    def __init__(self, detail: str) -> None:
        super().__init__("resident-pool", 0, detail)


def dtype_nbytes(dtype: str) -> int:
    """Bytes one element of ``dtype`` occupies, or fail loud.

    The residency tensor layer addresses whole bytes: an allocation is a byte
    span and a view is a byte offset into it. A sub-byte dtype (int4) is a
    packed-weight-blob concern handled by the pack format, not something this
    layer can offset into, so it is refused rather than silently rounded.
    """
    if dtype not in abi.DTYPE_BITS:
        raise DeviceTensorABIError(
            f"unknown ABI dtype {dtype!r} (known: {sorted(abi.DTYPE_BITS)})")
    bits = abi.DTYPE_BITS[dtype]
    if bits % 8:
        raise DeviceTensorABIError(
            f"dtype {dtype!r} is sub-byte ({bits} bits); the residency tensor "
            "layer addresses whole bytes only")
    return bits // 8


# --- the fixed per-operand tensor ABI ----------------------------------------


@dataclass(frozen=True)
class DeviceTensorDesc:
    """What one resident tensor operand looks like on the wire.

    This is the whole contract between host and device adapter for a resident
    operand, and it is deliberately flat: no host pointer, no Python object, just
    the numbers the device needs to find the bytes and prove the access is in
    bounds.

    * ``fd`` -- the Android-local file descriptor the runner returned for the
      backing allocation. On the device this is looked up in the FastRPC mapping
      table to get ``dsp_base``; the operand is then addressed at
      ``dsp_base + byte_offset``. The host treats the fd as OPAQUE provenance --
      it never dereferences it and never confuses it with a host virtual
      address, which lives in a different address space entirely.
    * ``byte_offset`` / ``storage_bytes`` -- a view lives at an offset inside the
      allocation; ``storage_bytes`` is the whole allocation, and the operand's
      logical span (``byte_offset + logical_bytes``) must fit inside it.
    * ``logical_bytes`` -- what the kernel actually reads/writes for this
      operand. Kept explicit rather than derived so the device checks the number
      the host meant, not one recomputed on the far side from shape and possibly
      disagreeing.
    * ``dtype`` / ``rank`` / ``shape`` / ``strides`` -- the logical tensor.
      Strides are in ELEMENTS (PyTorch's convention), so the device converts
      with the dtype's element size; ``rank`` is redundant with ``len(shape)``
      and carried anyway so a truncated descriptor is caught, not guessed.
    * ``mapping_generation`` -- the generation of the domain this fd was minted
      in. The device rejects an operand whose generation is not the live one,
      which is what makes a stale reference fail loud instead of reading a
      buffer that a rebuilt domain no longer maps.
    """

    fd: int
    byte_offset: int
    storage_bytes: int
    logical_bytes: int
    dtype: str
    rank: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    mapping_generation: int

    def __post_init__(self) -> None:
        # A descriptor that is internally inconsistent is caught here, at
        # construction, so it can never be marshaled: on the device each of
        # these is an out-of-bounds access or a misread field.
        if self.rank != len(self.shape) or self.rank != len(self.strides):
            raise DeviceTensorABIError(
                f"rank {self.rank} disagrees with shape {self.shape} / strides "
                f"{self.strides}")
        if self.byte_offset < 0 or self.logical_bytes < 0 or self.storage_bytes < 0:
            raise DeviceTensorABIError(
                f"negative byte field(s): offset={self.byte_offset} "
                f"logical={self.logical_bytes} storage={self.storage_bytes}")
        end = self.byte_offset + self.logical_bytes
        if end > self.storage_bytes:
            raise DeviceTensorABIError(
                f"operand span [{self.byte_offset}, {end}) exceeds storage "
                f"{self.storage_bytes} bytes")
        # element size must divide the byte fields, or the shape does not
        # describe these bytes.
        esize = dtype_nbytes(self.dtype)
        if self.byte_offset % esize or self.logical_bytes % esize:
            raise DeviceTensorABIError(
                f"byte fields not aligned to {self.dtype} element size {esize}: "
                f"offset={self.byte_offset} logical={self.logical_bytes}")

    def to_wire(self) -> dict[str, object]:
        """The flat JSON the resident buffer protocol carries for one operand."""
        return {
            "fd": self.fd,
            "byte_offset": self.byte_offset,
            "storage_bytes": self.storage_bytes,
            "logical_bytes": self.logical_bytes,
            "dtype": self.dtype,
            "rank": self.rank,
            "shape": list(self.shape),
            "strides": list(self.strides),
            "mapping_generation": self.mapping_generation,
        }


# --- context: one domain, one queue, one buffer registry ---------------------


class HexagonDeviceContext:
    """Owns one FastRPC domain's worth of resident device memory.

    The context wraps a live ``ResidentSession`` -- it does NOT open its own
    transport, because the domain, the runner process and the resident weight
    cache already live in the session and a second path to the device would be a
    second lifecycle to keep consistent. What the context adds on top is the
    resident-tensor half of the protocol: buffers that persist across invokes and
    are passed to kernels by reference.

    Three invariants hold it together:

    * **One synchronous queue.** Every op is a single request/response on the
      session's stdin/stdout, and the next op is not sent until the last reply is
      in. There is no async completion to track, so "the buffer is free to reuse"
      and "the last kernel that read it has returned" are the same instant.
    * **One buffer registry.** Every live allocation is known here by its
      allocation id; the fd the device returned is recorded but never
      dereferenced on the host.
    * **One mapping generation.** It advances on every reset and on any observed
      session death. Every allocation is stamped with the generation live at its
      birth, and any operand carrying an older one is refused -- see
      :class:`StaleDeviceTensorError`.
    """

    def __init__(self, session, request_timeout: float = 60.0) -> None:
        self._session = session
        self._request_timeout = request_timeout
        # Generation starts at 1, not 0: a freshly default-constructed descriptor
        # (generation 0) can then never accidentally validate against a live
        # context, so a forgotten stamp fails loud instead of passing.
        self._mapping_generation = 1
        self._storages: dict[str, HexagonStorage] = {}
        self._support_checked = False

    @property
    def mapping_generation(self) -> int:
        return self._mapping_generation

    @property
    def session(self):
        return self._session

    @property
    def is_board(self) -> bool:
        """Whether this context drives a real DSP over FastRPC.

        Authoritative property of the SESSION object, not a fact read off a
        reply: the real ``ResidentSession`` sets ``is_board = True`` because it
        owns an adb/FastRPC transport; an in-process model has no transport and
        does not set it. Provenance therefore cannot be spoofed by the reply --
        an off-board model cannot make itself the board by returning the board
        marker, because the marker is only trusted on a session that IS the
        board. A session that does not declare the attribute is off-board by
        default; nothing becomes the board by omission.
        """
        return bool(getattr(self._session, "is_board", False))

    def live_allocation_ids(self) -> tuple[str, ...]:
        """Allocation ids the registry currently holds (test/introspection)."""
        return tuple(self._storages)

    # -- transport plumbing ---------------------------------------------------
    def _assert_resident_tensor_support(self) -> None:
        """Refuse up front if the runner does not speak the resident-tensor ops.

        The ops layer additively on the v4 session protocol, so a runner that
        predates them answers the session handshake fine and would only fail on
        the first ``buffer_alloc`` -- as an opaque protocol abort, after the
        session was opened and weights were perhaps already put. The runner
        advertises the version it implements in its READY line; an exact match
        is required, mirroring the session protocol's no-downgrade rule. Checked
        once and cached: the READY line does not change under a live session.
        """
        if self._support_checked:
            return
        got = self._session.ready.get("resident_tensor_abi")
        if got != RESIDENT_TENSOR_ABI_VERSION:
            raise DeviceDispatchError(
                "resident-tensor", 0,
                f"runner resident-tensor ABI {got!r} != host "
                f"{RESIDENT_TENSOR_ABI_VERSION}; this runner does not support "
                "device-resident tensors (rebuild it) -- there is no host "
                "fallback that keeps a tensor resident")
        self._support_checked = True

    def _request(self, payload: dict[str, object]) -> dict[str, object]:
        """One synchronous op on the session's channel.

        Delegates to the session's ``_request``, which stamps session_id +
        request_id and invalidates the session on any transport corruption. A
        dead session is a new generation of nothing: the caller's tensors were
        minted in a domain that no longer exists, so they must fail loud on next
        use, which advancing the generation is exactly what guarantees.
        """
        return self._session._request(payload, self._request_timeout)

    # -- resident buffer protocol --------------------------------------------
    def buffer_alloc(self, nbytes: int) -> "HexagonStorage":
        """Allocate ``nbytes`` of resident device memory; register and return it.

        The device persistently holds the rpcmem buffer and its Android-local fd
        (the gap runner.cpp comment 437-451 names: today FastRPC re-establishes
        the mapping every call because nothing retains it). The host records the
        fd as opaque provenance and the allocation id the device assigned, and
        stamps the storage with the live generation.
        """
        self._assert_resident_tensor_support()
        if nbytes <= 0:
            raise DeviceTensorABIError(f"buffer_alloc needs nbytes > 0, got {nbytes}")
        resp = self._request({"op": OP_BUFFER_ALLOC, "nbytes": int(nbytes)})
        alloc_id = resp.get("allocation_id")
        fd = resp.get("fd")
        if not isinstance(alloc_id, str) or not alloc_id:
            raise self._session._invalidate(
                f"buffer_alloc returned no allocation_id: {resp}")
        if not isinstance(fd, int):
            raise self._session._invalidate(
                f"buffer_alloc returned no integer fd: {resp}")
        if int(resp.get("nbytes", -1)) != int(nbytes):
            raise self._session._invalidate(
                f"buffer_alloc allocated {resp.get('nbytes')} bytes, asked "
                f"{nbytes}")
        storage = HexagonStorage(
            ctx=self, allocation_id=alloc_id, fd=fd, nbytes=int(nbytes),
            generation=self._mapping_generation)
        self._storages[alloc_id] = storage
        return storage

    def buffer_copy_h2d(self, storage: "HexagonStorage", data: bytes,
                        byte_offset: int = 0) -> None:
        """Copy host bytes INTO resident storage. The one explicit way in.

        Explicit and directional on purpose: nothing in kernel dispatch copies
        host bytes to the device implicitly, so the only bytes on the wire in
        the hot path are the ones a caller deliberately staged. The copy travels
        inline (base64) on the session channel, bounded like every other inline
        payload.
        """
        self._assert_resident_tensor_support()
        self._check_live(storage, "buffer_copy_h2d")
        if byte_offset < 0 or byte_offset + len(data) > storage.nbytes:
            raise DeviceTensorABIError(
                f"h2d span [{byte_offset}, {byte_offset + len(data)}) exceeds "
                f"storage {storage.nbytes} bytes")
        if len(data) > MAX_INLINE_BYTES:
            raise DeviceDispatchError(
                "args", 0,
                f"h2d payload is {len(data)} bytes, over the inline limit "
                f"{MAX_INLINE_BYTES}")
        resp = self._request({
            "op": OP_BUFFER_COPY_H2D,
            "allocation_id": storage.allocation_id,
            "byte_offset": int(byte_offset),
            "nbytes": len(data),
            "data_b64": base64.b64encode(data).decode("ascii"),
        })
        if int(resp.get("copied", -1)) != len(data):
            raise self._session._invalidate(
                f"h2d copied {resp.get('copied')} bytes, sent {len(data)}")

    def buffer_copy_d2h(self, storage: "HexagonStorage", nbytes: int,
                        byte_offset: int = 0) -> bytes:
        """Copy ``nbytes`` OUT of resident storage to the host. The one way out.

        The mirror of h2d, and the only egress. A device-resident chain of
        kernels reads its inputs and writes its outputs entirely on the device;
        exactly one d2h at the end of the chain brings the genuine result home.
        """
        self._assert_resident_tensor_support()
        self._check_live(storage, "buffer_copy_d2h")
        if byte_offset < 0 or byte_offset + nbytes > storage.nbytes:
            raise DeviceTensorABIError(
                f"d2h span [{byte_offset}, {byte_offset + nbytes}) exceeds "
                f"storage {storage.nbytes} bytes")
        enc = (nbytes + 2) // 3 * 4 + 1024
        if enc > MAX_REPLY_BYTES:
            raise DeviceDispatchError(
                "args", 0,
                f"d2h would encode to {enc} bytes, over the reply limit "
                f"{MAX_REPLY_BYTES}")
        resp = self._request({
            "op": OP_BUFFER_COPY_D2H,
            "allocation_id": storage.allocation_id,
            "byte_offset": int(byte_offset),
            "nbytes": int(nbytes),
        })
        b64 = resp.get("data_b64")
        if not isinstance(b64, str):
            raise self._session._invalidate("d2h reply carried no data_b64")
        out = base64.b64decode(b64, validate=True)
        if len(out) != nbytes:
            raise self._session._invalidate(
                f"d2h decoded {len(out)} bytes, asked {nbytes}")
        return out

    def buffer_release(self, storage: "HexagonStorage") -> None:
        """Release resident storage back to the device allocator.

        Called by :class:`HexagonStorage` when its last reference is gone -- and
        because the queue is synchronous, the last reference is necessarily gone
        only after the last kernel that used it has already returned. Idempotent
        on the host registry (a double release is a no-op locally); the device
        frees the rpcmem buffer and the fd.
        """
        self._assert_resident_tensor_support()
        # A release on a stale/dead-generation storage: the buffer is already
        # gone with its domain, so there is nothing to free on the device and
        # nothing to keep in the registry. Drop it locally, do NOT reach the
        # transport -- the fd it names would resolve to a different buffer now.
        if storage.generation != self._mapping_generation:
            self._storages.pop(storage.allocation_id, None)
            return
        resp = self._request({
            "op": OP_BUFFER_RELEASE,
            "allocation_id": storage.allocation_id,
        })
        if int(resp.get("released", -1)) != 1:
            raise self._session._invalidate(
                f"buffer_release for {storage.allocation_id} not confirmed: {resp}")
        self._storages.pop(storage.allocation_id, None)

    # -- generation / liveness ------------------------------------------------
    def _check_live(self, storage: "HexagonStorage", what: str) -> None:
        """Fail loud unless ``storage`` belongs to the live domain and registry."""
        if storage.generation != self._mapping_generation:
            raise StaleDeviceTensorError(
                f"{what}: {storage.allocation_id} carries generation "
                f"{storage.generation}, context is at {self._mapping_generation} "
                "(the domain was rebuilt; there is no auto-retransmit)")
        if self._storages.get(storage.allocation_id) is not storage:
            raise ReleasedBufferError(
                f"{what}: {storage.allocation_id} is not in the live registry "
                "(released, or never allocated by this context)")

    def check_desc_live(self, desc: DeviceTensorDesc, what: str) -> None:
        """Fail loud unless an operand descriptor names the live generation.

        The wire-facing counterpart of ``_check_live``: an ``invoke_resident``
        marshals descriptors, and a descriptor built before a reset carries the
        old generation. Refuse it before it reaches the device, where the fd
        would resolve to whatever the rebuilt domain now maps.
        """
        if desc.mapping_generation != self._mapping_generation:
            raise StaleDeviceTensorError(
                f"{what}: operand fd={desc.fd} carries generation "
                f"{desc.mapping_generation}, context is at "
                f"{self._mapping_generation} (stale; no auto-retransmit)")

    def invoke_resident(self, kernel_id: str, inputs: list[DeviceTensorDesc],
                        output: DeviceTensorDesc, mode: int = 0, M: int = 0,
                        N: int = 0, K: int = 0, eps: float = 0.0,
                        ) -> dict[str, object]:
        """Run one kernel entirely on resident operands -- no bytes on the wire.

        Every input and the output is a :class:`DeviceTensorDesc` naming a
        resident allocation by fd. Nothing is pushed or pulled: the device looks
        each fd up in its mapping table, addresses ``dsp_base + byte_offset``,
        runs the kernel, and writes into the resident output. This is the whole
        point of the phase -- K1's output stays put and becomes K2's input by
        reference.
        """
        self._assert_resident_tensor_support()
        # The DSP dispatcher selects the kernel by ``mode``; the kernel-id string
        # never crosses the wire. A resident invoke MUST therefore carry a valid
        # mode selector, chosen explicitly by the caller. The reserved "unset" 0
        # (the old default) and any value the DSP dispatcher does not honor are
        # rejected HERE, before the RPC -- there is no silent inference to a
        # success value and no CPU fallback. On the board an unset/unknown mode
        # returns HEX_ERR_BAD_MODE; catching it host-side turns that late board
        # reject into an immediate, local, fail-loud contract error.
        if mode not in abi.RESIDENT_VALID_MODES:
            raise DeviceTensorABIError(
                f"invoke_resident[{kernel_id}] mode={mode!r} is not a valid "
                f"resident selector (valid: {sorted(abi.RESIDENT_VALID_MODES)}; "
                "0 is the reserved unset value); the dispatcher must pass an "
                "explicit mode -- refused before the wire, no kernel ran")
        # If the kernel-id is one the ABI binds, the mode MUST be its bound
        # selector: a valid-but-wrong mode (e.g. K1's id with K2's selector) would
        # run the wrong kernel on the DSP and is refused here. An id the ABI does
        # not bind (a future/opaque kernel) is not second-guessed -- only the
        # valid-selector gate above applies to it.
        bound = abi.RESIDENT_KERNEL_MODES.get(kernel_id)
        if bound is not None and mode != bound:
            raise DeviceTensorABIError(
                f"invoke_resident[{kernel_id}] mode={mode!r} disagrees with the "
                f"ABI binding for that kernel-id (expected {bound}); the pairing "
                "is inconsistent -- refused before the wire, no kernel ran")
        for d in (*inputs, output):
            self.check_desc_live(d, f"invoke_resident[{kernel_id}]")
        resp = self._request({
            "op": OP_INVOKE_RESIDENT,
            "kernel_id": kernel_id,
            "mode": mode, "M": M, "N": N, "K": K, "eps": float(eps),
            "inputs": [d.to_wire() for d in inputs],
            "output": output.to_wire(),
        })
        # rc bands are the whole "did my kernel run?" contract. Only rc == 0 is
        # success; every other outcome fails loud in its own band, and none of
        # them retries, retransmits, or falls back to the CPU.
        raw = resp.get("rpc_rc")
        # A reply whose rc is absent or not an integer is protocol corruption,
        # not a kernel outcome -- a dead protocol has no rc to trust, so the
        # session is invalidated rather than the number guessed.
        if not isinstance(raw, int) or isinstance(raw, bool):
            raise self._session._invalidate(
                f"invoke_resident[{kernel_id}] reply has no integer rpc_rc: "
                f"{resp!r}")
        band = abi.rc_band(raw)
        if band == "ok":
            # A success must declare which executor produced it, and the two are
            # not interchangeable. The discriminator is is_board (an authoritative
            # property of the session, NOT a field of this reply), so an off-board
            # model can never impersonate the board by what it returns.
            abi_path = resp.get("abi_path")
            if self.is_board:
                # Real DSP: a success must have travelled the FD+offset DSP-map
                # path. The runner only transcribes ABI_PATH_BOARD after the far
                # side actually mapped every fd and resolved dsp_base+byte_offset;
                # a missing/other marker means the runner fell back (legacy
                # pointer entry, or omitted the marker) -- a protocol regression,
                # not a residency result we record.
                if abi_path != ABI_PATH_BOARD:
                    raise self._session._invalidate(
                        f"invoke_resident[{kernel_id}] returned rc=0 but abi_path="
                        f"{abi_path!r}, not {ABI_PATH_BOARD!r}; the runner did not "
                        "use the resident FD+offset entrypoint")
                # The abi_path string alone is no longer the whole proof: the
                # runner derives it from the DSP-authored evidence record's magic
                # tag, and the host RE-checks that record here. It must be present,
                # carry the DSP magic (a runner-fabricated success has none), echo
                # the resident ABI version, and report both fds mapped. This is
                # what makes "the DSP resolved these operands" a fact the DSP
                # authored, not one the runner asserted.
                self._verify_board_evidence(kernel_id, resp, mode)
                return resp
            # Off-board numeric model: it addresses resident bytes by
            # fd+byte_offset for correctness coverage, but there is no DSP, so it
            # must NOT claim the board's DSP-sourced marker. Claiming it is
            # provenance forgery -- fail loud rather than let a host-side model
            # be recorded as a board residency result.
            if abi_path == ABI_PATH_BOARD:
                raise self._session._invalidate(
                    f"invoke_resident[{kernel_id}] came from an off-board session "
                    f"but presented board marker {ABI_PATH_BOARD!r}; an in-process "
                    "model may not claim the DSP FD+offset path")
            return resp
        if band == "kernel_status":
            # the kernel ran and reported failure; the session survives.
            raise DeviceKernelError(
                raw,
                f"invoke_resident[{kernel_id}] kernel returned status {raw} "
                "(the kernel ran and failed; session stays open)")
        if band == "abi_error":
            raise DeviceTensorABIError(
                f"invoke_resident[{kernel_id}] rejected rc={raw} "
                f"({abi.ERROR_NAMES.get(raw, 'unknown')})")
        # unknown band (negative, or above every defined band): the reply cannot
        # be filed, so the protocol itself is corrupt -- invalidate the session.
        raise self._session._invalidate(
            f"invoke_resident[{kernel_id}] rpc_rc={raw} is outside every "
            "defined band (0 ok / 1..999 kernel / 1000..1999 abi); the reply "
            "is corrupt")

    def _verify_board_evidence(self, kernel_id: str,
                               resp: dict[str, object],
                               expected_mode: int) -> dict[str, object]:
        """Re-check the DSP-authored residency evidence carried in a board reply.

        The runner transcribes a fixed record the DSP packed AFTER it mapped
        every fd and resolved every operand; the host does not take the runner's
        ``abi_path`` string on trust but re-validates the record the string was
        derived from. Four things must hold or the session is invalidated (the
        DSP did not actually author this, so it is not a residency result):

        * the record is present and a dict;
        * its ``magic`` equals :data:`abi.RESIDENT_EVIDENCE_ABI_TAG` -- a reply
          that never rode the DSP packer carries a zero tag;
        * its ``abi_version`` echoes the resident entry ABI the host speaks;
        * ``mapping_status`` is ``HEX_OK`` -- both fds mapped on the DSP;
        * ``mode`` equals the selector the host bound this kernel-id to -- the
          DSP stamps the mode it actually dispatched on, so this proves the far
          side ran the kernel the host asked for, not a different one (or mode 0).

        Returns the parsed evidence dict (its operands are what
        :meth:`resident_operand_identity` pairs K1.out against K2.in on).
        """
        evi = resp.get("evidence")
        if not isinstance(evi, dict):
            raise self._session._invalidate(
                f"invoke_resident[{kernel_id}] board reply carries no evidence "
                f"record: {resp!r}")
        magic = evi.get("magic")
        if magic != abi.RESIDENT_EVIDENCE_ABI_TAG:
            raise self._session._invalidate(
                f"invoke_resident[{kernel_id}] evidence magic {magic!r} != "
                f"{abi.RESIDENT_EVIDENCE_ABI_TAG!r}; the record was not authored "
                "by the DSP evidence packer (a runner cannot forge it)")
        if evi.get("abi_version") != abi.RESIDENT_ENTRY_ABI_VERSION:
            raise self._session._invalidate(
                f"invoke_resident[{kernel_id}] evidence abi_version "
                f"{evi.get('abi_version')!r} != host "
                f"{abi.RESIDENT_ENTRY_ABI_VERSION}")
        if evi.get("mapping_status") != abi.HEX_OK:
            raise self._session._invalidate(
                f"invoke_resident[{kernel_id}] evidence mapping_status "
                f"{evi.get('mapping_status')!r} != HEX_OK; the DSP did not map "
                "every fd")
        # The DSP stamps the mode it dispatched on into the evidence. It must
        # equal the selector the host bound this kernel-id to: a mismatch means
        # the far side ran a different kernel than the host asked for (or a
        # stale/forged record), so it is not the residency result we requested.
        if evi.get("mode") != expected_mode:
            raise self._session._invalidate(
                f"invoke_resident[{kernel_id}] evidence mode {evi.get('mode')!r} "
                f"!= expected {expected_mode} bound to this kernel-id; the DSP "
                "dispatched a different kernel than the host requested")
        return evi

    @staticmethod
    def resident_operand_identity(operand: dict[str, object]
                                  ) -> tuple[int, int, int, int]:
        """Identity two DSP evidence operands must share to be a producer/
        consumer pair: ``(fd, generation, byte_offset, span)``.

        ``dsp_addr`` is deliberately excluded -- FastRPC remaps the buffer every
        invoke, so the address is liveness, not identity. When K1's output
        evidence operand and K2's input evidence operand carry the SAME tuple,
        that is the DSP's own proof K2 consumed exactly the resident buffer K1
        produced, by reference -- not a claim the host made about them.
        """
        return (
            int(operand["fd"]),
            int(operand["generation"]),
            int(operand["byte_offset"]),
            int(operand["span"]),
        )

    def context_reset(self) -> None:
        """Drop every resident buffer and rebuild the domain; bump generation.

        After a reset every previously issued tensor is stale by construction:
        the generation moved, so any operand still carrying the old one fails
        loud on next use rather than reading a buffer the rebuilt domain no
        longer maps. This is the deliberate seam where "the world changed under
        you" becomes visible, instead of a retransmit hiding it.
        """
        self._assert_resident_tensor_support()
        # advance FIRST: even if the device-side reset reply is lost and the
        # session dies, every outstanding tensor is already stale locally.
        self._mapping_generation += 1
        self._storages.clear()
        self._request({"op": OP_CONTEXT_RESET,
                       "mapping_generation": self._mapping_generation})


# --- storage / tensor / allocator --------------------------------------------


class HexagonStorage:
    """Owns ONE resident allocation; the only object that frees device memory.

    A tensor and every view of it share a Storage; the Storage owns the bytes.
    Views never allocate and never free -- they reoffset. What decides when the
    device buffer goes back to the allocator is the reference count here: the
    last tensor referencing this Storage, on release, brings it to zero and the
    Storage releases the device buffer. Because the context's queue is
    synchronous, reaching zero references is necessarily after the last kernel
    that touched the buffer has already returned, so there is no completion to
    wait on -- the refcount IS the completion signal.
    """

    def __init__(self, ctx: HexagonDeviceContext, allocation_id: str, fd: int,
                 nbytes: int, generation: int) -> None:
        self._ctx = ctx
        self.allocation_id = allocation_id
        self.fd = fd
        self.nbytes = nbytes
        self.generation = generation
        self._refs = 0
        self._released = False

    def incref(self) -> None:
        if self._released:
            raise ReleasedBufferError(
                f"incref on released storage {self.allocation_id}")
        self._refs += 1

    def decref(self) -> None:
        if self._released:
            raise ReleasedBufferError(
                f"decref on released storage {self.allocation_id}")
        if self._refs <= 0:
            raise ReleasedBufferError(
                f"decref underflow on storage {self.allocation_id} "
                f"(refs={self._refs})")
        self._refs -= 1
        if self._refs == 0:
            self._released = True
            self._ctx.buffer_release(self)

    @property
    def refcount(self) -> int:
        return self._refs

    @property
    def released(self) -> bool:
        return self._released


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Row-major element strides for ``shape`` (PyTorch's default layout)."""
    strides: list[int] = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= shape[i]
    return tuple(strides)


class HexagonTensor:
    """A resident tensor: a view (offset + shape + strides) onto a Storage.

    Creation does not allocate -- the Storage does. A tensor holds ONE reference
    to its Storage for its lifetime, incref'd at construction and decref'd on
    ``release``. A view of a tensor is another HexagonTensor sharing the same
    Storage (one more reference), differing only in byte offset / shape /
    strides. No copy, ever.

    The layouts this layer addresses are deliberately narrow, and anything
    outside them fails loud rather than being materialized through the host:

    * a **contiguous** tensor at any byte offset into its Storage; and
    * a contiguous **view at a nonzero offset** -- the K2-consumes-a-slice-of-K1
      case Phase F targets.

    A non-contiguous layout (a transpose, a strided slice) is refused: making it
    work would mean a gather the resident kernel does not do, and the only way
    to honor it on this backend would be a host round-trip -- which is the exact
    thing residency exists to remove.
    """

    def __init__(self, storage: HexagonStorage, dtype: str,
                 shape: tuple[int, ...], strides: tuple[int, ...] | None = None,
                 byte_offset: int = 0) -> None:
        self._storage = storage
        self.dtype = dtype
        self.shape = tuple(shape)
        self.byte_offset = byte_offset
        self._released = False
        esize = dtype_nbytes(dtype)
        expected = _contiguous_strides(self.shape)
        self.strides = tuple(strides) if strides is not None else expected
        if self.strides != expected:
            raise DeviceTensorABIError(
                f"non-contiguous layout not supported: strides {self.strides} != "
                f"contiguous {expected} for shape {self.shape} (a host "
                "materialization is exactly what residency removes)")
        numel = 1
        for d in self.shape:
            if d < 0:
                raise DeviceTensorABIError(f"negative dim in shape {self.shape}")
            numel *= d
        self.logical_bytes = numel * esize
        end = self.byte_offset + self.logical_bytes
        if self.byte_offset < 0 or end > storage.nbytes:
            raise DeviceTensorABIError(
                f"view span [{self.byte_offset}, {end}) exceeds storage "
                f"{storage.nbytes} bytes")
        storage.incref()

    @property
    def storage(self) -> HexagonStorage:
        return self._storage

    def view(self, shape: tuple[int, ...], byte_offset: int = 0,
             strides: tuple[int, ...] | None = None) -> "HexagonTensor":
        """A new tensor sharing this Storage at ``byte_offset`` -- no allocation.

        The offset is absolute within the Storage (not relative to this view),
        because the Storage is the thing every view agrees on. Bounds and layout
        are enforced by the constructor.
        """
        if self._released:
            raise ReleasedBufferError("view of a released tensor")
        return HexagonTensor(self._storage, self.dtype, shape, strides, byte_offset)

    def desc(self) -> DeviceTensorDesc:
        """The wire descriptor for this tensor as a kernel operand."""
        if self._released:
            raise ReleasedBufferError("desc of a released tensor")
        return DeviceTensorDesc(
            fd=self._storage.fd,
            byte_offset=self.byte_offset,
            storage_bytes=self._storage.nbytes,
            logical_bytes=self.logical_bytes,
            dtype=self.dtype,
            rank=len(self.shape),
            shape=self.shape,
            strides=self.strides,
            mapping_generation=self._storage.generation,
        )

    def release(self) -> None:
        """Drop this tensor's reference to its Storage. Idempotent locally.

        Releasing the last tensor (or view) that holds the Storage frees the
        device buffer; releasing one of several just drops the count.
        """
        if self._released:
            return
        self._released = True
        self._storage.decref()

    @property
    def released(self) -> bool:
        return self._released


class HexagonAllocator:
    """The entry point that turns a shape+dtype into a resident tensor.

    Thin on purpose: it owns nothing itself, it just drives one
    :class:`HexagonDeviceContext`. ``empty`` sizes the byte span from shape and
    dtype, allocates a Storage through the context, and wraps it in one
    contiguous :class:`HexagonTensor` at offset 0 -- that first tensor is the
    Storage's sole initial reference. Everything past that is views (no
    allocation) and explicit copies (the only bytes on the wire).

    The copy helpers are deliberately the ONLY way host bytes and device bytes
    change places. Nothing in tensor construction, viewing, or kernel dispatch
    moves data implicitly; a caller that wants a device tensor to hold host data
    calls ``copy_from_host``, and a caller that wants the result calls
    ``copy_to_host``. That is what keeps the wire empty except where a human put
    something on it.
    """

    def __init__(self, ctx: HexagonDeviceContext) -> None:
        self._ctx = ctx

    @property
    def context(self) -> HexagonDeviceContext:
        return self._ctx

    def empty(self, shape: tuple[int, ...], dtype: str) -> HexagonTensor:
        """Allocate uninitialized resident storage and return a tensor over it.

        Sizes the allocation from ``shape`` and ``dtype`` (contiguous), so the
        Storage is exactly big enough for this tensor plus any nonzero-offset
        view a consumer later takes within it.
        """
        esize = dtype_nbytes(dtype)
        numel = 1
        for d in shape:
            if d < 0:
                raise DeviceTensorABIError(f"negative dim in shape {tuple(shape)}")
            numel *= d
        nbytes = numel * esize
        if nbytes == 0:
            raise DeviceTensorABIError(
                f"cannot allocate a zero-byte tensor for shape {tuple(shape)}")
        storage = self._ctx.buffer_alloc(nbytes)
        return HexagonTensor(storage, dtype, tuple(shape))

    def copy_from_host(self, host_bytes: bytes, shape: tuple[int, ...],
                       dtype: str) -> HexagonTensor:
        """Explicit CPU -> Hexagon: allocate, stage the bytes, return the tensor.

        The single deliberate ingress. The byte length must match the tensor's
        contiguous footprint exactly -- a short or long buffer is a caller bug,
        not something to pad or truncate around.
        """
        tensor = self.empty(shape, dtype)
        if len(host_bytes) != tensor.logical_bytes:
            tensor.release()
            raise DeviceTensorABIError(
                f"copy_from_host got {len(host_bytes)} bytes for a tensor of "
                f"{tensor.logical_bytes} bytes (shape {tuple(shape)}, {dtype})")
        self._ctx.buffer_copy_h2d(tensor.storage, host_bytes, tensor.byte_offset)
        return tensor

    def copy_to_host(self, tensor: HexagonTensor) -> bytes:
        """Explicit Hexagon -> CPU: pull exactly this tensor's bytes home.

        The single deliberate egress; reads ``logical_bytes`` from the tensor's
        own byte offset, so a view brings back its slice, not the whole Storage.
        """
        return self._ctx.buffer_copy_d2h(
            tensor.storage, tensor.logical_bytes, tensor.byte_offset)


# --- host-side session-scoped resident storage pool --------------------------


class _PoolBucket:
    """One role's reserved slots: fixed-size free-list of resident storages.

    A bucket is identified by ``(role, dtype, shape, strides)`` and stamped with
    the mapping generation live when it was reserved. Every storage it holds was
    physically allocated once by ``reserve`` and carries the pool's single
    baseline reference (refcount == 1 when free). Handing one out to a tensor
    raises the refcount above the baseline; only when it returns to the baseline
    is the slot recyclable.
    """

    def __init__(self, role: str, dtype: str, shape: tuple[int, ...],
                 strides: tuple[int, ...], generation: int) -> None:
        self.role = role
        self.dtype = dtype
        self.shape = shape
        self.strides = strides
        self.generation = generation
        self.capacity = 0
        self.free: list[HexagonStorage] = []
        self.all_storages: list[HexagonStorage] = []
        # Per-role soak ledger (F-A3.11): how many times this role was handed
        # out / returned, and the peak concurrent checkout of THIS role. The
        # global counters aggregate across roles; these attribute the traffic
        # so a two-arm soak can prove each role was pooled the expected number
        # of times (env/pre_bias/final every arm; host_roundtrip baseline-only).
        self.n_acquire = 0
        self.n_recycle = 0
        self.checked_out = 0
        self.high_water = 0


class HexagonSessionPool:
    """A host-side, session-scoped pool of resident storage that recycles.

    The physical rpcmem buffer and its FastRPC mapping already persist within a
    session (F-A3.7); what churns per residency chain is the *logical* tensor:
    every K1 ``pre_bias``, every K2 ``final`` and every host-roundtrip
    ``baseline_temp`` was a fresh ``buffer_alloc`` and, on last reference, a
    physical ``buffer_release``. This pool removes that churn WITHOUT a new
    runner op: it reserves a fixed set of physical storages before warmup and
    hands out / takes back logical tensors over them entirely on the host.

    Lifecycle:

    * ``reserve(role, dtype, shape, count)`` -- BEFORE warmup, the ONLY place
      physical ``buffer_alloc`` happens. Each slot takes the pool's baseline
      reference so it stays alive on the free-list without a tensor holding it.
    * ``seal()`` -- fixes the pool. ``reserve`` after ``seal`` is refused, so the
      warm window can never trigger a physical allocation.
    * ``acquire(role, dtype, shape)`` -- pops a free slot and wraps it in a
      tensor. Pure host bookkeeping: NO runner request. A miss (role exhausted,
      unreserved role, dtype/layout mismatch, stale generation) FAILS LOUD --
      never degrades to a fresh physical allocation.
    * ``recycle(storage)`` -- returns a slot to the free-list. NO
      ``buffer_release``, and no faking of coherency state: the slot's next full
      H2D or full DSP overwrite updates the coherency state machine naturally.
      A storage whose tensor or a view of it is still live (refcount above the
      baseline) is NOT recyclable -- ownership is explicit, never via Python GC.
    * ``close()`` -- drops the baseline reference on every reserved storage,
      which brings each to zero refs and releases it ONCE through the existing
      ``buffer_release``. Refused while a slot is still checked out.

    The pool key is ``(role, dtype, shape, strides)`` plus the context
    generation (validated per-acquire) -- NOT nbytes. Byte-identical roles
    (``pre_bias`` / ``final`` / ``baseline_temp`` are all fp32[1,3072]) never
    share a slot.
    """

    # The refcount a reserved storage carries while it sits free on the list:
    # the pool's own single reference. A handed-out slot is at baseline + 1 (the
    # tensor), plus one more per live view. Recyclable iff back at the baseline.
    _BASELINE = 1

    def __init__(self, allocator: HexagonAllocator) -> None:
        self._allocator = allocator
        self._ctx = allocator.context
        self._buckets: dict[tuple, _PoolBucket] = {}
        # id(storage) -> (bucket, storage) for every slot currently handed out.
        self._checked_out: dict[int, tuple[_PoolBucket, HexagonStorage]] = {}
        self._sealed = False
        self._closed = False
        # manifest / soak counters
        self._n_acquire = 0
        self._n_recycle = 0
        self._n_miss = 0
        self._n_checked_out = 0
        self._high_water = 0

    @property
    def sealed(self) -> bool:
        return self._sealed

    @property
    def allocator(self) -> HexagonAllocator:
        return self._allocator

    @property
    def context(self) -> HexagonDeviceContext:
        return self._ctx

    @staticmethod
    def _key(role: str, dtype: str, shape: tuple[int, ...],
             strides: tuple[int, ...]) -> tuple:
        return (role, dtype, shape, strides)

    def reserve(self, role: str, dtype: str, shape: tuple[int, ...],
                count: int = 1) -> None:
        """Physically allocate ``count`` slots for ``role`` -- pre-warmup only.

        The one place ``buffer_alloc`` is called. Each slot is stamped with the
        live generation and given the pool's baseline reference so it survives on
        the free-list with no tensor holding it.
        """
        if self._closed:
            raise ResidentPoolError("reserve on a closed pool")
        if self._sealed:
            raise ResidentPoolError(
                f"reserve(role={role!r}) after seal(): the pool is fixed once "
                "the warm window is armed -- growing it would be a physical "
                "buffer_alloc on the hot path")
        if count <= 0:
            raise ResidentPoolError(f"reserve needs count > 0, got {count}")
        shape_t = tuple(shape)
        strides = _contiguous_strides(shape_t)
        esize = dtype_nbytes(dtype)
        numel = 1
        for d in shape_t:
            if d < 0:
                raise ResidentPoolError(f"negative dim in shape {shape_t}")
            numel *= d
        nbytes = numel * esize
        if nbytes == 0:
            raise ResidentPoolError(
                f"cannot reserve a zero-byte role {role!r} for shape {shape_t}")
        gen = self._ctx.mapping_generation
        key = self._key(role, dtype, shape_t, strides)
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _PoolBucket(role, dtype, shape_t, strides, gen)
            self._buckets[key] = bucket
        for _ in range(count):
            storage = self._ctx.buffer_alloc(nbytes)  # refcount 0
            storage.incref()  # the pool's baseline reference -> refcount 1
            bucket.free.append(storage)
            bucket.all_storages.append(storage)
        bucket.capacity += count

    def seal(self) -> None:
        """Freeze the pool: no more ``reserve``; misses now fail loud."""
        if self._closed:
            raise ResidentPoolError("seal on a closed pool")
        self._sealed = True

    def acquire(self, role: str, dtype: str,
                shape: tuple[int, ...]) -> HexagonTensor:
        """Hand out a free slot for ``role`` as a tensor -- no runner request.

        A miss fails loud (``ResidentPoolError``): there is deliberately no
        fallback to a fresh ``buffer_alloc``, because a pool miss is a sizing bug
        to surface before the perf trial, not a slow path to hide.
        """
        if self._closed:
            raise ResidentPoolError("acquire on a closed pool")
        shape_t = tuple(shape)
        strides = _contiguous_strides(shape_t)
        key = self._key(role, dtype, shape_t, strides)
        bucket = self._buckets.get(key)
        if bucket is None:
            self._n_miss += 1
            raise ResidentPoolError(
                f"pool miss: no reserved slots for (role={role!r}, dtype="
                f"{dtype!r}, shape={shape_t}); an unreserved role or a "
                "dtype/layout the role never reserved -- refused, no physical "
                "allocation")
        gen = self._ctx.mapping_generation
        if bucket.generation != gen:
            self._n_miss += 1
            raise ResidentPoolError(
                f"pool miss: role {role!r} slots carry generation "
                f"{bucket.generation}, context is at {gen} (the domain was "
                "rebuilt; the pool is stale and must be re-reserved)")
        if not bucket.free:
            self._n_miss += 1
            raise ResidentPoolError(
                f"pool miss: role {role!r} exhausted (capacity {bucket.capacity}, "
                "all checked out) -- reserve more before seal, no physical "
                "allocation on the hot path")
        storage = bucket.free.pop()
        tensor = HexagonTensor(storage, dtype, shape_t)  # incref -> baseline + 1
        self._checked_out[id(storage)] = (bucket, storage)
        self._n_acquire += 1
        self._n_checked_out += 1
        if self._n_checked_out > self._high_water:
            self._high_water = self._n_checked_out
        bucket.n_acquire += 1
        bucket.checked_out += 1
        if bucket.checked_out > bucket.high_water:
            bucket.high_water = bucket.checked_out
        return tensor

    def recycle(self, storage: HexagonStorage) -> None:
        """Return a checked-out slot to the free-list -- no ``buffer_release``.

        Refused unless the slot is one this pool handed out AND it is back at the
        baseline reference (its tensor and every view of it released). A live or
        escaped tensor never enters the free-list.
        """
        if self._closed:
            raise ResidentPoolError("recycle on a closed pool")
        entry = self._checked_out.get(id(storage))
        if entry is None:
            raise ResidentPoolError(
                f"recycle of storage {storage.allocation_id} not checked out "
                "from this pool (foreign, or already recycled)")
        bucket, st = entry
        if storage.refcount != self._BASELINE:
            raise ResidentPoolError(
                f"recycle of live storage {storage.allocation_id}: refcount "
                f"{storage.refcount} != baseline {self._BASELINE}; a tensor or a "
                "view of it is still referenced -- release it before recycling, "
                "no reliance on GC")
        del self._checked_out[id(storage)]
        bucket.free.append(st)
        self._n_recycle += 1
        self._n_checked_out -= 1
        bucket.n_recycle += 1
        bucket.checked_out -= 1

    def close(self) -> None:
        """Release every reserved physical storage once; refuse if any is out."""
        if self._closed:
            return
        if self._n_checked_out > 0:
            raise ResidentPoolError(
                f"close with {self._n_checked_out} slot(s) still checked out -- "
                "recycle them first, closing would strand live tensors")
        for bucket in self._buckets.values():
            for storage in bucket.all_storages:
                # Drop the pool's baseline reference: refcount 1 -> 0 releases
                # the physical buffer through the existing buffer_release.
                storage.decref()
        self._buckets.clear()
        self._checked_out.clear()
        self._closed = True

    def stats(self) -> dict[str, int]:
        """Soak-gate counters: acquires, recycles, misses, and high-water."""
        return {
            "n_acquire": self._n_acquire,
            "n_recycle": self._n_recycle,
            "n_miss": self._n_miss,
            "n_checked_out": self._n_checked_out,
            "high_water": self._high_water,
        }

    def manifest(self) -> list[dict[str, object]]:
        """A description of every reserved bucket (for the HANDOFF pool manifest)."""
        out: list[dict[str, object]] = []
        for bucket in self._buckets.values():
            out.append({
                "role": bucket.role,
                "dtype": bucket.dtype,
                "shape": bucket.shape,
                "strides": bucket.strides,
                "capacity": bucket.capacity,
                "generation": bucket.generation,
                "free": len(bucket.free),
            })
        return out

    def per_role_stats(self) -> dict[str, dict[str, int]]:
        """Per-role soak ledger: acquire/recycle/capacity/high-water by role.

        Attributes the pool traffic to each role so a two-arm soak can prove
        exactly which roles were pooled and how often (the global ``stats`` only
        gives the aggregate). Read BEFORE ``close`` -- close clears the buckets.
        """
        out: dict[str, dict[str, int]] = {}
        for bucket in self._buckets.values():
            out[bucket.role] = {
                "n_acquire": bucket.n_acquire,
                "n_recycle": bucket.n_recycle,
                "capacity": bucket.capacity,
                "high_water": bucket.high_water,
                "free": len(bucket.free),
            }
        return out
