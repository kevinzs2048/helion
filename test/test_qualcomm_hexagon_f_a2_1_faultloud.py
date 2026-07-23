"""Phase F-A2.1: the host must fail loud on every non-success rpc_rc and on
every ambiguous ``buffer_release`` -- board-free, at the host, before a wrong
answer can look right.

Two blocking findings drive this file:

* **D1 (rc bands).** ``invoke_resident`` previously raised ONLY on the abi-error
  band; a positive kernel status, an unknown band, and a missing / negative /
  non-integer ``rpc_rc`` all slipped through as success. Each is a distinct
  failure the residency layer must never paper over:
    - ``rpc_rc == 0`` is the ONLY success.
    - a positive kernel status (1..999): the kernel ran and reported failure --
      raise a device-kernel error, but the session survives.
    - the abi-error band (1000..1999): the call was malformed, the kernel never
      ran -- raise an ABI/dispatch error, session survives.
    - missing / non-integer / negative / unknown-band rc: the reply itself is
      corrupt -- invalidate the session (a dead protocol has no rc to trust).
  None of these may retry, rebuild, retransmit, or fall back to the CPU.

* **Release semantics.** A device that is asked to release an allocation it does
  not hold must say so; a silent ``released: 0`` lets a double-free or a
  wrong-id free pass as success. The high-level destructor still avoids sending a
  second release (its local ``released`` flag), and a stale-generation storage is
  still dropped locally without touching the wire -- so the fail-loud is scoped
  to an *unexpected* device negative, not to the normal idempotent path.
"""

from __future__ import annotations

import unittest

from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    DeviceKernelError,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    DeviceTensorABIError,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    HexagonDeviceContext,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    RESIDENT_TENSOR_ABI_VERSION,
)
from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError
from helion._compiler.qualcomm.hexagon_device import SessionInvalidatedError


def _ok_board_reply() -> dict:
    """A well-formed board success reply: the DSP-sourced marker AND the
    DSP-authored evidence record the host now re-checks. The magic proves DSP
    authorship, mapping_status=HEX_OK means both fds mapped, mode=1 echoes the
    K1 selector the invoke requested (the host re-checks the DSP-stamped mode
    against its binding), and the operands carry the (fd, generation,
    byte_offset, span) identity the host pairs on."""
    def _op() -> dict:
        return {"fd": 500, "generation": 1, "byte_offset": 0, "span": 16,
                "dsp_addr": 0x40000000}
    return {
        "rpc_rc": abi.HEX_OK,
        "abi_path": "fd_offset_dsp_map",
        "evidence": {
            "magic": abi.RESIDENT_EVIDENCE_ABI_TAG,
            "abi_version": abi.RESIDENT_ENTRY_ABI_VERSION,
            "rc": abi.HEX_OK,
            "mapping_status": abi.HEX_OK,
            "mode": 1,
            "n_operands": 2,
            "in0": _op(),
            "out": _op(),
        },
    }


class _ForgeSession:
    """A minimal session whose invoke/release replies a test forges.

    It answers ``buffer_alloc`` and ``buffer_copy_h2d`` faithfully enough to mint
    one real resident storage, then returns whatever ``invoke_reply`` /
    ``release_reply`` the test sets -- so the HOST's rc-band and release handling
    is exercised against a runner that lies in every band.
    """

    # this fake models the BOARD runner's replies (it forges DSP-sourced markers
    # to exercise the host's board-path rc-band handling), so it is is_board=True:
    # the host trusts the fd_offset_dsp_map marker only on a board session.
    is_board = True

    def __init__(self) -> None:
        self.ready = {"resident_tensor_abi": RESIDENT_TENSOR_ABI_VERSION}
        self.invalidated: str | None = None
        self.invoke_reply: dict = _ok_board_reply()
        self.release_reply: dict = {"released": 1}
        self._n = 0
        self._fd = 500

    def _invalidate(self, why: str):
        self.invalidated = why
        return SessionInvalidatedError("session", 0, why)

    def _request(self, payload: dict, timeout: float) -> dict:
        op = payload["op"]
        if op == "buffer_alloc":
            aid = f"res{self._n}"
            fd = self._fd
            self._n += 1
            self._fd += 1
            return {"allocation_id": aid, "fd": fd, "nbytes": payload["nbytes"]}
        if op == "buffer_copy_h2d":
            return {"copied": len(_b64len(payload))}
        if op == "invoke_resident":
            return self.invoke_reply
        if op == "buffer_release":
            return self.release_reply
        raise AssertionError(f"unexpected op {op!r}")


def _b64len(payload: dict) -> bytes:
    import base64

    return base64.b64decode(payload["data_b64"])


def _ctx_with_one_storage():
    session = _ForgeSession()
    ctx = HexagonDeviceContext(session)
    storage = ctx.buffer_alloc(16)
    storage.incref()  # one live tensor holds it, as a real allocation would
    return ctx, session, storage


def _desc(storage, ctx):
    from helion._compiler.qualcomm.device.hexagon_device_tensor import (
        DeviceTensorDesc,
    )

    return DeviceTensorDesc(
        fd=storage.fd, byte_offset=0, storage_bytes=storage.nbytes,
        logical_bytes=16, dtype="fp32", rank=1, shape=(4,), strides=(1,),
        mapping_generation=ctx.mapping_generation,
    )


class TestInvokeResidentRcBands(unittest.TestCase):
    """Every non-zero / illegal rpc_rc fails loud in the right band."""

    def _invoke(self, session, ctx, storage):
        d = _desc(storage, ctx)
        return ctx.invoke_resident("f_a1_k1_add_scalar", [d], d, mode=1)

    def test_rc_zero_is_the_only_success(self):
        ctx, session, storage = _ctx_with_one_storage()
        session.invoke_reply = _ok_board_reply()
        resp = self._invoke(session, ctx, storage)
        self.assertEqual(resp["rpc_rc"], abi.HEX_OK)
        self.assertIsNone(session.invalidated)

    def test_positive_kernel_status_raises_kernel_error_session_survives(self):
        ctx, session, storage = _ctx_with_one_storage()
        session.invoke_reply = {"rpc_rc": 201}  # VTCM acquire failed, e.g.
        with self.assertRaises(DeviceKernelError):
            self._invoke(session, ctx, storage)
        # the kernel RAN and failed; the session is still usable.
        self.assertIsNone(session.invalidated)

    def test_abi_error_band_raises_abi_error_session_survives(self):
        ctx, session, storage = _ctx_with_one_storage()
        session.invoke_reply = {"rpc_rc": abi.HEX_ERR_BAD_MODE}  # 1003
        with self.assertRaises(DeviceTensorABIError):
            self._invoke(session, ctx, storage)
        self.assertIsNone(session.invalidated)

    def test_missing_rpc_rc_invalidates_session(self):
        ctx, session, storage = _ctx_with_one_storage()
        session.invoke_reply = {}  # no rpc_rc at all -> corrupt reply
        with self.assertRaises(SessionInvalidatedError):
            self._invoke(session, ctx, storage)
        self.assertIsNotNone(session.invalidated)

    def test_negative_rpc_rc_invalidates_session(self):
        ctx, session, storage = _ctx_with_one_storage()
        session.invoke_reply = {"rpc_rc": -1}  # unknown band, protocol corrupt
        with self.assertRaises(SessionInvalidatedError):
            self._invoke(session, ctx, storage)
        self.assertIsNotNone(session.invalidated)

    def test_noninteger_rpc_rc_invalidates_session(self):
        ctx, session, storage = _ctx_with_one_storage()
        session.invoke_reply = {"rpc_rc": "ok"}  # non-integer -> corrupt
        with self.assertRaises(SessionInvalidatedError):
            self._invoke(session, ctx, storage)
        self.assertIsNotNone(session.invalidated)

    def test_unknown_high_band_rpc_rc_invalidates_session(self):
        ctx, session, storage = _ctx_with_one_storage()
        session.invoke_reply = {"rpc_rc": 4242}  # above every defined band
        with self.assertRaises(SessionInvalidatedError):
            self._invoke(session, ctx, storage)
        self.assertIsNotNone(session.invalidated)

    def test_board_marker_without_evidence_record_invalidates_session(self):
        # rc=0 and the board marker, but NO evidence record: a runner that
        # asserted success without the DSP packing the record. The marker string
        # alone is not proof; the missing record fails loud.
        ctx, session, storage = _ctx_with_one_storage()
        session.invoke_reply = {
            "rpc_rc": abi.HEX_OK, "abi_path": "fd_offset_dsp_map"}
        with self.assertRaises(SessionInvalidatedError):
            self._invoke(session, ctx, storage)
        self.assertIsNotNone(session.invalidated)

    def test_board_marker_with_zero_magic_evidence_invalidates_session(self):
        # the record is present but its magic is 0 -- the reply never rode the
        # DSP evidence packer (which stamps the real tag). A zero tag is exactly
        # the "not DSP-authored" signal, so the host refuses it.
        ctx, session, storage = _ctx_with_one_storage()
        bad = _ok_board_reply()
        bad["evidence"]["magic"] = 0
        session.invoke_reply = bad
        with self.assertRaises(SessionInvalidatedError):
            self._invoke(session, ctx, storage)
        self.assertIsNotNone(session.invalidated)

    def test_board_marker_with_unmapped_status_invalidates_session(self):
        # magic is right but mapping_status says a fd never mapped on the DSP: no
        # operand was actually resolved, so it is not a residency result.
        ctx, session, storage = _ctx_with_one_storage()
        bad = _ok_board_reply()
        bad["evidence"]["mapping_status"] = abi.HEX_ERR_RES_MAP_FAILED
        session.invoke_reply = bad
        with self.assertRaises(SessionInvalidatedError):
            self._invoke(session, ctx, storage)
        self.assertIsNotNone(session.invalidated)


class TestReleaseNotSilentlyIdempotentOnDevice(unittest.TestCase):
    """A device that could not release what we asked must fail loud."""

    def test_device_reports_not_released_invalidates_session(self):
        ctx, session, storage = _ctx_with_one_storage()
        session.release_reply = {"released": 0}  # device did not hold it
        with self.assertRaises(SessionInvalidatedError):
            storage.decref()  # last ref -> buffer_release on the wire
        self.assertIsNotNone(session.invalidated)

    def test_stale_generation_release_never_reaches_wire(self):
        ctx, session, storage = _ctx_with_one_storage()
        # domain rebuilt: the storage is now stale; releasing it must NOT send a
        # wire release (its fd would name a different buffer), so a device that
        # would answer released:0 is never even consulted.
        ctx._mapping_generation += 1
        session.release_reply = {"released": 0}
        storage.decref()  # drops locally, no wire release
        self.assertIsNone(session.invalidated)


if __name__ == "__main__":
    unittest.main()
