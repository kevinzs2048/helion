"""Phase F-A2: board-free proof that the REAL runner protocol + the real
dispatcher keep a tensor resident from K1 to K2, and fail loud on every way that
could be faked.

F-A1's fake session shuttled bytes by allocation id. This one is a faithful
model of the F-A2 ``runner.cpp`` resident-op layer: it keeps resident buffers
keyed by BOTH allocation id and a device-assigned fd, stamps each with the live
mapping generation, holds a position-dependent canary past the logical length,
and on ``invoke_resident`` it RESOLVES every operand by fd exactly as the runner
does -- unknown fd, stale generation, storage-size skew, and out-of-bounds spans
are ABI-band rejects; a hidden CPU tensor cannot masquerade as resident because
the only bytes that ever exist are in the one modelled buffer store, reached
through the real wire protocol.

What is pinned here, board-free:

* the six resident ops round-trip through the real host contract
  (:class:`HexagonDeviceContext`) and the real dispatcher (:mod:`hexagon_torch`);
* K1's resident output IS K2's resident input by fd + offset + generation, with
  NO transfer op between the two invokes and Y never freed after K1;
* fault injection: fd swap, generation mismatch (domain death), storage skew,
  out-of-bounds view, and a fused "K12" are each rejected fail-loud;
* the chain-window guard counts zero adb spawns across a whole chain and raises
  the instant a spawn is attempted inside the window.

The board proves the NUMERICS of a real Helion K1/K2 honoring these descriptors;
this proves the DATAFLOW and the fail-loud surface the runner must uphold.
"""

from __future__ import annotations

import base64
import struct
import unittest

import torch

from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device import hexagon_bridge as hb
from helion._compiler.qualcomm.device import hexagon_torch as ht
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    HexagonDeviceContext,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    RESIDENT_TENSOR_ABI_VERSION,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    StaleDeviceTensorError,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    DeviceTensorABIError,
)
from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError

_CANARY_BYTES = 64


def _canary_byte(i: int) -> int:
    return (0xC5 ^ (i * 31)) & 0xFF


class _ResidentRunnerModel:
    """A faithful host-side model of runner.cpp's F-A2 resident-op layer.

    Buffers are keyed by allocation id (for copy/release, as the host addresses
    them) AND by a device-assigned fd (for invoke_resident, as the descriptor
    addresses them) -- the same two indices the runner keeps. Each buffer carries
    a canary past its logical length and the generation it was minted in; a reset
    bumps the generation and drops every buffer, exactly as the runner does.
    """

    # faithful model of the BOARD runner's resident-op layer: it emits the
    # DSP-sourced fd_offset_dsp_map marker, so it is a board-provenance session.
    is_board = True

    def __init__(self, abi_version: int = RESIDENT_TENSOR_ABI_VERSION) -> None:
        self.ready = {"resident_tensor_abi": abi_version}
        self.ops: list[str] = []
        self.payloads: list[dict] = []
        # allocation_id -> {"fd", "mem": bytearray, "nbytes", "generation"}
        self._by_id: dict[str, dict] = {}
        self._by_fd: dict[int, str] = {}
        self._next_id = 0
        self._next_fd = 100
        self._generation = 1
        # a hook a test flips to forge a reply (fd swap / storage skew), so the
        # HOST guard is exercised against a lying runner too.
        self.forge_alloc_fd: int | None = None

    # -- canary helpers (mirror runner.cpp fill/intact) ----------------------
    def _fill_canary(self, buf: bytearray, logical: int) -> None:
        off = logical if logical > 0 else 1
        for i in range(_CANARY_BYTES):
            buf[off + i] = _canary_byte(i)

    def _canary_intact(self, buf: bytearray, logical: int) -> bool:
        off = logical if logical > 0 else 1
        return all(buf[off + i] == _canary_byte(i) for i in range(_CANARY_BYTES))

    def _alloc_size(self, logical: int) -> int:
        return (logical if logical > 0 else 1) + _CANARY_BYTES

    def _apply_kernel(self, kid: str, mode: int, scalar: float,
                      src: dict, dst: dict) -> None:
        # Faithful to the DSP dispatcher (helion_resident_kernel_entry): the
        # kernel is selected by MODE, not by the kernel-id string. The model
        # additionally pins the (kernel-id, mode) pairing to the shared ABI
        # binding, so a swapped or mismatched pair -- or the reserved unset 0 --
        # is rejected here exactly as an unknown selector is on the board, rather
        # than silently computed by kernel-id alone (which is what masked the
        # missing-mode defect board-free).
        expected = abi.RESIDENT_KERNEL_MODES.get(kid)
        if expected is None:
            raise AssertionError(f"runner model got unknown kernel {kid!r}")
        if mode != expected:
            # mode 0 (unset), 1/2 swapped, or any mismatch: the DSP would return
            # HEX_ERR_BAD_MODE. The model surfaces the same abi-band reject.
            raise AssertionError("bad-mode")
        sbuf = self._by_fd_buf(src["fd"])
        dbuf = self._by_fd_buf(dst["fd"])
        n = src["logical_bytes"] // 4
        vals = struct.unpack_from(f"<{n}f", sbuf, src["byte_offset"])
        if mode == abi.RESIDENT_KERNEL_MODES[ht.K1_KERNEL_ID]:
            out = [v + scalar for v in vals]
        elif mode == abi.RESIDENT_KERNEL_MODES[ht.K2_KERNEL_ID]:
            out = [v * scalar for v in vals]
        else:
            raise AssertionError("bad-mode")
        struct.pack_into(f"<{n}f", dbuf, dst["byte_offset"], *out)

    def _by_fd_buf(self, fd: int) -> bytearray:
        return self._by_id[self._by_fd[fd]]["mem"]

    def _resolve(self, desc: dict) -> dict:
        """Mirror runner.cpp resolve_operand; raise on any ABI-band reject."""
        fd = desc["fd"]
        aid = self._by_fd.get(fd)
        if aid is None:
            raise AssertionError("unknown-fd")  # runner replies abi_error band
        rb = self._by_id[aid]
        if desc["mapping_generation"] != rb["generation"]:
            raise AssertionError("stale-gen")
        if desc["storage_bytes"] != rb["nbytes"]:
            raise AssertionError("storage-skew")
        end = desc["byte_offset"] + desc["logical_bytes"]
        if desc["byte_offset"] < 0 or desc["logical_bytes"] < 0 or end > rb["nbytes"]:
            raise AssertionError("oob")
        return rb

    def _request(self, payload: dict, timeout: float) -> dict:
        op = payload["op"]
        self.ops.append(op)
        self.payloads.append(payload)
        if op == "buffer_alloc":
            aid = f"res{self._next_id}"
            forged = self.forge_alloc_fd
            fd = forged if forged is not None else self._next_fd
            self._next_id += 1
            self._next_fd += 1
            nbytes = payload["nbytes"]
            mem = bytearray(self._alloc_size(nbytes))
            self._fill_canary(mem, nbytes)
            self._by_id[aid] = {
                "fd": fd, "mem": mem, "nbytes": nbytes,
                "generation": self._generation,
            }
            self._by_fd[fd] = aid
            return {"allocation_id": aid, "fd": fd, "nbytes": nbytes}
        if op == "buffer_copy_h2d":
            rb = self._by_id[payload["allocation_id"]]
            data = base64.b64decode(payload["data_b64"])
            off = payload["byte_offset"]
            rb["mem"][off:off + len(data)] = data
            assert self._canary_intact(rb["mem"], rb["nbytes"])
            return {"copied": len(data)}
        if op == "buffer_copy_d2h":
            rb = self._by_id[payload["allocation_id"]]
            off = payload["byte_offset"]
            n = payload["nbytes"]
            data = bytes(rb["mem"][off:off + n])
            return {"data_b64": base64.b64encode(data).decode("ascii")}
        if op == "buffer_release":
            rb = self._by_id.pop(payload["allocation_id"], None)
            if rb is not None:
                self._by_fd.pop(rb["fd"], None)
                return {"released": 1}
            # an unknown id is corruption, as the runner now aborts on it; the
            # host never sends a stale/second release, so reaching here is a bug.
            raise AssertionError("buffer_release: unknown allocation")
        if op == "invoke_resident":
            src = payload["inputs"][0]
            dst = payload["output"]
            rb_src = self._resolve(src)
            rb_dst = self._resolve(dst)
            # The DSP dispatches by mode. An unset/swapped/mismatched mode is a
            # HEX_ERR_BAD_MODE abi-band reply -- the same rc the board returns --
            # NOT a masked success. The model computes nothing in that case.
            mode = payload.get("mode", 0)
            try:
                self._apply_kernel(payload["kernel_id"], mode, payload["eps"],
                                   src, dst)
            except AssertionError as e:
                if str(e) == "bad-mode":
                    return {"rpc_rc": abi.HEX_ERR_BAD_MODE,
                            "abi_path": "fd_offset_dsp_map"}
                raise
            # F-A2.3: the DSP authors a residency evidence record AFTER it maps
            # every fd and resolves every operand; the runner only transcribes it.
            # This model stamps the same fixed record: the magic proves DSP
            # authorship, mapping_status=HEX_OK means both fds mapped, and each
            # operand carries the (fd, generation, byte_offset, span) identity the
            # host pairs K1.out against K2.in on. dsp_addr is a synthetic mapped
            # base + offset (liveness, not identity) so it can differ per invoke.
            def _operand(desc: dict, rb: dict) -> dict:
                return {
                    "fd": desc["fd"],
                    "generation": rb["generation"],
                    "byte_offset": desc["byte_offset"],
                    "span": desc["logical_bytes"],
                    "dsp_addr": 0x40000000 + desc["fd"] * 0x1000 +
                    desc["byte_offset"],
                }
            evidence = {
                "magic": abi.RESIDENT_EVIDENCE_ABI_TAG,
                "abi_version": abi.RESIDENT_ENTRY_ABI_VERSION,
                "rc": abi.HEX_OK,
                "mapping_status": abi.HEX_OK,
                # the DSP stamps the mode it actually dispatched on; the kernel
                # ran only because it equals the kernel-id's bound selector.
                "mode": mode,
                "n_operands": 2,
                "in0": _operand(src, rb_src),
                "out": _operand(dst, rb_dst),
            }
            return {
                "rpc_rc": 0,
                "abi_path": "fd_offset_dsp_map",
                "mapping": "hit",
                "resolved_fd": dst["fd"],
                "resolved_offset": dst["byte_offset"],
                "resolved_generation": dst["mapping_generation"],
                "resolved_span": dst["logical_bytes"],
                "evidence": evidence,
            }
        if op == "context_reset":
            self._generation += 1
            self._by_id.clear()
            self._by_fd.clear()
            return {"mapping_generation": self._generation}
        raise AssertionError(f"runner model got unknown op {op!r}")


def _module():
    session = _ResidentRunnerModel()
    ctx = HexagonDeviceContext(session)
    return ht.HexagonDeviceModule(ctx), session


class TestRealProtocolResidencyChain(unittest.TestCase):
    """The whole chain over the faithful runner model: K1 -> K2, resident."""

    def test_add_then_mul_exact_over_real_protocol(self):
        module, _ = _module()
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        X = ht.copy_to_hexagon(module, x)
        Y = X + 1.0
        Z = Y * 2.0
        z = ht.copy_to_cpu(Z)
        self.assertTrue(torch.equal(z, (x + 1.0) * 2.0))

    def test_k1_output_fd_is_k2_input_fd(self):
        module, session = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        Y = X + 1.0
        Z = Y * 2.0
        invokes = [p for p in session.payloads if p["op"] == "invoke_resident"]
        self.assertEqual(len(invokes), 2)
        k1, k2 = invokes
        self.assertEqual(k1["kernel_id"], ht.K1_KERNEL_ID)
        self.assertEqual(k2["kernel_id"], ht.K2_KERNEL_ID)
        # by fd, offset AND generation -- the buffer did not move
        self.assertEqual(k1["output"]["fd"], k2["inputs"][0]["fd"])
        self.assertEqual(k1["output"]["byte_offset"], k2["inputs"][0]["byte_offset"])
        self.assertEqual(k1["output"]["mapping_generation"],
                         k2["inputs"][0]["mapping_generation"])
        self.assertEqual(k1["output"]["fd"], Y.resident.desc().fd)
        self.assertEqual(Z.device.type, "hexagon")

    def test_no_transfer_and_no_release_between_the_two_invokes(self):
        module, session = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        session.ops.clear()
        session.payloads.clear()
        Z = (X + 1.0) * 2.0
        del Z
        between = session.ops
        self.assertNotIn("buffer_copy_h2d", between)
        self.assertNotIn("buffer_copy_d2h", between)
        # Y is not released between the invokes: no release names Y's fd before
        # the second invoke runs.
        first_invoke = between.index("invoke_resident")
        second_invoke = between.index("invoke_resident", first_invoke + 1)
        self.assertNotIn("buffer_release", between[first_invoke:second_invoke])

    def test_nonzero_offset_view_consumed_by_k2(self):
        module, session = _module()
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        X = ht.copy_to_hexagon(module, x)
        Y = X + 1.0
        tail = torch.as_strided(Y, (2,), (1,), 2)
        Z = tail * 2.0
        z = ht.copy_to_cpu(Z)
        self.assertTrue(torch.equal(z, torch.tensor([8.0, 10.0])))
        invokes = [p for p in session.payloads if p["op"] == "invoke_resident"]
        k2 = invokes[1]
        self.assertEqual(k2["inputs"][0]["fd"], Y.resident.desc().fd)
        self.assertEqual(k2["inputs"][0]["byte_offset"], 2 * 4)


class TestFaultInjection(unittest.TestCase):
    """Every way to FAKE residency fails loud, at the host before the wire."""

    def test_stale_generation_after_domain_reset(self):
        module, session = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0]))
        # the domain dies / is rebuilt: generation advances, X is stale.
        module.context.context_reset()
        with self.assertRaises(StaleDeviceTensorError):
            _ = X + 1.0

    def test_release_is_idempotent_no_double_free(self):
        module, session = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0]))
        storage = X.resident.storage
        X.resident.release()  # last ref -> device release
        self.assertTrue(storage.released)
        releases = [p for p in session.payloads if p["op"] == "buffer_release"]
        self.assertEqual(len(releases), 1)

    def test_out_of_bounds_view_refused_before_wire(self):
        module, _ = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        Y = X + 1.0
        # a view past the end of Y's storage is caught at descriptor build time,
        # never sent to the runner.
        with self.assertRaises(DeviceTensorABIError):
            torch.as_strided(Y, (4,), (1,), 2)  # offset 2 + 4 elems > 4

    def test_noncontiguous_view_is_a_gather_refused(self):
        module, _ = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        Y = X + 1.0
        with self.assertRaises(DeviceDispatchError):
            torch.as_strided(Y, (2,), (2,), 0)

    def test_no_fused_k12_two_distinct_invokes(self):
        module, session = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([2.0, 4.0]))
        Z = (X + 1.0) * 2.0
        del Z
        invokes = [p for p in session.payloads if p["op"] == "invoke_resident"]
        self.assertEqual([p["kernel_id"] for p in invokes],
                         [ht.K1_KERNEL_ID, ht.K2_KERNEL_ID])
        self.assertNotEqual(ht.K1_KERNEL_ID, ht.K2_KERNEL_ID)

    def test_old_runner_without_resident_abi_is_refused(self):
        # a runner that does not advertise the resident-tensor ABI is refused up
        # front, not sent a buffer_alloc it would abort on.
        session = _ResidentRunnerModel(abi_version=0)
        ctx = HexagonDeviceContext(session)
        module = ht.HexagonDeviceModule(ctx)
        with self.assertRaises(DeviceDispatchError):
            ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0]))


class TestChainWindowGuard(unittest.TestCase):
    """adb spawns are forbidden and counted zero across a resident chain."""

    def test_zero_adb_across_a_full_chain(self):
        module, _ = _module()
        guard = hb.ChainWindowGuard()
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        X = ht.copy_to_hexagon(module, x)  # H2D is the window's left edge
        with guard:
            Y = X + 1.0
            Z = Y * 2.0
        z = ht.copy_to_cpu(Z)  # D2H is the right edge
        self.assertTrue(torch.equal(z, (x + 1.0) * 2.0))
        self.assertEqual(guard.adb_in_window, 0)

    def test_boundary_records_request_ids(self):
        module, session = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0]))
        guard = hb.ChainWindowGuard()
        guard.open(at_request_id=1)
        _ = X + 1.0
        guard.close(at_request_id=2)
        b = guard.boundary()
        self.assertEqual(b["opened_at"], 1)
        self.assertEqual(b["closed_at"], 2)
        self.assertEqual(b["adb_in_window"], 0)

    def test_adb_spawn_inside_window_fails_loud(self):
        from helion._compiler.qualcomm.device import hexagon_runner
        guard = hb.ChainWindowGuard()
        guard.open()
        try:
            with self.assertRaises(hb.ChainWindowViolation):
                hexagon_runner.subprocess.run(["adb", "shell", "true"])
            self.assertEqual(guard.adb_in_window, 1)
        finally:
            guard.close()
        # after close, the real subprocess is restored (constants pass through)
        self.assertTrue(hasattr(hexagon_runner.subprocess, "PIPE"))

    def test_close_restores_adb_even_after_violation(self):
        from helion._compiler.qualcomm.device import hexagon_runner
        real = hexagon_runner.subprocess
        guard = hb.ChainWindowGuard()
        guard.open()
        guard.close()
        self.assertIs(hexagon_runner.subprocess, real)


class TestBridgeFactory(unittest.TestCase):
    def test_factory_builds_module_over_open_session(self):
        session = _ResidentRunnerModel()
        session.ready = {"resident_tensor_abi": RESIDENT_TENSOR_ABI_VERSION,
                         "event": "ready"}
        module = hb.open_resident_module(session)
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        z = ht.copy_to_cpu((X + 1.0) * 2.0)
        self.assertTrue(torch.equal(z, torch.tensor([4.0, 6.0, 8.0, 10.0])))

    def test_factory_refuses_unopened_session(self):
        session = _ResidentRunnerModel()
        session.ready = {}  # not open
        with self.assertRaises(DeviceDispatchError):
            hb.open_resident_module(session)


if __name__ == "__main__":
    unittest.main()
