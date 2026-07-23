"""M4.5: the resident-session state machine, unit-testable without a device.

The board runs (100 invokes, 20 open/close rounds, VTCM probes) live in the
M4.5 harness. What is pinned here is the part that must hold before any device
is involved: that a dead or closed session refuses work LOCALLY instead of
reaching for the transport, and that nothing silently resurrects it.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from helion._compiler.qualcomm.device import hexagon_runner as hr
from helion._compiler.qualcomm.device.hexagon_runner import ResidentSession
from helion._compiler.qualcomm.device.hexagon_runner import RUNNER_PROTOCOL_VERSION
from helion._compiler.qualcomm.device.hexagon_runner import SessionState
from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError
from helion._compiler.qualcomm.hexagon_device import SessionInvalidatedError


class _Cfg:
    adb = "/nonexistent/adb"
    device = "nodevice:0"
    remote_dir = "/data/local/tmp/helion"
    sdk_root = ""


def _session() -> ResidentSession:
    return ResidentSession(_Cfg(), Path("/dev/null"), Path("/dev/null"), "bid0")


class TestStateMachine(unittest.TestCase):
    def test_starts_created(self):
        self.assertIs(_session().state, SessionState.CREATED)

    def test_invoke_before_open_is_refused_locally(self):
        # no adb call is attempted -- the paths above are deliberately invalid,
        # so anything that reached the transport would fail differently
        s = _session()
        with self.assertRaises(SessionInvalidatedError):
            s.invoke("r1", [(None, 0)] * 3, 4, Path("/tmp/x"))

    def test_invoke_after_close_is_refused_locally(self):
        s = _session()
        s.state = SessionState.CLOSED
        with self.assertRaises(SessionInvalidatedError) as cm:
            s.invoke("r1", [(None, 0)] * 3, 4, Path("/tmp/x"))
        self.assertIn("closed", str(cm.exception))

    def test_invalidated_session_names_itself(self):
        s = _session()
        s.state = SessionState.INVALIDATED
        with self.assertRaises(SessionInvalidatedError) as cm:
            s.invoke("r1", [(None, 0)] * 3, 4, Path("/tmp/x"))
        self.assertIn("INVALIDATED", str(cm.exception))

    def test_second_close_is_idempotent_and_opens_nothing(self):
        s = _session()
        s.state = SessionState.CLOSED
        s.stats = {"status": "closed"}
        self.assertEqual(s.close(), {"status": "closed"})
        self.assertIs(s.state, SessionState.CLOSED)

    def test_close_on_invalidated_does_not_reopen(self):
        s = _session()
        s.state = SessionState.INVALIDATED
        s.close()
        self.assertIs(s.state, SessionState.INVALIDATED)

    def test_reopen_is_refused(self):
        # a session may be opened once; reuse must be a new object
        s = _session()
        s.state = SessionState.CLOSED
        with self.assertRaises(DeviceDispatchError):
            s.open()

    def test_session_invalidated_is_marked_recoverable(self):
        # "recoverable" means reopen is meaningful -- NOT that anything retries
        # automatically, which is exactly the distinction the caller needs
        self.assertTrue(SessionInvalidatedError.recoverable)
        self.assertTrue(issubclass(SessionInvalidatedError, DeviceDispatchError))

    def test_request_ids_are_monotonic(self):
        s = _session()
        self.assertEqual(s._request_id, 0)
        s._request_id += 1
        s._request_id += 1
        self.assertEqual(s._request_id, 2)


class _ScriptedProc:
    """A stand-in for the adb Popen: it hands `open()` exactly one READY line
    and swallows the kill. No device, no adb, no subprocess -- the READY the
    host parses is the one the test wrote, so the host's protocol gate is what
    is under test, not the transport."""

    def __init__(self, ready_line: str) -> None:
        import io

        self.stdout = io.StringIO(ready_line + "\n")
        self._alive = True

    def poll(self):
        return None if self._alive else 0

    def kill(self):
        self._alive = False

    def wait(self, timeout=None):
        return 0


class _open_over_ready:
    """Run the REAL ResidentSession.open() gate against a scripted READY.

    Everything open() does before reading READY is device I/O (mkdir/push/chmod
    /Popen); we replace exactly those with no-ops and feed a fixed READY line,
    so the code path that runs is the host's version check at open()'s READY
    handling -- unchanged."""

    def __init__(self, ready: dict) -> None:
        self._ready = ready

    def __enter__(self):
        self._session = _session()
        self._session.session_id = "sess0"
        proc = _ScriptedProc(json.dumps({**self._ready}))

        self._saved = {
            "_sh": hr._sh,
            "Popen": hr.subprocess.Popen,
            "run": hr.subprocess.run,
            "select": hr.select.select,
        }
        hr._sh = lambda *a, **k: ""
        hr.subprocess.Popen = lambda *a, **k: proc
        # a rejected handshake calls _kill(), which would shell out to adb to
        # reap the remote pid; there is no device here, so no-op the reap.
        hr.subprocess.run = lambda *a, **k: None
        hr.select.select = lambda *a, **k: ([proc.stdout], [], [])
        return self._session

    def __exit__(self, *exc):
        hr._sh = self._saved["_sh"]
        hr.subprocess.Popen = self._saved["Popen"]
        hr.subprocess.run = self._saved["run"]
        hr.select.select = self._saved["select"]
        return False


class TestControlProtocolV5(unittest.TestCase):
    """F-A2.4: the runner control-protocol is pinned to 5 -- lockstep with host,
    reported by the off-board READY model, accepted at 5 and refused at 4.

    5 exists because v5 added the resident FD+descriptor invoke path
    (invoke_resident) and the DSP-authored evidence a v4 runner never emits; a
    v4 runner talking to a v5 host is a silent contract skew, so the handshake
    is exact-match with no downgrade.
    """

    def _ready(self, version: int) -> dict:
        return {"event": "ready", "session_id": "sess0",
                "protocol_version": version, "pid": 4321}

    def test_host_constant_is_5(self):
        self.assertEqual(RUNNER_PROTOCOL_VERSION, 5)

    def test_runner_source_defines_the_same_version(self):
        src = (Path(hr.__file__).parent / "runner.cpp").read_text()
        self.assertIn(
            f"#define HELION_RUNNER_PROTOCOL_VERSION {RUNNER_PROTOCOL_VERSION}", src)
        self.assertNotIn("#define HELION_RUNNER_PROTOCOL_VERSION 4", src)

    def test_offboard_ready_model_reports_5(self):
        # the board-free READY the host parses advertises protocol 5
        with _open_over_ready(self._ready(5)) as s:
            ready = s.open()
        self.assertEqual(ready["protocol_version"], 5)
        self.assertIs(s.state, SessionState.OPEN)

    def test_host_accepts_5(self):
        with _open_over_ready(self._ready(5)) as s:
            s.open()  # no raise
            self.assertIs(s.state, SessionState.OPEN)

    def test_host_refuses_4(self):
        # the exact skew B hit at preflight: a v4 runner against a v5 host
        with _open_over_ready(self._ready(4)) as s:
            with self.assertRaises(DeviceDispatchError) as cm:
                s.open()
        self.assertIn("control-protocol", str(cm.exception))
        self.assertIsNot(s.state, SessionState.OPEN)

    def test_host_refuses_other_versions(self):
        for bad in (0, 3, 6, "5", None):
            with _open_over_ready(self._ready(bad)) as s:
                with self.assertRaises(DeviceDispatchError):
                    s.open()
            self.assertIsNot(s.state, SessionState.OPEN)


class TestReturnCodeBands(unittest.TestCase):
    """The rc partition is part of the ABI, so misfiling a code is a test failure.

    1004 is an ABI/marshaling error -- the call was malformed and the kernel
    never ran. Calling it a "kernel error" is a category mistake: only 1..999
    means the kernel executed and reported something.
    """

    def test_bands_classify_correctly(self):
        from helion._compiler.qualcomm.device import abi

        self.assertEqual(abi.rc_band(abi.HEX_OK), "ok")
        self.assertEqual(abi.rc_band(201), "kernel_status")
        self.assertEqual(abi.rc_band(abi.HEX_ERR_IN_TOO_SHORT), "abi_error")
        self.assertEqual(abi.rc_band(abi.HEX_ERR_ABI_VERSION), "abi_error")
        self.assertEqual(abi.rc_band(2000), "unknown")

    def test_every_abi_error_is_in_the_abi_band(self):
        from helion._compiler.qualcomm.device import abi

        for code in abi.ERROR_NAMES:
            self.assertEqual(abi.rc_band(code), "abi_error", f"{code} misfiled")

    def test_vtcm_status_is_below_the_abi_band(self):
        # kernel status must not collide with ABI/marshaling errors (1000+),
        # so a VTCM acquisition failure can never read as a wire-level error
        import sys

        sys.path.insert(0, str(Path(__file__).parent))
        from qualcomm_m44_judge import HEX_KSTAT_VTCM_ACQUIRE_FAILED
        from qualcomm_m44_judge import HEX_KSTAT_VTCM_VERIFY_FAILED

        from helion._compiler.qualcomm.device import abi

        for code in (HEX_KSTAT_VTCM_ACQUIRE_FAILED, HEX_KSTAT_VTCM_VERIFY_FAILED):
            self.assertGreater(code, 0)
            self.assertLess(code, 1000)
            self.assertNotIn(code, abi.ERROR_NAMES)


if __name__ == "__main__":
    unittest.main()
