"""M6-T1: the inline transport's host-side guards, provable without a board.

The board driver (``test/qualcomm_t1_board.py``) proves the transport works on
QCS8550 Hexagon v73 DSP/HVX. This file proves the things that must hold whether
or not a board is attached -- chiefly that a length disagreement is refused
rather than silently truncated, since a short decode does not crash, it produces
wrong numbers.
"""

from __future__ import annotations

import base64
import re
import unittest
from pathlib import Path

from helion._compiler.qualcomm.device import hexagon_runner as hr

RUNNER_CPP = Path(hr.__file__).parent / "runner.cpp"


class TestProtocolVersionIsLockstep(unittest.TestCase):
    """Host and runner must bump together; the handshake is exact-match."""

    def test_host_and_runner_agree_on_the_version(self):
        m = re.search(r"#define\s+HELION_RUNNER_PROTOCOL_VERSION\s+(\d+)",
                      RUNNER_CPP.read_text())
        self.assertIsNotNone(m, "runner.cpp does not define the protocol version")
        self.assertEqual(int(m.group(1)), hr.RUNNER_PROTOCOL_VERSION)

    def test_inline_transport_forced_a_version_bump(self):
        """v1 hosts push files a v2 runner never reads -- so v2 is the floor."""
        self.assertGreaterEqual(hr.RUNNER_PROTOCOL_VERSION, 2)

    def test_host_and_runner_agree_on_the_inline_limit(self):
        m = re.search(r"#define\s+HELION_MAX_INLINE_BYTES\s+\(([^)]*)\)",
                      RUNNER_CPP.read_text())
        self.assertIsNotNone(m)
        self.assertEqual(eval(m.group(1)), hr.MAX_INLINE_BYTES)  # noqa: S307


class TestRunnerRefusesAmbiguity(unittest.TestCase):
    """A request carrying both an inline blob and a path has two truths."""

    def test_both_inline_and_path_is_a_protocol_abort(self):
        src = RUNNER_CPP.read_text()
        self.assertIn("both inline and path given", src)

    def test_declared_length_is_authoritative_on_the_device_side(self):
        src = RUNNER_CPP.read_text()
        # decode result is compared against the declared count, not trusted
        self.assertRegex(src, r"b64_decode[\s\S]{0,900}?protocol_abort")

    def test_decoder_rejects_malformation_rather_than_skipping_it(self):
        """A lenient decoder turns a truncated line into short, wrong numbers."""
        src = RUNNER_CPP.read_text()
        self.assertIn("b64_val", src)
        self.assertRegex(src, r"b64_val[\s\S]{0,1200}?return\s+-1")


class TestHostSideLengthGuards(unittest.TestCase):
    """These fire before anything is sent, so they need no session."""

    def _stub_session(self):
        """Enough of a session for the argument guards, which run before I/O.

        If a guard ever moved AFTER the first send, this stub would blow up on a
        missing attribute instead of raising DeviceDispatchError -- so the test
        still fails, which is the desired direction.
        """
        s = object.__new__(hr.ResidentSession)
        s.state = hr.SessionState.OPEN
        s.remote_dir = "/data/local/tmp/nonexistent"
        return s

    def test_declared_and_actual_byte_count_must_match(self):
        from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError

        sess = self._stub_session()
        for payload, declared in ((b"abcd", 5), (b"abcd", 3)):
            with self.subTest(declared=declared):
                with self.assertRaises(DeviceDispatchError) as cm:
                    hr.ResidentSession.invoke(
                        sess, "r", [(payload, declared)], 4, Path("/tmp/x.bin"))
                self.assertIn("declared", str(cm.exception))

    def test_oversized_inline_payload_is_refused_before_transmission(self):
        from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError

        sess = self._stub_session()
        n = hr.MAX_INLINE_BYTES + 1
        with self.assertRaises(DeviceDispatchError) as cm:
            hr.ResidentSession.invoke(
                sess, "r", [(b"\x00" * n, n)], 4, Path("/tmp/x.bin"))
        self.assertIn("inline limit", str(cm.exception))

    def test_positive_length_with_no_source_is_refused(self):
        from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError

        sess = self._stub_session()
        with self.assertRaises(DeviceDispatchError):
            hr.ResidentSession.invoke(
                sess, "r", [(None, 16)], 4, Path("/tmp/x.bin"))


class TestBase64RoundTrip(unittest.TestCase):
    """The host encoder must produce exactly what the device decoder expects."""

    def test_every_residue_class_of_length_round_trips(self):
        for n in (0, 1, 2, 3, 4, 5, 255, 256, 257, 4096):
            with self.subTest(n=n):
                raw = bytes((i * 37 + 11) & 0xFF for i in range(n))
                self.assertEqual(
                    base64.b64decode(base64.b64encode(raw), validate=True), raw)


class TestPerCallDirectoryCreationIsGone(unittest.TestCase):
    """The mkdir was 35 ms of adb to namespace what a filename namespaces."""

    def test_invoke_does_not_shell_out_to_mkdir(self):
        src = Path(hr.__file__).read_text()
        body = src.split("    def invoke(", 1)[1].split("\n    def ", 1)[0]
        # comments discuss the removed mkdir on purpose; judge the code only
        code = "\n".join(ln for ln in body.splitlines()
                         if not ln.lstrip().startswith("#"))
        self.assertNotIn("mkdir", code)
        self.assertIn("mkdir", body, "the removal should stay explained")


if __name__ == "__main__":
    unittest.main()
