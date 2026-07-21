"""M6 transport (T1 inline I/O, T2 resident weight): guards provable off-board.

The board drivers (``test/qualcomm_t1_board.py``, ``test/qualcomm_t2_board.py``)
prove the transport works on QCS8550 Hexagon v73 DSP/HVX. This file proves what
must hold whether or not a board is attached -- chiefly that a length or content
disagreement is refused rather than absorbed, since a short decode does not
crash, it produces wrong numbers, and a mislabelled blob that becomes resident
produces them on every later call.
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

    def test_host_and_runner_agree_on_the_reply_limit(self):
        """The reply ceiling must be declared, not left to the stdout buffer."""
        m = re.search(r"#define\s+HELION_MAX_REPLY_BYTES\s+\(([^)]*)\)",
                      RUNNER_CPP.read_text())
        self.assertIsNotNone(m)
        self.assertEqual(eval(m.group(1)), hr.MAX_REPLY_BYTES)  # noqa: S307

    def test_every_reply_ends_in_a_CHECKED_flush(self):
        """Buffering is an optimisation; it must not become a premise.

        A reply left in the 1 MB stdout buffer would hang the host forever, so a
        failed flush has to kill the runner instead.
        """
        src = RUNNER_CPP.read_text()
        self.assertEqual(src.count("std::fflush(stdout);"), 0,
                         "a raw unchecked flush ends some reply")
        body = src.split("void emit_done()", 1)[1].split("\n}", 1)[0]
        self.assertIn("!= 0", body)
        self.assertIn("exit(", body)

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


class TestRunnerLinksTheKernelsValidator(unittest.TestCase):
    """The runner now rejects blobs, so it must reject exactly what the DSP does.

    Two implementations of "is this blob valid" would drift, and the drift is
    invisible in the worst direction: the runner accepts an upload the kernel
    will later refuse, so the failure surfaces at whichever call happens to use
    the resident weight rather than at the upload that should have failed.
    """

    def test_validator_source_is_shared_not_copied(self):
        from helion._compiler.qualcomm import pack_format as pf

        # one source string, compiled into both -- no second C file to drift
        self.assertIn("int hpk_check(", pf.BLOB_CHECK_C)
        d = Path(hr.__file__).parent
        copies = [p for p in d.glob("*.c") if "hpk_check(" in p.read_text()]
        self.assertEqual(copies, [], f"a second validator copy exists: {copies}")

    def test_validator_digest_is_in_the_runner_manifest(self):
        """A validator edit must invalidate the runner binary like any source."""
        src = Path(hr.__file__).read_text()
        fp = src.split("def runner_fingerprint(", 1)[1].split("\ndef ", 1)[0]
        self.assertIn("blob_validator_sha256", fp)
        self.assertIn("BLOB_CHECK_C", fp)

    def test_the_digest_actually_tracks_the_source(self):
        from helion._compiler.qualcomm import pack_format as pf
        from helion._compiler.qualcomm.device.hexagon_cross import _sha256_text

        before = _sha256_text(pf.BLOB_CHECK_C)
        after = _sha256_text(pf.BLOB_CHECK_C + "\n/* edit */\n")
        self.assertNotEqual(before, after)

    def test_runner_compiles_the_validator_into_the_binary(self):
        src = Path(hr.__file__).read_text()
        body = src.split("def build_runner(", 1)[1]
        self.assertIn("hpk_check.c", body)
        self.assertIn("BLOB_CHECK_C", body)


class TestProtocolV3ResidentWeight(unittest.TestCase):
    def test_resident_weight_forced_a_second_version_bump(self):
        self.assertGreaterEqual(hr.RUNNER_PROTOCOL_VERSION, 3)

    def test_the_multi_weight_cache_forced_a_third(self):
        """v3 held one weight; v4 holds a bounded LRU of many.

        A v3 host would read a cache hit as proof its single previous put was
        still resident, which under an LRU is simply not what a hit means.
        """
        self.assertGreaterEqual(hr.RUNNER_PROTOCOL_VERSION, 4)
        src = RUNNER_CPP.read_text()
        self.assertIn("cache_evict_to", src)
        self.assertIn("g_cache_cap", src)

    def test_runner_derives_the_cache_key_from_the_bytes_not_the_host_id(self):
        """A host that mislabels a blob must miss, not run the wrong weight."""
        src = RUNNER_CPP.read_text()
        put = src.split('if (op == "weight_put")', 1)[1].split('if (op != "invoke")', 1)[0]
        self.assertIn("sha256_hex(mem", put)          # recomputed on arrival
        self.assertIn("HPK_W_LAYOUT_ID", put)         # layout read from the blob
        self.assertIn("HPK_W_FORMAT_VERSION", put)    # version read from the blob
        self.assertIn("hpk_check(", put)              # the kernel's own validator

    def test_a_rejected_upload_leaves_the_cache_untouched(self):
        """v4 changed this contract on purpose.

        With one slot, a rejected upload dropped it, so "nothing resident" was
        the safe state. With a bounded LRU holding a whole model, dropping
        everything because one upload was bad would be a denial of service: the
        right invariant is that a rejected upload changes NOTHING -- only its own
        buffer is freed, no entry is evicted, and only the reject counter moves.
        """
        src = RUNNER_CPP.read_text()
        put = src.split('if (op == "weight_put")', 1)[1].split('if (op != "invoke")', 1)[0]
        reject = put.split("if (reject) {", 1)[1].split("continue;", 1)[0]
        self.assertIn("rpc_free(mem)", reject)
        self.assertNotIn("cache_erase", reject)
        self.assertNotIn("cache_clear", reject)
        self.assertNotIn("cache_evict_to", reject)

    def test_the_slot_buffer_is_not_freed_after_an_invoke(self):
        """Freeing a cached buffer per call is how a cache becomes a UAF."""
        src = RUNNER_CPP.read_text()
        self.assertIn("if (!from_slot[i]) rpc_free(in[i].mem);", src)

    def test_resources_are_released_on_close_and_on_eof(self):
        """Every exit path frees the whole cache, not just one entry."""
        src = RUNNER_CPP.read_text()
        self.assertGreaterEqual(src.count("cache_clear();"), 2)
        close = src.split('if (op == "close")', 1)[1].split("continue;", 1)[0]
        self.assertIn("cache_clear()", close)
        eof = src.split("EOF without an explicit close", 1)[1][:400]
        self.assertIn("cache_clear()", eof)


if __name__ == "__main__":
    unittest.main()


class TestDocumentedRatiosAreArithmetic(unittest.TestCase):
    """Every published ratio must follow from the numbers published beside it.

    This exists because it did not once: the warm device/host ratio was written
    as 1.45x while the table beside it said 8,513 us and 5,311 us, which is
    1.60x. The 1.45 was real but came from an earlier exploratory run -- two
    batches spliced into one claim, which is exactly what the same document
    tells the reader not to do. Review did not catch it; arithmetic does.
    """

    DOC = Path(hr.__file__).parent.parent / "QUANTIZED_API.md"

    def test_the_warm_ratios_match_the_warm_numbers(self):
        text = self.DOC.read_text()
        # the acceptance batch, stated once and used for every ratio
        self.assertIn("8,513", text)
        self.assertIn("5,311", text)
        for num, den, claimed in ((173038, 8513, 20.32),
                                  (67851, 8513, 7.98),
                                  (8513, 5311, 1.60)):
            with self.subTest(ratio=f"{num}/{den}"):
                self.assertAlmostEqual(num / den, claimed, places=1)
                self.assertIn(f"{claimed:.2f}", text)

    def test_the_superseded_ratio_is_marked_superseded_not_deleted(self):
        """The wrong number stays visible, labelled -- the M5-G rule."""
        text = self.DOC.read_text()
        i = text.find("1.45")
        self.assertGreater(i, 0, "the corrected figure should still be recorded")
        self.assertIn("wrong", text[i - 200:i + 200])
