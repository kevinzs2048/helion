"""The shared per-RPC VTCM helper, and the build fingerprint that tracks it.

Two claims are pinned here, both host-checkable:

* the helper is the ONLY place the lifecycle is written, it holds no state that
  can outlive an RPC, and every failure exit releases what it acquired;
* a build declares the files it depends on, those files' paths, hashes and ORDER
  are in the manifest, and editing one makes the old object refuse to load --
  while a build that declares nothing keeps exactly the build id it had before
  any of this existed.

What is NOT claimed: that the sequence works on silicon. That is the D1a-1 board
run, and it is the reason this file asserts structure rather than behaviour.
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm.device import hexagon_cross as hx

import qualcomm_m44_judge as judge

DEVICE = hx.device_dir()
HELPER_C = DEVICE / "helion_vtcm.c"
HELPER_H = DEVICE / "helion_vtcm.h"


def _strip_comments(src: str) -> str:
    return re.sub(r"/\*.*?\*/", "", src, flags=re.S)


class _FakeToolchain:
    clang = Path("/nonexistent/hexagon-clang")
    version = "fake 1.0"
    dsp_arch = "v73"


class TestHelperShape(unittest.TestCase):
    def test_helper_files_exist_and_are_one_source_of_truth(self):
        self.assertTrue(HELPER_C.is_file())
        self.assertTrue(HELPER_H.is_file())

    def test_no_static_or_global_state_in_the_helper(self):
        """A lease at file scope would outlive the RPC allowed to deref it."""
        body = _strip_comments(HELPER_C.read_text())
        self.assertNotIn("static", body)
        # Everything at column 0 must be an include, a closing brace, or the
        # start of one of the two function definitions. Anything else at file
        # scope is an object that outlives the call, which is the bug.
        allowed = ("#include", "}", "int helion_vtcm_acquire",
                   "void helion_vtcm_release")
        for ln in body.splitlines():
            if not ln.strip() or ln.startswith((" ", "\t")):
                continue
            self.assertTrue(ln.startswith(allowed), f"file-scope object: {ln!r}")

    def test_the_full_paired_sequence_is_present(self):
        body = _strip_comments(HELPER_C.read_text())
        for call in ("HAP_compute_res_acquire(",
                     "HAP_compute_res_attr_get_vtcm_ptr_v2(",
                     "HAP_compute_res_acquire_cached(",
                     "HAP_compute_res_release_cached(",
                     "HAP_compute_res_release("):
            self.assertIn(call, body, f"missing {call}")

    def test_release_unwinds_in_reverse_order(self):
        body = _strip_comments(HELPER_C.read_text())
        rel = body[body.index("void helion_vtcm_release"):]
        self.assertLess(rel.index("HAP_compute_res_release_cached("),
                        rel.index("HAP_compute_res_release(lease->rctx)"),
                        "cached release must come before the reservation release")

    def test_no_cached_uncached_switch(self):
        """One validated path. A second one would be a second thing to prove."""
        body = _strip_comments(HELPER_C.read_text() + HELPER_H.read_text())
        for word in ("uncached", "use_cached", "cached_mode", "want_cached"):
            self.assertNotIn(word, body)

    def test_every_failure_exit_releases_first(self):
        body = _strip_comments(HELPER_C.read_text())
        acq = body[body.index("int helion_vtcm_acquire"):
                   body.index("void helion_vtcm_release")]
        # every return of a failure status after the reservation is taken is
        # immediately preceded by a release call
        for m in re.finditer(r"return (HEX_KSTAT_VTCM_\w+);", acq):
            code = m.group(1)
            if code in ("HEX_KSTAT_VTCM_BAD_REQUEST",
                        "HEX_KSTAT_VTCM_ACQUIRE_FAILED"):
                continue  # nothing was acquired at that point
            before = acq[:m.start()]
            self.assertIn("helion_vtcm_release(lease);", before[-120:],
                          f"{code} returns without releasing")

    def test_status_codes_are_in_the_kernel_band_and_distinct(self):
        codes = judge.VTCM_STATUS
        self.assertEqual(len(set(codes.values())), len(codes), codes)
        for name, value in codes.items():
            self.assertTrue(1 <= value <= 999, f"{name}={value} is not in 1..999")

    def test_the_probe_calls_the_helper_instead_of_restating_it(self):
        probe = _strip_comments(judge.VTCM_KERNEL)
        self.assertIn("helion_vtcm_acquire(", probe)
        self.assertIn("helion_vtcm_release(", probe)
        self.assertNotIn("HAP_compute_res", probe)
        self.assertIn('#include "helion_vtcm.h"', probe)


class TestBuildFingerprint(unittest.TestCase):
    def _fp(self, **kw):
        return hx.build_fingerprint("kernel", "adapter", _FakeToolchain(), **kw)

    def test_empty_lists_change_nothing(self):
        base = self._fp()
        self.assertEqual(base, self._fp(dependencies=(), support_sources=()))
        self.assertNotIn("dependencies", base)
        self.assertNotIn("support_sources", base)

    def test_declared_files_enter_by_path_hash_and_order(self):
        fp = self._fp(dependencies=[HELPER_H], support_sources=[HELPER_C])
        dep = fp["dependencies"][0]
        self.assertEqual(dep["name"], "helion_vtcm.h")
        self.assertEqual(dep["path"], str(HELPER_H))
        self.assertEqual(len(dep["sha256"]), 64)
        self.assertEqual(fp["support_sources"][0]["name"], "helion_vtcm.c")

    def test_order_is_part_of_the_identity(self):
        a = self._fp(support_sources=[HELPER_C, HELPER_H])
        b = self._fp(support_sources=[HELPER_H, HELPER_C])
        self.assertNotEqual(a["support_sources"], b["support_sources"])

    def test_editing_a_helper_invalidates_the_recorded_manifest(self):
        """The 'old artifact refuses to load' rule, without a board."""
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            helper = d / "helper.c"
            helper.write_text("int helion_vtcm_stub(void){return 0;}\n")
            fp = self._fp(support_sources=[helper])
            so = d / hx.SKEL_SO_NAME
            so.write_bytes(b"fake object")
            fp["so_sha256"] = hx._sha256_file(so)
            (d / hx.MANIFEST_NAME).write_text(json.dumps(fp, indent=2, sort_keys=True))

            # unchanged: loads
            hx.assert_loadable(d, self._fp(support_sources=[helper]))

            helper.write_text("int helion_vtcm_stub(void){return 1;}\n")
            with self.assertRaises(hx.CrossCompileError):
                hx.assert_loadable(d, self._fp(support_sources=[helper]))

    def test_a_declared_file_that_does_not_exist_is_an_error(self):
        with self.assertRaises(hx.CrossCompileError):
            self._fp(dependencies=[DEVICE / "no_such_header.h"])

    def test_the_f32_epilogue_header_is_declared_by_the_fused_builds(self):
        """It was read by every fused kernel and tracked by nothing."""
        import inspect

        from helion._compiler.qualcomm import device_runner as dr

        src = inspect.getsource(dr.HexagonDeviceRunner.build_for)
        self.assertIn("helion_f32_epilogue.h", src)
        self.assertIn("dependencies=", src)


if __name__ == "__main__":
    unittest.main()
