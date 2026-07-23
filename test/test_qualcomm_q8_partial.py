"""M5-B host-side contract tests for ``Q8_PARTIAL_U8_V1``.

These run without a board. The board itself is judged by
``test/qualcomm_m5b_board.py``, whose results are recorded in the milestone
report; what is defended here is everything a board run would take for granted:
the reference really computes the documented formula, the status codes are in
the right band and distinguishable, the generated header has not drifted, and --
importantly -- the negative controls are actually different from the kernel they
mutate. A control whose ``.replace()`` silently missed would compile, run, agree,
and be reported as "caught nothing", which reads like a clean result.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import q8_partial as qp
from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device import hexagon_runner as hr

sys.path.insert(0, str(Path(__file__).parent))

import qualcomm_m5b_judge as judge  # noqa: E402
from qualcomm_pack_reference import coord_weight  # noqa: E402

SHAPES = ((1, 256, 64), (1, 512, 128), (4, 2048, 64), (8, 2048, 512))


def _strip_c_comments(src: str) -> str:
    """Drop /* ... */ and // ... so a source scan judges code, not commentary."""
    out, i, n = [], 0, len(src)
    while i < n:
        if src.startswith("/*", i):
            end = src.find("*/", i + 2)
            i = n if end < 0 else end + 2
        elif src.startswith("//", i):
            end = src.find("\n", i)
            i = n if end < 0 else end
        else:
            out.append(src[i])
            i += 1
    return "".join(out)


def _act(m: int, k: int) -> np.ndarray:
    ki = np.arange(k, dtype=np.int64)[None, :]
    mi = np.arange(m, dtype=np.int64)[:, None]
    return (((mi * 131 + ki * 17) ^ (ki >> 3)) % 256).astype(np.uint8)


class TestReference(unittest.TestCase):
    def test_matches_a_literal_triple_loop(self):
        m, k, n = 2, 512, 64
        act, w = _act(m, k), coord_weight(k, n)
        got = qp.reference_partial(act, w)
        for mm, dd, nn in ((0, 0, 0), (1, 1, 63), (1, 0, 17)):
            want = sum(
                int(act[mm, dd * 256 + i]) * int(w[dd * 256 + i, nn])
                for i in range(256)
            )
            self.assertEqual(int(got[mm, dd, nn]), want)

    def test_k_blocks_are_never_merged(self):
        """The defining property of this mode: D is a real output axis."""
        m, k, n = 1, 1024, 64
        act, w = _act(m, k), coord_weight(k, n)
        got = qp.reference_partial(act, w)
        self.assertEqual(got.shape, (m, k // 256, n))
        # zeroing one K-block must change ONLY that block's partial
        w2 = w.copy()
        w2[512:768, :] = 0
        got2 = qp.reference_partial(act, w2)
        np.testing.assert_array_equal(np.flatnonzero((got != got2).any(axis=(0, 2))), [2])

    def test_activation_is_unsigned(self):
        """255 must weigh 255, not -1: the whole u8 x i8 contract hangs on it."""
        k, n = 256, 64
        act = np.full((1, k), 255, dtype=np.uint8)
        w = np.zeros((k, n), dtype=np.int8)
        w[0, 0] = 1
        self.assertEqual(int(qp.reference_partial(act, w)[0, 0, 0]), 255)

    def test_weight_is_signed(self):
        k, n = 256, 64
        act = np.zeros((1, k), dtype=np.uint8)
        act[0, 0] = 1
        w = np.zeros((k, n), dtype=np.int8)
        w[0, 0] = -128
        self.assertEqual(int(qp.reference_partial(act, w)[0, 0, 0]), -128)

    def test_extreme_case_stays_inside_int32(self):
        """The stated bound, asserted rather than trusted."""
        k, n = 256, 64
        act = np.full((1, k), 255, dtype=np.uint8)
        w = np.full((k, n), -128, dtype=np.int8)
        got = qp.reference_partial(act, w)
        self.assertEqual(int(got.min()), 256 * 255 * -128)
        self.assertGreater(int(got.min()), np.iinfo(np.int32).min)
        w = np.full((k, n), 127, dtype=np.int8)
        got = qp.reference_partial(act, w)
        self.assertEqual(int(got.max()), 256 * 255 * 127)
        self.assertLess(int(got.max()), np.iinfo(np.int32).max)

    def test_wrong_dtypes_fail_loud(self):
        with self.assertRaises(ValueError):
            qp.reference_partial(
                np.zeros((1, 256), dtype=np.int8), coord_weight(256, 64)
            )
        with self.assertRaises(ValueError):
            qp.reference_partial(
                np.zeros((1, 256), dtype=np.uint8), np.zeros((256, 64), dtype=np.uint8)
            )


class TestBufferFormulas(unittest.TestCase):
    def test_shapes_and_lengths(self):
        for m, k, n in SHAPES:
            with self.subTest(shape=(m, k, n)):
                d = k // pf.K_BLOCK
                self.assertEqual(qp.partial_shape(m, k, n), (m, d, n))
                self.assertEqual(qp.partial_bytes(m, k, n), m * d * n * 4)
                self.assertEqual(qp.act_bytes(m, k), m * k)


class TestStatusCodes(unittest.TestCase):
    def test_all_in_the_kernel_band(self):
        for rc in qp.KSTAT_NAMES:
            self.assertEqual(abi.rc_band(rc), "kernel_status")

    def test_distinct_from_the_blob_statuses(self):
        """A mode-contract violation and a corrupt blob must be tellable apart."""
        self.assertFalse(set(qp.KSTAT_NAMES) & set(pf.BLOB_STATUS_NAMES))

    def test_mode_is_new_not_a_reuse_of_the_legacy_selector(self):
        self.assertNotEqual(qp.MODE_Q8_PARTIAL_U8_V1, qp.MODE_DEFAULT)


class TestGeneratedHeader(unittest.TestCase):
    def test_checked_in_header_matches_the_python_source(self):
        p = Path(qp.__file__).parent / "device/helion_q8_partial.h"
        self.assertEqual(
            p.read_text(), qp.render_c_header(),
            "helion_q8_partial.h drifted from q8_partial.py -- regenerate it",
        )


class TestKernelSources(unittest.TestCase):
    def test_each_variant_binds_exactly_one_compute_path(self):
        for variant, (fn, _src) in qp.KERNELS.items():
            with self.subTest(variant=variant):
                kernel_c, adapter = judge.variant_sources(variant)
                self.assertIn(fn, adapter)
                for other, (ofn, _o) in qp.KERNELS.items():
                    if other != variant:
                        self.assertNotIn(ofn, kernel_c)
                        self.assertNotIn(ofn, adapter)

    def test_integer_path_contains_no_float_instructions(self):
        """No qf32, no float: the NUMERICS.md envelope must not become reachable
        from here by accident.

        Comments are stripped first -- the kernels *discuss* qf32 in prose to say
        they do not use it, and a scan that cannot tell code from commentary
        fails on its own documentation.
        """
        for variant in qp.KERNELS:
            code = _strip_c_comments(judge.variant_sources(variant)[0])
            for banned in ("qf32", "Q6_Vsf", "Q6_Vqf", "float ", "double "):
                self.assertNotIn(banned, code, f"{variant} code contains {banned}")

    def test_the_float_scan_can_actually_fail(self):
        """The stripper must not have neutered the check it feeds."""
        code = _strip_c_comments("/* qf32 in prose */\nint f(void){ return 0; }\n")
        self.assertNotIn("qf32", code)
        self.assertIn("qf32", _strip_c_comments("int f(void){ float qf32 = 1; }"))

    def test_hvx_variant_uses_vrmpy_and_the_others_do_not(self):
        self.assertIn("vrmpyacc", qp.KERNEL_HVX_C)
        self.assertNotIn("vrmpy", qp.KERNEL_SLOW_C)
        self.assertNotIn("vrmpy", qp.KERNEL_FAST_FAKE_C)

    def test_slow_path_addresses_the_packed_body_directly(self):
        """It must not call an unpack first -- that would hide address bugs."""
        self.assertNotIn("unpack", qp.KERNEL_SLOW_C)
        self.assertIn("flat", qp.KERNEL_SLOW_C)

    def test_adapter_refuses_a_non_empty_in2(self):
        adapter = qp.adapter_c("q8_partial_hvx")
        self.assertIn("in2Len != 0", adapter)
        self.assertIn("HEX_KSTAT_IN2_NOT_EMPTY", adapter)

    def test_adapter_requires_exact_lengths(self):
        adapter = qp.adapter_c("q8_partial_hvx")
        self.assertIn("in0Len != M * K", adapter)
        self.assertIn("out0Len != M * mp.d * N * 4", adapter)

    def test_kernel_does_not_read_scale_or_sumw(self):
        """v1 validates those sections but must not consume them."""
        for variant in qp.KERNELS:
            kernel_c, adapter = judge.variant_sources(variant)
            body = kernel_c.split("int hpk_check", 1)[1].split("\n}\n", 1)[1]
            for banned in ("scale_off", "sumw_off"):
                self.assertNotIn(banned, body, f"{variant} kernel body reads {banned}")
            self.assertNotIn("scale_off", adapter)
            self.assertNotIn("sumw_off", adapter)


class TestNegativeControlsAreReal(unittest.TestCase):
    """A control that silently failed to mutate would agree with the kernel and
    be reported as 'caught nothing' -- which reads like a clean run."""

    def test_every_control_differs_from_the_kernel_it_mutates(self):
        for name, _why, src in judge.NEGATIVE_CONTROLS:
            with self.subTest(control=name):
                self.assertNotEqual(src, qp.KERNEL_HVX_C, f"{name} did not mutate")

    def test_controls_are_distinct_from_each_other(self):
        srcs = [src for _n, _w, src in judge.NEGATIVE_CONTROLS]
        self.assertEqual(len(set(srcs)), len(srcs))

    def test_controls_are_not_in_the_production_module(self):
        prod = Path(qp.__file__).read_text()
        for name, _why, _src in judge.NEGATIVE_CONTROLS:
            self.assertNotIn(f"nc_{name}", prod)
        self.assertNotIn("q8_partial_null", prod)

    def test_each_control_names_a_distinct_failure(self):
        names = [n for n, _w, _s in judge.NEGATIVE_CONTROLS]
        self.assertEqual(sorted(names),
                         ["acc_carry", "drop_kchunk", "lane_swap", "wrong_stride"])


class TestRunnerControlProtocol(unittest.TestCase):
    """The runner JSON is a protocol in its own right, versioned separately."""

    def test_protocol_version_is_not_the_abi_version(self):
        """Two numbers because they move for unrelated reasons: reusing the ABI
        version would either force a spurious ABI bump or hide a protocol change
        behind an unchanged one."""
        self.assertIsInstance(hr.RUNNER_PROTOCOL_VERSION, int)
        src = (Path(hr.__file__).parent / "runner.cpp").read_text()
        self.assertIn(
            f"#define HELION_RUNNER_PROTOCOL_VERSION {hr.RUNNER_PROTOCOL_VERSION}", src
        )
        self.assertIn('\\"protocol_version\\"', src)

    def test_invoke_us_is_optional(self):
        """An ordinary caller must work against a runner that does not report it;
        status["invoke_us"] would raise on a perfectly good run."""
        self.assertIsNone(hr.invoke_us({"rpc_rc": 0}))
        self.assertEqual(hr.invoke_us({"invoke_us": 1234}), 1234.0)

    def test_canary_ok_is_optional(self):
        self.assertIsNone(hr.canary_ok({"rpc_rc": 0}))
        self.assertIs(hr.canary_ok({"canary_ok": 1}), True)
        self.assertIs(hr.canary_ok({"canary_ok": 0}), False)

    def test_helpers_ignore_unknown_fields(self):
        """Forward compatibility: a newer runner may add fields, and a parser
        that rejects unknown keys would read that as corruption."""
        status = {"rpc_rc": 0, "invoke_us": 7, "canary_ok": 1,
                  "a_field_from_the_future": {"nested": [1, 2]}}
        self.assertEqual(hr.invoke_us(status), 7.0)
        self.assertIs(hr.canary_ok(status), True)

    def _invoke_timing_intervals(self, src):
        """Every monotonic invoke-timing window in runner.cpp, as source text.

        Each handler stamps its own ``t0_us``/``invoke_us`` pair around exactly
        the FastRPC call it dispatches; we return one string per window so a
        handler can be checked against ITS OWN interval, not the union."""
        open_m = "const long long t0_us = now_us();"
        close_m = "const long long invoke_us = now_us() - t0_us;"
        spans = []
        pos = 0
        while True:
            i = src.find(open_m, pos)
            if i < 0:
                break
            j = src.index(close_m, i)
            spans.append(src[i:j])
            pos = j + len(close_m)
        return spans

    def test_invoke_us_uses_a_monotonic_clock(self):
        # F-A2.4 note: this assertion was RED at parent 856ef4d2 -- F-A2.2
        # introduced the resident handler (helion_hexagon_run_resident) but the
        # test still recognized only the legacy call name. There are now two
        # independent invoke handlers, each with its own monotonic-timing
        # interval, and each must be verified in its OWN interval so fixing the
        # resident coverage cannot silently drop the legacy regression coverage.
        src = (Path(hr.__file__).parent / "runner.cpp").read_text()
        self.assertIn("CLOCK_MONOTONIC", src)
        intervals = self._invoke_timing_intervals(src)

        # legacy pointer-entry handler: helion_hexagon_run( -- note the resident
        # call is helion_hexagon_run_resident(, so "run(" does not match it.
        legacy = [b for b in intervals if "helion_hexagon_run(" in b]
        self.assertEqual(
            len(legacy), 1,
            "exactly one timing interval must wrap the legacy helion_hexagon_run(")

        # resident FD+descriptor handler: helion_hexagon_run_resident(
        resident = [b for b in intervals if "helion_hexagon_run_resident(" in b]
        self.assertEqual(
            len(resident), 1,
            "exactly one timing interval must wrap helion_hexagon_run_resident(")

        # the two handlers are distinct intervals -- not the same window matched
        # twice by a substring relation.
        self.assertIsNot(legacy[0], resident[0])

        # each interval measures the FastRPC call ONLY -- not push/pull/open.
        for between in (legacy[0], resident[0]):
            for outside in ("adb", "rpcmem_alloc", "fopen", "helion_hexagon_open"):
                self.assertNotIn(outside, between)

    def test_canary_is_beyond_the_declared_length(self):
        """The RPC must still receive the EXACT logical byte count."""
        src = (Path(hr.__file__).parent / "runner.cpp").read_text()
        self.assertIn("int canary_off(int logical) { return logical > 0 ? logical : 1; }", src)
        self.assertIn("alloc_size(out.bytes)", src)
        # the call passes out.bytes, NOT alloc_size(out.bytes)
        self.assertIn("out.mem, out.bytes);", src)
        self.assertEqual(hr.RUNNER_CANARY_BYTES, 64)


class TestMismatchLocator(unittest.TestCase):
    def test_reports_the_first_coordinate_in_m_d_n_order(self):
        want = np.zeros((2, 2, 64), dtype=np.int32)
        got = want.copy()
        got[1, 0, 5] = 7
        self.assertEqual(judge.first_mismatch(got, want), (1, 0, 5))
        self.assertIn("m=1, d=0, n=5", judge.mismatch_report(got, want))

    def test_identical_arrays_report_bit_exact(self):
        a = np.arange(8, dtype=np.int32).reshape(1, 2, 4)
        self.assertIsNone(judge.first_mismatch(a, a.copy()))
        self.assertEqual(judge.mismatch_report(a, a.copy()), "bit-exact")

    def test_earliest_coordinate_wins(self):
        want = np.zeros((2, 2, 4), dtype=np.int32)
        got = want.copy()
        got[1, 1, 3] = 1
        got[0, 1, 2] = 1
        self.assertEqual(judge.first_mismatch(got, want), (0, 1, 2))


class TestExpectedCounts(unittest.TestCase):
    def test_counts_follow_the_shape_formula(self):
        c = judge.expected_counts(8, 2048, 512)
        self.assertEqual(c["k_blocks"], 8)
        self.assertEqual(c["n_tiles"], 8)
        self.assertEqual(c["accumulator_resets"], 8 * 8 * 8)
        self.assertEqual(c["vrmpy_calls"], 8 * 8 * 8 * 128)
        self.assertEqual(c["partials"], 8 * 8 * 512)
        self.assertEqual(c["mac_ops"], 8 * 8 * 512 * 256)

    def test_partial_count_matches_the_output_buffer(self):
        for m, k, n in SHAPES:
            self.assertEqual(
                judge.expected_counts(m, k, n)["partials"] * 4,
                qp.partial_bytes(m, k, n),
            )


if __name__ == "__main__":
    unittest.main()
