"""M5-C host-side contract tests for ``Q4_PARTIAL_U8_V1``.

The board is judged by ``test/qualcomm_m5c_board.py``. What is defended here is
what a board run assumes: that the golden really computes the signed definition
(not the kernel's own route), that the midpoint identity holds, that the seven
negative controls actually differ from the kernel they mutate, and that the two
modes cannot be confused for each other.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import q4_partial as q4
from helion._compiler.qualcomm import q8_partial as q8
from helion._compiler.qualcomm.device import abi

sys.path.insert(0, str(Path(__file__).parent))

import qualcomm_m5c_judge as judge  # noqa: E402
from qualcomm_pack_reference import coord_weight  # noqa: E402
from qualcomm_pack_reference import reference_pack_helion_q4  # noqa: E402
from qualcomm_pack_reference import reference_unpack_helion_q4  # noqa: E402
from test_qualcomm_q8_partial import _strip_c_comments  # noqa: E402

SHAPES = ((1, 256, 64), (1, 512, 128), (4, 2048, 64), (8, 2048, 512))


def _act(m: int, k: int) -> np.ndarray:
    ki = np.arange(k, dtype=np.int64)[None, :]
    mi = np.arange(m, dtype=np.int64)[:, None]
    return (((mi * 131 + ki * 17) ^ (ki >> 3)) % 256).astype(np.uint8)


def _w4(k: int, n: int) -> np.ndarray:
    return np.clip(coord_weight(k, n).astype(np.int16), -8, 7).astype(np.int8)


class TestReference(unittest.TestCase):
    def test_matches_a_literal_signed_triple_loop(self):
        m, k, n = 2, 512, 64
        act, w = _act(m, k), _w4(k, n)
        got = q4.reference_partial(act, w)
        for mm, dd, nn in ((0, 0, 0), (1, 1, 63), (1, 0, 17)):
            want = sum(
                int(act[mm, dd * 256 + i]) * int(w[dd * 256 + i, nn])
                for i in range(256)
            )
            self.assertEqual(int(got[mm, dd, nn]), want)

    def test_the_midpoint_identity_the_kernel_relies_on(self):
        """``SUM a*(e-8) == SUM a*e - 8*SUM a`` -- the whole reason the kernel may
        keep nibbles unsigned and correct once per block."""
        m, k, n = 3, 512, 64
        act, w = _act(m, k), _w4(k, n)
        enc = (w.astype(np.int64) + 8)
        a64 = act.astype(np.int64).reshape(m, k // 256, 256)
        e64 = enc.reshape(k // 256, 256, n)
        encoded = np.einsum("mdk,dkn->mdn", a64, e64)
        corrected = encoded - 8 * q4.reference_actsum(act).astype(np.int64)[:, :, None]
        np.testing.assert_array_equal(corrected, q4.reference_partial(act, w))

    def test_golden_is_not_written_the_kernels_way(self):
        """If the golden also computed encoded-minus-correction, the identity
        above would never be tested -- both sides would share the mistake."""
        src = Path(q4.__file__).read_text()
        body = src.split("def reference_partial", 1)[1].split("\ndef ", 1)[0]
        self.assertNotIn("+ 8", body)
        self.assertNotIn("Q4_MIDPOINT", body)

    def test_actsum_is_per_row_and_per_k_block(self):
        m, k = 3, 1024
        act = _act(m, k)
        s = q4.reference_actsum(act)
        self.assertEqual(s.shape, (m, k // 256))
        for mm in range(m):
            for dd in range(k // 256):
                self.assertEqual(int(s[mm, dd]),
                                 int(act[mm, dd * 256:(dd + 1) * 256].sum()))

    def test_range_anchors(self):
        k, n = 256, 64
        act = np.full((1, k), 255, dtype=np.uint8)
        for val, want in ((7, 256 * 255 * 7), (-8, 256 * 255 * -8)):
            w = np.full((k, n), val, dtype=np.int8)
            got = q4.reference_partial(act, w)
            self.assertEqual(int(got.flat[0]), want)
        self.assertLessEqual(256 * 255 * 8, 522240)
        self.assertLessEqual(256 * 255 * 15, 979200)
        self.assertLess(979200, np.iinfo(np.int32).max)

    def test_out_of_range_weight_fails_loud(self):
        for bad in (8, -9):
            w = np.full((256, 64), bad, dtype=np.int8)
            with self.assertRaises(ValueError):
                q4.reference_partial(np.zeros((1, 256), dtype=np.uint8), w)

    def test_all_sixteen_values_round_trip_through_the_pack(self):
        k, n = 256, 64
        w = ((np.arange(k)[:, None] + np.arange(n)[None, :]) % 16 - 8).astype(np.int8)
        self.assertEqual(np.unique(w).size, 16)
        body = reference_pack_helion_q4(w)
        np.testing.assert_array_equal(reference_unpack_helion_q4(body, k, n), w)


class TestModeSeparation(unittest.TestCase):
    def test_modes_have_distinct_selectors(self):
        self.assertNotEqual(q4.MODE_Q4_PARTIAL_U8_V1, q8.MODE_Q8_PARTIAL_U8_V1)
        self.assertNotEqual(q4.MODE_Q4_PARTIAL_U8_V1, q8.MODE_DEFAULT)

    def test_a_q8_blob_is_refused_by_the_q4_mode_and_vice_versa(self):
        k, n = 512, 128
        w = _w4(k, n)
        sc = torch.zeros(k // pf.K_BLOCK, n)
        b4 = pf.build_blob(torch.from_numpy(w), sc,
                           layout_id=pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1)
        b8 = pf.build_blob(torch.from_numpy(w), sc)
        self.assertEqual(
            pf.validate_blob(b8, k, n, pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1),
            pf.HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED)
        self.assertEqual(
            pf.validate_blob(b4, k, n, pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1),
            pf.HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED)
        self.assertEqual(
            pf.validate_blob(b4, k, n, pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1), 0)

    def test_q4_blob_is_half_the_body(self):
        k, n = 512, 128
        g4 = pf.blob_geometry(pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1, k, n)
        g8 = pf.blob_geometry(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, k, n)
        self.assertEqual(g4.packed_bytes * 2, g8.packed_bytes)
        self.assertEqual(g4.dtype_id, pf.DT_INT4)

    def test_one_shared_blob_validator(self):
        """Two copies is how the host and device drifted apart in M5-Ba."""
        self.assertIs(q4.BLOB_CHECK_C, pf.BLOB_CHECK_C)
        self.assertIs(q8.BLOB_CHECK_C, pf.BLOB_CHECK_C)
        self.assertIn("expect_layout", pf.BLOB_CHECK_C)

    def test_each_adapter_passes_its_own_expected_layout(self):
        self.assertIn("HPK_LAYOUT_HELION_Q4X4X2_KBLOCK_V1",
                      q4.adapter_c("q4_partial_hvx"))
        self.assertIn("HPK_LAYOUT_HELION_Q8X4X2_KBLOCK_V1",
                      q8.adapter_c("q8_partial_hvx"))


class TestStatusCodes(unittest.TestCase):
    def test_shared_mode_statuses_are_one_definition(self):
        self.assertIs(q4.KSTAT_NAMES, pf.MODE_STATUS_NAMES)
        self.assertIs(q8.KSTAT_NAMES, pf.MODE_STATUS_NAMES)

    def test_all_in_the_kernel_band_and_disjoint_from_blob_statuses(self):
        for rc in q4.KSTAT_NAMES:
            self.assertEqual(abi.rc_band(rc), "kernel_status")
        self.assertFalse(set(q4.KSTAT_NAMES) & set(pf.BLOB_STATUS_NAMES))


class TestGeneratedHeader(unittest.TestCase):
    def test_checked_in_header_matches_the_python_source(self):
        p = Path(q4.__file__).parent / "device/helion_q4_partial.h"
        self.assertEqual(p.read_text(), q4.render_c_header())


class TestKernelSources(unittest.TestCase):
    def test_no_float_anywhere(self):
        for variant in q4.KERNELS:
            code = _strip_c_comments(judge.variant_sources(variant)[0])
            for banned in ("qf32", "Q6_Vsf", "Q6_Vqf", "float ", "double "):
                self.assertNotIn(banned, code, f"{variant} code contains {banned}")

    def test_hvx_extracts_nibbles_in_register(self):
        code = _strip_c_comments(q4.KERNEL_HVX_C)
        self.assertIn("Q6_V_vand_VV", code)
        self.assertIn("Q6_Vub_vlsr_VubR", code)
        self.assertIn("vrmpyacc", code)

    def test_hvx_uses_a_logical_not_arithmetic_shift(self):
        """The high nibble is unsigned by construction; an arithmetic shift
        would sign-extend it and silently corrupt every odd K-chunk."""
        code = _strip_c_comments(q4.KERNEL_HVX_C)
        self.assertNotIn("vasr", code.lower())

    def test_hvx_never_materialises_an_unpacked_weight_buffer(self):
        """Halving the streamed bytes is the entire point; unpacking to a buffer
        first would be correct and would defeat it."""
        code = _strip_c_comments(q4.KERNEL_HVX_C)
        for banned in ("malloc", "unpack", "[256]", "[128]", "memset"):
            self.assertNotIn(banned, code)

    def test_correction_applied_once_per_block_to_every_column(self):
        code = _strip_c_comments(q4.KERNEL_HVX_C)
        self.assertEqual(code.count("Q6_Vw_vsub_VwVw"), 2)  # one per accumulator
        self.assertEqual(code.count("8 * actsum"), 1)

    def test_actsum_is_recomputed_inside_the_k_block_loop(self):
        code = _strip_c_comments(q4.KERNEL_HVX_C)
        after_d = code.split("for (int d = 0; d < D; ++d)", 1)[1]
        self.assertIn("actsum += ar[kk]", after_d)

    def test_slow_path_addresses_packed_nibbles_directly(self):
        self.assertNotIn("unpack", q4.KERNEL_SLOW_C)
        self.assertIn(">> 4", q4.KERNEL_SLOW_C)
        self.assertIn("0x0F", q4.KERNEL_SLOW_C)

    def test_each_variant_binds_exactly_one_compute_path(self):
        for variant, (fn, _s) in q4.KERNELS.items():
            kernel_c, adapter = judge.variant_sources(variant)
            self.assertIn(fn, adapter)
            for other, (ofn, _o) in q4.KERNELS.items():
                if other != variant:
                    self.assertNotIn(ofn, adapter)


class TestNegativeControlsAreReal(unittest.TestCase):
    def test_there_are_six_source_controls_plus_one_data_control(self):
        names = sorted(n for n, _w, _s in judge.NEGATIVE_CONTROLS)
        self.assertEqual(names, ["actsum_leak", "double_correction", "nibble_swap",
                                 "no_correction", "parity_vector", "wrong_stride"])

    def test_every_control_actually_mutated(self):
        for name, _why, src in judge.NEGATIVE_CONTROLS:
            with self.subTest(control=name):
                self.assertNotEqual(src, q4.KERNEL_HVX_C, f"{name} did not mutate")

    def test_controls_are_distinct_from_each_other(self):
        srcs = [s for _n, _w, s in judge.NEGATIVE_CONTROLS]
        self.assertEqual(len(set(srcs)), len(srcs))

    def test_controls_never_reach_the_production_module(self):
        prod = Path(q4.__file__).read_text()
        for name, _w, _s in judge.NEGATIVE_CONTROLS:
            self.assertNotIn(f"nc_{name}", prod)
        self.assertNotIn("q4_partial_null", prod)

    def test_no_correction_control_really_drops_the_subtract(self):
        src = dict((n, s) for n, _w, s in judge.NEGATIVE_CONTROLS)["no_correction"]
        self.assertEqual(_strip_c_comments(src).count("Q6_Vw_vsub_VwVw"), 0)

    def test_double_correction_control_really_doubles_it(self):
        src = dict((n, s) for n, _w, s in judge.NEGATIVE_CONTROLS)["double_correction"]
        self.assertEqual(_strip_c_comments(src).count("Q6_Vw_vsub_VwVw"), 4)


class TestCorpusCanFalsifyItsControls(unittest.TestCase):
    """A negative control is only evidence if the DATA can tell it apart.

    The first M5-C board run reported actsum_leak as "not caught". The kernel was
    right; the corpus was degenerate -- ``(m*131 + k*17) mod 256`` is a
    permutation of 0..255 over every 256-run, so every K-block summed to exactly
    32640 and leaking one block's actsum into the next changed nothing. The
    control was unfalsifiable and read as a clean pass.
    """

    def test_activation_sums_differ_across_k_blocks(self):
        import qualcomm_m5c_board as board
        for shape in ((4, 512, 128), (8, 2048, 512)):
            with self.subTest(shape=shape):
                act, _w, _b = board.make_case(*shape)
                s = q4.reference_actsum(act)
                self.assertFalse(
                    bool(np.all(s == s[:, :1])),
                    f"actsum constant across K-blocks {s.tolist()} -- the "
                    f"actsum_leak control cannot fail against this corpus",
                )

    def test_the_degenerate_corpus_really_was_degenerate(self):
        """Pins the diagnosis, so the fix is not mistaken for superstition."""
        k, m = 512, 4
        ki = np.arange(k, dtype=np.int64)[None, :]
        mi = np.arange(m, dtype=np.int64)[:, None]
        old = (((mi * 131 + ki * 17) ^ (ki >> 3)) % 256).astype(np.uint8)
        s = q4.reference_actsum(old)
        self.assertTrue(bool(np.all(s == 32640)))


class TestEvidenceGate(unittest.TestCase):
    def _ev(self, **kw):
        base = {"vrmpy": 4, "vand": 2, "vlsr": 2, "vasr": 0, "vsub": 2,
                "vmemu_loads": 4, "vmemu_stores": 2, "qf32": 0, "qf16": 0,
                "sfadd": 0}
        base.update(kw)
        return base

    def test_a_clean_hvx_build_passes(self):
        self.assertEqual(judge.assert_q4_evidence("hvx", self._ev()), [])

    def test_missing_nibble_ops_are_violations(self):
        self.assertTrue(judge.assert_q4_evidence("hvx", self._ev(vand=0)))
        self.assertTrue(judge.assert_q4_evidence("hvx", self._ev(vlsr=0)))

    def test_arithmetic_shift_is_a_violation(self):
        self.assertTrue(judge.assert_q4_evidence("hvx", self._ev(vasr=1)))

    def test_missing_correction_is_a_violation(self):
        self.assertTrue(judge.assert_q4_evidence("hvx", self._ev(vsub=0)))

    def test_too_many_stores_reads_as_a_materialised_unpack(self):
        self.assertTrue(judge.assert_q4_evidence("hvx", self._ev(vmemu_stores=40)))

    def test_scalar_paths_must_not_contain_vrmpy(self):
        self.assertTrue(judge.assert_q4_evidence("slow", self._ev()))
        self.assertEqual(judge.assert_q4_evidence("slow", self._ev(vrmpy=0)), [])

    def test_float_anywhere_is_a_violation(self):
        self.assertTrue(judge.assert_q4_evidence("hvx", self._ev(qf32=1)))


class TestCounts(unittest.TestCase):
    def test_counts_follow_the_formula(self):
        c = judge.expected_counts(8, 2048, 512)
        self.assertEqual(c["k_blocks"], 8)
        self.assertEqual(c["n_tiles"], 8)
        self.assertEqual(c["actsum_evaluations"], 8 * 8)
        self.assertEqual(c["vrmpy_calls"], 8 * 8 * 8 * 32 * 4)
        self.assertEqual(c["partials"], 8 * 8 * 512)

    def test_q4_issues_the_same_vrmpy_count_as_q8(self):
        """Half the bytes, same MAC count -- the nibble split is free in the
        instruction, not a saving in arithmetic."""
        import qualcomm_m5b_judge as j8
        for m, k, n in SHAPES:
            self.assertEqual(judge.expected_counts(m, k, n)["vrmpy_calls"],
                             j8.expected_counts(m, k, n)["vrmpy_calls"])


if __name__ == "__main__":
    unittest.main()
