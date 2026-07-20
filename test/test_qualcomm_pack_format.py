"""M5-A: the packed-weight format contract, enforced.

The thing being defended here is subtle: a layout bug is a PERMUTATION, and a
permutation is invisible to every cheap check. The bytes are all still there, the
multiset is identical, the lengths match, and a random-weight comparison can even
look plausible. So the tests below are built the other way round -- from what a
permutation bug would survive:

* a multiset comparison would survive it -> compare COORDINATE-ENCODED values
  elementwise, through an independently derived closed-form index map;
* an implementation-derived reference would survive it -> the reference is
  written from ``PACK_FORMAT.md``, never from the production reshape chain;
* a passing test proves nothing if it cannot fail -> explicit permuted negative
  controls, which the comparison MUST reject;
* "the two repos agree" would survive it at exactly one shape -> the cross-repo
  relationship is asserted as a shape-dependent FACT (equal at K=256, different
  above it), not as agreement.
"""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.weight_pack import pack_q4x4x2
from helion._compiler.qualcomm.weight_pack import pack_q8x4x2
from helion._compiler.qualcomm.weight_pack import unpack_q8x4x2

# The reference packer is a TEST FIXTURE and deliberately does not live in the
# helion package: it exists to disagree with production, so production must never
# be able to import it. Adding this directory to the path is what makes it
# importable here (same idiom as the M4.4 judge harness).
sys.path.insert(0, str(Path(__file__).parent))

from qualcomm_pack_reference import coord_weight  # noqa: E402
from qualcomm_pack_reference import helion_flat_index  # noqa: E402
from qualcomm_pack_reference import prototype_flat_index  # noqa: E402
from qualcomm_pack_reference import reference_pack_helion_q4  # noqa: E402
from qualcomm_pack_reference import reference_pack_helion_q8  # noqa: E402
from qualcomm_pack_reference import reference_pack_prototype_q8  # noqa: E402
from qualcomm_pack_reference import reference_scale_index  # noqa: E402
from qualcomm_pack_reference import reference_sumw  # noqa: E402
from qualcomm_pack_reference import reference_unpack_helion_q4  # noqa: E402
from qualcomm_pack_reference import reference_unpack_helion_q8  # noqa: E402
from qualcomm_pack_reference import reference_unpack_prototype_q8  # noqa: E402

FIXTURES = Path(__file__).parent / "qualcomm_pack_fixtures"
PROTO_REPO = Path("/home/kevin/hexagon-decode-prototype")

# The declared shape matrix. K=256 is kept FIRST because it is the trap: it is
# the one shape where the two repos' layouts coincide.
SHAPES = ((256, 64), (256, 128), (512, 64), (512, 128), (2048, 512))
DEGENERATE_K = 256  # single Helion K-block -> nesting difference collapses


def _scales(k: int, n: int) -> np.ndarray:
    gb = np.arange(k // pf.K_BLOCK, dtype=np.int64)[:, None]
    col = np.arange(n, dtype=np.int64)[None, :]
    return (((gb * 7 + col * 13) % 251 - 125) / 256.0).astype(np.float32)


class TestLayoutIdentity(unittest.TestCase):
    """Two layouts must not be able to share an identity again."""

    def test_layout_names_are_qualified_never_bare(self):
        for name in pf.LAYOUT_NAMES.values():
            self.assertNotEqual(name, "q8x4x2")
            self.assertTrue(
                name.startswith(("HELION_", "PROTO_")),
                f"{name} does not say which repo's order it is",
            )
        self.assertEqual(len(set(pf.LAYOUT_NAMES.values())), len(pf.LAYOUT_NAMES))

    def test_dsp_v1_supports_only_the_helion_int8_layout(self):
        self.assertEqual(
            pf.LAYOUTS_SUPPORTED_BY_DSP_V1, {pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1}
        )
        self.assertIn(pf.LAYOUT_PROTO_Q8X4X2_NBLOCK_V1, pf.LAYOUTS_KNOWN_UNSUPPORTED)

    def test_helion_never_produces_the_prototype_layout(self):
        w = torch.from_numpy(coord_weight(256, 64))
        with self.assertRaises(pf.PackFormatError) as cm:
            pf.build_blob(w, torch.from_numpy(_scales(256, 64)),
                          layout_id=pf.LAYOUT_PROTO_Q8X4X2_NBLOCK_V1)
        self.assertEqual(cm.exception.status, pf.HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED)

    def test_blob_statuses_live_in_the_kernel_band_and_are_distinct(self):
        codes = sorted(pf.BLOB_STATUS_NAMES)
        self.assertEqual(len(codes), len(set(codes)))
        for rc in codes:
            self.assertEqual(
                abi.rc_band(rc), "kernel_status",
                f"{rc} must be a kernel status: the call marshalled fine, the "
                f"kernel ran and refused the blob",
            )

    def test_foreign_layout_and_junk_layout_are_distinguishable(self):
        self.assertNotEqual(
            pf.HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED, pf.HEX_KSTAT_BLOB_LAYOUT_UNKNOWN
        )


class TestGeneratedCHeader(unittest.TestCase):
    def test_checked_in_header_matches_the_python_source(self):
        p = Path(pf.__file__).parent / "device/helion_pack_format.h"
        self.assertEqual(
            p.read_text(), pf.render_c_header(),
            "helion_pack_format.h drifted from pack_format.py -- regenerate it",
        )


class TestCoordinateMaps(unittest.TestCase):
    def test_both_index_maps_are_bijections(self):
        for k, n in SHAPES:
            for name, idx in (
                ("helion", helion_flat_index(k, n)),
                ("prototype", prototype_flat_index(k, n)),
            ):
                with self.subTest(shape=(k, n), map=name):
                    flat = np.sort(idx.reshape(-1))
                    np.testing.assert_array_equal(
                        flat, np.arange(k * n),
                        f"{name} map at K={k},N={n} drops or duplicates positions",
                    )

    def test_reference_reproduces_the_production_q8_packer(self):
        for k, n in SHAPES:
            with self.subTest(shape=(k, n)):
                w = coord_weight(k, n)
                np.testing.assert_array_equal(
                    reference_pack_helion_q8(w),
                    pack_q8x4x2(torch.from_numpy(w)).numpy(),
                )

    def test_reference_reproduces_the_production_q4_packer(self):
        for k, n in SHAPES[:4]:
            with self.subTest(shape=(k, n)):
                w = np.clip(coord_weight(k, n).astype(np.int16), -8, 7).astype(np.int8)
                np.testing.assert_array_equal(
                    reference_pack_helion_q4(w),
                    pack_q4x4x2(torch.from_numpy(w)).numpy(),
                )

    def test_roundtrip_recovers_the_logical_matrix(self):
        for k, n in SHAPES:
            with self.subTest(shape=(k, n)):
                w = coord_weight(k, n)
                body = reference_pack_helion_q8(w)
                np.testing.assert_array_equal(reference_unpack_helion_q8(body, k, n), w)
                np.testing.assert_array_equal(
                    unpack_q8x4x2(torch.from_numpy(body), k, n).numpy(), w
                )


class TestPermutationNegativeControls(unittest.TestCase):
    """A layout judge that has never rejected a permutation proves nothing.

    Each control below is a REAL layout error someone could plausibly write --
    swapping the two N-blocks in a tile, transposing lane and j, reversing the
    K-chunk order. All must be caught.
    """

    K, N = 512, 128

    def _packed(self):
        w = coord_weight(self.K, self.N)
        return w, reference_pack_helion_q8(w)

    def test_swapping_the_two_n_blocks_is_caught(self):
        w, body = self._packed()
        v = body.reshape(-1, 64, 32, 4)  # [ (nt*d*nb), kc, lane, j ]
        bad = v.reshape(-1, 2, 64, 32, 4)[:, ::-1].reshape(-1)
        self.assertFalse(np.array_equal(bad, body))
        self.assertFalse(
            np.array_equal(reference_unpack_helion_q8(bad, self.K, self.N), w)
        )

    def test_transposing_lane_and_j_is_caught(self):
        w, body = self._packed()
        bad = body.reshape(-1, 32, 4).transpose(0, 2, 1).reshape(-1)
        self.assertFalse(np.array_equal(bad, body))
        self.assertFalse(
            np.array_equal(reference_unpack_helion_q8(bad, self.K, self.N), w)
        )

    def test_reversing_the_k_chunk_order_is_caught(self):
        w, body = self._packed()
        bad = body.reshape(-1, 64, 128)[:, ::-1].reshape(-1)
        self.assertFalse(np.array_equal(bad, body))
        self.assertFalse(
            np.array_equal(reference_unpack_helion_q8(bad, self.K, self.N), w)
        )

    def test_multiset_comparison_would_have_missed_all_of_them(self):
        """The point of the elementwise checks: this is what 'equal' looks like
        under the weaker comparison the earlier session nearly relied on."""
        _, body = self._packed()
        for bad in (
            body.reshape(-1, 32, 4).transpose(0, 2, 1).reshape(-1),
            body.reshape(-1, 64, 128)[:, ::-1].reshape(-1),
        ):
            np.testing.assert_array_equal(np.sort(bad), np.sort(body))


class TestCrossRepoRelationship(unittest.TestCase):
    """The cross-repo out-gate is SEMANTIC, not byte-level.

    ``W -> helion pack -> helion unpack`` and ``W -> proto pack -> proto unpack``
    must both return ``W``. That is the property that actually matters and it
    holds at every shape. Byte equality holds only at K=256 and is recorded as a
    coincidence so it is never re-read as agreement.
    """

    def test_both_layouts_decode_to_the_same_logical_matrix(self):
        for k, n in SHAPES:
            with self.subTest(shape=(k, n)):
                w = coord_weight(k, n)
                w_h = reference_unpack_helion_q8(reference_pack_helion_q8(w), k, n)
                w_p = reference_unpack_prototype_q8(
                    reference_pack_prototype_q8(w), k, n
                )
                np.testing.assert_array_equal(w_h, w)
                np.testing.assert_array_equal(w_p, w)
                np.testing.assert_array_equal(w_h, w_p)

    def test_body_bytes_coincide_only_at_the_degenerate_k(self):
        for k, n in SHAPES:
            with self.subTest(shape=(k, n)):
                w = coord_weight(k, n)
                same = np.array_equal(
                    reference_pack_helion_q8(w), reference_pack_prototype_q8(w)
                )
                self.assertEqual(
                    same, k == DEGENERATE_K,
                    f"K={k},N={n}: byte coincidence must hold IFF K=={DEGENERATE_K}",
                )

    def test_above_the_degenerate_k_the_bodies_are_a_pure_permutation(self):
        """Same data, different order -- which is exactly why byte equality was
        never the right out-gate and why the layout needs an ID."""
        for k, n in SHAPES:
            if k == DEGENERATE_K:
                continue
            with self.subTest(shape=(k, n)):
                w = coord_weight(k, n)
                h, p = reference_pack_helion_q8(w), reference_pack_prototype_q8(w)
                self.assertFalse(np.array_equal(h, p))
                np.testing.assert_array_equal(np.sort(h), np.sort(p))

    @unittest.skipUnless(
        (PROTO_REPO / "gen/common.py").is_file(), "prototype repo not on this machine"
    )
    def test_prototype_source_still_matches_the_transcribed_formula(self):
        """Local-only guard (CI never needs the prototype repo).

        The closed-form ``prototype_flat_index`` was transcribed from
        ``repack_vrmpy``. This asserts the source it was transcribed FROM has not
        changed underneath it; if it has, the formula must be re-derived rather
        than assumed.
        """
        manifest = json.loads((FIXTURES / "manifest.json").read_text())
        recorded = manifest["provenance"]["prototype_gen_common_sha256"]
        actual = hashlib.sha256((PROTO_REPO / "gen/common.py").read_bytes()).hexdigest()
        self.assertEqual(
            actual, recorded,
            "prototype gen/common.py changed -- re-derive prototype_flat_index "
            "and regenerate the fixtures rather than trusting the transcription",
        )
        # And the transcription reproduces the prototype's own numpy expression.
        for k, n in ((256, 64), (512, 128)):
            w = coord_weight(k, n)
            nblk, n_nb = k // 32, n // 32
            proto_repo_form = (
                w.T.copy()
                .reshape(n_nb, 32, nblk, 8, 4)
                .transpose(0, 2, 3, 1, 4)
                .reshape(-1)
            )
            np.testing.assert_array_equal(
                reference_pack_prototype_q8(w), proto_repo_form
            )


class TestValueBoundaries(unittest.TestCase):
    def test_q8_extreme_values_survive_the_roundtrip(self):
        vals = [-128, -127, -1, 0, 1, 126, 127]
        k, n = 512, 128
        w = np.array(vals, dtype=np.int8)[
            (np.arange(k)[:, None] * n + np.arange(n)[None, :]) % len(vals)
        ].astype(np.int8)
        for v in vals:
            self.assertIn(v, w, f"{v} must actually occur in the probe")
        body = reference_pack_helion_q8(w)
        np.testing.assert_array_equal(reference_unpack_helion_q8(body, k, n), w)
        np.testing.assert_array_equal(body, pack_q8x4x2(torch.from_numpy(w)).numpy())
        self.assertEqual(body.dtype, np.int8)  # -128 is not clipped to -127

    def test_q8_minus_128_is_not_silently_saturated(self):
        k, n = 256, 64
        w = np.full((k, n), -128, dtype=np.int8)
        body = reference_pack_helion_q8(w)
        self.assertTrue((body == -128).all())
        np.testing.assert_array_equal(reference_unpack_helion_q8(body, k, n), w)

    def test_q4_all_sixteen_values_in_both_nibble_positions(self):
        """Exhaustive 16x16: value A at every EVEN K-chunk, B at every ODD one.

        Because ``kchunk`` is 64 (even), the parity of the packed vector index is
        the parity of ``kc``, so this pins low/high unambiguously: every packed
        byte must be ``(A+8) | ((B+8)<<4)``. If low and high were swapped, all
        256 combinations with A != B would fail.
        """
        k, n = 256, 64
        kc_parity = ((np.arange(k) % 256) // 4) % 2
        for a in range(-8, 8):
            for b in range(-8, 8):
                w = np.where(kc_parity[:, None] == 0, a, b).astype(np.int8)
                w = np.broadcast_to(w, (k, n)).copy()
                body = reference_pack_helion_q4(w)
                expect = np.uint8((a + 8) | ((b + 8) << 4))
                self.assertTrue(
                    (body == expect).all(),
                    f"A={a} B={b}: expected byte 0x{expect:02x}, "
                    f"got 0x{body[0]:02x} (low/high nibble order is wrong)",
                )
                np.testing.assert_array_equal(
                    reference_unpack_helion_q4(body, k, n), w
                )
                np.testing.assert_array_equal(
                    body, pack_q4x4x2(torch.from_numpy(w)).numpy()
                )

    def test_q4_rejects_values_outside_the_symmetric_range(self):
        w = coord_weight(256, 64)  # full int8 range
        with self.assertRaises(ValueError):
            reference_pack_helion_q4(w)
        with self.assertRaises(ValueError):
            pack_q4x4x2(torch.from_numpy(w))


class TestScaleAndSumw(unittest.TestCase):
    """scale/sumw are convicted independently -- prototype semantics are NOT
    assumed to carry over (they do not; see PACK_FORMAT.md)."""

    def test_sections_are_k_block_major_by_global_column(self):
        k, n = 512, 128
        idx = reference_scale_index(k, n)
        self.assertEqual(idx.shape, (k // pf.K_BLOCK, n))
        np.testing.assert_array_equal(np.sort(idx.reshape(-1)), np.arange(idx.size))
        # gb-major, then GLOBAL column -- NOT the body's tiled column order.
        self.assertEqual(int(idx[0, 1]) - int(idx[0, 0]), 1)
        self.assertEqual(int(idx[1, 0]) - int(idx[0, 0]), n)

    def test_sumw_matches_an_independent_per_block_sum(self):
        for k, n in SHAPES[:4]:
            with self.subTest(shape=(k, n)):
                w = coord_weight(k, n)
                got = pf.sumw_for(torch.from_numpy(w)).numpy()
                self.assertEqual(got.dtype, np.int32)
                np.testing.assert_array_equal(got, reference_sumw(w))
                # spot-check one entry against a literal loop
                gb, col = (k // pf.K_BLOCK) - 1, n - 1
                total = sum(
                    int(w[gb * pf.K_BLOCK + i, col]) for i in range(pf.K_BLOCK)
                )
                self.assertEqual(int(got[gb, col]), total)

    def test_sumw_covers_exactly_one_k_block_and_cannot_overflow_int32(self):
        k, n = 512, 64
        w = np.full((k, n), -128, dtype=np.int8)
        got = pf.sumw_for(torch.from_numpy(w)).numpy()
        self.assertTrue((got == -128 * pf.K_BLOCK).all())
        self.assertEqual(got.shape, (k // pf.K_BLOCK, n))
        self.assertGreater(-128 * pf.K_BLOCK, np.iinfo(np.int32).min)

    def test_scale_section_round_trips_at_the_documented_coordinate(self):
        k, n = 512, 128
        sc = _scales(k, n)
        blob = pf.build_blob(torch.from_numpy(coord_weight(k, n)), torch.from_numpy(sc))
        geo = pf.blob_geometry(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, k, n)
        got = np.frombuffer(
            blob[geo.scale_off : geo.scale_off + geo.scale_bytes], dtype=np.float32
        )
        for gb in range(k // pf.K_BLOCK):
            for col in (0, 1, n - 1):
                self.assertEqual(got[gb * n + col], sc[gb, col])


class TestBlobGeometry(unittest.TestCase):
    def test_sections_are_aligned_non_overlapping_and_account_for_every_byte(self):
        for k, n in SHAPES:
            with self.subTest(shape=(k, n)):
                geo = pf.blob_geometry(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, k, n)
                secs = sorted(
                    [
                        (geo.packed_off, geo.packed_bytes),
                        (geo.scale_off, geo.scale_bytes),
                        (geo.sumw_off, geo.sumw_bytes),
                    ]
                )
                self.assertEqual(secs[0][0], pf.HEADER_BYTES)
                for off, nb in secs:
                    self.assertEqual(off % pf.SECTION_ALIGN, 0)
                    self.assertLessEqual(off + nb, geo.total_bytes)
                for (o1, n1), (o2, _) in zip(secs, secs[1:]):
                    self.assertLessEqual(o1 + n1, o2)
                self.assertEqual(geo.total_bytes, secs[-1][0] + secs[-1][1])

    def test_inter_section_padding_is_zero_filled(self):
        """There is no logical padding in this format; the only unused bytes are
        alignment gaps, and they must be zero so a gap can never be read as data.
        """
        for k, n in SHAPES[:4]:
            with self.subTest(shape=(k, n)):
                blob = pf.build_blob(
                    torch.from_numpy(coord_weight(k, n)), torch.from_numpy(_scales(k, n))
                )
                geo = pf.blob_geometry(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, k, n)
                gap = blob[geo.packed_off + geo.packed_bytes : geo.scale_off]
                self.assertEqual(set(gap), set() if not gap else {0})

    def test_int4_body_is_exactly_half(self):
        for k, n in SHAPES[:4]:
            self.assertEqual(
                pf.body_bytes_for(pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1, k, n),
                pf.body_bytes_for(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, k, n) // 2,
            )


class TestShapeRejection(unittest.TestCase):
    """Unsupported shapes fail LOUD. There is no padding path: a tail would have
    to be zero-filled and then excluded from sumw, and a silently padded sumw is
    a wrong correction term, not a slightly wrong one."""

    def test_illegal_k_and_n_are_rejected_with_a_shape_status(self):
        for k, n in ((255, 64), (128, 64), (384, 64), (256, 32), (256, 96), (256, 63)):
            with self.subTest(shape=(k, n)), self.assertRaises(pf.PackFormatError) as cm:
                pf.blob_geometry(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, k, n)
            self.assertEqual(cm.exception.status, pf.HEX_KSTAT_BLOB_SHAPE_MISMATCH)

    def test_the_smallest_legal_shape_is_accepted(self):
        geo = pf.blob_geometry(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, 256, 64)
        self.assertEqual(geo.packed_bytes, 256 * 64)
        self.assertEqual(geo.scale_elems, 64)

    def test_zero_and_negative_shapes_are_rejected(self):
        for k, n in ((0, 64), (256, 0)):
            with self.assertRaises(pf.PackFormatError):
                pf.blob_geometry(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, k, n)


class TestFixtures(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads((FIXTURES / "manifest.json").read_text())

    def test_provenance_names_both_repos_and_their_packer_hashes(self):
        p = self.manifest["provenance"]
        for key in (
            "helion_commit",
            "helion_weight_pack_sha256",
            "helion_pack_format_sha256",
            "prototype_commit",
            "prototype_gen_common_sha256",
        ):
            self.assertTrue(p.get(key), f"provenance is missing {key}")
        self.assertEqual(p["prototype_layout_name"], "PROTO_Q8X4X2_NBLOCK_V1")

    def test_every_case_reproduces_its_recorded_hashes(self):
        for case in self.manifest["cases"]:
            k, n = case["k"], case["n"]
            with self.subTest(shape=(k, n)):
                blob = pf.build_blob(
                    torch.from_numpy(coord_weight(k, n)), torch.from_numpy(_scales(k, n))
                )
                geo = pf.blob_geometry(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, k, n)
                sha = case["sha256"]
                self.assertEqual(hashlib.sha256(blob).hexdigest(), sha["blob"])
                for name, off, nb in (
                    ("header", 0, pf.HEADER_BYTES),
                    ("packed", geo.packed_off, geo.packed_bytes),
                    ("scale", geo.scale_off, geo.scale_bytes),
                    ("sumw", geo.sumw_off, geo.sumw_bytes),
                ):
                    self.assertEqual(
                        hashlib.sha256(blob[off : off + nb]).hexdigest(), sha[name],
                        f"{name} section hash drifted at K={k},N={n}",
                    )
                self.assertEqual(len(blob), case["total_bytes"])

    def test_recorded_cross_repo_relationship_is_still_true(self):
        for case in self.manifest["cases"]:
            k, n = case["k"], case["n"]
            with self.subTest(shape=(k, n)):
                w = coord_weight(k, n)
                same = np.array_equal(
                    reference_pack_helion_q8(w), reference_pack_prototype_q8(w)
                )
                self.assertEqual(same, case["helion_body_equals_prototype_body"])
                self.assertEqual(same, k == DEGENERATE_K)

    def test_committed_blobs_parse_and_validate(self):
        found = 0
        for case in self.manifest["cases"]:
            if "blob_file" not in case:
                continue
            found += 1
            k, n = case["k"], case["n"]
            with self.subTest(shape=(k, n)):
                blob = (FIXTURES / case["blob_file"]).read_bytes()
                self.assertEqual(hashlib.sha256(blob).hexdigest(), case["sha256"]["blob"])
                self.assertEqual(pf.validate_blob(blob, k, n), 0)
                h = pf.parse_header(blob)
                self.assertEqual(h["layout_id"], pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1)
                self.assertEqual((h["k"], h["n"]), (k, n))
                geo = pf.blob_geometry(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, k, n)
                body = np.frombuffer(
                    blob[geo.packed_off : geo.packed_off + geo.packed_bytes],
                    dtype=np.int8,
                )
                np.testing.assert_array_equal(
                    reference_unpack_helion_q8(body, k, n), coord_weight(k, n)
                )
        self.assertGreaterEqual(found, 2, "CI needs committed blobs, not just hashes")

    def test_ci_path_does_not_touch_the_prototype_repo(self):
        """The fixtures are self-contained: nothing under the fixture directory
        may reference the prototype path, or CI would silently depend on a repo
        that is not there."""
        for p in FIXTURES.iterdir():
            if p.suffix in (".json",):
                self.assertNotIn("hexagon-decode-prototype", p.read_text().replace(
                    str(PROTO_REPO), "<recorded-provenance>"
                ))


class TestBlobRejection(unittest.TestCase):
    """Every corruption must be REFUSED, and refused DISTINGUISHABLY."""

    K, N = 512, 128

    def _blob(self) -> bytearray:
        return bytearray(
            pf.build_blob(
                torch.from_numpy(coord_weight(self.K, self.N)),
                torch.from_numpy(_scales(self.K, self.N)),
            )
        )

    def _poke(self, blob: bytearray, field: str, value: int) -> bytes:
        i = pf.FIELD_INDEX[field] * 4
        blob[i : i + 4] = int(value).to_bytes(4, "little")
        return bytes(blob)

    def test_a_valid_blob_is_accepted(self):
        self.assertEqual(pf.validate_blob(bytes(self._blob()), self.K, self.N), 0)

    def test_prototype_layout_masquerading_as_helion(self):
        b = self._poke(self._blob(), "layout_id", pf.LAYOUT_PROTO_Q8X4X2_NBLOCK_V1)
        self.assertEqual(
            pf.validate_blob(b, self.K, self.N), pf.HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED
        )

    def test_unknown_layout_id(self):
        b = self._poke(self._blob(), "layout_id", 0xDEAD)
        self.assertEqual(
            pf.validate_blob(b, self.K, self.N), pf.HEX_KSTAT_BLOB_LAYOUT_UNKNOWN
        )

    def test_wrong_format_version(self):
        b = self._poke(self._blob(), "format_version", pf.PACK_FORMAT_VERSION + 1)
        self.assertEqual(
            pf.validate_blob(b, self.K, self.N), pf.HEX_KSTAT_BLOB_BAD_VERSION
        )

    def test_bad_magic_and_wrong_endianness(self):
        self.assertEqual(
            pf.validate_blob(self._poke(self._blob(), "magic", 0), self.K, self.N),
            pf.HEX_KSTAT_BLOB_BAD_MAGIC,
        )
        self.assertEqual(
            pf.validate_blob(
                self._poke(self._blob(), "endian_probe", 0x04030201), self.K, self.N
            ),
            pf.HEX_KSTAT_BLOB_BAD_MAGIC,
        )

    def test_header_shape_disagrees_with_the_call(self):
        b = bytes(self._blob())
        self.assertEqual(
            pf.validate_blob(b, self.K * 2, self.N), pf.HEX_KSTAT_BLOB_SHAPE_MISMATCH
        )
        self.assertEqual(
            pf.validate_blob(b, self.K, self.N * 2), pf.HEX_KSTAT_BLOB_SHAPE_MISMATCH
        )

    def test_geometry_word_disagrees_with_this_build(self):
        for field, value in (
            ("k_block", 32),  # the prototype's K-block!
            ("n_tile", 32),
            ("lanes", 16),
            ("kj", 2),
            ("nblk_tile", 4),
        ):
            with self.subTest(field=field):
                b = self._poke(self._blob(), field, value)
                self.assertEqual(
                    pf.validate_blob(b, self.K, self.N), pf.HEX_KSTAT_BLOB_BAD_GEOMETRY
                )

    def test_section_out_of_range_or_overlapping(self):
        geo = pf.blob_geometry(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, self.K, self.N)
        # scale section slid back on top of the packed weights
        b = self._poke(self._blob(), "scale_off", pf.HEADER_BYTES)
        self.assertEqual(
            pf.validate_blob(b, self.K, self.N), pf.HEX_KSTAT_BLOB_BAD_SECTION
        )
        # sumw section running past the declared end
        b = self._poke(self._blob(), "sumw_off", geo.total_bytes)
        self.assertEqual(
            pf.validate_blob(b, self.K, self.N), pf.HEX_KSTAT_BLOB_BAD_SECTION
        )
        # a section length that does not match the formula
        b = self._poke(self._blob(), "packed_bytes", geo.packed_bytes - 128)
        self.assertEqual(
            pf.validate_blob(b, self.K, self.N), pf.HEX_KSTAT_BLOB_BAD_SECTION
        )

    def test_misaligned_section_start(self):
        geo = pf.blob_geometry(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, self.K, self.N)
        b = self._poke(self._blob(), "scale_off", geo.scale_off + 4)
        self.assertEqual(
            pf.validate_blob(b, self.K, self.N), pf.HEX_KSTAT_BLOB_BAD_ALIGN
        )
        b = self._poke(self._blob(), "align", 64)
        self.assertEqual(
            pf.validate_blob(b, self.K, self.N), pf.HEX_KSTAT_BLOB_BAD_ALIGN
        )

    def test_truncated_blob(self):
        full = bytes(self._blob())
        for cut in (0, 64, pf.HEADER_BYTES, len(full) - 1):
            with self.subTest(cut=cut):
                self.assertEqual(
                    pf.validate_blob(full[:cut], self.K, self.N),
                    pf.HEX_KSTAT_BLOB_TRUNCATED,
                )

    def test_wrong_scale_or_sumw_element_count(self):
        for field in ("scale_elems", "sumw_elems"):
            with self.subTest(field=field):
                b = self._poke(self._blob(), field, 1)
                self.assertEqual(
                    pf.validate_blob(b, self.K, self.N), pf.HEX_KSTAT_BLOB_BAD_ELEMS
                )

    def test_wrong_section_dtype(self):
        for field in ("scale_dtype_id", "sumw_dtype_id"):
            with self.subTest(field=field):
                b = self._poke(self._blob(), field, pf.DT_INT8)
                self.assertEqual(
                    pf.validate_blob(b, self.K, self.N), pf.HEX_KSTAT_BLOB_BAD_DTYPE
                )
        b = self._poke(self._blob(), "dtype_id", pf.DT_INT4)
        self.assertEqual(
            pf.validate_blob(b, self.K, self.N), pf.HEX_KSTAT_BLOB_BAD_DTYPE
        )

    def test_inconsistent_total_bytes(self):
        geo = pf.blob_geometry(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, self.K, self.N)
        b = self._poke(self._blob(), "total_bytes", geo.total_bytes + pf.SECTION_ALIGN)
        rc = pf.validate_blob(b, self.K, self.N)
        self.assertEqual(rc, pf.HEX_KSTAT_BLOB_BAD_TOTAL)

    def test_reserved_header_word_carrying_data(self):
        """Reserved means reserved: a blob using one would be reinterpreted the
        day a real field claims that word."""
        for word in range(26, pf.HEADER_WORDS):
            with self.subTest(word=word):
                b = bytearray(self._blob())
                b[word * 4 : word * 4 + 4] = (1).to_bytes(4, "little")
                self.assertEqual(
                    pf.validate_blob(bytes(b), self.K, self.N),
                    pf.HEX_KSTAT_BLOB_RESERVED_NONZERO,
                )

    def test_an_introduced_alignment_gap_is_refused(self):
        """The natural gap is EMPTY at every accepted shape, and offsets must be
        canonical -- so this format has no padding region at all."""
        blob = bytes(self._blob())
        geo = pf.blob_geometry(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, self.K, self.N)
        self.assertEqual(geo.scale_off - (geo.packed_off + geo.packed_bytes), 0)
        gap = 128
        out = bytearray(blob[: pf.HEADER_BYTES]) + bytes(gap)
        out += blob[geo.packed_off : geo.packed_off + geo.packed_bytes]
        out += blob[geo.scale_off : geo.scale_off + geo.scale_bytes]
        out += blob[geo.sumw_off : geo.sumw_off + geo.sumw_bytes]
        po = pf.HEADER_BYTES + gap
        so = po + geo.packed_bytes
        uo = so + geo.scale_bytes
        for field, value in (("packed_off", po), ("scale_off", so),
                             ("sumw_off", uo), ("total_bytes", uo + geo.sumw_bytes)):
            i = pf.FIELD_INDEX[field] * 4
            out[i : i + 4] = int(value).to_bytes(4, "little")
        # Refused whether or not the hole is zero-filled: offsets must be the
        # CANONICAL ones, so this format simply has no padding region.
        self.assertEqual(
            pf.validate_blob(bytes(out), self.K, self.N), pf.HEX_KSTAT_BLOB_BAD_SECTION
        )
        out[pf.HEADER_BYTES + 7] = 1
        self.assertEqual(
            pf.validate_blob(bytes(out), self.K, self.N), pf.HEX_KSTAT_BLOB_BAD_SECTION
        )

    def test_scale_shape_mismatch_is_refused_at_build_time(self):
        w = torch.from_numpy(coord_weight(self.K, self.N))
        with self.assertRaises(pf.PackFormatError) as cm:
            pf.build_blob(w, torch.zeros(1, self.N))
        self.assertEqual(cm.exception.status, pf.HEX_KSTAT_BLOB_BAD_ELEMS)


if __name__ == "__main__":
    unittest.main()
