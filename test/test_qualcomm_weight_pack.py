"""Judge 1 of the three-judge matmul acceptance: q8x4x2 pack self-consistency.

Two independent checks, because round-trip identity ALONE is not enough -- pack
and unpack can be symmetrically wrong together and still round-trip cleanly
(the same "compare-equal proves both-same, not both-correct" failure mode the
board bit-judge needed an anchor for). So:

* round-trip identity: unpack(pack(w)) == w, bitwise -- pack self-consistency.
* scalar-loop anchor: the vectorized reshape/permute pack equals a literal port
  of the board-validated C pack loop -- anchors the packing to the microkernel's
  ACTUAL expected byte layout, independent of unpack.
"""

from __future__ import annotations

import unittest

import torch

from helion._compiler.qualcomm.weight_pack import HEXKL_Q4X4X2_V2
from helion._compiler.qualcomm.weight_pack import HEXKL_Q8X4X2_V1
from helion._compiler.qualcomm.weight_pack import pack_q4x4x2
from helion._compiler.qualcomm.weight_pack import pack_q8x4x2
from helion._compiler.qualcomm.weight_pack import unpack_q4x4x2
from helion._compiler.qualcomm.weight_pack import unpack_q8x4x2

_BLK = 256


def _scalar_pack(w: torch.Tensor) -> torch.Tensor:
    """Literal port of the standalone C pack loop -- the source of truth.

        Wp[((b*nblk+nb)*kchunk+kc)*128 + lane*4 + j]
            = Wm[(b*BLK+kc*4+j)*N + nb*32+lane]
    """
    k, n = w.shape
    d, nblk, kchunk = k // _BLK, n // 32, _BLK // 4
    out = torch.empty(k * n, dtype=torch.int8)
    for b in range(d):
        for nb in range(nblk):
            t, nb_in = nb // 2, nb % 2  # N-TILE-MAJOR: 64-column tiles, 2 N-blocks each
            for kc in range(kchunk):
                for lane in range(32):
                    for j in range(4):
                        dst = (((t * d + b) * 2 + nb_in) * kchunk + kc) * 128 + lane * 4 + j
                        out[dst] = w[b * _BLK + kc * 4 + j, nb * 32 + lane]
    return out


class TestQ8x4x2Pack(unittest.TestCase):
    def _rand_weight(self, k: int, n: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(k * 1000 + n)
        return torch.randint(-127, 128, (k, n), generator=g, dtype=torch.int8)

    def test_round_trip_identity_single_block(self):
        w = self._rand_weight(256, 64)
        got = unpack_q8x4x2(pack_q8x4x2(w), 256, 64)
        self.assertTrue(torch.equal(got, w))

    def test_round_trip_identity_multi_block(self):
        # K=512 (2 K-blocks) x N=128 (2 tiles): exercises all block indices.
        w = self._rand_weight(512, 128)
        got = unpack_q8x4x2(pack_q8x4x2(w), 512, 128)
        self.assertTrue(torch.equal(got, w))

    def test_vectorized_pack_matches_scalar_c_loop(self):
        # The ANCHOR: the fast reshape/permute must equal the literal C loop, so
        # the packing matches the microkernel's real expectation -- not merely
        # self-consistent with unpack.
        for k, n in [(256, 64), (512, 128)]:
            w = self._rand_weight(k, n)
            self.assertTrue(
                torch.equal(pack_q8x4x2(w), _scalar_pack(w)),
                f"vectorized pack != scalar C loop at K={k} N={n}",
            )

    def test_round_trip_is_not_trivially_identity(self):
        # Non-triviality anchor: pack must actually PERMUTE (a bug that returned
        # the input unchanged would round-trip cleanly). Require pack != flatten.
        w = self._rand_weight(256, 64)
        self.assertFalse(
            torch.equal(pack_q8x4x2(w), w.reshape(-1)),
            "pack is a no-op flatten -- layout not applied",
        )

    def test_shape_contract_is_enforced(self):
        with self.assertRaises(ValueError):
            pack_q8x4x2(torch.zeros((255, 64), dtype=torch.int8))  # K % 256 != 0
        with self.assertRaises(ValueError):
            pack_q8x4x2(torch.zeros((256, 33), dtype=torch.int8))  # N % 32 != 0

    def test_version_is_shared_with_graph_entry(self):
        # pack + graph entry + microkernel preamble must all name the same v1.
        from helion._compiler.qualcomm.matmul_graph_transform import (
            HEXKL_Q8X4X2_V1 as ENTRY_V1,
        )

        self.assertEqual(HEXKL_Q8X4X2_V1, ENTRY_V1)
        self.assertEqual(HEXKL_Q8X4X2_V1, 1)


if __name__ == "__main__":
    unittest.main()


class TestCachedPack(unittest.TestCase):
    """Pack caching (M4 point 2): pack once per weight, re-pack on mutation."""

    def test_same_weight_returns_cached_identity(self):
        from helion._compiler.qualcomm.weight_pack import cached_pack_q8x4x2

        w = torch.randint(-127, 128, (256, 64), dtype=torch.int8)
        p1 = cached_pack_q8x4x2(w)
        p2 = cached_pack_q8x4x2(w)
        self.assertIs(p1, p2)  # cache hit -- not re-packed

    def test_inplace_mutation_invalidates_cache(self):
        from helion._compiler.qualcomm.weight_pack import cached_pack_q8x4x2
        from helion._compiler.qualcomm.weight_pack import unpack_q8x4x2

        w = torch.randint(-127, 128, (256, 64), dtype=torch.int8)
        p1 = cached_pack_q8x4x2(w)
        w[0, 0] = (int(w[0, 0]) + 1) if int(w[0, 0]) < 127 else 0  # in-place bump
        p2 = cached_pack_q8x4x2(w)
        self.assertIsNot(p1, p2)  # version bumped -> re-packed, no stale bytes
        self.assertTrue(torch.equal(unpack_q8x4x2(p2, 256, 64), w))


class TestCacheDataBypass(unittest.TestCase):
    """The .data version-check bypass (note 1): verify mode catches it."""

    def test_data_mutation_missed_in_production_caught_in_verify(self):
        from helion._compiler.qualcomm.weight_pack import cached_pack_q8x4x2
        from helion._compiler.qualcomm.weight_pack import unpack_q8x4x2

        w = torch.randint(-127, 128, (256, 64), dtype=torch.int8)
        p_prod = cached_pack_q8x4x2(w, verify=True)  # prime verify cache
        # a .data write does NOT bump _version -- the documented hole
        w.data[0, 0] = (int(w[0, 0]) + 1) if int(w[0, 0]) < 127 else 0
        # verify mode's fingerprint compare catches the stale packing -> repack
        p_verify = cached_pack_q8x4x2(w, verify=True)
        self.assertIsNot(p_prod, p_verify)
        self.assertTrue(torch.equal(unpack_q8x4x2(p_verify, 256, 64), w))


class TestQ4x4x2Pack(unittest.TestCase):
    """Judge 1 for the v2 (int4) layout: q4x4x2 pack self-consistency.

    Symmetric int4 (Q4_0 contract): logical weight in [-8, 7], stored as a nibble
    0..15 with the -8 midpoint folded into the epilogue. The INDEPENDENT
    computational anchor (the "both-sides-wrong" guard that round-trip alone
    cannot give) is the board judge 3: the emitted microkernel's pack + nibble
    unpack + byte dot-product equals a numpy dot-product bit-exactly.
    """

    def _rand_int4(self, k: int, n: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(k * 1000 + n + 4)
        return torch.randint(-8, 8, (k, n), generator=g, dtype=torch.int8)

    def test_round_trip_identity_single_block(self):
        w = self._rand_int4(256, 64)
        self.assertTrue(torch.equal(unpack_q4x4x2(pack_q4x4x2(w), 256, 64), w))

    def test_round_trip_identity_multi_block(self):
        w = self._rand_int4(512, 128)
        self.assertTrue(torch.equal(unpack_q4x4x2(pack_q4x4x2(w), 512, 128), w))

    def test_packed_is_half_the_bytes(self):
        w = self._rand_int4(256, 64)
        pk = pack_q4x4x2(w)
        self.assertEqual(pk.dtype, torch.uint8)
        self.assertEqual(pk.numel(), 256 * 64 // 2)

    def test_round_trip_is_not_trivially_identity(self):
        w = self._rand_int4(256, 64)
        nib = (w.to(torch.int16) + 8).to(torch.uint8).reshape(-1)
        self.assertFalse(
            torch.equal(pack_q4x4x2(w).reshape(-1), nib[: nib.numel() // 2]),
            "pack is a trivial truncation -- layout not applied",
        )

    def test_symmetric_range_contract_is_enforced(self):
        with self.assertRaises(ValueError):
            pack_q4x4x2(torch.full((256, 32), 8, dtype=torch.int8))  # 8 > 7
        with self.assertRaises(ValueError):
            pack_q4x4x2(torch.full((256, 32), -9, dtype=torch.int8))  # -9 < -8

    def test_shape_contract_is_enforced(self):
        with self.assertRaises(ValueError):
            pack_q4x4x2(torch.zeros((255, 64), dtype=torch.int8))  # K % 256 != 0
        with self.assertRaises(ValueError):
            pack_q4x4x2(torch.zeros((256, 33), dtype=torch.int8))  # N % 32 != 0

    def test_version_tag_is_v2(self):
        self.assertEqual(HEXKL_Q4X4X2_V2, 2)
        self.assertNotEqual(HEXKL_Q4X4X2_V2, HEXKL_Q8X4X2_V1)  # v1/v2 coexist
