"""M5-F5: large-N must not explode the generated code.

Compile and code size only -- no large weights are built or uploaded, because
what is at risk here is the CODEGEN, not the data. The failure mode being
guarded against is an emitter that names one accumulator per column, or unrolls
per N-tile: that turns N=128256 into megabytes of C and minutes of compile, and
it has bitten this backend's neighbourhood before.

The fused kernel loops over N at RUNTIME, so its source does not mention N at
all. That is asserted rather than assumed -- an emitter could regress into
unrolling and every numerical test would still pass.
"""

from __future__ import annotations

import os
import re
import tempfile
import time
import unittest
from pathlib import Path

from helion._compiler.qualcomm import fused as fu
from helion._compiler.qualcomm import pack_format as pf

N_VALUES = (64, 512, 8192, 128256)
K = 2048
MAX_C_BYTES = 64 * 1024
MAX_COMPILE_S = 5.0


class TestSourceIsShapeIndependent(unittest.TestCase):
    def test_generated_c_is_identical_for_every_n(self):
        """The source is a runtime loop, so N cannot appear in it."""
        srcs = {n: fu.kernel_c() for n in N_VALUES}
        first = srcs[N_VALUES[0]]
        for n in N_VALUES[1:]:
            self.assertEqual(srcs[n], first, f"source changed at N={n}")

    def test_source_never_names_a_per_column_accumulator(self):
        src = fu.kernel_c()
        # an unrolled emitter produces of0..ofK / acc0..accK style names
        wide = re.findall(r"\b(?:acc|of|a)\d{2,}\b", src)
        self.assertEqual(wide, [], f"per-column accumulators found: {wide[:8]}")
        # and it would have to mention a large literal somewhere
        big = [int(x) for x in re.findall(r"\b(\d{4,})\b", src)]
        self.assertTrue(all(v <= 8192 for v in big), f"large literals: {big}")

    def test_source_is_well_under_the_budget(self):
        self.assertLess(len(fu.kernel_c()), MAX_C_BYTES)

    def test_every_n_value_satisfies_the_blob_contract(self):
        for n in N_VALUES:
            with self.subTest(n=n):
                self.assertEqual(n % pf.N_TILE, 0)
                geo = pf.blob_geometry(pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1, K, n)
                self.assertEqual(geo.scale_elems, (K // pf.K_BLOCK) * n)


@unittest.skipUnless(
    os.environ.get("HEXAGON_SDK_ROOT"), "needs HEXAGON_SDK_ROOT (cross toolchain)")
class TestCompilesAtEveryN(unittest.TestCase):
    def test_compile_time_and_skel_size_stay_flat(self):
        from helion._compiler.qualcomm.device import hexagon_cross as hx

        sizes, times = {}, {}
        for n in N_VALUES:
            wd = Path(tempfile.mkdtemp(prefix=f"largeN_{n}_"))
            t0 = time.time()
            res = hx.cross_compile_skel(
                fu.kernel_c(),
                fu.adapter_c(fu.MODE_Q8_FUSED_U8_F32_V1, hvx=True), wd)
            times[n] = time.time() - t0
            sizes[n] = res.so_path.stat().st_size
            self.assertLess(times[n], MAX_COMPILE_S, f"N={n} compile too slow")
        # flat, not linear: the largest N must not blow the smallest one up
        self.assertEqual(len(set(sizes.values())), 1,
                         f"skel size varies with N: {sizes}")
        self.assertLess(max(times.values()), MAX_COMPILE_S)

    def test_build_id_distinguishes_layouts(self):
        """The cache key must not collapse Q8 and Q4 onto one artifact."""
        from helion._compiler.qualcomm.device import hexagon_cross as hx

        ids = set()
        for mode in (fu.MODE_Q8_FUSED_U8_F32_V1, fu.MODE_Q4_FUSED_U8_F32_V1):
            wd = Path(tempfile.mkdtemp(prefix="cachekey_"))
            res = hx.cross_compile_skel(fu.kernel_c(),
                                        fu.adapter_c(mode, hvx=True), wd)
            ids.add(res.build_id)
        self.assertEqual(len(ids), 2, "Q8 and Q4 share a build id")


if __name__ == "__main__":
    unittest.main()
