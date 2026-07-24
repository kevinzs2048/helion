"""Phase F-A3.10 (integration): the Q8 residency chain runs over the host-side
pool with ZERO physical storage churn in the warm window -- board-free.

The unit suite (``test_qualcomm_hexagon_f_a3_10_resident_pool``) pins the pool
primitive. This suite pins that the ACTUAL dispatched chain uses it: with a pool
attached to the module, the K1 ``pre_bias`` output and the K2 ``final`` output
are acquired from the pool (role-keyed), not freshly ``buffer_alloc``'d, and are
recycled at chain end. Over a 28-chain soak the warm window therefore does
ZERO ``buffer_alloc``/``buffer_release`` and ZERO mmap/munmap, with a constant
high-water and nothing live after close.

It also pins the compatibility contract: with NO pool attached, the chain still
runs exactly as before (``allocator.empty`` per output), so the dispatcher and
every prior F-A3 test are unaffected.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from helion._compiler.qualcomm.device import hexagon_torch as ht
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    HexagonAllocator,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    HexagonDeviceContext,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    HexagonSessionPool,
)
from helion._compiler.qualcomm.device.resident_q8_driver import (
    POOL_ROLES,
    reserve_q8_pool,
    run_q8_residency_chain,
    run_q8_residency_soak,
)

# reuse the faithful off-board runner model + fixture from the F-A3.3 driver suite
from test.test_qualcomm_hexagon_f_a3_3_driver import (  # noqa: E402
    _Q8ResidentRunnerModel,
    _load_fixture,
)

_GOLDEN_Z_SHA = (
    "6c26bf5a9db3bfcdf380d4aec901242301acc86f287779135db1164765cfc00c")


class TestPoolRolesManifest(unittest.TestCase):
    def test_pool_roles_are_distinct_and_named(self):
        # pre_bias and final are the two roles the dispatched chain churns; both
        # must be present and distinct (baseline_temp lives in the perf harness).
        self.assertIn("pre_bias", POOL_ROLES)
        self.assertIn("final", POOL_ROLES)
        self.assertNotEqual(POOL_ROLES["pre_bias"], POOL_ROLES["final"])


class TestChainOverPoolIsBitExact(unittest.TestCase):
    def test_single_chain_over_pool_matches_golden(self):
        session = _Q8ResidentRunnerModel()
        ctx = HexagonDeviceContext(session)
        alloc = HexagonAllocator(ctx)
        pool = HexagonSessionPool(alloc)
        reserve_q8_pool(pool)
        pool.seal()
        ev = run_q8_residency_chain(session, _load_fixture(), pool=pool)
        # the pool-backed chain is still bit-exact vs the frozen golden.
        self.assertEqual(ev["z_output_sha256"], _GOLDEN_Z_SHA)
        # and the two churning outputs came from the pool, not fresh allocs.
        self.assertEqual(ev["pool_acquire_count"], 2)
        self.assertEqual(ev["pool_recycle_count"], 2)


class TestNoPoolIsUnchanged(unittest.TestCase):
    def test_chain_without_pool_still_runs_and_is_bit_exact(self):
        # Compatibility: no pool attached -> allocator.empty per output, exactly
        # as before. Prior F-A3 driver behavior is preserved.
        session = _Q8ResidentRunnerModel()
        ev = run_q8_residency_chain(session, _load_fixture())
        self.assertEqual(ev["z_output_sha256"], _GOLDEN_Z_SHA)
        self.assertEqual(ev["pool_acquire_count"], 0)


class TestTwentyEightChainSoakNoChurn(unittest.TestCase):
    def test_soak_has_zero_physical_churn_in_window(self):
        session = _Q8ResidentRunnerModel()
        ev = run_q8_residency_soak(session, _load_fixture(), n_chains=28)

        # every chain is bit-exact vs the frozen golden.
        self.assertEqual(ev["n_chains"], 28)
        self.assertTrue(ev["all_bitexact"])
        self.assertEqual(ev["distinct_z_shas"], {_GOLDEN_Z_SHA})

        # warm window (after seal, before close): ZERO physical churn.
        self.assertEqual(ev["window_buffer_alloc"], 0)
        self.assertEqual(ev["window_buffer_release"], 0)

        # host-side pool traffic happened, but no miss and constant high-water.
        self.assertEqual(ev["pool_stats"]["n_miss"], 0)
        self.assertEqual(ev["pool_stats"]["n_acquire"], 28 * 2)
        self.assertEqual(ev["pool_stats"]["n_recycle"], 28 * 2)
        self.assertEqual(ev["pool_stats"]["high_water"], len(POOL_ROLES))

        # after close: physical storage / mapping go to zero.
        self.assertEqual(ev["live_after_close"], 0)


if __name__ == "__main__":
    unittest.main()
