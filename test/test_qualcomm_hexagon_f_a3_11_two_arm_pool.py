"""Phase F-A3.11 (integration): the ACTUAL two-arm perf schedule runs over the
host-side pool with ZERO physical storage churn -- board-free.

F-B4.8 accepted the pool primitive but found the production wiring pooled only
the two dispatched OUTPUTS (``pre_bias`` / ``final``). The real perf harness has
two arms per measurement:

* the **resident arm** (A): K1 -> resident pre_bias -> K2 reads it BY REFERENCE
  -> final; and
* the **host-roundtrip baseline arm** (B): K1 -> pre_bias, pull it to the host,
  re-upload into a scratch buffer, K2 reads THAT -> final.

Both arms also open on a per-arm activation H2D. So a faithful soak churns FOUR
roles per measurement, not two: ``activation_envelope`` (both arms, filled via
``buffer_copy_h2d`` INTO a pooled slot -- never ``copy_from_host``, which would
allocate), ``pre_bias`` (both arms), ``final`` (both arms), and
``host_roundtrip_temp`` (baseline arm only). This suite pins that ALL FOUR come
from the sealed pool: over a 28-arm (14A + 14B, AB/BA) single-session soak the
warm window does ZERO buffer_alloc/buffer_release, per-role acquire/recycle are
env=28 / pre_bias=28 / final=28 / host_roundtrip_temp=14, both arms are
bit-exact vs the frozen golden, and nothing is live after close.

The frozen F-A3.10 output-only soak (``run_q8_residency_soak`` / ``POOL_ROLES``)
is left untouched; this is an additive four-role path.
"""

from __future__ import annotations

import unittest

from helion._compiler.qualcomm.device import hexagon_torch as ht
from helion._compiler.qualcomm.device.resident_q8_driver import (
    POOL_ROLES_TWO_ARM,
    reserve_q8_two_arm_pool,
    run_q8_two_arm_soak,
)
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    HexagonAllocator,
    HexagonDeviceContext,
    HexagonSessionPool,
    ResidentPoolError,
)

from test.test_qualcomm_hexagon_f_a3_3_driver import (  # noqa: E402
    _Q8ResidentRunnerModel,
    _load_fixture,
)

_GOLDEN_Z_SHA = (
    "6c26bf5a9db3bfcdf380d4aec901242301acc86f287779135db1164765cfc00c")


class TestTwoArmRolesManifest(unittest.TestCase):
    def test_four_distinct_roles_including_the_two_new_ones(self):
        # the two frozen output roles plus the two the two-arm schedule adds.
        self.assertIn(ht.POOL_ROLE_PRE_BIAS, POOL_ROLES_TWO_ARM)
        self.assertIn(ht.POOL_ROLE_FINAL, POOL_ROLES_TWO_ARM)
        self.assertIn(ht.POOL_ROLE_ENVELOPE, POOL_ROLES_TWO_ARM)
        self.assertIn(ht.POOL_ROLE_HOST_ROUNDTRIP, POOL_ROLES_TWO_ARM)
        roles = [spec["role"] for spec in POOL_ROLES_TWO_ARM.values()]
        self.assertEqual(len(roles), 4)
        self.assertEqual(len(set(roles)), 4)  # all distinct


class TestTwoArmSoakPerRoleLedger(unittest.TestCase):
    def test_soak_pools_all_four_roles_with_zero_window_churn(self):
        session = _Q8ResidentRunnerModel()
        ev = run_q8_two_arm_soak(session, _load_fixture(), n_arms=28)

        # 14 resident + 14 baseline, AB/BA counterbalanced.
        self.assertEqual(ev["n_arms"], 28)
        self.assertEqual(ev["n_resident_arms"], 14)
        self.assertEqual(ev["n_baseline_arms"], 14)

        # both arms bit-exact vs the frozen golden -- one and only one Z SHA.
        self.assertTrue(ev["all_bitexact"])
        self.assertEqual(ev["distinct_z_shas"], {_GOLDEN_Z_SHA})

        # per-role acquire/recycle ledger (measured, not restated): envelope,
        # pre_bias, final every arm; host_roundtrip_temp baseline-only.
        acq = ev["per_role_acquire"]
        rec = ev["per_role_recycle"]
        self.assertEqual(acq[ht.POOL_ROLE_ENVELOPE], 28)
        self.assertEqual(acq[ht.POOL_ROLE_PRE_BIAS], 28)
        self.assertEqual(acq[ht.POOL_ROLE_FINAL], 28)
        self.assertEqual(acq[ht.POOL_ROLE_HOST_ROUNDTRIP], 14)
        self.assertEqual(rec, acq)  # everything acquired is recycled

        # warm window: ZERO physical churn. Copies (h2d/d2h) are allowed; alloc,
        # release, and mapping churn are not.
        self.assertEqual(ev["window_buffer_alloc"], 0)
        self.assertEqual(ev["window_buffer_release"], 0)
        self.assertEqual(ev["window_mmap"], 0)
        self.assertEqual(ev["window_munmap"], 0)

        # pool never missed; global acquire == sum of per-role (proves no output
        # silently fell back to allocator.empty).
        self.assertEqual(ev["pool_stats"]["n_miss"], 0)
        self.assertEqual(ev["pool_stats"]["n_acquire"], 28 + 28 + 28 + 14)
        self.assertEqual(ev["pool_stats"]["n_recycle"], 28 + 28 + 28 + 14)

        # high-water is REPORTED (actual), constant; peak concurrent checkout in
        # either arm is envelope + one intermediate + one output = 3.
        self.assertEqual(ev["pool_stats"]["high_water"], 3)

        # after close: every physical storage + mapping goes to zero.
        self.assertEqual(ev["live_after_close"], 0)


class TestPerfPathEnablesPool(unittest.TestCase):
    def test_perf_soak_always_runs_over_a_pool_no_silent_fallback(self):
        # The perf driver must enable the pool; the ledger proves it. If any
        # output had fallen back to allocator.empty, window alloc would be > 0
        # and the global acquire would be short of 98.
        session = _Q8ResidentRunnerModel()
        ev = run_q8_two_arm_soak(session, _load_fixture(), n_arms=28)
        self.assertIs(ev["pool_enabled"], True)
        self.assertEqual(ev["window_buffer_alloc"], 0)
        self.assertEqual(ev["pool_stats"]["n_acquire"], 98)


class TestEnvelopeLiveViewBlocksRecycle(unittest.TestCase):
    def test_pooled_envelope_with_a_live_view_is_not_recyclable(self):
        session = _Q8ResidentRunnerModel()
        ctx = HexagonDeviceContext(session)
        pool = HexagonSessionPool(HexagonAllocator(ctx))
        reserve_q8_two_arm_pool(pool)
        pool.seal()

        env = pool.acquire(role=ht.POOL_ROLE_ENVELOPE, dtype="uint8",
                           shape=(776,))
        v_act = env.view((1, 768), byte_offset=0)
        v_qparam = env.view((8,), byte_offset=768)

        # a live view keeps the storage above baseline -> recycle is refused.
        with self.assertRaises(ResidentPoolError):
            pool.recycle(env.storage)

        # release every view and the tensor, THEN recycle succeeds.
        v_act.release()
        v_qparam.release()
        env.release()
        pool.recycle(env.storage)  # back at baseline -> accepted
        self.assertEqual(pool.stats()["n_checked_out"], 0)
        pool.close()


if __name__ == "__main__":
    unittest.main()
