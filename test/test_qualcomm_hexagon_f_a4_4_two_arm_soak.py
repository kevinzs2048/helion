"""Phase F-A4.4: the 7-kernel GPT-2 MLP thin-slice run as the REAL two-arm perf
schedule over ONE sealed host-side pool, board-free.

F-A4.3 delivered the 7-kernel chain through ``__torch_dispatch__`` and ran it
once. The real perf harness (frozen by F-B5.3, ``phase_f_b53_board_driver`` @
``c29ffc9b`` on branch ``phase-f-verify``) runs TWO arms per measurement over a
fixed, sealed pool:

* the RESIDENT arm -- 2 H2D (776B c_fc envelope + 3072B residual_in), 7 invokes
  in order ``513,514,515,516,517,514,519``, 1 D2H (3072B residual_out), and ZERO
  intermediate host bytes: the six inter-kernel results move only as resident
  descriptors;
* the BASELINE arm -- the SAME seven kernels, but each of the six inter-kernel
  boundaries is bounced D2H -> pooled host scratch -> H2D, giving 8 H2D / 7 D2H
  with the frozen byte counts ``[12288,12288,12288,3080,3072,3072]``.

The pool reserves ALL TEN frozen ``REQUIRED_POOL_ROLES`` and the weight/bias
cold-load OUT of the timed window; after ``seal`` the whole 28-arm window does
zero physical ``buffer_alloc``/``release``/``mmap``/``munmap`` and zero pool
miss. The schedule is 4 warmup arms + 24 measured arms, AB/BA counterbalanced.
Every chain's final residual_out is bit-exact vs B's frozen golden, per-chain
logical live count returns to baseline, and after ``close`` physical
storage/mapping is zero.

These tests drive the chain over the SAME faithful off-board 7-mode runner model
as F-A4.3 (resolves resident bytes by fd+byte_offset, computes via the host
source of truth) and assert the frozen F-B5.3 ledgers, roles, schedule, window
cleanliness, fail-loud-on-miss, explicit-pool requirement, and golden equality.
They must FAIL until ``run_mlp_two_arm_soak`` + the 10-role reserve + the
per-invoke output-role seam exist (TDD RED).
"""

from __future__ import annotations

import unittest
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    HexagonSessionPool,
    ResidentPoolError,
)
from helion._compiler.qualcomm.device.resident_mlp_driver import (
    run_mlp_two_arm_soak,
    reserve_mlp_two_arm_pool,
    POOL_ROLES_MLP_TWO_ARM,
    _mlp_two_arm_schedule,
)

# Reuse the F-A4.3 faithful off-board 7-mode runner model + fixture loader,
# rather than re-authoring the oracle plumbing.
from test_qualcomm_hexagon_f_a4_3_driver import (
    _MLPResidentRunnerModel,
    _load_fixture,
    _GOLDEN,
    _INVOKE_ORDER,
)

# --- the FROZEN F-B5.3 contract, single-sourced from c29ffc9b (read-only; B's
# branch, not in this tree). Encoded here as local constants citing that
# authority -- no B file is added to this worktree.
_REQUIRED_POOL_ROLES = frozenset({
    "cfc_activation_envelope",  # 776 B H2D input slot
    "residual_input",           # 3072 B H2D input slot
    "cfc_pre_bias",             # 513 output
    "cfc_post_bias",            # 514 output
    "gelu_out",                 # 515 output
    "requant_envelope",         # 516 output (u8[1,3072] + 8B qparams)
    "cproj_pre_bias",           # 517 output
    "cproj_post_bias",          # 514 output (c_proj bias)
    "residual_out",             # 519 output; the sole final D2H
    "host_roundtrip_temp",      # baseline-arm bounce scratch (fixed, pooled)
})
_RESIDENT_H2D_NBYTES = [776, 3072]
_RESIDENT_D2H_NBYTES = [3072]
_INTERMEDIATE_ROUNDTRIP_NBYTES = [12288, 12288, 12288, 3080, 3072, 3072]
_BASELINE_H2D_NBYTES = _RESIDENT_H2D_NBYTES + _INTERMEDIATE_ROUNDTRIP_NBYTES  # 8
_BASELINE_D2H_NBYTES = _INTERMEDIATE_ROUNDTRIP_NBYTES + _RESIDENT_D2H_NBYTES  # 7
_WARMUP_ARMS = 4
_MEASURED_ARMS = 24
_SOAK_CHAINS = 28


class _SoakBase(unittest.TestCase):
    def _soak(self, n_arms: int = _SOAK_CHAINS) -> dict:
        session = _MLPResidentRunnerModel()
        return run_mlp_two_arm_soak(session, _load_fixture(), n_arms=n_arms)


class TestScheduleAndRoles(_SoakBase):
    def test_schedule_is_4_warmup_plus_24_measured_abba(self) -> None:
        sched = _mlp_two_arm_schedule(_SOAK_CHAINS)
        self.assertEqual(len(sched), _SOAK_CHAINS)
        self.assertEqual(_WARMUP_ARMS + _MEASURED_ARMS, _SOAK_CHAINS)
        # AB/BA counterbalanced: each pair alternates the leading arm.
        for pair in range(_SOAK_CHAINS // 2):
            got = tuple(sched[2 * pair:2 * pair + 2])
            want = ("A", "B") if pair % 2 == 0 else ("B", "A")
            self.assertEqual(got, want)
        # Exactly balanced: 14 resident + 14 baseline arms.
        self.assertEqual(sched.count("A"), _SOAK_CHAINS // 2)
        self.assertEqual(sched.count("B"), _SOAK_CHAINS // 2)

    def test_pool_reserves_exactly_the_ten_frozen_roles(self) -> None:
        # POOL_ROLES_MLP_TWO_ARM must be exactly the frozen F-B5.3 role set --
        # no self-added and no missing role.
        self.assertEqual(set(POOL_ROLES_MLP_TWO_ARM), _REQUIRED_POOL_ROLES)

    def test_reserve_then_seal_covers_all_ten_roles(self) -> None:
        session = _MLPResidentRunnerModel()
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            HexagonAllocator, HexagonDeviceContext,
        )
        ctx = HexagonDeviceContext(session)
        pool = HexagonSessionPool(HexagonAllocator(ctx))
        reserve_mlp_two_arm_pool(pool)
        pool.seal()
        manifest_roles = {b["role"] for b in pool.manifest()}
        self.assertEqual(manifest_roles, _REQUIRED_POOL_ROLES)

    def test_soak_runs_all_28_arms_balanced(self) -> None:
        ev = self._soak()
        self.assertEqual(ev["n_arms"], _SOAK_CHAINS)
        self.assertEqual(ev["n_resident_arms"], _SOAK_CHAINS // 2)
        self.assertEqual(ev["n_baseline_arms"], _SOAK_CHAINS // 2)


class TestResidentArmLedger(_SoakBase):
    def test_resident_arm_two_h2d_one_d2h_zero_intermediate(self) -> None:
        ev = self._soak()
        rl = ev["resident_arm_ledger"]
        self.assertEqual(list(rl["h2d_nbytes"]), _RESIDENT_H2D_NBYTES)
        self.assertEqual(list(rl["d2h_nbytes"]), _RESIDENT_D2H_NBYTES)
        self.assertEqual(rl["host_intermediate_bytes"], 0)
        self.assertEqual(rl["invoke_count"], 7)
        self.assertEqual(list(rl["invoke_order"]), list(_INVOKE_ORDER))

    def test_resident_arm_routes_through_dispatch_no_host_substitution(self) -> None:
        ev = self._soak()
        rl = ev["resident_arm_ledger"]
        self.assertIs(rl["via_torch_dispatch"], True)
        self.assertIs(rl["host_numeric_substitution"], False)


class TestBaselineArmLedger(_SoakBase):
    def test_baseline_arm_eight_h2d_seven_d2h_at_six_boundaries(self) -> None:
        ev = self._soak()
        bl = ev["baseline_arm_ledger"]
        self.assertEqual(list(bl["h2d_nbytes"]), _BASELINE_H2D_NBYTES)
        self.assertEqual(list(bl["d2h_nbytes"]), _BASELINE_D2H_NBYTES)
        self.assertEqual(len(bl["h2d_nbytes"]), 8)
        self.assertEqual(len(bl["d2h_nbytes"]), 7)
        self.assertEqual(list(bl["invoke_order"]), list(_INVOKE_ORDER))
        self.assertEqual(
            list(bl["roundtrip_boundaries"]), _INTERMEDIATE_ROUNDTRIP_NBYTES)


class TestWindowClean(_SoakBase):
    def test_window_zero_alloc_release_mmap_munmap_miss(self) -> None:
        ev = self._soak()
        w = ev["window"]
        for op in ("buffer_alloc", "release", "mmap", "munmap", "pool_miss"):
            self.assertEqual(w[op], 0, f"in-window {op} must be 0, got {w[op]}")

    def test_pool_is_explicitly_required_not_optional(self) -> None:
        # The two-arm production entry MUST build its own sealed pool and route
        # every dispatched output through it: pool_enabled is True and every
        # per-chain acquire came from the pool (zero fresh allocator.empty).
        ev = self._soak()
        self.assertIs(ev["pool_enabled"], True)


class TestGoldenAndLifecycle(_SoakBase):
    def test_every_chain_final_matches_frozen_golden(self) -> None:
        ev = self._soak()
        self.assertIs(ev["all_bitexact"], True)
        # Both arms are numerically identical, so exactly one distinct final SHA.
        self.assertEqual(ev["distinct_out_shas"], {_GOLDEN["residual_out"]})

    def test_per_chain_live_count_returns_to_baseline(self) -> None:
        ev = self._soak()
        # No slot is left checked out between chains: high-water is bounded and
        # the pool ends the window fully recycled (n_acquire == n_recycle).
        st = ev["pool_stats"]
        self.assertEqual(st["n_checked_out"], 0)
        self.assertEqual(st["n_acquire"], st["n_recycle"])
        self.assertEqual(st["n_miss"], 0)

    def test_after_close_no_live_storage_or_mapping(self) -> None:
        ev = self._soak()
        self.assertEqual(ev["live_after_close"], 0)


class TestFailLoudOnMiss(_SoakBase):
    def test_post_seal_unreserved_role_fails_loud_no_alloc(self) -> None:
        session = _MLPResidentRunnerModel()
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            HexagonAllocator, HexagonDeviceContext,
        )
        ctx = HexagonDeviceContext(session)
        pool = HexagonSessionPool(HexagonAllocator(ctx))
        reserve_mlp_two_arm_pool(pool)
        pool.seal()
        # A role nobody reserved must fail loud, never fall back to buffer_alloc.
        alloc_before = session.ops.count("buffer_alloc")
        with self.assertRaises(ResidentPoolError):
            pool.acquire(role="not_a_frozen_role", dtype="fp32", shape=(1, 768))
        self.assertEqual(session.ops.count("buffer_alloc"), alloc_before)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
