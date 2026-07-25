"""Phase F-A6.4: the full GPT-2 layer-0 BLOCK decode (21-invoke) run as the real
two-arm perf schedule over ONE sealed 44-role host-side pool, board-free.

F-A6.3 delivered the 21-invoke full-block chain through ``__torch_dispatch__`` and
ran it once. The real perf harness -- released by F-B7.5
(``7b88b0dc7aa68a399a02828f30b316ce253c24b1``; binds the frozen F-B7.4 runtime
contract ``61992815`` / ``runtime_contract_sha256 f5319ade``) and specified by
A's read-only design F-A6.4a (``75e3c6b1``) -- runs two arms per measurement over
a fixed, sealed pool:

* THE RESIDENT ARM -- 1 H2D (3072B block input x0), the 21 invokes in the frozen
  order ``528,527,520,514,521,522,523,524,526,525,514,519, 528,527,513,514,515,
  516,517,514,519``, 1 D2H (3072B block_out), ZERO intermediate host bytes, ZERO
  KV D2H: the twenty inter-kernel results move only as resident descriptors, each
  527/516 activation envelope is PRODUCED on device (no committed-envelope H2D),
  and the two KV slabs are mutated in place;
* THE BASELINE ARM -- the same 21 kernels, but each of the 21 frozen intermediate
  boundaries is bounced D2H -> pooled host scratch -> H2D, giving 22 H2D / 22 D2H
  with the frozen roundtrip byte counts ``[3072,776,9216,9216,21504,21504,336,
  336,3072,776,3072,3072,3072,3072,776,12288,12288,12288,3080,3072,3072]``; the
  two 21504B entries bounce the K/V read-VIEWS (kv_d2h_count stays 0 -- the two
  49152B slabs never D2H).

The pool reserves all 44 F-A6.4a roles (2 session-persistent KV slabs + 21
per-arm resident [x0 + the 20 physical kernel outputs; mode 521 appends into the
slabs and emits NO fresh slot] + 21 per-arm baseline scratch [one semantically
isolated role per frozen boundary, no cross-role reuse even at equal bytes, per
F-B6.5]) and the weight/bias/gamma/beta cold-load out of the timed window; the two
KV slabs are acquired once and held checked out the whole session. After ``seal``
the whole 28-arm window does ZERO physical ``buffer_alloc``/``release``/``mmap``/
``munmap`` and ZERO pool miss. The schedule is 4 warmup + 24 measured arms, AB/BA
counterbalanced. Every chain's final block_out is bit-exact vs the frozen F-B7.1
golden; the pool ends fully recycled (n_acquire == n_recycle == 884,
n_checked_out == 0) and after ``close`` physical storage/mapping is zero.

NB HIGH_WATER is not pinned tighter than the F-A6.4a freeze: only
``persistent_high_water == 2`` (the two pinned KV slabs, a proven exact value) and
``observed high_water <= physical buckets == 44`` are asserted. The precise
per-arm free-list peak is left to the raw ledger (F-A6.4a §5.4).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    HexagonAllocator,
    HexagonDeviceContext,
    HexagonSessionPool,
    ResidentPoolError,
)
from helion._compiler.qualcomm.device.resident_full_block_driver import (
    POOL_ROLES_FULL_BLOCK_TWO_ARM,
    reserve_full_block_two_arm_pool,
    run_full_block_two_arm_soak,
    _full_block_two_arm_schedule,
)

# Reuse the F-A6.3 faithful off-board 21-mode runner model + fixture loader,
# golden SHAs, and the frozen 21-invoke order, rather than re-authoring the oracle.
from test_qualcomm_hexagon_f_a6_3_driver import (  # noqa: E402
    _FullBlockResidentRunnerModel,
    _ATTN_OUT_SHA,
    _BLOCK_OUT_SHA,
    _INVOKE_ORDER,
    _load_fixture,
)

# --- The frozen F-A6.4a 44-role manifest, single-sourced from the design doc
# 75e3c6b1 (read-only). Encoded here as local constants citing that authority.
_SESSION_PERSISTENT_ROLES = frozenset({"k_slab", "v_slab"})
_RESIDENT_ROLES = frozenset({
    "x0",             # R0  3072B H2D block input (dual-consumer: I1 ln_1 + I12 519#1)
    "ln1_out",        # R1  I1  528
    "ln1_env",        # R2  I2  527 (act@0 / qparam@768, one 776B store)
    "cattn_pre_bias", # R3  I3  520
    "qkv",            # R4  I4  514 (feeds I5 + I6)
    "scores",         # R5  I6  522
    "probs",          # R6  I7  523
    "ctx",            # R7  I8  524
    "ctx_env",        # R8  I9  526 (act@0 / qparam@768)
    "acproj_pre",     # R9  I10 525
    "attn_pre_res",   # R10 I11 514
    "attn_out",       # R11 I12 519 (dual-consumer: I13 ln_2 + I21 519#2)
    "ln2_out",        # R12 I13 528
    "ln2_env",        # R13 I14 527 (act@0 / qparam@768)
    "cfc_pre_bias",   # R14 I15 513
    "cfc_final",      # R15 I16 514
    "gelu_out",       # R16 I17 515
    "mlp_env",        # R17 I18 516 (act@0 / qparam@3072, one 3080B store)
    "mcproj_pre",     # R18 I19 517
    "mcproj_final",   # R19 I20 514
    "block_out",      # R20 I21 519; the sole final D2H
})
_HRT = "hrt_"
_BASELINE_SCRATCH_ROLES = frozenset({
    _HRT + name for name in (
        "ln1_out", "ln1_env", "cattn_pre_bias", "qkv", "kv_k_read", "kv_v_read",
        "scores", "probs", "ctx", "ctx_env", "acproj_pre", "attn_pre_res",
        "attn_out", "ln2_out", "ln2_env", "cfc_pre_bias", "cfc_final",
        "gelu_out", "mlp_env", "mcproj_pre", "mcproj_final",
    )
})
_REQUIRED_POOL_ROLES = (
    _SESSION_PERSISTENT_ROLES | _RESIDENT_ROLES | _BASELINE_SCRATCH_ROLES
)

_RESIDENT_H2D_NBYTES = [3072]
_RESIDENT_D2H_NBYTES = [3072]
# The 21 frozen inter-kernel boundaries in invoke order (F-A6.4a §1.3 / §4).
_INTERMEDIATE_ROUNDTRIP_NBYTES = [
    3072, 776,
    9216, 9216, 21504, 21504, 336, 336, 3072, 776, 3072, 3072,
    3072,
    3072, 776,
    12288, 12288, 12288, 3080, 3072, 3072,
]
_BASELINE_H2D_NBYTES = _RESIDENT_H2D_NBYTES + _INTERMEDIATE_ROUNDTRIP_NBYTES  # 22
_BASELINE_D2H_NBYTES = _INTERMEDIATE_ROUNDTRIP_NBYTES + _RESIDENT_D2H_NBYTES  # 22

_WARMUP_ARMS = 4
_MEASURED_ARMS = 24
_SOAK_CHAINS = 28
# N_ACQUIRE == N_RECYCLE, derived fresh from the 44-role contract (F-A6.4a §5.1):
#   2 session-persistent (KV, once) + 21 resident x 28 arms + 21 scratch x 14.
_EXPECTED_ACQUIRE = 2 + 21 * _SOAK_CHAINS + 21 * (_SOAK_CHAINS // 2)  # == 884


class _SoakBase(unittest.TestCase):
    def _soak(self, n_arms: int = _SOAK_CHAINS) -> dict:
        session = _FullBlockResidentRunnerModel()
        return run_full_block_two_arm_soak(session, _load_fixture(), n_arms=n_arms)


class TestScheduleAndRoles(_SoakBase):
    def test_schedule_is_4_warmup_plus_24_measured_abba(self) -> None:
        sched = _full_block_two_arm_schedule(_SOAK_CHAINS)
        self.assertEqual(len(sched), _SOAK_CHAINS)
        self.assertEqual(_WARMUP_ARMS + _MEASURED_ARMS, _SOAK_CHAINS)
        for pair in range(_SOAK_CHAINS // 2):
            got = tuple(sched[2 * pair:2 * pair + 2])
            want = ("A", "B") if pair % 2 == 0 else ("B", "A")
            self.assertEqual(got, want)
        self.assertEqual(sched.count("A"), _SOAK_CHAINS // 2)
        self.assertEqual(sched.count("B"), _SOAK_CHAINS // 2)

    def test_pool_reserves_exactly_the_44_frozen_roles(self) -> None:
        self.assertEqual(set(POOL_ROLES_FULL_BLOCK_TWO_ARM), _REQUIRED_POOL_ROLES)
        self.assertEqual(len(POOL_ROLES_FULL_BLOCK_TWO_ARM), 44)

    def test_role_classes_split_2_session_21_resident_21_baseline(self) -> None:
        roles = set(POOL_ROLES_FULL_BLOCK_TWO_ARM)
        self.assertEqual(roles & _SESSION_PERSISTENT_ROLES, _SESSION_PERSISTENT_ROLES)
        self.assertEqual(len(_SESSION_PERSISTENT_ROLES), 2)
        self.assertEqual(len(_RESIDENT_ROLES), 21)
        self.assertEqual(len(_BASELINE_SCRATCH_ROLES), 21)

    def test_reserve_then_seal_covers_all_44_roles(self) -> None:
        ctx = HexagonDeviceContext(_FullBlockResidentRunnerModel())
        pool = HexagonSessionPool(HexagonAllocator(ctx))
        reserve_full_block_two_arm_pool(pool)
        pool.seal()
        manifest_roles = {b["role"] for b in pool.manifest()}
        self.assertEqual(manifest_roles, _REQUIRED_POOL_ROLES)

    def test_soak_runs_all_28_arms_balanced(self) -> None:
        ev = self._soak()
        self.assertEqual(ev["n_arms"], _SOAK_CHAINS)
        self.assertEqual(ev["n_resident_arms"], _SOAK_CHAINS // 2)
        self.assertEqual(ev["n_baseline_arms"], _SOAK_CHAINS // 2)


class TestResidentArmLedger(_SoakBase):
    def test_resident_arm_one_h2d_one_d2h_zero_intermediate_zero_kv_d2h(self) -> None:
        rl = self._soak()["resident_arm_ledger"]
        self.assertEqual(list(rl["h2d_nbytes"]), _RESIDENT_H2D_NBYTES)
        self.assertEqual(list(rl["d2h_nbytes"]), _RESIDENT_D2H_NBYTES)
        self.assertEqual(rl["host_intermediate_bytes"], 0)
        self.assertEqual(rl["kv_d2h_count"], 0)
        self.assertEqual(rl["invoke_count"], 21)
        self.assertEqual(list(rl["invoke_order"]), list(_INVOKE_ORDER))

    def test_resident_arm_routes_through_dispatch_no_host_substitution(self) -> None:
        rl = self._soak()["resident_arm_ledger"]
        self.assertIs(rl["via_torch_dispatch"], True)
        self.assertIs(rl["host_numeric_substitution"], False)


class TestBaselineArmLedger(_SoakBase):
    def test_baseline_arm_twenty_two_h2d_twenty_two_d2h_at_21_boundaries(self) -> None:
        bl = self._soak()["baseline_arm_ledger"]
        self.assertEqual(list(bl["h2d_nbytes"]), _BASELINE_H2D_NBYTES)
        self.assertEqual(list(bl["d2h_nbytes"]), _BASELINE_D2H_NBYTES)
        self.assertEqual(len(bl["h2d_nbytes"]), 22)
        self.assertEqual(len(bl["d2h_nbytes"]), 22)
        self.assertEqual(list(bl["invoke_order"]), list(_INVOKE_ORDER))
        self.assertEqual(
            list(bl["roundtrip_boundaries"]), _INTERMEDIATE_ROUNDTRIP_NBYTES)

    def test_baseline_arm_kv_slabs_never_d2h(self) -> None:
        # The two KV reads bounce the 21504B slab VIEWS, not the 49152B slabs.
        bl = self._soak()["baseline_arm_ledger"]
        self.assertEqual(bl["kv_d2h_count"], 0)
        self.assertEqual(bl["host_intermediate_bytes"],
                         sum(_INTERMEDIATE_ROUNDTRIP_NBYTES))


class TestWindowClean(_SoakBase):
    def test_window_zero_alloc_release_mmap_munmap_miss(self) -> None:
        w = self._soak()["window"]
        for op in ("buffer_alloc", "release", "mmap", "munmap", "pool_miss"):
            self.assertEqual(w[op], 0, f"in-window {op} must be 0, got {w[op]}")

    def test_pool_is_explicitly_required_not_optional(self) -> None:
        self.assertIs(self._soak()["pool_enabled"], True)


class TestGoldenAndLifecycle(_SoakBase):
    def test_every_chain_final_matches_frozen_golden(self) -> None:
        ev = self._soak()
        self.assertIs(ev["all_bitexact"], True)
        self.assertEqual(ev["distinct_out_shas"], {_BLOCK_OUT_SHA})
        self.assertEqual(ev["golden_block_out_sha256"], _BLOCK_OUT_SHA)
        self.assertEqual(ev["golden_attn_out_sha256"], _ATTN_OUT_SHA)

    def test_pool_fully_recycled_to_baseline_including_kv_slabs(self) -> None:
        st = self._soak()["pool_stats"]
        self.assertEqual(st["n_checked_out"], 0)
        self.assertEqual(st["n_acquire"], st["n_recycle"])
        self.assertEqual(st["n_acquire"], _EXPECTED_ACQUIRE)
        self.assertEqual(st["n_miss"], 0)

    def test_after_close_no_live_storage_or_mapping(self) -> None:
        self.assertEqual(self._soak()["live_after_close"], 0)

    def test_high_water_freeze_persistent_2_observed_le_44(self) -> None:
        ev = self._soak()
        self.assertEqual(ev["persistent_high_water"], 2)
        self.assertLessEqual(ev["pool_stats"]["high_water"], 44)


class TestFailLoudOnMiss(_SoakBase):
    def test_post_seal_unreserved_role_fails_loud_no_alloc(self) -> None:
        session = _FullBlockResidentRunnerModel()
        ctx = HexagonDeviceContext(session)
        pool = HexagonSessionPool(HexagonAllocator(ctx))
        reserve_full_block_two_arm_pool(pool)
        pool.seal()
        alloc_before = session.ops.count("buffer_alloc")
        with self.assertRaises(ResidentPoolError):
            pool.acquire(role="not_a_frozen_role", dtype="fp32", shape=(1, 768))
        self.assertEqual(session.ops.count("buffer_alloc"), alloc_before)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
