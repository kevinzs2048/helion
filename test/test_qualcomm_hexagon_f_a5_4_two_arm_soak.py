"""Phase F-A5.4: the ten-kernel GPT-2 layer-0 M=1 attention/KV thin-slice run as
the REAL two-arm perf schedule over ONE sealed 23-role host-side pool, board-free.

F-A5.3 delivered the ten-invoke attention/KV chain through ``__torch_dispatch__``
and ran it once. The real perf harness -- frozen by F-B6.5
(``FB6_5_LIFECYCLE_CONTRACT.json`` @ ``7a626bb5`` on B's frozen worktree;
contract_sha256 ``5a14e5db3b21e065c2198f1dcb6dadca7b301b157f298413af43909ea5f5428f``;
numeric anchor F-B6.1 ``72a8edb78dd0023310fbc1b64e7c62b6648a1229``) -- runs TWO
arms per measurement over a fixed, sealed pool:

* the RESIDENT arm -- 2 H2D (776B cattn_act_envelope + 3072B residual_input),
  ten invokes in the frozen order ``520,514,521,522,523,524,526,525,514,519``,
  1 D2H (3072B attn_out), ZERO intermediate host bytes, ZERO KV D2H: the nine
  inter-kernel results move only as resident descriptors and the two KV slabs are
  mutated in place;
* the BASELINE arm -- the SAME ten kernels, but each of the ten frozen
  intermediate boundaries is bounced D2H -> pooled host scratch -> H2D, giving
  12 H2D / 11 D2H with the frozen roundtrip byte counts
  ``[9216,9216,21504,21504,336,336,3072,776,3072,3072]``; the two KV reads bounce
  the 21504B slab VIEWS (kv_d2h_count stays 0 -- the 49152B slabs never D2H).

The pool reserves ALL 23 frozen roles (2 session-persistent KV slabs + 11 per-arm
resident_io + 10 baseline_scratch) and the weight/bias cold-load OUT of the timed
window; the two KV slabs are acquired ONCE and held checked-out the whole session.
After ``seal`` the whole 28-arm window does zero physical
``buffer_alloc``/``release``/``mmap``/``munmap`` and zero pool miss. The schedule
is 4 warmup + 24 measured arms, AB/BA counterbalanced. Every chain's final
attn_out is bit-exact vs the frozen F-B6 golden; the pool ends fully recycled
(n_acquire == n_recycle == 450, n_checked_out == 0) and after ``close`` physical
storage/mapping is zero.

These tests drive the chain over the SAME faithful off-board ten-mode runner model
as F-A5.3 and assert the frozen F-B6.5 ledgers, the 23-role manifest, the
schedule, window cleanliness, fail-loud-on-miss, explicit-pool requirement, and
golden equality.

NB high_water is NOT pinned here: the F-A5.4a.1 correction doc records a measured
concurrent-checkout peak of 7 (2 pinned KV slabs + a baseline free-list peak of 5
where qkv fans out K2->K3+K4 and v_read is bounced before its K6 consumption),
which exceeds that doc's linear-chain estimate of 5. The discrepancy is reported
in the F-A5.4 HANDOFF for B's F-B6.6 adjudication against the frozen contract.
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
from helion._compiler.qualcomm.device.resident_attention_driver import (
    POOL_ROLES_ATTN_TWO_ARM,
    reserve_attn_two_arm_pool,
    run_attention_two_arm_soak,
    _attn_two_arm_schedule,
)

# Reuse the F-A5.3 faithful off-board ten-mode runner model + fixture loader,
# rather than re-authoring the oracle plumbing.
from test_qualcomm_hexagon_f_a5_3_driver import (  # noqa: E402
    _AttnResidentRunnerModel,
    _ATTN_OUT_SHA,
    _INVOKE_ORDER,
    _load_fixture,
)

# --- the FROZEN F-B6.5 23-role manifest, single-sourced from 7a626bb5 (read-only;
# B's frozen worktree, not in this tree). Encoded here as local constants citing
# that authority -- no B file is added to this worktree.
_BS = "baseline_scratch__"
_SESSION_PERSISTENT_ROLES = frozenset({"k_slab", "v_slab"})
_RESIDENT_IO_ROLES = frozenset({
    "cattn_act_envelope",     # 776 B H2D input slot (recycled after K1)
    "residual_input",         # 3072 B H2D input slot (held whole-arm)
    "cattn_pre_bias",         # K1  520 output
    "qkv",                    # K2  514 output
    "scores",                 # K4  522 output
    "probs",                  # K5  523 output
    "ctx",                    # K6  524 output
    "ctx_requant_envelope",   # K7  526 output
    "cproj_pre_bias",         # K8  525 output
    "attn_pre_res",           # K9  514 output
    "attn_out",               # K10 519 output; the sole final D2H
})
_BASELINE_SCRATCH_ROLES = frozenset({
    _BS + name for name in (
        "cattn_pre_bias", "qkv", "kv_k_read", "kv_v_read", "scores", "probs",
        "ctx", "ctx_act_u8", "cproj_pre_bias", "attn_pre_res",
    )
})
_REQUIRED_POOL_ROLES = (
    _SESSION_PERSISTENT_ROLES | _RESIDENT_IO_ROLES | _BASELINE_SCRATCH_ROLES
)

_RESIDENT_H2D_NBYTES = [776, 3072]
_RESIDENT_D2H_NBYTES = [3072]
_INTERMEDIATE_ROUNDTRIP_NBYTES = [
    9216, 9216, 21504, 21504, 336, 336, 3072, 776, 3072, 3072]
_BASELINE_H2D_NBYTES = _RESIDENT_H2D_NBYTES + _INTERMEDIATE_ROUNDTRIP_NBYTES  # 12
_BASELINE_D2H_NBYTES = _INTERMEDIATE_ROUNDTRIP_NBYTES + _RESIDENT_D2H_NBYTES  # 11

_WARMUP_ARMS = 4
_MEASURED_ARMS = 24
_SOAK_CHAINS = 28
# n_acquire == n_recycle, derived fresh from the 23-role contract (F-A5.4a.1 §3):
#   2 session-persistent (KV, once) + 11 resident_io x 28 arms + 10 scratch x 14.
_EXPECTED_ACQUIRE = 2 + 11 * _SOAK_CHAINS + 10 * (_SOAK_CHAINS // 2)  # == 450


class _SoakBase(unittest.TestCase):
    def _soak(self, n_arms: int = _SOAK_CHAINS) -> dict:
        session = _AttnResidentRunnerModel()
        return run_attention_two_arm_soak(session, _load_fixture(), n_arms=n_arms)


class TestScheduleAndRoles(_SoakBase):
    def test_schedule_is_4_warmup_plus_24_measured_abba(self) -> None:
        sched = _attn_two_arm_schedule(_SOAK_CHAINS)
        self.assertEqual(len(sched), _SOAK_CHAINS)
        self.assertEqual(_WARMUP_ARMS + _MEASURED_ARMS, _SOAK_CHAINS)
        for pair in range(_SOAK_CHAINS // 2):
            got = tuple(sched[2 * pair:2 * pair + 2])
            want = ("A", "B") if pair % 2 == 0 else ("B", "A")
            self.assertEqual(got, want)
        self.assertEqual(sched.count("A"), _SOAK_CHAINS // 2)
        self.assertEqual(sched.count("B"), _SOAK_CHAINS // 2)

    def test_pool_reserves_exactly_the_23_frozen_roles(self) -> None:
        self.assertEqual(set(POOL_ROLES_ATTN_TWO_ARM), _REQUIRED_POOL_ROLES)
        self.assertEqual(len(POOL_ROLES_ATTN_TWO_ARM), 23)

    def test_role_classes_split_2_session_11_resident_10_baseline(self) -> None:
        roles = set(POOL_ROLES_ATTN_TWO_ARM)
        self.assertEqual(roles & _SESSION_PERSISTENT_ROLES, _SESSION_PERSISTENT_ROLES)
        self.assertEqual(len(_SESSION_PERSISTENT_ROLES), 2)
        self.assertEqual(len(_RESIDENT_IO_ROLES), 11)
        self.assertEqual(len(_BASELINE_SCRATCH_ROLES), 10)

    def test_reserve_then_seal_covers_all_23_roles(self) -> None:
        ctx = HexagonDeviceContext(_AttnResidentRunnerModel())
        pool = HexagonSessionPool(HexagonAllocator(ctx))
        reserve_attn_two_arm_pool(pool)
        pool.seal()
        manifest_roles = {b["role"] for b in pool.manifest()}
        self.assertEqual(manifest_roles, _REQUIRED_POOL_ROLES)

    def test_soak_runs_all_28_arms_balanced(self) -> None:
        ev = self._soak()
        self.assertEqual(ev["n_arms"], _SOAK_CHAINS)
        self.assertEqual(ev["n_resident_arms"], _SOAK_CHAINS // 2)
        self.assertEqual(ev["n_baseline_arms"], _SOAK_CHAINS // 2)


class TestResidentArmLedger(_SoakBase):
    def test_resident_arm_two_h2d_one_d2h_zero_intermediate_zero_kv_d2h(self) -> None:
        rl = self._soak()["resident_arm_ledger"]
        self.assertEqual(list(rl["h2d_nbytes"]), _RESIDENT_H2D_NBYTES)
        self.assertEqual(list(rl["d2h_nbytes"]), _RESIDENT_D2H_NBYTES)
        self.assertEqual(rl["host_intermediate_bytes"], 0)
        self.assertEqual(rl["kv_d2h_count"], 0)
        self.assertEqual(rl["invoke_count"], 10)
        self.assertEqual(list(rl["invoke_order"]), list(_INVOKE_ORDER))

    def test_resident_arm_routes_through_dispatch_no_host_substitution(self) -> None:
        rl = self._soak()["resident_arm_ledger"]
        self.assertIs(rl["via_torch_dispatch"], True)
        self.assertIs(rl["host_numeric_substitution"], False)


class TestBaselineArmLedger(_SoakBase):
    def test_baseline_arm_twelve_h2d_eleven_d2h_at_ten_boundaries(self) -> None:
        bl = self._soak()["baseline_arm_ledger"]
        self.assertEqual(list(bl["h2d_nbytes"]), _BASELINE_H2D_NBYTES)
        self.assertEqual(list(bl["d2h_nbytes"]), _BASELINE_D2H_NBYTES)
        self.assertEqual(len(bl["h2d_nbytes"]), 12)
        self.assertEqual(len(bl["d2h_nbytes"]), 11)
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
        self.assertEqual(ev["distinct_out_shas"], {_ATTN_OUT_SHA})
        self.assertEqual(ev["golden_attn_out_sha256"], _ATTN_OUT_SHA)

    def test_pool_fully_recycled_to_baseline_including_kv_slabs(self) -> None:
        st = self._soak()["pool_stats"]
        self.assertEqual(st["n_checked_out"], 0)
        self.assertEqual(st["n_acquire"], st["n_recycle"])
        self.assertEqual(st["n_acquire"], _EXPECTED_ACQUIRE)
        self.assertEqual(st["n_miss"], 0)

    def test_after_close_no_live_storage_or_mapping(self) -> None:
        self.assertEqual(self._soak()["live_after_close"], 0)


class TestFailLoudOnMiss(_SoakBase):
    def test_post_seal_unreserved_role_fails_loud_no_alloc(self) -> None:
        session = _AttnResidentRunnerModel()
        ctx = HexagonDeviceContext(session)
        pool = HexagonSessionPool(HexagonAllocator(ctx))
        reserve_attn_two_arm_pool(pool)
        pool.seal()
        alloc_before = session.ops.count("buffer_alloc")
        with self.assertRaises(ResidentPoolError):
            pool.acquire(role="not_a_frozen_role", dtype="fp32", shape=(1, 768))
        self.assertEqual(session.ops.count("buffer_alloc"), alloc_before)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
