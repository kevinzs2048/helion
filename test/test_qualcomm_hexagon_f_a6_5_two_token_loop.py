"""Phase F-A6.5 (RED): board-free single-session CONSECUTIVE TWO-TOKEN full
GPT-2 layer-0 block decode loop -- the runtime that runs the frozen 21-invoke
full-block chain TWICE through ONE persistent, growing KV cache, sharing one
44-role fixed pool across both tokens.

These are RED tests: ``run_full_block_two_token_loop`` does NOT exist yet, so the
LAZY import inside ``_run_loop`` raises ImportError and every test that drives the
loop reports its own failure (never a module-collection error). That is the
intended RED state for the F-A6.5 GREEN segment (Worker-B's F-B7.6 freeze
a1e8bec9 is bound; A implements, B re-verifies).

What the tests lock (Worker-B F-B7.6 contract c8233427, encoded here as LOCAL
constants -- the A-side convention never imports from the B worktree):

* (a) a 42-event handler trace == the frozen 21-invoke order applied TWICE, 518
  absent in both tokens, each per-token slice independently == the frozen 21 and
  carries its OWN full F-B7.4 order record (handler_trace, not driver-prefilled);
* (b) the two KV slabs are the SAME storage across both tokens (one fd /
  allocation / generation each), append_pos single-step advance 6->7, read-view
  span growth 21504->24576B, old prefix [0,21504) byte-unchanged by token1, the
  new row lands at [21504,24576), K/V stay separate, NO whole-slab D2H between
  tokens, terminal cursor 8, scores/probs key length 7->8, init prefix preserved;
* (c) the SAME 44-role fixed pool reused across both tokens (never copied to 88):
  distinct_pools_reserved 1, total_roles_reserved 44, resident acquire==recycle==
  2+21*2==44, miss 0, checked-out/live 0 after close, baseline scratch unused;
* (d) each token exactly one block-input H2D (3072B) + one block-output D2H
  (3072B), host intermediate 0, KV D2H 0, plus the FULL F-B7.4 transfer +
  dual-consumer lifecycle records per token (delegation shape);
* (e) each token's strict-fp32 block_out AND attn_out hit the frozen judges:
  token0 == the frozen single-token anchors (14dd915f / e2de6318), token1 == the
  B-derived goldens (6f0ea2b6 / 1f358dea); x0_t1 is the INDEPENDENT position-7
  block input (x0_t1 != x0_t0 and x0_t1 != block_out_t0).

Boundary + illegal-input cases (workorder req #9): token order, cursor, span,
independent t1 input, KV prefix, single pool, capacity, close state -- each also
proved DISCRIMINATING by mutating a valid observed dict and asserting the shadow
predicate rejects it.

The runner model + fixture loader are REUSED verbatim from the F-A6.3 driver test
(the position-agnostic ``_FullBlockResidentRunnerModel`` reads append_pos from the
M field for mode 521 and logical_len from N for modes 522/524), so no runner
change is needed to advance a token.
"""

from __future__ import annotations

import copy
import unittest

from test.test_qualcomm_hexagon_f_a6_3_driver import (
    _FullBlockResidentRunnerModel,
    _load_fixture,
)

# ---------------------------------------------------------------------------
# Worker-B F-B7.6 contract, encoded as LOCAL constants (never imported from the
# B worktree). Full SHAs verbatim -- never short.
# ---------------------------------------------------------------------------
_N_TOKENS = 2

# The frozen 21-invoke public-op order (F-B7 / resident_full_block_ref).
_INVOKE_ORDER = (
    528, 527, 520, 514, 521, 522, 523, 524, 526, 525, 514, 519,
    528, 527, 513, 514, 515, 516, 517, 514, 519,
)
_BLOCK_INVOKE_ORDER = list(_INVOKE_ORDER)
_BLOCK_INVOKE_COUNT = 21
_ATTENTION_SUBORDER = [520, 514, 521, 522, 523, 524, 526, 525, 514, 519]
_MLP_SUBORDER = [513, 514, 515, 516, 517, 514, 519]
_FORBIDDEN_MODE = 518
_LOOP_INVOKE_ORDER = _BLOCK_INVOKE_ORDER + _BLOCK_INVOKE_ORDER      # 42
_LOOP_INVOKE_COUNT = len(_LOOP_INVOKE_ORDER)                        # 42

# KV geometry (independently re-derivable from the cap-16 [C,H,d] fp32 slab).
_HEADS, _HEAD_DIM = 12, 64
_ROW_ELEMS = _HEADS * _HEAD_DIM                 # 768
_KV_ROW_NBYTES = _ROW_ELEMS * 4                 # 3072
_KV_CAPACITY = 16
_KV_SLAB_NBYTES = _KV_CAPACITY * _KV_ROW_NBYTES  # 49152
_ROW_BYTES = 3072

_TOKEN0_APPEND_POS = 6
_TOKEN0_LOGICAL_LEN = 7
_TOKEN0_READ_VIEW_NBYTES = _TOKEN0_LOGICAL_LEN * _KV_ROW_NBYTES     # 21504
_TOKEN1_APPEND_POS = 7
_TOKEN1_LOGICAL_LEN = 8
_TOKEN1_NEW_ROW_BYTE_OFFSET = _TOKEN1_APPEND_POS * _KV_ROW_NBYTES   # 21504
_TOKEN1_READ_VIEW_NBYTES = _TOKEN1_LOGICAL_LEN * _KV_ROW_NBYTES     # 24576
_TOKEN1_UNCHANGED_PREFIX_NBYTES = _TOKEN0_READ_VIEW_NBYTES          # 21504
_KV_TERMINAL_CURSOR = _TOKEN1_APPEND_POS + 1                        # 8
_TOKEN0_SCORES_T = _TOKEN0_LOGICAL_LEN                              # 7
_TOKEN1_SCORES_T = _TOKEN1_LOGICAL_LEN                              # 8

# pool (F-B7.5 44-role fixed pool, reused not copied).
_BUCKET_COUNT = 44
_N_RESIDENT_PER_TOKEN = 21
_LOOP_RESIDENT_ACQUIRE = 2 + _N_RESIDENT_PER_TOKEN * _N_TOKENS      # 44
_LOOP_RESIDENT_RECYCLE = _LOOP_RESIDENT_ACQUIRE                     # 44
_LOOP_POOL_MISS = 0
_HIGH_WATER_FROZEN_UPPER_BOUND = 44
_PERSISTENT_HIGH_WATER = 2
_KV_ALIAS_VIEWS = ("k_read", "v_read")

# transfer (per-token, mirrors F-B7.4).
_PER_TOKEN_H2D_COUNT = 1
_PER_TOKEN_D2H_COUNT = 1
_PER_TOKEN_H2D_NBYTES = _ROW_BYTES
_PER_TOKEN_D2H_NBYTES = _ROW_BYTES
_PER_TOKEN_HOST_INTERMEDIATE_BYTES = 0
_PER_TOKEN_KV_D2H_BYTES = 0
_LOOP_H2D_COUNT = _PER_TOKEN_H2D_COUNT * _N_TOKENS                  # 2
_LOOP_D2H_COUNT = _PER_TOKEN_D2H_COUNT * _N_TOKENS                  # 2

# F-B7.4 delegated record shapes.
_BLOCK_DESCRIPTORS = ("x0", "ln1_out", "ln1_envelope", "attn_out",
                      "ln2_out", "ln2_envelope", "block_out")
_DESCRIPTOR_FIELDS = ("fd", "generation", "offset", "span", "shape", "strides")
_DUAL_CONSUMER_LIFETIMES = {
    "x0": ("ln_1(528)", "attention_residual_add(519)"),
    "attn_out": ("ln_2(528)", "mlp_residual_add(519)"),
}
_KV_SLABS = ("k_slab", "v_slab")
_COLD_LOADED_OUT_OF_WINDOW = ("k_slab", "v_slab", "weights", "bias",
                              "gamma", "beta")

# ---- frozen goldens (verbatim full SHA256, never short) --------------------
_TOKEN0_BLOCK_OUT_SHA = (
    "14dd915f826b8281d7031dc9f8afcac0a614a018fd74c58654a4f48a9e13affe")
_TOKEN0_ATTN_OUT_SHA = (
    "e2de63181fe2bd4ec94e7d03f51167c040912d32a703d8f54e27125c73064f6e")
_TOKEN0_LN1_OUT_SHA = (
    "afac98b96874ee73387cb3e15d3da8c015e374593d7a1ddb40b0f209dc5509a8")
_TOKEN0_LN2_OUT_SHA = (
    "ccaaa5e0daf500dddced9893a280ef4764506c8db0dc6a562774379ea96415f6")
_TOKEN1_BLOCK_OUT_SHA = (
    "6f0ea2b6f7d6954e567c450691057431ac57a098f3bd334072d70231ff8b0807")
_TOKEN1_ATTN_OUT_SHA = (
    "1f358dead0c48a031bd9826b1a6c317af97dd67cf1066d2cb1628e27cb61741b")
_TOKEN1_LN1_OUT_SHA = (
    "00cefbd8463eb8d8128652e0d37958ab14c1150da5a9ed01d2c34ec0661cd21f")
_TOKEN1_LN2_OUT_SHA = (
    "64911c254e24e344b11b2cfe6f66867dde8f9abbd8f7888dd9956b79c0f8b51e")
_TOKEN1_LN1_ENV_SHA = (
    "6286892af77c2d3c5c42f41856668d55f503e5cd91eb9093ec560d4f15905a74")
_TOKEN1_LN2_ENV_SHA = (
    "92e64c8d97355b85f1106e74352b9fa097bfb932e614e152f05e1c0075cbda01")
_X0_T0_SHA = (
    "428e5a205c715c08ccf8579d2b43ee471c9e45325304b6e78b98387c2bb21039")
_X0_T1_SHA = (
    "44b55a6e09de6dc5228571db8c79a9e650f619140d1064035f04687b4345d1cd")


def _run_loop(pool=None) -> dict:
    """Drive the two-token loop through the (not-yet-existent) public driver.

    LAZY import so RED (driver entrypoint absent) raises ImportError per-test
    rather than failing collection; GREEN resolves the real board-free driver.
    """
    from helion._compiler.qualcomm.device.resident_full_block_driver import (
        run_full_block_two_token_loop,
    )
    return run_full_block_two_token_loop(
        _FullBlockResidentRunnerModel(), _load_fixture(), pool=pool)


# ---------------------------------------------------------------------------
# A-side shadows of the F-B7.6 -> F-B7.4/F-B7.5 delegated predicates. These
# mirror the frozen gate so the DRIVER output can be judged locally AND so the
# illegal-input cases can prove the predicate is discriminating.
# ---------------------------------------------------------------------------
class _ShadowRefusal(AssertionError):
    pass


def _need(cond, msg):
    if not cond:
        raise _ShadowRefusal(msg)


def _shadow_b74_invoke_order(rec: dict) -> None:
    order = list(rec.get("invoke_order", []))
    _need(order == _BLOCK_INVOKE_ORDER, f"invoke order {order}")
    _need(len(order) == _BLOCK_INVOKE_COUNT, f"invoke count {len(order)}")
    _need(_FORBIDDEN_MODE not in order, "forbidden 518 present")
    _need(order[2:12] == _ATTENTION_SUBORDER, f"attn suborder {order[2:12]}")
    _need(order[14:21] == _MLP_SUBORDER, f"mlp suborder {order[14:21]}")
    _need(rec.get("order_source") == "handler_trace", "order_source")
    _need(rec.get("driver_prefilled_order") is False, "driver_prefilled_order")


def _shadow_b74_transfer(rec: dict) -> None:
    _need(rec.get("timed_h2d_count") == 1, "timed_h2d_count")
    _need(rec.get("timed_h2d_nbytes") == _ROW_BYTES, "timed_h2d_nbytes")
    _need(rec.get("final_d2h_count") == 1, "final_d2h_count")
    _need(rec.get("final_d2h_nbytes") == _ROW_BYTES, "final_d2h_nbytes")
    _need(rec.get("host_intermediate_bytes") == 0, "host_intermediate_bytes")
    _need(rec.get("kv_d2h_count") == 0, "kv_d2h_count")
    cold = set(rec.get("cold_loaded_out_of_window", []))
    _need(set(_COLD_LOADED_OUT_OF_WINDOW) <= cold, "cold_loaded set")
    _need(not rec.get("host_roundtrip_boundaries"), "host_roundtrip_boundaries")


def _shadow_b74_lifecycle(rec: dict) -> None:
    descs = rec.get("descriptors", {})
    _need(set(descs) == set(_BLOCK_DESCRIPTORS), f"descriptors {sorted(descs)}")
    for name, d in descs.items():
        for f in _DESCRIPTOR_FIELDS:
            _need(f in d, f"descriptor {name} missing {f}")
    life = rec.get("lifetimes", {})
    for name, (first, last) in _DUAL_CONSUMER_LIFETIMES.items():
        o = life.get(name, {})
        _need(o.get("first_consumer") == first, f"{name} first")
        _need(o.get("last_consumer") == last, f"{name} last")
        _need(o.get("recycled_before_last_consumer") is False, f"{name} recycled")
    kv = rec.get("kv", {})
    _need(kv.get("independent_slabs") is True, "kv independent")
    _need(kv.get("slab_nbytes") == _KV_SLAB_NBYTES, "kv slab_nbytes")
    _need(kv.get("capacity") == _KV_CAPACITY, "kv capacity")
    _need(set(kv.get("slabs", [])) == set(_KV_SLABS), "kv slabs")
    _need(kv.get("valid_read_view") is True, "kv valid_read_view")


def _shadow_pool_coverage(observed_roles) -> None:
    obs = set(observed_roles)
    _need(len(obs) == _BUCKET_COUNT, f"pool role count {len(obs)}")
    for alias in _KV_ALIAS_VIEWS:
        _need(alias not in obs, f"KV alias view {alias} pooled")


def _shadow_loop_trace(t: dict) -> None:
    trace = list(t.get("loop_dispatch_modes", []))
    _need(len(trace) == _LOOP_INVOKE_COUNT, f"loop len {len(trace)}")
    _need(trace == _LOOP_INVOKE_ORDER, "loop trace != 21x2")
    _need(_FORBIDDEN_MODE not in trace, "518 in loop trace")
    per_token = t.get("per_token_dispatch_modes", [])
    _need(len(per_token) == _N_TOKENS, "per_token slices")
    for ti, modes in enumerate(per_token):
        _need(list(modes) == _BLOCK_INVOKE_ORDER, f"token{ti} dispatch")
    recs = t.get("per_token_order_records", [])
    _need(len(recs) == _N_TOKENS, "per_token order records")
    for ti, rec in enumerate(recs):
        _need(list(rec.get("invoke_order", [])) == list(per_token[ti]),
              f"token{ti} order record disagrees")
        _shadow_b74_invoke_order(rec)


def _shadow_kv_cross_token(kv: dict) -> None:
    for slab in ("k_slab", "v_slab"):
        s = kv.get(slab, {})
        _need(s.get("nbytes") == _KV_SLAB_NBYTES, f"{slab} nbytes")
        fds = s.get("fd_per_token", [])
        allocs = s.get("allocation_id_per_token", [])
        gens = s.get("generation_per_token", [])
        _need(len(fds) == _N_TOKENS and len(set(fds)) == 1, f"{slab} fd")
        _need(len(allocs) == _N_TOKENS and len(set(allocs)) == 1, f"{slab} alloc")
        _need(len(gens) == _N_TOKENS and len(set(gens)) == 1, f"{slab} gen")
        _need(list(s.get("append_pos_per_token", [])) ==
              [_TOKEN0_APPEND_POS, _TOKEN1_APPEND_POS], f"{slab} append_pos")
        _need(list(s.get("read_view_nbytes_per_token", [])) ==
              [_TOKEN0_READ_VIEW_NBYTES, _TOKEN1_READ_VIEW_NBYTES],
              f"{slab} read-view")
        _need(s.get("token1_new_row_byte_offset") == _TOKEN1_NEW_ROW_BYTE_OFFSET,
              f"{slab} new-row offset")
        _need(s.get("token1_new_row_nbytes") == _KV_ROW_NBYTES,
              f"{slab} new-row nbytes")
        _need(s.get("token1_prefix_unchanged"), f"{slab} prefix mutated")
        _need(s.get("token1_prefix_nbytes") == _TOKEN1_UNCHANGED_PREFIX_NBYTES,
              f"{slab} prefix nbytes")
        _need(s.get("inter_token_bulk_d2h_bytes") == 0, f"{slab} bulk D2H")
        _need(not s.get("read_view_from_device_readback", False),
              f"{slab} read-view device readback")
    _need(kv.get("k_slab", {}).get("allocation_id_per_token", [None])[0]
          != kv.get("v_slab", {}).get("allocation_id_per_token", [None])[0],
          "kv shared storage")
    _need(kv.get("terminal_cursor") == _KV_TERMINAL_CURSOR, "terminal cursor")
    _need(list(kv.get("scores_T_per_token", [])) ==
          [_TOKEN0_SCORES_T, _TOKEN1_SCORES_T], "scores_T")
    _need(kv.get("init_prefix_preserved", None) is True, "init prefix")


def _shadow_pool_reuse(p: dict) -> None:
    _shadow_pool_coverage(p.get("pool_roles", []))
    _need(p.get("distinct_pools_reserved") == 1, "distinct pools")
    _need(p.get("total_roles_reserved") == _BUCKET_COUNT, "total roles")
    _need(p.get("pool_reserved_before_loop"), "pool reserved before loop")
    _need(p.get("n_acquire") == _LOOP_RESIDENT_ACQUIRE, "n_acquire")
    _need(p.get("n_recycle") == _LOOP_RESIDENT_RECYCLE, "n_recycle")
    _need(p.get("n_miss") == _LOOP_POOL_MISS, "n_miss")
    _need(p.get("checked_out_after_close") == 0, "checked_out_after_close")
    _need(p.get("live_after_close") == 0, "live_after_close")
    _need(p.get("baseline_scratch_used", False) is False, "baseline scratch used")


def _shadow_per_token_transfer(t: dict) -> None:
    per_token = t.get("per_token_transfer", [])
    _need(len(per_token) == _N_TOKENS, "per_token transfer records")
    for ti, rec in enumerate(per_token):
        _need(rec.get("h2d_count") == _PER_TOKEN_H2D_COUNT, f"t{ti} h2d_count")
        _need(rec.get("d2h_count") == _PER_TOKEN_D2H_COUNT, f"t{ti} d2h_count")
        _need(rec.get("h2d_nbytes") == _PER_TOKEN_H2D_NBYTES, f"t{ti} h2d_nbytes")
        _need(rec.get("d2h_nbytes") == _PER_TOKEN_D2H_NBYTES, f"t{ti} d2h_nbytes")
        _need(rec.get("host_intermediate_bytes") == 0, f"t{ti} host_intermediate")
        _need(rec.get("kv_d2h_bytes") == 0, f"t{ti} kv_d2h")
        _need("b74_transfer" in rec, f"t{ti} missing b74_transfer")
        _shadow_b74_transfer(rec["b74_transfer"])
    _need(t.get("loop_h2d_count") == _LOOP_H2D_COUNT, "loop h2d")
    _need(t.get("loop_d2h_count") == _LOOP_D2H_COUNT, "loop d2h")


def _shadow_dual_consumer_per_token(r: dict) -> None:
    per_token = r.get("per_token_runtime", [])
    _need(len(per_token) == _N_TOKENS, "per_token runtime records")
    for ti, rt in enumerate(per_token):
        _need("b74_lifecycle" in rt, f"t{ti} missing b74_lifecycle")
        _shadow_b74_lifecycle(rt["b74_lifecycle"])


def _shadow_loop_high_water(lc: dict) -> None:
    hw = lc.get("high_water")
    _need(hw is not None, "high_water not reported")
    _need(hw <= _HIGH_WATER_FROZEN_UPPER_BOUND, f"high_water {hw}")
    _need(lc.get("persistent_high_water") == _PERSISTENT_HIGH_WATER,
          "persistent high_water")


def _shadow_loop_numerics(n: dict) -> None:
    _need(n.get("token0_block_out_sha") == _TOKEN0_BLOCK_OUT_SHA, "t0 block_out")
    _need(n.get("token0_attn_out_sha") == _TOKEN0_ATTN_OUT_SHA, "t0 attn_out")
    _need(n.get("token1_block_out_sha") == _TOKEN1_BLOCK_OUT_SHA, "t1 block_out")
    _need(n.get("token1_attn_out_sha") == _TOKEN1_ATTN_OUT_SHA, "t1 attn_out")


def _shadow_accept_loop(observed: dict) -> None:
    """Mirror of F-B7.6 accept_loop -- raises _ShadowRefusal on first violation."""
    _shadow_loop_trace(observed.get("trace", {}))
    _shadow_kv_cross_token(observed.get("kv", {}))
    _shadow_pool_reuse(observed.get("pool", {}))
    _shadow_per_token_transfer(observed.get("transfer", {}))
    _shadow_dual_consumer_per_token(observed.get("runtime", {}))
    _shadow_loop_high_water(observed.get("lifecycle", {}))
    _shadow_loop_numerics(observed.get("numeric", {}))


class TwoTokenLoopContractTest(unittest.TestCase):
    """Primary: the driver's observed dict satisfies the full F-B7.6 contract."""

    def setUp(self) -> None:
        self.observed = _run_loop()

    def test_accept_loop_passes(self) -> None:
        _shadow_accept_loop(self.observed)

    def test_loop_trace_42_is_21_twice(self) -> None:
        _shadow_loop_trace(self.observed["trace"])
        self.assertEqual(
            list(self.observed["trace"]["loop_dispatch_modes"]),
            _LOOP_INVOKE_ORDER)

    def test_kv_cross_token_residency(self) -> None:
        _shadow_kv_cross_token(self.observed["kv"])

    def test_single_44_role_pool_reused(self) -> None:
        _shadow_pool_reuse(self.observed["pool"])

    def test_per_token_transfer_and_delegation(self) -> None:
        _shadow_per_token_transfer(self.observed["transfer"])

    def test_dual_consumer_lifecycle_per_token(self) -> None:
        _shadow_dual_consumer_per_token(self.observed["runtime"])

    def test_loop_high_water(self) -> None:
        _shadow_loop_high_water(self.observed["lifecycle"])

    def test_loop_numerics_full_shas(self) -> None:
        _shadow_loop_numerics(self.observed["numeric"])


class TwoTokenLoopBoundaryTest(unittest.TestCase):
    """Workorder req #9: boundary + illegal-input cases (each discriminating)."""

    def setUp(self) -> None:
        self.observed = _run_loop()

    # ---- boundary: token order / cursor / span ----------------------------
    def test_token_order_append_pos_single_step(self) -> None:
        for slab in ("k_slab", "v_slab"):
            self.assertEqual(
                list(self.observed["kv"][slab]["append_pos_per_token"]),
                [_TOKEN0_APPEND_POS, _TOKEN1_APPEND_POS])

    def test_terminal_cursor_is_eight(self) -> None:
        self.assertEqual(self.observed["kv"]["terminal_cursor"],
                         _KV_TERMINAL_CURSOR)

    def test_read_view_span_growth(self) -> None:
        for slab in ("k_slab", "v_slab"):
            self.assertEqual(
                list(self.observed["kv"][slab]["read_view_nbytes_per_token"]),
                [_TOKEN0_READ_VIEW_NBYTES, _TOKEN1_READ_VIEW_NBYTES])

    def test_scores_key_length_growth(self) -> None:
        self.assertEqual(list(self.observed["kv"]["scores_T_per_token"]),
                         [_TOKEN0_SCORES_T, _TOKEN1_SCORES_T])

    # ---- boundary: independent t1 input -----------------------------------
    def test_t1_input_is_independent_position7(self) -> None:
        num = self.observed["numeric"]
        self.assertEqual(num.get("x0_t0_sha"), _X0_T0_SHA)
        self.assertEqual(num.get("x0_t1_sha"), _X0_T1_SHA)
        # x0_t1 is NOT x0_t0 and (critically) NOT token0's block output.
        self.assertNotEqual(num.get("x0_t1_sha"), num.get("x0_t0_sha"))
        self.assertNotEqual(num.get("x0_t1_sha"), _TOKEN0_BLOCK_OUT_SHA)

    # ---- boundary: KV prefix preservation ---------------------------------
    def test_kv_old_prefix_unchanged_by_token1(self) -> None:
        for slab in ("k_slab", "v_slab"):
            s = self.observed["kv"][slab]
            self.assertTrue(s["token1_prefix_unchanged"])
            self.assertEqual(s["token1_prefix_nbytes"],
                             _TOKEN1_UNCHANGED_PREFIX_NBYTES)
            self.assertEqual(s["token1_new_row_byte_offset"],
                             _TOKEN1_NEW_ROW_BYTE_OFFSET)
        self.assertIs(self.observed["kv"]["init_prefix_preserved"], True)

    # ---- boundary: single pool (not copied to 88) -------------------------
    def test_single_pool_not_duplicated(self) -> None:
        p = self.observed["pool"]
        self.assertEqual(p["distinct_pools_reserved"], 1)
        self.assertEqual(p["total_roles_reserved"], _BUCKET_COUNT)
        self.assertEqual(p["n_acquire"], _LOOP_RESIDENT_ACQUIRE)
        self.assertEqual(p["n_recycle"], _LOOP_RESIDENT_RECYCLE)
        self.assertEqual(p["n_miss"], 0)

    # ---- boundary: capacity ------------------------------------------------
    def test_capacity_not_exceeded(self) -> None:
        self.assertLess(_TOKEN1_APPEND_POS, _KV_CAPACITY)
        self.assertLessEqual(_TOKEN1_READ_VIEW_NBYTES, _KV_SLAB_NBYTES)
        for slab in ("k_slab", "v_slab"):
            self.assertEqual(self.observed["kv"][slab]["nbytes"],
                             _KV_SLAB_NBYTES)

    # ---- boundary: close state --------------------------------------------
    def test_close_state_zeroed(self) -> None:
        p = self.observed["pool"]
        self.assertEqual(p["checked_out_after_close"], 0)
        self.assertEqual(p["live_after_close"], 0)
        self.assertIs(p["baseline_scratch_used"], False)

    # ---- illegal-input: prove the contract is discriminating --------------
    def test_reject_reordered_second_token(self) -> None:
        bad = copy.deepcopy(self.observed)
        # swap the second token's slice to a re-ordered replay.
        bad["trace"]["per_token_dispatch_modes"][1] = list(
            reversed(_BLOCK_INVOKE_ORDER))
        bad["trace"]["loop_dispatch_modes"] = (
            _BLOCK_INVOKE_ORDER + list(reversed(_BLOCK_INVOKE_ORDER)))
        with self.assertRaises(_ShadowRefusal):
            _shadow_loop_trace(bad["trace"])

    def test_reject_forbidden_mode_518(self) -> None:
        bad = copy.deepcopy(self.observed)
        bad["trace"]["loop_dispatch_modes"][0] = _FORBIDDEN_MODE
        with self.assertRaises(_ShadowRefusal):
            _shadow_loop_trace(bad["trace"])

    def test_reject_kv_fd_change_across_tokens(self) -> None:
        bad = copy.deepcopy(self.observed)
        fds = list(bad["kv"]["k_slab"]["fd_per_token"])
        fds[1] = fds[0] + 1
        bad["kv"]["k_slab"]["fd_per_token"] = fds
        with self.assertRaises(_ShadowRefusal):
            _shadow_kv_cross_token(bad["kv"])

    def test_reject_append_pos_skip(self) -> None:
        bad = copy.deepcopy(self.observed)
        bad["kv"]["k_slab"]["append_pos_per_token"] = [6, 8]
        with self.assertRaises(_ShadowRefusal):
            _shadow_kv_cross_token(bad["kv"])

    def test_reject_prefix_mutation(self) -> None:
        bad = copy.deepcopy(self.observed)
        bad["kv"]["v_slab"]["token1_prefix_unchanged"] = False
        with self.assertRaises(_ShadowRefusal):
            _shadow_kv_cross_token(bad["kv"])

    def test_reject_inter_token_bulk_d2h(self) -> None:
        bad = copy.deepcopy(self.observed)
        bad["kv"]["k_slab"]["inter_token_bulk_d2h_bytes"] = _KV_ROW_NBYTES
        with self.assertRaises(_ShadowRefusal):
            _shadow_kv_cross_token(bad["kv"])

    def test_reject_pool_copied_to_88(self) -> None:
        bad = copy.deepcopy(self.observed)
        bad["pool"]["distinct_pools_reserved"] = 2
        with self.assertRaises(_ShadowRefusal):
            _shadow_pool_reuse(bad["pool"])

    def test_reject_pool_miss(self) -> None:
        bad = copy.deepcopy(self.observed)
        bad["pool"]["n_miss"] = 1
        with self.assertRaises(_ShadowRefusal):
            _shadow_pool_reuse(bad["pool"])

    def test_reject_live_after_close(self) -> None:
        bad = copy.deepcopy(self.observed)
        bad["pool"]["live_after_close"] = 1
        with self.assertRaises(_ShadowRefusal):
            _shadow_pool_reuse(bad["pool"])

    def test_reject_wrong_token1_block_out(self) -> None:
        bad = copy.deepcopy(self.observed)
        bad["numeric"]["token1_block_out_sha"] = _TOKEN0_BLOCK_OUT_SHA
        with self.assertRaises(_ShadowRefusal):
            _shadow_loop_numerics(bad["numeric"])

    def test_reject_persistent_high_water_drift(self) -> None:
        bad = copy.deepcopy(self.observed)
        bad["lifecycle"]["persistent_high_water"] = 3
        with self.assertRaises(_ShadowRefusal):
            _shadow_loop_high_water(bad["lifecycle"])


if __name__ == "__main__":
    unittest.main()
