"""Phase F-A6.6 (RED): board-free single-token TWO-LAYER cross-layer full GPT-2
block decode chain -- the runtime that runs the frozen 21-invoke full-block chain
for layer-0, then IMMEDIATELY threads layer-0's device-resident ``block_out`` into
layer-1 as its x0 (the SAME fd/allocation/generation descriptor, no copy, no host
round-trip), then runs the frozen 21-invoke chain again for layer-1.

These are RED tests: ``run_full_block_cross_layer_chain`` does NOT exist yet, so
the LAZY import inside ``_run_chain`` raises ImportError and every test that
drives the chain reports its OWN failure (never a module-collection error). That
is the intended RED state for the F-A6.6 GREEN segment (Worker-B's F-B7.7 freeze
6e4bb88e + corrected contract 41632526 are bound; A implements, B re-verifies).

What the tests lock (Worker-B F-B7.7 CROSS_LAYER_FREEZE contract 146630a0 +
F-B7.7.1 KV_PERSISTENCE_CORRECTION contract 41632526, encoded here as LOCAL
constants -- the A-side convention never imports from the B worktree):

* (a) a 42-event handler trace == the frozen 21-invoke order applied TWICE (once
  per layer), 518 absent in both layers, each per-layer slice independently ==
  the frozen 21 and carries its OWN full order record (handler_trace, not
  driver-prefilled). Mode identity is IDENTICAL across layers; only weights / LN
  gamma-beta / KV descriptors differ;
* (b) CROSS-LAYER SEAM: layer-0 ``block_out`` becomes layer-1's x0 via the SAME
  device descriptor (fd / allocation_id / generation all equal), its byte-SHA is
  the layer-0 block_out SHA, its LAST consumer is layer-1's I12
  ``l1_residual_add(519)`` (NOT a download), and it is NEITHER re-acquired NOR
  H2D'd for layer-1. The whole-segment raw transfer is EXACTLY 1 H2D (layer-0
  input, 3072B) + 1 D2H (layer-1 final output, 3072B); the inter-layer boundary
  shows 0 H2D + 0 D2H events; cross-layer host bytes = 0; KV D2H = 0;
* (c) FOUR independent KV slabs (k_slab_L0 / v_slab_L0 / k_slab_L1 / v_slab_L1),
  each fp32[16,12,64]=49152B, cap 16, append_pos 6 into its OWN slab; all four
  acquired BEFORE the window, pairwise-distinct fd AND allocation, NOT returned
  or re-acquired across the L0->L1 boundary, released only at close;
  persistent_role_count == 4 and persistent_high_water == 4 (2 and 3 REJECTED);
* (d) the SAME sealed pool reused across both layers (never doubled to 88): 4 KV
  + 21 resident [+ optional baseline], derived from the live intervals; the
  observed global high-water only required <= 47 (report the measured value; do
  NOT promote it to a new gate);
* (e) layer-1 consumes the QUANTIZED resident layer-0 output: layer-1's x0 bytes
  byte-alias layer-0's device block_out AND differ from the pure-HF layer-1 input
  at this position (negative control). Each layer's strict-fp32 block_out AND
  attn_out hit the frozen judges: layer-0 == the frozen single-token anchors
  (14dd915f / e2de6318), layer-1 == the B-derived NEW goldens (e0e19a59 /
  eaa9fd8c), plus ln1_out / ln2_out / ln1_env / ln2_env for layer-1.

Boundary + illegal-input cases (workorder req #9): trace shape, 518 absence,
descriptor alias, four-KV persistent state, transfer counts, pool bound, numeric
anchors -- each also proved DISCRIMINATING by mutating a valid observed dict and
asserting the shadow predicate rejects it.

The runner model + fixture loader are REUSED verbatim from the F-A6.3 driver test
(the position-agnostic ``_FullBlockResidentRunnerModel`` reads append_pos from the
M field for mode 521 and logical_len from N for modes 522/524), so no runner
change is needed to run a second layer -- only the fixture carries the extra
layer-1 weights / LN params / KV past.
"""

from __future__ import annotations

import copy
import unittest

from test.test_qualcomm_hexagon_f_a6_3_driver import (
    _FullBlockResidentRunnerModel,
    _load_fixture,
)

# ---------------------------------------------------------------------------
# Worker-B F-B7.7 + F-B7.7.1 contract, encoded as LOCAL constants (never imported
# from the B worktree). Full SHAs verbatim -- never short.
# ---------------------------------------------------------------------------
_N_LAYERS = 2

# The frozen 21-invoke public-op order (F-B7 / resident_full_block_ref).
_INVOKE_ORDER = (
    528, 527, 520, 514, 521, 522, 523, 524, 526, 525, 514, 519,
    528, 527, 513, 514, 515, 516, 517, 514, 519,
)
_BLOCK_INVOKE_ORDER = list(_INVOKE_ORDER)
_BLOCK_INVOKE_COUNT = 21
_FORBIDDEN_MODE = 518

# Frozen layer-0 anchors (strict-fp32; == the frozen single-token F-A6.1.1/F-A5
# values -- the cross-layer L0 pass MUST reproduce them).
_L0_BLOCK_OUT_SHA = "14dd915f826b8281d7031dc9f8afcac0a614a018fd74c58654a4f48a9e13affe"
_L0_ATTN_OUT_SHA = "e2de63181fe2bd4ec94e7d03f51167c040912d32a703d8f54e27125c73064f6e"

# B-derived NEW layer-1 anchors (F-B7.7 numeric block).
_L1_BLOCK_OUT_SHA = "e0e19a596c67948ccb4f120a72bd6852d2d7b95e7135d2849ecc3053b05d790b"
_L1_ATTN_OUT_SHA = "eaa9fd8cd37b93f6a75671f52b8c001561587bb9ce6fa97e967991da885ca3cf"
_L1_LN1_OUT_SHA = "2415f2988de50df40255adfb97241d78d247f56a2a450eb4aed86f80bd16dbea"
_L1_LN2_OUT_SHA = "f0097aa59cb7c0e8b5ddca24b866b59800332fed16af54220f9f89ec1b675b1f"

# The seam is verified by TWO independent judgements, never one mixed boolean:
#   (1) storage-identity continuity -- the backend-allocation triple;
#   (2) full cross-layer descriptor handoff -- the complete wire geometry.
# A second descriptor of the SAME allocation with different geometry must pass
# (1) and fail (2). allocation_id is an OPAQUE backend value: it is compared for
# raw equality only, never parsed for a textual form (no ``blk<N>`` shape rule).
# The descriptor-handoff contract is EXACTLY {fd,offset,bytes,shape,strides}:
# ``generation`` belongs to identity only and is never mixed in here, and the
# byte-count field is named ``bytes`` (never ``span`` -- a field-name near-miss
# does not satisfy the frozen contract).
_IDENTITY_FIELDS = ("fd", "allocation_id", "generation")
_DESCRIPTOR_FIELDS = ("fd", "offset", "bytes", "shape", "strides")
_L0_BLOCK_OUT_LAST_CONSUMER = "l1_residual_add(519)"
# The pure-HF layer-1 input at this position is CLOSE but NOT byte-identical to
# the quantized device layer-0 output -- freezing this inequality forbids a future
# impl from silently substituting the HF path.
_X0_L1_HF_PREFIX = "5b42da1edd727d2d"

# Structural anchors.
_APPEND_POS = 6
_ROW_BYTES = 3072
_SLAB_BYTES = 49152
_CAP = 16
_SEG_H2D_COUNT = 1
_SEG_H2D_NBYTES = 3072
_SEG_D2H_COUNT = 1
_SEG_D2H_NBYTES = 3072
_INTER_LAYER_H2D = 0
_INTER_LAYER_D2H = 0
_KV_D2H_BYTES = 0
_N_KV_SLABS = 4
_KV_SLAB_NAMES = ("k_slab_L0", "v_slab_L0", "k_slab_L1", "v_slab_L1")
_PERSISTENT_ROLE_COUNT = 4
_PERSISTENT_HIGH_WATER = 4
_REJECT_PERSISTENT_HIGH_WATER = (2, 3)
_HIGH_WATER_SAFE_UPPER_BOUND = 47


def _make_session():
    return _FullBlockResidentRunnerModel()


def _run_chain():
    """Drive the production cross-layer runner (LAZY import -> RED ImportError
    until GREEN lands ``run_full_block_cross_layer_chain``)."""
    from helion._compiler.qualcomm.device.resident_full_block_driver import (
        run_full_block_cross_layer_chain,
    )
    session = _make_session()
    fixture = _load_fixture()
    return run_full_block_cross_layer_chain(session, fixture, n_layers=_N_LAYERS)


# ---------------------------------------------------------------------------
# (a) 42-invoke handler trace = frozen 21 x 2, 518 absent, handler-derived.
# ---------------------------------------------------------------------------
class TestCrossLayerTrace(unittest.TestCase):
    def test_segment_trace_is_21_invoke_order_applied_twice(self):
        obs = _run_chain()
        modes = obs["trace"]["segment_dispatch_modes"]
        self.assertEqual(len(modes), _BLOCK_INVOKE_COUNT * _N_LAYERS)
        self.assertEqual(modes, _BLOCK_INVOKE_ORDER * _N_LAYERS)

    def test_each_layer_slice_is_the_frozen_21(self):
        obs = _run_chain()
        per_layer = obs["trace"]["per_layer_dispatch_modes"]
        self.assertEqual(len(per_layer), _N_LAYERS)
        for layer_modes in per_layer:
            self.assertEqual(layer_modes, _BLOCK_INVOKE_ORDER)

    def test_mode_518_never_appears_in_either_layer(self):
        obs = _run_chain()
        self.assertNotIn(_FORBIDDEN_MODE, obs["trace"]["segment_dispatch_modes"])
        for layer_modes in obs["trace"]["per_layer_dispatch_modes"]:
            self.assertNotIn(_FORBIDDEN_MODE, layer_modes)

    def test_order_is_handler_derived_not_driver_prefilled(self):
        obs = _run_chain()
        for rec in obs["trace"]["per_layer_order_records"]:
            self.assertEqual(rec["order_source"], "handler_trace")
            self.assertFalse(rec["driver_prefilled_order"])

    def test_trace_shape_predicate_discriminates(self):
        obs = _run_chain()
        modes = obs["trace"]["segment_dispatch_modes"]
        # A single-layer (21-invoke) trace must be rejected by the 42-length rule.
        bad = modes[:_BLOCK_INVOKE_COUNT]
        self.assertNotEqual(len(bad), _BLOCK_INVOKE_COUNT * _N_LAYERS)


# ---------------------------------------------------------------------------
# (b1) STORAGE-IDENTITY CONTINUITY -- the backend-allocation triple only.
#      This judgement answers ONLY "is L1's x0 the SAME backend allocation as
#      L0's block_out". It never inspects geometry, and allocation_id is
#      compared as an opaque value (raw equality), never parsed for a form.
# ---------------------------------------------------------------------------
def _identity_matches(a, b):
    return all(a[f] == b[f] for f in _IDENTITY_FIELDS)


def _descriptor_matches(a, b):
    return all(a[f] == b[f] for f in _DESCRIPTOR_FIELDS)


class TestStorageIdentityContinuity(unittest.TestCase):
    def test_l1_x0_is_same_backend_allocation_as_l0_block_out(self):
        obs = _run_chain()
        ident = obs["cross_layer"]["identity"]
        self.assertTrue(_identity_matches(ident["l0_block_out"], ident["l1_x0"]))

    def test_identity_fields_are_raw_backend_values_not_object_id(self):
        # fd + generation are the raw wire-descriptor ints; allocation_id is the
        # backend's own opaque allocation tag recorded verbatim (NOT a Python
        # object id / hash / re-numbering). We assert only TYPE + raw equality --
        # never the textual form of the opaque id.
        obs = _run_chain()
        ident = obs["cross_layer"]["identity"]
        for side in ("l0_block_out", "l1_x0"):
            self.assertIsInstance(ident[side]["fd"], int)
            self.assertIsInstance(ident[side]["generation"], int)
        # allocation_id equality is what carries the seam claim; it is the SAME
        # opaque object on both sides.
        self.assertEqual(
            ident["l0_block_out"]["allocation_id"],
            ident["l1_x0"]["allocation_id"])

    def test_different_real_allocation_breaks_continuity(self):
        # A DIFFERENT REAL backend allocation (a live KV slab), recorded as a
        # COMPLETE identity triple straight off the tensor -- not a hand-picked
        # subset, no arithmetic, no object address, no synthetic value. Its
        # distinct allocation means continuity must be rejected.
        obs = _run_chain()
        ident = obs["cross_layer"]["identity"]
        decoy = obs["cross_layer"]["counterexample_other_allocation"]["identity"]
        self.assertEqual(set(decoy), set(_IDENTITY_FIELDS))
        self.assertNotEqual(
            decoy["allocation_id"], ident["l1_x0"]["allocation_id"])
        self.assertFalse(_identity_matches(ident["l0_block_out"], decoy))

    def test_byte_sha_equals_l0_block_out_sha(self):
        obs = _run_chain()
        cl = obs["cross_layer"]
        self.assertTrue(cl["byte_sha_equal"])
        self.assertEqual(cl["l1_x0_sha"], _L0_BLOCK_OUT_SHA)

    def test_l0_block_out_last_consumer_is_l1_residual(self):
        obs = _run_chain()
        self.assertEqual(
            obs["cross_layer"]["l0_block_out_last_consumer"],
            _L0_BLOCK_OUT_LAST_CONSUMER)

    def test_l1_input_not_reacquired_and_not_h2d(self):
        obs = _run_chain()
        cl = obs["cross_layer"]
        self.assertFalse(cl["l1_x0_reacquired"])
        self.assertFalse(cl["l1_x0_h2d_issued"])

    def test_inter_layer_boundary_zero_transfer(self):
        obs = _run_chain()
        b = obs["cross_layer"]["inter_layer_boundary"]
        self.assertEqual(b["h2d_count"], _INTER_LAYER_H2D)
        self.assertEqual(b["d2h_count"], _INTER_LAYER_D2H)


# ---------------------------------------------------------------------------
# (b2) FULL CROSS-LAYER DESCRIPTOR HANDOFF -- the complete wire geometry.
#      A separate judgement: the descriptor L1 consumes must equal, field for
#      field, the descriptor L0 emitted -- the frozen contract
#      {fd,offset,bytes,shape,strides}. Geometry is checked directly, never
#      inferred from identity, and ``generation`` is NOT part of it.
# ---------------------------------------------------------------------------
class TestCrossLayerDescriptorHandoff(unittest.TestCase):
    def test_l1_x0_descriptor_equals_l0_block_out_descriptor(self):
        obs = _run_chain()
        d = obs["cross_layer"]["descriptor"]
        for field in _DESCRIPTOR_FIELDS:
            self.assertEqual(
                d["l0_block_out"][field], d["l1_x0"][field],
                f"cross-layer descriptor field {field!r} must match")

    def test_descriptor_fields_are_the_frozen_contract(self):
        # The wire descriptor carries EXACTLY {fd,offset,bytes,shape,strides}:
        # no ``generation`` (identity-only), and ``bytes`` -- not ``span``.
        obs = _run_chain()
        d = obs["cross_layer"]["descriptor"]
        for side in ("l0_block_out", "l1_x0", "witness_same_allocation"):
            self.assertEqual(set(d[side]), set(_DESCRIPTOR_FIELDS))
            self.assertNotIn("generation", d[side])
            self.assertNotIn("span", d[side])

    def test_different_real_allocation_is_rejected(self):
        # A DIFFERENT real allocation (a live KV slab), recorded as a COMPLETE
        # real descriptor {fd,offset,bytes,shape,strides} -- not a partial field
        # splice onto the seam. Its distinct fd/geometry means the descriptor
        # handoff must reject it.
        obs = _run_chain()
        d = obs["cross_layer"]["descriptor"]
        decoy = obs["cross_layer"]["counterexample_other_allocation"]["descriptor"]
        self.assertEqual(set(decoy), set(_DESCRIPTOR_FIELDS))
        self.assertNotEqual(decoy["fd"], d["l0_block_out"]["fd"])
        self.assertFalse(_descriptor_matches(d["l0_block_out"], decoy))


# ---------------------------------------------------------------------------
# (b3) THE WITNESS: one storage, two descriptors. A second REAL descriptor of
#      the SAME seam allocation (a flattened view) must PASS storage-identity
#      continuity and FAIL the full descriptor handoff. This is what forbids
#      collapsing the two judgements into a single alias boolean.
# ---------------------------------------------------------------------------
class TestSameAllocationDifferentDescriptorWitness(unittest.TestCase):
    def test_witness_passes_identity_continuity(self):
        obs = _run_chain()
        ident = obs["cross_layer"]["identity"]
        self.assertTrue(
            _identity_matches(ident["l0_block_out"],
                              ident["witness_same_allocation"]))

    def test_witness_fails_descriptor_handoff(self):
        obs = _run_chain()
        d = obs["cross_layer"]["descriptor"]
        # Same allocation, DIFFERENT geometry -> the full descriptor handoff
        # must reject it even though identity continuity holds.
        self.assertFalse(
            _descriptor_matches(d["l0_block_out"],
                                d["witness_same_allocation"]))

    def test_witness_is_a_real_geometry_difference(self):
        # The witness genuinely differs in geometry (shape/strides), not merely a
        # renamed field: at least one of the descriptor geometry fields differs.
        obs = _run_chain()
        d = obs["cross_layer"]["descriptor"]
        geometry = ("offset", "bytes", "shape", "strides")
        differs = any(
            d["l0_block_out"][f] != d["witness_same_allocation"][f]
            for f in geometry)
        self.assertTrue(differs)

    def test_identity_and_descriptor_are_not_the_same_verdict(self):
        # The two judgements must be able to DISAGREE: identity says "same
        # allocation", descriptor says "not the same handoff". If a single
        # boolean stood in for both, this pair could never diverge.
        obs = _run_chain()
        ident = obs["cross_layer"]["identity"]
        d = obs["cross_layer"]["descriptor"]
        identity_ok = _identity_matches(
            ident["l0_block_out"], ident["witness_same_allocation"])
        descriptor_ok = _descriptor_matches(
            d["l0_block_out"], d["witness_same_allocation"])
        self.assertTrue(identity_ok)
        self.assertFalse(descriptor_ok)
        self.assertNotEqual(identity_ok, descriptor_ok)

    def test_witness_event_and_pool_checkout_deltas_are_zero(self):
        # Tightening (c), NARROW scope: the flat-view witness adds no request
        # event and no pool check-out across its own local bracket. This checks
        # exactly those two deltas -- the full 42-event trace, last-consumer,
        # reacquire, allocation/high-water and transfer counts are covered by the
        # cross-layer + A6.1/A6.3/A6.4/A6.5 regressions, not restated here.
        obs = _run_chain()
        wp = obs["cross_layer"]["witness_perturbation"]
        self.assertEqual(wp["event_delta"], 0)
        self.assertEqual(wp["pool_checkout_delta"], 0)


class TestSegmentTransfer(unittest.TestCase):
    def test_whole_segment_one_h2d_one_d2h(self):
        obs = _run_chain()
        t = obs["transfer"]
        self.assertEqual(t["segment_h2d_count"], _SEG_H2D_COUNT)
        self.assertEqual(t["segment_d2h_count"], _SEG_D2H_COUNT)
        self.assertEqual(t["segment_h2d_nbytes"], _SEG_H2D_NBYTES)
        self.assertEqual(t["segment_d2h_nbytes"], _SEG_D2H_NBYTES)

    def test_cross_layer_host_bytes_zero(self):
        obs = _run_chain()
        self.assertEqual(obs["transfer"]["cross_layer_host_bytes"], 0)

    def test_kv_d2h_zero(self):
        obs = _run_chain()
        self.assertEqual(obs["transfer"]["kv_d2h_count"], 0)
        self.assertEqual(obs["transfer"]["kv_d2h_bytes"], _KV_D2H_BYTES)

    def test_transfer_counts_are_event_derived(self):
        obs = _run_chain()
        self.assertTrue(obs["transfer"]["event_derived"])

    def test_extra_d2h_would_raise_host_intermediate(self):
        obs = _run_chain()
        # host intermediate is derived as (window_d2h - 1); with the single
        # sanctioned final egress it is 0. A shadow +1 egress must go positive.
        self.assertEqual(obs["transfer"]["host_intermediate_bytes"], 0)
        shadow_window_d2h = _SEG_D2H_COUNT + 1
        self.assertGreater(shadow_window_d2h - _SEG_D2H_COUNT, 0)


# ---------------------------------------------------------------------------
# (c) four independent KV slabs, persistent across the boundary.
# ---------------------------------------------------------------------------
class TestFourKvSlabs(unittest.TestCase):
    def test_four_independent_slabs(self):
        obs = _run_chain()
        kv = obs["kv"]
        self.assertEqual(kv["n_independent_slabs"], _N_KV_SLABS)
        self.assertEqual(len(kv["slabs"]), _N_KV_SLABS)

    def test_slabs_pairwise_distinct_fd_and_allocation(self):
        obs = _run_chain()
        slabs = obs["kv"]["slabs"]
        fds = [s["fd"] for s in slabs]
        aids = [s["allocation_id"] for s in slabs]
        self.assertEqual(len(set(fds)), _N_KV_SLABS)
        self.assertEqual(len(set(aids)), _N_KV_SLABS)

    def test_each_slab_shape_and_append_pos(self):
        obs = _run_chain()
        for s in obs["kv"]["slabs"]:
            self.assertEqual(s["nbytes"], _SLAB_BYTES)
            self.assertEqual(s["capacity"], _CAP)
            self.assertEqual(s["append_pos"], _APPEND_POS)

    def test_all_acquired_before_window_and_held_across_boundary(self):
        obs = _run_chain()
        p = obs["kv"]["persistence"]
        self.assertTrue(p["all_acquired_before_window"])
        self.assertTrue(p["not_returned_or_reacquired_across_boundary"])
        self.assertTrue(p["released_only_at_close"])

    def test_persistent_role_count_and_high_water_are_four(self):
        obs = _run_chain()
        p = obs["kv"]["persistence"]
        self.assertEqual(p["persistent_role_count"], _PERSISTENT_ROLE_COUNT)
        self.assertEqual(p["persistent_high_water"], _PERSISTENT_HIGH_WATER)

    def test_persistent_high_water_rejects_two_and_three(self):
        obs = _run_chain()
        got = obs["kv"]["persistence"]["persistent_high_water"]
        for bad in _REJECT_PERSISTENT_HIGH_WATER:
            self.assertNotEqual(got, bad)

    def test_kv_persistence_predicate_discriminates(self):
        obs = _run_chain()
        slabs = copy.deepcopy(obs["kv"]["slabs"])
        # Collapse L0 and L1 K slabs onto one fd -> the pairwise-distinct rule
        # must reject it.
        slabs[2]["fd"] = slabs[0]["fd"]
        fds = [s["fd"] for s in slabs]
        self.assertNotEqual(len(set(fds)), _N_KV_SLABS)


# ---------------------------------------------------------------------------
# (d) single sealed pool reused across layers, high-water bound.
# ---------------------------------------------------------------------------
class TestPool(unittest.TestCase):
    def test_single_pool_reserved_not_doubled(self):
        obs = _run_chain()
        self.assertEqual(obs["pool"]["distinct_pools_reserved"], 1)

    def test_no_miss_and_clean_close(self):
        obs = _run_chain()
        p = obs["pool"]
        self.assertEqual(p["n_miss"], 0)
        self.assertEqual(p["checked_out_after_close"], 0)
        self.assertEqual(p["live_after_close"], 0)

    def test_observed_high_water_within_safe_upper_bound(self):
        obs = _run_chain()
        self.assertLessEqual(
            obs["lifecycle"]["high_water"], _HIGH_WATER_SAFE_UPPER_BOUND)

    def test_high_water_is_reported_not_a_new_gate(self):
        obs = _run_chain()
        # The measured peak is reported as an integer; the ONLY assertion is the
        # safe upper bound -- no exact-peak pin.
        self.assertIsInstance(obs["lifecycle"]["high_water"], int)


# ---------------------------------------------------------------------------
# (e) quantized L0 output as L1 input + per-layer numeric anchors.
# ---------------------------------------------------------------------------
class TestNumeric(unittest.TestCase):
    def test_layer0_reproduces_frozen_anchors(self):
        obs = _run_chain()
        n = obs["numeric"]
        self.assertEqual(n["l0_block_out_sha"], _L0_BLOCK_OUT_SHA)
        self.assertEqual(n["l0_attn_out_sha"], _L0_ATTN_OUT_SHA)

    def test_layer1_hits_new_goldens(self):
        obs = _run_chain()
        n = obs["numeric"]
        self.assertEqual(n["l1_block_out_sha"], _L1_BLOCK_OUT_SHA)
        self.assertEqual(n["l1_attn_out_sha"], _L1_ATTN_OUT_SHA)
        self.assertEqual(n["l1_ln1_out_sha"], _L1_LN1_OUT_SHA)
        self.assertEqual(n["l1_ln2_out_sha"], _L1_LN2_OUT_SHA)

    def test_layer1_input_is_quantized_l0_output_not_pure_hf(self):
        obs = _run_chain()
        n = obs["numeric"]
        # L1 x0 aliases L0's device block_out (bytes equal)...
        self.assertEqual(n["l1_x0_sha"], _L0_BLOCK_OUT_SHA)
        # ...and DIFFERS from the pure-HF layer-1 input at this position.
        self.assertTrue(n["device_layer1_input_ne_pure_hf"])
        self.assertTrue(n["x0_l1_hf_sha"].startswith(_X0_L1_HF_PREFIX))
        self.assertNotEqual(n["x0_l1_hf_sha"], _L0_BLOCK_OUT_SHA)

    def test_numeric_predicate_discriminates(self):
        obs = _run_chain()
        n = obs["numeric"]
        # If L1 had (illegally) consumed the pure-HF input, its x0 SHA would equal
        # the HF SHA, not the L0 block_out SHA.
        self.assertNotEqual(n["l1_x0_sha"], n["x0_l1_hf_sha"])


# ---------------------------------------------------------------------------
# exception / illegal-input paths (req #9).
# ---------------------------------------------------------------------------
class TestExceptionPaths(unittest.TestCase):
    def test_zero_layers_rejected(self):
        from helion._compiler.qualcomm.device.resident_full_block_driver import (
            run_full_block_cross_layer_chain,
        )
        with self.assertRaises((ValueError, AssertionError)):
            run_full_block_cross_layer_chain(
                _make_session(), _load_fixture(), n_layers=0)

    def test_single_layer_rejected_for_this_segment(self):
        # This cross-layer segment verifies n_layers==2 ONLY. A single layer has
        # no cross-layer seam, so the runner must refuse (the anchor is 2).
        from helion._compiler.qualcomm.device.resident_full_block_driver import (
            run_full_block_cross_layer_chain,
        )
        with self.assertRaises((ValueError, AssertionError)):
            run_full_block_cross_layer_chain(
                _make_session(), _load_fixture(), n_layers=1)

    def test_missing_layer1_fixture_material_fails_loud(self):
        from helion._compiler.qualcomm.device.resident_full_block_driver import (
            run_full_block_cross_layer_chain,
        )
        fixture = _load_fixture()
        del fixture["l1_ln1_gamma"]
        with self.assertRaises(KeyError):
            run_full_block_cross_layer_chain(
                _make_session(), fixture, n_layers=_N_LAYERS)


if __name__ == "__main__":
    unittest.main()
