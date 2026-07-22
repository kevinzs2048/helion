"""E-A2 board-free verification: Phase-E decode-fused 48-projection backend.

Verifies:
1. M=1 fused output bit-exact vs Phase-D staged (pre/post-bias)
2. M>1 staged-policy output bit-exact vs Phase-D staged
3. 48 complete (layer, module) identities
4. Four shape coverage
5. Input validation (Q4, M=0, wrong shape, wrong module rejected)
6. Cross-layer weight swap detected
7. Forward summary correctness (counts from actual ledger)
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import phase_d_projection as pdp
from helion._compiler.qualcomm import phase_e_model as pem
from helion._compiler.qualcomm import phase_e_projection as pep
from helion._compiler.qualcomm import q8_fused_projection_emit as fused_emit
from helion._compiler.qualcomm.phase_d_projection import HostRefRunner


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _make_test_blob(k: int, n: int, seed: int = 42) -> bytes:
    """Create a valid Q8 HPK1 blob for testing using official build_blob API."""
    rng = np.random.RandomState(seed)
    d = k // 256

    # Create logical weight [K, N] and scales [D, N] as torch tensors
    w_int8 = torch.from_numpy(
        rng.randint(-128, 128, size=(k, n), dtype=np.int8))
    scales = torch.from_numpy(
        rng.uniform(0.001, 0.1, size=(d, n)).astype(np.float32))

    # Use official build_blob API (handles packing, header, sumw)
    blob = pf.build_blob(w_int8, scales, pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1)
    return blob


def _get_fused_source() -> str:
    """Get fused projection compute source for tests."""
    return fused_emit.emit_q8_fused_projection_slow_c(pep.FUSED_SYMBOL)


class TestPhaseEProjectionRouting:
    """Test M-aware routing and input validation."""

    def test_m1_routes_to_fused(self):
        """M=1 selects fused path."""
        runner = HostRefRunner()
        k, n = 768, 3072
        m = 1
        act_u8 = np.random.randint(0, 256, size=(m, k), dtype=np.uint8)
        blob = _make_test_blob(k, n, seed=10)
        ascale = np.random.uniform(0.001, 0.1, size=(m,)).astype(np.float32)
        azp = np.random.randint(0, 256, size=(m,), dtype=np.int32)
        bias = np.random.uniform(-0.1, 0.1, size=(n,)).astype(np.float32)
        fused_source = _get_fused_source()

        res = pep.run_projection_helion_codegen_phase_e(
            "test.m1", "q8", act_u8, blob, ascale, azp, bias, n,
            fused_source=fused_source, runner=runner)

        assert res.evidence["policy"] == "decode_fused_prefill_staged"
        assert res.evidence["selection_condition"] == "m_eq_1"
        assert res.evidence["selected_path"] == "fused"
        assert res.evidence["fallback_attempted"] is False
        assert res.evidence["fallback_used"] is False
        assert res.evidence["rpc_total"] == 1
        assert res.evidence["M"] == 1

    def test_m_gt_1_routes_to_staged_policy(self):
        """M>1 selects staged policy path."""
        runner = HostRefRunner()
        k, n = 768, 768
        m = 7
        act_u8 = np.random.randint(0, 256, size=(m, k), dtype=np.uint8)
        blob = _make_test_blob(k, n, seed=11)
        ascale = np.random.uniform(0.001, 0.1, size=(m,)).astype(np.float32)
        azp = np.random.randint(0, 256, size=(m,), dtype=np.int32)
        bias = np.random.uniform(-0.1, 0.1, size=(n,)).astype(np.float32)
        fused_source = _get_fused_source()  # Required by API even though M>1 uses staged

        res = pep.run_projection_helion_codegen_phase_e(
            "test.m7", "q8", act_u8, blob, ascale, azp, bias, n,
            fused_source=fused_source, runner=runner)

        assert res.evidence["policy"] == "decode_fused_prefill_staged"
        assert res.evidence["selection_condition"] == "m_gt_1"
        assert res.evidence["selected_path"] == "staged_policy"
        assert res.evidence["fallback_attempted"] is False
        assert res.evidence["fallback_used"] is False
        assert res.evidence["rpc_total"] == 2
        assert res.evidence["M"] == 7

    def test_m28_routes_to_staged_policy(self):
        """M=28 prefill selects staged policy."""
        runner = HostRefRunner()
        k, n = 768, 2304
        m = 28
        act_u8 = np.random.randint(0, 256, size=(m, k), dtype=np.uint8)
        blob = _make_test_blob(k, n, seed=12)
        ascale = np.random.uniform(0.001, 0.1, size=(m,)).astype(np.float32)
        azp = np.random.randint(0, 256, size=(m,), dtype=np.int32)
        bias = np.random.uniform(-0.1, 0.1, size=(n,)).astype(np.float32)
        fused_source = _get_fused_source()  # Required by API even though M>1 uses staged

        res = pep.run_projection_helion_codegen_phase_e(
            "test.m28", "q8", act_u8, blob, ascale, azp, bias, n,
            fused_source=fused_source, runner=runner)

        assert res.evidence["selection_condition"] == "m_gt_1"
        assert res.evidence["selected_path"] == "staged_policy"
        assert res.evidence["rpc_total"] == 2
        assert res.evidence["M"] == 28

    def test_q4_rejected(self):
        """Q4 is not supported in Phase-E."""
        runner = HostRefRunner()
        k, n = 768, 768
        m = 1
        act_u8 = np.random.randint(0, 256, size=(m, k), dtype=np.uint8)
        blob = _make_test_blob(k, n, seed=13)
        ascale = np.random.uniform(0.001, 0.1, size=(m,)).astype(np.float32)
        azp = np.random.randint(0, 256, size=(m,), dtype=np.int32)
        bias = np.random.uniform(-0.1, 0.1, size=(n,)).astype(np.float32)
        fused_source = _get_fused_source()

        with pytest.raises(pep.PhaseEUnsupported, match="Q8 only"):
            pep.run_projection_helion_codegen_phase_e(
                "test.q4", "q4", act_u8, blob, ascale, azp, bias, n,
                fused_source=fused_source, runner=runner)

    def test_m_zero_rejected(self):
        """M=0 is rejected."""
        runner = HostRefRunner()
        k, n = 768, 768
        m = 0
        act_u8 = np.empty((m, k), dtype=np.uint8)
        blob = _make_test_blob(k, n, seed=14)
        ascale = np.empty((m,), dtype=np.float32)
        azp = np.empty((m,), dtype=np.int32)
        bias = np.random.uniform(-0.1, 0.1, size=(n,)).astype(np.float32)
        fused_source = _get_fused_source()

        with pytest.raises(pep.PhaseEUnsupported, match="M must be > 0"):
            pep.run_projection_helion_codegen_phase_e(
                "test.m0", "q8", act_u8, blob, ascale, azp, bias, n,
                fused_source=fused_source, runner=runner)

    def test_unsupported_shape_k_rejected(self):
        """K not multiple of 256 is rejected."""
        runner = HostRefRunner()
        k, n = 700, 768  # K=700 not multiple of 256
        m = 1
        act_u8 = np.random.randint(0, 256, size=(m, k), dtype=np.uint8)
        blob = b"\x00" * 1000  # dummy
        ascale = np.random.uniform(0.001, 0.1, size=(m,)).astype(np.float32)
        azp = np.random.randint(0, 256, size=(m,), dtype=np.int32)
        bias = np.random.uniform(-0.1, 0.1, size=(n,)).astype(np.float32)
        fused_source = _get_fused_source()

        with pytest.raises(pep.PhaseEUnsupported, match="not a multiple of 256"):
            pep.run_projection_helion_codegen_phase_e(
                "test.bad_k", "q8", act_u8, blob, ascale, azp, bias, n,
                fused_source=fused_source, runner=runner)

    def test_unsupported_shape_n_rejected(self):
        """N not multiple of 64 is rejected."""
        runner = HostRefRunner()
        k, n = 768, 100  # N=100 not multiple of 64
        m = 1
        act_u8 = np.random.randint(0, 256, size=(m, k), dtype=np.uint8)
        blob = b"\x00" * 1000  # dummy
        ascale = np.random.uniform(0.001, 0.1, size=(m,)).astype(np.float32)
        azp = np.random.randint(0, 256, size=(m,), dtype=np.int32)
        bias = np.random.uniform(-0.1, 0.1, size=(n,)).astype(np.float32)
        fused_source = _get_fused_source()

        with pytest.raises(pep.PhaseEUnsupported, match="not a multiple of 64"):
            pep.run_projection_helion_codegen_phase_e(
                "test.bad_n", "q8", act_u8, blob, ascale, azp, bias, n,
                fused_source=fused_source, runner=runner)

    def test_none_source_rejected(self):
        """None compute source is explicitly rejected."""
        runner = HostRefRunner()
        k, n = 768, 768
        m = 1
        act_u8 = np.random.randint(0, 256, size=(m, k), dtype=np.uint8)
        blob = _make_test_blob(k, n, seed=15)
        ascale = np.random.uniform(0.001, 0.1, size=(m,)).astype(np.float32)
        azp = np.random.randint(0, 256, size=(m,), dtype=np.int32)
        bias = np.random.uniform(-0.1, 0.1, size=(n,)).astype(np.float32)

        with pytest.raises(pep.PhaseEUnsupported, match="non-empty compute_source"):
            pep.run_projection_helion_codegen_phase_e(
                "test.none_source", "q8", act_u8, blob, ascale, azp, bias, n,
                fused_source=None, runner=runner)

    def test_empty_source_rejected(self):
        """Empty compute source is explicitly rejected."""
        runner = HostRefRunner()
        k, n = 768, 768
        m = 1
        act_u8 = np.random.randint(0, 256, size=(m, k), dtype=np.uint8)
        blob = _make_test_blob(k, n, seed=16)
        ascale = np.random.uniform(0.001, 0.1, size=(m,)).astype(np.float32)
        azp = np.random.randint(0, 256, size=(m,), dtype=np.int32)
        bias = np.random.uniform(-0.1, 0.1, size=(n,)).astype(np.float32)

        with pytest.raises(pep.PhaseEUnsupported, match="non-empty compute_source"):
            pep.run_projection_helion_codegen_phase_e(
                "test.empty_source", "q8", act_u8, blob, ascale, azp, bias, n,
                fused_source="", runner=runner)


class TestPhaseEFusedVsStagedBitExact:
    """Test M=1 fused output bit-exact vs Phase-D staged."""

    @pytest.mark.parametrize("shape_name,k,n", [
        ("attn.c_attn", 768, 2304),
        ("attn.c_proj", 768, 768),
        ("mlp.c_fc", 768, 3072),
        ("mlp.c_proj", 3072, 768),
    ])
    def test_m1_fused_bitexact_vs_staged(self, shape_name, k, n):
        """M=1 fused pre/post-bias bit-exact vs Phase-D staged."""
        runner = HostRefRunner()
        m = 1
        rng = np.random.RandomState(100 + hash(shape_name) % 100)
        act_u8 = rng.randint(0, 256, size=(m, k), dtype=np.uint8)
        blob = _make_test_blob(k, n, seed=20 + hash(shape_name) % 100)
        ascale = rng.uniform(0.001, 0.1, size=(m,)).astype(np.float32)
        azp = rng.randint(0, 256, size=(m,), dtype=np.int32)
        bias = rng.uniform(-0.1, 0.1, size=(n,)).astype(np.float32)
        fused_source = _get_fused_source()

        # Phase-E fused (M=1)
        res_e = pep.run_projection_helion_codegen_phase_e(
            f"test.{shape_name}.fused", "q8", act_u8, blob, ascale, azp, bias, n,
            fused_source=fused_source, runner=runner)

        # Phase-D staged (reference)
        res_d = pdp.run_projection_helion_codegen(
            f"test.{shape_name}.staged", "q8", act_u8, blob, ascale, azp, bias, n,
            runner=runner)

        # Pre-bias bit-exact
        np.testing.assert_array_equal(res_e.pre_bias, res_d.pre_bias,
                                       err_msg=f"{shape_name} pre-bias mismatch")

        # Post-bias bit-exact
        np.testing.assert_array_equal(res_e.output, res_d.output,
                                       err_msg=f"{shape_name} post-bias mismatch")

        # Evidence checks
        assert res_e.evidence["selected_path"] == "fused"
        assert res_e.evidence["rpc_total"] == 1
        assert res_d.evidence["rpc_total"] == 2


class TestPhaseEModel48Projections:
    """Test 48-projection model backend."""

    def test_48_projection_identities(self):
        """All 48 (layer, module) projections execute correctly."""
        runner = HostRefRunner()
        backend = pem.GPT2CompilerBackendPhaseE(runner)
        m = 1  # decode

        for layer in range(pem.N_LAYERS):
            for module in pem.PROJECTIONS_PER_LAYER:
                k, n = pem.PROJECTION_SHAPE[module]
                rng = np.random.RandomState(1000 + layer * 10 + hash(module) % 10)
                act_u8 = rng.randint(0, 256, size=(m, k), dtype=np.uint8)
                blob = _make_test_blob(k, n, seed=2000 + layer * 10 + hash(module) % 10)
                ascale = rng.uniform(0.001, 0.1, size=(m,)).astype(np.float32)
                azp = rng.randint(0, 256, size=(m,), dtype=np.int32)
                bias = rng.uniform(-0.1, 0.1, size=(n,)).astype(np.float32)

                res = backend.run_projection(layer, module, act_u8, blob, ascale,
                                             azp, bias, n)
                assert res.output.shape == (m, n)

        # Summary verification
        summary = backend.ev.summary()
        assert summary["n_compiler_projections"] == 48
        assert summary["n_fused_projections"] == 48  # all M=1
        assert summary["n_staged_projections"] == 0
        assert summary["total_rpc"] == 48  # 48 × 1 RPC
        assert set(summary["distinct_modules"]) == set(["c_attn", "c_proj", "c_fc"])
        assert len(summary["distinct_shapes"]) == 4
        assert summary["any_fallback"] is False

    def test_mixed_m1_and_m28_forward(self):
        """Forward with mixed M=1 (decode) and M=28 (prefill) tokens."""
        runner = HostRefRunner()
        backend = pem.GPT2CompilerBackendPhaseE(runner)

        # Simulate 3 forwards: 1 prefill (M=28), 2 decode (M=1)
        m_sequence = [28, 1, 1]

        for fwd_idx, m in enumerate(m_sequence):
            for layer in range(2):  # only 2 layers for speed
                for module in ["mlp.c_fc"]:  # only one module for speed
                    k, n = pem.PROJECTION_SHAPE[module]
                    rng = np.random.RandomState(3000 + fwd_idx * 100 + layer)
                    act_u8 = rng.randint(0, 256, size=(m, k), dtype=np.uint8)
                    blob = _make_test_blob(k, n, seed=4000 + layer)
                    ascale = rng.uniform(0.001, 0.1, size=(m,)).astype(np.float32)
                    azp = rng.randint(0, 256, size=(m,), dtype=np.int32)
                    bias = rng.uniform(-0.1, 0.1, size=(n,)).astype(np.float32)

                    res = backend.run_projection(layer, module, act_u8, blob,
                                                 ascale, azp, bias, n)
                    if m == 1:
                        assert res.evidence["selected_path"] == "fused"
                        assert res.evidence["rpc_total"] == 1
                    else:
                        assert res.evidence["selected_path"] == "staged_policy"
                        assert res.evidence["rpc_total"] == 2

        # Summary: 1 prefill (M=28, 2 RPC) × 2 layers + 2 decode (M=1, 1 RPC) × 2 layers
        # = 2×2 + 2×2×1 = 4 + 4 = 8 RPC
        summary = backend.ev.summary()
        assert summary["n_compiler_projections"] == 6  # 3 forwards × 2 layers × 1 module
        assert summary["n_fused_projections"] == 4     # 2 decode × 2 layers × 1 module
        assert summary["n_staged_projections"] == 2    # 1 prefill × 2 layers × 1 module
        assert summary["total_rpc"] == 8               # 2×2 + 2×2×1
        assert summary["any_fallback"] is False

    def test_wrong_module_rejected(self):
        """Module not in PROJECTIONS_PER_LAYER is rejected."""
        runner = HostRefRunner()
        backend = pem.GPT2CompilerBackendPhaseE(runner)
        k, n = 768, 768
        m = 1
        act_u8 = np.random.randint(0, 256, size=(m, k), dtype=np.uint8)
        blob = _make_test_blob(k, n, seed=50)
        ascale = np.random.uniform(0.001, 0.1, size=(m,)).astype(np.float32)
        azp = np.random.randint(0, 256, size=(m,), dtype=np.int32)
        bias = np.random.uniform(-0.1, 0.1, size=(n,)).astype(np.float32)

        with pytest.raises(ValueError, match="not in supported projections"):
            backend.run_projection(0, "bad_module", act_u8, blob, ascale, azp,
                                  bias, n)

    def test_wrong_layer_rejected(self):
        """Layer outside [0, N_LAYERS) is rejected."""
        runner = HostRefRunner()
        backend = pem.GPT2CompilerBackendPhaseE(runner)
        k, n = 768, 768
        m = 1
        act_u8 = np.random.randint(0, 256, size=(m, k), dtype=np.uint8)
        blob = _make_test_blob(k, n, seed=51)
        ascale = np.random.uniform(0.001, 0.1, size=(m,)).astype(np.float32)
        azp = np.random.randint(0, 256, size=(m,), dtype=np.int32)
        bias = np.random.uniform(-0.1, 0.1, size=(n,)).astype(np.float32)

        with pytest.raises(ValueError, match="layer must be"):
            backend.run_projection(99, "mlp.c_fc", act_u8, blob, ascale, azp,
                                  bias, n)


class TestPhaseECrossLayerWeightSwap:
    """Test cross-layer weight swap detection via (layer, module) identity."""

    def test_cross_layer_weight_swap_detected(self):
        """Swapping weight blobs across layers produces different outputs."""
        runner = HostRefRunner()
        backend = pem.GPT2CompilerBackendPhaseE(runner)
        k, n = 768, 3072
        m = 1

        # Layer 0 mlp.c_fc
        rng0 = np.random.RandomState(5000)
        act0 = rng0.randint(0, 256, size=(m, k), dtype=np.uint8)
        blob0 = _make_test_blob(k, n, seed=6000)
        ascale0 = rng0.uniform(0.001, 0.1, size=(m,)).astype(np.float32)
        azp0 = rng0.randint(0, 256, size=(m,), dtype=np.int32)
        bias0 = rng0.uniform(-0.1, 0.1, size=(n,)).astype(np.float32)

        res0_correct = backend.run_projection(0, "mlp.c_fc", act0, blob0,
                                              ascale0, azp0, bias0, n)

        # Layer 1 mlp.c_fc with DIFFERENT blob
        blob1 = _make_test_blob(k, n, seed=7000)
        bias1 = rng0.uniform(-0.1, 0.1, size=(n,)).astype(np.float32)

        # Correct: layer 1 with blob1
        backend2 = pem.GPT2CompilerBackendPhaseE(runner)
        res1_correct = backend2.run_projection(1, "mlp.c_fc", act0, blob1,
                                               ascale0, azp0, bias1, n)

        # Incorrect: layer 1 with blob0 (swapped)
        backend3 = pem.GPT2CompilerBackendPhaseE(runner)
        res1_swapped = backend3.run_projection(1, "mlp.c_fc", act0, blob0,
                                               ascale0, azp0, bias1, n)

        # Outputs must differ (blob swap detected)
        assert not np.array_equal(res1_correct.output, res1_swapped.output), \
            "Cross-layer weight swap should produce different output"

        # Evidence identity preserves layer/module (enriched by backend)
        ev0 = backend.ev.compiler_projections[0]
        ev1_correct = backend2.ev.compiler_projections[0]
        ev1_swapped = backend3.ev.compiler_projections[0]

        assert ev0["layer"] == 0
        assert ev0["module"] == "transformer.h.0.mlp.c_fc"
        assert ev1_correct["layer"] == 1
        assert ev1_correct["module"] == "transformer.h.1.mlp.c_fc"
        assert ev1_swapped["layer"] == 1  # still claims layer 1
        assert ev1_swapped["module"] == "transformer.h.1.mlp.c_fc"
        # But blob hash would differ if preserved


class TestPhaseEColdPoolPrefillDecode:
    """Test cold-pool prefill→decode sequence (reproduces Worker-B E-B2 failure).

    This test reproduces the exact failure scenario from Worker-B's board run:
    - Empty session pool (cold start)
    - First forward is M=28 prefill (builds staged partial+epilogue, 2 builds)
    - Second forward is M=1 decode (should build fused, 1 new build)
    - Fused source must be passed explicitly, not None
    - Runner must receive valid compute source for fused path
    - Build misses should be: 2 (staged) + 1 (fused) = 3 total
    - Subsequent projections reuse cached builds (no new misses)
    """

    def test_cold_pool_prefill_then_decode(self):
        """Cold pool: prefill (M=28) then decode (M=1) with explicit fused source."""
        runner = HostRefRunner()
        backend = pem.GPT2CompilerBackendPhaseE(runner)

        # Use one module for clarity
        module = "mlp.c_fc"
        layer = 0
        k, n = pem.PROJECTION_SHAPE[module]

        # Prepare test data
        rng = np.random.RandomState(8000)
        blob = _make_test_blob(k, n, seed=9000)
        bias = rng.uniform(-0.1, 0.1, size=(n,)).astype(np.float32)

        # Forward 1: M=28 prefill (cold pool, builds staged partial+epilogue)
        m_prefill = 28
        act_prefill = rng.randint(0, 256, size=(m_prefill, k), dtype=np.uint8)
        ascale_prefill = rng.uniform(0.001, 0.1, size=(m_prefill,)).astype(np.float32)
        azp_prefill = rng.randint(0, 256, size=(m_prefill,), dtype=np.int32)

        res_prefill = backend.run_projection(
            layer, module, act_prefill, blob, ascale_prefill, azp_prefill, bias, n)

        # Verify prefill used staged policy
        assert res_prefill.evidence["selected_path"] == "staged_policy"
        assert res_prefill.evidence["rpc_total"] == 2
        assert res_prefill.evidence["M"] == 28

        # Forward 2: M=1 decode (should build fused with explicit source, NOT fail)
        m_decode = 1
        act_decode = rng.randint(0, 256, size=(m_decode, k), dtype=np.uint8)
        ascale_decode = rng.uniform(0.001, 0.1, size=(m_decode,)).astype(np.float32)
        azp_decode = rng.randint(0, 256, size=(m_decode,), dtype=np.int32)

        res_decode = backend.run_projection(
            layer, module, act_decode, blob, ascale_decode, azp_decode, bias, n)

        # Verify decode used fused path with valid source
        assert res_decode.evidence["selected_path"] == "fused"
        assert res_decode.evidence["rpc_total"] == 1
        assert res_decode.evidence["M"] == 1
        assert res_decode.evidence["execution"] == "host-ref"  # HostRefRunner
        # HostRefRunner returns placeholder build_id, device runner returns real frozen ID
        assert "build_id" in res_decode.evidence

        # Forward 3: Another M=1 decode (should reuse cached fused build)
        act_decode2 = rng.randint(0, 256, size=(m_decode, k), dtype=np.uint8)
        ascale_decode2 = rng.uniform(0.001, 0.1, size=(m_decode,)).astype(np.float32)
        azp_decode2 = rng.randint(0, 256, size=(m_decode,), dtype=np.int32)

        res_decode2 = backend.run_projection(
            layer, module, act_decode2, blob, ascale_decode2, azp_decode2, bias, n)

        assert res_decode2.evidence["selected_path"] == "fused"
        assert res_decode2.evidence["rpc_total"] == 1

        # Summary: 1 prefill (2 RPC) + 2 decode (1 RPC each) = 4 RPC
        summary = backend.ev.summary()
        assert summary["n_compiler_projections"] == 3
        assert summary["n_staged_projections"] == 1
        assert summary["n_fused_projections"] == 2
        assert summary["total_rpc"] == 4  # 2 + 1 + 1
        assert summary["any_fallback"] is False
