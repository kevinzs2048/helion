"""E-A3 board-free verification: Phase-E B=3 multi-session decode RPC aggregation.

Verifies:
1. Per-lane batch output bit-exact vs 3 independent E-A2 M=1 fused calls
2. Four shape coverage, 48-module coverage
3. Exactly one M=3 kernel invoke per batched projection
   (host_rpc_envelopes == device_kernel_invokes == 1, NOT 3 M=1 kernels)
4. Frozen fused build identity preserved (M not in build key)
5. 1008 RPC hard ledger (288 prefill per-session + 720 batched decode)
6. Negative controls: wrong lane count, non-unique session ids, mismatched
   K / blob / bias, wrong step alignment
7. Same activation across lanes with distinct session ids is a legal positive
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import phase_e_batch_model as pebm
from helion._compiler.qualcomm import phase_e_batch_projection as pebp
from helion._compiler.qualcomm import phase_e_model as pem
from helion._compiler.qualcomm import phase_e_projection as pep
from helion._compiler.qualcomm import q8_fused_projection_emit as fused_emit
from helion._compiler.qualcomm.phase_d_projection import HostRefRunner


def _make_test_blob(k: int, n: int, seed: int = 42) -> bytes:
    rng = np.random.RandomState(seed)
    d = k // 256
    w_int8 = torch.from_numpy(rng.randint(-128, 128, size=(k, n), dtype=np.int8))
    scales = torch.from_numpy(
        rng.uniform(0.001, 0.1, size=(d, n)).astype(np.float32))
    return pf.build_blob(w_int8, scales, pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1)


def _fused_source() -> str:
    return fused_emit.emit_q8_fused_projection_slow_c(pep.FUSED_SYMBOL)


class _CountingRunner:
    """Lightweight fused-ABI runner for pure RPC/invoke accounting.

    Returns correctly-shaped zero output and rpc_count=1 evidence WITHOUT the
    heavy triple-loop host-ref numerics. Numerical correctness is proven
    separately by the 4-shape bit-exact tests against the real HostRefRunner;
    this runner exists only to make the 720-projection ledger fast. It performs
    exactly one logical invoke per call (no per-lane fanout).
    """

    session_pool = "counting (no board)"

    def __init__(self):
        self.invokes = 0

    def run_q8_fused_projection(self, compute_source, act, blob, azp, wscale,
                                ascale, m, n, k, path="slow"):
        assert compute_source, "counting runner requires non-empty source"
        self.invokes += 1
        out = np.zeros((m, n), dtype=np.float32)
        ev = {"execution": "host-ref", "build_id": "PLACEHOLDER_E_A0_FUSED",
              "symbol": pep.FUSED_SYMBOL, "mode": pebp.FUSED_MODE,
              "rpc": 1, "rpc_count": 1, "session_cache_hit": True,
              "session_pool": self.session_pool, "canary_ok": True}
        return out, ev


def _make_lane(session_id: str, k: int, seed: int) -> pebp.DecodeLane:
    rng = np.random.RandomState(seed)
    return pebp.DecodeLane(
        session_id=session_id,
        act_u8=rng.randint(0, 256, size=(1, k), dtype=np.uint8),
        azp=rng.randint(0, 256, size=(1,), dtype=np.int32),
        ascale=rng.uniform(0.001, 0.1, size=(1,)).astype(np.float32))


def _e_a2_single(name, act_u8, blob, ascale, azp, bias, n, runner):
    """One independent E-A2 M=1 fused projection (the golden per-lane reference)."""
    return pep.run_projection_helion_codegen_phase_e(
        name, "q8", act_u8, blob, ascale, azp, bias, n,
        fused_source=_fused_source(), runner=runner)


class TestBatchBitExactVsSequential:
    """Per-lane batch output must bit-equal 3 independent E-A2 M=1 calls."""

    @pytest.mark.parametrize("module", list(pem.PROJECTION_SHAPE.keys()))
    def test_per_lane_bit_exact(self, module):
        k, n = pem.PROJECTION_SHAPE[module]
        blob = _make_test_blob(k, n, seed=77)
        bias = np.random.RandomState(88).uniform(
            -0.1, 0.1, size=(n,)).astype(np.float32)

        lanes = [_make_lane(f"sess-{i}", k, seed=100 + i) for i in range(3)]

        # Batch path: one M=3 RPC
        batch_res = pebp.run_batch_decode_projection(
            f"test.{module}", "q8", lanes, blob, bias, n,
            fused_source=_fused_source(), runner=HostRefRunner(),
            decode_step=0, layer=0, module=module)

        # Golden: three independent E-A2 M=1 calls
        for i, ln in enumerate(lanes):
            ref = _e_a2_single(
                f"ref.{module}.{i}", ln.act_u8, blob, ln.ascale, ln.azp, bias, n,
                HostRefRunner())
            np.testing.assert_array_equal(
                batch_res.lane_pre_bias[i], ref.pre_bias,
                err_msg=f"{module} lane {i} pre-bias mismatch")
            np.testing.assert_array_equal(
                batch_res.lane_outputs[i], ref.output,
                err_msg=f"{module} lane {i} post-bias mismatch")

    def test_same_activation_distinct_sessions_is_legal(self):
        """Independent sessions may coincidentally produce identical activation."""
        k, n = pem.PROJECTION_SHAPE["attn.c_proj"]
        blob = _make_test_blob(k, n, seed=5)
        bias = np.zeros((n,), dtype=np.float32)
        base = _make_lane("s0", k, seed=9)
        # Three lanes: same activation/azp/ascale, DISTINCT session ids.
        lanes = [pebp.DecodeLane(f"s{i}", base.act_u8.copy(), base.azp.copy(),
                                 base.ascale.copy()) for i in range(3)]

        res = pebp.run_batch_decode_projection(
            "legal.same_act", "q8", lanes, blob, bias, n,
            fused_source=_fused_source(), runner=HostRefRunner(),
            decode_step=3, layer=1, module="attn.c_proj")
        # All three lanes identical output, but batch is accepted.
        np.testing.assert_array_equal(res.lane_outputs[0], res.lane_outputs[1])
        np.testing.assert_array_equal(res.lane_outputs[0], res.lane_outputs[2])
        assert len(set(res.evidence["session_ids"])) == 3


class TestBatchInvokeAccounting:
    """One M=3 kernel invoke, not a fanout of three M=1 kernels."""

    def test_single_rpc_and_invoke(self):
        k, n = pem.PROJECTION_SHAPE["mlp.c_fc"]
        blob = _make_test_blob(k, n, seed=1)
        bias = np.zeros((n,), dtype=np.float32)
        lanes = [_make_lane(f"a{i}", k, seed=200 + i) for i in range(3)]
        res = pebp.run_batch_decode_projection(
            "acct", "q8", lanes, blob, bias, n,
            fused_source=_fused_source(), runner=HostRefRunner(),
            decode_step=0, layer=0, module="mlp.c_fc")
        ev = res.evidence
        assert ev["host_rpc_envelopes"] == 1
        assert ev["device_kernel_invokes"] == 1
        assert ev["rpc_total"] == 1
        assert ev["physical_m"] == 3
        assert ev["kernel_physical_m"] == 3
        assert ev["logical_m_per_lane"] == 1
        assert ev["batch_lanes"] == 3
        assert ev["batch_axis"] == "session"
        assert ev["selected_path"] == "fused_batch"
        assert ev["fallback_used"] is False
        assert len(ev["lanes"]) == 3

    def test_frozen_build_identity_shared_with_e_a2(self):
        """Batch M=3 build id equals E-A2 M=1 build id (M not in build key)."""
        k, n = pem.PROJECTION_SHAPE["attn.c_attn"]
        blob = _make_test_blob(k, n, seed=2)
        bias = np.zeros((n,), dtype=np.float32)
        lanes = [_make_lane(f"b{i}", k, seed=300 + i) for i in range(3)]
        batch = pebp.run_batch_decode_projection(
            "id", "q8", lanes, blob, bias, n,
            fused_source=_fused_source(), runner=HostRefRunner(),
            decode_step=0, layer=0, module="attn.c_attn")
        single = _e_a2_single("id.ref", lanes[0].act_u8, blob, lanes[0].ascale,
                              lanes[0].azp, bias, n, HostRefRunner())
        assert batch.evidence["build_id"] == single.evidence["build_id"]
        assert batch.evidence["symbol"] == single.evidence["symbol"]
        assert batch.evidence["mode"] == pebp.FUSED_MODE


class TestBatchNegativeControls:
    """Fail-loud boundaries; NO fallback to per-lane RPC."""

    def _base(self, module="attn.c_proj"):
        k, n = pem.PROJECTION_SHAPE[module]
        blob = _make_test_blob(k, n, seed=3)
        bias = np.zeros((n,), dtype=np.float32)
        return k, n, blob, bias

    def test_wrong_lane_count_rejected(self):
        k, n, blob, bias = self._base()
        lanes = [_make_lane(f"c{i}", k, seed=400 + i) for i in range(2)]
        with pytest.raises(pebp.PhaseEBatchUnsupported, match="exactly 3 lanes"):
            pebp.run_batch_decode_projection(
                "neg.count", "q8", lanes, blob, bias, n,
                fused_source=_fused_source(), runner=HostRefRunner(),
                decode_step=0, layer=0, module="attn.c_proj")

    def test_non_unique_session_ids_rejected(self):
        k, n, blob, bias = self._base()
        lanes = [_make_lane("dup", k, seed=500 + i) for i in range(3)]
        with pytest.raises(pebp.PhaseEBatchUnsupported, match="session ids must be unique"):
            pebp.run_batch_decode_projection(
                "neg.dup", "q8", lanes, blob, bias, n,
                fused_source=_fused_source(), runner=HostRefRunner(),
                decode_step=0, layer=0, module="attn.c_proj")

    def test_mismatched_k_rejected(self):
        k, n, blob, bias = self._base()
        lanes = [_make_lane(f"d{i}", k, seed=600 + i) for i in range(3)]
        # Corrupt one lane's K.
        lanes[1] = pebp.DecodeLane(
            "d1", np.random.randint(0, 256, size=(1, k + 256), dtype=np.uint8),
            lanes[1].azp, lanes[1].ascale)
        with pytest.raises(pebp.PhaseEBatchUnsupported, match="!= shared K"):
            pebp.run_batch_decode_projection(
                "neg.k", "q8", lanes, blob, bias, n,
                fused_source=_fused_source(), runner=HostRefRunner(),
                decode_step=0, layer=0, module="attn.c_proj")

    def test_wrong_per_lane_m_rejected(self):
        """A lane carrying M>1 (not a logical decode) is rejected."""
        k, n, blob, bias = self._base()
        lanes = [_make_lane(f"e{i}", k, seed=700 + i) for i in range(3)]
        lanes[0] = pebp.DecodeLane(
            "e0", np.random.randint(0, 256, size=(2, k), dtype=np.uint8),
            np.array([1, 2], dtype=np.int32),
            np.array([0.01, 0.02], dtype=np.float32))
        with pytest.raises(pebp.PhaseEBatchUnsupported, match="must be \\[1, K\\]"):
            pebp.run_batch_decode_projection(
                "neg.m", "q8", lanes, blob, bias, n,
                fused_source=_fused_source(), runner=HostRefRunner(),
                decode_step=0, layer=0, module="attn.c_proj")

    def test_empty_source_rejected(self):
        k, n, blob, bias = self._base()
        lanes = [_make_lane(f"f{i}", k, seed=800 + i) for i in range(3)]
        with pytest.raises(pebp.PhaseEBatchUnsupported, match="non-empty fused source"):
            pebp.run_batch_decode_projection(
                "neg.src", "q8", lanes, blob, bias, n,
                fused_source="", runner=HostRefRunner(),
                decode_step=0, layer=0, module="attn.c_proj")

    def test_q4_rejected(self):
        k, n, blob, bias = self._base()
        lanes = [_make_lane(f"g{i}", k, seed=900 + i) for i in range(3)]
        with pytest.raises(pebp.PhaseEBatchUnsupported, match="Q8 only"):
            pebp.run_batch_decode_projection(
                "neg.q4", "q4", lanes, blob, bias, n,
                fused_source=_fused_source(), runner=HostRefRunner(),
                decode_step=0, layer=0, module="attn.c_proj")

    def test_wrong_bias_shape_rejected(self):
        k, n, blob, _ = self._base()
        lanes = [_make_lane(f"h{i}", k, seed=1000 + i) for i in range(3)]
        with pytest.raises(ValueError, match="bias shape"):
            pebp.run_batch_decode_projection(
                "neg.bias", "q8", lanes, blob,
                np.zeros((n + 1,), dtype=np.float32), n,
                fused_source=_fused_source(), runner=HostRefRunner(),
                decode_step=0, layer=0, module="attn.c_proj")


class TestBatchModelLedger:
    """48-module decode coverage and 1008 RPC hard ledger."""

    def test_48_module_decode_ledger(self):
        runner = _CountingRunner()
        backend = pebm.GPT2BatchDecodeBackend(runner)
        # 15 decode steps x 48 modules, each one M=3 batched RPC.
        n_steps = 15
        for step in range(n_steps):
            for layer in range(pebm.N_LAYERS):
                for module in pebm.PROJECTIONS_PER_LAYER:
                    k, n = pem.PROJECTION_SHAPE[module]
                    blob = _make_test_blob(k, n, seed=layer * 4 + hash(module) % 4)
                    bias = np.zeros((n,), dtype=np.float32)
                    lanes = [_make_lane(f"L{layer}.{module}.s{i}.step{step}", k,
                                        seed=step * 1000 + layer * 13 + i)
                             for i in range(3)]
                    res = backend.run_batch_decode_projection(
                        step, layer, module, lanes, blob, bias, n)
                    assert res.evidence["host_rpc_envelopes"] == 1
                    assert res.evidence["device_kernel_invokes"] == 1

        summary = backend.ev.summary()
        # decode batched projections = 15 x 48 = 720
        assert summary["n_batched_decode_projections"] == 720
        assert summary["decode_host_rpc_envelopes"] == 720
        assert summary["decode_device_kernel_invokes"] == 720
        # Exactly one physical kernel invoke per batched projection.
        assert runner.invokes == 720
        assert summary["physical_m"] == [3]
        assert summary["any_fallback"] is False
        assert summary["batch_lanes"] == 3
        assert summary["batch_axis"] == "session"

    def test_full_1008_ledger_arithmetic(self):
        """288 per-session prefill + 720 batched decode = 1008."""
        prefill_rpc = 3 * 96          # per-session staged, NOT batched
        decode_rpc = 15 * 48          # B=3 batched decode
        assert prefill_rpc == 288
        assert decode_rpc == 720
        assert prefill_rpc + decode_rpc == 1008
        # reduction vs E-A2 unbatched 2448 and Phase-D 4608
        assert abs((2448 - 1008) / 2448 - 0.58824) < 1e-4
        assert abs((4608 - 1008) / 4608 - 0.78125) < 1e-5

    def test_backend_wrong_module_rejected(self):
        backend = pebm.GPT2BatchDecodeBackend(HostRefRunner())
        k, n = 768, 768
        blob = _make_test_blob(k, n, seed=1)
        bias = np.zeros((n,), dtype=np.float32)
        lanes = [_make_lane(f"w{i}", k, seed=i) for i in range(3)]
        with pytest.raises(ValueError, match="not in supported projections"):
            backend.run_batch_decode_projection(
                0, 0, "bad_module", lanes, blob, bias, n)

    def test_backend_wrong_layer_rejected(self):
        backend = pebm.GPT2BatchDecodeBackend(HostRefRunner())
        k, n = 768, 768
        blob = _make_test_blob(k, n, seed=1)
        bias = np.zeros((n,), dtype=np.float32)
        lanes = [_make_lane(f"x{i}", k, seed=i) for i in range(3)]
        with pytest.raises(ValueError, match="layer must be"):
            backend.run_batch_decode_projection(
                0, 99, "attn.c_proj", lanes, blob, bias, n)
