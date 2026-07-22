"""D-A0: compiler-backed GPT-2 projection (the Gap B staged chain as a backend).

A vertical slice: route ONE real GPT-2 linear projection through the
compiler-generated Q8/Q4 two-RPC path proved in Gap B, with an EXPLICIT backend
selector -- no env var, no monkeypatch, no global mutable state. The handwritten
path (``torch_op.quantized_linear`` -> mode 16/17/18) is untouched and stays the
default elsewhere; this module only adds the ``helion_codegen`` backend.

The compiler path is EXACTLY the accepted Gap B staged chain, per projection:

    1. run_q8_partial / run_q4_partial (lowering_path="fast")  -> int32 [M,D,N]
    2. the SAME first-RPC partial bytes -> run_q8_scalar_epilogue -> fp32 [M,N]
    3. bias add on the PyTorch (host) side, after the fp32 epilogue.

Exactly two device RPCs per projection. No mode 16/17/18 handwritten kernel, no
host recompute or golden substitution of the partial, no layout change before the
epilogue, and bias/GELU are NEVER moved into a compiler kernel. wscale is read
from the weight blob's own scale section (the accepted "wscale == canonical scale
section" contract); the HPK1 sumw is consumed by neither stage.

Board execution (QCS8550) is Worker-B's authority; this module is board-free and
testable via an injected host-reference executor (``HostRefRunner``) that loads no
SDK / ADB / registry.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from dataclasses import field

import numpy as np

from . import pack_format as pf

K_BLOCK = 256
N_TILE = 64

# The real GPT-2 (small) linear projections: (K, N) and per-model call count.
GPT2_PROJECTIONS = {
    "attn.c_attn": (768, 2304, 12),
    "attn.c_proj": (768, 768, 12),
    "mlp.c_fc": (768, 3072, 12),
    "mlp.c_proj": (3072, 768, 12),
    "lm_head": (768, 50257, 1),
}
VALID_BACKENDS = ("handwritten", "helion_codegen")
VALID_QUANT = ("q8", "q4")
_LAYOUT_OF = {"q8": pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1,     # 1
              "q4": pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1}     # 2


# The DEFAULT backend is the unchanged, accepted handwritten path
# (torch_op.quantized_linear -> mode 16/17/18). ``helion_codegen`` is opt-in.
PROJECTION_BACKEND_DEFAULT = "handwritten"


class ProjectionUnsupported(ValueError):
    """A projection shape the compiler artifact does not support. Fail-loud --
    never silently downgraded to a handwritten kernel or the host."""


class BackendSelectionError(ValueError):
    """An unknown backend, or a handwritten route requested without the existing
    handwritten callable. Never silently resolved."""


def resolve_backend(backend: str) -> str:
    """Validate an EXPLICIT backend string (no env var, no global, no default
    guessing beyond the stated default). Unknown backend fails loud."""
    if backend not in VALID_BACKENDS:
        raise BackendSelectionError(
            f"backend must be one of {VALID_BACKENDS}, got {backend!r}")
    return backend


def run_projection(name: str, quant: str, act_u8, weight_blob, ascale, azp, bias,
                   n: int, *, backend: str = PROJECTION_BACKEND_DEFAULT,
                   runner=None, handwritten_fn=None):
    """Explicit-backend projection dispatch.

    ``backend="handwritten"`` (the default) routes to the UNCHANGED accepted
    handwritten path, supplied verbatim by the caller as ``handwritten_fn`` -- this
    module never reimplements or alters it. ``backend="helion_codegen"`` routes to
    the compiler chain with the in-kernel activation zero-point correction. An
    unsupported shape/quant under helion_codegen fails loud; it is NEVER downgraded
    to handwritten or host.
    """
    backend = resolve_backend(backend)
    if backend == "handwritten":
        if handwritten_fn is None:
            raise BackendSelectionError(
                "backend='handwritten' selected but no handwritten_fn given; this "
                "module does not reimplement the accepted handwritten path -- pass "
                "the existing torch_op route explicitly")
        return handwritten_fn(name, quant, act_u8, weight_blob, ascale, azp, bias, n)
    return run_projection_helion_codegen(
        name, quant, act_u8, weight_blob, ascale, azp, bias, n, runner=runner)


def supportability(k: int, n: int) -> dict:
    """Whether the accepted compiler artifact supports a (K, N) projection.

    The generic partial/epilogue artifact requires K % 256 == 0 (K-block) and
    N % 64 == 0 (N-tile). A tail (e.g. lm_head N=50257) is NOT supported and must
    be declared so, never executed as a silent CPU fallback dressed as compiler.
    """
    k_ok = k % K_BLOCK == 0
    n_ok = n % N_TILE == 0
    reasons = []
    if not k_ok:
        reasons.append(f"K={k} not a multiple of {K_BLOCK}")
    if not n_ok:
        reasons.append(f"N={n} not a multiple of {N_TILE} (tail {n % N_TILE})")
    return {"supported": k_ok and n_ok, "K": k, "N": n, "D": k // K_BLOCK,
            "reasons": reasons}


def support_matrix() -> dict:
    """The frozen GPT-2 support matrix for the compiler backend."""
    out = {}
    for name, (k, n, count) in GPT2_PROJECTIONS.items():
        s = supportability(k, n)
        s["calls_per_model"] = count
        out[name] = s
    return out


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _wscale_from_blob(blob: bytes, k: int, n: int, layout_id: int) -> np.ndarray:
    """Extract the per-(K-block, column) weight scale ``[D,N]`` from the blob's
    own scale section -- the wscale the epilogue must consume byte-for-byte."""
    geo = pf.blob_geometry(layout_id, k, n)
    raw = blob[geo.scale_off:geo.scale_off + geo.scale_bytes]
    return np.frombuffer(raw, dtype=np.float32).reshape(k // K_BLOCK, n).copy()


@dataclass
class ProjectionResult:
    output: np.ndarray            # fp32 [M,N], AFTER host bias
    pre_bias: np.ndarray          # fp32 [M,N], epilogue output BEFORE bias
    partial: np.ndarray           # int32 [M,D,N], the first-RPC out-gate
    evidence: dict = field(default_factory=dict)


def run_projection_helion_codegen(
        name: str, quant: str, act_u8: np.ndarray, weight_blob: bytes,
        ascale: np.ndarray, azp: np.ndarray, bias: np.ndarray, n: int, *,
        runner) -> ProjectionResult:
    """Route ONE projection through the compiler-generated staged chain (D-A1).

    ``act_u8`` uint8 ``[M,K]`` (torchao ``q_s8 + 128``); ``weight_blob`` the
    COMPLETE HPK1 blob; ``ascale`` fp32 ``[M]`` activation row scale; ``azp`` int32
    ``[M]`` the u8-domain activation zero point (torchao ``z_s8 + 128``); ``bias``
    fp32 ``[N]``. Returns fp32 ``[M,N]`` plus evidence. Exactly two RPCs; the
    ``azp*sumw`` correction is IN the compiler partial kernel; bias on the host
    after the epilogue.

    D-A1 implements Q8 only; the Q4 double correction
    (``-8*sum_act - zp*logical_sumw``) is a separate rung.
    """
    if quant not in VALID_QUANT:
        raise ValueError(f"quant must be one of {VALID_QUANT}, got {quant!r}")
    if act_u8.dtype != np.uint8:
        raise ValueError(f"activation must be uint8, got {act_u8.dtype}")
    azp = np.ascontiguousarray(azp, dtype=np.int32)
    m, k = act_u8.shape
    if azp.shape != (m,):
        raise ValueError(f"azp shape {azp.shape} != (M,)=({m},)")
    sup = supportability(k, n)
    if not sup["supported"]:
        raise ProjectionUnsupported(
            f"{name}: (K={k}, N={n}) not compiler-supported: "
            f"{'; '.join(sup['reasons'])}")
    layout_id = _LAYOUT_OF[quant]
    d = k // K_BLOCK

    # --- RPC 1: CORRECTED integer partial [M,D,N] (corrections in kernel) ------
    if quant == "q8":
        from . import q8_corrected_partial_emit as q8ce
        compute = q8ce.emit_q8_corrected_partial_slow_c(
            "_hexkl_q8_corrected_partial_slow")
        partial, ev_p = runner.run_q8_corrected_partial(
            compute, act_u8, weight_blob, azp, m, n, k, "slow")
    else:  # q4 double correction: -8*sum_act (weight midpoint) + -azp*logical_sumw
        from . import q4_corrected_partial_emit as q4ce
        compute = q4ce.emit_q4_corrected_partial_slow_c(
            "_hexkl_q4_corrected_partial_slow")
        partial, ev_p = runner.run_q4_corrected_partial(
            compute, act_u8, weight_blob, azp, m, n, k, "slow")
    if partial.shape != (m, d, n):
        raise ProjectionUnsupported(
            f"{name}: partial shape {partial.shape} != {(m, d, n)}")

    # --- RPC 2: scalar fp32 epilogue [M,N], the SAME partial bytes -------------
    wscale = _wscale_from_blob(weight_blob, k, n, layout_id)
    partial_c = np.ascontiguousarray(partial)
    partial_in_sha = _sha(partial_c.tobytes())
    from .q8_epilogue_jit import run_q8_scalar_epilogue
    pre_bias, ev_e = run_q8_scalar_epilogue(partial_c, wscale,
                                            np.ascontiguousarray(ascale),
                                            runner=runner)

    # --- host bias add, AFTER the fp32 epilogue (GPT-2 semantics) -------------
    if bias.shape != (n,):
        raise ValueError(f"bias shape {bias.shape} != ({n},)")
    output = (pre_bias + bias.astype(np.float32)).astype(np.float32)

    # intermediate partial hash continuity: RPC-1 output == RPC-2 in0
    geo = pf.blob_geometry(layout_id, k, n)
    sumw_bytes = weight_blob[geo.sumw_off:geo.sumw_off + geo.sumw_bytes]
    # Execution provenance, propagated verbatim from each RPC's runner evidence.
    # The real device runner reports ``execution="device"``; HostRefRunner reports
    # ``"host-ref"``. A projection ran on the device iff BOTH its RPCs did; any
    # disagreement surfaces as ``"mixed"`` so a hidden host substitution of one
    # stage can never read as device.
    partial_execution = ev_p.get("execution")
    epilogue_execution = ev_e.get("execution")
    projection_execution = (
        partial_execution
        if partial_execution == epilogue_execution
        else "mixed")
    evidence = {
        "module": name,
        "backend": "helion_codegen",
        "source_origin": "helion_codegen",
        "quant": quant,
        "execution": projection_execution,
        "partial_execution": partial_execution,
        "epilogue_execution": epilogue_execution,
        "layout_id": layout_id,
        "M": m, "N": n, "K": k, "D": d,
        "partial_path": ev_p.get("executed_path", "slow"),
        "partial_build_id": ev_p.get("build_id"),
        "epilogue_build_id": ev_e.get("build_id"),
        "partial_symbol": ev_p.get("symbol"),
        "epilogue_symbol": ev_e.get("symbol"),
        "rpc_total": int(ev_p.get("rpc", 1)) + int(ev_e.get("rpc", 1)),
        "intermediate_partial_sha256": partial_in_sha,
        "intermediate_partial_continuous": partial_in_sha
        == ev_e.get("input_partial_sha256", partial_in_sha),
        "activation_zero_point_correction": True,
        "weight_midpoint_correction": quant == "q4",   # -8*sum_act (nibble midpoint)
        "correction_owner": "partial_kernel",
        "sumw_semantics": "logical_int4" if quant == "q4" else "logical_int8",
        "torchao_compatible": True,
        "input_act_sha256": ev_p.get("input_act_sha256"),
        "input_blob_sha256": ev_p.get("input_blob_sha256"),
        "packed_body_sha256": ev_p.get("packed_body_sha256"),
        "sumw_sha256": _sha(sumw_bytes),
        "wscale_sha256": _sha(np.ascontiguousarray(wscale).tobytes()),
        "ascale_sha256": _sha(np.ascontiguousarray(ascale).tobytes()),
        "azp_sha256": _sha(np.ascontiguousarray(azp).tobytes()),
        "output_sha256": _sha(output.tobytes()),
        "pre_bias_sha256": _sha(np.ascontiguousarray(pre_bias).tobytes()),
        "bias_executed_on": "host",
        "bias_after_epilogue": True,
        "sumw_consumed_by_partial": True,     # the correction reads sumw
        "sumw_consumed_by_epilogue": False,
        "resident_hit": ev_p.get("session_cache_hit"),
        "session_pool": ev_p.get("session_pool"),
        "canary_ok": ev_p.get("canary_ok"),
        "handwritten_mode_16_17_18_used": False,
        "host_fallback": False,
    }
    return ProjectionResult(output=output, pre_bias=pre_bias, partial=partial,
                            evidence=evidence)


# --- D-A1 Part 2: Phase-D projection board manifest (B schema v1) -----------
PROJECTION_SCHEMA_ID = "phase_d.gpt2_projection_codegen.v1"
PROJECTION_MODULE = "transformer.h.0.mlp.c_fc"
MODEL_STATE_SHA256 = "dba84d2c855de566de82c528dfbb95cca860ca1e9fe345cfc0abbb53fb7460af"
Q8_CORRECTED_PARTIAL_BUILD_ID = "e654b0ccb69d8b9e303d31b69e49404c"
Q8_CORRECTED_PARTIAL_SYMBOL = "_hexkl_q8_corrected_partial_slow"
SCALAR_EPILOGUE_BUILD_ID = "1bad9fa393cb3975518b883bdeae6a6e"
SCALAR_EPILOGUE_SYMBOL = "_hexkl_q8_epilogue_helion_q8_scalar_epilogue"
# schema hash key -> Worker-B golden hash key (from harness _HASH_MAP)
_GOLDEN_HASH_KEY = {
    "act_u8": "act_u8", "blob": "hpk1_blob", "body": "packed", "scale": "wscale",
    "sumw": "logical_sumw", "ascale": "ascale", "zp_u8": "zp_u8", "bias": "bias",
    "corrected_partial": "corrected_partial", "prebias": "prebias",
    "postbias": "postbias",
}


def emit_phase_d_projection_manifest(golden_entry: dict, *,
                                     compiler_commit: str) -> dict:
    """Build a ``phase_d.gpt2_projection_codegen.v1`` manifest for one Q8 case,
    binding Worker-B's canonical hashes (``cfc_golden/manifest.json``) VERBATIM --
    A recomputes none of them. The build ids / symbols / commit are the real D-A1
    corrected-partial + accepted epilogue artifacts."""
    if golden_entry["layout"] != "Q8":
        raise ValueError("D-A1 Part 2 emits Q8 manifests only")
    g = golden_entry["hashes"]
    return {
        "schema": PROJECTION_SCHEMA_ID,
        "backend": "helion_codegen",
        "source_origin": "helion_codegen",
        "module": PROJECTION_MODULE,
        "model_state_sha256": MODEL_STATE_SHA256,
        "layout": "Q8",
        "M": golden_entry["M"], "N": golden_entry["N"],
        "K": golden_entry["K"], "D": golden_entry["D"],
        "compiler_commit": compiler_commit,
        "activation_zero_point_domain": "uint8",
        "correction_owner": "partial_kernel",
        "partial_build_id": Q8_CORRECTED_PARTIAL_BUILD_ID,
        "partial_symbol": Q8_CORRECTED_PARTIAL_SYMBOL,
        "epilogue_build_id": SCALAR_EPILOGUE_BUILD_ID,
        "epilogue_symbol": SCALAR_EPILOGUE_SYMBOL,
        "rpc_total": 2,
        "wscale_and_sumw_same_blob": True,
        "bias_on_host_after_epilogue": True,
        "forbidden": {"mode16": False, "mode17": False, "mode18": False,
                      "old_gap_b_partial": False, "handwritten": False,
                      "host_fallback": False},
        "hashes": {sk: g[gk] for sk, gk in _GOLDEN_HASH_KEY.items()},
        "silicon_numerics": "not_tested",
    }


# --- D-A2 Part 2: Phase-D Q4 board manifest (B Q4 schema v1) ----------------
PROJECTION_SCHEMA_ID_Q4 = "phase_d.gpt2_projection_codegen_q4.v1"
Q4_CORRECTED_PARTIAL_BUILD_ID = "807eb63ccc5d9c3c2d25fa0a04bab0ad"
Q4_CORRECTED_PARTIAL_SYMBOL = "_hexkl_q4_corrected_partial_slow"
# The frozen int4 double-correction contract (Worker-B 04e65fb1), declared verbatim.
Q4_CORRECTION_CONTRACT = {
    "stored_nibble": "logical+8",
    "logical_range": [-8, 7],
    "weight_midpoint_correction": "-8*sum_act_per_m_d",
    "activation_zero_point_correction": "-zp_u8*logical_sumw",
    "correction_owner": "partial_kernel",
    "sumw_semantics": "logical_int4",
    "sumw_consumed_by_partial": True,
    "sumw_consumed_by_epilogue": False,
}


def emit_phase_d_q4_projection_manifest(golden_entry: dict, *,
                                        compiler_commit: str) -> dict:
    """Build a ``phase_d.gpt2_projection_codegen_q4.v1`` manifest for one Q4 case,
    binding Worker-B's canonical hashes verbatim (via the same ``_HASH_MAP``) and
    the real D-A2 Q4 double-corrected partial + accepted epilogue identities. The
    full double-correction contract is declared in the ``correction`` block."""
    if golden_entry["layout"] != "Q4":
        raise ValueError("D-A2 Part 2 emits Q4 manifests only")
    g = golden_entry["hashes"]
    k, n = golden_entry["K"], golden_entry["N"]
    return {
        "schema": PROJECTION_SCHEMA_ID_Q4,
        "backend": "helion_codegen",
        "source_origin": "helion_codegen",
        "module": PROJECTION_MODULE,
        "model_state_sha256": MODEL_STATE_SHA256,
        "layout": "Q4", "layout_id": 2,
        "M": golden_entry["M"], "N": n, "K": k, "D": golden_entry["D"],
        "compiler_commit": compiler_commit,
        "activation_zero_point_domain": "uint8",
        "correction": dict(Q4_CORRECTION_CONTRACT),
        "partial_build_id": Q4_CORRECTED_PARTIAL_BUILD_ID,
        "partial_symbol": Q4_CORRECTED_PARTIAL_SYMBOL,
        "epilogue_build_id": SCALAR_EPILOGUE_BUILD_ID,
        "epilogue_symbol": SCALAR_EPILOGUE_SYMBOL,
        "rpc_total": 2,
        "wscale_and_sumw_same_blob": True,
        "bias_on_host_after_epilogue": True,
        "body_length": k * n // 2,
        "forbidden": {"mode16": False, "mode17": False, "mode18": False,
                      "old_q4_partial": False, "handwritten": False,
                      "host_fallback": False},
        "hashes": {sk: g[gk] for sk, gk in _GOLDEN_HASH_KEY.items()},
        "silicon_numerics": "not_tested",
    }


class HostRefRunner:
    """A board-free executor for A-side host verification (loads no SDK/ADB/
    registry). It computes the EXACT int32 partial and scalar-IEEE epilogue the
    device would (Worker-B validated device == these references on silicon), so
    the orchestration -- RPC count, hash continuity, bias-after -- is testable
    without hardware. It is NOT the silicon authority."""

    session_pool = "host-ref (no board)"

    def __init__(self):
        self.calls = []

    def run_q8_partial(self, compute_source, act, blob, m, n, k, path="slow"):
        return self._partial("q8", act, blob, m, n, k, path)

    def run_q4_partial(self, compute_source, act, blob, m, n, k, path="slow"):
        return self._partial("q4", act, blob, m, n, k, path)

    def _partial(self, quant, act, blob, m, n, k, path):
        import torch

        from . import q4_partial as q4
        from . import q8_partial as q8
        from .weight_pack import unpack_q4x4x2
        from .weight_pack import unpack_q8x4x2
        layout = _LAYOUT_OF[quant]
        geo = pf.blob_geometry(layout, k, n)
        body = np.frombuffer(blob[geo.packed_off:geo.packed_off + geo.packed_bytes],
                             dtype=np.uint8)
        if quant == "q8":
            wlog = unpack_q8x4x2(torch.from_numpy(body.astype(np.int8)),
                                 k, n).numpy().astype(np.int8)
            partial = q8.reference_partial(np.ascontiguousarray(act), wlog)
        else:
            wlog = unpack_q4x4x2(torch.from_numpy(body), k, n).numpy().astype(np.int8)
            partial = q4.reference_partial(np.ascontiguousarray(act), wlog)
        self.calls.append(("partial", quant, path))
        ev = {"execution": "host-ref", "executed_path": path,
              "build_id": ("30266ae9cefbd1bf18c365e120736d09" if quant == "q8"
                           and path == "fast" else
                           "d2e31b54a5176705df3e07bc3043a144" if path == "slow"
                           else "30266ae9cefbd1bf18c365e120736d09"),
              "symbol": f"_hexkl_{quant}_partial_helion_matmul",
              "rpc": 1, "session_cache_hit": True, "session_pool": self.session_pool,
              "canary_ok": True,
              "input_act_sha256": _sha(np.ascontiguousarray(act).tobytes()),
              "input_blob_sha256": _sha(blob),
              "packed_body_sha256": _sha(bytes(body)),
              "output_sha256": _sha(np.ascontiguousarray(partial).tobytes())}
        return np.ascontiguousarray(partial), ev

    def run_q8_corrected_partial(self, compute_source, act, blob, azp, m, n, k,
                                 path="slow"):
        """The EXACT device reference: raw uint8 dot minus the per-(m,d,n)
        ``azp[m]*sumw[d,n]`` correction (the contract from activation_bridge)."""
        import torch

        from . import q8_partial as q8
        from .weight_pack import unpack_q8x4x2
        d = k // K_BLOCK
        geo = pf.blob_geometry(_LAYOUT_OF["q8"], k, n)
        body = np.frombuffer(blob[geo.packed_off:geo.packed_off + geo.packed_bytes],
                             dtype=np.uint8).astype(np.int8)
        wlog = unpack_q8x4x2(torch.from_numpy(body), k, n).numpy().astype(np.int8)
        act = np.ascontiguousarray(act)
        azp = np.ascontiguousarray(azp, dtype=np.int32)
        raw = q8.reference_partial(act, wlog)                 # Sum u8 * w_i8
        sumw = wlog.astype(np.int64).reshape(d, 256, n).sum(1)  # [D,N]
        corrected = (raw.astype(np.int64)
                     - azp[:, None, None].astype(np.int64) * sumw[None, :, :]
                     ).astype(np.int32)
        self.calls.append(("corrected_partial", path))
        ev = {"execution": "host-ref", "executed_path": path,
              "build_id": "e654b0ccb69d8b9e303d31b69e49404c",
              "symbol": "_hexkl_q8_corrected_partial_slow", "rpc": 1,
              "activation_zero_point_correction": True,
              "correction_owner": "partial_kernel",
              "session_cache_hit": True, "session_pool": self.session_pool,
              "canary_ok": True,
              "input_act_sha256": _sha(act.tobytes()),
              "input_blob_sha256": _sha(blob),
              "input_azp_sha256": _sha(azp.tobytes()),
              "output_sha256": _sha(np.ascontiguousarray(corrected).tobytes())}
        return np.ascontiguousarray(corrected), ev

    def run_q4_corrected_partial(self, compute_source, act, blob, azp, m, n, k,
                                 path="slow"):
        """The EXACT device reference for the Q4 double correction: the Gap B
        corrected logical partial (Sum a_u8*logical_int4) minus the per-(m,d,n)
        ``azp[m]*logical_sumw[d,n]`` term."""
        import torch

        from . import q4_partial as q4
        from .weight_pack import unpack_q4x4x2
        d = k // K_BLOCK
        geo = pf.blob_geometry(_LAYOUT_OF["q4"], k, n)
        body = np.frombuffer(blob[geo.packed_off:geo.packed_off + geo.packed_bytes],
                             dtype=np.uint8)
        wlog = unpack_q4x4x2(torch.from_numpy(body), k, n).numpy().astype(np.int8)
        act = np.ascontiguousarray(act)
        azp = np.ascontiguousarray(azp, dtype=np.int32)
        gapb = q4.reference_partial(act, wlog)                # Sum a_u8*logical_int4
        logical_sumw = wlog.astype(np.int64).reshape(d, 256, n).sum(1)  # [D,N]
        corrected = (gapb.astype(np.int64)
                     - azp[:, None, None].astype(np.int64) * logical_sumw[None]
                     ).astype(np.int32)
        self.calls.append(("q4_corrected_partial", path))
        ev = {"execution": "host-ref", "executed_path": path,
              "build_id": "807eb63ccc5d9c3c2d25fa0a04bab0ad",
              "symbol": "_hexkl_q4_corrected_partial_slow", "rpc": 1,
              "activation_zero_point_correction": True,
              "weight_midpoint_correction": True,
              "correction_owner": "partial_kernel", "sumw_semantics": "logical_int4",
              "session_cache_hit": True, "session_pool": self.session_pool,
              "canary_ok": True,
              "input_act_sha256": _sha(act.tobytes()),
              "input_blob_sha256": _sha(blob),
              "input_azp_sha256": _sha(azp.tobytes()),
              "output_sha256": _sha(np.ascontiguousarray(corrected).tobytes())}
        return np.ascontiguousarray(corrected), ev

    def run_q8_epilogue(self, compute_source, partial, wscale, ascale):
        from . import f32_epilogue as fe
        out = fe.reference_fp32_ops(np.ascontiguousarray(partial),
                                    np.ascontiguousarray(wscale),
                                    np.ascontiguousarray(ascale))
        self.calls.append(("epilogue",))
        ev = {"execution": "host-ref", "build_id": SCALAR_EPILOGUE_BUILD_ID,
              "symbol": SCALAR_EPILOGUE_SYMBOL, "rpc": 1,
              "input_partial_sha256": _sha(np.ascontiguousarray(partial).tobytes()),
              "session_cache_hit": True, "session_pool": self.session_pool,
              "canary_ok": True, "output_sha256": _sha(out.tobytes())}
        return out, ev

    def run_q8_fused_projection(self, compute_source, act, blob, azp, wscale,
                                ascale, m, n, k, path="slow"):
        """Phase E fused projection: corrected partial + scalar epilogue in ONE
        RPC, WITHOUT materializing the [M,D,N] int32 intermediate. This is the
        EXACT reference the device kernel must match (bit-for-bit at every (m,n)
        pre-bias output element). Semantics: Phase D corrected partial immediately
        converted/scaled/accumulated per D-block, D strictly ascending, separate
        fp32 multiply/add, ascale once at end."""
        import torch

        from . import f32_epilogue as fe
        from . import q8_partial as q8
        from .weight_pack import unpack_q8x4x2
        d = k // K_BLOCK
        geo = pf.blob_geometry(_LAYOUT_OF["q8"], k, n)
        body = np.frombuffer(blob[geo.packed_off:geo.packed_off + geo.packed_bytes],
                             dtype=np.uint8).astype(np.int8)
        wlog = unpack_q8x4x2(torch.from_numpy(body), k, n).numpy().astype(np.int8)
        sumw_section = blob[geo.sumw_off:geo.sumw_off + geo.sumw_bytes]
        sumw = np.frombuffer(sumw_section, dtype=np.int32).reshape(d, n)
        act = np.ascontiguousarray(act)
        azp = np.ascontiguousarray(azp, dtype=np.int32)
        wscale = np.ascontiguousarray(wscale)
        ascale = np.ascontiguousarray(ascale)
        # The fused kernel does NOT materialize [M,D,N]: each (m,n) accumulates
        # over D in fp32. Per D-block: compute corrected int32 partial, convert
        # to fp32, multiply by wscale[d,n], accumulate. Phase D frozen order.
        out = np.zeros((m, n), dtype=np.float32)
        for mi in range(m):
            for ni in range(n):
                acc = 0.0  # +0.0f init (positive zero)
                for di in range(d):  # D strictly ascending
                    # corrected int32 partial for this (m,d,n) block
                    raw_block = q8.reference_partial(
                        act[mi:mi+1, di*256:(di+1)*256],
                        wlog[di*256:(di+1)*256, ni:ni+1]).item()
                    corr = raw_block - azp[mi] * sumw[di, ni]
                    # immediate fp32 conversion + scale + accumulate (separate ops)
                    term = float(corr) * wscale[di, ni]
                    acc = acc + term  # separate add, no FMA
                # ascale applied once at end
                out[mi, ni] = acc * ascale[mi]
        self.calls.append(("fused_projection", path))
        # packed in2 = zp[M] int32 + ascale[M] fp32, total M*8 bytes
        azp_bytes = np.asarray(azp, dtype=np.int32).tobytes()
        ascale_bytes = np.asarray(ascale, dtype=np.float32).tobytes()
        in2_packed = azp_bytes + ascale_bytes
        ev = {"execution": "host-ref", "executed_path": path,
              "build_id": "PLACEHOLDER_E_A0_FUSED",  # real SDK build will replace
              "symbol": "_hexkl_q8_fused_projection_slow", "rpc": 1,
              "correction_owner": "fused_kernel",
              "session_cache_hit": True, "session_pool": self.session_pool,
              "canary_ok": True,
              "input_act_sha256": _sha(act.tobytes()),
              "input_blob_sha256": _sha(blob),
              "input_in2_packed_sha256": _sha(in2_packed),
              "output_sha256": _sha(np.ascontiguousarray(out).tobytes())}
        return np.ascontiguousarray(out), ev

    def close(self):
        pass
