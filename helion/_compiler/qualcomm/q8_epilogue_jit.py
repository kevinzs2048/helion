"""The public compiler-device JIT surface for the int8 scalar fp32 epilogue.

Carries a real ``@helion.kernel`` reduction (``q8_scalar_epilogue`` below, in this
file so its source is readable) whose recognized reduction lowers -- under the
internal ``q8_scalar_epilogue_f32`` target -- to the dedicated whole-region
epilogue emitter, and runs THAT on the device through the bounded-pool runner.

Public call:
    run_q8_scalar_epilogue(partial, wscale, ascale) -> (float32[M,N], evidence)

``partial`` is int32 ``[M,D,N]``, ``wscale`` float32 ``[D,N]``, ``ascale``
float32 ``[M]``; the caller's exact bytes are transported (host-side scale
validation runs first). path is fixed ``slow`` (scalar IEEE; there is no fast
qf32 epilogue path). Nothing hand-written substitutes for the compiler output.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import torch

import helion
import helion.language as hl

from . import c_ast_walker as walker
from . import matmul_target as mt
from . import q8_epilogue_device as qed
from .device_jit import HelionDeviceJitRunner

SCHEMA_ID_EPILOGUE_V1 = "gapb.q8_scalar_epilogue_artifact.v1"
PARTIAL_SLOW_BUILD_ID = "72575b673d1b6eb6888b62ef4152e108"
PARTIAL_FAST_BUILD_ID = "8c440af7518f8956b9afe19b1e16c7dd"


@helion.kernel(backend="qualcomm",
               configs=[helion.Config(block_sizes=[1, 64])])
def q8_scalar_epilogue(partial: torch.Tensor, wscale: torch.Tensor,
                       ascale: torch.Tensor) -> torch.Tensor:
    """Carrier: out[m,n] = ascale[m] * sum_d(fp32(partial[m,d,n]) * wscale[d,n]).

    Its recognized reduction lowers to the dedicated whole-region epilogue
    emitter under the q8_scalar_epilogue_f32 target."""
    M, D, N = partial.shape
    out = torch.empty([M, N], dtype=torch.float32, device=partial.device)
    for tm, tn in hl.tile([M, N]):
        p = partial[tm, :, tn].to(torch.float32)
        acc = (p * wscale[:, tn]).sum(dim=1)
        out[tm, tn] = acc * ascale[tm][:, None]
    return out


class Q8EpilogueSourceError(RuntimeError):
    """The compile did not produce a region-lowered epilogue compute kernel."""


class ScaleContractError(ValueError):
    """A scale operand violates the frozen contract (finite / non-negative /
    +0.0 the only legal zero, checked by the sign bit)."""


def validate_scales(wscale: np.ndarray, ascale: np.ndarray, m: int, d: int,
                    n: int) -> None:
    """Frozen scale contract, host side: float32, contiguous, exact shape,
    finite, non-negative with +0.0 the only legal zero (-0.0 refused by sign
    bit). Mirrors the device adapter so a bad scale is refused before the RPC."""
    for name, s, shape in (("wscale", wscale, (d, n)), ("ascale", ascale, (m,))):
        if s.dtype != np.float32:
            raise ScaleContractError(f"{name} must be float32, got {s.dtype}")
        if not s.flags["C_CONTIGUOUS"]:
            raise ScaleContractError(f"{name} must be contiguous")
        if s.shape != shape:
            raise ScaleContractError(f"{name} shape {s.shape} != {shape}")
        bits = s.view(np.uint32)
        if np.any((bits & 0x7F800000) == 0x7F800000):
            raise ScaleContractError(f"{name} has a non-finite value (NaN/Inf)")
        if np.any(bits & 0x80000000):
            raise ScaleContractError(
                f"{name} has a negative or -0.0 value (+0.0 is legal)")


# The whole-region epilogue kernel is shape-agnostic (M/N/D are runtime), so it
# is captured ONCE from a fixed representative trigger shape and reused for every
# shape. The trigger uses D >= 2 so the reduction is a real tl.sum (a D==1 sum is
# optimised away, leaving nothing to recognise).
_CAPTURE_M, _CAPTURE_D, _CAPTURE_N = 1, 2, 128


def capture_epilogue_source(kernel=q8_scalar_epilogue) -> str:
    """Compile ``kernel`` under the q8_scalar_epilogue_f32 target and return the
    shape-agnostic region-lowered whole-region epilogue C.

    The kernel's ``_HexagonKernel`` instance is caught by spying ``__call__``
    (the first host call, whose default-target build may fail -- swallowed), then
    ``generate_source`` is run under the epilogue target: that calls the walker's
    ``emit_for_path`` directly (recognize -> whole-region C), with no g++ step and
    no dependence on how ``emit_for_path`` is imported."""
    from . import hexagon_jit as hj

    partial = torch.zeros((_CAPTURE_M, _CAPTURE_D, _CAPTURE_N), dtype=torch.int32)
    wscale = torch.ones((_CAPTURE_D, _CAPTURE_N), dtype=torch.float32)
    ascale = torch.ones((_CAPTURE_M,), dtype=torch.float32)
    seen: dict = {}
    # hexagon_jit binds emit_for_path by name (from .c_ast_walker import ...), so
    # hook it in ITS namespace -- that is the reference the launcher calls.
    original = hj.emit_for_path

    def hook(*a, **k):
        c = original(*a, **k)
        seen["src"] = c
        return c

    hj.emit_for_path = hook
    try:
        with mt.matmul_target_scope(mt.TARGET_Q8_SCALAR_EPILOGUE_F32):
            try:
                kernel(partial, wscale, ascale)
            except Exception:
                pass
    finally:
        hj.emit_for_path = original
    src = seen.get("src")
    if not src or "_hexkl_q8_epilogue_" not in src:
        raise Q8EpilogueSourceError(
            "no q8 epilogue whole-region kernel was emitted")
    return src


def _sha(s: str | bytes) -> str:
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()


def _ir_canonical(symbol: str) -> str:
    return json.dumps({
        "compilation_target": mt.TARGET_Q8_SCALAR_EPILOGUE_F32,
        "region_symbol": symbol,
        "out_gate": "float32[M,N]",
        "arithmetic": qed.ARITHMETIC_ORDER,
        "reduce_axis": "D_ascending", "ffp_contract": "off",
        "fma": False, "qf32": False, "fp64_accum": False,
    }, sort_keys=True)


def build_descriptor(m: int, n: int, k: int) -> dict:
    """Reproducible epilogue artifact identity: six hashes, symbol, build_id.
    Shape-agnostic (M/N/K runtime); requires the cross toolchain for build_id."""
    from .device import abi
    from .device import hexagon_cross as hx

    d = k // qed.K_BLOCK
    compute = capture_epilogue_source()
    import re
    symbol = re.search(r"void (_hexkl_q8_epilogue_\w+)\(", compute).group(1)
    spec = qed.epilogue_spec(symbol, m, n, k)
    kernel_cpp = qed.kernel_cpp(compute)
    adapter = qed.adapter_cpp(spec)
    ir = _ir_canonical(symbol)

    tc = hx.CrossToolchain.from_env()
    dev = hx.device_dir()
    deps = [dev / "helion_hexagon_abi.h", dev / "helion_f32_epilogue.h",
            dev / "helion_pack_format.h"]
    deps_sha = _sha("|".join(f"{p.name}:{_sha(p.read_bytes())}" for p in deps))
    tool_sha = _sha("|".join([tc.version, tc.dsp_arch, spec.source_language,
                              str(hx.CODEGEN_FLAGS)]))
    build_id = _sha("|".join([
        str(abi.ABI_VERSION), str(qed.MODE_Q8_EPILOGUE_DEVICE), tc.dsp_arch,
        _sha(kernel_cpp), _sha(adapter), spec.build_sha256(), tool_sha,
        deps_sha]))[:32]
    hashes = {
        "generated_source": _sha(compute),
        "kernel": _sha(kernel_cpp),
        "adapter": _sha(adapter),
        "spec": spec.build_sha256(),
        "ir": _sha(ir),
        "artifact": _sha(kernel_cpp + "\x00" + adapter + "\x00"
                         + spec.build_canonical()),
    }
    return {"compute_source": compute, "symbol": symbol, "spec": spec,
            "hashes": hashes, "build_id": build_id,
            "M": m, "N": n, "K": k, "D": d}


def emit_epilogue_manifest(golden_case: str, m: int, n: int, k: int, *,
                           compiler_commit: str, manifest_commit: str,
                           input_output_hashes: dict) -> dict:
    """Assemble a ``gapb.q8_scalar_epilogue_artifact.v1`` manifest for one case,
    binding Worker-B's canonical partial/wscale/ascale/output hashes verbatim."""
    d = build_descriptor(m, n, k)
    if d["build_id"] in (PARTIAL_SLOW_BUILD_ID, PARTIAL_FAST_BUILD_ID):
        raise Q8EpilogueSourceError(
            "epilogue build_id collides with a partial build_id")
    dd = k // qed.K_BLOCK
    return {
        "schema": SCHEMA_ID_EPILOGUE_V1,
        "path": "slow",
        "compiler_commit": compiler_commit,
        "manifest_commit": manifest_commit,
        "build_id": d["build_id"],
        "mode": qed.MODE_Q8_EPILOGUE_DEVICE,
        "hashes": d["hashes"],
        "arithmetic_order": qed.ARITHMETIC_ORDER,
        "ffp_contract": "off",
        "forbidden": {"qf32": 0, "fma": 0},
        "M": m, "N": n, "K": k, "D": dd,
        "output_shape": [m, n],
        "input_shapes": {"partial": [m, dd, n], "wscale": [dd, n],
                         "ascale": [m]},
        "partial_sha256": input_output_hashes["partial_sha256"],
        "wscale_sha256": input_output_hashes["wscale_sha256"],
        "ascale_sha256": input_output_hashes["ascale_sha256"],
        "output_sha256": input_output_hashes["output_sha256"],
        "golden_case": golden_case,
        "silicon_numerics": "not_tested",
    }


# The int4 chain reuses the SAME accepted epilogue artifact as int8 (build id
# 1bad9fa3..., layout-agnostic). These are the two accepted Q4 partial build ids
# that feed it; the epilogue id must differ from both.
SCHEMA_ID_Q4_EPILOGUE_V1 = "gapb.q4_scalar_epilogue_artifact.v1"
LAYOUT_ID_Q4 = 2   # int4 K-block pack (the partial's layout; the epilogue is agnostic)
Q4_PARTIAL_SLOW_BUILD_ID = "d2e31b54a5176705df3e07bc3043a144"
Q4_PARTIAL_FAST_BUILD_ID = "30266ae9cefbd1bf18c365e120736d09"
# The frozen four-field int4 chain contract (Worker-B 8e83a3c6): the partial is
# already the corrected logical int32, and the HPK1 sumw is consumed by neither
# stage. Declared VERBATIM -- exactly these keys, no aliases, no extras.
Q4_EPILOGUE_CORRECTION_CONTRACT = {
    "partial_is_corrected_logical_int32": True,
    "correction_owner": "partial_kernel",
    "blob_sumw_consumed_by_partial": False,
    "blob_sumw_consumed_by_epilogue": False,
}


def emit_q4_epilogue_manifest(golden_case: str, m: int, n: int, d: int, *,
                              compiler_commit: str, manifest_commit: str,
                              input_output_hashes: dict) -> dict:
    """Assemble a ``gapb.q4_scalar_epilogue_artifact.v1`` manifest for one case.

    The int4 chain reuses the accepted (layout-agnostic) scalar fp32 epilogue
    UNCHANGED -- same build id, same arithmetic. This manifest declares the
    int4-specific invariants B's Q4 schema carries (layout 2, the accepted Q4
    partial build ids that feed it, partial-pre-corrected, sumw consumed by
    neither stage, wscale == the canonical Q4 blob scale section) and binds
    Worker-B's canonical partial/wscale/ascale/output hashes verbatim. The Q8
    epilogue schema/artifact/build-id/API are NOT touched."""
    desc = build_descriptor(m, n, d * qed.K_BLOCK)
    if desc["build_id"] in (Q4_PARTIAL_SLOW_BUILD_ID, Q4_PARTIAL_FAST_BUILD_ID,
                            PARTIAL_SLOW_BUILD_ID, PARTIAL_FAST_BUILD_ID):
        raise Q8EpilogueSourceError(
            "epilogue build_id collides with a partial build_id")
    return {
        "schema": SCHEMA_ID_Q4_EPILOGUE_V1,
        "path": "slow",
        "compiler_commit": compiler_commit,
        "manifest_commit": manifest_commit,
        "build_id": desc["build_id"],
        "layout_id": LAYOUT_ID_Q4,
        "mode": qed.MODE_Q8_EPILOGUE_DEVICE,
        "hashes": desc["hashes"],
        "arithmetic_order": qed.ARITHMETIC_ORDER,
        "ffp_contract": "off",
        "forbidden": {"qf32": 0, "fma": 0},
        "M": m, "N": n, "D": d,
        "output_shape": [m, n],
        "input_shapes": {"partial": [m, d, n], "wscale": [d, n], "ascale": [m]},
        "partial_sha256": input_output_hashes["partial_sha256"],
        "wscale_sha256": input_output_hashes["wscale_sha256"],
        "ascale_sha256": input_output_hashes["ascale_sha256"],
        "output_sha256": input_output_hashes["output_sha256"],
        "accepted_partial_build_ids": {"slow": Q4_PARTIAL_SLOW_BUILD_ID,
                                       "fast": Q4_PARTIAL_FAST_BUILD_ID},
        "wscale_equals_canonical_scale": True,
        "correction": dict(Q4_EPILOGUE_CORRECTION_CONTRACT),
        "golden_case": golden_case,
        "silicon_numerics": "not_tested",
    }


def run_q8_scalar_epilogue(partial: np.ndarray, wscale: np.ndarray,
                           ascale: np.ndarray, *,
                           runner: HelionDeviceJitRunner | None = None
                           ) -> tuple[np.ndarray, dict]:
    """Compile the carrier epilogue to the whole-region kernel and run it on the
    device. Returns ``(out float32[M,N], evidence)``. Scales are validated host
    side against the frozen contract before the RPC."""
    if partial.dtype != np.int32:
        raise ValueError(f"partial must be int32, got {partial.dtype}")
    m, d, n = partial.shape
    validate_scales(wscale, ascale, m, d, n)
    compute = capture_epilogue_source()
    own = runner is None
    runner = runner or HelionDeviceJitRunner()
    try:
        return runner.run_q8_epilogue(compute, partial, wscale, ascale)
    finally:
        if own:
            runner.close()
