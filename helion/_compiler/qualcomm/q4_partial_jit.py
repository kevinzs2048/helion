"""The public compiler-device JIT surface for the int4 nibble-partial (A-Q4.1a).

The sibling of ``q8_partial_jit``. It carries a REAL ``@helion.kernel`` matmul
(``matmul_u8_i4`` below, in this file so its source is readable by the compiler),
compiles it under the internal ``q4_partial_i32`` target so the recognized
matmul-region lowers to the int4 partial compute kernel, and:

* ``build_descriptor(M, N, K, path)`` -- the reproducible identity of the
  artifact: the six manifest hashes, the generated symbol, and the content
  ``build_id`` (shape-agnostic; path/source/spec/layout in the key, shape/blob
  not). Distinct from the two q8 partial ids and the epilogue id.
* ``run_q4_partial(act, full_q4_blob, N)`` -- run it on the device through the
  bounded-pool runner. The caller passes the COMPLETE Q4 HPK1 blob (layout id 2);
  this layer never wraps a bare body or normalises the caller's bytes.

Frozen contract (A/B converged; ``gapb.q4_partial_artifact.v1``): the correction
is applied INSIDE the partial kernel --
``partial = Σ act*unsigned_nibble - 8*Σ act`` -- so out0 is the already-corrected
LOGICAL int32 ``[M,D,N]`` (= ``Σ act*logical_int4``); no raw nibble dot is exposed,
no correction is pushed to the epilogue, and the blob ``sumw`` section is not read.
The correction is proven by the source / disassembly, never inferred from a label.

The carrier's weight is an int8 tensor holding LOGICAL int4 values in [-8, 7]
(int4 rides the int8 carrier). Its user-visible meaning is the merged [M, N]
matmul; under the ``q4_partial_i32`` scope its recognized region lowers to the
int32 [M, D, N] nibble-partial out-gate.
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
from . import q4_partial_device as qpd
from .device_jit import HelionDeviceJitRunner

SCHEMA_ID_Q4_V1 = "gapb.q4_partial_artifact.v1"
SCHEMA_ID_Q4_V2 = "gapb.q4_partial_artifact.v2"
SCHEMA_ID_Q4_FAST_V1 = "gapb.q4_partial_fast_artifact.v1"
ABI_TAG = "helion_hexagon_v4"
# The accepted Q4 PATH_SLOW build id (A-Q4.1a, compiler commit 0296e7b2). A FAST
# manifest binds this as ``slow_build_id`` and its own ``fast_build_id`` must
# differ from it (B's fast judge enforces both).
Q4_SLOW_BUILD_ID = "d2e31b54a5176705df3e07bc3043a144"
# The frozen PATH_FAST structural disasm contract (Worker-B ``4491425f``), measured
# independently by B from a fresh build of 0296e7b2. A FAST manifest's measured
# counts must equal this exactly; B's judge re-measures from the real objdump.
FROZEN_FAST_DISASM_COUNTS = {
    "vrmpy": 12, "vand": 6, "vlsr": 6, "vsub": 2, "vmem": 8,
    "qf32": 0, "sfadd": 0, "sfmpy": 0, "fma": 0, "call": 0, "scalar_kdot": 0,
}

# The frozen int4 correction contract (Worker-B ``14624d22`` CORRECTION_CONTRACT),
# declared VERBATIM in a v2 manifest -- exactly these seven keys, no aliases, no
# extras (B's validator rejects any drift or unknown key). The block only pins the
# declaration; the object actually applying the correction is proven by the
# source / disassembly + B's bit-exact silicon judge, never by this label.
Q4_CORRECTION_CONTRACT = {
    "logical_range": [-8, 7],
    "stored_nibble": "logical+8",
    "body_length": "K*N/2",
    "correction_owner": "partial_kernel",
    "correction": "-8*sum_act_per_m_d",
    "partial_is_logical_int32": True,
    "blob_sumw_consumed": False,
}
# The accepted q8 partial ids + the accepted epilogue id -- a Q4 build must
# differ from all three (asserted in build_descriptor and the tests).
Q8_PARTIAL_SLOW_BUILD_ID = "72575b673d1b6eb6888b62ef4152e108"
Q8_PARTIAL_FAST_BUILD_ID = "8c440af7518f8956b9afe19b1e16c7dd"
EPILOGUE_BUILD_ID = "1bad9fa393cb3975518b883bdeae6a6e"


@helion.kernel(backend="qualcomm",
               configs=[helion.Config(block_sizes=[32, 32, 256])])
def matmul_u8_i4(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The carrier u8xi4 matmul (int4 logical weight on an int8 carrier). Its
    user-visible result is the merged [M, N] int32 matmul; under the
    q4_partial_i32 target its recognized K-loop region lowers to the int32
    [M, D, N] nibble-partial out-gate."""
    M, K = a.shape
    K2, N = w.shape
    out = torch.empty([M, N], dtype=torch.int32, device=a.device)
    for tm, tn in hl.tile([M, N]):
        acc = hl.zeros([tm, tn], dtype=torch.int32)
        for tk in hl.tile(K):
            acc = torch.addmm(acc, a[tm, tk], w[tk, tn])
        out[tm, tn] = acc
    return out


class Q4PartialSourceError(RuntimeError):
    """The compile did not produce a region-lowered int4 partial compute kernel."""


def capture_partial_source(m: int, k: int, n: int, kernel=matmul_u8_i4,
                           path: str = "slow") -> str:
    """Compile ``kernel`` under q4_partial_i32 at ``path`` and return the region-
    lowered C.

    The trigger inputs are throwaway torch tensors of the given shape (only the
    SHAPE drives region recognition; the values never reach the device). The
    compile is expected to stop once the region has emitted its device kernel; a
    later exception from the unfinished merged-[M,N] host wrapper is swallowed.
    """
    from . import hexagon_jit as hj

    act = torch.zeros((m, k), dtype=torch.uint8)
    # logical int4 values in [-8, 7] on the int8 carrier.
    weight = torch.zeros((k, n), dtype=torch.int8)
    captured: dict[str, str] = {}
    original = walker._emit_matmul_region_c

    def hook(name, params, call, p):
        c = original(name, params, call, p)
        captured["source"] = c
        return c

    walker._emit_matmul_region_c = hook
    try:
        with mt.matmul_target_scope(mt.TARGET_Q4_PARTIAL_I32), \
                hj.path_scope(path):
            try:
                kernel(act, weight)
            except Exception:
                pass
    finally:
        walker._emit_matmul_region_c = original

    src = captured.get("source")
    if not src or "_hexkl_q4_partial_" not in src:
        raise Q4PartialSourceError(
            "no q4_partial region compute kernel was emitted -- the matmul "
            "region was not recognized under the q4_partial_i32 target")
    return src


def _sha(s: str | bytes) -> str:
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()


def _symbol(compute_source: str) -> str:
    import re

    m = re.search(r"\bint\s+(_hexkl_q4_partial_\w+)\s*\(", compute_source)
    if m is None:
        raise Q4PartialSourceError(
            "compute source has no _hexkl_q4_partial_* entry")
    return m.group(1)


def _ir_canonical(symbol: str) -> str:
    """A stable digest of the region-lowering DECISION: what internal target ran,
    what out-gate it produced, how it accumulates, and -- the int4 specifics --
    the unsigned nibble decode and the in-kernel midpoint correction that make the
    out-gate the LOGICAL int32 partial. Shape-agnostic (the artifact is)."""
    return json.dumps({
        "matmul_target": mt.TARGET_Q4_PARTIAL_I32,
        "region_symbol": symbol,
        "out_gate": "int32[M,D,N]",
        "output_order": "[m][d][n]",
        "accumulate": "per-256-K-block",
        "merge_d": False, "scale": False, "zero_point": False, "float": False,
        "weight_decode": "unsigned_nibble_low_and0x0F_high_lsr4",
        "correction": "minus_8_times_actsum_per_m_d",
        "correction_owner": "partial_kernel",
        "partial_is_logical_int32": True,
        "blob_sumw_consumed": False,
    }, sort_keys=True)


def _toolchain_and_deps_sha(spec) -> tuple[str, str, str]:
    """(arch, tool_sha, deps_sha) -- toolchain identity by VERSION (not path)."""
    from .device import hexagon_cross as hx

    tc = hx.CrossToolchain.from_env()
    dev = hx.device_dir()
    deps = [dev / "helion_hexagon_abi.h", dev / "helion_pack_format.h",
            dev / "helion_q4_partial.h"]
    deps_sha = _sha("|".join(f"{p.name}:{_sha(p.read_bytes())}" for p in deps))
    tool_sha = _sha("|".join([tc.version, tc.dsp_arch, spec.source_language,
                              str(hx.CODEGEN_FLAGS)]))
    return tc.dsp_arch, tool_sha, deps_sha


def build_descriptor(m: int, n: int, k: int, path: str = "slow") -> dict:
    """The reproducible artifact identity for one shape: six hashes, the symbol,
    and the content build_id. Requires the cross toolchain (version/arch/flags)
    for the build_id, but compiles nothing and touches no board.

    The build id folds in path/source/spec/layout/toolchain/deps and NOT the
    runtime shape/case/blob -- so all accepted shapes share one Q4-slow id, and
    that id differs from the two q8 partial ids and the epilogue id (the layout,
    the nibble source and the q4 deps all differ)."""
    from .device import abi
    from .q8_partial_jit import compute_build_id

    compute = capture_partial_source(m, k, n, path=path)
    symbol = _symbol(compute)
    spec = qpd.q4_partial_spec(symbol, m, n, k, path)
    kernel_cpp = qpd.kernel_cpp(compute)
    adapter = qpd.adapter_cpp(spec)
    ir = _ir_canonical(symbol)

    arch, tool_sha, deps_sha = _toolchain_and_deps_sha(spec)
    build_id = compute_build_id(
        abi_version=abi.ABI_VERSION, mode=qpd.MODE_Q4_PARTIAL_DEVICE, arch=arch,
        kernel_sha=_sha(kernel_cpp), adapter_sha=_sha(adapter),
        spec_build_sha=spec.build_sha256(), tool_sha=tool_sha,
        deps_sha=deps_sha)
    if build_id in (Q8_PARTIAL_SLOW_BUILD_ID, Q8_PARTIAL_FAST_BUILD_ID,
                    EPILOGUE_BUILD_ID):
        raise Q4PartialSourceError(
            f"Q4 build_id {build_id} collides with an accepted q8/epilogue id")

    hashes = {
        "generated_source": _sha(compute),
        "kernel": _sha(kernel_cpp),
        "adapter": _sha(adapter),
        "spec": spec.build_sha256(),
        "ir": _sha(ir),
        "artifact": _sha(kernel_cpp + "\x00" + adapter + "\x00"
                         + spec.build_canonical()),
    }
    return {
        "compute_source": compute, "symbol": symbol, "spec": spec,
        "kernel_cpp": kernel_cpp, "adapter": adapter, "hashes": hashes,
        "build_id": build_id, "M": m, "N": n, "K": k, "D": k // qpd.K_BLOCK,
        "path": path,
    }


def emit_manifest(golden_case: str, m: int, n: int, k: int, *,
                  compiler_commit: str, blob_identity: dict,
                  path: str = "slow") -> dict:
    """Assemble a ``gapb.q4_partial_artifact.v2`` manifest for one case.

    v2 = the v1 fields + the REQUIRED frozen ``correction`` block (Worker-B
    ``14624d22``). The correction block is exactly ``Q4_CORRECTION_CONTRACT`` --
    seven keys, no aliases, no extras -- so B's ``validate_q4_manifest_v2`` /
    ``validate_for_q4_t4`` accept it. ``blob_identity`` is Worker-B's canonical Q4
    blob hash-set for this case, copied verbatim -- A never builds its own blob;
    the identity here is B's authority. The build id / hashes / source / API are
    unchanged from the historical v1 handoff (they are build-derived, not
    manifest-derived); only the manifest declaration is versioned to v2."""
    d = build_descriptor(m, n, k, path)
    dd = k // qpd.K_BLOCK
    return {
        "schema": SCHEMA_ID_Q4_V2,
        "path": path,
        "compiler_commit": compiler_commit,
        "build_id": d["build_id"],
        "hashes": d["hashes"],
        "mode": qpd.MODE_Q4_PARTIAL_DEVICE,
        "layout_id": qpd.LAYOUT_ID,
        "layout_version": qpd.LAYOUT_VERSION,
        "arch": "v73",
        "M": m, "N": n, "K": k, "D": dd,
        "output_shape": [m, dd, n],
        "output_order": "[m][d][n]",
        "generated_symbol": d["symbol"],
        "golden_case": golden_case,
        "blob": {
            "full_sha256": blob_identity["full_sha256"],
            "body_sha256": blob_identity["body_sha256"],
            "body_offset": blob_identity["body_offset"],
            "body_length": blob_identity["body_length"],
            "scale_meta_sha256": blob_identity["scale_meta_sha256"],
            "sumw_meta_sha256": blob_identity["sumw_meta_sha256"],
        },
        # the frozen correction block, VERBATIM (exactly these seven keys): the
        # midpoint correction is in the partial kernel, out0 is the logical int32
        # partial, HPK1 sumw is not consumed. Proven by source/disassembly, not
        # this label; declared here because B's v2 gate requires it.
        "correction": dict(Q4_CORRECTION_CONTRACT),
    }


def emit_fast_manifest(golden_case: str, m: int, n: int, k: int, *,
                       compiler_commit: str, blob_identity: dict,
                       disasm_counts: dict) -> dict:
    """Assemble a ``gapb.q4_partial_fast_artifact.v1`` manifest for one case.

    The FAST artifact has its OWN build id and disassembly contract but the SAME
    canonical Q4 blob and the SAME seven-field correction contract as slow v2.
    ``disasm_counts`` are MEASURED from a fresh build by the caller (not
    transcribed); this validates them against the frozen structural contract and
    fails loud on any drift, and binds ``slow_build_id`` to the accepted Q4 slow
    id. ``blob_identity`` is Worker-B's canonical Q4 blob hash-set, verbatim (the
    same bytes the slow v2 manifest binds)."""
    d = build_descriptor(m, n, k, "fast")
    if d["build_id"] in (Q8_PARTIAL_SLOW_BUILD_ID, Q8_PARTIAL_FAST_BUILD_ID,
                         EPILOGUE_BUILD_ID, Q4_SLOW_BUILD_ID):
        raise Q4PartialSourceError(
            f"FAST build_id {d['build_id']} collides with a slow/q8/epilogue id")
    if dict(disasm_counts) != FROZEN_FAST_DISASM_COUNTS:
        raise Q4PartialSourceError(
            f"measured fast disasm counts {dict(disasm_counts)} != frozen "
            f"structural contract {FROZEN_FAST_DISASM_COUNTS}")
    dd = k // qpd.K_BLOCK
    return {
        "schema": SCHEMA_ID_Q4_FAST_V1,
        "path": "fast",
        "compiler_commit": compiler_commit,
        "fast_build_id": d["build_id"],
        "slow_build_id": Q4_SLOW_BUILD_ID,
        "target_symbol": d["symbol"],
        "source_origin": "helion_codegen",
        "mode": qpd.MODE_Q4_PARTIAL_DEVICE,
        "layout_id": qpd.LAYOUT_ID,
        "hashes": d["hashes"],
        "disasm_counts": dict(disasm_counts),
        "correction": dict(Q4_CORRECTION_CONTRACT),
        "M": m, "N": n, "K": k, "D": dd,
        "output_shape": [m, dd, n],
        "output_order": "[m][d][n]",
        "golden_case": golden_case,
        "blob": {
            "full_sha256": blob_identity["full_sha256"],
            "body_sha256": blob_identity["body_sha256"],
            "body_offset": blob_identity["body_offset"],
            "body_length": blob_identity["body_length"],
            "scale_meta_sha256": blob_identity["scale_meta_sha256"],
            "sumw_meta_sha256": blob_identity["sumw_meta_sha256"],
        },
        "silicon_numerics": "not_tested",
    }


def run_q4_partial(act: np.ndarray, full_blob: bytes, n: int, *,
                   runner: HelionDeviceJitRunner | None = None,
                   lowering_path: str = "slow") -> tuple[np.ndarray, dict]:
    """Compile the carrier matmul to the int4 partial and run it on the device.

    Returns ``(partial[M, D, N] int32, evidence)``. ``full_blob`` is the COMPLETE
    Q4 HPK1 blob (layout id 2) for the weight, transported to the device
    byte-for-byte; ``n`` is the logical N (the blob carries K). The evidence
    carries ``correction_applied=True`` -- but the correction itself is proven by
    the source / disassembly, not asserted by that label."""
    if act.dtype != np.uint8:
        raise ValueError(f"activation must be uint8, got {act.dtype}")
    m, k = act.shape
    compute_source = capture_partial_source(m, k, n, path=lowering_path)
    own = runner is None
    runner = runner or HelionDeviceJitRunner()
    try:
        return runner.run_q4_partial(compute_source, act, full_blob, m, n, k,
                                     lowering_path)
    finally:
        if own:
            runner.close()
