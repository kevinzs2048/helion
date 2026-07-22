"""The public compiler-device JIT surface for the int8 integer partial.

This is the one surface Worker-B fresh-builds against. It carries a real
``@helion.kernel`` u8xi8 matmul (``matmul_u8_i8`` below, in this file so its
source is readable by the compiler), compiles it under the internal
``q8_partial_i32`` target so the recognized matmul-region lowers to the partial
compute kernel, and:

* ``build_descriptor(M, N, K, path)`` -- the reproducible identity of the
  artifact: the six manifest hashes, the generated symbol, and the content
  ``build_id``. No board, no toolchain state leaks in beyond version+arch+flags.
* ``run_q8_partial(act, full_blob, N)`` -- run it on the device through the
  bounded-pool runner. The caller passes the COMPLETE HPK1 blob; this layer never
  wraps a bare body or normalises the caller's bytes.

Nothing hand-written substitutes for the compiler output: the compute source is
captured from ``c_ast_walker._emit_matmul_region_c`` during the real compile, and
its ``_hexkl_q8_partial_*`` symbol is what the manifest records. The user-visible
meaning of ``matmul_u8_i8`` is unchanged -- the merged ``[M, N]`` matmul; the
partial is only what it lowers to under the explicit internal scope.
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
from . import q8_partial_device as qpd
from .device_jit import HelionDeviceJitRunner

SCHEMA_ID_V2 = "gapb.q8_partial_artifact.v2"
ABI_TAG = "helion_hexagon_v4"


@helion.kernel(backend="qualcomm",
               configs=[helion.Config(block_sizes=[32, 32, 256])])
def matmul_u8_i8(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The carrier u8xi8 matmul. Its user-visible result is the merged [M, N]
    int32 matmul; under the q8_partial_i32 target its recognized K-loop region
    lowers to the int32 [M, D, N] partial out-gate."""
    M, K = a.shape
    K2, N = w.shape
    out = torch.empty([M, N], dtype=torch.int32, device=a.device)
    for tm, tn in hl.tile([M, N]):
        acc = hl.zeros([tm, tn], dtype=torch.int32)
        for tk in hl.tile(K):
            acc = torch.addmm(acc, a[tm, tk], w[tk, tn])
        out[tm, tn] = acc
    return out


class Q8PartialSourceError(RuntimeError):
    """The compile did not produce a region-lowered partial compute kernel."""


def capture_partial_source(m: int, k: int, n: int, kernel=matmul_u8_i8,
                           path: str = "slow") -> str:
    """Compile ``kernel`` under q8_partial_i32 at ``path`` and return the region-
    lowered C.

    The trigger inputs are throwaway torch tensors of the given shape (only the
    SHAPE drives region recognition; the values never reach the device). The
    compile is expected to stop once the region has emitted its device kernel;
    a later exception from the unfinished merged-[M,N] host wrapper is swallowed.
    """
    from . import hexagon_jit as hj

    act = torch.zeros((m, k), dtype=torch.uint8)
    weight = torch.zeros((k, n), dtype=torch.int8)
    captured: dict[str, str] = {}
    original = walker._emit_matmul_region_c

    def hook(name, params, call, p):
        c = original(name, params, call, p)
        captured["source"] = c
        return c

    walker._emit_matmul_region_c = hook
    try:
        with mt.matmul_target_scope(mt.TARGET_Q8_PARTIAL_I32), \
                hj.path_scope(path):
            try:
                kernel(act, weight)
            except Exception:
                pass
    finally:
        walker._emit_matmul_region_c = original

    src = captured.get("source")
    if not src or "_hexkl_q8_partial_" not in src:
        raise Q8PartialSourceError(
            "no q8_partial region compute kernel was emitted -- the matmul "
            "region was not recognized under the q8_partial_i32 target")
    return src


def _sha(s: str | bytes) -> str:
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()


def _symbol(compute_source: str) -> str:
    import re

    m = re.search(r"\bint\s+(_hexkl_q8_partial_\w+)\s*\(", compute_source)
    if m is None:
        raise Q8PartialSourceError("compute source has no _hexkl_q8_partial_* entry")
    return m.group(1)


def _ir_canonical(symbol: str) -> str:
    """A stable digest of the region-lowering DECISION, distinct from the device
    ABI spec: what internal target ran, what out-gate it produced, how it
    accumulates. Shape-agnostic (the artifact is), so all cases share it."""
    return json.dumps({
        "matmul_target": mt.TARGET_Q8_PARTIAL_I32,
        "region_symbol": symbol,
        "out_gate": "int32[M,D,N]",
        "output_order": "[m][d][n]",
        "accumulate": "per-256-K-block",
        "merge_d": False, "scale": False, "zero_point": False, "float": False,
    }, sort_keys=True)


def compute_build_id(*, abi_version: int, mode: int, arch: str,
                     kernel_sha: str, adapter_sha: str, spec_build_sha: str,
                     tool_sha: str, deps_sha: str) -> str:
    """The artifact build id: a content hash over EVERY field that must change
    the artifact's identity.

    The lowering PATH is inside ``spec_build_sha`` (the LaunchSpec's build
    canonical carries ``lowering_path``), so slow / fast_fake / fast are distinct
    artifacts and can never be reused for each other. The runtime shape (M/N/K),
    the golden case, and the input bytes are deliberately ABSENT -- they are
    per-call / per-case, not build identity.
    """
    return _sha("|".join([
        str(abi_version), str(mode), arch, kernel_sha, adapter_sha,
        spec_build_sha, tool_sha, deps_sha]))[:32]


def _toolchain_and_deps_sha(spec) -> tuple[str, str, str]:
    """(arch, tool_sha, deps_sha) -- toolchain identity by VERSION (not path)."""
    from .device import hexagon_cross as hx

    tc = hx.CrossToolchain.from_env()
    dev = hx.device_dir()
    deps = [dev / "helion_hexagon_abi.h", dev / "helion_pack_format.h",
            dev / "helion_q8_partial.h"]
    deps_sha = _sha("|".join(f"{p.name}:{_sha(p.read_bytes())}" for p in deps))
    tool_sha = _sha("|".join([tc.version, tc.dsp_arch, spec.source_language,
                              str(hx.CODEGEN_FLAGS)]))
    return tc.dsp_arch, tool_sha, deps_sha


def build_descriptor(m: int, n: int, k: int, path: str = "slow") -> dict:
    """The reproducible artifact identity for one shape: six hashes, the symbol,
    and the content build_id. Requires the cross toolchain (version/arch/flags)
    for the build_id, but compiles nothing and touches no board."""
    from .device import abi

    compute = capture_partial_source(m, k, n, path=path)
    symbol = _symbol(compute)
    spec = qpd.q8_partial_spec(symbol, m, n, k, path)
    kernel_cpp = qpd.kernel_cpp(compute)
    adapter = qpd.adapter_cpp(spec)
    ir = _ir_canonical(symbol)

    arch, tool_sha, deps_sha = _toolchain_and_deps_sha(spec)
    build_id = compute_build_id(
        abi_version=abi.ABI_VERSION, mode=qpd.MODE_Q8_PARTIAL_DEVICE, arch=arch,
        kernel_sha=_sha(kernel_cpp), adapter_sha=_sha(adapter),
        spec_build_sha=spec.build_sha256(), tool_sha=tool_sha,
        deps_sha=deps_sha)

    hashes = {
        "generated_source": _sha(compute),
        "kernel": _sha(kernel_cpp),
        "adapter": _sha(adapter),
        "spec": spec.build_sha256(),
        "ir": _sha(ir),
        # reproducible artifact-definition digest (the compilable content), a
        # distinct value from build_id which also folds in toolchain+deps.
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
    """Assemble a ``gapb.q8_partial_artifact.v2`` manifest for one case.

    ``blob_identity`` is Worker-B's canonical blob hash-set for this case (full/
    body/scale/sumw sha256 + body offset/length), copied verbatim -- A never
    builds its own blob; the identity here is B's authority.
    """
    d = build_descriptor(m, n, k, path)
    dd = k // qpd.K_BLOCK
    return {
        "schema": SCHEMA_ID_V2,
        "compiler_commit": compiler_commit,
        "hashes": d["hashes"],
        "path": path,
        "mode": qpd.MODE_Q8_PARTIAL_DEVICE,
        "abi": ABI_TAG,
        "arch": "v73",
        "build_id": d["build_id"],
        "buffer_spec": {"in0": "uint8[M,K]", "in1": "full_hpk1_blob",
                        "in2": "empty_0_bytes", "out0": "int32[M,D,N]"},
        "launch_spec": {"grid_rank": d["spec"].grid_rank,
                        "shape_binding": d["spec"].shape_binding},
        "layout_id": qpd.LAYOUT_ID,
        "layout_version": qpd.LAYOUT_VERSION,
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
    }


SCHEMA_ID_FAST_V1 = "gapb.q8_partial_fast_artifact.v1"
ACCEPTED_SLOW_BUILD_ID = "72575b673d1b6eb6888b62ef4152e108"
FAST_SOURCE_ORIGIN = "helion_region_lowering"


def emit_fast_manifest(golden_case: str, m: int, n: int, k: int, *,
                       compiler_commit: str, manifest_commit: str,
                       blob_identity: dict, disasm_counts: dict,
                       sdk: str = "6.5.0.0", toolchain: str = "19.0.07") -> dict:
    """Assemble a ``gapb.q8_partial_fast_artifact.v1`` manifest for one case.

    ``blob_identity`` is Worker-B's canonical HPK1 hash-set (the SAME fields the
    slow manifest carries, verbatim); ``disasm_counts`` is recomputed from a
    fresh SDK-6.5 build's real object (not copied from an old JSON). The build id,
    symbol and hashes come from the region-lowered fast artifact.
    """
    d = build_descriptor(m, n, k, "fast")
    if d["symbol"] != "_hexkl_q8_partial_helion_matmul_u8_i8":
        raise Q8PartialSourceError(f"unexpected fast symbol {d['symbol']!r}")
    dd = k // qpd.K_BLOCK
    return {
        "schema": SCHEMA_ID_FAST_V1,
        "path": "fast",
        "compiler_commit": compiler_commit,
        "manifest_commit": manifest_commit,
        "fast_build_id": d["build_id"],
        "slow_build_id": ACCEPTED_SLOW_BUILD_ID,
        "target_symbol": d["symbol"],
        "source_origin": FAST_SOURCE_ORIGIN,
        "mode": qpd.MODE_Q8_PARTIAL_DEVICE,
        "arch": "v73",
        "layout_id": qpd.LAYOUT_ID,
        "layout_version": qpd.LAYOUT_VERSION,
        "output_order": "[m][d][n]",
        "hashes": d["hashes"],
        "disasm_counts": dict(disasm_counts),
        "M": m, "N": n, "K": k, "D": dd,
        "output_shape": [m, dd, n],
        "golden_case": golden_case,
        "blob": {
            "full_sha256": blob_identity["full_sha256"],
            "body_sha256": blob_identity["body_sha256"],
            "body_offset": blob_identity["body_offset"],
            "body_length": blob_identity["body_length"],
            "scale_meta_sha256": blob_identity["scale_meta_sha256"],
            "sumw_meta_sha256": blob_identity["sumw_meta_sha256"],
        },
        # extra provenance (not required by B's schema; B ignores unknown keys)
        "sdk": sdk, "toolchain": toolchain, "silicon_numerics": "not_tested",
    }


def fresh_fast_disasm_counts() -> tuple[dict, str, str]:
    """Recompute the fast disassembly counts from a fresh SDK-6.5 build.

    Returns (counts, target_symbol, disasm_text). Counts follow B's frozen key
    set; ``scalar_mac`` is any ``+= mpyi``/``mpyacc`` (a scalar K-dot), 0 here.
    """
    import re
    import sys
    import tempfile
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "test"))
    import qualcomm_m5b_judge as judge

    from .device_jit import HelionDeviceJitRunner

    d = build_descriptor(1, 128, 512, "fast")
    runner = HelionDeviceJitRunner(workdir=Path(tempfile.mkdtemp()))
    try:
        import os

        b = runner.build_q8_partial(d["compute_source"], 1, 128, 512, "fast")
        text = judge.entry_disassembly(b.so_path,
                                       Path(os.environ["HEXAGON_SDK_ROOT"]),
                                       d["symbol"])
    finally:
        runner.close()
    # count from the parsed assembly text of each packet line only
    asm = "\n".join(
        mm.group(1) for ln in text.splitlines()
        if (mm := re.match(r"^\s*[0-9a-f]+:\t[0-9a-f ]+\t[0-9a-f]{8}\s*(.*)$",
                           ln))).lower()

    def c(pat):
        return len(re.findall(pat, asm))

    counts = {
        "vrmpy": c(r"\bvrmpy\b"), "vmem": c(r"\bvmemu?\b"),
        "qf32": c(r"\bv?qf32\b") + c(r"\.qf32\b"),
        "sfadd": c(r"\bsfadd\b"), "sfmpy": c(r"\bsfmpy\b"),
        "fma": c(r"\b\w*fma\w*\b"), "call": c(r"\bcallr?\b"),
        "scalar_mac": c(r"\+=\s*mpyi?\b") + c(r"\bmpyi?acc\b"),
    }
    return counts, d["symbol"], text


def run_q8_partial(act: np.ndarray, full_blob: bytes, n: int, *,
                   runner: HelionDeviceJitRunner | None = None,
                   lowering_path: str = "slow") -> tuple[np.ndarray, dict]:
    """Compile the carrier matmul to the partial and run it on the device.

    Returns ``(partial[M, D, N] int32, evidence)``. ``full_blob`` is the COMPLETE
    HPK1 blob for the weight, transported to the device byte-for-byte; ``n`` is
    the logical N (the blob carries K).
    """
    if act.dtype != np.uint8:
        raise ValueError(f"activation must be uint8, got {act.dtype}")
    m, k = act.shape
    compute_source = capture_partial_source(m, k, n, path=lowering_path)
    own = runner is None
    runner = runner or HelionDeviceJitRunner()
    try:
        return runner.run_q8_partial(compute_source, act, full_blob, m, n, k,
                                     lowering_path)
    finally:
        if own:
            runner.close()
