"""Gap-B1.1: run a COMPILER-GENERATED kernel on the DSP.

Everything the quantized path proved on silicon (M4/M5/S1-S3/D1-D4) was a
hand-written M5 C kernel invoked through the quantized API. The Helion compiler
itself has always stopped one step short: it emits C++, and that C++ was
compiled by host ``g++`` and run on x86. This module is the missing step.

What it is NOT: a general backend. It carries ONE kernel per skel, PATH_SLOW
only, and it derives everything it does from a ``LaunchSpec`` read off the
generated source -- never from knowledge of what the kernel computes. The
adapter it generates contains validation, casts, a grid loop and a call. It
contains no arithmetic, and a test asserts that by parsing it.

Three facts from the B1.0 contract audit drive the design:

* the generated function is **C++** (``auto``, ``<cmath>``). It is compiled with
  ``hexagon-clang++`` and LINKED with ``hexagon-clang``: linking with the C++
  driver pulls ``libc++``/``libc++abi`` into NEEDED, which the accepted M5
  artifacts do not have and the device is not known to provide. The generated
  code uses no C++ runtime, so the C driver links it cleanly and the artifact
  ends up with exactly the M5 dependency set (``libgcc.so``);
* the generated function computes **ONE TILE** and takes the program id by
  pointer, so somebody must run the grid loop. It runs in the adapter, on the
  device, so one RPC computes the whole array;
* the numel is **compile-time specialised** into a tail mask -- except when the
  size is an exact multiple of the block, where the mask is elided and one
  object serves every such size. The ``LaunchSpec`` carries that distinction so
  32 and 128 legitimately share an artifact while 31 and 33 legitimately do not.
"""

from __future__ import annotations

import ctypes
import enum
import hashlib
import json
import re
import tempfile
import uuid
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ... import exc
from . import session_pool as sp
from .device import hexagon_cross as hx
from .device import hexagon_runner as hr
from .hexagon_device import DeviceConfig
from .hexagon_device import SessionInvalidatedError

MODE_HELION_JIT_SINGLE_KERNEL_V1 = 256

# Mirrors device/helion_jit_abi.h. Read from the header so the two cannot drift.
_ABI_HEADER = hx.device_dir() / "helion_jit_abi.h"


def _jit_status_codes() -> dict[str, int]:
    codes = {}
    for m in re.finditer(r"#define\s+(HEX_KSTAT_JIT_\w+)\s+(\d+)",
                         _ABI_HEADER.read_text()):
        codes[m.group(1)] = int(m.group(2))
    if not codes:                                        # pragma: no cover
        raise AssertionError(f"no JIT status codes in {_ABI_HEADER}")
    return codes


JIT_STATUS = _jit_status_codes()


class DeviceJitError(exc.BackendUnsupported):
    """The device JIT path could not run. Never downgraded to a host result."""

    def __init__(self, detail: str) -> None:
        super().__init__("qualcomm", f"device JIT: {detail}")


class ShapePolicy(str, enum.Enum):
    """What sizes one built artifact is allowed to serve.

    ``EXACT_NUMEL``      the generated source contains a tail mask, so the numel
                         is baked in and the object serves that size only.
    ``MULTIPLE_OF_BLOCK`` the mask was elided because the size divides the block
                         evenly; the object serves any positive multiple.
    """

    EXACT_NUMEL = "exact_numel"
    MULTIPLE_OF_BLOCK = "multiple_of_block"


@dataclass(frozen=True)
class LaunchSpec:
    """Everything needed to marshal and launch one generated kernel.

    Derived from the generated source, never from knowledge of the kernel.
    """

    source_language: str          # "c++"
    lowering_path: str            # slow | fast_fake | fast
    symbol: str                   # the generated entry point
    tensor_arity: int             # pointer parameters (inputs + output)
    input_count: int
    dtype: str                    # "float32"
    elem_bytes: int
    rank: int
    block_size: int
    grid_rank: int
    shape_policy: ShapePolicy
    exact_numel: int | None
    pid_param: str
    abi_mapping: tuple[tuple[str, str], ...]

    def canonical(self) -> str:
        d = asdict(self)
        d["shape_policy"] = self.shape_policy.value
        d["abi_mapping"] = [list(p) for p in self.abi_mapping]
        return json.dumps(d, sort_keys=True)

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical().encode()).hexdigest()

    def accepts(self, numel: int) -> bool:
        if numel <= 0:
            return False
        if self.shape_policy is ShapePolicy.EXACT_NUMEL:
            return numel == self.exact_numel
        return numel % self.block_size == 0

    def grid(self, numel: int) -> int:
        return (numel + self.block_size - 1) // self.block_size


_SIGNATURE = re.compile(r'extern "C" void (\w+)\(([^)]*)\)')
_BLOCK = re.compile(r"const int _BLOCK_SIZE_(\d+) = (\d+);")
_MASK = re.compile(r"indices_(\d+) < (\d+)")

_DTYPE_OF_C = {"float": ("float32", 4)}


def launch_spec_from_source(c_source: str,
                            lowering_path: str = "slow") -> LaunchSpec:
    """Read the contract off the generated source, plus the path that made it.

    Whether the object is size-specialised is a property of the SOURCE (does it
    carry a tail mask), not of the call that happened to produce it -- which is
    what lets 32 and 128 share one artifact honestly.

    ``lowering_path`` is NOT in the source and cannot be: for a 1-D elementwise
    kernel the slow and fast_fake emitters produce byte-identical text. It is
    carried here so the two are different builds with different evidence, and so
    a result can never be labelled with a path it did not run.
    """
    sig = _SIGNATURE.search(c_source)
    if sig is None:
        raise DeviceJitError(
            "no extern \"C\" entry point in the generated source")
    symbol, raw = sig.group(1), sig.group(2)
    params = [p.strip() for p in raw.split(",") if p.strip()]

    tensors: list[str] = []
    pid_param = None
    dtype = elem_bytes = None
    for p in params:
        m = re.match(r"^(const\s+)?(\w+)\s*\*\s*(\w+)$", p)
        if m is None:
            raise DeviceJitError(f"unmarshalable parameter {p!r}")
        is_const, ctype, name = bool(m.group(1)), m.group(2), m.group(3)
        if ctype == "int" and is_const:
            if pid_param is not None:
                raise DeviceJitError("more than one program-id parameter")
            pid_param = name
            continue
        if ctype not in _DTYPE_OF_C:
            raise DeviceJitError(f"unsupported element type {ctype!r}")
        dt, eb = _DTYPE_OF_C[ctype]
        if dtype is not None and dt != dtype:
            raise DeviceJitError("mixed tensor dtypes are not supported in B1")
        dtype, elem_bytes = dt, eb
        tensors.append(name)

    if pid_param is None:
        raise DeviceJitError("no program-id parameter in the generated symbol")
    if len(tensors) != 3:
        raise DeviceJitError(
            f"B1 supports exactly two inputs and one output; got {tensors}")

    blocks = _BLOCK.findall(c_source)
    if len(blocks) != 1:
        raise DeviceJitError(
            f"expected exactly one block size in the source, got {blocks}")
    block_size = int(blocks[0][1])

    masks = {int(m[1]) for m in _MASK.findall(c_source)}
    if len(masks) > 1:
        raise DeviceJitError(f"more than one tail mask constant: {masks}")
    if masks:
        policy, exact = ShapePolicy.EXACT_NUMEL, masks.pop()
    else:
        policy, exact = ShapePolicy.MULTIPLE_OF_BLOCK, None

    return LaunchSpec(
        source_language="c++",
        lowering_path=lowering_path,
        symbol=symbol,
        tensor_arity=len(tensors),
        input_count=len(tensors) - 1,
        dtype=dtype,
        elem_bytes=elem_bytes,
        rank=1,
        block_size=block_size,
        grid_rank=1,
        shape_policy=policy,
        exact_numel=exact,
        pid_param=pid_param,
        abi_mapping=(("in0", tensors[0]), ("in1", tensors[1]),
                     ("in2", "<must be empty>"), ("out0", tensors[2])),
    )


def adapter_cpp(spec: LaunchSpec) -> str:
    """The generic adapter. Validation, casts, grid loop, call. No arithmetic.

    Every value in it comes from the LaunchSpec; nothing is specific to what the
    kernel computes, and nothing branches on the kernel's name.
    """
    if spec.shape_policy is ShapePolicy.EXACT_NUMEL:
        shape_check = (f"    if (M != {spec.exact_numel}) "
                       f"return HEX_KSTAT_JIT_SHAPE_POLICY;")
        shape_note = (f"this object was specialised for numel "
                      f"{spec.exact_numel} and serves no other size")
    else:
        shape_check = (f"    if ((M % {spec.block_size}) != 0) "
                       f"return HEX_KSTAT_JIT_SHAPE_POLICY;")
        shape_note = (f"the tail mask was elided, so any positive multiple of "
                      f"{spec.block_size} is served by this object")
    in0, in1, _in2, out0 = (name for _abi, name in spec.abi_mapping)
    return f"""/* GENERATED adapter for {spec.symbol} -- marshalling only.
 *
 * {shape_note}.
 *
 * The grid loop below is LAUNCH semantics, not computation: the generated
 * kernel computes one tile per call and takes the program id by pointer, so one
 * RPC covers the whole array by iterating here rather than on the host.
 */
#include "helion_jit_abi.h"

extern "C" void {spec.symbol}(float* {in0}, float* {in1}, float* {out0},
                              const int* {spec.pid_param});

extern "C" int helion_kernel_entry(int mode, int M, int N, int K, float eps,
    const unsigned char* in0, int in0Len, const unsigned char* in1, int in1Len,
    const unsigned char* in2, int in2Len, unsigned char* out0, int out0Len) {{
    (void)eps; (void)N; (void)K;
    if (mode != {MODE_HELION_JIT_SINGLE_KERNEL_V1}) return HEX_ERR_BAD_MODE;
    if (M <= 0) return HEX_KSTAT_JIT_BAD_M;
{shape_check}
    if (in0Len != M * {spec.elem_bytes}) return HEX_KSTAT_JIT_IN0_LEN;
    if (in1Len != M * {spec.elem_bytes}) return HEX_KSTAT_JIT_IN1_LEN;
    if (in2Len != 0) return HEX_KSTAT_JIT_IN2_NOT_EMPTY;
    if (out0Len != M * {spec.elem_bytes}) return HEX_KSTAT_JIT_OUT_LEN;
    if (!in0 || !in1 || !out0) return HEX_KSTAT_JIT_NULL_BUF;
    {{
        const int block = {spec.block_size};
        const int grid0 = (M + block - 1) / block;
        for (int p = 0; p < grid0; ++p) {{
            int pid[1];
            pid[0] = p;
            {spec.symbol}((float*)(void*)in0, (float*)(void*)in1,
                          (float*)(void*)out0, pid);
        }}
    }}
    return HEX_OK;
}}
"""


@dataclass(frozen=True)
class JitBuildKey:
    """What must change for a built artifact to become unusable.

    Deliberately NOT the raw shape: two sizes whose LaunchSpec and generated
    source agree are the same build, which is exactly the 32/128 case.
    """

    abi_version: int
    mode: int
    arch: str
    source_sha256: str
    adapter_sha256: str
    launch_spec_sha256: str
    toolchain_sha256: str
    deps_sha256: str

    @property
    def cache_id(self) -> str:
        return hashlib.sha256(
            "|".join(str(getattr(self, f)) for f in (
                "abi_version", "mode", "arch", "source_sha256",
                "adapter_sha256", "launch_spec_sha256", "toolchain_sha256",
                "deps_sha256")).encode()).hexdigest()[:32]


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


# The legacy mode-512 fused / mode-256 partial translation units compile against
# the BASE region of ``helion_hexagon_abi.h`` only (version / in-out counts /
# HEX_ERR_* codes) -- everything below the resident marker is the F-A2.2+
# resident FD+offset entrypoint and the F-A3 resident-kernel modes / resident
# evidence, which no legacy TU references. Folding the whole header into the
# build-cache deps hash drifted the mode-512 runtime cid / session-pool key on
# every additive resident-side edit (B's Gate 2
# ``legacy_mode512_runtime_identity_drift``).
#
# Route (b), the Tech-Lead-approved remedy, is a LEGACY ABI COMPATIBILITY
# PROJECTION rather than a rebaseline: the legacy dependency digest for
# ``abi.h`` is taken over ``current_base_region + frozen_cf57_resident_suffix``
# (see ``legacy_identity``). Because the base region is byte-identical at the
# pre-F-A3 baseline ``cf57b575`` and today, this reconstructs the pre-F-A3
# header byte-for-byte, so the FULL legacy ``deps_sha`` / ``cid`` / ``_builds``
# key / session-pool key equal their pre-F-A3 values exactly. A future edit to
# the base region still moves the identity (a real ABI break is still caught);
# an edit to the current resident region does not. Every other header is hashed
# whole. The cross_compile_skel ``dependencies=`` list still declares the whole
# header for build/include correctness, and the resident skel fingerprint in
# hexagon_cross still folds the whole abi.h so resident-Q8 keeps an independent
# identity that includes the new evidence content.
from . import legacy_identity as _li


def _legacy_dep_digest(path: Path) -> str:
    """SHA over a legacy build's real dependency on ``path``. For the shared ABI
    header the digest is the compatibility projection
    ``sha256(current_base_region + frozen_cf57_resident_suffix)`` -- which
    reconstructs the pre-F-A3 header exactly -- so a resident-side edit cannot
    drift the legacy identity while a base-region edit still does. Every other
    header is hashed whole."""
    data = path.read_bytes()
    if path.name == "helion_hexagon_abi.h":
        # Structural guard: the marker must appear exactly once. A missing or
        # duplicated marker means a mislayered header, and the legacy identity
        # must not be computed from it (fails loud in split_current_abi).
        base, resident = _li.split_current_abi(data)
        # Structural guard: every identifier defined in the CURRENT resident
        # region must be resident-only namespaced. A legacy identifier here is a
        # real legacy dependency living in the frozen (excluded) region; hashing
        # only the base would silently drop it, so refuse and demand it move.
        for name in _RESIDENT_DEFINE_RE.findall(resident):
            if not name.decode().startswith(_li.RESIDENT_ONLY_PREFIXES):
                raise _li.LegacyIdentityMaterialError(
                    f"legacy identifier {name.decode()!r} defined in the "
                    "resident region of helion_hexagon_abi.h; a legacy "
                    "fused/partial dependency must live in the base region "
                    "(before the resident marker), not the frozen suffix")
        data = base + _li.frozen_cf57_resident_suffix()
    return hashlib.sha256(data).hexdigest()


# Matches the identifier of a ``#define`` (object- or function-like macro).
_RESIDENT_DEFINE_RE = re.compile(rb"^\s*#\s*define\s+(\w+)", re.MULTILINE)


def _legacy_deps_sha(deps: "list[Path]") -> str:
    """The legacy fused/partial build-cache deps hash, projected so a
    resident-side abi.h edit cannot drift it (see ``_legacy_dep_digest``)."""
    return _sha_text("|".join(
        f"{p.name}:{_legacy_dep_digest(p)}" for p in deps))


_Q8_SYMBOL_RE = re.compile(r"\bint\s+(_hexkl_q8_partial_\w+)\s*\(")


def _q8_symbol(compute_source: str) -> str:
    """The compute entry symbol emitted by the matmul-region lowering."""
    m = _Q8_SYMBOL_RE.search(compute_source)
    if m is None:
        raise DeviceJitError(
            "q8 partial compute source has no _hexkl_q8_partial_* entry; it did "
            "not come from the matmul-region lowering")
    return m.group(1)


_Q4_SYMBOL_RE = re.compile(r"\bint\s+(_hexkl_q4_partial_\w+)\s*\(")


def _q4_symbol(compute_source: str) -> str:
    """The compute entry symbol emitted by the int4 matmul-region lowering."""
    m = _Q4_SYMBOL_RE.search(compute_source)
    if m is None:
        raise DeviceJitError(
            "q4 partial compute source has no _hexkl_q4_partial_* entry; it did "
            "not come from the matmul-region lowering")
    return m.group(1)


_Q8_EPI_SYMBOL_RE = re.compile(r"\bvoid\s+(_hexkl_q8_epilogue_\w+)\s*\(")


def _q8_epilogue_symbol(compute_source: str) -> str:
    """The compute entry symbol emitted by the epilogue reduction lowering."""
    m = _Q8_EPI_SYMBOL_RE.search(compute_source)
    if m is None:
        raise DeviceJitError(
            "q8 epilogue compute source has no _hexkl_q8_epilogue_* entry; it did "
            "not come from the reduction lowering")
    return m.group(1)


def build_key(c_source: str, adapter: str, spec: LaunchSpec,
              tc: hx.CrossToolchain, arch: str) -> JitBuildKey:
    from .device import abi

    dev = hx.device_dir()
    deps = [dev / "helion_jit_abi.h", dev / "helion_hexagon_abi.h"]
    deps_sha = _sha_text("|".join(
        f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}" for p in deps))
    tool_sha = _sha_text("|".join([
        str(tc.clang), tc.version, tc.dsp_arch, spec.source_language,
        str(hx.CODEGEN_FLAGS)]))
    return JitBuildKey(
        abi_version=abi.ABI_VERSION,
        mode=MODE_HELION_JIT_SINGLE_KERNEL_V1,
        arch=arch,
        source_sha256=_sha_text(c_source),
        adapter_sha256=_sha_text(adapter),
        launch_spec_sha256=spec.sha256(),
        toolchain_sha256=tool_sha,
        deps_sha256=deps_sha,
    )


@dataclass
class _JitBuild:
    so_path: Path
    build_id: str
    cache_id: str
    spec: LaunchSpec
    source_sha256: str
    adapter_sha256: str
    fingerprint: dict
    compile_s: float


class HelionDeviceJitRunner:
    """Builds and runs ONE compiler-generated kernel per artifact.

    There is no fallback to the host anywhere in here. If the device path cannot
    run, the caller gets an exception: quietly returning host numbers under
    ``execution="device"`` would make every measurement meaningless, which is
    the same rule the quantized device runner has always followed.
    """

    def __init__(self, cfg: DeviceConfig | None = None, *,
                 workdir: Path | None = None,
                 session_capacity: int = sp.DEFAULT_SESSION_CAPACITY) -> None:
        self.cfg = cfg or DeviceConfig.from_env()
        self.root = Path(workdir or tempfile.mkdtemp(prefix="helion_jit_"))
        self.io = self.root / "io"
        self.io.mkdir(parents=True, exist_ok=True)
        # The build cache is unbounded and cheap (it holds .so paths, not live
        # device state) and is DELIBERATELY separate from the session pool: a
        # session evicted for capacity must not force a recompile.
        self._builds: dict[str, _JitBuild] = {}
        # The one bounded, LRU session pool shared by every shape-specialized
        # kernel. Capacity is explicit, not inferred from any driver.
        self.pool = sp.SessionPool(session_capacity)
        self._runner_bin: Path | None = None
        self.stats = {"builds": 0, "build_cache_hits": 0, "sessions_opened": 0,
                      "session_reuses": 0, "invocations": 0}
        self.last = {"build": None, "session": None}
        # the evidence of the most recent run, so a caller does not have to
        # reach into the generated launcher's globals to find out what happened
        self.last_evidence: dict | None = None
        self.last_source: str | None = None

    def _runner(self) -> Path:
        if self._runner_bin is None:
            self._runner_bin = hr.build_runner(self.root / "runner").path
        return self._runner_bin

    def source_of(self, cache_id: str) -> str:
        """The generated C++ behind a build, read back from its workdir."""
        b = self._builds[cache_id]
        return (b.so_path.parent / "helion_generated_kernel.cpp").read_text()

    def build_of(self, cache_id: str) -> _JitBuild:
        return self._builds[cache_id]

    def build_for(self, c_source: str,
                  lowering_path: str = "slow") -> _JitBuild:
        """Cross-compile the generated C++ + a generated adapter."""
        import time

        tc = hx.CrossToolchain.from_env()
        spec = launch_spec_from_source(c_source, lowering_path)
        adapter = adapter_cpp(spec)
        key = build_key(c_source, adapter, spec, tc, tc.dsp_arch)
        cid = key.cache_id
        hit = self._builds.get(cid)
        if hit is not None:
            self.stats["build_cache_hits"] += 1
            self.last["build"] = "hit"
            return hit
        self.last["build"] = "miss"
        t0 = time.time()
        res = hx.cross_compile_skel(
            "", adapter, self.root / f"build_{cid[:12]}",
            toolchain=tc,
            dependencies=[hx.device_dir() / "helion_jit_abi.h"],
            cpp_sources_text={"helion_generated_kernel.cpp": c_source,
                              "helion_generated_adapter.cpp": adapter},
            omit_kernel_c=True, omit_adapter_c=True)
        b = _JitBuild(so_path=res.so_path, build_id=res.build_id, cache_id=cid,
                      spec=spec, source_sha256=key.source_sha256,
                      adapter_sha256=key.adapter_sha256,
                      fingerprint=dict(res.fingerprint),
                      compile_s=time.time() - t0)
        self._builds[cid] = b
        self.stats["builds"] += 1
        return b

    def _pool_key(self, b: _JitBuild) -> str:
        from .device import abi

        return sp.pool_key(self.cfg.device, self.cfg.remote_dir,
                           abi.ABI_VERSION, b.build_id, b.spec.lowering_path,
                           str(b.fingerprint.get("dsp_arch", "hexagon")))

    def _open_session(self, b: _JitBuild) -> hr.ResidentSession:
        """Open one resident session for a build. Slow (adb push + spawn); the
        pool calls this OUTSIDE its lock."""
        s = hr.ResidentSession(self.cfg, b.so_path, self._runner(), b.build_id)
        s.open()
        return s

    def run(self, c_source: str, x: torch.Tensor, y: torch.Tensor,
            lowering_path: str = "slow") -> tuple[torch.Tensor, dict]:
        """One RPC: whole array, grid looped on the device."""
        b = self.build_for(c_source, lowering_path)
        spec = b.spec
        for name, t in (("x", x), ("y", y)):
            if t.dtype != torch.float32:
                raise DeviceJitError(f"{name} must be float32, got {t.dtype}")
            if not t.is_contiguous():
                raise DeviceJitError(f"{name} must be contiguous")
        if x.numel() != y.numel():
            raise DeviceJitError("x and y must have the same number of elements")
        numel = int(x.numel())
        if not spec.accepts(numel):
            raise DeviceJitError(
                f"this build serves {spec.shape_policy.value}"
                f"{'' if spec.exact_numel is None else f' {spec.exact_numel}'}"
                f"; numel {numel} is not accepted")

        # Lease a session from the bounded pool. The lease protects THIS session
        # from eviction for the duration of the invoke; the invoke itself runs
        # with no pool lock held, so other kernels can acquire concurrently.
        acq = self.pool.acquire(self._pool_key(b), b.build_id,
                                lambda: self._open_session(b))
        sess = acq.session
        if acq.hit:
            self.stats["session_reuses"] += 1
            self.last["session"] = "hit"
        else:
            self.stats["sessions_opened"] += 1
            self.last["session"] = "miss"

        rid = "jit" + uuid.uuid4().hex[:10]
        lo = self.io / f"{rid}.bin"
        xb = x.detach().cpu().numpy().astype(np.float32).tobytes()
        yb = y.detach().cpu().numpy().astype(np.float32).tobytes()
        out_bytes = numel * spec.elem_bytes
        try:
            r = sess.invoke(rid, [(xb, len(xb)), (yb, len(yb)), (None, 0)],
                            out_bytes, lo,
                            mode=MODE_HELION_JIT_SINGLE_KERNEL_V1,
                            M=numel, N=0, K=0)
        except SessionInvalidatedError:
            # a session that died mid-invoke leaves the pool AT ONCE; this call
            # still fails loud (no transparent retry), and the next independent
            # call rebuilds a session while the build stays cached.
            self.pool.invalidate(acq.entry)
            self.pool.release(acq.entry)
            raise
        except BaseException:
            self.pool.release(acq.entry)
            raise
        self.pool.release(acq.entry)

        self.stats["invocations"] += 1
        if r.rpc_rc != 0:
            raise DeviceJitError(
                f"kernel returned status {r.rpc_rc} "
                f"(build {b.build_id}, numel {numel})")
        out = torch.from_numpy(
            np.frombuffer(lo.read_bytes(), dtype=np.float32).reshape(
                x.shape).copy())
        lo.unlink(missing_ok=True)
        evidence = {
            "source_origin": "helion_codegen",
            "execution": "device",
            # the path this ARTIFACT was built for, carried from the spec so it
            # cannot disagree with what was compiled
            "path": spec.lowering_path,
            "mode": MODE_HELION_JIT_SINGLE_KERNEL_V1,
            "executed_mode": int(r.status.get("mode",
                                              MODE_HELION_JIT_SINGLE_KERNEL_V1)),
            "symbol": spec.symbol,
            "generated_source_sha256": b.source_sha256,
            "adapter_sha256": b.adapter_sha256,
            "launch_spec_sha256": spec.sha256(),
            "launch_spec": json.loads(spec.canonical()),
            "build_id": b.build_id,
            "build_cache_id": b.cache_id,
            "build_cache": self.last["build"],
            "build_cache_hit": self.last["build"] == "hit",
            "session_cache": self.last["session"],
            "session_cache_hit": acq.hit,
            "session_cache_miss": not acq.hit,
            "session_evicted_build_id": acq.evicted_build_id,
            "session_pool_id": self.pool.pool_id,
            "session_capacity": self.pool.capacity,
            "live_sessions": acq.live_sessions,
            "active_sessions": acq.active_sessions,
            "session_id": sess.session_id,
            "request_id": r.status.get("request_id"),
            "rpc_count": 1,
            "rpc_rc": r.rpc_rc,
            "grid": spec.grid(numel),
            "numel": numel,
            "invoke_us": hr.invoke_us(r.status),
            "canary_ok": hr.canary_ok(r.status),
            "fd_count": r.status.get("fd_count"),
            "rpcmem_alloc": r.status.get("rpcmem_alloc"),
            "rpcmem_free": r.status.get("rpcmem_free"),
        }
        self.last_evidence = evidence
        self.last_source = c_source
        return out, evidence

    # -- int8 integer partial (mode 256, structured Q8Partial ABI) ----------
    def _q8_partial_build_key(self, kernel_src: str, adapter_src: str,
                              spec, tc) -> JitBuildKey:
        from . import q8_partial_device as qpd
        from .device import abi

        dev = hx.device_dir()
        deps = [dev / "helion_hexagon_abi.h", dev / "helion_pack_format.h",
                dev / "helion_q8_partial.h"]
        deps_sha = _legacy_deps_sha(deps)
        # Path-INDEPENDENT toolchain identity (version + arch + flags, not the
        # absolute compiler path): the build id must reproduce across a fresh
        # build even if the SDK lives at a different path, per the A->B contract.
        tool_sha = _sha_text("|".join([
            tc.version, tc.dsp_arch, spec.source_language,
            str(hx.CODEGEN_FLAGS)]))
        return JitBuildKey(
            abi_version=abi.ABI_VERSION,
            mode=qpd.MODE_Q8_PARTIAL_DEVICE, arch=tc.dsp_arch,
            source_sha256=_sha_text(kernel_src),
            adapter_sha256=_sha_text(adapter_src),
            launch_spec_sha256=spec.build_sha256(),
            toolchain_sha256=tool_sha, deps_sha256=deps_sha)

    def build_q8_partial(self, compute_source: str, m: int, n: int, k: int,
                         lowering_path: str = "slow") -> _JitBuild:
        """Cross-compile the region-lowered partial compute kernel + the
        mode-256 hpk_check adapter into a DSP6 artifact.

        The build key is a pure function of source + adapter + spec + layout +
        path + arch + toolchain + flags + deps, so two fresh builds of the same
        inputs share a build id. The runtime shape (M/N/K) is NOT in the key --
        the compute source does not bake it -- so all accepted shapes share one
        artifact.
        """
        import time

        from . import q8_partial_device as qpd

        tc = hx.CrossToolchain.from_env()
        spec = qpd.q8_partial_spec(_q8_symbol(compute_source), m, n, k,
                                   lowering_path)
        kernel_src = qpd.kernel_cpp(compute_source)
        adapter_src = qpd.adapter_cpp(spec)
        key = self._q8_partial_build_key(kernel_src, adapter_src, spec, tc)
        cid = key.cache_id
        hit = self._builds.get(cid)
        if hit is not None:
            self.stats["build_cache_hits"] += 1
            self.last["build"] = "hit"
            return hit
        self.last["build"] = "miss"
        dev = hx.device_dir()
        t0 = time.time()
        res = hx.cross_compile_skel(
            "", adapter_src, self.root / f"q8p_{cid[:12]}", toolchain=tc,
            dependencies=[dev / "helion_hexagon_abi.h",
                          dev / "helion_pack_format.h",
                          dev / "helion_q8_partial.h"],
            cpp_sources_text={"helion_q8_partial_kernel.cpp": kernel_src,
                              "helion_q8_partial_adapter.cpp": adapter_src},
            omit_kernel_c=True, omit_adapter_c=True)
        b = _JitBuild(so_path=res.so_path, build_id=cid, cache_id=cid,
                      spec=spec, source_sha256=key.source_sha256,
                      adapter_sha256=key.adapter_sha256,
                      fingerprint=dict(res.fingerprint),
                      compile_s=time.time() - t0)
        # provenance the manifest needs, alongside the frozen _JitBuild fields
        b.fingerprint["generated_source_sha256"] = _sha_text(compute_source)
        b.fingerprint["kernel_cpp_sha256"] = key.source_sha256
        b.fingerprint["artifact_build_id"] = res.build_id
        self._builds[cid] = b
        self.stats["builds"] += 1
        return b

    def run_q8_partial(self, compute_source: str, act: "np.ndarray",
                       blob: bytes, m: int, n: int, k: int,
                       lowering_path: str = "slow") -> tuple["np.ndarray", dict]:
        """One RPC: the whole int8 partial, full HPK1 blob in, int32[M,D,N] out.

        ``blob`` is the FULL HELION_Q8X4X2_KBLOCK_V1 blob (header + body + scale +
        sumw), exactly the bytes sent to the device -- not a packed body wrapped
        implicitly. The evidence separates ``input_blob_sha256`` (those bytes)
        from ``packed_body_sha256`` (the body sliced out at packed_off).
        """
        from . import q8_partial_device as qpd

        if act.dtype != np.uint8:
            raise DeviceJitError(f"activation must be uint8, got {act.dtype}")
        act = np.ascontiguousarray(act)
        if act.shape != (m, k):
            raise DeviceJitError(f"activation shape {act.shape} != (M,K)=({m},{k})")
        d = k // qpd.K_BLOCK
        b = self.build_q8_partial(compute_source, m, n, k, lowering_path)
        spec = b.spec

        acq = self.pool.acquire(self._pool_key(b), b.build_id,
                                lambda: self._open_session(b))
        sess = acq.session
        if acq.hit:
            self.stats["session_reuses"] += 1
            self.last["session"] = "hit"
        else:
            self.stats["sessions_opened"] += 1
            self.last["session"] = "miss"

        rid = "q8p" + uuid.uuid4().hex[:10]
        lo = self.io / f"{rid}.bin"
        act_b = act.tobytes()
        out_bytes = m * d * n * 4
        try:
            r = sess.invoke(rid, [(act_b, len(act_b)), (blob, len(blob)),
                                  (None, 0)], out_bytes, lo,
                            mode=qpd.MODE_Q8_PARTIAL_DEVICE, M=m, N=n, K=k)
        except SessionInvalidatedError:
            self.pool.invalidate(acq.entry)
            self.pool.release(acq.entry)
            raise
        except BaseException:
            self.pool.release(acq.entry)
            raise
        self.pool.release(acq.entry)

        self.stats["invocations"] += 1
        if r.rpc_rc != 0:
            raise DeviceJitError(
                f"q8 partial kernel returned status {r.rpc_rc} "
                f"(build {b.build_id}, M={m} N={n} K={k})")
        out = np.frombuffer(lo.read_bytes(), dtype=np.int32).reshape(m, d, n).copy()
        lo.unlink(missing_ok=True)

        po, pb = qpd.body_offset_length(k, n)
        evidence = {
            "source_origin": "helion_codegen",
            "execution": "device",
            "path": spec.lowering_path,
            "requested_path": lowering_path,
            "compiled_path": spec.lowering_path,
            "executed_path": spec.lowering_path,
            "mode": qpd.MODE_Q8_PARTIAL_DEVICE,
            "executed_mode": int(r.status.get("mode",
                                              qpd.MODE_Q8_PARTIAL_DEVICE)),
            "symbol": spec.symbol,
            "layout_id": spec.layout_id,
            "layout_version": spec.layout_version,
            "M": m, "N": n, "K": k, "D": d,
            "output_shape": [m, d, n],
            "output_order": "[m][d][n]",
            "generated_source_sha256": b.fingerprint["generated_source_sha256"],
            "kernel_cpp_sha256": b.fingerprint["kernel_cpp_sha256"],
            "adapter_sha256": b.adapter_sha256,
            "launch_spec_sha256": spec.build_sha256(),
            "build_id": b.build_id,
            "build_cache_id": b.cache_id,
            "artifact_build_id": b.fingerprint["artifact_build_id"],
            "build_cache": self.last["build"],
            "build_cache_hit": self.last["build"] == "hit",
            "session_cache": self.last["session"],
            "session_cache_hit": acq.hit,
            "session_pool": "b2.3-bounded",
            "session_pool_id": self.pool.pool_id,
            "session_id": sess.session_id,
            "request_id": r.status.get("request_id"),
            "rpc": 1,
            "rpc_count": 1,
            "rpc_rc": r.rpc_rc,
            "input_act_sha256": hashlib.sha256(act_b).hexdigest(),
            "input_blob_sha256": hashlib.sha256(blob).hexdigest(),
            "packed_body_sha256": hashlib.sha256(
                blob[po:po + pb]).hexdigest(),
            "packed_body_off": po,
            "packed_body_len": pb,
            "invoke_us": hr.invoke_us(r.status),
            "canary_ok": hr.canary_ok(r.status),
            "fd_count": r.status.get("fd_count"),
        }
        self.last_evidence = evidence
        return out, evidence

    # -- Phase E: Q8 fused projection (mode 512, 1-RPC) ---------------------
    def _q8_fused_build_key(self, kernel_src: str, adapter_src: str,
                            spec, tc) -> JitBuildKey:
        from . import q8_fused_projection_device as qfd
        from .device import abi

        dev = hx.device_dir()
        deps = [dev / "helion_hexagon_abi.h", dev / "helion_pack_format.h",
                dev / "helion_q8_partial.h", dev / "helion_f32_epilogue.h"]
        deps_sha = _legacy_deps_sha(deps)
        tool_sha = _sha_text("|".join([
            tc.version, tc.dsp_arch, spec.source_language,
            str(hx.CODEGEN_FLAGS)]))
        return JitBuildKey(
            abi_version=abi.ABI_VERSION,
            mode=qfd.MODE_Q8_FUSED_PROJECTION_SLOW, arch=tc.dsp_arch,
            source_sha256=_sha_text(kernel_src),
            adapter_sha256=_sha_text(adapter_src),
            launch_spec_sha256=spec.build_sha256(),
            toolchain_sha256=tool_sha, deps_sha256=deps_sha)

    def build_q8_fused_projection(self, compute_source: str, m: int, n: int,
                                  k: int, lowering_path: str = "slow"
                                  ) -> _JitBuild:
        """Cross-compile the Phase E fused projection kernel (corrected partial +
        scalar epilogue in ONE kernel, NO [M,D,N] intermediate). Mode 512, new
        artifact independent from Phase D partial/epilogue build IDs."""
        import time

        from . import q8_fused_projection_device as qfd
        from . import q8_fused_projection_emit as qfe

        tc = hx.CrossToolchain.from_env()
        symbol = "_hexkl_q8_fused_projection_slow"
        # compute_source is the already-emitted C++ code
        spec = qfd.q8_fused_projection_spec(symbol, m, n, k, lowering_path)
        kernel_src = qfd.kernel_cpp(compute_source)
        adapter_src = qfd.adapter_cpp(spec)
        key = self._q8_fused_build_key(kernel_src, adapter_src, spec, tc)
        cid = key.cache_id
        hit = self._builds.get(cid)
        if hit is not None:
            self.stats["build_cache_hits"] += 1
            self.last["build"] = "hit"
            return hit
        self.last["build"] = "miss"
        dev = hx.device_dir()
        t0 = time.time()
        res = hx.cross_compile_skel(
            "", adapter_src, self.root / f"q8f_{cid[:12]}", toolchain=tc,
            dependencies=[dev / "helion_hexagon_abi.h",
                          dev / "helion_pack_format.h",
                          dev / "helion_q8_partial.h",
                          dev / "helion_f32_epilogue.h"],
            cpp_sources_text={"helion_q8_fused_kernel.cpp": kernel_src,
                              "helion_q8_fused_adapter.cpp": adapter_src},
            omit_kernel_c=True, omit_adapter_c=True)
        b = _JitBuild(so_path=res.so_path, build_id=cid, cache_id=cid,
                      spec=spec, source_sha256=key.source_sha256,
                      adapter_sha256=key.adapter_sha256,
                      fingerprint=dict(res.fingerprint),
                      compile_s=time.time() - t0)
        b.fingerprint["generated_source_sha256"] = _sha_text(compute_source)
        b.fingerprint["kernel_cpp_sha256"] = key.source_sha256
        b.fingerprint["artifact_build_id"] = res.build_id
        self._builds[cid] = b
        self.stats["builds"] += 1
        return b

    def run_q8_fused_projection(self, compute_source: str, act: "np.ndarray",
                                blob: bytes, azp: "np.ndarray",
                                wscale: "np.ndarray", ascale: "np.ndarray",
                                m: int, n: int, k: int,
                                lowering_path: str = "slow"
                                ) -> tuple["np.ndarray", dict]:
        """Phase E fused projection: corrected partial + scalar epilogue in ONE
        RPC, WITHOUT materializing [M,D,N]. Mode 512, packed in2 = zp[M] int32 +
        ascale[M] fp32, out = float32[M,N] PRE-BIAS.

        Strict 1-RPC, B2.3 bounded pool, NO host fallback, NO transparent retry.
        Evidence contains execution="device", build_id, symbol, rpc_count=1,
        input/output hashes, pool state, canary.
        """
        from . import q8_fused_projection_device as qfd

        if act.dtype != np.uint8:
            raise DeviceJitError(f"activation must be uint8, got {act.dtype}")
        act = np.ascontiguousarray(act)
        if act.shape != (m, k):
            raise DeviceJitError(f"activation shape {act.shape} != (M,K)=({m},{k})")
        azp = np.ascontiguousarray(azp, dtype=np.int32)
        wscale = np.ascontiguousarray(wscale, dtype=np.float32)
        ascale = np.ascontiguousarray(ascale, dtype=np.float32)
        if azp.shape != (m,):
            raise DeviceJitError(f"azp shape {azp.shape} != (M,)=({m},)")
        if ascale.shape != (m,):
            raise DeviceJitError(f"ascale shape {ascale.shape} != (M,)=({m},)")
        d = k // qfd.K_BLOCK
        if wscale.shape != (d, n):
            raise DeviceJitError(f"wscale shape {wscale.shape} != (D,N)=({d},{n})")

        b = self.build_q8_fused_projection(compute_source, m, n, k, lowering_path)
        spec = b.spec

        acq = self.pool.acquire(self._pool_key(b), b.build_id,
                                lambda: self._open_session(b))
        sess = acq.session
        if acq.hit:
            self.stats["session_reuses"] += 1
            self.last["session"] = "hit"
        else:
            self.stats["sessions_opened"] += 1
            self.last["session"] = "miss"

        rid = "q8f" + uuid.uuid4().hex[:10]
        lo = self.io / f"{rid}.bin"
        act_b = act.tobytes()
        # packed in2: bytes [0, 4M) = zp[M] int32, bytes [4M, 8M) = ascale[M] fp32
        azp_bytes = azp.tobytes()
        ascale_bytes = ascale.tobytes()
        in2_packed = azp_bytes + ascale_bytes
        if len(in2_packed) != m * 8:
            raise DeviceJitError(
                f"in2 packed length {len(in2_packed)} != M*8={m*8}")
        out_bytes = m * n * 4
        try:
            r = sess.invoke(rid, [(act_b, len(act_b)), (blob, len(blob)),
                                  (in2_packed, len(in2_packed))],
                            out_bytes, lo,
                            mode=qfd.MODE_Q8_FUSED_PROJECTION_SLOW,
                            M=m, N=n, K=k)
        except SessionInvalidatedError:
            self.pool.invalidate(acq.entry)
            self.pool.release(acq.entry)
            raise
        except BaseException:
            self.pool.release(acq.entry)
            raise
        self.pool.release(acq.entry)

        self.stats["invocations"] += 1
        if r.rpc_rc != 0:
            raise DeviceJitError(
                f"q8 fused projection kernel returned status {r.rpc_rc} "
                f"(build {b.build_id}, M={m} N={n} K={k})")
        out = np.frombuffer(lo.read_bytes(), dtype=np.float32).reshape(m, n).copy()
        lo.unlink(missing_ok=True)

        po, pb = qfd.body_offset_length(k, n)
        evidence = {
            "source_origin": "helion_codegen",
            "execution": "device",
            "path": spec.lowering_path,
            "requested_path": lowering_path,
            "compiled_path": spec.lowering_path,
            "executed_path": spec.lowering_path,
            "mode": qfd.MODE_Q8_FUSED_PROJECTION_SLOW,
            "executed_mode": int(r.status.get("mode",
                                              qfd.MODE_Q8_FUSED_PROJECTION_SLOW)),
            "symbol": spec.symbol,
            "layout_id": spec.layout_id,
            "layout_version": spec.layout_version,
            "M": m, "N": n, "K": k, "D": d,
            "output_shape": [m, n],
            "output_order": "[m][n]",
            "output_gate": "float32_pre_bias",
            "correction": qfd.CORRECTION,
            "correction_owner": "fused_kernel",
            "arithmetic_order": qfd.ARITHMETIC_ORDER,
            "bias_location": "host_post_rpc",
            "generated_source_sha256": b.fingerprint["generated_source_sha256"],
            "kernel_cpp_sha256": b.fingerprint["kernel_cpp_sha256"],
            "adapter_sha256": b.adapter_sha256,
            "launch_spec_sha256": spec.build_sha256(),
            "build_id": b.build_id,
            "build_cache_id": b.cache_id,
            "artifact_build_id": b.fingerprint["artifact_build_id"],
            "build_cache": self.last["build"],
            "build_cache_hit": self.last["build"] == "hit",
            "session_cache": self.last["session"],
            "session_cache_hit": acq.hit,
            "session_pool": "b2.3-bounded",
            "session_pool_id": self.pool.pool_id,
            "session_capacity": self.pool.capacity,
            "live_sessions": acq.live_sessions,
            "active_sessions": acq.active_sessions,
            "session_id": sess.session_id,
            "request_id": r.status.get("request_id"),
            "rpc": 1,
            "rpc_count": 1,
            "rpc_rc": r.rpc_rc,
            "input_act_sha256": hashlib.sha256(act_b).hexdigest(),
            "input_blob_sha256": hashlib.sha256(blob).hexdigest(),
            "input_in2_packed_sha256": hashlib.sha256(in2_packed).hexdigest(),
            "input_azp_sha256": hashlib.sha256(azp_bytes).hexdigest(),
            "input_ascale_sha256": hashlib.sha256(ascale_bytes).hexdigest(),
            "packed_body_sha256": hashlib.sha256(
                blob[po:po + pb]).hexdigest(),
            "packed_body_off": po,
            "packed_body_len": pb,
            "output_sha256": hashlib.sha256(out.tobytes()).hexdigest(),
            "invoke_us": hr.invoke_us(r.status),
            "canary_ok": hr.canary_ok(r.status),
            "fd_count": r.status.get("fd_count"),
        }
        self.last_evidence = evidence
        return out, evidence

    # -- int4 nibble partial (mode 256, structured Q4Partial ABI) ------------
    def _q4_partial_build_key(self, kernel_src: str, adapter_src: str,
                              spec, tc) -> JitBuildKey:
        from . import q4_partial_device as q4d
        from .device import abi

        dev = hx.device_dir()
        deps = [dev / "helion_hexagon_abi.h", dev / "helion_pack_format.h",
                dev / "helion_q4_partial.h"]
        deps_sha = _sha_text("|".join(
            f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}"
            for p in deps))
        # Path-INDEPENDENT toolchain identity (version + arch + flags, not the
        # absolute compiler path), per the A->B build-id contract.
        tool_sha = _sha_text("|".join([
            tc.version, tc.dsp_arch, spec.source_language,
            str(hx.CODEGEN_FLAGS)]))
        return JitBuildKey(
            abi_version=abi.ABI_VERSION,
            mode=q4d.MODE_Q4_PARTIAL_DEVICE, arch=tc.dsp_arch,
            source_sha256=_sha_text(kernel_src),
            adapter_sha256=_sha_text(adapter_src),
            launch_spec_sha256=spec.build_sha256(),
            toolchain_sha256=tool_sha, deps_sha256=deps_sha)

    def build_q4_partial(self, compute_source: str, m: int, n: int, k: int,
                         lowering_path: str = "slow") -> _JitBuild:
        """Cross-compile the region-lowered int4 partial compute kernel + the
        mode-256 hpk_check adapter (layout id 2) into a DSP6 artifact.

        The build key is a pure function of source + adapter + spec + layout +
        path + arch + toolchain + flags + deps; the runtime shape (M/N/K) is NOT
        in the key, so all accepted shapes share one artifact."""
        import time

        from . import q4_partial_device as q4d

        tc = hx.CrossToolchain.from_env()
        spec = q4d.q4_partial_spec(_q4_symbol(compute_source), m, n, k,
                                   lowering_path)
        kernel_src = q4d.kernel_cpp(compute_source)
        adapter_src = q4d.adapter_cpp(spec)
        key = self._q4_partial_build_key(kernel_src, adapter_src, spec, tc)
        cid = key.cache_id
        hit = self._builds.get(cid)
        if hit is not None:
            self.stats["build_cache_hits"] += 1
            self.last["build"] = "hit"
            return hit
        self.last["build"] = "miss"
        dev = hx.device_dir()
        t0 = time.time()
        res = hx.cross_compile_skel(
            "", adapter_src, self.root / f"q4p_{cid[:12]}", toolchain=tc,
            dependencies=[dev / "helion_hexagon_abi.h",
                          dev / "helion_pack_format.h",
                          dev / "helion_q4_partial.h"],
            cpp_sources_text={"helion_q4_partial_kernel.cpp": kernel_src,
                              "helion_q4_partial_adapter.cpp": adapter_src},
            omit_kernel_c=True, omit_adapter_c=True)
        b = _JitBuild(so_path=res.so_path, build_id=cid, cache_id=cid,
                      spec=spec, source_sha256=key.source_sha256,
                      adapter_sha256=key.adapter_sha256,
                      fingerprint=dict(res.fingerprint),
                      compile_s=time.time() - t0)
        b.fingerprint["generated_source_sha256"] = _sha_text(compute_source)
        b.fingerprint["kernel_cpp_sha256"] = key.source_sha256
        b.fingerprint["artifact_build_id"] = res.build_id
        self._builds[cid] = b
        self.stats["builds"] += 1
        return b

    def run_q4_partial(self, compute_source: str, act: "np.ndarray",
                       blob: bytes, m: int, n: int, k: int,
                       lowering_path: str = "slow") -> tuple["np.ndarray", dict]:
        """One RPC: the whole int4 partial, full Q4 HPK1 blob in, int32[M,D,N] out.

        ``blob`` is the FULL HELION_Q4X4X2_KBLOCK_V1 blob (header + nibble body +
        scale + sumw), exactly the bytes sent to the device. The out-gate is the
        already-corrected LOGICAL int32 partial (the ``-8*actsum`` fold is inside
        the compute kernel); ``correction_applied`` is recorded, but the fold is
        proven by the source/disassembly, not by that label."""
        from . import q4_partial_device as q4d

        if act.dtype != np.uint8:
            raise DeviceJitError(f"activation must be uint8, got {act.dtype}")
        act = np.ascontiguousarray(act)
        if act.shape != (m, k):
            raise DeviceJitError(f"activation shape {act.shape} != (M,K)=({m},{k})")
        d = k // q4d.K_BLOCK
        b = self.build_q4_partial(compute_source, m, n, k, lowering_path)
        spec = b.spec

        acq = self.pool.acquire(self._pool_key(b), b.build_id,
                                lambda: self._open_session(b))
        sess = acq.session
        if acq.hit:
            self.stats["session_reuses"] += 1
            self.last["session"] = "hit"
        else:
            self.stats["sessions_opened"] += 1
            self.last["session"] = "miss"

        rid = "q4p" + uuid.uuid4().hex[:10]
        lo = self.io / f"{rid}.bin"
        act_b = act.tobytes()
        out_bytes = m * d * n * 4
        try:
            r = sess.invoke(rid, [(act_b, len(act_b)), (blob, len(blob)),
                                  (None, 0)], out_bytes, lo,
                            mode=q4d.MODE_Q4_PARTIAL_DEVICE, M=m, N=n, K=k)
        except SessionInvalidatedError:
            self.pool.invalidate(acq.entry)
            self.pool.release(acq.entry)
            raise
        except BaseException:
            self.pool.release(acq.entry)
            raise
        self.pool.release(acq.entry)

        self.stats["invocations"] += 1
        if r.rpc_rc != 0:
            raise DeviceJitError(
                f"q4 partial kernel returned status {r.rpc_rc} "
                f"(build {b.build_id}, M={m} N={n} K={k})")
        out = np.frombuffer(lo.read_bytes(), dtype=np.int32).reshape(m, d, n).copy()
        lo.unlink(missing_ok=True)

        po, pb = q4d.body_offset_length(k, n)
        evidence = {
            "source_origin": "helion_codegen",
            "execution": "device",
            "path": spec.lowering_path,
            "requested_path": lowering_path,
            "compiled_path": spec.lowering_path,
            "executed_path": spec.lowering_path,
            "mode": q4d.MODE_Q4_PARTIAL_DEVICE,
            "executed_mode": int(r.status.get("mode",
                                              q4d.MODE_Q4_PARTIAL_DEVICE)),
            "symbol": spec.symbol,
            "layout_id": spec.layout_id,
            "layout_version": spec.layout_version,
            "M": m, "N": n, "K": k, "D": d,
            "output_shape": [m, d, n],
            "output_order": "[m][d][n]",
            "generated_source_sha256": b.fingerprint["generated_source_sha256"],
            "kernel_cpp_sha256": b.fingerprint["kernel_cpp_sha256"],
            "adapter_sha256": b.adapter_sha256,
            "launch_spec_sha256": spec.build_sha256(),
            "build_id": b.build_id,
            "build_cache_id": b.cache_id,
            "artifact_build_id": b.fingerprint["artifact_build_id"],
            "build_cache": self.last["build"],
            "build_cache_hit": self.last["build"] == "hit",
            "session_cache": self.last["session"],
            "session_cache_hit": acq.hit,
            "session_pool": "b2.3-bounded",
            "session_pool_id": self.pool.pool_id,
            "session_id": sess.session_id,
            "request_id": r.status.get("request_id"),
            "rpc": 1,
            "rpc_count": 1,
            "rpc_rc": r.rpc_rc,
            "input_act_sha256": hashlib.sha256(act_b).hexdigest(),
            "input_blob_sha256": hashlib.sha256(blob).hexdigest(),
            "packed_body_sha256": hashlib.sha256(
                blob[po:po + pb]).hexdigest(),
            "packed_body_off": po,
            "packed_body_len": pb,
            # the correction is IN the kernel (proven by source/disasm); this flag
            # only records that this ABI's out-gate is the corrected logical int32.
            "correction_applied": True,
            "correction_owner": "partial_kernel",
            "blob_sumw_consumed": False,
            "invoke_us": hr.invoke_us(r.status),
            "canary_ok": hr.canary_ok(r.status),
            "fd_count": r.status.get("fd_count"),
        }
        self.last_evidence = evidence
        return out, evidence

    # -- D-A1 Q8 zero-point-corrected partial (mode 256, one RPC) ------------
    def build_q8_corrected_partial(self, compute_source: str, m: int, n: int,
                                   k: int, path: str = "slow") -> _JitBuild:
        """Cross-compile the corrected partial compute kernel + the mode-256
        adapter (full Q8 blob body+sumw + azp -> corrected int32[M,D,N])."""
        import time

        from . import q8_corrected_partial_device as cpd

        _re = re.compile(r"\b(?:int|void)\s+(_hexkl_q8_corrected_partial_\w+)\s*\(")
        msym = _re.search(compute_source)
        if msym is None:
            raise DeviceJitError("no _hexkl_q8_corrected_partial_* entry")
        tc = hx.CrossToolchain.from_env()
        spec = cpd.q8_corrected_partial_spec(msym.group(1), m, n, k, path)
        kernel_src = cpd.kernel_cpp(compute_source)
        adapter_src = cpd.adapter_cpp(spec)
        dev = hx.device_dir()
        deps = [dev / "helion_hexagon_abi.h", dev / "helion_pack_format.h",
                dev / "helion_q8_partial.h"]
        deps_sha = _sha_text("|".join(
            f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}" for p in deps))
        tool_sha = _sha_text("|".join([
            tc.version, tc.dsp_arch, spec.source_language, str(hx.CODEGEN_FLAGS)]))
        from .device import abi
        key = JitBuildKey(
            abi_version=abi.ABI_VERSION,
            mode=cpd.MODE_Q8_CORRECTED_PARTIAL_DEVICE, arch=tc.dsp_arch,
            source_sha256=_sha_text(kernel_src),
            adapter_sha256=_sha_text(adapter_src),
            launch_spec_sha256=spec.build_sha256(),
            toolchain_sha256=tool_sha, deps_sha256=deps_sha)
        cid = key.cache_id
        hit = self._builds.get(cid)
        if hit is not None:
            self.stats["build_cache_hits"] += 1
            self.last["build"] = "hit"
            return hit
        self.last["build"] = "miss"
        t0 = time.time()
        res = hx.cross_compile_skel(
            "", adapter_src, self.root / f"q8cp_{cid[:12]}", toolchain=tc,
            dependencies=deps,
            cpp_sources_text={"helion_q8_corrected_kernel.cpp": kernel_src,
                              "helion_q8_corrected_adapter.cpp": adapter_src},
            omit_kernel_c=True, omit_adapter_c=True)
        b = _JitBuild(so_path=res.so_path, build_id=cid, cache_id=cid, spec=spec,
                      source_sha256=key.source_sha256,
                      adapter_sha256=key.adapter_sha256,
                      fingerprint=dict(res.fingerprint), compile_s=time.time() - t0)
        b.fingerprint["generated_source_sha256"] = _sha_text(compute_source)
        self._builds[cid] = b
        self.stats["builds"] += 1
        return b

    def run_q8_corrected_partial(self, compute_source: str, act: "np.ndarray",
                                 blob: bytes, azp: "np.ndarray", m: int, n: int,
                                 k: int, path: str = "slow"
                                 ) -> tuple["np.ndarray", dict]:
        """One RPC: corrected int32[M,D,N]. ``azp`` is int32[M] (u8-domain zero
        point); the azp*sumw correction runs inside the kernel."""
        from . import q8_corrected_partial_device as cpd

        if act.dtype != np.uint8:
            raise DeviceJitError(f"activation must be uint8, got {act.dtype}")
        azp = np.ascontiguousarray(azp, dtype=np.int32)
        if azp.shape != (m,):
            raise DeviceJitError(f"azp shape {azp.shape} != (M,)=({m},)")
        d = k // cpd.K_BLOCK
        b = self.build_q8_corrected_partial(compute_source, m, n, k, path)
        acq = self.pool.acquire(self._pool_key(b), b.build_id,
                                lambda: self._open_session(b))
        sess = acq.session
        rid = "q8cp" + uuid.uuid4().hex[:10]
        lo = self.io / f"{rid}.bin"
        act_b = np.ascontiguousarray(act).tobytes()
        azp_b = azp.tobytes()
        try:
            r = sess.invoke(rid, [(act_b, len(act_b)), (blob, len(blob)),
                                  (azp_b, len(azp_b))], m * d * n * 4, lo,
                            mode=cpd.MODE_Q8_CORRECTED_PARTIAL_DEVICE, M=m, N=n, K=k)
        except SessionInvalidatedError:
            self.pool.invalidate(acq.entry)
            self.pool.release(acq.entry)
            raise
        except BaseException:
            self.pool.release(acq.entry)
            raise
        self.pool.release(acq.entry)
        if r.rpc_rc != 0:
            raise DeviceJitError(
                f"q8 corrected partial returned status {r.rpc_rc}")
        out = np.frombuffer(lo.read_bytes(), dtype=np.int32).reshape(m, d, n).copy()
        lo.unlink(missing_ok=True)
        evidence = {
            "source_origin": "helion_codegen", "execution": "device",
            "path": path, "executed_path": path,
            "mode": cpd.MODE_Q8_CORRECTED_PARTIAL_DEVICE, "symbol": b.spec.symbol,
            "M": m, "N": n, "K": k, "D": d, "rpc": 1, "build_id": b.build_id,
            "activation_zero_point_correction": True,
            "correction_owner": "partial_kernel",
            "input_act_sha256": hashlib.sha256(act_b).hexdigest(),
            "input_blob_sha256": hashlib.sha256(blob).hexdigest(),
            "input_azp_sha256": hashlib.sha256(azp_b).hexdigest(),
            "output_sha256": hashlib.sha256(out.tobytes()).hexdigest(),
            "session_cache_hit": acq.hit, "session_pool": "b2.3-bounded",
            "canary_ok": hr.canary_ok(r.status),
        }
        self.last_evidence = evidence
        return out, evidence

    # -- D-A2 Q4 double-corrected partial (mode 256, one RPC) ----------------
    def build_q4_corrected_partial(self, compute_source: str, m: int, n: int,
                                   k: int, path: str = "slow") -> _JitBuild:
        """Cross-compile the Q4 double-corrected compute kernel + the mode-256
        adapter (full Q4 blob body+logical_sumw + azp -> corrected int32[M,D,N])."""
        import time

        from . import q4_corrected_partial_device as cpd

        _re = re.compile(r"\b(?:int|void)\s+(_hexkl_q4_corrected_partial_\w+)\s*\(")
        msym = _re.search(compute_source)
        if msym is None:
            raise DeviceJitError("no _hexkl_q4_corrected_partial_* entry")
        tc = hx.CrossToolchain.from_env()
        spec = cpd.q4_corrected_partial_spec(msym.group(1), m, n, k, path)
        kernel_src = cpd.kernel_cpp(compute_source)
        adapter_src = cpd.adapter_cpp(spec)
        dev = hx.device_dir()
        deps = [dev / "helion_hexagon_abi.h", dev / "helion_pack_format.h",
                dev / "helion_q4_partial.h"]
        deps_sha = _sha_text("|".join(
            f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}" for p in deps))
        tool_sha = _sha_text("|".join([
            tc.version, tc.dsp_arch, spec.source_language, str(hx.CODEGEN_FLAGS)]))
        from .device import abi
        key = JitBuildKey(
            abi_version=abi.ABI_VERSION,
            mode=cpd.MODE_Q4_CORRECTED_PARTIAL_DEVICE, arch=tc.dsp_arch,
            source_sha256=_sha_text(kernel_src),
            adapter_sha256=_sha_text(adapter_src),
            launch_spec_sha256=spec.build_sha256(),
            toolchain_sha256=tool_sha, deps_sha256=deps_sha)
        cid = key.cache_id
        hit = self._builds.get(cid)
        if hit is not None:
            self.stats["build_cache_hits"] += 1
            self.last["build"] = "hit"
            return hit
        self.last["build"] = "miss"
        t0 = time.time()
        res = hx.cross_compile_skel(
            "", adapter_src, self.root / f"q4cp_{cid[:12]}", toolchain=tc,
            dependencies=deps,
            cpp_sources_text={"helion_q4_corrected_kernel.cpp": kernel_src,
                              "helion_q4_corrected_adapter.cpp": adapter_src},
            omit_kernel_c=True, omit_adapter_c=True)
        b = _JitBuild(so_path=res.so_path, build_id=cid, cache_id=cid, spec=spec,
                      source_sha256=key.source_sha256,
                      adapter_sha256=key.adapter_sha256,
                      fingerprint=dict(res.fingerprint), compile_s=time.time() - t0)
        b.fingerprint["generated_source_sha256"] = _sha_text(compute_source)
        self._builds[cid] = b
        self.stats["builds"] += 1
        return b

    def run_q4_corrected_partial(self, compute_source: str, act: "np.ndarray",
                                 blob: bytes, azp: "np.ndarray", m: int, n: int,
                                 k: int, path: str = "slow"
                                 ) -> tuple["np.ndarray", dict]:
        """One RPC: Q4 doubly-corrected int32[M,D,N] on the DEVICE. Symmetric to
        ``run_q8_corrected_partial``. ``azp`` is int32[M] (u8-domain zero point);
        both corrections (-8*sum_act, -zp_u8*logical_sumw) run inside the kernel.
        No host fallback, no transparent retry. SLOW only."""
        from . import pack_format as pf
        from . import q4_corrected_partial_device as cpd

        if path != "slow":
            raise DeviceJitError(
                f"q4 corrected partial: only path='slow' (got {path!r}); the FAST "
                "HVX corrected kernel is deferred")
        if act.dtype != np.uint8:
            raise DeviceJitError(f"activation must be uint8, got {act.dtype}")
        act = np.ascontiguousarray(act)
        if act.shape != (m, k):
            raise DeviceJitError(f"act shape {act.shape} != (M,K)=({m},{k})")
        azp = np.ascontiguousarray(azp, dtype=np.int32)
        if azp.shape != (m,):
            raise DeviceJitError(f"azp shape {azp.shape} != (M,)=({m},)")
        d = k // cpd.K_BLOCK
        geo = pf.blob_geometry(cpd.LAYOUT_ID, k, n)
        if len(blob) < geo.total_bytes:
            raise DeviceJitError(
                f"Q4 blob too short: {len(blob)} < {geo.total_bytes}")
        b = self.build_q4_corrected_partial(compute_source, m, n, k, path)
        acq = self.pool.acquire(self._pool_key(b), b.build_id,
                                lambda: self._open_session(b))
        sess = acq.session
        rid = "q4cp" + uuid.uuid4().hex[:10]
        lo = self.io / f"{rid}.bin"
        act_b = act.tobytes()
        azp_b = azp.tobytes()
        out_bytes = m * d * n * 4
        try:
            r = sess.invoke(rid, [(act_b, len(act_b)), (blob, len(blob)),
                                  (azp_b, len(azp_b))], out_bytes, lo,
                            mode=cpd.MODE_Q4_CORRECTED_PARTIAL_DEVICE, M=m, N=n, K=k)
        except SessionInvalidatedError:
            self.pool.invalidate(acq.entry)
            self.pool.release(acq.entry)
            raise
        except BaseException:
            self.pool.release(acq.entry)
            raise
        self.pool.release(acq.entry)
        if r.rpc_rc != 0:
            raise DeviceJitError(
                f"q4 corrected partial returned status {r.rpc_rc}")
        out = np.frombuffer(lo.read_bytes(), dtype=np.int32).reshape(m, d, n).copy()
        lo.unlink(missing_ok=True)
        body = blob[geo.packed_off:geo.packed_off + geo.packed_bytes]
        sumw = blob[geo.sumw_off:geo.sumw_off + geo.sumw_bytes]
        evidence = {
            "source_origin": "helion_codegen", "execution": "device",
            "path": path, "executed_path": path,
            "mode": cpd.MODE_Q4_CORRECTED_PARTIAL_DEVICE, "symbol": b.spec.symbol,
            "layout_id": cpd.LAYOUT_ID,
            "M": m, "N": n, "K": k, "D": d, "rpc": 1, "build_id": b.build_id,
            "weight_midpoint_correction": True,
            "activation_zero_point_correction": True,
            "correction_owner": "partial_kernel", "sumw_semantics": "logical_int4",
            "act_bytes": len(act_b), "blob_bytes": len(blob),
            "body_bytes": len(body), "azp_bytes": len(azp_b),
            "output_bytes": out_bytes,
            "input_act_sha256": hashlib.sha256(act_b).hexdigest(),
            "input_blob_sha256": hashlib.sha256(blob).hexdigest(),
            "input_body_sha256": hashlib.sha256(body).hexdigest(),
            "input_sumw_sha256": hashlib.sha256(sumw).hexdigest(),
            "input_azp_sha256": hashlib.sha256(azp_b).hexdigest(),
            "output_sha256": hashlib.sha256(out.tobytes()).hexdigest(),
            "request_id": r.status.get("request_id"),
            "session_id": sess.session_id,
            "session_cache_hit": acq.hit, "session_pool": "b2.3-bounded",
            "session_pool_id": self.pool.pool_id,
            "canary_ok": hr.canary_ok(r.status),
            "host_fallback": False,
        }
        self.last_evidence = evidence
        return out, evidence

    # -- int8 scalar fp32 epilogue (mode 256, structured epilogue ABI) -------
    def build_q8_epilogue(self, compute_source: str, m: int, n: int,
                          k: int) -> _JitBuild:
        """Cross-compile the region-lowered epilogue compute kernel + the
        mode-256 scale-validating adapter. Shape-agnostic: M/N/K are runtime, so
        all accepted shapes share one build id."""
        import time

        from . import q8_epilogue_device as qed
        from .device import abi

        tc = hx.CrossToolchain.from_env()
        sym = _q8_epilogue_symbol(compute_source)
        spec = qed.epilogue_spec(sym, m, n, k)
        kernel_src = qed.kernel_cpp(compute_source)
        adapter_src = qed.adapter_cpp(spec)
        dev = hx.device_dir()
        deps = [dev / "helion_hexagon_abi.h", dev / "helion_f32_epilogue.h",
                dev / "helion_pack_format.h"]
        deps_sha = _sha_text("|".join(
            f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}"
            for p in deps))
        tool_sha = _sha_text("|".join([
            tc.version, tc.dsp_arch, spec.source_language,
            str(hx.CODEGEN_FLAGS)]))
        key = JitBuildKey(
            abi_version=abi.ABI_VERSION, mode=qed.MODE_Q8_EPILOGUE_DEVICE,
            arch=tc.dsp_arch, source_sha256=_sha_text(kernel_src),
            adapter_sha256=_sha_text(adapter_src),
            launch_spec_sha256=spec.build_sha256(), toolchain_sha256=tool_sha,
            deps_sha256=deps_sha)
        cid = key.cache_id
        hit = self._builds.get(cid)
        if hit is not None:
            self.stats["build_cache_hits"] += 1
            self.last["build"] = "hit"
            return hit
        self.last["build"] = "miss"
        t0 = time.time()
        res = hx.cross_compile_skel(
            "", adapter_src, self.root / f"q8e_{cid[:12]}", toolchain=tc,
            dependencies=deps,
            cpp_sources_text={"helion_q8_epilogue_kernel.cpp": kernel_src,
                              "helion_q8_epilogue_adapter.cpp": adapter_src},
            omit_kernel_c=True, omit_adapter_c=True)
        b = _JitBuild(so_path=res.so_path, build_id=cid, cache_id=cid, spec=spec,
                      source_sha256=key.source_sha256,
                      adapter_sha256=key.adapter_sha256,
                      fingerprint=dict(res.fingerprint), compile_s=time.time() - t0)
        b.fingerprint["generated_source_sha256"] = _sha_text(compute_source)
        b.fingerprint["kernel_cpp_sha256"] = key.source_sha256
        b.fingerprint["artifact_build_id"] = res.build_id
        self._builds[cid] = b
        self.stats["builds"] += 1
        return b

    def run_q8_epilogue(self, compute_source: str, partial: "np.ndarray",
                        wscale: "np.ndarray", ascale: "np.ndarray"
                        ) -> tuple["np.ndarray", dict]:
        """One RPC: int32[M,D,N] partial + fp32 wscale[D,N] + fp32 ascale[M] ->
        fp32[M,N]. path is fixed 'slow' (scalar IEEE); no fast qf32 path."""
        from . import q8_epilogue_device as qed

        if partial.dtype != np.int32:
            raise DeviceJitError(f"partial must be int32, got {partial.dtype}")
        if wscale.dtype != np.float32 or ascale.dtype != np.float32:
            raise DeviceJitError("wscale/ascale must be float32")
        partial = np.ascontiguousarray(partial)
        wscale = np.ascontiguousarray(wscale)
        ascale = np.ascontiguousarray(ascale)
        m, d, n = partial.shape
        if wscale.shape != (d, n):
            raise DeviceJitError(f"wscale shape {wscale.shape} != (D,N)=({d},{n})")
        if ascale.shape != (m,):
            raise DeviceJitError(f"ascale shape {ascale.shape} != (M,)=({m},)")
        k = d * qed.K_BLOCK
        b = self.build_q8_epilogue(compute_source, m, n, k)
        spec = b.spec

        acq = self.pool.acquire(self._pool_key(b), b.build_id,
                                lambda: self._open_session(b))
        sess = acq.session
        if acq.hit:
            self.stats["session_reuses"] += 1
            self.last["session"] = "hit"
        else:
            self.stats["sessions_opened"] += 1
            self.last["session"] = "miss"

        rid = "q8e" + uuid.uuid4().hex[:10]
        lo = self.io / f"{rid}.bin"
        pb = partial.tobytes()
        wb = wscale.tobytes()
        ab = ascale.tobytes()
        out_bytes = m * n * 4
        try:
            r = sess.invoke(rid, [(pb, len(pb)), (wb, len(wb)), (ab, len(ab))],
                            out_bytes, lo,
                            mode=qed.MODE_Q8_EPILOGUE_DEVICE, M=m, N=n, K=k)
        except SessionInvalidatedError:
            self.pool.invalidate(acq.entry)
            self.pool.release(acq.entry)
            raise
        except BaseException:
            self.pool.release(acq.entry)
            raise
        self.pool.release(acq.entry)

        self.stats["invocations"] += 1
        if r.rpc_rc != 0:
            raise DeviceJitError(
                f"q8 epilogue kernel returned status {r.rpc_rc} "
                f"(build {b.build_id}, M={m} N={n} D={d})")
        out = np.frombuffer(lo.read_bytes(), dtype=np.float32).reshape(m, n).copy()
        lo.unlink(missing_ok=True)
        evidence = {
            "source_origin": "helion_codegen",
            "execution": "device",
            "path": "slow", "requested_path": "slow",
            "compiled_path": "slow", "executed_path": "slow",
            "mode": qed.MODE_Q8_EPILOGUE_DEVICE,
            "executed_mode": int(r.status.get("mode",
                                              qed.MODE_Q8_EPILOGUE_DEVICE)),
            "symbol": spec.symbol,
            "compiled_symbol": spec.symbol,
            "generated_source_sha256": b.fingerprint["generated_source_sha256"],
            "kernel_cpp_sha256": b.fingerprint["kernel_cpp_sha256"],
            "adapter_sha256": b.adapter_sha256,
            "launch_spec_sha256": spec.build_sha256(),
            "arithmetic_order": spec.arithmetic_order,
            "ffp_contract": spec.ffp_contract,
            "M": m, "N": n, "D": d,
            "output_shape": [m, n],
            "build_id": b.build_id, "build_cache_id": b.cache_id,
            "artifact_build_id": b.fingerprint["artifact_build_id"],
            "build_cache": self.last["build"],
            "session_cache": self.last["session"],
            "session_cache_hit": acq.hit,
            "session_pool": "b2.3-bounded",
            "session_pool_id": self.pool.pool_id,
            "session_id": sess.session_id,
            "request_id": r.status.get("request_id"),
            "rpc": 1, "rpc_count": 1, "rpc_rc": r.rpc_rc,
            "partial_sha256": hashlib.sha256(pb).hexdigest(),
            "wscale_sha256": hashlib.sha256(wb).hexdigest(),
            "ascale_sha256": hashlib.sha256(ab).hexdigest(),
            "output_sha256": hashlib.sha256(out.tobytes()).hexdigest(),
            "partial_bytes": len(pb), "wscale_bytes": len(wb),
            "ascale_bytes": len(ab), "output_bytes": out_bytes,
            "invoke_us": hr.invoke_us(r.status),
            "canary_ok": hr.canary_ok(r.status),
            "fd_count": r.status.get("fd_count"),
        }
        self.last_evidence = evidence
        return out, evidence

    def close(self) -> None:
        self.pool.close_all()


def host_ctypes_argtypes() -> list:
    """The host launcher's argtypes, for tests that compare the two paths."""
    return [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int)]


_RUNNER: HelionDeviceJitRunner | None = None


def device_jit_runner() -> HelionDeviceJitRunner:
    """The process's device JIT runner, built on first DEVICE use.

    Built lazily and only when execution="device" was chosen, so the default
    host path never touches DeviceConfig, the SDK or adb.
    """
    global _RUNNER
    if _RUNNER is None:
        _RUNNER = HelionDeviceJitRunner()
    return _RUNNER


def close_device_jit_runner() -> None:
    global _RUNNER
    if _RUNNER is not None:
        _RUNNER.close()
        _RUNNER = None
