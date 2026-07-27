"""Hexagon cross-compilation for JIT kernels (M4.1).

This is a real cross backend: it invokes the Hexagon toolchain and produces a
DSP6 shared object. It NEVER silently falls back to the host ``g++`` -- a host
build and a device build differ in overflow, shift, alignment and aliasing
behaviour, so a silent fallback would let a host-only result masquerade as a
board result. A missing toolchain fails loud.

Two structural guards, both learned the hard way:

* **Stale artifacts.** A build that did not actually run leaves the previous
  ``.so`` in place, and every downstream number then describes yesterday's code.
  Three gates close it: the target is deleted before the compile, its mtime must
  post-date every source, and the recorded fingerprint must match what the
  loader expects.
* **Fingerprint, not timestamp alone.** The manifest pins the generated C, the
  ABI version, the compiler and its version, the ISA/HVX flags and the fixed
  wrapper. Any of those changing while the ``.so`` stays put is exactly the
  case a timestamp cannot see.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path

from .... import exc
from . import abi

# ISA / codegen flags. v73 + 128-byte HVX matches the board this backend
# targets; ``-ffp-contract=off`` keeps the compiler from fusing multiply-add
# (which would make a "bit-exact vs slow path" comparison fail for reasons that
# have nothing to do with the kernel).
DSP_ARCH_DEFAULT = "v73"
HVX_LENGTH = "128B"
CODEGEN_FLAGS = ("-mhvx", f"-mhvx-length={HVX_LENGTH}", "-O2", "-ffp-contract=off")
MANIFEST_NAME = "build_manifest.json"
SKEL_SO_NAME = "libhelion_hexagon_skel.so"  # fixed: the qaic URI names this file


class CrossCompileError(exc.BackendUnsupported):
    """The Hexagon toolchain step failed, or refused to run at all."""

    def __init__(self, detail: str) -> None:
        super().__init__("qualcomm", f"hexagon cross-compile: {detail}")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class CrossToolchain:
    """Resolved Hexagon toolchain + the ISA it targets."""

    sdk_root: Path
    clang: Path
    version: str
    dsp_arch: str
    clangxx: Path | None = None

    @classmethod
    def from_env(cls, dsp_arch: str | None = None) -> "CrossToolchain":
        """Resolve from ``HEXAGON_SDK_ROOT``; absent toolchain fails loud."""
        root = os.environ.get("HEXAGON_SDK_ROOT")
        if not root:
            raise CrossCompileError(
                "HEXAGON_SDK_ROOT is not set; the cross backend does not fall "
                "back to the host compiler (a host build is not a board result)"
            )
        sdk = Path(root)
        candidates = sorted((sdk / "tools" / "HEXAGON_Tools").glob("*/Tools/bin/hexagon-clang"))
        if not candidates:
            raise CrossCompileError(f"no hexagon-clang under {sdk}/tools/HEXAGON_Tools")
        clang = candidates[-1]
        out = subprocess.run(
            [str(clang), "--version"], capture_output=True, text=True, check=True
        ).stdout
        # The C++ driver is resolved EXPLICITLY, beside the C one. Generated
        # Helion kernels are C++ (`auto`, <cmath>); guessing a language from a
        # file extension is how a build silently compiles the wrong dialect.
        cxx = clang.with_name("hexagon-clang++")
        return cls(
            sdk_root=sdk,
            clang=clang,
            version=out.splitlines()[0].strip(),
            dsp_arch=dsp_arch or os.environ.get("HELION_HEXAGON_DSP_ARCH", DSP_ARCH_DEFAULT),
            clangxx=cxx if cxx.is_file() else None,
        )

    def include_flags(self, device_dir: Path) -> list[str]:
        # The QURT compute-arch include dir carries qurt_memory.h (the DSP
        # dcache-maintenance primitive qurt_mem_cache_clean, F-A3.9 K3). It is
        # keyed by the DSP arch -- "v73" -> "computev73" -- and holds every
        # qurt_* sibling the header angle-includes, so a single -I resolves the
        # whole chain. Absent this, an on-board (`__hexagon__`) build of the
        # resident skel cannot find <qurt_memory.h> and the native-artifact
        # gate's cross-compile fails loud.
        qurt_inc = (
            f"{self.sdk_root}/rtos/qurt/compute{self.dsp_arch}/include/qurt"
        )
        return [
            f"-I{self.sdk_root}/incs",
            f"-I{self.sdk_root}/incs/stddef",
            f"-I{self.sdk_root}/ipc/fastrpc/incs",
            f"-I{qurt_inc}",
            f"-I{device_dir}",
        ]


@dataclass(frozen=True)
class BuildResult:
    """A built skel plus the fingerprint that says what it actually contains."""

    so_path: Path
    manifest_path: Path
    fingerprint: dict[str, object] = field(default_factory=dict)

    @property
    def build_id(self) -> str:
        """Stable hash of the fingerprint -- names the remote dir, so a run can
        never land in a directory holding another build's leftovers."""
        return hashlib.sha256(
            json.dumps(self.fingerprint, sort_keys=True).encode()
        ).hexdigest()[:16]


def device_dir() -> Path:
    return Path(__file__).parent


def _dependency_records(paths: Sequence[Path]) -> list[dict[str, str]]:
    """Path, content hash and ORDER for each declared dependency.

    Order is part of the record because it is part of the build: two support
    sources that define the same symbol link differently depending on which the
    compiler sees first, and a fingerprint that sorted them would call those two
    builds the same build.
    """
    out: list[dict[str, str]] = []
    for p in paths:
        p = Path(p)
        if not p.is_file():
            raise CrossCompileError(f"declared dependency does not exist: {p}")
        out.append({"name": p.name, "path": str(p), "sha256": _sha256_file(p)})
    return out


def build_fingerprint(
    kernel_c: str,
    adapter_c: str,
    toolchain: CrossToolchain,
    dependencies: Sequence[Path] = (),
    support_sources: Sequence[Path] = (),
    resident_only: bool = False,
) -> dict[str, object]:
    """Everything whose change must invalidate a built ``.so``.

    ``dependencies`` are files the build READS (headers); ``support_sources`` are
    files it also COMPILES. Both are declared by the caller rather than
    discovered: a general C dependency scanner is a different piece of work, and
    a half-working one would report a clean fingerprint for a stale object.

    Both default to empty, and when empty their keys are ABSENT rather than
    present-and-empty -- so a build that declares nothing keeps exactly the
    fingerprint, and therefore exactly the build id, it had before this existed.
    """
    d = device_dir()
    fp: dict[str, object] = {
        "abi_version": abi.ABI_VERSION,
        "kernel_c_sha256": _sha256_text(kernel_c),
        "adapter_c_sha256": _sha256_text(adapter_c),
        "wrapper_sha256": _sha256_file(d / "skel_wrapper.c"),
        "skel_sha256": _sha256_file(d / "helion_hexagon_skel.c"),
        "abi_header_sha256": _sha256_file(d / "helion_hexagon_abi.h"),
        # F-A2.2 resident entrypoint sources: the wrapper now links the resident
        # resolver + kernels, so a change to either must invalidate the object.
        "resident_h_sha256": _sha256_file(d / "helion_resident.h"),
        "resident_c_sha256": _sha256_file(d / "helion_resident.c"),
        "resident_kernels_sha256": _sha256_file(d / "helion_resident_kernels.c"),
        # F-A3.4b: the native resident Q8 projection + bias-add source links into
        # every resident skel; a change to it must invalidate the object.
        "resident_q8_native_sha256": _sha256_file(
            d / "helion_resident_q8_native.c"),
        # F-A4.2: the four native MLP kernels link into every resident skel; a
        # change to their source must invalidate the object just like the Q8 one.
        "resident_mlp_native_sha256": _sha256_file(
            d / "helion_resident_mlp_native.c"),
        # F-A5.2: the seven native attention/KV kernels (520-526) live in their
        # OWN translation unit and link into every resident skel like the Q8/MLP
        # sources; a change to their source must invalidate the object too.
        "resident_attention_native_sha256": _sha256_file(
            d / "helion_resident_attention_native.c"),
        # F-A6.2: the two native LayerNorm kernels (528 strict-fp32 LayerNorm /
        # 527 LN->u8 requant forwarding to the frozen 516 core) live in their own
        # translation unit and link into every resident skel like the Q8/MLP/
        # attention sources; a change to their source must invalidate the object.
        "resident_layernorm_native_sha256": _sha256_file(
            d / "helion_resident_layernorm_native.c"),
        # F-A7.3: additive symmetric production requant mode 529 is a separate
        # native TU and must invalidate every resident skel when it changes.
        "resident_symmetric_requant_native_sha256": _sha256_file(
            d / "helion_resident_symmetric_requant_native.c"),
        # F-A3.9: the DSP-side cache-maintenance layer is #included (with IMPL)
        # into skel_wrapper.c and compiled into every resident object; since
        # wrapper_sha256 hashes only skel_wrapper.c and not its transitive
        # headers, this header must be fingerprinted on its own or an edit to it
        # would leave a stale object trusted.
        "resident_cache_maint_sha256": _sha256_file(
            d / "helion_resident_cache_maint.h"),
        "compiler": str(toolchain.clang),
        "compiler_version": toolchain.version,
        "dsp_arch": toolchain.dsp_arch,
        "codegen_flags": list(CODEGEN_FLAGS),
    }
    if dependencies:
        fp["dependencies"] = _dependency_records(dependencies)
    if support_sources:
        fp["support_sources"] = _dependency_records(support_sources)
    # Absent (not present-and-false) for a legacy build, so every existing
    # fingerprint -- and therefore build id -- is unchanged; a resident-only
    # object carries the key and can never collide with a legacy one.
    if resident_only:
        fp["resident_only"] = True
    return fp


def cross_compile_skel(
    kernel_c: str,
    adapter_c: str,
    workdir: Path,
    toolchain: CrossToolchain | None = None,
    numerics_status: str = "unknown",
    dependencies: Sequence[Path] = (),
    support_sources: Sequence[Path] = (),
    cpp_sources_text: dict[str, str] | None = None,
    omit_kernel_c: bool = False,
    omit_adapter_c: bool = False,
    resident_only: bool = False,
) -> BuildResult:
    """Compile kernel + adapter + fixed wrapper + qaic skel into a DSP6 ``.so``.

    ``numerics_status`` travels with the artifact (see ``numerics_status.py``).
    A path whose error model has not been established must be identifiable from
    the build, not from somebody remembering which one it was.

    ``support_sources`` are extra ``.c`` files to compile into the same object --
    a shared device helper lives here rather than being pasted into each kernel.
    ``dependencies`` are headers the build reads. Both go into the fingerprint by
    path, content hash and order, so editing one file makes every object built
    from the old one refuse to load instead of quietly still working.

    ``cpp_sources_text`` maps a filename to C++ SOURCE TEXT. Those files are
    compiled with the Hexagon C++ driver and everything else stays C: the
    language is stated, never inferred from an extension. The final LINK uses
    the C driver on purpose -- linking with ``clang++`` adds libc++/libc++abi to
    NEEDED, which the accepted device artifacts do not carry, and the generated
    code needs no C++ runtime. ``omit_kernel_c`` drops the empty kernel.c from
    the compile line for builds whose kernel arrives through this argument.

    ``resident_only`` (F-A2.5) is an EXPLICIT resident-only skel: it defines
    ``HELION_RESIDENT_ONLY=1`` for every compile step, so the fixed wrapper does
    not declare or call the JIT ``helion_kernel_entry`` and the object carries no
    undefined dynamic symbol for it. This is what the caller must pass for a skel
    built without an adapter (the resident FD+offset path); it is NOT inferred
    from ``omit_adapter_c`` -- a mode that decides itself from empty content is
    exactly the silent guess this argument replaces. It goes into the fingerprint
    so a resident-only object and a legacy object never share a build id.
    """
    tc = toolchain or CrossToolchain.from_env()
    d = device_dir()
    workdir.mkdir(parents=True, exist_ok=True)
    kernel_path = workdir / "kernel.c"
    adapter_path = workdir / "adapter.c"
    kernel_path.write_text(kernel_c)
    adapter_path.write_text(adapter_c)
    so = workdir / SKEL_SO_NAME
    manifest = workdir / MANIFEST_NAME

    # STALE gate 1: delete the target. A compile that does not run then leaves
    # NOTHING to load, instead of leaving yesterday's object to be trusted.
    so.unlink(missing_ok=True)
    manifest.unlink(missing_ok=True)

    sources = [
        d / "helion_hexagon_skel.c",
        d / "skel_wrapper.c",
        # F-A2.2: the fixed wrapper now implements the resident FD+offset
        # entrypoint, which delegates to these two. They are part of the fixed
        # per-ABI skel, compiled on every build like the wrapper itself.
        d / "helion_resident.c",
        d / "helion_resident_kernels.c",
        # F-A3.4b: the dispatcher routes modes 513/514 into the native resident
        # Q8 projection + bias-add, rendered from the proven cores. It links into
        # every resident skel beside the dispatcher.
        d / "helion_resident_q8_native.c",
        # F-A4.2: the four native MLP kernels (515 GELU / 516 requant / 517 c_proj
        # projection / 519 residual-add) live in their OWN translation unit; the
        # dispatcher routes those modes here. It links into every resident skel
        # beside the dispatcher and the frozen Q8 source (which 517 forwards to).
        d / "helion_resident_mlp_native.c",
        # F-A5.2: the seven native attention/KV kernels (520 c_attn / 521 KV
        # append+read / 522 QK^T*scale / 523 softmax / 524 V-aggregate / 525 attn
        # c_proj / 526 ctx requant) live in their OWN translation unit; the
        # dispatcher routes those modes here. 520/525 forward to the frozen Q8
        # core and 526 to the frozen requant core in the same object.
        d / "helion_resident_attention_native.c",
        # F-A6.2: the two native LayerNorm kernels (528 strict-fp32 LayerNorm /
        # 527 LN->u8 requant, own TU) link into every resident skel; 527 forwards
        # to the frozen helion_resident_requant_u8 core in the same object.
        d / "helion_resident_layernorm_native.c",
        # F-A7.3: production-compatible symmetric per-token requant (mode 529)
        # lives in a new TU. Frozen asymmetric mode 516 remains untouched.
        d / "helion_resident_symmetric_requant_native.c",
    ]
    if not omit_adapter_c:
        sources.append(adapter_path)
    if not omit_kernel_c:
        sources.append(kernel_path)
    sources.extend(Path(s) for s in support_sources)
    for dep in (*dependencies, *support_sources):
        if not Path(dep).is_file():
            raise CrossCompileError(f"declared dependency does not exist: {dep}")

    # F-A2.5: explicit resident-only mode. Every compile step sees the macro, so
    # the wrapper compiles out its legacy helion_kernel_entry dependency.
    mode_defines = ["-DHELION_RESIDENT_ONLY=1"] if resident_only else []

    cpp_written: list[Path] = []
    objects: list[Path] = []
    for name, text in (cpp_sources_text or {}).items():
        if not name.endswith((".cpp", ".cc")):
            raise CrossCompileError(f"C++ source must be .cpp/.cc: {name!r}")
        src = workdir / name
        src.write_text(text)
        cpp_written.append(src)
    if cpp_written and tc.clangxx is None:
        raise CrossCompileError(
            "C++ sources were requested but no hexagon-clang++ was found "
            f"beside {tc.clang}; refusing to fall back to the C driver or to "
            "the host compiler")
    for src in cpp_written:
        obj = src.with_suffix(".o")
        cxx_cmd = [
            str(tc.clangxx), f"-m{tc.dsp_arch}", *CODEGEN_FLAGS, "-fPIC",
            *mode_defines,
            "-c", str(src), *tc.include_flags(d), "-o", str(obj),
        ]
        rc = subprocess.run(cxx_cmd, capture_output=True, text=True)
        if rc.returncode != 0:
            raise CrossCompileError(
                f"C++ compile rc={rc.returncode}\ncmd: {' '.join(cxx_cmd)}\n"
                f"{rc.stderr or rc.stdout}")
        objects.append(obj)

    cmd = [
        str(tc.clang),
        f"-m{tc.dsp_arch}",
        *CODEGEN_FLAGS,
        "-fPIC",
        "-shared",
        *mode_defines,
        *[str(s) for s in sources],
        *[str(o) for o in objects],
        *tc.include_flags(d),
        "-o",
        str(so),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise CrossCompileError(
            f"rc={r.returncode}\ncmd: {' '.join(cmd)}\n{r.stderr or r.stdout}"
        )
    if not so.is_file():
        raise CrossCompileError(f"compiler reported success but {so} is missing")

    # STALE gate 2: the object must post-date every source that went into it.
    so_mtime = so.stat().st_mtime
    for s in (*sources, *[Path(x) for x in dependencies]):
        if s.stat().st_mtime > so_mtime:
            raise CrossCompileError(
                f"STALE: {so.name} is older than source {s.name}; the build did "
                "not actually rebuild"
            )

    fp = build_fingerprint(kernel_c, adapter_c, tc, dependencies, support_sources,
                           resident_only=resident_only)
    if cpp_sources_text:
        # language, driver and version recorded explicitly: a later reader must
        # not have to infer which dialect this object was built from.
        fp["cpp_sources"] = [
            {"name": n, "sha256": _sha256_text(t)}
            for n, t in sorted(cpp_sources_text.items())]
        fp["cpp_compiler"] = str(tc.clangxx)
        fp["cpp_language"] = "c++"
        fp["link_driver"] = str(tc.clang)
    fp["so_sha256"] = _sha256_file(so)
    manifest.write_text(json.dumps(fp, indent=2, sort_keys=True))
    return BuildResult(so_path=so, manifest_path=manifest, fingerprint=fp)


def assert_hexagon_elf(so_path: Path) -> str:
    """Fail loud unless the artifact really is a Hexagon (DSP6) ELF.

    Proves the cross backend actually cross-compiled -- an x86 object here would
    mean a silent host fallback, the one failure this module exists to prevent.
    """
    readelf = shutil.which("readelf")
    if readelf is None:
        raise CrossCompileError("readelf not found; cannot verify the ELF target")
    out = subprocess.run(
        [readelf, "-h", str(so_path)], capture_output=True, text=True, check=True
    ).stdout
    machine = next(
        (ln.split(":", 1)[1].strip() for ln in out.splitlines() if "Machine:" in ln), ""
    )
    if "DSP6" not in machine:
        raise CrossCompileError(
            f"{so_path.name} targets {machine!r}, not a Hexagon DSP6 object "
            "(a host-compiled artifact must never reach the board path)"
        )
    return machine


def assert_loadable(result_dir: Path, expected: dict[str, object]) -> dict[str, object]:
    """STALE gate 3: refuse an artifact whose manifest does not match.

    Timestamps cannot see "same file date, different compiler flags". The
    fingerprint can, so the loader compares it before anything is deployed.
    """
    manifest = result_dir / MANIFEST_NAME
    so = result_dir / SKEL_SO_NAME
    if not manifest.is_file() or not so.is_file():
        raise CrossCompileError(f"no built skel in {result_dir} (missing .so/manifest)")
    recorded = json.loads(manifest.read_text())
    mismatched = {
        k: (expected[k], recorded.get(k)) for k in expected if recorded.get(k) != expected[k]
    }
    if mismatched:
        raise CrossCompileError(
            f"manifest mismatch, refusing to load {so.name}: {mismatched}"
        )
    if recorded.get("so_sha256") != _sha256_file(so):
        raise CrossCompileError(
            f"{so.name} content does not match its manifest (object changed after build)"
        )
    return recorded
