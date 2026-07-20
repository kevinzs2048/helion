"""ARM64 runner: build (M4.2) for the fixed Helion Hexagon wire ABI.

The runner is built ONCE per ABI version and is identical for every JIT kernel,
because the wire signature is identical for every JIT kernel. Only the DSP-side
skel changes per kernel.

Two build rules carried over from hard experience:

* the qaic **stub must compile as C** and the runner as C++. The stub contains C
  constructs (designated initializers, ``%"PRIx64"`` literals) that a C++
  compiler rejects or silently reinterprets;
* the old binary is **deleted before** the build, and the result carries a
  manifest fingerprint. A build that did not run must leave nothing to reuse,
  and "same file, different flags" must be visible to the loader.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from . import abi
from .hexagon_cross import CrossCompileError
from .hexagon_cross import _sha256_file
from .hexagon_cross import _sha256_text
from .hexagon_cross import device_dir

RUNNER_NAME = "helion_runner"
RUNNER_MANIFEST = "runner_manifest.json"
RUNNER_CFLAGS = ("-O2", "-fPIE")
RUNNER_LDFLAGS = ("-fPIE", "-pie", "-static-libstdc++")  # static libc++: the device has no libc++_shared.so


@dataclass(frozen=True)
class NdkToolchain:
    """Resolved Android NDK cross toolchain for the ARM64 host-side runner."""

    root: Path
    cc: Path
    cxx: Path
    version: str

    @classmethod
    def from_env(cls) -> "NdkToolchain":
        root = os.environ.get("HELION_HEXAGON_NDK")
        if not root:
            raise CrossCompileError(
                "HELION_HEXAGON_NDK is not set; the ARM64 runner has no toolchain "
                "(there is no host fallback -- the runner must run on the device)"
            )
        base = Path(root) / "toolchains/llvm/prebuilt/linux-x86_64/bin"
        cc = base / "aarch64-linux-android30-clang"
        cxx = base / "aarch64-linux-android30-clang++"
        for p in (cc, cxx):
            if not p.is_file():
                raise CrossCompileError(f"NDK compiler not found: {p}")
        version = subprocess.run(
            [str(cxx), "--version"], capture_output=True, text=True, check=True
        ).stdout.splitlines()[0].strip()
        return cls(root=Path(root), cc=cc, cxx=cxx, version=version)


@dataclass(frozen=True)
class RunnerBuild:
    path: Path
    manifest_path: Path
    fingerprint: dict[str, object]

    @property
    def runner_id(self) -> str:
        return hashlib.sha256(
            json.dumps(self.fingerprint, sort_keys=True).encode()
        ).hexdigest()[:16]


def runner_fingerprint(tc: NdkToolchain, sdk_root: Path) -> dict[str, object]:
    d = device_dir()
    return {
        "abi_version": abi.ABI_VERSION,
        "runner_sha256": _sha256_file(d / "runner.cpp"),
        "stub_sha256": _sha256_file(d / "helion_hexagon_stub.c"),
        "abi_header_sha256": _sha256_file(d / "helion_hexagon_abi.h"),
        "ndk_version": tc.version,
        "cflags": list(RUNNER_CFLAGS),
        "ldflags": list(RUNNER_LDFLAGS),
        "sdk_root": str(sdk_root),
    }


def build_runner(
    workdir: Path, tc: NdkToolchain | None = None, sdk_root: Path | None = None
) -> RunnerBuild:
    """Compile stub (C) + runner (C++) into the fixed ARM64 runner binary."""
    tc = tc or NdkToolchain.from_env()
    root = sdk_root or Path(os.environ.get("HEXAGON_SDK_ROOT", ""))
    if not root or not root.is_dir():
        raise CrossCompileError("HEXAGON_SDK_ROOT is not set/valid (runner needs the stub headers)")
    d = device_dir()
    workdir.mkdir(parents=True, exist_ok=True)
    exe = workdir / RUNNER_NAME
    manifest = workdir / RUNNER_MANIFEST

    # A build that does not run must leave NOTHING to silently reuse.
    exe.unlink(missing_ok=True)
    manifest.unlink(missing_ok=True)

    inc = [
        f"-I{root}/incs",
        f"-I{root}/incs/stddef",
        f"-I{root}/ipc/fastrpc/incs",
        f"-I{root}/ipc/fastrpc/rpcmem/inc",
        f"-I{d}",
    ]
    stub_o = workdir / "stub.o"
    runner_o = workdir / "runner.o"
    steps = [
        # stub as C -- it is C, and a C++ compiler mis-handles it
        [str(tc.cc), *RUNNER_CFLAGS, *inc, "-c", str(d / "helion_hexagon_stub.c"),
         "-o", str(stub_o)],
        [str(tc.cxx), *RUNNER_CFLAGS, "-std=c++17", *inc, "-c", str(d / "runner.cpp"),
         "-o", str(runner_o)],
        [str(tc.cxx), *RUNNER_LDFLAGS, str(runner_o), str(stub_o),
         f"-L{root}/ipc/fastrpc/remote/ship/android_aarch64", "-lcdsprpc", "-llog",
         "-o", str(exe)],
    ]
    for cmd in steps:
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise CrossCompileError(
                f"runner build rc={r.returncode}\ncmd: {' '.join(cmd)}\n"
                f"{r.stderr or r.stdout}"
            )
    if not exe.is_file():
        raise CrossCompileError("runner build reported success but the binary is missing")

    fp = runner_fingerprint(tc, root)
    fp["runner_bin_sha256"] = _sha256_file(exe)
    manifest.write_text(json.dumps(fp, indent=2, sort_keys=True))
    stub_o.unlink(missing_ok=True)
    runner_o.unlink(missing_ok=True)
    return RunnerBuild(path=exe, manifest_path=manifest, fingerprint=fp)


def assert_aarch64_elf(path: Path) -> str:
    """Fail loud unless the runner really is an AArch64 executable."""
    out = subprocess.run(
        ["readelf", "-h", str(path)], capture_output=True, text=True, check=True
    ).stdout
    machine = next(
        (ln.split(":", 1)[1].strip() for ln in out.splitlines() if "Machine:" in ln), ""
    )
    if "AArch64" not in machine:
        raise CrossCompileError(
            f"{path.name} targets {machine!r}, not AArch64 -- it cannot run on the device"
        )
    return machine


def assert_runner_loadable(workdir: Path, expected: dict[str, object]) -> dict[str, object]:
    """Refuse a runner whose manifest does not match (no silent reuse)."""
    manifest = workdir / RUNNER_MANIFEST
    exe = workdir / RUNNER_NAME
    if not manifest.is_file() or not exe.is_file():
        raise CrossCompileError(f"no built runner in {workdir}")
    recorded = json.loads(manifest.read_text())
    bad = {k: (expected[k], recorded.get(k)) for k in expected if recorded.get(k) != expected[k]}
    if bad:
        raise CrossCompileError(f"runner manifest mismatch, refusing to use it: {bad}")
    if recorded.get("runner_bin_sha256") != _sha256_file(exe):
        raise CrossCompileError("runner binary does not match its manifest")
    return recorded


# `_sha256_text` is re-exported for callers that fingerprint generated sources.
__all__ = [
    "NdkToolchain",
    "RunnerBuild",
    "assert_aarch64_elf",
    "assert_runner_loadable",
    "build_runner",
    "runner_fingerprint",
    "_sha256_text",
]


# --- deploy + invoke (M4.2/M4.3) --------------------------------------------

@dataclass(frozen=True)
class RunResult:
    """One board invocation: the runner's JSON status plus the local output."""

    rpc_rc: int
    output_path: Path
    output_bytes: int
    build_id: str
    run_id: str
    remote_dir: str
    status: dict[str, object]


def _adb(cfg, *args: str) -> list[str]:
    return [cfg.adb, "-s", cfg.device, *args]


def _sh(cmd: list[str], step: str) -> str:
    """Run a deployment step; a nonzero rc names itself at the deployment layer."""
    from ..hexagon_device import DeviceDispatchError

    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise DeviceDispatchError(
            step, r.returncode, f"cmd: {' '.join(cmd)}\n{r.stderr or r.stdout}"
        )
    return r.stdout


def run_on_device(
    cfg,
    skel_so: Path,
    runner_bin: Path,
    run_id: str,
    build_id: str,
    inputs: list[tuple[Path | None, int]],
    out_bytes: int,
    local_out: Path,
    abi_version: int = abi.ABI_VERSION,
    mode: int = 0,
    M: int = 0,
    N: int = 0,
    K: int = 0,
    eps: float = 0.0,
) -> RunResult:
    """Deploy into ``remote_dir/build_id/run_id`` and invoke once.

    ``build_id`` names the binary, ``run_id`` names the call: without the second
    level a repeated run of the same kernel would land in a directory still
    holding the previous run's files, and a failed run could then be read as a
    success. The directory must NOT already exist.
    """
    import json as _json

    from ..hexagon_device import DeviceDispatchError

    remote = f"{cfg.remote_dir}/{build_id}/{run_id}"
    # Fresh directory or nothing: `mkdir` without -p fails if it already exists,
    # which is exactly the guard wanted here.
    _sh(_adb(cfg, "shell", f"mkdir -p {cfg.remote_dir}/{build_id}"), "mkdir-build")
    probe = _sh(_adb(cfg, "shell", f"[ -e {remote} ] && echo EXISTS || echo FREE"), "probe-run-dir")
    if "EXISTS" in probe:
        raise DeviceDispatchError("run-dir", 0, f"{remote} already exists; run_id must be unique")
    _sh(_adb(cfg, "shell", f"mkdir {remote}"), "mkdir-run")

    _sh(_adb(cfg, "push", str(skel_so), f"{remote}/"), "push-skel")
    _sh(_adb(cfg, "push", str(runner_bin), f"{remote}/"), "push-runner")
    _sh(_adb(cfg, "shell", f"chmod 755 {remote}/{RUNNER_NAME}"), "chmod-runner")

    args = [
        f"--build-id={build_id}",
        f"--run-id={run_id}",
        f"--abi={abi_version}",
        f"--mode={mode}",
        f"--M={M}",
        f"--N={N}",
        f"--K={K}",
        f"--eps={eps}",
        f"--out0={remote}/out0.bin",
        f"--out0-bytes={out_bytes}",
    ]
    for i, (path, nbytes) in enumerate(inputs):
        if nbytes > 0:
            if path is None:
                raise DeviceDispatchError("args", 0, f"in{i}: bytes>0 but no local file")
            _sh(_adb(cfg, "push", str(path), f"{remote}/in{i}.bin"), f"push-in{i}")
            args.append(f"--in{i}={remote}/in{i}.bin")
        args.append(f"--in{i}-bytes={nbytes}")

    # ADSP_LIBRARY_PATH is how the DSP finds the skel; LD_LIBRARY_PATH is how the
    # runner finds libcdsprpc. Both explicit -- an unset one fails as a confusing
    # "cannot open session" much later.
    env = f"ADSP_LIBRARY_PATH={remote} LD_LIBRARY_PATH={remote}:/vendor/lib64"
    out = _sh(
        _adb(cfg, "shell", f"cd {remote} && {env} ./{RUNNER_NAME} {' '.join(args)}"),
        "invoke",
    )
    line = next((ln for ln in out.splitlines() if ln.strip().startswith("{")), "")
    if not line:
        raise DeviceDispatchError("invoke", 0, f"runner produced no JSON status:\n{out}")
    status = _json.loads(line)
    if status.get("run_id") != run_id or status.get("build_id") != build_id:
        raise DeviceDispatchError(
            "invoke", 0, f"status identifies a different run: {status}"
        )

    # Delete the local target BEFORE pulling: a failed pull must not leave a
    # previous run's file to be read as this run's result.
    local_out.unlink(missing_ok=True)
    _sh(_adb(cfg, "pull", f"{remote}/out0.bin", str(local_out)), "pull-out")
    if not local_out.is_file():
        raise DeviceDispatchError("pull", 0, f"{local_out} missing after pull")
    got = local_out.stat().st_size
    if got != out_bytes:
        raise DeviceDispatchError(
            "pull", 0, f"pulled {got} bytes, declared {out_bytes}"
        )
    return RunResult(
        rpc_rc=int(status["rpc_rc"]),
        output_path=local_out,
        output_bytes=int(status["output_bytes"]),
        build_id=build_id,
        run_id=run_id,
        remote_dir=remote,
        status=status,
    )
