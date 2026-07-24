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

import base64
import hashlib
import json
import os
import select
import subprocess
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from . import abi
from .hexagon_cross import CrossCompileError
from .hexagon_cross import _sha256_file
from .hexagon_cross import _sha256_text
from .hexagon_cross import device_dir
from .hexagon_session_observe import ObservableSessionMixin

RUNNER_NAME = "helion_runner"
# Version of the host<->runner JSON control protocol. SEPARATE from the wire ABI
# on purpose: the ABI is the DSP call signature, this is the process protocol,
# and they change for unrelated reasons. Bump when a field's MEANING changes or a
# required field is added/removed -- purely ADDITIVE optional fields do not need
# a bump, because every parser here ignores keys it does not know.
RUNNER_PROTOCOL_VERSION = 5
# v2: activation, activation scale and the output travel INLINE as base64 in the
# existing stdin/stdout JSON. That is a transport-semantics change, not a new
# optional field, so it is a version bump and the handshake requires an exact
# match -- there is no negotiated downgrade, because a host that quietly fell
# back to v1 would push files the runner never reads.
# v5: invoke_resident changed from the pointer-ABI call (helion_hexagon_run over
# allocation bases) to the FD+offset call (helion_hexagon_run_resident: each
# operand fd registered with fastrpc_mmap, addressed on the DSP as
# dsp_base + byte_offset). The reply now carries abi_path=fd_offset_dsp_map and
# the resolved fd/offset/generation/span; a v4 host reading a v5 reply would
# misreport the transport, so exact match, no downgrade.
# v4: the single resident slot becomes a BOUNDED LRU of many weights. That
# changes cache lifetime and the meaning of every hit/miss/eviction field, so a
# v3 host talking to a v4 runner would read a hit as proof its one previous put
# was still resident. Exact match, no downgrade.
# v3: the packed weight becomes RESIDENT -- `weight_put`/`weight_drop`, and an
# invoke that names an uploaded blob instead of carrying it. Same reasoning: a
# v2 host would re-send the blob every call and never drop it, so the versions
# cannot interoperate and must not try.
MAX_INLINE_BYTES = 4 * 1024 * 1024
# Largest reply line the runner may emit (base64 + JSON). Must match
# HELION_MAX_REPLY_BYTES in runner.cpp: the ceiling is DECLARED on both sides so
# that a large output fails loud, rather than being bounded by whatever the
# runner's stdout buffer happens to be.
MAX_REPLY_BYTES = 8 * 1024 * 1024
# Guard suffix the runner allocates after every rpcmem buffer. The RPC still
# receives the exact logical length; this is beyond it.
# Default resident weight cache. 128 MiB holds all 48 GPT-2 Q8 projections
# (~85 MB) with room to spare; overridable per session.
DEFAULT_WEIGHT_CACHE_BYTES = 128 * 1024 * 1024
RUNNER_CANARY_BYTES = 64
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


def _pack_format():
    """Imported lazily: `pack_format` is a sibling of this package's parent and
    importing it at module scope would make the device layer import the compiler
    layer just to name a constant."""
    from .. import pack_format

    return pack_format


def runner_fingerprint(tc: NdkToolchain, sdk_root: Path) -> dict[str, object]:
    d = device_dir()
    return {
        "abi_version": abi.ABI_VERSION,
        "runner_sha256": _sha256_file(d / "runner.cpp"),
        "stub_sha256": _sha256_file(d / "helion_hexagon_stub.c"),
        "abi_header_sha256": _sha256_file(d / "helion_hexagon_abi.h"),
        "pack_header_sha256": _sha256_file(d / "helion_pack_format.h"),
        # the runner links the blob validator now, so a validator change must
        # invalidate the runner binary like any other source change
        "blob_validator_sha256": _sha256_text(_pack_format().BLOB_CHECK_C),
        # F-A2.3: the runner links the DSP's pure-C descriptor packer/validator.
        # A change to either the source or the layout header must invalidate the
        # runner binary, same as any other linked source.
        "resident_c_sha256": _sha256_file(d / "helion_resident.c"),
        "resident_h_sha256": _sha256_file(d / "helion_resident.h"),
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
    # The runner validates an uploaded weight blob with the SAME validator the
    # DSP kernel uses, generated from the same Python source rather than copied.
    # A second implementation would drift, and the drift would show up as a blob
    # the runner accepts and the kernel rejects -- at whichever call happened to
    # use it, long after the upload that should have failed.
    hpk_c = workdir / "hpk_check.c"
    hpk_o = workdir / "hpk_check.o"
    hpk_c.write_text(_pack_format().BLOB_CHECK_C)
    # F-A2.3: the runner packs the operand descriptor with the SAME pure-C
    # packer the DSP resolver ships with (helion_resident.c), so the wire layout
    # is single-sourced -- a runner/DSP disagreement on the descriptor is a build
    # error, not a silent skew. Compiled as C (it is the DSP's C source) and
    # linked into the C++ runner via extern "C".
    res_o = workdir / "helion_resident.o"
    steps = [
        # stub as C -- it is C, and a C++ compiler mis-handles it
        [str(tc.cc), *RUNNER_CFLAGS, *inc, "-c", str(d / "helion_hexagon_stub.c"),
         "-o", str(stub_o)],
        [str(tc.cc), *RUNNER_CFLAGS, *inc, "-c", str(hpk_c), "-o", str(hpk_o)],
        [str(tc.cc), *RUNNER_CFLAGS, *inc, "-c", str(d / "helion_resident.c"),
         "-o", str(res_o)],
        [str(tc.cxx), *RUNNER_CFLAGS, "-std=c++17", *inc, "-c", str(d / "runner.cpp"),
         "-o", str(runner_o)],
        [str(tc.cxx), *RUNNER_LDFLAGS, str(runner_o), str(stub_o), str(hpk_o),
         str(res_o),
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
    hpk_o.unlink(missing_ok=True)
    res_o.unlink(missing_ok=True)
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


def invoke_us(status: dict[str, object]) -> float | None:
    """Device-side duration of the FastRPC call, or None if not reported.

    OPTIONAL by contract. It covers the ``helion_hexagon_run`` call only --
    monotonic clock, no build, no adb push/pull, no session open -- and an
    ordinary caller must work against a runner that does not report it. Reading
    it with ``status["invoke_us"]`` would make a perfectly good run raise.
    """
    v = status.get("invoke_us")
    return None if v is None else float(v)


def canary_ok(status: dict[str, object]) -> bool | None:
    """Whether every guard suffix survived the call; None if not reported."""
    v = status.get("canary_ok")
    return None if v is None else bool(v)


# `_sha256_text` is re-exported for callers that fingerprint generated sources.
__all__ = [
    "NdkToolchain",
    "RunnerBuild",
    "assert_aarch64_elf",
    "assert_runner_loadable",
    "build_runner",
    "canary_ok",
    "invoke_us",
    "runner_fingerprint",
    "_sha256_text",
]


# --- deploy + invoke (M4.2/M4.3) --------------------------------------------

@dataclass(frozen=True)
class ResidentWeight:
    """Marker: this input is ALREADY on the device -- send its name, not bytes.

    Passed in place of a path or a byte string. The runner refuses the call if
    the named blob is not resident rather than re-uploading it, because a
    fallback upload would turn a cache-key bug into a slow pass instead of a
    failure.
    """

    cache_id: str


@dataclass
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
    dump_io: Path | None = None,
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
    if dump_io is not None:
        args.append(f"--dump-io={remote}")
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
    if dump_io is not None:
        # Pull what the DEVICE holds after the call, so input immutability and
        # the guard suffix are checked against real post-call bytes rather than
        # against a boolean the runner reported about itself.
        dump_io.mkdir(parents=True, exist_ok=True)
        for name in ("in0", "in1", "in2", "out0"):
            dst = dump_io / f"{name}.post"
            dst.unlink(missing_ok=True)
            _sh(_adb(cfg, "pull", f"{remote}/{name}.post", str(dst)), f"pull-{name}")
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


# --- resident session (M4.5) -------------------------------------------------

class SessionState(str, Enum):
    """CREATED -> OPEN -> CLOSED, or -> INVALIDATED from anywhere.

    The transitions are enforced, not documented: a resident session is the
    first lifecycle-bearing state on this backend, and the two ways it goes
    wrong (using a dead session, and silently resurrecting one) are both
    invisible unless the state machine refuses them.
    """

    CREATED = "created"
    OPEN = "open"
    CLOSED = "closed"
    INVALIDATED = "invalidated"


class ResidentSession(ObservableSessionMixin):
    """One long-lived runner process holding one FastRPC domain handle.

    Opening a domain is expensive, so production wants it held across invokes.
    What that buys in latency it costs in failure modes, and those are handled
    explicitly here:

    * **No transparent restart.** A session that died stays dead. Re-opening
      under the same identity would let a caller believe state survived that did
      not -- so ``invoke`` on a CLOSED or INVALIDATED session raises locally,
      without touching the device.
    * **Protocol corruption invalidates.** Bad JSON, a wrong ``session_id`` or a
      non-monotonic ``request_id`` terminates the runner; the host sees EOF and
      marks the session INVALIDATED. Answering request N with request M's result
      is worse than failing.
    * **Neither an ABI error nor a kernel status invalidates.** They are two
      different things -- an ABI error (1000-1999) means the call was malformed
      and the kernel never ran; a kernel status (1-999) means it ran and
      reported an outcome -- but both are answers, not the transport's death,
      and the session stays usable either way. Only the transport dying takes
      the session with it, which is the distinction a caller needs to decide
      whether a retry is even meaningful.
    """

    def __init__(
        self,
        cfg,
        skel_so: Path,
        runner_bin: Path,
        build_id: str,
        session_id: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.skel_so = skel_so
        self.runner_bin = runner_bin
        self.build_id = build_id
        self.session_id = session_id or ("s" + uuid.uuid4().hex[:12])
        # F-A4.5.1: the production session carries the SAME host-side observation
        # contract as the FakeSession runner models -- one named event log, the
        # single shared `record_request_event` hook. Counts for the two-arm soak
        # window then derive from this session's REAL request events, so the soak
        # entry drives a plain ResidentSession (no B-authored recording subclass).
        self._init_observation()
        # Authoritative provenance: this session owns a real adb/FastRPC
        # transport to a live DSP, so a resident success it reports is a board
        # result and must carry the DSP-sourced FD+offset marker. An in-process
        # model does not set this, and cannot become the board by returning the
        # marker -- the host trusts the marker only on a session that IS the board.
        self.is_board = True
        self.state = SessionState.CREATED
        self.remote_dir = f"{cfg.remote_dir}/{build_id}/{self.session_id}"
        self.ready: dict[str, object] = {}
        self.stats: dict[str, object] = {}
        self._proc: subprocess.Popen[str] | None = None
        self._request_id = 0
        # cache id of the weight resident in the runner's rpcmem, or None.
        # Bound to THIS session object: when the runner dies the resident buffer
        # dies with it, and a new session must start out believing nothing is
        # cached rather than inheriting a predecessor's claim.
        # host_cache_id -> device-derived id, for everything this session holds.
        # A dict, not one value: as of v4 the device keeps a bounded LRU, and a
        # single field could only ever describe the last put.
        self.device_weights: dict[str, str] = {}
        self.last_put: dict[str, object] = {}
        self.last_cache_stats: dict[str, object] = {}
        # Explicit, and explicitly configurable. A compiled-in capacity would
        # make "how much fits" a property of the binary rather than of the
        # deployment.
        self.weight_cache_bytes = int(os.environ.get(
            "HELION_HEXAGON_WEIGHT_CACHE_BYTES", DEFAULT_WEIGHT_CACHE_BYTES))

    # -- state helpers --------------------------------------------------------
    def _require_open(self, what: str) -> None:
        from ..hexagon_device import SessionInvalidatedError

        if self.state is SessionState.OPEN:
            return
        if self.state is SessionState.INVALIDATED:
            raise SessionInvalidatedError(
                what, 0, f"session {self.session_id} is INVALIDATED; reopen explicitly"
            )
        raise SessionInvalidatedError(
            what, 0, f"session {self.session_id} is {self.state.value}, not open"
        )

    def _invalidate(self, why: str):
        from ..hexagon_device import SessionInvalidatedError

        self.state = SessionState.INVALIDATED
        # the runner is gone, so nothing is resident any more
        self.device_weights.clear()
        self.last_cache_stats = {}
        self._kill()
        return SessionInvalidatedError("session", 0, f"{self.session_id}: {why}")

    def _kill(self) -> None:
        """Kill the local adb client AND the remote runner.

        Killing the adb client does NOT terminate the process on the device --
        it keeps running, holding its FastRPC domain handle, and accumulates one
        orphan per timeout until the DSP refuses new sessions. This is why READY
        carries the runner's pid: it is the only handle the host has on the
        remote process once the pipe is gone.
        """
        if self._proc and self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait(timeout=10)
        pid = self.ready.get("pid")
        if pid:
            subprocess.run(
                _adb(self.cfg, "shell", f"kill -9 {int(pid)} 2>/dev/null; true"),
                capture_output=True,
                text=True,
            )
            self.ready = {**self.ready, "pid": 0}  # do not re-kill a reused pid

    # -- protocol -------------------------------------------------------------
    def _readline(self, timeout: float) -> str:
        """Read one protocol line, or invalidate on EOF/timeout."""
        assert self._proc is not None and self._proc.stdout is not None
        ready, _, _ = select.select([self._proc.stdout], [], [], timeout)
        if not ready:
            raise self._invalidate(f"no response within {timeout}s (runner killed)")
        line = self._proc.stdout.readline()
        if not line:
            raise self._invalidate("runner produced EOF (process died)")
        return line.strip()

    def _request(self, payload: dict[str, object], timeout: float) -> dict[str, object]:
        assert self._proc is not None and self._proc.stdin is not None
        # F-A4.5.1: record one real request event per request, at the SAME
        # timepoint as the FakeSession (top of `_request`, before the write), so
        # each request is recorded exactly once. Host-side only -- the recorded
        # op name is the payload's own `op`; nothing is added to the wire payload.
        self.record_request_event(payload["op"])
        self._request_id += 1
        payload = {
            **payload,
            "session_id": self.session_id,
            "request_id": self._request_id,
        }
        try:
            self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
            self._proc.stdin.flush()
        except BrokenPipeError as e:
            raise self._invalidate("stdin closed (runner died)") from e
        line = self._readline(timeout)
        try:
            resp = json.loads(line)
        except json.JSONDecodeError as e:
            raise self._invalidate(f"malformed response: {line[:120]}") from e
        # Out-of-order or foreign responses are corruption, not a retryable blip.
        if resp.get("session_id") != self.session_id:
            raise self._invalidate(f"response for another session: {resp}")
        if resp.get("request_id") != self._request_id:
            raise self._invalidate(
                f"response out of order: got {resp.get('request_id')}, "
                f"expected {self._request_id}"
            )
        return resp

    # -- lifecycle ------------------------------------------------------------
    def open(self, timeout: float = 60.0) -> dict[str, object]:
        from ..hexagon_device import DeviceDispatchError

        if self.state is not SessionState.CREATED:
            raise DeviceDispatchError(
                "session", 0, f"session may be opened once; state is {self.state.value}"
            )
        _sh(_adb(self.cfg, "shell", f"mkdir -p {self.remote_dir}"), "mkdir-session")
        _sh(_adb(self.cfg, "push", str(self.skel_so), f"{self.remote_dir}/"), "push-skel")
        _sh(_adb(self.cfg, "push", str(self.runner_bin), f"{self.remote_dir}/"), "push-runner")
        _sh(_adb(self.cfg, "shell", f"chmod 755 {self.remote_dir}/{RUNNER_NAME}"), "chmod")
        env = f"ADSP_LIBRARY_PATH={self.remote_dir} LD_LIBRARY_PATH={self.remote_dir}:/vendor/lib64"
        # `-T` disables PTY allocation. Measured in isolation on this board, a
        # 44 KB round trip costs 47,960 us through a PTY and 6,873 us without
        # one (7.0x) -- the line discipline does per-character work on a payload
        # that is already one line. It was NOT the cause of the warm wall clock
        # (that was the runner's stdout buffer), and turning it on alone moved
        # the end-to-end number very little; it is kept for the 7x on the
        # transfer itself and because a PTY may translate bytes in a stream this
        # protocol needs delivered verbatim.
        cmd = _adb(
            self.cfg,
            "shell", "-T",
            f"cd {self.remote_dir} && {env} ./{RUNNER_NAME} --resident "
            f"--session-id={self.session_id} --build-id={self.build_id} "
            f"--weight-cache-bytes={int(self.weight_cache_bytes)}",
        )
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
        )
        line = self._readline(timeout)
        self.ready = json.loads(line)
        got = self.ready.get("protocol_version")
        if got != RUNNER_PROTOCOL_VERSION:
            self._kill()
            raise DeviceDispatchError(
                "session", 0,
                f"runner control-protocol {got!r} != host {RUNNER_PROTOCOL_VERSION} "
                f"-- rebuild the runner (this is the JSON protocol, NOT the wire ABI)",
            )
        if self.ready.get("event") != "ready" or self.ready.get("session_id") != self.session_id:
            raise self._invalidate(f"bad READY: {line[:160]}")
        self.state = SessionState.OPEN
        return self.ready

    def put_weight(
        self, host_id: str, blob: bytes, layout: int, k: int, n: int,
        timeout: float = 120.0,
    ) -> str:
        """Upload a packed weight, keep it resident, return its DEVICE id.

        The digest is computed here and recomputed on the device over the bytes
        that actually arrived. Length alone would not catch the failure that
        matters -- a blob of the right size and the wrong content looks like a
        numerical bug afterwards, not a transport one.

        The returned id is the device's, derived from those bytes and from the
        header its validator accepted. ``host_id`` (the handle's cache id) is an
        identity claim about what the host *meant* to send; it is deliberately
        not what a later lookup matches on, because then a mislabelled blob
        would run instead of failing.

        ``device_weight`` is set only after the runner confirms the store, so a
        rejected upload cannot leave the host believing anything is resident.
        """
        from ..hexagon_device import DeviceDispatchError

        self._require_open("put_weight")
        if len(blob) > MAX_INLINE_BYTES:
            raise DeviceDispatchError(
                "args", 0,
                f"packed weight is {len(blob)} bytes, over the inline limit "
                f"{MAX_INLINE_BYTES}")
        digest = hashlib.sha256(blob).hexdigest()
        # dropped BEFORE the request: if this raises midway, nothing is assumed
        self.device_weights.pop(host_id, None)
        resp = self._request({
            "op": "weight_put", "host_id": host_id, "sha256": digest,
            "w_bytes": len(blob), "layout": int(layout), "w_K": int(k),
            "w_N": int(n),
            "w_b64": base64.b64encode(blob).decode("ascii"),
        }, timeout)
        if resp.get("stored") != 1:
            # a CONTENT rejection: the session is alive and nothing is resident
            raise DeviceDispatchError(
                "weight_put", int(resp.get("status") or 0),
                f"device rejected the packed weight: {resp.get('reject')} "
                f"status={resp.get('status')} (nothing is resident now)")
        if resp.get("sha256") != digest:
            raise self._invalidate(
                f"weight_put digest {resp.get('sha256')} != {digest}")
        did = resp.get("device_weight_id")
        if not isinstance(did, str) or not did:
            raise self._invalidate(f"weight_put returned no device id: {resp}")
        self.device_weights[host_id] = did
        self.last_put = resp
        self.last_cache_stats = {k: resp[k] for k in resp
                                 if str(k).startswith("cache_")}
        return did

    def drop_weight(self, device_id: str | None = None,
                    timeout: float = 30.0) -> dict[str, object]:
        """Drop one resident weight, or all of them. Idempotent on the device."""
        self._require_open("drop_weight")
        req: dict[str, object] = {"op": "weight_drop"}
        if device_id is not None:
            req["cache_id"] = device_id
        resp = self._request(req, timeout)
        if device_id is None:
            self.device_weights.clear()
        else:
            for k, v in list(self.device_weights.items()):
                if v == device_id:
                    self.device_weights.pop(k)
        self.last_cache_stats = {k: resp[k] for k in resp
                                 if str(k).startswith("cache_")}
        return resp

    def resident_device_id(self, host_id: str) -> str | None:
        """The device id this session holds for a host handle, if any."""
        return self.device_weights.get(host_id)

    def invoke(
        self,
        run_id: str,
        inputs: list[tuple[Path | None, int]],
        out_bytes: int,
        local_out: Path,
        abi_version: int = abi.ABI_VERSION,
        mode: int = 0,
        M: int = 0,
        N: int = 0,
        K: int = 0,
        eps: float = 0.0,
        timeout: float = 60.0,
        inline_out: bool = False,
    ) -> RunResult:
        from ..hexagon_device import DeviceDispatchError

        self._require_open("invoke")
        # An input given as BYTES travels inline; one given as a Path is pushed.
        # The run directory only exists for pushed/pulled files, so a fully
        # inline call creates no directory and spawns no adb process at all --
        # which is the entire point: the per-invocation adb cost (~18 ms each,
        # measured) dominated the call, not the bytes.
        # Pushed files go into the SESSION directory, which open() already
        # created, with the request id in the name. The old per-call `mkdir -p`
        # cost a full adb round trip (~35 ms measured) to create a directory
        # whose only purpose was to namespace files that a unique filename
        # namespaces just as well.
        rdir = self.remote_dir
        req: dict[str, object] = {
            "op": "invoke", "run_id": run_id, "abi": abi_version, "mode": mode,
            "M": M, "N": N, "K": K, "eps": int(eps),
            "out0": f"{rdir}/{run_id}_out0.bin", "out0_bytes": out_bytes,
        }
        for i, (src, nbytes) in enumerate(inputs):
            if nbytes > 0:
                if isinstance(src, ResidentWeight):
                    if src.cache_id not in self.device_weights.values():
                        raise DeviceDispatchError(
                            "args", 0,
                            f"in{i}: {src.cache_id} is not resident in this "
                            f"session ({len(self.device_weights)} weights held)")
                    req[f"in{i}_cache"] = src.cache_id
                elif isinstance(src, (bytes, bytearray)):
                    if len(src) != nbytes:
                        raise DeviceDispatchError(
                            "args", 0,
                            f"in{i}: declared {nbytes} bytes but got {len(src)}")
                    if nbytes > MAX_INLINE_BYTES:
                        raise DeviceDispatchError(
                            "args", 0,
                            f"in{i}: {nbytes} bytes exceeds the inline limit "
                            f"{MAX_INLINE_BYTES}")
                    req[f"in{i}_b64"] = base64.b64encode(bytes(src)).decode("ascii")
                elif src is None:
                    raise DeviceDispatchError("args", 0, f"in{i}: bytes>0 but no source")
                else:
                    _sh(_adb(self.cfg, "push", str(src),
                             f"{rdir}/{run_id}_in{i}.bin"), f"push-in{i}")
                    req[f"in{i}"] = f"{rdir}/{run_id}_in{i}.bin"
            req[f"in{i}_bytes"] = nbytes
        if inline_out:
            enc = (out_bytes + 2) // 3 * 4 + 1024
            if enc > MAX_REPLY_BYTES:
                raise DeviceDispatchError(
                    "args", 0,
                    f"out0 would encode to {enc} bytes, over the reply limit "
                    f"{MAX_REPLY_BYTES}; request it as a file instead")
            req["out0_inline"] = 1
        resp = self._request(req, timeout)

        out_inline_bytes: bytes | None = None
        if inline_out:
            b64 = resp.get("out0_b64")
            if not isinstance(b64, str):
                raise self._invalidate("inline output missing from the reply")
            try:
                out_inline_bytes = base64.b64decode(b64, validate=True)
            except Exception as e:
                raise self._invalidate(f"inline output is not valid base64: {e}")
            if len(out_inline_bytes) != out_bytes:
                # a short decode accepted here becomes wrong numbers later
                raise self._invalidate(
                    f"inline output decoded {len(out_inline_bytes)} bytes, "
                    f"declared {out_bytes}")
        else:
            local_out.unlink(missing_ok=True)  # never read a previous run's file
            _sh(_adb(self.cfg, "pull", f"{rdir}/{run_id}_out0.bin", str(local_out)),
                "pull-out")
            got = local_out.stat().st_size
            if got != out_bytes:
                raise DeviceDispatchError(
                    "pull", 0, f"pulled {got}, declared {out_bytes}")
        result = RunResult(
            rpc_rc=int(resp["rpc_rc"]), output_path=local_out,
            output_bytes=int(resp["output_bytes"]), build_id=self.build_id,
            run_id=run_id, remote_dir=rdir, status=resp,
        )
        result.inline_output = out_inline_bytes
        return result

    def close(self, timeout: float = 30.0) -> dict[str, object]:
        """Close once for real; a second close is an idempotent local no-op.

        The no-op must not create a new handle -- "close twice" is a caller bug
        worth tolerating, "reopen on close" is a leak worth refusing.
        """
        if self.state in (SessionState.CLOSED, SessionState.INVALIDATED):
            return self.stats
        self._require_open("close")
        try:
            self.stats = self._request({"op": "close"}, timeout)
        finally:
            self._kill()
            self.state = SessionState.CLOSED
        return self.stats

    def kill_runner(self) -> None:
        """Test hook: simulate mid-life death. The session is NOT invalidated
        here -- the next invoke must be what discovers it, which is the whole
        behaviour under test."""
        self._kill()

    def stderr_text(self) -> str:
        """Diagnostics from a runner that has EXITED. Empty while it is alive.

        ``read()`` on the pipe of a live process blocks until EOF, so calling
        this on a running session would hang the caller forever -- which is
        exactly what happened once a rejection stopped implying death: v2's
        failures all killed the runner, so the read always hit EOF, and v3's
        content rejections keep the session alive by design. A diagnostic helper
        that can deadlock the thing it is diagnosing is worse than no helper, so
        it reports nothing rather than waiting; a live runner's reason for
        refusing is in its JSON reply, not on stderr.
        """
        if self._proc and self._proc.stderr and self._proc.poll() is not None:
            try:
                return self._proc.stderr.read() or ""
            except ValueError:
                return ""
        return ""

    def __enter__(self) -> "ResidentSession":
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        if self.state is SessionState.OPEN:
            self.close()
        else:
            self._kill()
