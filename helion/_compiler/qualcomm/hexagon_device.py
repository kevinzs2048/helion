"""Device-dispatch orchestration for the Qualcomm fast (microkernel) path.

The launcher's production path builds the device-side artifact, deploys it, runs
an on-device dispatcher, and reads results back. Every step's return code is
checked and fails LOUD with the code (M4 note 3): a deployment-layer failure
surfaces at the deployment layer, so the numerical anchor stays reserved for
"all checks passed but the result is still wrong" -- the anchor's proper job.
Its capture log is a defense-completion work order, not the first line.

Paths are environment-configured (no board specifics hard-coded), so the module
is import-clean and its orchestration logic is unit-testable without a device.
The actual build/deploy/dispatch runs only when invoked with a live device.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass

from ... import exc
from .device import abi
from .device.abi import MarshalSpec as MarshalSpec  # re-export: ABI v1 owns it


class DeviceDispatchError(exc.BackendUnsupported):
    """A deployment-layer step failed loud (build / deploy / dispatch / readback)."""

    def __init__(self, step: str, returncode: int, detail: str) -> None:
        # Keep enough detail to diagnose: the deployment layer's whole job is
        # to report its OWN failure, and a truncated message (200 chars used to
        # cut off exactly the linker/loader line that named the cause) pushes the
        # diagnosis back onto the numerical anchor -- the thing this class exists
        # to protect. `detail` keeps the untruncated text for callers.
        super().__init__(
            "qualcomm",
            f"device dispatch [{step}] failed rc={returncode}: {detail[:2000]}",
        )
        self.step = step
        self.returncode = returncode
        self.detail = detail


class SessionInvalidatedError(DeviceDispatchError):
    """A resident session's invoke failed because the session died mid-life.

    A resident session (open once, invoke per token) is the first lifecycle-
    bearing runtime state on this backend, and it adds two failure forms a
    stateless open/close-per-call never had:

    * mid-life death (device restart / PD crash): the next invoke's rc differs
      from "never opened" -- this error carries that semantics so the caller can
      distinguish ``recoverable`` (retry == reopen the session) from a permanent
      dispatch failure (retry is pointless). First version does NOT auto-reconnect
      -- it fails loud with the distinction so the layer above decides.
    * leaked handles: a resident session that is never closed leaks a PD handle,
      which ACCUMULATES on the device (open starts failing after dozens of runs
      -- the classic leak symptom). The session owner MUST close explicitly (a
      context manager / finalizer); a leak must never be silent.
    """

    recoverable = True  # retry means "reopen the session", not "give up"


@dataclass(frozen=True)
class DeviceConfig:
    """Environment-configured paths for the device toolchain + transport."""

    sdk_root: str
    adb: str
    device: str
    remote_dir: str

    @classmethod
    def from_env(cls) -> "DeviceConfig":
        """Resolve from env vars; a missing required var fails loud, not silent."""
        missing = [
            v
            for v in ("HEXAGON_SDK_ROOT", "HELION_HEXAGON_ADB", "HELION_HEXAGON_DEVICE")
            if not os.environ.get(v)
        ]
        if missing:
            raise exc.BackendUnsupported(
                "qualcomm",
                f"device dispatch needs env vars: {missing} (production/fast path)",
            )
        return cls(
            sdk_root=os.environ["HEXAGON_SDK_ROOT"],
            adb=os.environ["HELION_HEXAGON_ADB"],
            device=os.environ["HELION_HEXAGON_DEVICE"],
            remote_dir=os.environ.get(
                "HELION_HEXAGON_REMOTE_DIR", "/data/local/tmp/helion"
            ),
        )


def assert_abi_version(host_version: int, skel_version: int) -> None:
    """Fail loud BEFORE dispatch if host and skel disagree on the wire ABI.

    A version skew is the one failure that can make every downstream check pass
    while the bytes mean something else entirely, so it is checked at the call
    boundary rather than inferred from wrong numbers later.
    """
    if host_version != skel_version:
        raise DeviceDispatchError(
            "abi",
            abi.HEX_ERR_ABI_VERSION,
            f"ABI version mismatch: host={host_version} skel={skel_version}; "
            "rebuild the skel (qaic + wrapper) for this ABI version",
        )


def assert_marshaling(specs: list[MarshalSpec]) -> None:
    """Fail loud at the CALL SITE if a buffer's wire length disagrees with the
    dtype/shape it claims to carry.

    ABI v1 marshals in BYTES for every dtype, so the old "float units" pit is
    gone by construction. What remains -- and what this closes -- is the family
    it belonged to: a length that is element-counted for a multi-byte dtype, an
    int4 length that forgot two nibbles share a byte, or an output length left
    at 0 so the kernel's write is never copied back (silent zeros). All are
    marshaling-layer bugs; catching them here keeps the numerical anchor
    reserved for actual numerical wrongness. Run in BOTH verify and production
    -- it is correctness, not a debug aid.
    """
    for s in specs:
        if s.dtype not in abi.DTYPE_BITS:
            raise DeviceDispatchError(
                "marshal", 0, f"{s.name}: unknown ABI dtype {s.dtype!r}"
            )
        multiple = abi.DTYPE_BYTE_MULTIPLE[s.dtype]
        if s.wire_bytes % multiple != 0:
            raise DeviceDispatchError(
                "marshal",
                0,
                f"{s.name}: wire_bytes={s.wire_bytes} is not a multiple of "
                f"{multiple} required by dtype {s.dtype}",
            )
        expected = abi.wire_bytes_for(s.dtype, s.numel)
        if s.wire_bytes != expected:
            hint = (
                "a 0-length output is never copied back -> silent zeros"
                if s.writes and s.wire_bytes == 0 and s.numel > 0
                else (
                    "looks like an ELEMENT count was passed where BYTES belong"
                    if s.wire_bytes == s.numel and expected != s.numel
                    else "the kernel reads/writes past the marshaled region"
                )
            )
            raise DeviceDispatchError(
                "marshal",
                0,
                f"{s.name}: wire_bytes={s.wire_bytes} != {expected} "
                f"(= {s.numel} x {s.dtype}); {hint}",
            )


def run_checked(cmd: str, step: str) -> str:
    """Run a shell step; non-zero rc fails loud with the code (note 3).

    The whole point: the deployment layer reports its own failures, so a build
    or transport error never leaks downstream to be caught (much later, much
    more confusingly) by the numerical anchor.
    """
    r = subprocess.run(
        cmd, shell=True, capture_output=True, text=True, executable="/bin/bash"
    )
    if r.returncode != 0:
        raise DeviceDispatchError(step, r.returncode, r.stderr or r.stdout)
    return r.stdout
