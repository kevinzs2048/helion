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


class DeviceDispatchError(exc.BackendUnsupported):
    """A deployment-layer step failed loud (build / deploy / dispatch / readback)."""

    def __init__(self, step: str, returncode: int, detail: str) -> None:
        super().__init__(
            "qualcomm",
            f"device dispatch [{step}] failed rc={returncode}: {detail[:200]}",
        )
        self.step = step
        self.returncode = returncode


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


@dataclass(frozen=True)
class MarshalSpec:
    """One dispatch buffer's declared marshaling contract.

    ``float_units`` is the length passed to the remote call (the transport
    marshals in float units, NOT bytes -- the recurring pit). ``kernel_bytes``
    is what the kernel actually reads/writes. ``writes`` marks an output buffer.
    """

    name: str
    float_units: int
    kernel_bytes: int
    writes: bool


def assert_marshaling(specs: list[MarshalSpec]) -> None:
    """Fail loud at the CALL SITE if any buffer's marshaled length disagrees
    with what the kernel reads/writes.

    This closes -- structurally, at the marshaling layer -- the pit that has
    recurred N times: a length passed in the wrong unit (the transport marshals
    floats, kernels count bytes) or an output length left at 0 (so the kernel's
    write is never copied back, silently producing zeros). Both are marshaling-
    layer bugs; catching them here keeps the numerical anchor reserved for actual
    numerical wrongness, not deployment-layer failure leaking downstream. Run in
    BOTH verify and production -- it is correctness, not a debug aid.
    """
    for s in specs:
        if s.kernel_bytes % 4 != 0:
            raise DeviceDispatchError(
                "marshal",
                0,
                f"{s.name}: kernel_bytes={s.kernel_bytes} not a multiple of 4 "
                "(float marshaling unit); the byte<->float conversion is unsound",
            )
        expected_units = s.kernel_bytes // 4
        if s.float_units != expected_units:
            raise DeviceDispatchError(
                "marshal",
                0,
                f"{s.name}: marshaled float_units={s.float_units} != "
                f"{expected_units} (= kernel_bytes {s.kernel_bytes} / 4). A "
                + (
                    "0-length output is never copied back -> silent zeros"
                    if s.writes and s.float_units == 0
                    else "the kernel reads/writes past the marshaled region"
                ),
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
