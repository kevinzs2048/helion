"""Phase F-A2: wire the F-A1 dispatcher to a REAL resident session + a
chain-window control-boundary guard.

F-A0 built the residency contract, F-A1 the PyTorch dispatcher, and both proved
their dataflow against a fake session that keeps "device memory" in a host
bytearray. This module is the seam that binds the SAME dispatcher to the real
transport (:class:`ResidentSession` -> :class:`HexagonDeviceContext` ->
:class:`HexagonDeviceModule`), and the guard that makes "no adb in the hot path"
a checkable fact rather than a claim.

Two pieces:

* :func:`open_resident_module` -- the production factory. It opens a real
  ``ResidentSession`` (adb deploy + launch, which is legitimate and happens
  BEFORE any chain), verifies the runner advertises the resident-tensor ABI, and
  returns a :class:`HexagonDeviceModule`. The dispatcher does not change: the
  fake session was only ever a test double for this.

* :class:`ChainWindowGuard` -- the control-boundary. The whole point of Phase F
  is that between the genuine input (one H2D) and the genuine output (one D2H)
  the tensor never leaves the device, so no NEW adb subprocess -- no push, pull,
  shell, or re-launch -- may happen inside that window. The resident ops travel
  on the session's already-open stdin/stdout, so a correct chain spawns nothing;
  the guard turns "spawns nothing" into an assertion by intercepting every adb
  subprocess the transport could spawn while the window is open, and records the
  boundary (open/close request ids) as evidence.

The guard is deliberately board-free testable: it intercepts at the
``hexagon_runner`` module's ``subprocess`` reference, which every adb call in the
transport goes through, so a test drives it with a fake session and asserts the
count is zero without a board.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field

from . import hexagon_runner
from .hexagon_device_tensor import HexagonDeviceContext
from .hexagon_torch import HexagonDeviceModule
from ..hexagon_device import DeviceDispatchError


class ChainWindowViolation(DeviceDispatchError):
    """An adb subprocess was spawned inside an open chain window.

    Between the genuine H2D and the genuine D2H nothing may touch adb: the
    resident ops ride the session's open pipe, and a push/pull/shell/re-launch in
    that window means a tensor is being moved by a path residency was built to
    remove. Fail loud -- a silent adb in the hot path is exactly the Phase E
    regression (0.07 tok/s) this phase exists to kill.
    """

    def __init__(self, detail: str) -> None:
        super().__init__("chain-window", 0, detail)


@dataclass
class ChainWindowGuard:
    """Forbid and count adb subprocess spawns while a chain window is open.

    The guard patches the ``subprocess`` the transport uses (``hexagon_runner``'s
    module reference, through which ``_sh``/``_adb``/``Popen``/``run`` all go) for
    the duration of the window. A spawn attempt while open raises
    :class:`ChainWindowViolation`; outside the window the real ``subprocess`` is
    restored, so deploy and launch -- which are legitimate and happen before the
    chain -- are untouched.

    The boundary is evidence: ``opened_at`` / ``closed_at`` record the session
    request ids that bracket the window, and ``adb_in_window`` is the count a
    conforming chain keeps at zero.
    """

    _real_subprocess: object | None = field(default=None, init=False, repr=False)
    _open: bool = field(default=False, init=False)
    opened_at: int | None = field(default=None, init=False)
    closed_at: int | None = field(default=None, init=False)
    adb_in_window: int = field(default=0, init=False)

    @property
    def is_open(self) -> bool:
        return self._open

    def _forbidding_subprocess(self):
        """A stand-in for the ``subprocess`` module that refuses to spawn.

        Only ``run`` and ``Popen`` are guarded -- they are the only ways the
        transport starts an adb process. Any other attribute (constants like
        ``PIPE``) passes through to the real module so nothing else breaks.
        """
        guard = self
        real = self._real_subprocess

        class _NoSpawn:
            def __getattr__(self, name):
                if name in ("run", "Popen"):
                    def _blocked(*args, **kwargs):
                        guard.adb_in_window += 1
                        cmd = args[0] if args else kwargs.get("args")
                        raise ChainWindowViolation(
                            f"adb subprocess spawned inside the chain window "
                            f"(between H2D and D2H): {cmd!r}. The resident ops "
                            "ride the open session pipe; a push/pull/shell here "
                            "moves a tensor by a path residency removed.")
                    return _blocked
                return getattr(real, name)

        return _NoSpawn()

    def open(self, at_request_id: int | None = None) -> None:
        """Open the window; adb spawns from here until :meth:`close` fail loud."""
        if self._open:
            raise ChainWindowViolation("chain window already open")
        self._real_subprocess = hexagon_runner.subprocess
        hexagon_runner.subprocess = self._forbidding_subprocess()
        self._open = True
        self.opened_at = at_request_id

    def close(self, at_request_id: int | None = None) -> None:
        """Close the window and restore real adb. Idempotent-safe on double close.

        The real ``subprocess`` is restored no matter what, so a failure inside
        the window can never leave adb permanently blocked for later deploys.
        """
        if not self._open:
            return
        hexagon_runner.subprocess = self._real_subprocess
        self._real_subprocess = None
        self._open = False
        self.closed_at = at_request_id

    def __enter__(self) -> "ChainWindowGuard":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def boundary(self) -> dict[str, object]:
        """The window boundary as evidence: ids that bracket it, adb count."""
        return {
            "opened_at": self.opened_at,
            "closed_at": self.closed_at,
            "adb_in_window": self.adb_in_window,
        }


def open_resident_module(session, request_timeout: float = 60.0,
                         ) -> HexagonDeviceModule:
    """Build a real :class:`HexagonDeviceModule` over an OPEN resident session.

    The production factory: given a ``ResidentSession`` (or anything satisfying
    the same ``ready`` + ``_request`` contract), it constructs the residency
    context and the dispatcher's module. The session must already be open -- adb
    deploy and launch are legitimate and happen before any chain, never inside
    one -- and it must advertise the resident-tensor ABI, which the context
    checks up front so an old runner fails loud rather than on the first
    ``buffer_alloc``.

    The dispatcher itself is unchanged from F-A1: the fake session was only ever
    a stand-in for exactly this object.
    """
    if not session.ready:
        raise DeviceDispatchError(
            "session", 0,
            "resident session is not open; call session.open() before building "
            "the device module (adb deploy/launch happens there, before any "
            "chain -- never inside the chain window)")
    ctx = HexagonDeviceContext(session, request_timeout=request_timeout)
    return HexagonDeviceModule(ctx)
