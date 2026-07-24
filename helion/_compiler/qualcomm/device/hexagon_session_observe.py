"""Phase F-A4.5: the session-portable telemetry observation contract.

ONE named, host-side observation contract implemented by BOTH the real
``ResidentSession`` (production, ``hexagon_runner.py``) and the in-process
faithful runner models the tests use as a FakeSession. It exists so that
``run_mlp_two_arm_soak`` can drive a PLAIN ``ResidentSession`` and read window
op-counts from ACTUAL request events, instead of reaching for a ``.ops`` list
attribute that only the in-process fakes ever had (the F-B5.7 reproducibility
seam that forced a B-authored op-recording ``ResidentSession`` subclass).

Design constraints honored here:

* **Host-side only.** The observer is a plain in-process list of op names
  appended on the session's real ``_request`` path. It adds NO runner op, NO
  control-protocol field, and NO ABI surface -- the DSP never sees it.
* **Counts derive from request EVENTS.** ``RequestEventLog`` records the op of
  every request the session actually issues, in order. Window boundaries are
  event indices (``mark()``), so an in-window count is a slice count of real
  events -- never a fabricated or attribute-scraped number.
* **Same hook, both sessions.** ``record_request_event`` is defined ONCE on the
  mixin; ``ResidentSession`` and every FakeSession inherit the identical method
  object, so there is a single contract, not two parallel ones.
* **Absence is loud.** A session that does not implement this contract is not
  silently treated as "zero activity"; the driver refuses it (see
  ``resident_mlp_driver._require_observation``).
"""
from __future__ import annotations

# The single canonical name of the observation contract + the shared hook. The
# driver echoes these in its telemetry report; the tests assert both sessions
# expose exactly this hook.
OBSERVATION_CONTRACT_NAME = "resident_request_event_log_v1"
OBSERVATION_HOOK_NAME = "record_request_event"


class RequestEventLog:
    """An ordered, in-process log of the op name of every session request.

    The log is the SOURCE OF TRUTH for op counts. A window is a half-open span
    ``[arm, disarm)`` of event indices; an in-window op count is the number of
    matching events in that slice. Nothing here fabricates a count -- an op that
    never happened simply does not appear, and its count is a real ``0`` from an
    empty slice, distinct from the driver's refusal when the whole contract is
    absent.
    """

    def __init__(self) -> None:
        self._events: list[str] = []

    def record(self, op: str) -> None:
        """Append one real request event (the op name)."""
        self._events.append(str(op))

    def total(self) -> int:
        """Total number of request events observed so far."""
        return len(self._events)

    def distinct_ops(self) -> list[str]:
        """The set of op names ever recorded, in deterministic sorted order."""
        return sorted(set(self._events))

    def mark(self) -> int:
        """A window boundary: the current event count (a monotone index)."""
        return len(self._events)

    def count(self, op: str, start: int = 0, end: int | None = None) -> int:
        """Count events equal to ``op`` in the half-open span ``[start, end)``.

        ``start``/``end`` are event indices as returned by :meth:`mark`. An
        omitted ``end`` means "up to now".
        """
        stop = self.total() if end is None else end
        if start < 0 or stop < start or stop > self.total():
            raise ValueError(
                f"illegal event span [{start}, {stop}) over {self.total()} "
                "events (need 0 <= start <= end <= total)")
        return self._events[start:stop].count(str(op))


class ObservableSessionMixin:
    """The ONE named observation contract. Mixed into BOTH ``ResidentSession``
    and the FakeSession runner models so a single ``record_request_event`` hook
    is shared by both.

    A class that mixes this in MUST call :meth:`_init_observation` in its
    ``__init__`` and :meth:`record_request_event` at the top of its real
    ``_request`` path, passing the op name of the request being issued.
    """

    OBSERVATION_CONTRACT = OBSERVATION_CONTRACT_NAME

    def _init_observation(self) -> None:
        """Create the request-event log. Call once from ``__init__``."""
        self._event_log = RequestEventLog()

    def record_request_event(self, op: str) -> None:
        """Record one real request event. THE shared hook, defined once."""
        self._event_log.record(op)

    @property
    def event_log(self) -> RequestEventLog:
        """The ordered request-event log backing every observed count."""
        return self._event_log


class FakeSession(ObservableSessionMixin):
    """The canonical role name for an in-process, host-side FakeSession.

    F-A4.5 defines ONE observation contract implemented by two roles: the real
    ``ResidentSession`` (production, ``hexagon_runner.py``) and an in-process
    FakeSession the tests drive. The concrete in-process runner models
    (``_MLPResidentRunnerModel`` and friends) are PRIVATE test classes, so the
    telemetry evidence bundle cannot name the fake role from a running
    instance's private ``type(session).__name__`` without smuggling that private
    name into the contract's implementer set.

    This class is that canonical role: a stable, importable base whose
    ``record_request_event`` IS the mixin's single shared hook object, so the
    evidence bundle can derive ``implemented_by`` from the two canonical role
    CLASS objects (``FakeSession`` + ``ResidentSession``) by mixin + hook
    identity -- never from whichever instance happens to be driven. It adds NO
    runner op, NO protocol field, and NO ABI surface; it is host-side only. The
    in-process runner models subclass ``ObservableSessionMixin`` (the shared
    hook), so they satisfy the same contract this role names.
    """
