"""A bounded, LRU session pool for the compiler-device JIT runtime.

B2.2b proved PATH_FAST on silicon but exposed a runtime limit: the board tops out
near ten concurrent FastRPC sessions, and the JIT runner held one resident
session per artifact with no bound. The B2.2b board driver only got through by
manually closing one-shot sessions -- fine for a test, not a backend contract.

This module is that contract. One pool, owned by the compiler device runtime and
shared by every shape-specialized kernel, with:

* an explicit capacity (default 4, well under the board's ~10 domain ceiling),
  configured on construction and never inferred from a test driver;
* an LRU eviction policy keyed on (device, remote root, ABI, build id, path,
  arch) -- a miss on a full pool closes the least-recently-used session that is
  not currently in use, then opens the new one;
* a per-entry lease (refcount): a session being invoked is never evicted or
  closed. If the pool is full and every session is leased, the request fails
  loud with ``SessionCapacityError`` rather than exceeding capacity or killing an
  active session;
* short critical sections -- the global lock is held only for map bookkeeping.
  The slow work (opening a session = adb push + spawn; closing = kill) happens
  outside the lock, so one kernel's open never blocks another's on the lock. Two
  threads racing for the SAME build coordinate through a per-key opening latch so
  exactly one session is opened;
* immediate removal of a session that dies: an invalidated entry leaves the pool
  at once and is never returned as a cache hit. The build cache is separate, so a
  reopened session is a build-cache HIT with a session-cache MISS.

The pool is duck-typed over the session: it needs ``.state`` (an
``hr.SessionState``), ``.session_id`` and ``.close()``. Nothing here knows how a
session talks to the device, which is what lets the host state-machine tests
drive it with fakes.
"""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ... import exc
from .device import hexagon_runner as hr

if TYPE_CHECKING:
    from collections.abc import Callable

DEFAULT_SESSION_CAPACITY = 4


class SessionCapacityError(exc.BackendUnsupported):
    """The pool is full and every session is in use.

    Fail-loud on purpose: exceeding the capacity would risk the board's domain
    ceiling, and evicting an in-flight session would corrupt a live invoke. The
    caller must retry after some lease is released, or raise the capacity.
    """

    def __init__(self, capacity: int, build_id: str) -> None:
        super().__init__(
            "qualcomm",
            f"device JIT session pool full: all {capacity} sessions are active, "
            f"cannot open one for build {build_id}")
        self.capacity = capacity


def pool_key(device: str, remote_root: str, abi_version: int, build_id: str,
             path: str, arch: str) -> str:
    """Canonical pool key. Every field that distinguishes one session's device
    identity from another's is in it -- so two builds that agree on all of them
    would (correctly) share a session, and any disagreement forces a new one."""
    return "|".join([device, remote_root, str(abi_version), build_id, path, arch])


@dataclass
class _Entry:
    key: str
    session: object          # duck-typed: .state, .session_id, .close()
    build_id: str
    lease: int = 0


@dataclass(frozen=True)
class Acquisition:
    """The result of an ``acquire``: a LEASED entry plus what happened.

    The caller MUST ``release`` it (a ``with pool.leased(...)`` does this). While
    leased, the entry cannot be evicted or closed by another thread.
    """

    entry: _Entry
    hit: bool
    evicted_build_id: str | None
    live_sessions: int
    active_sessions: int

    @property
    def session(self) -> object:
        return self.entry.session


class SessionPool:
    """A capacity-bounded LRU pool of resident sessions.

    Thread-safe. The global lock guards only the map and counters; opening and
    closing sessions -- the slow, device-touching operations -- run outside it.
    """

    def __init__(self, capacity: int = DEFAULT_SESSION_CAPACITY) -> None:
        if capacity < 1:
            raise ValueError(f"session pool capacity must be >= 1, got {capacity}")
        self.capacity = capacity
        self.pool_id = "pool" + uuid.uuid4().hex[:10]
        self._entries: OrderedDict[str, _Entry] = OrderedDict()  # front = LRU
        self._opening: set[str] = set()
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._closed = False
        self.stats = {"hits": 0, "misses": 0, "evictions": 0,
                      "capacity_errors": 0, "opened": 0, "closed": 0}

    # -- introspection (all under the lock) --------------------------------
    def live_sessions(self) -> int:
        with self._lock:
            return len(self._entries)

    def active_sessions(self) -> int:
        with self._lock:
            return sum(1 for e in self._entries.values() if e.lease > 0)

    def build_ids(self) -> list[str]:
        with self._lock:
            return [e.build_id for e in self._entries.values()]

    def _is_open(self, session: object) -> bool:
        return getattr(session, "state", None) is hr.SessionState.OPEN

    # -- the core operation -------------------------------------------------
    def acquire(self, key: str, build_id: str,
                open_fn: Callable[[], object]) -> Acquisition:
        """Get a leased session for ``key``, opening or evicting as needed."""
        self._lock.acquire()
        try:
            if self._closed:
                raise DevicePoolClosedError()
            while True:
                e = self._entries.get(key)
                if e is not None and self._is_open(e.session):
                    self._entries.move_to_end(key)      # -> MRU
                    e.lease += 1
                    self.stats["hits"] += 1
                    return self._acq(e, hit=True, evicted=None)
                if e is not None:
                    # CLOSED / INVALIDATED: never a hit, drop it now
                    self._entries.pop(key, None)
                if key in self._opening:
                    # another thread is opening THIS build; wait for it rather
                    # than open a duplicate session
                    self._cv.wait()
                    continue
                self._opening.add(key)
                break
            # decide eviction while still holding the lock (fast)
            try:
                victim = self._reserve_locked(build_id)
            except BaseException:
                self._opening.discard(key)
                self._cv.notify_all()
                raise
            evicted_build = victim.build_id if victim is not None else None
        finally:
            self._lock.release()

        # slow, device-touching work happens WITHOUT the global lock
        try:
            if victim is not None:
                self._close_quietly(victim.session)
            session = open_fn()
        except BaseException:
            with self._lock:
                self._opening.discard(key)
                self._cv.notify_all()
            raise

        with self._lock:
            entry = _Entry(key=key, session=session, build_id=build_id, lease=1)
            self._entries[key] = entry                  # inserted at MRU
            self._opening.discard(key)
            self._cv.notify_all()
            self.stats["misses"] += 1
            self.stats["opened"] += 1
            return self._acq(entry, hit=False, evicted=evicted_build)

    def _acq(self, entry: _Entry, *, hit: bool,
             evicted: str | None) -> Acquisition:
        return Acquisition(
            entry=entry, hit=hit, evicted_build_id=evicted,
            live_sessions=len(self._entries),
            active_sessions=sum(1 for e in self._entries.values()
                                if e.lease > 0))

    def _reserve_locked(self, build_id: str) -> _Entry | None:
        """Ensure there is room for one more session. Returns an evicted entry
        (already removed from the map, to be closed by the caller OUTSIDE the
        lock) or None if there was already room. Raises if full and all active.
        """
        committed = len(self._entries) + len(self._opening)  # opening incl. self
        if committed <= self.capacity:
            return None
        for k, e in list(self._entries.items()):            # LRU first
            if e.lease == 0:
                self._entries.pop(k)
                self.stats["evictions"] += 1
                return e
        self.stats["capacity_errors"] += 1
        raise SessionCapacityError(self.capacity, build_id)

    def release(self, entry: _Entry) -> None:
        """Drop one lease. Never closes the session -- eviction does that."""
        with self._lock:
            if entry.lease > 0:
                entry.lease -= 1
            self._cv.notify_all()

    def invalidate(self, entry: _Entry) -> None:
        """Remove a dead entry from the pool immediately.

        Called after a session dies mid-invoke. The map no longer references it,
        so it can never be returned as a hit; the caller still fails loud for the
        current call.
        """
        with self._lock:
            cur = self._entries.get(entry.key)
            if cur is entry:
                self._entries.pop(entry.key, None)
            self._cv.notify_all()

    def evict_build(self, build_id: str) -> bool:
        """Close and remove the (single) entry for a build id, if idle.

        The B2.3 board driver's kill test uses this to prove a single eviction
        removes exactly one entry and leaves the rest usable. Returns True if an
        idle entry was removed. Never touches an active (leased) session."""
        with self._lock:
            target = None
            for e in self._entries.values():
                if e.build_id == build_id and e.lease == 0:
                    target = e
                    break
            if target is None:
                return False
            self._entries.pop(target.key, None)
        self._close_quietly(target.session)
        return True

    def _close_quietly(self, session: object) -> None:
        try:
            session.close()
        except Exception:                                # pragma: no cover
            pass
        finally:
            with self._lock:
                self.stats["closed"] += 1

    def close_all(self) -> None:
        """Close every session and mark the pool closed. Idempotent: a second
        call opens no handle and closes nothing."""
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
            self._closed = True
        for e in entries:
            self._close_quietly(e.session)


class DevicePoolClosedError(exc.BackendUnsupported):
    """A pool that has been ``close_all``-ed cannot acquire again."""

    def __init__(self) -> None:
        super().__init__("qualcomm",
                         "device JIT session pool is closed; open a new runtime")
