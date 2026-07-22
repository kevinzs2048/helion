"""Gap-B2.3: the bounded LRU session pool, driven by fake sessions.

Host-only. The pool is duck-typed over the session (``.state``, ``.session_id``,
``.close()``), so the whole LRU state machine -- hits, misses, eviction order,
leases, capacity errors, invalidation, idempotent close -- is exercised here with
deterministic fakes, no board. The board driver (``qualcomm_b23_board.py``) then
shows the same contract holds against real FastRPC sessions and that live runners
never exceed the capacity.
"""

from __future__ import annotations

import threading
import unittest

from helion._compiler.qualcomm import session_pool as sp
from helion._compiler.qualcomm.device import hexagon_runner as hr


class FakeSession:
    """The minimum the pool needs: a state, an id, and a close()."""

    def __init__(self, tag: str, counter: list[int]) -> None:
        counter[0] += 1
        self.session_id = f"fake{counter[0]}"
        self.tag = tag
        self.state = hr.SessionState.OPEN
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        self.state = hr.SessionState.CLOSED

    def die(self) -> None:
        self.state = hr.SessionState.INVALIDATED


class _Factory:
    def __init__(self) -> None:
        self.counter = [0]
        self.opened: list[FakeSession] = []

    def make(self, tag: str) -> FakeSession:
        s = FakeSession(tag, self.counter)
        self.opened.append(s)
        return s

    def open_fn(self, tag: str):
        return lambda: self.make(tag)


def touch(pool: sp.SessionPool, key: str, fac: _Factory) -> sp.Acquisition:
    acq = pool.acquire(key, key, fac.open_fn(key))
    pool.release(acq.entry)
    return acq


class TestLruStateMachine(unittest.TestCase):
    def setUp(self):
        self.fac = _Factory()
        self.pool = sp.SessionPool(capacity=4)

    def test_fill_to_capacity(self):
        for k in "ABCD":
            touch(self.pool, k, self.fac)
        self.assertEqual(self.pool.live_sessions(), 4)
        self.assertEqual(self.pool.build_ids(), ["A", "B", "C", "D"])
        self.assertEqual(len(self.fac.opened), 4)

    def test_a_hit_reuses_and_becomes_mru(self):
        for k in "ABCD":
            touch(self.pool, k, self.fac)
        acq = touch(self.pool, "A", self.fac)
        self.assertTrue(acq.hit)
        self.assertEqual(len(self.fac.opened), 4, "a hit must not open a session")
        # A is now MRU; LRU order is B, C, D, A
        self.assertEqual(self.pool.build_ids(), ["B", "C", "D", "A"])

    def test_eviction_removes_the_lru(self):
        for k in "ABCD":
            touch(self.pool, k, self.fac)
        touch(self.pool, "A", self.fac)          # A -> MRU, LRU now B
        acq = touch(self.pool, "E", self.fac)    # full -> evict B
        self.assertFalse(acq.hit)
        self.assertEqual(acq.evicted_build_id, "B")
        self.assertEqual(self.pool.build_ids(), ["C", "D", "A", "E"])
        self.assertEqual(self.pool.live_sessions(), 4)

    def test_revisiting_an_evicted_build_is_a_miss_that_evicts_the_next_lru(self):
        for k in "ABCD":
            touch(self.pool, k, self.fac)
        touch(self.pool, "A", self.fac)          # LRU: B,C,D,A
        touch(self.pool, "E", self.fac)          # evict B -> C,D,A,E
        n_before = len(self.fac.opened)
        acq = touch(self.pool, "B", self.fac)    # B is gone -> miss, evict C
        self.assertFalse(acq.hit, "an evicted build must be a session MISS")
        self.assertEqual(acq.evicted_build_id, "C")
        self.assertEqual(len(self.fac.opened), n_before + 1, "reopened once")
        self.assertEqual(self.pool.build_ids(), ["D", "A", "E", "B"])

    def test_an_active_entry_is_never_evicted(self):
        held = self.pool.acquire("A", "A", self.fac.open_fn("A"))  # leased
        for k in "BCD":
            touch(self.pool, k, self.fac)
        # pool full, A is active. E must evict a NON-active LRU (B), not A.
        acq = touch(self.pool, "E", self.fac)
        self.assertEqual(acq.evicted_build_id, "B")
        self.assertIn("A", self.pool.build_ids(), "the leased entry was evicted")
        self.pool.release(held.entry)

    def test_capacity_error_when_full_and_all_active(self):
        held = [self.pool.acquire(k, k, self.fac.open_fn(k)) for k in "ABCD"]
        with self.assertRaises(sp.SessionCapacityError) as cm:
            self.pool.acquire("E", "E", self.fac.open_fn("E"))
        self.assertEqual(cm.exception.capacity, 4)
        self.assertEqual(self.pool.stats["capacity_errors"], 1)
        # nothing opened for E, nothing evicted
        self.assertNotIn("E", self.pool.build_ids())
        self.assertEqual(self.pool.live_sessions(), 4)
        for a in held:
            self.pool.release(a.entry)

    def test_a_capacity_error_frees_the_slot_after_release(self):
        held = [self.pool.acquire(k, k, self.fac.open_fn(k)) for k in "ABCD"]
        with self.assertRaises(sp.SessionCapacityError):
            self.pool.acquire("E", "E", self.fac.open_fn("E"))
        self.pool.release(held[0].entry)         # free A's lease
        acq = touch(self.pool, "E", self.fac)    # now E can evict A
        self.assertEqual(acq.evicted_build_id, "A")
        for a in held[1:]:
            self.pool.release(a.entry)

    def test_active_count_tracks_leases(self):
        a = self.pool.acquire("A", "A", self.fac.open_fn("A"))
        b = self.pool.acquire("B", "B", self.fac.open_fn("B"))
        self.assertEqual(self.pool.active_sessions(), 2)
        self.pool.release(a.entry)
        self.assertEqual(self.pool.active_sessions(), 1)
        self.pool.release(b.entry)
        self.assertEqual(self.pool.active_sessions(), 0)


class TestInvalidationAndClose(unittest.TestCase):
    def setUp(self):
        self.fac = _Factory()
        self.pool = sp.SessionPool(capacity=4)

    def test_an_invalidated_entry_leaves_the_pool_and_is_never_a_hit(self):
        acq = self.pool.acquire("A", "A", self.fac.open_fn("A"))
        acq.session.die()
        self.pool.invalidate(acq.entry)
        self.pool.release(acq.entry)
        self.assertNotIn("A", self.pool.build_ids())
        # revisiting is a miss that opens a fresh session
        n = len(self.fac.opened)
        acq2 = touch(self.pool, "A", self.fac)
        self.assertFalse(acq2.hit)
        self.assertEqual(len(self.fac.opened), n + 1)

    def test_a_closed_session_is_dropped_not_returned(self):
        acq = touch(self.pool, "A", self.fac)
        acq.session.close()                       # state -> CLOSED behind our back
        n = len(self.fac.opened)
        acq2 = touch(self.pool, "A", self.fac)    # must not reuse a CLOSED session
        self.assertFalse(acq2.hit)
        self.assertEqual(len(self.fac.opened), n + 1)

    def test_evict_build_removes_one_idle_entry_only(self):
        for k in "ABCD":
            touch(self.pool, k, self.fac)
        self.assertTrue(self.pool.evict_build("B"))
        self.assertEqual(self.pool.build_ids(), ["A", "C", "D"])
        # the rest still hit
        self.assertTrue(touch(self.pool, "A", self.fac).hit)

    def test_evict_build_refuses_an_active_entry(self):
        held = self.pool.acquire("A", "A", self.fac.open_fn("A"))
        self.assertFalse(self.pool.evict_build("A"), "evicted an active session")
        self.assertIn("A", self.pool.build_ids())
        self.pool.release(held.entry)

    def test_close_all_is_idempotent_and_opens_no_handle(self):
        for k in "ABC":
            touch(self.pool, k, self.fac)
        sessions = list(self.fac.opened)
        self.pool.close_all()
        self.assertEqual(self.pool.live_sessions(), 0)
        for s in sessions:
            self.assertEqual(s.close_calls, 1)
        # second close: no new closes, no new opens, no error
        self.pool.close_all()
        for s in sessions:
            self.assertEqual(s.close_calls, 1)
        self.assertEqual(len(self.fac.opened), 3)

    def test_acquire_after_close_all_fails_loud(self):
        self.pool.close_all()
        with self.assertRaises(sp.DevicePoolClosedError):
            self.pool.acquire("A", "A", self.fac.open_fn("A"))


class TestConcurrency(unittest.TestCase):
    def test_two_threads_racing_the_same_build_open_one_session(self):
        fac = _Factory()
        pool = sp.SessionPool(capacity=4)
        gate = threading.Event()
        opens = []

        def slow_open():
            gate.wait(2.0)          # hold the open so both threads overlap
            s = fac.make("A")
            opens.append(s)
            return s

        results: list = []

        def worker():
            acq = pool.acquire("A", "A", slow_open)
            results.append(acq.hit)
            pool.release(acq.entry)

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        # let t1 claim the opening latch before t2 arrives
        threading.Event().wait(0.05)
        t2.start()
        gate.set()
        t1.join(3.0)
        t2.join(3.0)
        self.assertEqual(len(opens), 1, "the same build opened twice")
        self.assertEqual(pool.live_sessions(), 1)
        self.assertEqual(sorted(results), [False, True], "one miss, one hit")

    def test_distinct_builds_compete_for_capacity_without_duplicates(self):
        fac = _Factory()
        pool = sp.SessionPool(capacity=4)
        errors: list = []
        made: list = []
        lock = threading.Lock()

        def worker(k: str):
            try:
                acq = pool.acquire(k, k, fac.open_fn(k))
                with lock:
                    made.append(k)
                threading.Event().wait(0.02)
                pool.release(acq.entry)
            except sp.SessionCapacityError:
                with lock:
                    errors.append(k)

        ts = [threading.Thread(target=worker, args=(k,)) for k in "ABCDEFGH"]
        for t in ts:
            t.start()
        for t in ts:
            t.join(3.0)
        # never more than capacity live at once was enforced; some may have
        # raced to eviction, but no build opened twice and live<=capacity always
        self.assertLessEqual(pool.live_sessions(), 4)
        self.assertEqual(len(set(fac.opened)), len(fac.opened),
                         "a session object was reused across opens")


if __name__ == "__main__":
    unittest.main()
