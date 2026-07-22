GAP-B2.3 -- A BOUNDED LRU SESSION POOL FOR THE COMPILER DEVICE JIT
==================================================================
branch  qualcomm-compiler-device-bridge, base d505f91e (B2.2b)
code    helion/_compiler/qualcomm/session_pool.py  (new)
        helion/_compiler/qualcomm/device_jit.py    (runner wired to the pool)
host    test/test_qualcomm_b23_session_pool.py     (16 tests, fake sessions)
board   test/qualcomm_b23_board.py                 results qualcomm_b23_results.json
result  16 host tests pass; board driver 29 checks, 0 failures.

B2.2b ran PATH_FAST on silicon but only got through by CLOSING one-shot sessions
by hand -- the runner held one resident session per artifact, unbounded, and the
board tops out near ten FastRPC domains. This makes the bound a backend contract:
one pool, explicit capacity, LRU eviction, leases, fail-loud on saturation. The
manual close is gone; nothing in the new path reaches into the session map.

1. OWNERSHIP
-------------
`HelionDeviceJitRunner` owns exactly one `SessionPool(capacity=4)`. Every
shape-specialized kernel shares it (they all reach the device through the one
`device_jit_runner()` singleton). No `_HexagonKernel` holds its own session
cache; there is no un-closable module global; `runner.close()` calls
`pool.close_all()`. Capacity is a constructor field defaulting to 4 -- chosen for
margin under the ~10-domain ceiling -- not inferred from any driver.

The build cache (`_builds`) stays separate and unbounded: it holds `.so` paths,
not live device state, so evicting a session never forces a recompile.

2. THE POOL KEY
----------------
```
device identity | remote root | ABI version | build id | path | arch
```
All six fields, explicit. Two builds agreeing on all of them share a session;
any disagreement forces a distinct one. (`build id` already implies path+arch+
source, but the fields are spelled out so eviction evidence is legible and the
contract does not lean on that conflation.)

3. STATE MACHINE
-----------------
Per entry: an `hr.SessionState` and a `lease` (refcount).

| event | transition |
|---|---|
| acquire, key present & OPEN | lease++, move to MRU, **hit** |
| acquire, key present & CLOSED/INVALIDATED | drop entry, treat as miss |
| acquire, key absent, room | open (outside lock), insert at MRU, **miss** |
| acquire, key absent, full, an idle entry exists | evict LRU idle (close outside lock), then open, **miss+evict** |
| acquire, key absent, full, all leased | `SessionCapacityError` (nothing opened/evicted) |
| acquire, key currently opening (other thread) | wait on the per-key latch, then re-check |
| release | lease-- |
| invalidate | remove entry from the map at once |
| close_all | close every entry, mark closed; second call is a no-op |

A CLOSED or INVALIDATED entry is never returned as a hit. An invalidated entry
leaves the pool immediately, so the next call for that build is a session miss
(with a build-cache hit).

4. LRU ORDER, MEASURED ON THE BOARD
-------------------------------------
12 distinct artifacts, capacity 4, accessed once each in order -- so LRU == access
order and every eviction is predictable. The board confirmed each step evicts the
artifact four back:

```
step  path       n    evicted build (LRU, 4 back)   live  dev-runners
 0    slow       31   -                              1     1
 1    slow       33   -                              2     2
 2    slow       127  -                              3     3
 3    slow       129  -                              4     4
 4    slow       32   fd846801 (slow,31)             4     4
 5    fast_fake  31   346c2efa (slow,33)             4     4
 6    fast_fake  33   c95eaeea (slow,127)            4     4
 7    fast_fake  127  ab12e49a (slow,129)            4     4
 8    fast_fake  129  c53282e9 (slow,32)             4     4
 9    fast_fake  32   8301f42e (fast_fake,31)        4     4
10    fast       32   0e92e4c6 (fast_fake,33)        4     4
11    fast_fake  63   0d4f292e (fast_fake,127)       4     4
```

The device NEVER held more than 4 live `helion_runner` processes; there was no
eleventh-session EOF. Every output still met its own contract: slow and fast_fake
bit-identical to torch, fast inside the `fp32_v73_qf32` envelope.

5. RESOURCE MATRIX
-------------------
| moment | live sessions | device runners | build cache |
|---|---|---|---|
| baseline (after cleanup) | 0 | 0 | empty |
| during the 12-artifact drive | <= 4 | <= 4 (peak 4) | grows to 12 |
| revisit an evicted artifact | <= 4 | <= 4 | **hit, no recompile** (builds stays 12) |
| after `close_all()` | 0 | 0 | retained (host-side) |
| after a second `close_all()` | 0 | 0 | retained |

Pool stats over the run: 4 hits, 14 misses, 9 evictions, 0 capacity errors, 14
opened, 13 closed. Runner build stats: 12 compiles, 6 build-cache hits, 0 extra
compiles on any revisit.

6. EVICTION SURVIVES, INVALIDATION ISOLATES
---------------------------------------------
* **Revisit an evicted artifact** (slow,31, evicted at step 4): build-cache HIT,
  session-cache MISS, a NEW session, `request_id` back to 1, and the build count
  unchanged -- reopened, not recompiled.
* **Kill one session**: `kill_runner()` on the fast(32) session behind the pool's
  back. A different live session (fast_fake,63) kept working and stayed a hit.
  The killed build's next call failed loud with `SessionInvalidatedError` (no
  transparent retry); the pool removed exactly that entry and left the rest. The
  following call reopened it -- build hit, new session, `request_id` 1, still
  inside the envelope (32 ULP).

7. CONCURRENCY
----------------
Host tests (fake sessions):

* two threads racing the SAME build open exactly one session (per-key opening
  latch; the loser waits and then hits);
* eight threads racing distinct builds against a capacity-4 pool never exceed 4
  live sessions and never reuse a session object across opens.

In the runner, the global pool lock guards only map bookkeeping; the FastRPC
`invoke` runs with no pool lock held (the lease is what protects the session),
and session open/close happen outside the lock too. So one kernel's slow open or
invoke never blocks another's on the pool lock.

8. REQUEST IDS, OBSERVABILITY
-------------------------------
Request ids are a per-session counter, so monotonicity is per session -- checked
within each session, not globally (the driver saw no violation). Every device
call's evidence now carries, with no need to infer cache state from PID counts or
timing:

```
session_pool_id  session_cache_hit  session_cache_miss  session_evicted_build_id
live_sessions    active_sessions    session_capacity    build_cache_hit
session_id       request_id
```

9. PERFORMANCE (REPORTED, NO GATE)
------------------------------------
The pool stats above are the perf record: a hit is a warm reuse with no open; a
miss opens (and may close one victim); a build-cache hit with a session miss is a
reopen with NO cross-compile. There is no speed gate -- the point is bounded live
sessions, and the hard guarantee that an evicted artifact is never re-compiled.

10. SCOPE / WHAT IS UNTOUCHED
-------------------------------
Only the compiler-device JIT session lifecycle changed. PATH_SLOW/FAST_FAKE/FAST
generated code and numerics are byte-for-byte unchanged; the quantized API's
runner and session management are untouched; no tail emitter, reduction, 2-D or
matmul was added. The B2.2b board driver's manual close remains as historical
acceptance logic and is not on the new path.
