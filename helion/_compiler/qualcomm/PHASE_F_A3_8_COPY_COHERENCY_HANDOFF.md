# PHASE F-A3.8 HANDOFF — RESIDENT COPY-COHERENCY (UNCACHED RPCMEM ALLOC)

**From:** Worker-A (Helion compiler emitter/runtime track)
**Accepts:** B's real-board **F-B4.3** finding
`persistent_mapping_copy_coherence_missing` (SMOKE_FAIL, A-side, finding commit
`fc174537`). F-A3.7 mapped a storage fd at `buffer_alloc` **before**
`buffer_copy_h2d` wrote the real bytes, and both copy ops are a plain host
memcpy (`b64_decode` into `rb.mem` on H2D, `b64_encode` out of `rb.mem` on D2H)
with **no** DSP cache maintenance. Under alloc-time mapping the DSP read
stale/incoherent backing (F-A3.6 mapped at invoke, *after* H2D, so it never hit
this). K1 `pre_bias` diverged; the final output was not bit-exact.
**Code commit:** `befed9df`
**Parent (F-A3.7 HANDOFF tip):** `6c6f731eb5213abeb0b5a9df25476386878dc76e`
**Handoff commit:** `<this file>`
**Branch:** `phase-f-device-tensor` (linear append; no amend/rebase of any
committed SHA). Board-free. Not pushed. No Worker-B file touched.
The 20% perf bar is NOT lowered; Q8 numerics / golden / dispatcher unchanged.

---

## 1. ROOT CAUSE (systematic debugging, verified against the installed SDK)

The gap is a **coherency** gap, not a mapping-count gap. Under F-A3.7 the
resident buffers are held `FASTRPC_MAP_FD`-mapped across invokes. For that map
type the SDK documents (`incs/remote.h`, `enum fastrpc_map_flags::FASTRPC_MAP_FD`):
"User is responsible for maintenance of CPU and DSP caches for the buffer."
The runner's H2D/D2H are plain host memcpys into a **cached** rpcmem buffer, so
the CPU-cached host write was not guaranteed visible to the DSP at invoke time.

**There is NO host-side per-range cache-sync API in Hexagon SDK 6.5.0.0.**
Verified directly:

* `ipc/fastrpc/rpcmem/inc/rpcmem.h` exports only
  `rpcmem_init / rpcmem_deinit / rpcmem_alloc / rpcmem_alloc2 / rpcmem_alloc_def
  / rpcmem_free / rpcmem_to_fd`.
* `nm -D ipc/fastrpc/remote/ship/UbuntuARM/libcdsprpc.so` exports only
  `rpcmem_alloc / rpcmem_alloc2 / rpcmem_free / rpcmem_to_fd / fastrpc_mmap /
  remote_mmap / …` — **no `rpcmem_sync_cache`, no `RPCMEM_SYNC_*`** (the initial
  F-A3.8 attempt named those; they do not exist here and the aarch64 runner
  cross-compile rejected them with `use of undeclared identifier
  'RPCMEM_SYNC_START'`).

## 2. THE FIX — SDK-SUPPORTED COHERENCY VIA UNCACHED ALLOCATION

The SDK-supported host mechanism for coherency **without** a per-call sync is
the allocation cache flag. `rpcmem.h` defines `RPCMEM_FLAG_UNCACHED == 0`. An
uncached rpcmem mapping means:

* an H2D host memcpy **bypasses the CPU cache** and is immediately DSP-visible
  (the H2D boundary is satisfied by construction);
* a D2H host read sees the latest DSP-written content (the D2H boundary is
  satisfied by construction).

This is exactly why the SDK offers no host per-range sync API for such a buffer,
and it is the work-order's sanctioned "coherent/uncached rpcmem alloc mode"
route. The **real alloc flag is recorded** in the runner (`rpc_alloc`) and in
this handoff; the coherency semantics rest on the documented uncached-mapping
guarantee, not on any `msync`/fence.

### 2.1 Alloc-flag split (auditable)

| Site | runner.cpp | flag | rationale |
|---|---|---|---|
| **`rpc_alloc(int)`** (resident chokepoint: `buffer_alloc`, `weight_put`, resident `out0`) | **L389** | `RPCMEM_FLAG_UNCACHED` (0) | held `FASTRPC_MAP_FD`-mapped across invokes → needs coherency |
| `load_input` dummy / input (legacy one-shot `main()`) | L327 / L342 | `1` (cached) | single-shot path, never `fastrpc_mmap`-held across invokes |
| legacy one-shot `out0` (`main()`, non-`--resident`) | L2159 | `1` (cached) | frozen mode-512 identity; no coherency gap |

The `--resident` branch returns early into `resident_main` before the legacy
one-shot allocation is reached, so the legacy identity path is byte-for-byte
untouched.

## 3. THE STATE MACHINE — `helion_resident_coherency.h` (pure C, board-free)

A per-storage consistency machine, sibling to the F-A3.7 mapping registry,
unit-testable off-board (no fastrpc/rpcmem/DSP dependency). Entry state:
`{fd, generation, storage_bytes, host_dirty, device_dirty}`; table also carries
the ledger `{n_h2d_sync, n_d2h_sync, n_device_marks, last_h2d_offset/span,
last_d2h_offset/span}`.

| Boundary | API | Effect |
|---|---|---|
| buffer_alloc | `_register(fd, gen, storage)` | add entry (clean); idempotent HIT on same identity; `STALE_GEN`/`STORAGE_SKEW` on conflict; `OOB` at capacity 64 |
| after H2D memcpy | `_note_h2d_write(fd, off, span, flush_fn, ctx)` | set host_dirty → `flush_fn` (verify backing) → clear host_dirty, `n_h2d_sync++`; `UNKNOWN_FD`/`OOB` guard; `MAP_FAILED` (host_dirty left set) on hook failure |
| after invoke output | `_note_device_write(fd)` | set device_dirty, `n_device_marks++`, **NO sync** (K1→K2 device-only) |
| before D2H read | `_note_d2h_read(fd, off, span, invalidate_fn, ctx)` | only if device_dirty: `invalidate_fn` (verify backing) → clear device_dirty, `n_d2h_sync++`; not-device_dirty → no-op HIT; `UNKNOWN_FD`/`OOB`/`MAP_FAILED` |
| buffer_release | `_release(fd)` | swap-remove; `UNKNOWN_FD` if absent (never silent no-op) |
| context_reset / close | `_reset()` | clear table |
| alias view | (same fd) | one shared entry — a device write via one view is seen by a D2H via another |

Reuses the frozen `HEX_ERR_RES_*` band (`UNKNOWN_FD=1101`, `STALE_GEN=1102`,
`OOB=1103`, `STORAGE_SKEW=1104`, `MAP_FAILED=1105`) — **no new ABI error code.**

Under the uncached resident alloc, the two runner boundary hooks
(`coherency_flush_hook`, `coherency_invalidate_hook`) only **verify a live
backing** (`resident_find_by_fd(fd) >= 0`) and return 0 — there is no per-range
CPU-cache call to make. A missing backing returns non-zero → the machine
surfaces `HEX_ERR_RES_MAP_FAILED` → the copy op aborts rather than run against an
unmapped fd.

## 4. runner.cpp WIRING (line numbers at `befed9df`)

| Site | runner.cpp | call |
|---|---|---|
| resident alloc chokepoint (uncached) | L389 | `rpcmem_alloc(25, RPCMEM_FLAG_UNCACHED, bytes)` |
| boundary hooks (verify-backing) | L796 / L803 | `coherency_flush_hook` / `coherency_invalidate_hook` |
| session open | L1187 | `helion_resident_coherency_init(&g_coherency)` |
| context_reset | L1221 | `helion_resident_coherency_reset(&g_coherency)` |
| buffer_alloc | L1469 | `helion_resident_coherency_register(...)` (rollback on failure) |
| buffer_copy_h2d (after decode) | L1520 | `helion_resident_coherency_note_h2d_write(..., coherency_flush_hook, nullptr)` |
| buffer_copy_d2h (before encode) | L1561 | `helion_resident_coherency_note_d2h_read(..., coherency_invalidate_hook, nullptr)` |
| buffer_release | L1616 | `helion_resident_coherency_release(...)` |
| close | L1646 | `helion_resident_coherency_reset(&g_coherency)` |
| invoke_resident (after successful run) | L1830 | `helion_resident_coherency_note_device_write(&g_coherency, outb->fd)` |

`invoke_resident` contains **no** `rpcmem` sync / `fastrpc_mmap` / `fastrpc_munmap`
token — the hot path pays zero map/unmap/sync (F-A3.7 invariant preserved).

## 5. FIXED COHERENCY LEDGER (the machine gate reads this)

For the Q8 activation micro-pipeline (act + weight H2D; K1 writes fd20; K2 reads
fd20 device-only and writes fd21; final fd21 D2H):

```
n_h2d_sync      == 2   (activation + weight, each flushed once)
n_d2h_sync      == 1   (final output fd21)
K1->K2 sync     == 0   (fd20 marked device_dirty, NEVER invalidated)
flushes         == [act, weight]
invalidates     == [fd21]
```

## 6. FILES TOUCHED (DELIVERY TREE AT `befed9df`)

```
984dc77a6c2073f04c3f78447118f608778c3c8a124d6ab36ca379b79260df21  helion/_compiler/qualcomm/device/runner.cpp
846737629ee7219d5a71fcc191af22a6f34855f98af0beafe5962d5ae4118db4  helion/_compiler/qualcomm/device/helion_resident_coherency.h
56c501eb1facb067c88604925b2766978e08f99bd0b4255947e4970999ce5afa  test/test_qualcomm_hexagon_f_a3_8_copy_coherency.py
```

Diffstat vs `6c6f731e`: `runner.cpp` +118/−1 (rpc_alloc uncached + coherency
machine wiring at the 10 sites above); 1 new pure-C header; 1 new board-free
suite. `git diff --check` clean. No ABI, golden, dispatcher, native `.c`, 776B
envelope, manifest, canonical, or B-owned file touched.

## 7. COMPILE + TEST LEDGER (BOARD-FREE; conda env `main`)

* **F-A3.8 board-free suite:** 30 passed — register [4], H2D flush [5],
  device-write [2], D2H invalidate [5], alias-shares-state [2], lifecycle
  clears [4], fixed-chain ledger [1], header SDK-basis [2], runner structural
  [5] (incl. `test_resident_alloc_is_uncached_for_coherency` and
  no-`rpcmem_sync_cache`/`fastrpc_mmap`/`munmap`-in-invoke).
* **F-A2/F-A3/resident/device board-free sweep (23 files): 349 passed** —
  including `test_qualcomm_hexagon_f_a2_2_resident_entry.py::
  TestResidentRunnerBuild` (the **real aarch64 NDK cross-compile** of
  `runner.cpp` against the SDK/NDK headers), which had FAILED under the initial
  `RPCMEM_SYNC_*` attempt and now passes: `RPCMEM_FLAG_UNCACHED` is a real
  `rpcmem.h` macro.
* **Phase E + device_jit + session_pool + pack sweep (12 files): 190 passed**,
  3 pre-existing intentional-overflow warnings (`test_swapped_order_diverges`) —
  identical to the F-A3.7 baseline; legacy identity path untouched.
* **Isolated C++14 construct check** of the coherency call sites (init /
  register / note_h2d / note_device_write / note_d2h / release / reset + the two
  boundary hooks + the `RPCMEM_FLAG_UNCACHED` alloc path) against the **real**
  `helion_resident_coherency.h`, `-Wall -Wextra`: **CONSTRUCT-CHECK CLEAN,
  rc=0**, fixed-chain ledger verified in-process.

## 8. SCOPE DISCIPLINE

Not pushed. No board run. No Worker-B file touched. No amend/rebase of any
committed SHA. The 20% perf bar is not lowered. Q8 numerics, dispatcher/public
torch ops 513/514, golden SHAs, mode selectors, ABI, 776B envelope, native Q8
kernel, and all B judge files are unchanged. No re-mmap on the invoke hot path;
no added K1↔K2 host sync; no realloc to evade the fixed pool.

**Awaiting B:** clean-worktree re-run + real-board re-trial confirming:
(a) resident buffers allocated `RPCMEM_FLAG_UNCACHED`; (b) K1 `pre_bias`
bit-exact and the final output bit-exact vs golden (the F-B4.3 divergence
closed); (c) the fixed coherency ledger (2 H2D, 1 D2H, 0 K1→K2 sync);
(d) invoke hot path still zero map/unmap/sync; then a re-measured perf trial
against the frozen 20% bar (F-A3.7's out-of-window mapping win must be preserved
— uncached alloc adds no per-invoke syscall).

**Not concluded by this commit:** even if the perf trial PROMOTEs, only the real
Q8 micro-pipeline is coherent end-to-end. Full decode, KV/activation residency,
and end-to-end token/s remain. Phase F is NOT concluded.
