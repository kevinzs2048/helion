# PHASE F-A3.10 HANDOFF — HOST-SIDE SESSION RESIDENT STORAGE POOL

**From:** Worker-A (Helion compiler emitter/runtime track)
**Closes:** B's **F-B4.7** classification of the F-A3.9 perf run as
`PERF_INFRA_ERROR / resident_pool_exhausted` (commit `3e6619e9`) — the per-chain
physical churn (one `buffer_alloc` + one `buffer_release` per output role, per
chain) that exhausted the trial pool and blocked a valid 12-group perf trial.
This removes that churn WITHOUT a new runner op.

**Code commit:** `523abe9e`
**Parent (F-A3.9 HANDOFF tip):** `05b07e34…`
**Handoff commit:** `<this file>`
**Branch:** `phase-f-device-tensor` (linear append; no amend/rebase of any
committed SHA). Board-free. Not pushed. No Worker-B file touched.
Control protocol **v5**, dispatcher, K3, resident ABI **v3**, and the 20% perf
bar are ALL unchanged. Q8 numerics / golden untouched.

---

## 1. THE CHURN (root cause, from F-B4.7)

The physical rpcmem buffer and its FastRPC mapping already persist within a
session (F-A3.7 map-once registry; F-A3.8 uncached alloc; F-A3.9 K3 dcache
maintenance). What still churned per residency chain was the **logical tensor**:
every K1 `pre_bias` output and every K2 `final` output was a fresh
`HexagonAllocator.empty` → `ctx.buffer_alloc` (rpcmem_alloc + fastrpc_mmap +
coherency register) and, on last reference, a physical `buffer_release` (munmap
+ rpc_free). Over a 28-chain soak that is 28× alloc/free per output role — the
overhead that exhausted the perf trial's resident pool.

## 2. THE FIX — a PURE HOST-SIDE pool (no protocol surface added)

**`buffer_recycle` runner op REJECTED, per the work order.** The physical buffer
and mapping are meant to live for the whole session; returning a *logical*
tensor only needs host-side allocator bookkeeping. So there is **no new runner
op, no new C header, no protocol bump** — the entire change is host Python plus
two one-line handler injection points. The runner and DSP see exactly the ops
they saw in F-A3.9.

### 2.1 `HexagonSessionPool` — `hexagon_device_tensor.py` (additive)

A session-scoped pool that recycles resident storage over the host free-list.

* `reserve(role, dtype, shape, count=1)` — **the ONLY place `buffer_alloc`
  happens.** Pre-warmup, pre-seal. Each slot is given the pool's single
  **baseline reference** (`incref` → refcount 1) so it survives on the free-list
  with no tensor holding it, and is stamped with the live `mapping_generation`.
* `seal()` — freezes the pool. `reserve` after `seal` is refused, so the warm
  window can never trigger a physical allocation.
* `acquire(role, dtype, shape)` → `HexagonTensor` — pops a free slot and wraps
  it (`HexagonTensor` increfs → baseline + 1). **Pure host bookkeeping: sends NO
  runner request.** A miss FAILS LOUD (`ResidentPoolError`) — never degrades to
  a fresh `buffer_alloc`.
* `recycle(storage)` — returns a slot to the free-list. **No `buffer_release`,
  and no faking of coherency state.** Refused unless the slot is one this pool
  handed out AND its refcount is back at the baseline (its tensor and every view
  released). A live / escaped tensor never enters the free-list.
* `close()` — drops the baseline reference on every reserved storage
  (refcount 1 → 0 → the existing `buffer_release`), ONCE each. Refused while any
  slot is still checked out.

### 2.2 Pool key — role + dtype/layout + capacity + generation, NOT nbytes

The key is `(role, dtype, shape, strides)` plus a per-`acquire` context
`mapping_generation` check. `pre_bias`, `final` and `baseline_temp` are all
fp32[1,3072] = 12288 B — byte-identical — so **role is load-bearing in the key**:
recycling a `pre_bias` slot leaves `final`'s free-list untouched; a `final`
acquire when only a `pre_bias` slot is free is a miss. A dtype mismatch, a shape
mismatch, and a stale generation (after `context_reset` advances the domain) are
each a loud miss — the pool never hands an old-generation slot into a new domain.

### 2.3 Ownership — explicit refcount, never Python GC

The refcount IS the completion signal (synchronous queue). Recyclable **iff**
`storage.refcount == _BASELINE` (== 1). Consequences, all tested:
* a still-held tensor (baseline + 1) is refused;
* a tensor released but with a **live view** (baseline + 1 via the view) is
  refused until the view is released too;
* foreign storage (never reserved here) is refused;
* double-recycle is refused (no longer in `_checked_out`).

Recycle does **not** touch coherency: the slot's next full H2D or full DSP
overwrite updates the F-A3.8 state machine naturally. (This soak reuses each
role's slot for the identical full-coverage write every chain, so no
partial-coverage reuse arises.)

### 2.4 Dispatcher wiring — `hexagon_torch.py` (2 lines + optional pool)

`HexagonDeviceModule.__init__` gains an optional `pool=None` and a `.pool`
property. `_acquire_output(module, role, shape, dtype)`:
* pool attached → `module.pool.acquire(role=…)` (host-only);
* pool absent → `module.allocator.empty(shape, dtype)` — **exactly as before**.

`_handle_q8_projection` acquires its output under `POOL_ROLE_PRE_BIAS`;
`_handle_bias_add` under `POOL_ROLE_FINAL`. With no pool the handlers are
byte-for-byte their prior behavior, so **every prior F-A3 dispatcher test is
unaffected** (verified: no-pool chain still bit-exact, `pool_acquire_count == 0`).

## 3. POOL MANIFEST (28-chain soak, board-free)

Two churning roles reserved, one slot each, sealed before the window:

| role | dtype | shape | strides | capacity | generation | free (post-soak) |
|---|---|---|---|---|---|---|
| `pre_bias` | fp32 | (1, 3072) | (3072, 1) | 1 | 1 | 1 |
| `final` | fp32 | (1, 3072) | (3072, 1) | 1 | 1 | 1 |

`baseline_temp` is a third fp32[1,3072] role that exists ONLY in the perf
harness's host-roundtrip baseline; it is not part of the resident dispatched
chain and is not reserved here (the unit suite pins that it is nonetheless a
distinct, non-cross-reusable role).

## 4. 28-CHAIN SOAK LEDGER (`run_q8_residency_soak`, `_Q8ResidentRunnerModel`)

Weights/bias/activation-envelope cold-loaded ONCE and held resident; the output
pool reserved + sealed BEFORE the window is armed. Then 28 chains, each: K1
acquires `pre_bias`; K2 reads it by reference and acquires `final`; `pre_bias`
released+recycled **strictly after K2**; `final` released+recycled **strictly
after the D2H**. Measured:

| quantity | value | invariant |
|---|---|---|
| `window_buffer_alloc` | **0** | no physical alloc in the warm window |
| `window_buffer_release` | **0** | no physical release in the warm window |
| mmap / munmap in window | **0** | (map-once registry, F-A3.7; no new storage) |
| `pool_stats.n_acquire` | 56 | 28 × 2 host acquires |
| `pool_stats.n_recycle` | 56 | 28 × 2 host recycles |
| `pool_stats.n_miss` | **0** | pool never missed |
| `pool_stats.high_water` | **2** | constant == reserved set, never grows |
| `all_bitexact` | **True** | every chain == frozen golden |
| `distinct_z_shas` | `{6c26bf5a…cfc00c}` | one SHA, the golden Z |
| `live_after_close` | **0** | physical storage + mapping → zero after close |

Golden Z SHA `6c26bf5a9db3bfcdf380d4aec901242301acc86f287779135db1164765cfc00c`
(unchanged from the frozen F-A3.3 driver).

## 5. TEST RESULTS (board-free)

* `test_qualcomm_hexagon_f_a3_10_resident_pool.py` — **19 pass** (reserve is the
  only physical alloc; acquire/recycle touch no wire; sealed miss fails loud;
  role/dtype/shape/generation key; ownership no-GC-no-escape; close releases each
  once; 28-chain soak zero-churn).
* `test_qualcomm_hexagon_f_a3_10_pool_integration.py` — **4 pass** (pool roles
  distinct; single chain over pool bit-exact with `pool_acquire_count == 2`;
  no-pool chain unchanged with `pool_acquire_count == 0`; 28-chain soak zero
  physical churn / no miss / constant high-water / nothing live after close).
* `test_qualcomm_hexagon_f_a3_3_driver.py` + `test_qualcomm_device_tensor.py` —
  **regression clean** (55 pass combined with the two new suites).
* Full **F-A3** board-free gate: **240 pass**, 10 skipped, 0 fail.
* Full **qualcomm** suite: **1581 pass**, 10 skipped, **19 fail** — the 19
  failures are **byte-identical with and without this change** (proven by
  `git stash` diff of the failing set: `diff` reports IDENTICAL). All 19 are
  pre-existing Q4/Q8/T1/phase-D build-identity / disasm / manifest tests
  unrelated to the device-tensor layer; this change touches none of their code.

## 6. FILES

| file | change | sha256 (post-edit) |
|---|---|---|
| `device/hexagon_device_tensor.py` | +`ResidentPoolError`, `_PoolBucket`, `HexagonSessionPool` (additive) | `61ada4ba…3f1f31` |
| `device/hexagon_torch.py` | optional `pool` on module + `_acquire_output` + 2 handler injection points | `56b4a34f…20e9e3` |
| `device/resident_q8_driver.py` | `POOL_ROLES`, `reserve_q8_pool`, `pool=` on chain, `run_q8_residency_soak` | `47b63cf5…b8ab00a3` |
| `test/…_f_a3_10_resident_pool.py` | pool primitive suite (19) | `8036d2fd…3b1e72` |
| `test/…_f_a3_10_pool_integration.py` | dispatched-chain soak suite (4) | `f18098018f…39db0fa6` |

## 7. STANDING CONSTRAINTS HONORED

不上板 (no board run) · 不 push · 不改 B 文件 · no amend/rebase (linear append) ·
NO new runner op (`buffer_recycle`/`pool_acquire` rejected — nothing new crosses
the wire) · reserve/map all physical alloc BEFORE warmup · after seal only local
free-list acquire/recycle · pool miss fails loud (no degrade) · ownership
explicit via refcount baseline (no GC) · live/escaped tensors barred from the
free-list · recycle does NOT fake coherency clean · golden / dispatcher / K3 /
ABI v3 / control protocol v5 / 20% perf gate untouched.

## 8. NEXT (for B)

B incrementally builds from this commit. Because the runner / native / K3 input
blob are **unchanged**, B may reuse the existing accepted build artifacts and
audit only the allocator, driver, and lifecycle evidence:
* confirm no `buffer_recycle` / `pool_acquire` runner op exists;
* confirm every physical alloc/map is pre-warmup, pre-seal;
* confirm the sealed 28-chain window is local free-list only (no RPC), output
  comes from the pool, each chain's logical live-count returns to baseline;
* confirm live-view / role-mismatch / generation-mismatch never reuse;
* run the 28-chain soak on silicon, then — if green — the first valid 12-group
  perf trial against the F-B4.7 frozen gate.

**Phase F is NOT concluded** — full decode, KV/activation residency, and
end-to-end token/s remain.
