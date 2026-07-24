# PHASE F-A3.11 HANDOFF — TWO-ARM PRODUCTION POOL (COMPLETE WIRING)

**From:** Worker-A (Helion compiler emitter/runtime track)
**Accepts:** B's **F-B4.8** finding — pool primitive passed all gates; blocker
was incomplete production wiring (only the two dispatched outputs `pre_bias` /
`final` were pooled, but the real perf harness churns FOUR roles per
measurement: the per-arm activation envelope H2D + the baseline arm's
host-roundtrip scratch). This closes that gap: pools ALL FOUR per-chain roles,
runs the actual two-arm schedule (14 resident + 14 baseline, AB/BA
counterbalanced) over a single sealed session, and proves the warm window is
ZERO physical storage churn.

**Code commit:** `94dfbd0f`
**Parent (F-A3.10 HANDOFF tip):** `a6beaef374275c3759fcc757166caae89584d146`
**Handoff commit:** `<this file>`
**Branch:** `phase-f-device-tensor` (linear append; no amend/rebase of any
committed SHA). Board-free. Not pushed. No Worker-B file touched.
Control protocol **v5**, dispatcher, K3, resident ABI **v3**, and the 20% perf
bar are ALL unchanged. Q8 numerics / golden untouched.

---

## 1. THE GAP (root cause, from F-B4.8)

The frozen F-A3.10 two-role pool (`POOL_ROLES = {pre_bias, final}`) covered
only the K1 and K2 **dispatched outputs**. The real perf harness has two arms
per measurement:

* **Resident arm (A):** K1 → resident `pre_bias` → K2 reads it BY REFERENCE →
  `final`.
* **Host-roundtrip baseline arm (B):** K1 → `pre_bias`, D2H to host, re-upload
  into a scratch buffer, K2 reads THAT scratch → `final`.

Both arms also open on a per-arm activation H2D (768 B act uint8 + 8 B qparam
→ 776 B envelope). So the full set of per-chain-churning roles is FOUR:
`activation_envelope` (both arms, filled via `buffer_copy_h2d` INTO a pooled
slot), `pre_bias` (both arms), `final` (both arms), and `host_roundtrip_temp`
(baseline arm only). F-B4.8's dual-arm off-board soak showed that when ALL
FOUR are pooled the window is green; when only two are pooled the counterfactual
showed 36 in-window allocations. This delivery wires the production path.

## 2. THE FIX — additive four-role pool + actual two-arm schedule (no protocol change)

**Additive discipline:** The frozen F-A3.10 symbols (`POOL_ROLES`, 
`reserve_q8_pool`, `run_q8_residency_soak`) are left untouched. F-A3.11 adds
NEW parallel symbols for the four-role two-arm path.

### 2.1 Two new pool role constants — `hexagon_torch.py` (additive)

After `POOL_ROLE_FINAL`:
```python
POOL_ROLE_ENVELOPE = "activation_envelope"
POOL_ROLE_HOST_ROUNDTRIP = "host_roundtrip_temp"
```

These are distinct roles in the pool key `(role, dtype, shape, strides)` so a
`pre_bias` slot on the free-list never cross-reuses with an `envelope` or
`host_roundtrip_temp` slot (despite identical byte counts). The pool key plus
independent generation + capacity checks ensure role/dtype/layout/capacity/
context-generation mismatches each fail loud.

### 2.2 Per-role soak ledger — `hexagon_device_tensor.py` (additive)

`_PoolBucket` gains four fields: `n_acquire`, `n_recycle`, `checked_out`,
`high_water`. `acquire()` increments per-bucket counters; `recycle()` decrements
`checked_out`. New method `per_role_stats()` returns a dict keyed by role with
per-role `{n_acquire, n_recycle, capacity, high_water, free}`. This satisfies
B's "per-role reserve/slot/capacity/high-water + per-arm ledger" evidence
requirement — the ledger is measured, not asserted.

### 2.3 Four-role driver + two-arm schedule — `resident_q8_driver.py` (additive)

* `POOL_ROLES_TWO_ARM = {activation_envelope, pre_bias, final, host_roundtrip_temp}`
  — the four per-chain roles (envelope uint8[776]; the other three fp32[1,3072]).
* `reserve_q8_two_arm_pool(pool, count=1)` — reserves one slot per role, then
  the caller seals.
* `_two_arm_wrap_inputs(module, s_blob, s_bias, v_act, v_qparam)` — wraps the
  four session-resident inputs (blob, bias, act, qparam) as `HexagonDeviceTensor`.
* `_run_resident_arm(module, pool, blob_dt, bias_dt, act_dt, qparam_dt)` — the
  A arm: K1 `q8_projection_m1(act_dt, blob_dt, qparam_dt)` → resident `pre_bias`;
  K2 `bias_add_f32(pre_dt, bias_dt)` → `final`; recycles `pre_bias` strictly
  AFTER K2; D2H final; recycles `final` strictly AFTER D2H. Returns fp32 ndarray.
* `_run_baseline_arm(module, pool, blob_dt, bias_dt, act_dt, qparam_dt)` — the
  B arm: K1 → `pre_bias`; D2H `pre_bias`; recycle it; acquire
  `host_roundtrip_temp` from pool; `buffer_copy_h2d` the pulled bytes INTO that
  pooled slot (does NOT allocate); wrap as `HexagonDeviceTensor`; K2 reads it →
  `final`; recycle `host_roundtrip_temp`; D2H final; recycle `final`. Returns
  fp32 ndarray.
* `_two_arm_schedule(n_arms)` — counterbalanced AB/BA: for each pair index,
  `("A","B") if pair % 2 == 0 else ("B","A")`, so over 28 arms (14 pairs) each
  arm type appears 14 times and neither is systematically first.
* `run_q8_two_arm_soak(session, fixture, n_arms=28)` — builds
  ctx/alloc/pool/module with `pool=pool` passed explicitly to the module;
  reserves the four roles + seals; cold-loads blob (int8) + bias (fp32) ONCE
  via `copy_from_host`, wraps as resident `blob_dt`/`bias_dt`; snapshots
  alloc/release/mmap/munmap counts before the window; loops over
  `_two_arm_schedule`: for each arm, acquires `envelope` from pool,
  `buffer_copy_h2d` the 776 B activation data INTO it (NOT `copy_from_host`,
  which would allocate), `.view()` it as act + qparam, wraps as
  `act_dt`/`qparam_dt`, dispatches A or B arm, sha256-checks output vs the
  frozen golden, releases the two views + envelope + recycles envelope.
  Captures window counts, `pool.stats()`, `per_role_stats()`, `manifest()`
  BEFORE close; releases `s_blob`/`s_bias`; `pool.close()`; measures
  `live_after_close`. Returns evidence dict with per-role acquire/recycle,
  window alloc/release/mmap/munmap, pool high-water (actual), live_after_close,
  all_bitexact, distinct_z_shas.

**Critically:** pooled `envelope` and `host_roundtrip_temp` slots are filled
via `buffer_copy_h2d(storage, data, byte_offset)` — stages bytes INTO
pre-reserved storage. `copy_from_host` allocates (empty + h2d) and would
defeat the pool, so it is FORBIDDEN for pooled roles.

## 3. POOL MANIFEST (28-arm two-arm soak, board-free)

Four per-chain-churning roles reserved, one slot each, sealed before the window:

| role | dtype | shape | strides | capacity | generation | free (post-soak) |
|---|---|---|---|---|---|---|
| `activation_envelope` | uint8 | (776,) | (1,) | 1 | 1 | 1 |
| `pre_bias` | fp32 | (1, 3072) | (3072, 1) | 1 | 1 | 1 |
| `final` | fp32 | (1, 3072) | (3072, 1) | 1 | 1 | 1 |
| `host_roundtrip_temp` | fp32 | (1, 3072) | (3072, 1) | 1 | 1 | 1 |

Weights (int8[768,3072]) and bias (fp32[3072]) are cold-loaded ONCE and held
resident for the whole session (not per-chain free-list roles).

## 4. 28-ARM TWO-ARM SOAK LEDGER (`run_q8_two_arm_soak`, `_Q8ResidentRunnerModel`)

Single session, 28 arms = 14 resident (A) + 14 baseline (B), AB/BA
counterbalanced. Four roles reserved + sealed BEFORE the window is armed. Each
arm: acquire `envelope`, fill via `buffer_copy_h2d`, `.view()` as act + qparam,
dispatch A or B, sha-check vs golden, release views + envelope, recycle
envelope. Measured:

| quantity | value | invariant |
|---|---|---|
| `n_arms` | 28 | 14 resident + 14 baseline |
| `n_resident_arms` | 14 | A arms (K1 → resident pre_bias → K2 by ref) |
| `n_baseline_arms` | 14 | B arms (K1 → pre_bias → D2H → H2D pooled scratch → K2) |
| `window_buffer_alloc` | **0** | no physical alloc in the warm window |
| `window_buffer_release` | **0** | no physical release in the warm window |
| `window_mmap` | **0** | (map-once registry F-A3.7; no new storage) |
| `window_munmap` | **0** | (unmap only at release/reset/close) |
| `pool_stats.n_acquire` | 98 | 28 + 28 + 28 + 14 (sum of per-role) |
| `pool_stats.n_recycle` | 98 | everything acquired is recycled |
| `pool_stats.n_miss` | **0** | pool never missed |
| `pool_stats.n_checked_out` | 0 | (post-soak; all refs released) |
| `pool_stats.high_water` | **3** | actual peak concurrent checkout (envelope + intermediate + output) |
| `per_role_acquire[activation_envelope]` | 28 | both arms, every arm |
| `per_role_recycle[activation_envelope]` | 28 | |
| `per_role_acquire[pre_bias]` | 28 | both arms, every arm |
| `per_role_recycle[pre_bias]` | 28 | |
| `per_role_acquire[final]` | 28 | both arms, every arm |
| `per_role_recycle[final]` | 28 | |
| `per_role_acquire[host_roundtrip_temp]` | 14 | baseline arm only |
| `per_role_recycle[host_roundtrip_temp]` | 14 | |
| `all_bitexact` | **True** | every arm == frozen golden |
| `distinct_z_shas` | `{6c26bf5a…cfc00c}` | one SHA, the golden Z |
| `live_after_close` | **0** | physical storage + mapping → zero after close |
| `pool_enabled` | **True** | soak explicitly ran over pool (not allocator.empty) |

Golden Z SHA `6c26bf5a9db3bfcdf380d4aec901242301acc86f287779135db1164765cfc00c`
(unchanged from the frozen F-A3.3 driver).

## 5. TEST RESULTS (board-free)

* `test_qualcomm_hexagon_f_a3_11_two_arm_pool.py` — **4 pass** (four distinct
  roles including the two new ones; 28-arm soak zero window churn with per-role
  acquire/recycle envelope=28/pre_bias=28/final=28/host_roundtrip_temp=14; pool
  never missed; high-water=3 actual; live_after_close=0; pool_enabled=True;
  both arms bit-exact vs golden; pooled envelope with a live view blocks recycle
  until all views released).
* Combined F-A3.10 + F-A3.11 + driver + device-tensor: **59 pass** (was 55
  before this change; +4 from the new suite).
* Full **qualcomm** suite: **1581 pass**, 10 skipped, **2 fail** — the 2
  failures (`test_atomic_ops.py::test_atomic_add_device_tensor_error`,
  `test_errors.py::test_device_tensor_subscript`) are **byte-identical with and
  without this change** (proven by `git stash push` of the 4 modified files →
  both still fail with identical CUDA `AssertionError` → `git stash pop`
  restored). Both are pre-existing, unrelated to qualcomm, and caught by the
  broad `-k device_tensor` filter used during verification.

## 6. FILES

| file | change | sha256 (post-edit) |
|---|---|---|
| `device/hexagon_torch.py` | +2 role constants (`POOL_ROLE_ENVELOPE`, `POOL_ROLE_HOST_ROUNDTRIP`) after `POOL_ROLE_FINAL` | `e24c5806…03dd09cb` |
| `device/hexagon_device_tensor.py` | `_PoolBucket` +4 fields (n_acquire/n_recycle/checked_out/high_water), `acquire()`/`recycle()` increment per-bucket, +`per_role_stats()` method | `e64fa416…b5ad75f7` |
| `device/resident_q8_driver.py` | +`POOL_ROLES_TWO_ARM`, `reserve_q8_two_arm_pool`, `_two_arm_wrap_inputs`, `_run_resident_arm`, `_run_baseline_arm`, `_two_arm_schedule`, `run_q8_two_arm_soak` (additive; frozen F-A3.10 symbols untouched) | `09a75126…7202a9b6` |
| `test/…_f_a3_11_two_arm_pool.py` | two-arm pool suite (4 tests) | `1d704101…879ad522` |

## 7. STANDING CONSTRAINTS HONORED

不上板 (no board run) · 不 push · 不改 B 文件 · no amend/rebase (linear append) ·
NO new runner op (entire change is host Python; runner sees identical ops to
F-A3.10) · reserve/map all physical alloc BEFORE warmup · after seal only local
free-list acquire/recycle · pool miss fails loud (no degrade) · ownership
explicit via refcount baseline (no GC) · live/escaped tensors barred from the
free-list · recycle does NOT fake coherency clean (F-A3.8 state machine +
F-A3.9 K3 handle coherency naturally) · pooled envelope/host_roundtrip filled
via `buffer_copy_h2d` (stages INTO existing storage), NOT `copy_from_host`
(which would allocate and defeat the pool) · golden / dispatcher / K3 / ABI v3
/ control protocol v5 / 20% perf gate untouched.

## 8. NEXT (for B)

B incrementally builds from this commit. Because the runner / native / K3 input
blob are **unchanged**, B may reuse the existing accepted build artifacts and
audit only the allocator + driver wiring evidence:
* confirm all four per-chain roles (envelope, pre_bias, final,
  host_roundtrip_temp) are reserved before warmup and the pool is sealed;
* confirm the two-arm schedule runs over the sealed pool with `pool=pool`
  passed explicitly to the module (no optional param silently reverting to
  allocator.empty);
* confirm the 28-arm (14 A + 14 B, AB/BA) soak is local free-list only (no
  RPC), per-role acquire/recycle == {envelope:28, pre_bias:28, final:28,
  host_roundtrip_temp:14}, window alloc/release/mmap/munmap == 0, high-water
  actual (not hardcoded), live_after_close == 0, both arms bit-exact vs golden;
* confirm pooled envelope/host_roundtrip slots are filled via `buffer_copy_h2d`
  (NOT `copy_from_host`);
* run the 28-arm two-arm soak on silicon, then — if green — the first valid
  12-group perf trial against the F-B4.7 frozen gate.

**Phase F is NOT concluded** — full decode, KV/activation residency, and
end-to-end token/s remain.
