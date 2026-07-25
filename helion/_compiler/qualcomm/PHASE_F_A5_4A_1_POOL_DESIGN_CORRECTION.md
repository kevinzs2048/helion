# Phase F-A5.4a.1 — POOL DESIGN CORRECTION (append-only, docs-only)

**Track:** Worker-A (compiler emitter / runtime). Docs-only, append-only. This
file does NOT rewrite `b7414417` (the F-A5.4a design). It records, per Tech-Lead
adjudication, that the F-A5.4a **26-role** manifest and its derived counts are
**SUPERSEDED** by the frozen F-B6.5 contract, and restates the authoritative
23-role manifest that F-A5.4 implements.

**Authority.** The single source of truth is F-B6.5 `7a626bb5`, file
`test/qualcomm_phase_d/phase_f_b6_freeze/FB6_5_LIFECYCLE_CONTRACT.json`,
`contract_sha256 = 5a14e5db3b21e065c2198f1dcb6dadca7b301b157f298413af43909ea5f5428f`.
Numeric anchor F-B6.1 `72a8edb78dd0023310fbc1b64e7c62b6648a1229`.

**Standing constraints honored:** 不上板 · 不 push · 不改 B 文件 · no
amend/rebase/merge (linear append; `b7414417` untouched).

---

## 1. What is superseded in `b7414417`

| F-A5.4a (b7414417) — SUPERSEDED | F-B6.5 (7a626bb5) — AUTHORITATIVE |
|---|---|
| 26 roles / 26 buckets | **23 roles / 23 buckets** |
| 6 session-persistent (2 KV slabs + 4 weight/bias) | **2 session-persistent (KV slabs only)** |
| 10 resident free-list (envelope-in + 9 outputs) | **11 resident_io per-arm (adds `residual_input`)** |
| 10 baseline scratch | 10 baseline scratch (unchanged in count) |
| `n_acquire == n_recycle == 426` | **re-derived below (§3)** — old 426 MUST NOT be reused |
| free-list high-water = 3 | **re-derived below (§3)** — old value MUST NOT be reused |
| physical-alloc upper bound = 26 | **23** |

Two concrete defects in `b7414417`, both resolved by F-B6.5:

1. **`residual_input` was omitted.** The residual H2D input is a per-arm pooled
   `resident_io` role (fp32[1,768]). F-A5.4a listed only `cattn_act_envelope`
   as a pooled input. F-B6.5 has BOTH → 11 resident_io roles, not 10.
2. **weight/bias were mis-counted as pool roles.** `cattn_blob`, `cattn_bias`,
   `cproj_blob`, `cproj_bias` are **cold-loaded out of window and are NOT pool
   roles** (per the F-A3.11/F-A4.4 convention). F-A5.4a wrongly listed them as 4
   session-persistent roles. F-B6.5 keeps session-persistent = {`k_slab`,
   `v_slab`} only.

---

## 2. Authoritative 23-role manifest (verbatim from F-B6.5)

### 2.1 Session-persistent (2 roles) — reserve/load once, held all session

| role | dtype | shape | bytes | cap | max_concurrent | persistence |
|---|---|---|---|---|---|---|
| `k_slab` | float32 | (16,12,64) | 49152 | 1 | 1 | session_persistent |
| `v_slab` | float32 | (16,12,64) | 49152 | 1 | 1 | session_persistent |

Two SEPARATE storages; append_byte_offset 18432; row 3072B; never D2H; checked
out for the whole session; released only at close.

### 2.2 Per-arm resident_io (11 roles) — acquire/recycle every arm

| role | dtype | shape | bytes | produced/role | recycle-after |
|---|---|---|---|---|---|
| `cattn_act_envelope` | uint8 | (776,) | 776 | H2D input | K1 read |
| `residual_input` | float32 | (1,768) | 3072 | H2D input | K10 read |
| `cattn_pre_bias` | float32 | (1,2304) | 9216 | K1 (520) | K2 |
| `qkv` | float32 | (1,2304) | 9216 | K2 (514) | K4 |
| `scores` | float32 | (12,1,7) | 336 | K4 (522) | K5 |
| `probs` | float32 | (12,1,7) | 336 | K5 (523) | K6 |
| `ctx` | float32 | (1,768) | 3072 | K6 (524) | K7 |
| `ctx_requant_envelope` | uint8 | (776,) | 776 | K7 (526) | K8 |
| `cproj_pre_bias` | float32 | (1,768) | 3072 | K8 (525) | K9 |
| `attn_pre_res` | float32 | (1,768) | 3072 | K9 (514) | K10 |
| `attn_out` | float32 | (1,768) | 3072 | K10 (519) | after final D2H |

`residual_input` (the previously-omitted role) is here. K3/521 emits no
resident_io slot (appends into the persistent slabs, returns views).

### 2.3 Per-arm baseline_scratch (10 roles, dtype `opaque`, shape `["boundary"]`)

`baseline_scratch__{cattn_pre_bias, qkv, kv_k_read, kv_v_read, scores, probs,
ctx, ctx_act_u8, cproj_pre_bias, attn_pre_res}` — one per frozen F-B6
intermediate boundary; semantically isolated (no cross-role reuse even at equal
bytes). Acquired only on baseline arms.

### 2.4 NOT pool roles (cold-load, out of window)

`cattn_blob` (int8), `cattn_bias` (fp32), `cproj_blob` (int8), `cproj_bias`
(fp32) — cold-loaded once out of window, held resident, **not** pool roles.

---

## 3. Counts re-derived from F-B6.5 (old 426 / high-water 3 NOT reused)

Schedule (F-B6.5 `schedule`): total_arms 28 = 4 warmup + 24 measured; 14
resident + 14 baseline; ABBA; bootstrap_seed 20260723; 12 paired trials; bars
median ≥ 0.20 / CI95 LB ≥ 1.0.

**Per-role acquire / recycle:**

| role class | roles | acquired on | acquire/role | total acquire |
|---|---|---|---|---|
| session-persistent (KV) | 2 | once at reserve | 1 | 2 |
| per-arm resident_io | 11 | every arm (both A & B run all 10 kernels + 2 inputs) | 28 | 308 |
| per-arm baseline_scratch | 10 | baseline arms only | 14 | 140 |

* **n_acquire = 2 + 308 + 140 = 450**, derived fresh from the 23-role contract
  (NOT adjusted from the old 426, which is SUPERSEDED). The old 426 assumed 10
  per-arm resident roles (10×28=280); the corrected figure uses 11 per-arm
  resident roles (11×28=308) because `residual_input` is now pooled, and adds the
  2 session-persistent KV acquires explicitly.
* **n_recycle = 450** (everything acquired is recycled; KV slabs recycled at
  close; all per-arm slots recycled within their arm).
* **n_miss = 0** (post-seal unreserved role fails loud).
* **n_checked_out (post-soak) = 0.**

**Physical allocation upper bound = bucket_count = 23** (F-B6.5
`physical_allocation_upper_bound: 23`). This is the ONLY physical `buffer_alloc`,
all before warmup.

**High-water (peak concurrent checked-out, INCLUSIVE of the 2 pinned KV slabs):**
derived by walking the chain. The two KV slabs are checked out the whole session
(2). The per-arm peak of simultaneously-live slots is 3: either at a kernel whose
two inputs + one output are all live (e.g. K10: `residual_input` + `attn_pre_res`
+ `attn_out`), or at a baseline bounce (`residual_input` + the producer output +
its `baseline_scratch__*`). So **high_water = 2 + 3 = 5**. (The old doc's "3" was
free-list-only, EXCLUDING the pinned KV slabs, and is SUPERSEDED.) `residual_input`
is held for the whole arm, which is why the per-arm peak is 3 not 2.

**Timed-window churn (all 28 arms): ALL ZERO** —
`buffer_alloc / buffer_release / buffer_mmap / buffer_munmap / pool_miss = 0`
(F-B6.5 `window_churn_ops`). `live_after_close = 0` for KV slabs, all storage,
all mappings.

---

## 4. Transfer ledger (== F-B6.5 `resident_ledger` / `baseline_ledger`)

**Resident arm (timed window, ×14):** H2D = `{cattn_act_envelope:776,
residual_in:3072}`; final D2H = `{attn_out:3072}`; `host_intermediate_bytes = 0`;
`kv_d2h_bytes = 0`.

**Out of window (both arms):** `k_slab:49152` + `v_slab:49152` H2D cold-load,
listed separately, never re-transferred, never D2H.

**Baseline arm (timed window, ×14):** same ten kernels + same numeric recipe;
bounces the ten `intermediate_roundtrip_boundaries` (`cattn_pre_bias, qkv,
kv_k_read, kv_v_read, scores, probs, ctx, ctx_act_u8, cproj_pre_bias,
attn_pre_res`) each D2H→own scratch→H2D; `kv_d2h_bytes = 0` (KV slabs never
bounced — the read boundaries are the 21504B logical views, not the 49152B
slabs). Differs from resident ONLY by host round-trips.

This CORRECTION governs the F-A5.4 implementation. `b7414417` remains in history
unchanged; its §1.4 count table and §4 counts are superseded by §3 above.

