# PHASE F-A3.9 HANDOFF — DSP-SIDE CACHE MAINTENANCE (K3)

**From:** Worker-A (Helion compiler emitter/runtime track)
**Accepts:** B's real-board **C1–C6 silicon matrix** — neither the map order
(F-A3.7) nor the uncached alloc flag (F-A3.8, real-board **SMOKE_FAIL**
`a5503d44`: uncached alloc did not restore K1 and *added* nondeterminism) is a
sufficient condition for K1 `pre_bias` bit-exactness. The only fully-passing
mechanism is **K3: DSP-side dcache maintenance** in the resident invoke path.
**Judge frozen first:** B's **F-B4.6** immutable commit
`e0de0e4304886ff9f0f1aca9bf5a7bd6c9d97d44`
("freeze K3 DSP-cache-maintenance machine gate before A ships F-A3.9") landed
before this code commit, per the confluence order.

**Code commit:** `dc5cac7c1a93c0846249753704ad06fdaa86e600`
**Parent (F-A3.8 HANDOFF tip):** `bf80fb46d43006a8bd8648b56e4ac0610a62863f`
**Handoff commit:** `<this file>`
**Branch:** `phase-f-device-tensor` (linear append; no amend/rebase of any
committed SHA). Board-free. Not pushed. No Worker-B file touched.
The 20% perf bar is NOT lowered; Q8 numerics / golden / dispatcher unchanged;
resident ABI stays **v3** (112B descriptor / 192B evidence unchanged).

---

## 1. ROOT CAUSE (B-decided, silicon evidence)

Under F-A3.7 resident buffers are held `FASTRPC_MAP_FD`-mapped across invokes;
that map type makes the caller responsible for CPU/DSP cache maintenance
(`incs/remote.h`). F-A3.8 tried to discharge that with an **uncached** rpcmem
alloc, but B's C-matrix showed on silicon that the uncached alloc was live and
K1 `pre_bias` was **still** non-deterministic — so the alloc flag is *not* a
sufficient correctness condition and is **not relied on here as a proof**. The
sufficient mechanism is explicit DSP-side dcache maintenance in the invoke path:

  before the kernel reads an input : **invalidate** DCache over its range
  after  the kernel writes output  : **flush/writeback** DCache over its range

So the DSP core observes the freshly-copied host bytes (invalidate drops stale
cached lines before the read) and the host observes the freshly-written DSP
bytes (flush writes the DSP's dirty lines back before readback / before a
K1→K2 hand-off consumes the output by reference).

## 2. SDK BASIS (verified against installed Hexagon SDK 6.5.0.0, v73)

DSP-side primitive:

    int qurt_mem_cache_clean(qurt_addr_t addr, qurt_size_t size,
                             qurt_mem_cache_op_t op, qurt_mem_cache_type_t type)

`rtos/qurt/compute<arch>/include/qurt/qurt_memory.h`. Ops (`qurt_types.h`):
`QURT_MEM_CACHE_INVALIDATE` (before read), `QURT_MEM_CACHE_FLUSH` (after write),
`QURT_MEM_CACHE_FLUSH_INVALIDATE`; type `QURT_MEM_DCACHE`. Cache-line 64B
(`QURT_SYSENV_L2_CACHE_LINE_SIZE`, pinned at 64 for v73 — a runtime parameter,
not baked into the header). **There is NO host-side per-range cache-sync API in
this SDK** (rpcmem.h / remote.h expose none), so the maintenance MUST run on the
DSP.

## 3. THE FIX

### 3.1 Pure-C K3 layer — `helion_resident_cache_maint.h`
`sha256 5c5ab3573a887d2684cff249c97b192011e9e4f5b27fc0557a78c78955468d32`

No fastrpc/rpcmem/qurt/DSP dependency — range aggregation, 64B alignment and
strict op-ordering are unit-testable off-board. Header-local op codes
(`INVALIDATE 1 / FLUSH 2 / FLUSH_INVALIDATE 3`); the DSP seam maps them to the
`QURT_MEM_CACHE_*` enum. One op hook:

    int op_fn(void *ctx, long long addr, long long size, int op)

Entry points:
* `helion_resident_cache_invalidate_inputs(ranges, n, line, op_fn, ctx, l)` —
  Pass 1 validates every range (OOB / negative span → `HEX_ERR_RES_OOB`, **no op
  issued**); Pass 2 merges by `fd` (first-seen order) into `[min_addr, max_end)`
  windows so aliasing views of one storage become a single invalidate, distinct
  fds never cross-merge; Pass 3 issues one 64B-aligned invalidate per merged
  group in order. Hook failure → `HEX_ERR_RES_CACHE_MAINT`, stops immediately.
* `helion_resident_cache_flush_output(fd, addr, byte_offset, span,
  storage_bytes, line, op_fn, ctx, l)` — OOB check, one 64B-aligned flush.
* Alignment: start floored, end ceiled to `line`.
* Ledger counts DSP cache ops (`n_invalidate` / `n_flush`) — a **separate**
  ledger from the F-A3.8 host↔device sync ledger. A DSP invalidate/flush is not
  a host sync and is not conflated with one.

### 3.2 Seam — `skel_wrapper.c`
`sha256 5c2e04c4399b3d0b9303b88b6244d737a2bf435532162acd93cc5a5431400780`

On the DSP (`#ifdef __hexagon__`) the hook `helion_resident_dcache_op` calls
`qurt_mem_cache_clean(addr, size, <op>, QURT_MEM_DCACHE)`; off-board it is a
success no-op (exercises the ordering/merge/alignment logic without QURT, leaves
numerics unperturbed). `helion_hexagon_run_resident` builds a
`helion_resident_cache_range[]` from the descriptor (fd, resolved addr,
byte_offset, span, storage_bytes) and calls, per invoke, in fixed order:
**invalidate inputs → helion_resident_kernel_entry → flush output** (output flush
only if the kernel returned `HEX_OK`). The seam includes `qurt_memory.h`
directly, not the umbrella `qurt.h`.

### 3.3 ABI — `helion_hexagon_abi.h` / `abi.py`
`abi.h sha256 49560d77a970e34bf848ede40076e91de38624b0b7f61b9e2bf5af24f795f71f`

New **resident-only** error `HEX_ERR_RES_CACHE_MAINT = 1111` (1100 band → legacy
1000–1006 identity untouched; `rc_band` = `abi_error`; distinct from
`HEX_ERR_RES_MAP_FAILED`). Additive only — no version bump; renderer-vs-file
guard passes.

### 3.4 Build — `hexagon_cross.py`

`include_flags` gains `-I<sdk>/rtos/qurt/compute<dsp_arch>/include/qurt` so the
on-board resident skel resolves `<qurt_memory.h>` (a single -I resolves the
whole `qurt_*` chain it angle-includes). The K3 header is fingerprinted on its
own key `resident_cache_maint_sha256` because `wrapper_sha256` hashes only
`skel_wrapper.c`, not its transitive headers — an edit to the K3 header must
invalidate the object.

## 4. DSP ARTIFACT EVIDENCE (real hexagon-clang -mv73 cross-compile)

* **Skel:** `libhelion_hexagon_skel.so`
* **DSP_MACHINE:** `QUALCOMM DSP6 Processor` (passes `assert_hexagon_elf`)
* **SO_SHA256:** `b517149d19626e8506e51eb75af40072dca7ff70110fbaaca955d659c3974e46`
  (resident-only build; build_id `dc18acf3eb737f2e` — non-reproducible bytes will
  differ per build machine; symbols/callgraph below are the invariant)

Cache symbols (`readelf -sW`):
| symbol | bind | note |
|---|---|---|
| `helion_resident_cache_invalidate_inputs` | GLOBAL FUNC | defined |
| `helion_resident_cache_flush_output` | GLOBAL FUNC | defined |
| `helion_resident_cache_ledger_init` | GLOBAL FUNC | defined |
| `helion_resident_dcache_op` | LOCAL FUNC | seam hook (DSP) |
| `qurt_mem_cache_clean` | UND | bound by QURT on-board |

Callgraph (relocations, `readelf -rW`):
`helion_hexagon_run_resident` → `helion_resident_cache_invalidate_inputs`,
`helion_resident_kernel_entry`, and (via `helion_resident_dcache_op`)
`qurt_mem_cache_clean`.

## 5. RANGE LEDGER (per-invoke, from the pure-C layer)

* **K1 (mode 513):** IN0 act `[0,768)` + IN2 qparam `[768,776)` share fd (776B
  envelope) → **1** merged 64B-aligned invalidate; IN1 packed blob (distinct fd)
  → **1** invalidate ⇒ `n_invalidate=2`. Output pre_bias fd → **1** flush
  (device-resident for K2) ⇒ `n_flush=1`.
* **K2 (mode 514):** IN0 pre_bias (K1's output, by reference) + IN1 bias
  (distinct fd) → **2** invalidates; final output → **1** flush.
* In-place operand (input fd == output fd): invalidate (read, before) and flush
  (write, after) are **separate** ops — they do not collapse.
* Order invariant: every input-invalidate precedes the single output-flush.

## 6. TEST RESULTS (board-free)

* `test_qualcomm_hexagon_f_a3_9_cache_maint.py` — **23 pass** (error code /
  op-kind / 64B alignment / act+qparam merge / distinct-fd no-merge / OOB /
  negative span / hook-failure midway-stop / flush op-kind+alignment+OOB+failure
  / strict order / K1+K2 shapes / in-place alias).
* Native-artifact gate `test_..._f_a3_4_native_artifact_gate.py` — **pass** (real
  DSP6 cross-compile now resolves `<qurt_memory.h>`; the qurt.h-not-found blocker
  is closed).
* F-A2.5 resident-only guard — **14 pass** (guard rewritten to a preprocessor
  stack walk; invariant unchanged).
* Full **F-A3** board-free gate: **217 pass**. Full **F-A** suite: **333 pass**,
  0 fail. Legacy mode-512/256 identity (cid/deps_sha/pool-key) unchanged.

## 7. STANDING CONSTRAINTS HONORED

不上板 (no board run) · 不 push · 不改 B 文件 · no amend/rebase (linear append) ·
golden / dispatcher / 20% perf gate untouched · uncached flag NOT used as a
correctness proof · DSP cache ops NOT counted as host sync · new error code in
the resident-only 1100 band. The design-review memo
`PHASE_F_A3_9_DESIGN_REVIEW.md` remains **uncommitted** (does not enter the
artifact/evidence chain).

## 8. NEXT (for B)

B incrementally builds from `dc5cac7c`, cross-checks against the F-B4.6 gate
`e0de0e43`, runs the silicon smoke (≥5 deterministic runs, all bit-exact) and
the single 12-group perf trial. **Phase F is NOT concluded.**
