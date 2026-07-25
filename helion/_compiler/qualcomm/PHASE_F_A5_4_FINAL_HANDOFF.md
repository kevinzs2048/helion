# Phase F-A5.4 FINAL HANDOFF (authoritative, docs-only reconciliation)

**Track:** Worker-A (compiler emitter / runtime). Board-free, docs-only. NO board,
NO push, NO B-file edits, append-only.

This is the **authoritative** F-A5.4 HANDOFF. It supersedes the HANDOFF text that
was co-committed with the test in `58614bd0` (that combined commit is retained as
history but did NOT satisfy the docs-only HANDOFF separation discipline; see §4).
It records nothing new about runtime — code and lifecycle are frozen — it only
reconciles three P2 documentation items adjudicated by Worker-B's F-B6.6.

## Lifecycle acceptance (cited, not claimed)

Worker-B's F-B6.6 lifecycle adjudication `794fec7d` returned
**`F-A5.4 LIFECYCLE_SEGMENT_PASS`** for the board-free 23-role two-arm soak.
This HANDOFF cites that verdict. It does **NOT** claim any real-board correctness
or any attention performance result — board binding remains UNSET; no
PROMOTE/NO_PROMOTE exists for attention.

## Object anchors (full 40-hex)

- F-A5.4a.1 pool-design correction (docs-only): `207e89a938efd564d45e8161cbeb9bc0200e07fe`
- F-A5.4 code (code-only): `815626b56aab6061ce745a0bb50cf28a995dec31`
  - `M helion/_compiler/qualcomm/device/hexagon_torch.py`
  - `M helion/_compiler/qualcomm/device/resident_attention_driver.py`
- F-A5.4 board-free test + first (co-committed) HANDOFF: `58614bd00ff16e17749e06875c051f54a9171f89`
  - `A test/test_qualcomm_hexagon_f_a5_4_two_arm_soak.py`
  - `A helion/_compiler/qualcomm/PHASE_F_A5_4_HANDOFF.md`
- Worker-B lifecycle verdict: F-B6.6 `794fec7d` (LIFECYCLE_SEGMENT_PASS)
- Numeric anchor: F-B6.1 `72a8edb78dd0023310fbc1b64e7c62b6648a1229`;
  golden `attn_out_sha256 = e2de63181fe2bd4ec94e7d03f51167c040912d32a703d8f54e27125c73064f6e`

## P2 reconciliation 1 — high-water: estimate 5 → MEASURED 7

The F-A5.4a.1 correction doc §3 carried a linear-chain **estimate of 5**. The
board-free instrumented 28-arm soak MEASURES a global concurrent-checkout peak of
**7**, composed of:

- **2** pinned session-persistent KV slabs (`k_slab` + `v_slab`) — the frozen
  F-B6.5 high-water definition counts pinned slabs; and
- **5** per-arm baseline free-list peak. Composition at first peak:
  `{k_slab, v_slab, residual_input, scores, baseline_scratch__qkv,
  baseline_scratch__kv_k_read, baseline_scratch__kv_v_read}`. The peak arises
  because the baseline arm's `qkv` fans out (K2 → K3 + K4) and `kv_v_read` is
  bounced before its K6 consumption.

`2 + 5 = 7`. B's F-B6.6 adjudicated the frozen contract requires the high-water be
*bounded* (not pinned at 5), and that measured 7 is correct; the doc estimate 5 is
the P2 correction recorded here. No frozen ledger or numeric recipe was altered.

## P2 reconciliation 2 — D2H terminology (slab vs read-view)

The blanket `kv_d2h=0` is split into two precise terms:

- **`kv_slab_d2h = 0`** — neither the resident arm nor the baseline arm ever
  transfers the whole 49152 B KV slab device→host. This is what the frozen
  ledger's `kv_d2h=0` was asserting.
- **`kv_read_view_d2h`** — the 21504 B (7×12×64 fp32) K/V read VIEWS:
  - resident arm = **0** (views stay resident as descriptors);
  - baseline arm = **2 × 21504 B** — these ARE two of the ten frozen baseline
    round-trip boundaries `[9216,9216,21504,21504,336,336,3072,776,3072,3072]`.

So the baseline arm does bounce the two KV read-views host-side; it never bounces
the slabs. The frozen `kv_d2h=0` refers strictly to the slab, and this split makes
that explicit — the performance comparison object is unchanged.

## P2 reconciliation 3 — HANDOFF commit separation

`58614bd0` co-committed the test file and the first HANDOFF, violating the
docs-only HANDOFF separation discipline. This docs-only commit restores an
independent authoritative HANDOFF and is the one to archive.

## Frozen soak evidence (board-free, unchanged)

- schedule: 28 arms = 4 warmup + 24 measured, AB/BA (14 A / 14 B)
- resident arm: H2D `[776,3072]` / D2H `[3072]` / intermediate 0 / kv_slab_d2h 0;
  invoke order `[520,514,521,522,523,524,526,525,514,519]`
- baseline arm: 12 H2D / 11 D2H at ten boundaries
  `[9216,9216,21504,21504,336,336,3072,776,3072,3072]`
- window (post-seal, 28 arms): buffer_alloc/release/mmap/munmap/pool_miss all 0
- pool_stats: n_acquire 450 == n_recycle 450, n_miss 0, n_checked_out 0;
  per-role: 2 KV each ×1, 11 resident_io each ×28, 10 baseline_scratch each ×14
- physical alloc: exactly 23 reserve-time buffer_alloc (one per bucket); 0 in-window
- golden: all_bitexact True; distinct_out_shas == {e2de6318…3064f6e}; live_after_close 0

## Regression (parent = 58614bd0 tree)

`pytest test/ -k qualcomm -q -p no:cacheprovider` → **19 failed / 1832 passed /
10 skipped**, exit 1, 814.59 s. The 19 are exactly the pre-existing baseline
(Q4/Q8/phase-D build-identity + manifest + t1_transport, all needing the DSP6
cross toolchain). Zero F-A5 failures — **regression delta = 0**.

## Status

Docs-only, append-only. NOT pushed. Attention/KV board-free implementation +
lifecycle accepted; real-board correctness and performance remain unproven; full
decode / cross-layer / cross-token residency and end-to-end token/s remain open.
Phase F NOT concluded.
