# Phase-D D-A3.4 — Q4 shape-class epilogue strategy search

**Verdict: `no_portable_shape_contract`.** No fixed `{(K,N) → fp32 epilogue}`
mapping over the four static GPT-2 projection shape classes makes the Q4 device
path align with torchao's greedy tokens on **both** the 3 formal prompts **and**
the 5 held-out prompts. Q4_long stays **blocked**. No new target / build ID was
created; no existing artifact, manifest, or identity was touched.

Machine-readable result: `phase_d_q4_shape_search/result.json`
(schema `phase_d.q4_shape_strategy_search.v1`).

## What was searched

- **Shape classes (4):** `768x2304` (c_attn), `768x768` (c_proj),
  `768x3072` (mlp.c_fc), `3072x768` (mlp.c_proj).
- **Portable epilogues (4):** `ascending`, `descending`, `fp64`, `ascale_term`.
  `pairwise` was pruned — see the pairwise audit below.
- **Space:** the full `4^4 = 256` fixed mappings. Every shape is searched (each
  can numerically change its projection output); the mapping depends only on
  `(K,N)` — never on layer, prompt, token, input data, or logit margin.
- **Invariant across all 256:** the corrected integer partial is byte-identical;
  only the fp32 epilogue reduction varies. All epilogues are v73-deterministic
  (no BLAS, no native tensor layout, no host-arch dependence).

## Acceptance bar (raised, 2nd relay)

A **winner** must pass all 16 greedy tokens on **all 3 formal** prompts AND
**all 5 held-out** prompts. A config that passes the 3 formal prompts but fails
any held-out is **overfit** and is rejected — no target/build ID.

## Result

| metric | value |
|---|---|
| configs evaluated | 256 / 256 (8 shards × 32) |
| formal-gate passers | 1 |
| overfit-rejected | 1 |
| **portable winners** | **0** |
| live shapes | all 4 (`768x2304`, `768x768`, `768x3072`, `3072x768`) |

### Baseline (all `ascending`)
Passes `short` + `mid`; fails `long` at **step 5** — the fp32 near-tie already
characterized in D-A3.3 (top-2 margin **0.0142**). This is why a mapping is
needed at all: some shape's reduction order must flip that near-tie without
breaking the two prompts that already pass.

### The sole formal-gate passer (idx 164) — overfit, rejected
`{768x2304: ascale_term, 768x768: fp64, 768x3072: ascending, 3072x768: fp64}`

- Formal: `short` ✓, `mid` ✓, `long` ✓ (all 16 tokens).
- Held-out: prompt #0 ✓; **prompt #1 fails at step 5** — token 262 vs ref 11,
  another fp32 near-tie (top-2 margin **0.0219**, logits −88.0715 vs −88.0934).

The one mapping that satisfies the 3 formal prompts does so by landing a
*different* near-tie the "right" way for those three sequences; on held-out
prompt #1 the same reduction order lands the near-tie the wrong way. That is the
definition of overfit: it fits the formal acceptance set, not a `(K,N)` contract.

This reproduces the D-A3.3 finding one level up: the Q4/torchao divergence is a
collection of genuine fp32 near-ties (margins ~0.014–0.022) whose outcome is set
by the exact reduction order, and no shape-only, BLAS-free, layout-free ordering
resolves *all* of them simultaneously across formal + held-out.

## Pairwise pruning proof (Tech-Lead hard gate #3)

`pairwise` was pruned as a duplicate of `ascending`. Confirmed empirically on the
**actual corpus**, not just in theory:

- Method: bitwise `uint32` compare of `epilogue(pairwise)` vs
  `epilogue(ascending)` at **every** projection over all 3 formal + 5 held-out
  prompts, greedy 16 tokens.
- Result: **6,144 calls / 24,302,592 elements / 0 mismatches / max_ulp = 0**,
  across all four shape classes.
- Reason: numpy sums a length-`D` axis sequentially when `D ≤ 128`; both `D`
  values here (`K768 → D=3`, `K3072 → D=12`) are `≤ 128`, so `stack().sum(0)`
  reduces in the same order as the ascending loop.

Verdict `redundant_bit_identical` ⇒ the 256-config space is complete without
`pairwise`; no 625-config expansion is required.
(`phase_d_q4_shape_search/pairwise_audit.json`.)

## Reproducibility (hard gate #2)

`phase_d_q4_shape_search/reproducibility.json`:

- torch `2.12.0+cpu`, torchao `0.17.0+git02105d46`, numpy `2.4.4`,
  transformers `5.0.0rc1`.
- BLAS threads pinned to 1 (`OMP/MKL/OPENBLAS=1`, `torch.set_num_threads(1)`) —
  shard processes don't oversubscribe and the `m ≤ 65` matmuls stay order-stable.
- `model_state_sha256 = dba84d2c855de566…` (matches the D-A3.2 frozen model
  fingerprint).
- `candidate_set_sha256 = 9419f51e2b0f2daa…`, size 256.

## Round-1 ↔ round-2 consistency

Round 1 (long-first gate ordering) and round 2 (full 3-prompt evaluation, needed
so every config carries per-prompt first-error info) reach the **same**
acceptance: `no_portable_shape_contract`, with the identical sole gate-passer
`{768x2304: ascale_term, 768x768: fp64, 3072x768: fp64}` overfit-rejected.

## Files

- `result.json` — merged candidate matrix + verdict (schema
  `phase_d.q4_shape_strategy_search.v1`); embeds reproducibility, raw-shard
  SHA-256s, round-consistency, pairwise audit, per-shape live/dead status, the
  overfit config's formal+held-out first-error detail, and the full 256-row
  matrix (each row: per-prompt first-failure step / candidate+ref token / logits
  / top-2 margin).
- `shard0.json … shard7.json` — raw per-shard outputs (SHAs embedded in result).
- `pairwise_audit.json` — bitwise pairwise-vs-ascending proof.
- `reproducibility.json` — environment / model / candidate-set fingerprints.
- `search.py`, `merge.py`, `pairwise_audit.py`, `reproducibility.py` — the
  host-replay scripts (deterministic; no board).

## Boundaries honored

- No new Q4 target / build ID. No manifests generated.
- `807eb63c…` corrected-partial and `1bad9fa3…` Gap-B epilogue identities
  untouched. No board run — host replay only.
- No hand-tuned constants; the mapping depends solely on `(K,N)`; no
  layer/prompt/token/data branching.

## Consequence

Under Phase-D's current dual-dtype acceptance (Q4 must align with torchao **and**
the host reference), Q4_long is a genuine contract-level blocker. Q8 end-to-end
on-device (D-B3.1, `b80e2c10`) stands as an independent completed sub-milestone,
but Phase D cannot be marked complete on the current definition. Whether Q4
becomes a separately-scoped item or the Phase-D acceptance range is revised is a
scope decision for Tech-Lead / PM — not something to resolve by silently
relaxing the bar here.
