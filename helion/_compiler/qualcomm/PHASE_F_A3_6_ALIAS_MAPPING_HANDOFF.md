# PHASE F-A3.6 HANDOFF — ALIAS-AWARE RESIDENT FD MAPPING (GENERIC RUNNER DEDUP)

**From:** Worker-A (Helion compiler emitter/runtime track)
**Accepts:** B's real-board finding — P0 passed, **P1 failed on the first K1
invoke** because two views of one resident allocation carry the same rpcmem
`fd`, and `runner.cpp::invoke_resident` mapped every operand fd unconditionally
(one `fastrpc_mmap` + one `fastrpc_munmap` per operand). Two aliasing operands
therefore double-registered — and double-released — the same fd, which the DSP
rejects.
**Code commit:** `78b0061f07d31963f79ab74f82e98bca386dcb71`
**Parent (route (b) HANDOFF tip):** `762d3282…`
**Handoff commit:** `<this file>`
**Branch:** `phase-f-device-tensor` (linear append; no amend/rebase of any
committed SHA). Board-free. Not pushed. No Worker-B file touched.

---

## 1. WHAT CHANGED, AND WHY IT IS A GENERIC DEDUP (NOT AN OPERAND-MERGE HACK)

The remedy is a **generic runner dedup**, applied to *all* input + output
operands of a single `invoke_resident` — not a special-case merge of act/qparam.
Given the operand set, the runner builds a **unique mapping table keyed by
`(fd, mapping_generation)`** so each unique fd is `fastrpc_mmap`-ed **exactly
once** and `fastrpc_munmap`-ed **exactly once**, while every operand keeps its
own `byte_offset` / `span` / per-operand evidence downstream. Aliasing operands
collapse to one mapping; nothing is dropped.

The dedup + all-or-rollback registration is factored into a **pure C header**,
`helion_resident_map_plan.h` — no fastrpc / DSP / rpcmem dependency — so it is
**unit-testable off-board**. `runner.cpp` supplies the actual map/unmap via two
**non-capturing function-pointer hooks** (they convert to the planner's C
function-pointer types); the executor guarantees that if any single unique-fd
registration fails, every already-registered unique fd is released in reverse
order and **the kernel never runs**.

## 2. CONTRACT ENFORCED BY THE PLANNER

| Situation | Result |
|---|---|
| Same fd, same generation, same storage (aliasing view) | Collapse to one unique slot; both operands keep own descriptor |
| Same fd, **different** generation | Reject `HEX_ERR_RES_STALE_GEN`, `conflict_operand` set, kernel does not run |
| Same fd/generation, **inconsistent** `storage_bytes` | Reject `HEX_ERR_RES_STORAGE_SKEW`, kernel does not run |
| `n < 1` or `n > HELION_RESIDENT_MAP_MAX_OPERANDS` (=4) | Reject `HEX_ERR_RES_OOB` |
| A unique-fd registration fails part-way | Roll back every already-registered unique fd (reverse order); `*mapped_ok = 0`; return `HEX_ERR_RES_MAP_FAILED`; kernel does not run |
| All unique fds map | `*mapped_ok = n_unique`; kernel runs; caller unmaps per unique fd after the kernel |

Different offset/span on the same fd is a **legal view** — the planner only
decides which fds to register; each operand still packs its own descriptor.

## 3. THE EXACT P1 K1 SHAPE, PINNED BOARD-FREE

`act` (fd 10) and `qparam` (fd 10) are two views of one resident allocation;
`blob` (fd 11) is independent; `output` (fd 13). **4 operands → act/qparam
collapse → 3 unique fds → 3 mmap / 3 munmap** (or, in the no-output K1 subcase,
3 operands → 2 unique → the canonical **2 mmap / 2 munmap**). The
operand→unique index map preserves every operand, so per-operand
`byte_offset`/`span`/evidence survive the collapse.

## 4. BEHAVIOUR RETAINED (UNTOUCHED SURFACES)

- **776B evidence envelope layout** — unchanged.
- **Dispatcher / public torch ops (modes 513/514)** — unchanged; 513→514
  bit-exact and per-operand evidence stay green.
- **ABI (`helion_hexagon_abi.h`), golden SHAs, native Q8 kernel** — unchanged.
- Only the per-operand `fastrpc_mmap`/`fastrpc_munmap` loop in
  `invoke_resident` changed; it now maps per **unique fd**.

## 5. FILES TOUCHED (DELIVERY TREE AT CODE COMMIT `78b0061f`)

```
b2b6e02e07adc78e4c9fd6b78bcbd27cce8e9a3b0c8e38515853a9944727c709  helion/_compiler/qualcomm/device/runner.cpp
4542083de5bfb3d23b8e69a4bb88cc40aadf523101dde96ecae6f61a902ca79d  helion/_compiler/qualcomm/device/helion_resident_map_plan.h
a5a72cd68b0c8e51670edebd046855022d5e81fe607ccce3cd45af1af7d9e7d5  test/test_qualcomm_hexagon_f_a3_6_alias_mapping.py
```
Diffstat vs `762d3282`: `runner.cpp` +81/−20 (per-operand loop replaced by the
planner-based unique-fd map/unmap); 2 new files (pure-C planner header + its
board-free suite). `git diff --check` clean. No ABI, golden, dispatcher, native
`.c`, 776B envelope, manifest, canonical, or B-owned file touched.

## 6. COMPILE + TEST LEDGER (BOARD-FREE; conda env `main`)

- **C++ construct check:** the F-A3.6 runner constructs (non-capturing lambda →
  C function-pointer conversion, block-local `struct MapCtx`, executor call)
  compiled against the **real** `helion_resident_map_plan.h` as C++14 with
  `-Wall -Wextra`, `-fsyntax-only` — clean. (Full `runner.cpp` needs the
  out-of-tree Hexagon SDK — `<remote.h>`/`<AEEStdDef.h>`/`rpcmem.h` — so it is
  not fully in-tree compilable; the isolated construct check covers the new
  code.)

```
F_A3_6_ALIAS_MAPPING          15 passed  (5 dedup [P1 shape, 2-independent, in/out share,
                                          all-one-fd, single], 3 consistency [stale-gen,
                                          storage-skew, over-capacity], 4 apply/rollback
                                          [success maps-once, 2-unique shape, 2nd-fd fail
                                          rolls back + zeroes, 1st-fd fail rolls back nothing],
                                          3 runner-routes-through-planner structural)
F_A3_4_MULTIINPUT_ENTRY + F_A3_5_DISPATCHER + F_A3_5_LEGACY_IDENTITY: 49 passed (bundle)
-----------------------------------------------------------------
FULL BOARD-FREE QUALCOMM F_A2/F_A3/RESIDENT/PHASE_E SWEEP:
  365 passed, 10 skipped, 3 pre-existing warnings
  (warnings: 1 experimental-backend notice; 2 intentional-overflow in
   test_swapped_order_diverges)
```

## 7. SCOPE DISCIPLINE

Not pushed. No board run. No Worker-B file touched. No amend/rebase of any
committed SHA. Fix is confined to the `invoke_resident` mapping loop + one new
pure-C planner header + its board-free suite.

**Awaiting B:** clean-worktree re-run + real-board re-trial confirming P1 now
maps each unique fd once (2 mmap / 2 munmap for the act/qparam-share-fd shape),
513→514 bit-exact, per-operand evidence intact, and no double-registration
reject on the first K1 invoke.
