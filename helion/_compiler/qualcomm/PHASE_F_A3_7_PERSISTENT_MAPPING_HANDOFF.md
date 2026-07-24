# PHASE F-A3.7 HANDOFF — PERSISTENT RESIDENT FD MAPPING (OUT-OF-WINDOW REGISTRY)

**From:** Worker-A (Helion compiler emitter/runtime track)
**Accepts:** B's real-board F-A3.6 verdict — rc=1105 CLEARED, `SMOKE_PASS`
bit-exact on silicon, output in the unified map lifecycle, residency ledger
correct — but the frozen perf trial was **NO_PROMOTE** (median gain
~14.5–15.9% < the 20% bar; CI95 LB clears). Root cause: every `invoke_resident`
still paid one `fastrpc_mmap` + one `fastrpc_munmap` per unique fd **on the hot
path**, inside the measurement window.
**Code commit:** `a27fcc6e15d5715dd1835518a7b10ac923b2469a`
**Parent (F-A3.6 HANDOFF tip):** `20595aff…`
**Handoff commit:** `<this file>`
**Branch:** `phase-f-device-tensor` (linear append; no amend/rebase of any
committed SHA). Board-free. Not pushed. No Worker-B file touched.
The 20% perf bar is NOT lowered.

---

## 1. WHAT CHANGED — LIFECYCLE OUT OF THE HOT PATH

F-A3.6 deduped the FastRPC registrations **within** a single `invoke_resident`
(each unique `(fd, generation)` mapped once per invoke). That killed the
double-registration DSP reject, but the map/unmap syscalls still ran inside the
timed window on every invoke.

F-A3.7 moves the registration **lifecycle** into a persistent session registry:

* each resident storage is mapped **at most once**, out of the measurement
  window (at `buffer_alloc`), never inside `invoke_resident`;
* `invoke_resident` does descriptor validation + a **map-HIT lookup only** —
  zero `fastrpc_mmap` / `fastrpc_munmap` in the warm window;
* `buffer_release` unmaps a storage exactly once; `context_reset` / `close`
  unmap every storage and clear the table;
* aliasing views of one allocation share the single mapping (offset/span differ
  downstream, not in the registry);
* a stale generation / inconsistent `storage_bytes` is an explicit reject, never
  a transparent rebuild;
* a mid-prepare map failure rolls back **every** mapping that prepare performed
  (resources zeroed), leaving the registry exactly as before the call; the
  kernel never runs against a partial mapping.

The registry is a **pure C header** — `helion_resident_map_registry.h` — that
reuses the frozen `helion_resident_map_plan.h` for per-prepare operand dedup +
consistency, so it is **unit-testable off-board** with no fastrpc / DSP / rpcmem
dependency. `runner.cpp` supplies the actual map/unmap via two **non-capturing
function-pointer hooks**:

* `registry_map_hook(ctx, fd, storage_bytes)` → `fastrpc_mmap(...)` at
  `buffer_alloc`; returns non-zero on failure to trigger prepare rollback;
* `registry_unmap_hook(ctx, fd)` → `fastrpc_munmap(...)` at
  `buffer_release` / `context_reset` / `close`.

## 2. MAP-COUNT LEDGER (in-window vs out-of-window)

| Site | runner.cpp | Registry call | fastrpc_mmap | fastrpc_munmap |
|---|---|---|---|---|
| session open | `helion_hexagon_open` | `_registry_init` | — | — |
| **buffer_alloc** (OUT of window) | ~L1405 | `_registry_prepare` | **once / unique fd** (via map hook) | — |
| **invoke_resident** (IN window) | ~L1682 | `_registry_lookup` | **0** | **0** |
| buffer_release (OUT of window) | ~L1510 | `_registry_release` | — | once (via unmap hook) |
| context_reset / close (OUT of window) | ~L1169 / ~L1538 | `_registry_reset` | — | once / live storage |

The only `fastrpc_mmap` / `fastrpc_munmap` call sites in the whole runner are the
two hook bodies (`registry_map_hook` ~L756, `registry_unmap_hook` ~L761), and
they are driven exclusively by `_prepare` / `_release` / `_reset` — all outside
the timed window. The `invoke_resident` block contains **no** `fastrpc_mmap` /
`fastrpc_munmap` token; it calls `helion_resident_registry_lookup` and, on a HIT,
`helion_hexagon_run_resident`. This is the whole F-A3.7 gain: the warm chain
(513→514) pays zero map/unmap syscalls.

The registry `storage_bytes` recorded at `buffer_alloc` is `nb`, which
`resolve_operand` already requires to equal the invoke-time descriptor
`storage_bytes` (== `rb.nbytes`), so the warm lookup HIT is bit-exact — no skew,
no rebuild.

## 3. REGISTRY CONTRACT (enforced board-free)

| Situation | Result |
|---|---|
| unique fd not yet mapped | `map_fn` once; entry added; `n_map_calls++` |
| re-prepare an already-mapped fd, identity agrees | no second map (idempotent) |
| aliasing operands (same fd) in one prepare | collapse to one map / one entry |
| already-mapped fd, **different generation** | `HEX_ERR_RES_STALE_GEN`, nothing new mapped |
| already-mapped fd, **inconsistent storage** | `HEX_ERR_RES_STORAGE_SKEW`, nothing new mapped |
| `n_entries >= HELION_RESIDENT_REGISTRY_MAX` (=64) | `HEX_ERR_RES_OOB`, rollback this call |
| a `map_fn` fails part-way | roll back every storage THIS prepare mapped (reverse order), restore pre-call state, `HEX_ERR_RES_MAP_FAILED`, kernel never runs |
| warm lookup, fd not registered | `HEX_ERR_RES_UNKNOWN_FD` (prepare-contract violation, never a lazy map), `n_lookup_miss++` |
| warm lookup, all hit | `HEX_OK`, `n_lookup_hit++`, **maps nothing** |
| release a never-registered fd | `HEX_ERR_RES_UNKNOWN_FD` (double-free / wrong id, never a silent no-op) |
| FD reuse after release | legal: old identity gone, fresh `(fd, gen, storage)` maps clean |

`HELION_RESIDENT_MAP_MAX_OPERANDS = 4` (3 inputs + 1 output per invoke);
`HELION_RESIDENT_REGISTRY_MAX = 64` (distinct storages per session).

## 4. BEHAVIOUR RETAINED (UNTOUCHED SURFACES)

- **Q8 numerics, native Q8 kernel** — unchanged.
- **Dispatcher / public torch ops (modes 513/514)** — unchanged; 513→514
  bit-exact, per-operand evidence intact.
- **776B evidence envelope layout** — unchanged; the invoke reply still
  transcribes the DSP-authored `magic` / `operands[]` / `in0` / `out` records
  and adds only the existing `mapping:"hit"|"miss"` field (now sourced from the
  registry lookup instead of the per-invoke apply).
- **ABI (`helion_hexagon_abi.h`), golden SHAs, mode selectors, B judge files** —
  unchanged.
- Only the `invoke_resident` mapping loop, the `buffer_alloc` / `buffer_release`
  / `context_reset` / `close` / session-open sites changed.

## 5. FILES TOUCHED (DELIVERY TREE AT CODE COMMIT `a27fcc6e`)

```
0ec66566a6d19bef33743d648f93cbfc60141813a778f4f061f4556666cce742  helion/_compiler/qualcomm/device/runner.cpp
52180f9e1f14fceafdda66d4f8f631717fe3d8feea6f68726f951b09ba58d5a0  helion/_compiler/qualcomm/device/helion_resident_map_registry.h
1a1500d7206645ee56871f7f183ae0ebba98bd8a73ff873a0bf1fa2aca215d78  test/test_qualcomm_hexagon_f_a3_7_persistent_mapping.py
8ee365bc6cd2310f19ab97392320724eb6f9dbbf6a391d6c3ffdcfebb5b091c4  test/test_qualcomm_hexagon_f_a2_2_resident_entry.py
bdc45cfefd7682cb0c8d3e4cf77a074f3d2f1b6acc78d216035bc4ad581c17be  test/test_qualcomm_hexagon_f_a3_6_alias_mapping.py
```

Diffstat vs `20595aff`: `runner.cpp` +124/−80 (per-invoke apply/munmap replaced
by lookup-only; hooks + init/prepare/release/reset wired); 1 new pure-C registry
header + its board-free suite; 2 superseded Worker-A structural assertions
updated in place. `git diff --check` clean. No ABI, golden, dispatcher, native
`.c`, 776B envelope, manifest, canonical, or B-owned file touched.

### 5.1 Two superseded structural assertions (both Worker-A files)

F-A3.7 relocates the map/unmap out of the `invoke_resident` block. Two frozen
Worker-A structural checks pinned the *old location* and are now false **by
design**; both are updated to pin the current invariant (their intent — resident
path uses `run_resident`, never the legacy pointer entry; the planner drives the
dedup — is preserved):

* `test_qualcomm_hexagon_f_a2_2_resident_entry.py::
  test_invoke_resident_uses_run_resident_and_fastrpc_mmap` — the fd is still
  registered via `fastrpc_mmap`, but at the registry map hook, so the literal
  moved out of the invoke block into the runner TU; the invoke block now asserts
  `helion_resident_registry_lookup`.
* `test_qualcomm_hexagon_f_a3_6_alias_mapping.py::
  test_runner_includes_and_calls_planner` — the planner is still reached, now
  through `helion_resident_registry_prepare` at `buffer_alloc` rather than in the
  hot path.

No B judge file was edited; these are Worker-A's own frozen suites.

## 6. COMPILE + TEST LEDGER (BOARD-FREE; conda env `main`)

- **Board-free unit test:** `helion_resident_map_registry.h` compiled as a C11
  shared object with a shim, driven via ctypes.
- **Isolated C++ construct check:** the five runner call sites (init / prepare
  via the real map hook / lookup / release / reset) compiled + linked +
  **executed** against the **real** `helion_resident_map_registry.h` +
  `helion_resident_map_plan.h` as C++14 with `-Wall -Wextra`, stubbing only
  fastrpc/rpcmem → `CONSTRUCT-CHECK CLEAN`, `rc=0`. (Full `runner.cpp` needs the
  out-of-tree Hexagon SDK — `<remote.h>` / `rpcmem.h` / fastrpc symbols — so it
  is not fully in-tree compilable; the construct check covers the new code.)

```
F_A3_7_PERSISTENT_MAPPING   21 passed  (prepare-once [3], warm-hot-path-zero-map
                                        [2], alias-shares-mapping [1], release/
                                        reset [4], consistency reject [4],
                                        prepare-rollback [3], runner-out-of-window
                                        structural [4])

F-A2/F-A3/resident/device board-free sweep (25 files):  370 passed
Phase E + device_jit + session_pool + pack sweep (12 files): 190 passed,
                                        3 pre-existing intentional-overflow
                                        warnings (test_swapped_order_diverges)
```

## 7. SCOPE DISCIPLINE

Not pushed. No board run. No Worker-B file touched. No amend/rebase of any
committed SHA. The 20% perf bar is not lowered. Fix is confined to the
`invoke_resident` lookup + `buffer_alloc` / `buffer_release` / `context_reset` /
`close` / session-open lifecycle, one new pure-C registry header + its board-free
suite, and two Worker-A structural-assertion updates the relocation superseded.

**Awaiting B:** clean-worktree re-run + real-board re-trial confirming the warm
chain (513→514) pays **zero** `fastrpc_mmap` / `fastrpc_munmap` in the timed
window (map calls all at `buffer_alloc`, unmap all at `buffer_release` /
`context_reset` / `close`), bit-exact output preserved, per-operand evidence
intact, `mapping:"hit"` on every warm invoke, and a re-measured perf trial
against the frozen 20% bar.
