# Phase F-A2 Handoff — real runner resident-op protocol, host bridge, chain window

Worker-A track (runtime/compiler). **Code-only; no board, no compile.** Worker-B
compiles `runner.cpp` on the v73 board and validates silicon. This document is
what B replays and checks.

## What F-A2 is

F-A0 (`b1d3454dc595aae8f323d2044ae0d8a39df229a6`) built the host residency
contract; F-A1 (`baae0902cc00c9d83d175cec5b4048efd46da6ec`) the PyTorch
dispatcher. Both proved DATAFLOW against a **fake** session that kept "device
memory" in a host bytearray — the Tech Lead correctly rejected that as a PoC:
no real runner ops, no rpcmem/FD, no silicon K1→K2.

F-A2 closes that gap on the code side (A does not go on the board):

1. **`runner.cpp` grows a real resident-op layer** — six ops over the existing
   single-FastRPC transport, a buffer registry keyed by rpcmem FD, a mapping
   generation, canaries, and bounds checks. Residency means a buffer is freed
   **only** by `buffer_release` / `context_reset` / `close` / EOF — never at the
   tail of an invoke (the old `invoke` path frees everything; the resident path
   must not).
2. **`hexagon_bridge.py`** wires the *unchanged* F-A1 dispatcher to a real
   `ResidentSession`, and adds the **chain-window guard** that makes "no adb in
   the hot path" a checkable count, not a claim.
3. **`test_qualcomm_hexagon_f_a2.py`** — 16 board-free tests over a
   **protocol-faithful** fake runner (real six-op wire; K1/K2 computed in place
   on fd+offset-addressed bytes) plus fault injection and the guard.

## Files

New (F-A2):
- `helion/_compiler/qualcomm/device/hexagon_bridge.py` — `open_resident_module`
  factory + `ChainWindowGuard` + `ChainWindowViolation`.
- `test/test_qualcomm_hexagon_f_a2.py` — 16 tests, all passing board-free.
- `PHASE_F_A2_HANDOFF.md` — this file.

Extended (F-A2, code-only, uncompiled by A):
- `helion/_compiler/qualcomm/device/runner.cpp` — resident-op layer.

Frozen, untouched (F-A0/F-A1): `hexagon_device_tensor.py`, `hexagon_torch.py`.

## runner.cpp resident-op layer (what B compiles)

- `#define HELION_RESIDENT_TENSOR_ABI 1` — versioned separately from the wire
  ABI and control protocol. The READY line now emits
  `"resident_tensor_abi":1`; the host refuses a runner that omits it.
- Registry: `struct ResidentBuffer {allocation_id, fd, mem, nbytes, generation}`
  in `std::vector<ResidentBuffer> g_resident`, indexed by id (host addresses it)
  and by fd (descriptors address it). `long long g_mapping_generation = 1`.
- `json_dbl` parses `eps` with `strtod` — the flat `json_num`→`atoll` would
  truncate a fractional scalar. Nested descriptors are read by brace-scoped
  `json_object_span` / `next_object_span` / `desc_num` / `parse_operand`
  (the flat parser cannot descend into `inputs:[{...}]` / `output:{...}`).
- Six ops (inserted before the legacy `if (op != "invoke")`):
  - `buffer_alloc` — `rpc_alloc` + `fill_canary`, `rpcmem_to_fd`, registers a
    `ResidentBuffer`, returns `allocation_id`/`fd`/`nbytes`/`mapping_generation`.
  - `buffer_copy_h2d` — b64-decode into `mem+offset`, bounds + canary checked.
  - `buffer_copy_d2h` — b64-encode `mem+offset`.
  - `buffer_release` — idempotent erase, returns `released` 0/1.
  - `context_reset` — `++g_mapping_generation` **first**, then clears all
    buffers (domain death: every prior descriptor is now stale).
  - `invoke_resident` — parses `kernel_id`/`mode`/`M`/`N`/`K`/`eps`, walks the
    `inputs` array and the `output` desc, `resolve_operand`s each (reject on
    unknown fd / stale generation / storage skew / OOB, **ABI band, kernel never
    runs, session survives**), calls `helion_hexagon_run` with allocation BASES +
    LOGICAL lengths, re-checks canaries on every touched buffer, **frees
    nothing**, returns `rpc_rc`/`output_fd`/`output_byte_offset`.
- ABI reject codes: `HELION_ABI_RESIDENT_BASE 1900` + `_UNKNOWN_FD`/`_STALE_GEN`/
  `_OOB`/`_STORAGE_SKEW`. These land in the 1000–1999 abi-error band, so the host
  `invoke_resident` raises `DeviceTensorABIError` (F-A0 `rc_band`).

## mode ↔ kernel-id mapping (two symbols, two ordered invokes)

| host kernel_id        | aten op          | mode | math      |
|-----------------------|------------------|------|-----------|
| `f_a1_k1_add_scalar`  | `aten.add.Tensor`| K1   | `y = x+c` |
| `f_a1_k2_mul_scalar`  | `aten.mul.Tensor`| K2   | `z = y*c` |

Two DISTINCT kernel ids → two `mode` values → two ordered `invoke_resident`
(→ two `helion_hexagon_run`) calls. The scalar `c` rides in the ABI `eps` float.
**No fused K12.** K1's output buffer is pre-allocated as the resident `Y`; after
K1 the runner does not write a file, does not inline/base64-return Y, does not
release Y. K2 consumes the same `Y` by fd + generation + byte_offset, including
the nonzero-offset view case.

## Chain-window control boundary (evidence)

`ChainWindowGuard` patches the `subprocess` reference every adb call in
`hexagon_runner` goes through. adb deploy/launch are legitimate and happen
**before** the chain; from the genuine H2D (left edge) to the genuine D2H (right
edge) any `run`/`Popen` raises `ChainWindowViolation` and increments
`adb_in_window`. A conforming chain keeps it **0**, and `boundary()` records
`{opened_at, closed_at, adb_in_window}` as the receipt. The resident ops ride the
session's already-open stdin/stdout, so they spawn nothing.

## Deterministic algebra B replays on silicon

```
x = [1,2,3,4] (cpu)
X = copy_to_hexagon(x)   # H2D  (only inbound payload)
Y = X + 1.0              # K1 invoke -> [2,3,4,5]  resident
Z = Y * 2.0              # K2 invoke -> [4,6,8,10] resident
z = copy_to_cpu(Z)       # D2H  (only outbound payload)
# z == (x+1)*2 == [4,6,8,10]
```
Nonzero-offset view:
```
Y    = X + 1.0                       # [2,3,4,5]
tail = as_strided(Y,(2,),(1,),2)     # element offset 2 -> [4,5]
Z    = tail * 2.0                    # K2 consumes the VIEW -> [8,10]
# tail.desc().fd == Y.desc().fd ; tail.desc().byte_offset == 2*4 ; same generation
```

## Board-free evidence (16 tests, all passing)

`test/test_qualcomm_hexagon_f_a2.py`, over a runner model that keys buffers by id
AND fd, stamps the live generation, holds a canary past logical length, and
`resolve`s every operand exactly as `runner.cpp` does:

- `TestRealProtocolResidencyChain` — bit-exact `(x+1)*2`; K1 output fd/offset/
  generation == K2 input's, and it is Y's own storage; no `buffer_copy_*` and no
  `buffer_release` of Y between the two invokes; the nonzero-offset tail view is
  consumed at `byte_offset 2*4`, same fd.
- `TestFaultInjection` — stale generation after `context_reset` raises
  `StaleDeviceTensorError`; release is idempotent (one wire release, no double
  free); an out-of-bounds view raises `DeviceTensorABIError` before the wire; a
  non-contiguous view raises `DeviceDispatchError` (a gather the kernel does not
  implement); the chain is two distinct ids `[K1, K2]`, never a fused K12; a
  runner not advertising the resident ABI is refused up front.
- `TestChainWindowGuard` — `adb_in_window == 0` across a full chain; an adb spawn
  inside the window raises `ChainWindowViolation` and is counted; `close`
  restores real adb even after a violation.
- `TestBridgeFactory` — the factory builds a working module over an open session
  and refuses an unopened one.

## What Worker-B validates on the v73 board

The fake runner proves the DATAFLOW + fail-loud surface; the board proves the
NUMERICS and that a real Helion K1/K2 honors the same descriptors. On silicon:

1. `f_a1_k1_add_scalar` and `f_a1_k2_mul_scalar` exist as two distinct real
   kernels (two `mode`s), invoked in that order.
2. K2 reads the buffer K1 wrote — same fd/offset/generation — with **no
   `buffer_copy_h2d`/`buffer_copy_d2h` and no `buffer_release` of Y between the
   two invokes** (FastRPC/adb trace shows two invokes back-to-back).
3. `z == (x+1)*2` bit-exact; `[8,10]` for the nonzero-offset view case.
4. Exactly one H2D and one D2H bracket the whole chain; `adb_in_window == 0`.
5. After a domain reset (`context_reset`), a pre-reset descriptor is rejected in
   the abi-error band — the runner does NOT transparently rebuild/retransmit.

## Constraints honored (Worker-A)

- Additive over F-A0/F-A1; F-A0/F-A1 frozen (no amend/rebase). No
  session-protocol wire bump beyond the additive resident ops + READY field.
- No board access from this track; runner.cpp uncompiled by A; no fabricated
  SHAs; no `.cpu().numpy().tobytes()` / `lo.read_bytes()` / `out.copy_(result)`
  path — the resident bytes only ever live in the one buffer store.
- `pip`-free, board-free. Style (88-col, single import per line,
  `from __future__ import annotations`, double quotes) conformed manually;
  ruff/pyrefly not installed in this env.

## First-PoC gate (NOT claimed here)

Phase F's first-stage PoC is complete ONLY when silicon proves the same resident
`Y` travels K1→K2 by reference. That is Worker-B's board run. F-A2 delivers the
real code path and the board-free proof of its dataflow; it does **not**
re-declare the PoC done.
