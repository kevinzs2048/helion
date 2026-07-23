# Phase F-A1 Handoff — PyTorch hexagon dispatcher & two-kernel residency proof

Worker-A track (runtime/compiler). Board-free. Silicon validation is Worker-B's
domain — this document hands B exactly what to check on the v73 board.

## What F-A1 is

F-A0 (`b1d3454d`) built the host side of the residency contract: a device
context over one FastRPC domain, the fixed per-operand tensor ABI
(`DeviceTensorDesc`: fd + byte_offset + storage_bytes + logical_bytes + dtype +
rank + shape + strides + mapping_generation), and the allocator/storage/tensor
lifecycle (views reoffset by reference, no copy; fail-loud on staleness and on
unsupported layouts).

F-A1 is the thin **real PyTorch surface** over that contract. It proves, without
a board, the one dataflow the whole phase rests on:

> A tensor produced by K1 stays in device memory and is consumed by K2 **by
> reference** (same fd / allocation / generation / offset). The only bytes that
> cross the host↔device wire are the genuine model input (one H2D) and the
> genuine model output (one D2H).

New files:

- `helion/_compiler/qualcomm/device/hexagon_torch.py` — the dispatcher.
- `test/test_qualcomm_hexagon_torch.py` — 14 board-free tests.

## The surface (deliberately tiny)

- **A genuine device tensor.** `HexagonDeviceTensor(torch.Tensor)` is built with
  `torch.Tensor._make_wrapper_subclass` + `__torch_dispatch__`, so
  `X.device.type == "hexagon"` (PrivateUse1 renamed once via `ensure_backend()`).
  It is NOT a dataclass and NOT a CPU tensor hiding activation bytes — the bytes
  live in the F-A0 resident buffer; the wrapper carries only a descriptor.
- **Explicit boundary, both directions.** `copy_to_hexagon(module, cpu_tensor)`
  is the one H2D ingress; `copy_to_cpu(device_tensor)` is the one D2H egress.
  Nothing else moves bytes.
- **Exactly two kernels, two ordered invokes:**
  - `aten.add.Tensor` with a scalar → **K1** = `f_a1_k1_add_scalar` (`y = x + c`)
  - `aten.mul.Tensor` with a scalar → **K2** = `f_a1_k2_mul_scalar` (`z = y * c`)
  - Two DISTINCT kernel ids, two separate `invoke_resident` calls. There is no
    fused "K12" that fakes residency. The scalar rides in the ABI's existing
    `eps` float field.
- **Restricted views.** `aten.as_strided.default` → an F-A0 resident view
  (contiguous, or a contiguous nonzero-offset slice). Non-contiguous strides
  fail loud — they would be a gather the kernel does not implement.
- **Everything else fails loud.** An unregistered aten op raises
  `DeviceDispatchError("unsupported-op", ...)`. There is NO CPU fallthrough — a
  fallthrough would silently pull the tensor home and defeat the phase.

## The deterministic algebra (what B replays on silicon)

Small, exactly-representable float32 so numerics are bit-exact, not approximate:

```
x = [1, 2, 3, 4]  (cpu)
X = copy_to_hexagon(x)         # H2D  (the only inbound data payload)
Y = X + 1.0                    # K1 invoke  -> [2, 3, 4, 5]  resident
Z = Y * 2.0                    # K2 invoke  -> [4, 6, 8, 10] resident
z = copy_to_cpu(Z)             # D2H  (the only outbound data payload)
# z == (x + 1) * 2 == [4, 6, 8, 10]
```

Nonzero-offset view case:

```
Y    = X + 1.0                       # [2, 3, 4, 5]
tail = as_strided(Y, (2,), (1,), 2)  # view at element offset 2  -> [4, 5]
Z    = tail * 2.0                    # K2 consumes the VIEW       -> [8, 10]
# tail.desc().fd == Y.desc().fd ; tail.desc().byte_offset == 2*4 ; same generation
```

## Evidence pinned board-free (14 tests, all passing)

`test/test_qualcomm_hexagon_torch.py` runs against a fake session that keeps
"device memory" in host bytearrays and computes K1/K2 **in place** on the buffer
addressed by `fd + byte_offset` — so an `invoke_resident` never returns a data
payload, and a test can assert both exact float32 numerics AND that no bytes
crossed on invoke.

- `TestRealDeviceSurface` — `device.type == "hexagon"`; no CPU activation storage.
- `TestTwoKernelResidencyChain` —
  - `x+1` then `y*2` is bit-exact float32;
  - K1's output desc and K2's input desc share **fd / byte_offset /
    mapping_generation**, and it is Y's own storage;
  - K1 and K2 are two distinct ids with two ordered invokes (`[K1, K2]`), no
    fusion.
- `TestNonzeroOffsetViewConsumption` — K2 consumes a tail view of K1's output;
  the view shares the producer fd at byte_offset `2*4`, same generation; taking
  a view puts nothing on the wire.
- `TestFailLoudNoCpuFallback` — unsupported op (`sin`), tensor-tensor add, and a
  non-contiguous `as_strided` each raise `DeviceDispatchError`; `cpu_fallbacks`
  stays 0.
- `TestResidencyLedgerCounters` — over the full chain: `h2d_count == 1`,
  `d2h_count == 1`, `k1_invokes == 1`, `k2_invokes == 1`; the forbidden set
  (`host_materializations`, `cpu_fallbacks`, `unsupported_ops`) is exactly
  empty; only the two copies carry a data payload (H2D outbound in the request,
  D2H inbound in the reply); the two invokes carry descriptors only; no
  `buffer_copy_*` op appears between the two invokes.

The `ResidencyLedger` is the auditable receipt: it records the transfers that
DID happen and keeps the forbidden counters at 0 by construction, so "residency"
is a checkable fact, not a claim.

## What Worker-B validates on the v73 board

The fake session proves the DATAFLOW; the board proves the NUMERICS and that a
real Helion K1/K2 honors the same descriptors. On silicon, please confirm:

1. K1 (`f_a1_k1_add_scalar`) and K2 (`f_a1_k2_mul_scalar`) exist as two distinct
   real kernels, invoked in that order.
2. K2 reads the buffer K1 wrote — same fd/offset/generation — with **no
   `buffer_copy_h2d` / `buffer_copy_d2h` between the two invokes** (adb/FastRPC
   trace shows two invokes back-to-back, no transfer op between).
3. `z == (x+1)*2` bit-exact for the deterministic input, and `[8, 10]` for the
   nonzero-offset view case.
4. Exactly one H2D and one D2H bracket the whole chain.

## Constraints honored (Worker-A)

- Additive over F-A0; no session-protocol bump; no change to B's worktree.
- No board access from this track; no fabricated SHAs.
- `pip`-free, board-free; `./lint.sh` reports ruff/pyrefly not installed, so
  style (88-col, single import per line, `from __future__ import annotations`)
  was conformed manually and verified (no line > 88).
