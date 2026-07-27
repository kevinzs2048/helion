# Phase F A7 through A8.2: authoritative A-track handoff

## Purpose and fixed material

This is the single A-track index for the production-entry audit and resident
route work. It supersedes the need to reconstruct the arc from five separate
handoffs, but does not rewrite their historical evidence.

| Stage | Code/test | Documentation | Result ceiling |
|---|---|---|---|
| A7.1.1 corrected production audit | `f89a41fa` | `ac3b1ef1` | `STRUCTURAL`, negative legacy design |
| A7.2 resident-mechanism audit/design | `b2c3092e` | `365b260a` | `STRUCTURAL` |
| A7.3 symmetric requant control | `19cc4aec` | `7459155a` | host bit-exact numeric control only |
| A8.0/A8.1 teardown + opt-in route | `158a9ca6` | `cf54e084` | `STRUCTURAL` |
| A8.2 public owner + capacity | `08f47b37` | `744af595` | `STRUCTURAL_PASS` by B `b9539f8b` |

Board binding is `UNSET`. No stage in this table establishes device allocation
identity, actual device residency, adb absence, reply statistics, asymmetric
E2E correctness, or performance.

## 1. Production path that existed before resident opt-in

The default user-facing path is:

```text
HexagonQuantizedLinear.forward
  -> torch.ops.helion_hexagon.quantized_linear
  -> torch_op.quantized_linear
  -> quantized_api.hexagon_quantized_matmul
  -> HexagonDeviceRunner.__call__ legacy branch
  -> ResidentSession.invoke
```

Current source anchors are `torch_module.py:326-339`,
`torch_op.py:420-496`, `quantized_api.py:300-392`, and
`device_runner.py:568-640`. The legacy request sends activation and scale
inline, uses only the weight cache slot, and asks for an inline fp32 output.
`runner.cpp:1128` allocates inline activation storage, `runner.cpp:2031`
allocates every legacy output, and `runner.cpp:2065-2067` frees non-slot inputs
and output after every invoke.

`phase_d_model.py` is an evidence/backend wrapper with `run_projection`; it has
no single model `forward`. It truthfully records LayerNorm, attention softmax,
GELU, embeddings, residual boundaries, and the lm-head tail as host work
(`phase_d_model.py:13-20`, `:128-166`). The default production chain is still
byte-pinned by SHA-256
`80bda4158224e8e6b63a0f584ccf78c40d6a53429d90ff43ae971e8dfcd11144`.

## 2. Existing resident mechanisms and their boundary

Two mechanisms coexist and must never be conflated:

1. `g_cache` is the 128 MiB bounded LRU for immutable packed weights
   (`runner.cpp:538-584`). `from_slot[i]` becomes true only after an
   `in{i}_cache` lookup validates a live weight entry
   (`runner.cpp:1972-2004`). A weight-cache hit is not activation/output
   residency.
2. `g_resident` plus `g_map_registry` is the generic mutable resident-buffer
   path (`runner.cpp:735-779`). `buffer_alloc` allocates/registers once
   (`runner.cpp:1429-1483`), and `invoke_resident` resolves descriptors through
   lookup-only registry validation (`runner.cpp:1664-1900`). Buffers survive an
   invoke until explicit release/reset.

The registry identity is `(fd, generation, storage_bytes)`; tensor descriptors
add offset, dtype, shape, strides, and logical bytes. Allocation identity and
descriptor compatibility answer different questions and remain separate
verdicts:

- identity: `{fd, allocation_id, generation}`;
- descriptor: `{fd, offset, logical_bytes, shape, strides}`.

Generation does not enter the descriptor verdict, and descriptor equality
cannot substitute for allocation identity.

## 3. Quantization and correction ownership

The legacy default returns fp32 to the host, applies activation correction in
`torch_op.py:496`, applies module bias on the host
(`torch_module.py:337-338`), then quantizes the next activation on the host.
That explains the old fp32 D2H → host correction/bias/requant → u8 H2D seam.

The resident asymmetric path moves the sequence to descriptors:

```text
mode 513 corrected Q8 projection
  -> mode 514 resident bias add
  -> mode 516 asymmetric fp32-to-u8 envelope
  -> next projection consumes envelope views
```

Mode 513 owns activation zero-point correction; correction is not applied again
on the host. Mode 514 owns bias. Mode 516 preserves the Phase D/S3-B asymmetric
envelope. A7.3 mode 529 is a separate bit-exact control for the public symmetric
default; it is not an asymmetric/E2E anchor and is not on the A8 route.

Q4 remains explicitly refused because no resident Q4 projection ABI exists.

## 4. One teardown lifecycle

`teardown_resident_session` at `runner.cpp:817-825` performs the common order:

```text
cache_clear
resident registry reset/unmap
coherency reset
resident buffer clear
FastRPC close
domain-close accounting
```

Both explicit close (`runner.cpp:1230-1232`) and EOF
(`runner.cpp:2088-2089`) call this one helper. This closes the former EOF path
that freed rpcmem without first resetting the persistent mapping registry.

## 5. Explicit public resident route and terminal owner

The route remains an additive opt-in. The exact public construction is:

```python
execution = torch_op.ResidentModelExecution()
torch_module.swap_layers(
    projection_chain,
    projection_names,
    layout_id=api.LAYOUT_Q8,
    execution="device",
    symmetric=False,
    resident_execution=execution,
)
resident_output = projection_chain(input_tensor)
host_output = torch_module.materialize_resident_output(
    execution, resident_output
)
```

`HexagonQuantizedLinear.forward` can receive and return `ResidentActivation`
(`torch_module.py:283-325`). The bridge is
`torch_op.resident_quantized_linear` and `ResidentModelExecution.linear`
(`torch_op.py:245-380`). With no injected context the runner builds a real
resident-only session (`device_runner.py:307-328`) and routes modes 513/514/516
through descriptors (`device_runner.py:396-529`).

The owner releases an intermediate only after its next consumer returns. Only
`ResidentModelExecution.materialize` may call terminal
`HexagonDeviceRunner.materialize_resident`, perform one envelope D2H, release
the final envelope, and clear owner state (`torch_op.py:338-349`,
`device_runner.py:531-565`).

Opt-in is the correct current terminal state: legacy must remain the default
until the resident asymmetric path passes its board E2E gates. Reachability is
not correctness, but remaining opt-in is not itself a Phase F defect.

## 6. Capacity bound

Each projection stores packed weight plus aligned fp32 bias in one shared
resident allocation. Typed weight/bias views carry separate offsets without
consuming registry entries (`device_runner.py:98-120`, `:348-394`). For GPT-2's
48 compiler projections:

```text
48 persistent parameter bundles + 1 prior envelope + 2 transient outputs
  = 51 mappings
64 registry entries - 51 = 13 mappings headroom
```

For decode `M=1`, canonical Q8 blob geometry gives:

- parameter bundles: 87,926,784 bytes;
- maximum transient live set: 25,352 bytes;
- resident byte high-water: 87,952,136 bytes; and
- largest bundle: 2,445,440 bytes, 1,748,864 below the 4 MiB inline limit.

These are source-derived/structural bounds, not board reply statistics.

## 7. Exact evidence classification

| Claim | Current evidence | Verdict |
|---|---|---|
| default legacy allocation/free design | static production source | `STRUCTURAL_NEGATIVE` |
| generic resident mechanism exists | static production source | `STRUCTURAL` |
| EOF/explicit close share teardown helper | static source + board-free test | `STRUCTURAL` |
| symmetric mode 529 matches public symmetric host quantization | independent host/native comparison | `HOST_MEASURED_BIT_EXACT`, symmetric scope only |
| opt-in constructs descriptor-only 513/514/516 calls | payload-derived board-free observation | `STRUCTURAL` |
| public module/torch-op route is reachable | executable board-free public call | `STRUCTURAL_PASS` |
| terminal owner and capacity arithmetic | executable ownership test + source calculation | `STRUCTURAL_PASS` |
| allocation identity continuity | no board observation | `NOT_MEASURED` |
| actual activation/output residency | no board observation | `NOT_MEASURED` |
| actual H2D/D2H operations/bytes | no board observation | `NOT_MEASURED` |
| adb absent from hot path | no board/process observation | `NOT_MEASURED` |
| reply hit/miss/eviction statistics | no board reply | `NOT_MEASURED` |
| asymmetric three-prompt E2E correctness | not executed on resident public route | `NOT_RUN` |
| performance | not executed | `NOT_RUN` |

No synthesized identity or off-board reply statistic is admissible.

## 8. Critical boundary for the board operator

The A8.2 “48 projection / 47 seam” test is an ownership/capacity stress chain of
48 shape-compatible test linears (`K=N=256`), not the real GPT-2 computation
graph. It proves that the public resident linear bridge can carry an envelope
across consecutive projections and that 48 parameter bundles fit. It does not
prove that GPT-2's LayerNorm, attention, GELU, residual, KV, embedding, or
lm-head boundaries accept `ResidentActivation`.

At accepted tip `744af595`, no tracked board test drives the three frozen
prompts through the public resident opt-in and emits the required raw identity,
transfer, adb, and E2E evidence. The exact structural preflight and symbol map
are in `PHASE_F_A8_3_BOARD_RUNBOOK_A_SIDE.md`; there is no honest replacement
yet for the B runbook's public-Q8 board/performance node placeholders.

Therefore the implementation has a public resident **projection-chain**
capability, not a board-ready full-model E2E command. The missing board node is
`BLOCKED-ON-A` as well as execution being `BLOCKED-ON-BOARD`. Filling that gap
requires new, explicitly authorized full-model integration; this closeout does
not use a proof driver or fabricate a command.

## 9. Board gates that remain

Before Phase F can conclude, a tracked public-route board node must:

1. reproduce the frozen asymmetric FB5/FB7 envelopes and Phase D Q8
   three-prompt 16-token anchors;
2. record complete backend identity and descriptor ledgers independently;
3. show zero actual H2D/D2H bytes at every accepted intermediate seam and one
   terminal D2H owned by `ResidentModelExecution.materialize`;
4. observe zero adb commands/processes in the delimited hot window; and
5. only then collect reproducible performance evidence.

Until all gates pass, identity/residency/adb remain `NOT_MEASURED`, asymmetric
E2E/performance remain `NOT_RUN`, and Phase F is not concluded.
