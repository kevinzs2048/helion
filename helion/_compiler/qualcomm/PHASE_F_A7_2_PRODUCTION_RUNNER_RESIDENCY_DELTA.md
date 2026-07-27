# Phase F-A7.2: production runner residency boundary and delta

## Scope and evidence grade

This is a board-free static audit and design. Every source observation below is
`STRUCTURAL`; `board_binding` is `UNSET`, and the runtime residency, identity,
adb, and reply-stat verdicts are all `NOT_MEASURED`. No `resident_*_driver.py`
is used as production-path evidence.

The central finding is that `runner.cpp` contains two distinct mechanisms:

1. the legacy, weight-only `g_cache` LRU keeps a host rpcmem packed-weight
   buffer, but deliberately retains no DSP mapping (`runner.cpp:491-501`);
2. the generic `g_resident` + `g_map_registry` path keeps mutable tensor
   storage and its `(fd, generation, storage_bytes)` mapping across
   `invoke_resident` calls (`runner.cpp:693-719`, `:727-779`).

The production PyTorch entry still selects mechanism 1 through the legacy
`invoke`, not mechanism 2. Therefore the required implementation is not an
extension of the weight LRU. It is production routing onto the already present
resident-tensor path, plus the missing production semantic/lifetime contract.

## A. Existing mechanisms and their exact boundaries

### A.1 Legacy weight LRU

The implementation is a byte-bounded vector LRU, despite the stale “ONE slot”
comment at `runner.cpp:503`:

| Lifecycle | Structural source | Meaning |
|---|---|---|
| storage | `runner.cpp:507-519`, `:538-543` | `WeightEntry` records content key, diagnostics, rpcmem pointer, blob metadata, and LRU stamp |
| key | `runner.cpp:1302-1314`, `:1334-1344` | SHA-256 is recomputed over received bytes; accepted key is `sha-byte_count-layout-format_version`, never `host_id` |
| put | `runner.cpp:1257-1333`, `:1366-1387` | only `weight_put` validates/admits a new entry; oversize entries are rejected and space is evicted before insertion |
| duplicate hit | `runner.cpp:1344-1364` | a content-key duplicate drops the new buffer and refreshes the incumbent LRU stamp |
| invoke hit/miss | `runner.cpp:1972-1998` | `in{i}_cache` must find a live entry; a miss aborts rather than falling back to an upload |
| evict | `runner.cpp:563-584` | evict least-recently-used entries until `g_cache_bytes + need <= g_cache_cap`, sparing an explicitly named current entry |
| drop | `runner.cpp:1236-1255` | `weight_drop` removes one named entry or clears all entries |
| clear | `runner.cpp:1214-1215`, `:2080-2084` | explicit close and EOF clear the weight cache |

Capacity is the sum of admitted packed-weight byte counts, defaulting to 128
MiB at `runner.cpp:538-540`. `--weight-cache-bytes` replaces it with a positive
value at `runner.cpp:2122-2128`; a single blob larger than the cap is rejected
at `runner.cpp:1366-1371`.

`from_slot[i] == true` has one and only one assignment in the runner
(`runner.cpp:1996`). Its necessary and sufficient structural conditions are:

1. the request supplies exactly one `in{i}_cache` selector (mutual exclusion
   with inline/path input is enforced at `runner.cpp:1964-1971`);
2. that content-derived key names a live `g_cache` entry
   (`runner.cpp:1978-1985`);
3. declared bytes equal the entry bytes (`runner.cpp:1986-1990`); and
4. the packed-weight canary is intact (`runner.cpp:1991-1993`).

Only then is `in[i].mem` bound to the entry and `from_slot[i]` set. Because
`g_cache.push_back` occurs only in the validated `weight_put` operation
(`runner.cpp:1257`, `:1385`), this condition is weight-only. It cannot establish
activation or output residency.

### A.2 Generic resident buffers and persistent mapping registry

`ResidentBuffer` stores `allocation_id`, rpcmem fd, base pointer, logical bytes,
and generation; `g_resident` owns the live buffers (`runner.cpp:727-760`). The
separate `g_map_registry` stores only `fd`, `generation`, `storage_bytes`, and a
mapped flag (`device/helion_resident_map_registry.h:45-70`). It does not store
the host-facing `allocation_id`, tensor offset/shape/strides, or weight-cache
content key.

Its lifecycle is:

| Stage | Structural source | Meaning |
|---|---|---|
| initialize | `runner.cpp:1181-1187` | initialize registry/coherency state once for the resident session |
| allocate/prepare | `runner.cpp:1412-1485` | `buffer_alloc` creates rpcmem, obtains its real fd, inserts `g_resident`, and maps/registers it once |
| lookup | `runner.cpp:1767-1817` | `invoke_resident` resolves descriptors and performs lookup-only validation before the fd-based DSP entry |
| preserve output | `runner.cpp:1738-1751`, `:1820-1831` | no input/output free or per-invoke unmap; successful output remains device-dirty and registered for the next consumer |
| explicit release | `runner.cpp:1580-1624` | release registry/coherency state before freeing the rpcmem buffer |
| reset/close | `runner.cpp:1214-1223`, `:1633-1647` | unmap/reset all entries, then clear resident buffers |

The pure registry contract makes prepare all-or-rollback, aliases views by fd,
refuses generation/storage skew, maps nothing during lookup, and unmaps once at
release/reset (`device/helion_resident_map_registry.h:86-123`, `:151-294`). It is
used by generic resident buffers; the legacy weight LRU does not enter it.

One cleanup asymmetry is visible statically and is intentionally not fixed in
this design-only task: EOF clears `g_resident` and closes the domain at
`runner.cpp:2080-2085` without the explicit registry/coherency reset performed
by normal close. Process/domain teardown may make this harmless in practice,
but that is not board-free evidence; production wiring should either guarantee
explicit close or make EOF cleanup symmetric before relying on this lifecycle.

On the host, `HexagonDeviceContext` already constructs descriptor-only
`invoke_resident` requests (`device/hexagon_device_tensor.py:519-566`), and
`HexagonSessionPool` already reserves role-keyed storage before warmup and
recycles it without `buffer_release` (`:964-1030`). These are the appropriate
activation/output primitives.

## B. Structural proof that the production activation/output are transient

The production call is `HexagonDeviceRunner.__call__`
(`device_runner.py:149-150`). It constructs three legacy inputs as inline
activation bytes, a `ResidentWeight` cache reference, and inline scale bytes,
then calls `sess.invoke(..., inline_out=True)` (`device_runner.py:177-208`). It
does not call `invoke_resident`.

For every legacy inline activation, `load_input_inline` executes
`rpc_alloc(alloc_size(b.bytes))` with no reuse branch (`runner.cpp:1122-1139`).
The only legacy branch that bypasses a fresh input allocation is the weight
cache branch described above (`runner.cpp:1972-2003`).

For every legacy output, after input parsing has completed, the runner executes
the unconditional `out.mem = rpc_alloc(...)` at `runner.cpp:2020-2026`. The
`inline_out` branch only chooses the later serialization destination
(`runner.cpp:2048-2053`); it cannot bypass this allocation. After the kernel,
every non-weight input is freed at `runner.cpp:2054-2057`, and the output is
unconditionally freed at `runner.cpp:2059`.

Thus, at source-design level:

- packed weights may survive through `g_cache`;
- production activations are excluded from that cache and are newly allocated
  and freed for each legacy invoke; and
- production outputs have no slot branch at all and are newly allocated and
  freed for each legacy invoke.

This is a stronger STRUCTURAL explanation of the F-A7.1 negative result, but it
is still not a runtime residency measurement.

## C. Complete activation/output residency delta

### C.1 Runner and storage ownership

Do not extend or reuse `g_cache` for activation/output. Its key is immutable
content identity, its admission path validates packed-weight headers, and its
LRU may evict an entry according to capacity. Activations/outputs are mutable,
role- and generation-owned, and cannot be evicted while a downstream descriptor
still names them. Mixing those semantics would make an LRU weight hit look like
activation residency and could invalidate a live seam invisibly.

Use the existing generic path instead:

1. create one production-session `HexagonDeviceContext`, allocator,
   `HexagonDeviceModule`, and sealed `HexagonSessionPool`;
2. upload weights, biases, and the initial activation/qparams outside the hot
   chain into resident allocations;
3. reserve role-specific projection, post-bias, and requant envelope slots
   before the warm window;
4. route each production kernel through the existing `HexagonDeviceTensor`
   handlers and `invoke_resident`; and
5. recycle only after the last consumer, then perform one terminal D2H.

The missing production seam is host integration: `torch_module.py`,
`torch_op.py`, and `device_runner.py` currently have no resident-context or
`invoke_resident` route, while the resident torch handlers already call it
(`device/hexagon_torch.py:537-595`, `:625-680`). The ordinary model entry needs
a scoped resident execution owner capable of carrying `HexagonDeviceTensor`
between swapped layers and materializing a CPU tensor only at the public final
boundary. Returning the current ordinary fp32 CPU tensor from every custom op
would necessarily reopen the D2H/H2D seam.

### C.2 Correction, bias, and requantization ownership

The current legacy path returns raw fp32 to the host, applies activation
zero-point correction in Python (`torch_op.py:327`), then applies bias in the
module (`torch_module.py:266-267`). A following layer quantizes that fp32 on the
host (`torch_module.py:260-264`). Preserving this ownership would prevent
cross-layer residency.

The resident primitives already establish a better split:

- correction belongs in the resident Q8 projection, not a new post-op. Modes
  513/517 use the frozen core that subtracts `zp * sumw` before the fp32
  epilogue (`device/helion_resident_q8_native.c:125-155`, `:160-194`);
- bias remains a separate resident device op, mode 514
  (`device/abi.py:138-147`,
  `device/helion_resident_q8_native.c:199-218`). This preserves the existing
  proven arithmetic/ownership and avoids making fusion a prerequisite for
  residency; and
- fp32-to-u8 requantization remains a separate resident device op producing one
  envelope containing `u8[M,N] + azp int32[M] + ascale fp32[M]`. Mode 516 and
  its dispatcher already implement that call shape
  (`device/helion_resident_mlp_native.c:45-83`,
  `device/hexagon_torch.py:625-651`).

There is, however, a production semantic blocker that must not be hidden:
`HexagonQuantizedLinear` defaults to symmetric activation quantization
(`torch_module.py:148-161`), whereas resident mode 516 is asymmetric
per-token. Therefore integration must either add/select a symmetric resident
requant kernel for the existing default, or make an explicit production API
contract change to asymmetric quantization and validate it independently.
Silently substituting mode 516 is not semantics-preserving.

The required resident layer sequence is consequently:

```text
resident u8 envelope
  -> corrected Q8 projection (513/appropriate projection identity)
  -> optional resident bias add (514)
  -> semantics-matched resident requant
  -> next projection consumes envelope views by descriptor
```

Host `apply_correction` must be skipped on this route, or correction would be
applied twice. Folding bias or requant into the projection is a possible future
optimization, not a residency prerequisite and not part of this design task.

### C.3 Protocol and production API

No new C++ wire operation is required merely to reuse an output. The existing
`invoke_resident` request already carries complete input and output descriptors
(`device/hexagon_device_tensor.py:519-566`), and `runner.cpp:1738-1751` leaves
the output registered. The host reuses the prior output by passing its
descriptor (or envelope subviews) as inputs to the next request.

What is missing is a production-facing ownership protocol:

- the device execution branch must return/retain a resident tensor handle, not
  decode every result into a CPU `torch.Tensor` at `device_runner.py:214-231`;
- the handle must remain tied to one live session and generation;
- the host must pass activation and qparam views of the same resident requant
  envelope to the next projection;
- role/last-consumer information must drive pool recycle and refuse reuse while
  a view remains live; and
- `buffer_copy_d2h` must occur only at an explicitly requested terminal CPU
  boundary (`device/hexagon_torch.py:1301-1345`).

The first genuine input may require one H2D and the terminal output one D2H.
The cross-layer seam itself must construct descriptor-only calls and perform
neither. Runtime identity continuity, zero cross-seam bytes, adb absence, and
reply statistics remain board-gated evidence and are not claimed here.

## D. Implementation order proposed after independent gate review

1. Freeze the production quantization semantic choice (symmetric resident
   requant versus explicit asymmetric API contract) and its numerical oracle.
2. Add a production-scoped resident execution owner and route one swapped
   linear chain through existing resident projection/bias/requant handlers,
   keeping terminal materialization explicit.
3. Make EOF cleanup symmetric or prove/guarantee explicit close, then run the
   independently frozen board gate for identity, bytes, adb, and reply stats.

This document does not authorize or claim any of those implementation steps as
complete.
