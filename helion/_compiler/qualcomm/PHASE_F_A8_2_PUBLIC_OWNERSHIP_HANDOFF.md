# Phase F-A8.2: public opt-in and model-scoped ownership

## Scope and evidence grade

F-A8.2 makes the existing asymmetric resident projection route reachable from
the public Python module bridge. It remains explicitly opted in. Constructing a
normal `HexagonQuantizedLinear`, or calling `swap_layers` without a
`ResidentModelExecution`, still takes the legacy path.

All device-side conclusions remain out of scope off board:

- `board_binding = UNSET`;
- allocation identity and runtime residency are `NOT_MEASURED`;
- adb activity is `NOT_MEASURED`; and
- reply statistics are `NOT_MEASURED`.

The executable evidence is host-side protocol construction and ownership only,
so its ceiling is `STRUCTURAL`. No synthesized identity, simulated reply
statistic, or weight-cache hit participates in a verdict.

## A8.1 ledger correction

The A8.1 artifact no longer copies numeric literals into its ledger. The test
derives its invoke count, consecutive mode-516 count, H2D/D2H counts, and
inline input/output byte counts directly from the recorded payloads
(`test/test_qualcomm_hexagon_f_a8_production_resident_route.py:283-328`). The
assertions and the emitted artifact therefore consume the same observations.

The resulting structural observation remains six descriptor-only kernel calls
for two projections (`513, 514, 516` twice), with zero transfer calls and zero
inline activation/output bytes in the second projection. These are call-shape
facts, not runtime residency or adb evidence.

## Explicit public route

`ResidentModelExecution` is the model-scoped owner
(`torch_op.py:215-365`). `HexagonQuantizedLinear` accepts that owner only with
`execution="device"`, `symmetric=False`, and Q8
(`torch_module.py:152-183`). Q4 remains a fail-loud refusal because there is no
resident Q4 projection ABI.

The public route is:

```text
swap_layers(..., resident_execution=owner, symmetric=False)
  -> HexagonQuantizedLinear.forward
  -> torch_op.resident_quantized_linear
  -> ResidentModelExecution.linear
  -> HexagonDeviceRunner.__call__(resident=ResidentRoute(...))
  -> descriptor-only modes 513 -> 514 -> 516
```

The forwarding points are `torch_module.py:283-325`,
`torch_op.py:245-380`, and `device_runner.py:396-529`. A later swapped linear
must consume the exact current envelope held by the same owner. It may not
substitute host qparams. A second CPU ingress is refused while an intermediate
is live, preventing the owner from losing or leaking that envelope.

The default route is unchanged. The pre-existing legacy block remains pinned
by the A8 test to SHA-256
`80bda4158224e8e6b63a0f584ccf78c40d6a53429d90ff43ae971e8dfcd11144`.
The new public parameters default to `None` and `symmetric=True`, so callers
must supply both the owner and the asymmetric choice to opt in.

## Terminal D2H ownership

`ResidentModelExecution` alone owns the current cross-projection envelope. On
a successful next projection it releases the prior envelope only after the
consumer invoke returns. Intermediate `HexagonQuantizedLinear.forward` calls
never call `buffer_copy_d2h`.

At the model boundary, `torch_module.materialize_resident_output`
(`torch_module.py:380-390`) delegates to
`ResidentModelExecution.materialize` (`torch_op.py:338-349`), which delegates
to `HexagonDeviceRunner.materialize_resident` (`device_runner.py:531-566`).
That method performs the one explicit envelope D2H, dequantizes the frozen
asymmetric u8/zp/scale layout on the host, releases the final envelope, and
returns the restored host shape. The owner rejects materialization of anything
other than its current envelope.

This is a model-scope ownership boundary for the public resident projection
chain. It is not a claim that an off-board test executed GPT-2 on a DSP or that
every non-projection PyTorch operation consumes `ResidentActivation`.

## GPT-2 projection capacity bound

The Phase D model has 12 layers with four compiler projections per layer, or 48
projection parameter sets. The resident registry has a fixed 64-entry capacity
(`device/helion_resident_map_registry.h:48`). Keeping weight and bias in
separate allocations would consume 96 persistent mappings before activation or
output storage, so F-A8.2 stores each projection's packed weight and aligned
fp32 bias in one `_ResidentParameterBundle` allocation
(`device_runner.py:98-121`, `:348-394`). The projection and bias kernels receive
typed views with independent offsets over that shared storage.

The mapping-count high-water is structural and shape-independent:

```text
48 persistent weight+bias bundles
 + 1 input/prior activation envelope
 + 2 simultaneous transient outputs
 = 51 resident mappings

64 registry entries - 51 = 13 entries of headroom
```

The two transient-output cases do not overlap: during bias the pre-bias and
final fp32 buffers coexist; during requant the final fp32 and output envelope
coexist after pre-bias has been released.

For the frozen decode-token case (`M=1`), the byte calculator uses the canonical
Q8 blob geometry for all four GPT-2 projection shapes. The 48 packed
weight+bias bundles total 87,926,784 bytes. The largest transient case is
`mlp.c_fc`: a 776-byte input envelope plus two 12,288-byte fp32 outputs, or
25,352 bytes. The resulting structural resident-byte high-water is 87,952,136
bytes (about 83.88 MiB). The largest individual parameter bundle is 2,445,440
bytes, leaving 1,748,864 bytes below the protocol's 4,194,304-byte inline H2D
limit.

The count and byte calculators are `device_runner.resident_capacity_bound` and
`device_runner.resident_gpt2_byte_bound` (`device_runner.py:134-201`).

The board-free 48-projection ownership test derives the observed live-buffer
high-water from the structural session and independently reads the C registry
capacity. After parameter warmup, a full 48-projection traversal has one
deliberate model ingress H2D, one owner-controlled terminal D2H, and no transfer
or inline bytes at the 47 projection seams. It asserts an observed high-water
of 51, headroom of 13, and the byte bounds above
(`test/test_qualcomm_hexagon_f_a8_production_resident_route.py:445-546`).

Those numbers bound mappings for the route; they are not board reply statistics
and do not establish runtime allocation identity or residency.

## Remaining board gates

The route has a public, explicit caller and a terminal owner, but it is still
not the default production path. Off-board call shape cannot establish DSP
residency, allocation identity continuity, adb absence, device reply statistics,
or asymmetric end-to-end numerical agreement. Those remain the independently
frozen board gates. No residency PASS is claimed here.
