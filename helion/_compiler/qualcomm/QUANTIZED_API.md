# The Hexagon quantized matmul API

Target: **QCS8550, Hexagon v73 DSP/HVX**. The envelope and the validated numerics
statuses are v73-specific by construction and do not transfer to another ISA.

This is the only supported entry to the fused int8/int4 kernels. The bare
`mm(uint8, int8)` graph path stays **legacy** — the M5-F1.0 audit found the
matched subgraph carries no scale of either kind, so it cannot express what the
fused kernel needs, and supplying one would mean inventing a number the caller
never gave.

## Using it

```python
from helion._compiler.qualcomm import quantized_api as qapi
from helion._compiler.qualcomm.device_runner import HexagonDeviceRunner

# 1. Pack once, per weight. Returns an immutable handle keyed on content.
handle = qapi.prepare_hexagon_weight(
    weight,        # int8 [K, N]; for Q4 the logical values must be in [-8, 7]
    weight_scale,  # fp32 [K/256, N] -- one per (K-block, column)
    layout=qapi.LAYOUT_Q8,          # or qapi.LAYOUT_Q4
)

# 2. Execute, many times. The activation scale is REQUIRED.
runner = HexagonDeviceRunner()          # holds the build cache and the session
out = qapi.hexagon_quantized_matmul(
    activation,        # uint8 [M, K]
    activation_scale,  # fp32 [M] -- per row, never inferred, never defaulted
    handle,
    execution="device",                 # "host" runs the same semantics on CPU
    path="fast",                        # slow | fast_fake | fast | auto
    _device_runner=runner,
)
# out is a contiguous torch.float32 [M, N]
# out.helion_route_evidence carries the full route + cache + counter record
```

`K` must be a multiple of 256 and `N` a multiple of 64. Scales must be finite and
non-negative; `+0.0` is legal and `-0.0` is refused, by the **sign bit** rather
than a comparison, because `-0.0 < 0` is false and it would silently negate a
column.

`execution="device"` never falls back to host. If the device path cannot run the
caller gets an exception — returning host numbers under a device request would
make every measurement and every judge meaningless.

## What the numbers mean

Two different ratios, measured at M8/K2048/N512 and reported separately because
conflating them overstates what a caller gets:

| measurement | value | what it is |
|---|---|---|
| **device invoke kernel ratio** | **58.9×** (66.8× in the M5-F4 run) | fused HVX vs fused scalar, timed device-side around the FastRPC call only |
| public API, fast vs scalar | 1.56× | end-to-end wall clock through `hexagon_quantized_matmul` |
| public API, fast vs `execution="host"` | 0.06× | the device path is currently **slower** than host at this shape |

The kernel ratio is real and is the arithmetic result. The wall clock is
dominated by transport: every call ships 1,114,272 bytes, of which **97 % is the
packed weight blob, re-pushed even though it never changes between calls with the
same handle**. Caching the blob on-device per `packed_cache_id` is the obvious
next optimisation and is recorded as the baseline for it, not as a defect in the
kernel.

Numerics: integer paths are exact; the float epilogue is bit-judged in its scalar
form and envelope-judged (`V73_QF32_EPILOGUE`) in its vector form, with the
subnormal and non-finite domain routed to the scalar path. See `NUMERICS.md` and
`numerics_status.py`.
