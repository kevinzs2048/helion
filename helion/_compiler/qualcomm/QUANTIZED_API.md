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
conflating them overstates what a caller gets. The wall-clock rows are **as
measured at M5-G**; the erratum below carries the current numbers.

| measurement | value | what it is |
|---|---|---|
| **device invoke kernel ratio** | **58.9×** (66.8× in the M5-F4 run) | fused HVX vs fused scalar, timed device-side around the FastRPC call only |
| public API, fast vs scalar | 1.56× | end-to-end wall clock through `hexagon_quantized_matmul` |
| public API, fast vs `execution="host"` | 0.06× | the device path is currently **slower** than host at this shape |

The kernel ratio is real and is the arithmetic result. The wall clock is
dominated by transport — but **not by the bytes**. See the erratum below.

### Erratum (M6): the M5-G attribution was wrong

M5-G said the wall clock was dominated by the packed blob, which is 97 % of the
1,114,272 bytes shipped per call, and concluded that caching the blob on-device
was the fix. That was arithmetic on byte counts, not a measurement, and
instrumenting the call (`test/qualcomm_perf_audit.py`) contradicts it. At
M8/K2048/N512, of a 173 ms call:

| bucket | per call | note |
|---|---|---|
| `adb push` blob (1,048,576 B) | 54.9 ms | 97 % of the bytes, 32 % of the time |
| `adb shell mkdir` (0 B) | 35.4 ms | no payload at all |
| `adb pull` output (16,384 B) | 23.1 ms | |
| `adb push` scale (32 B) | 21.8 ms | 32 bytes |
| `adb push` activation (16,384 B) | 20.8 ms | |
| resident `_request` (incl. FastRPC) | 9.4 ms | of which 3.0 ms is the kernel |
| residual (host-side) | 7.5 ms | 4.3 % |

A 32-byte push costs 21.8 ms and a zero-byte `mkdir` costs 35.4 ms, so the cost
is **per adb invocation, not per byte** — a micro-benchmark puts the fixed cost
at ~18 ms per process, with marginal bandwidth of 35–45 MB/s on top. This is a
latency wall, not a bandwidth wall.

The practical consequence is that M5-G's proposed fix was aimed at 32 % of the
problem. Removing the blob push alone would have given 1.46×. **M6-T1 instead
removed four of the five adb invocations** — activation, scale and output now
travel inline over the resident pipe and the `mkdir` is gone — for 2.55× with the
blob push still in place. Making the blob resident (M6-T2) is still worth doing,
but it is the second lever, not the first.

Current measured state after T1 (same board, same shape):

| measurement | value |
|---|---|
| public API wall clock | median **67.9 ms**, p10 60.9, p90 93.6 |
| adb processes per warm call | **1** (the blob push), was 5 |
| device invoke | 2.5 ms |
| vs `execution="host"` | 11.3× slower, was 32× |

This erratum does not amend the M5-G commit. The number reported there was
correctly measured; only its explanation was wrong, and rewriting history would
hide a mistake worth being able to find.

Numerics: integer paths are exact; the float epilogue is bit-judged in its scalar
form and envelope-judged (`V73_QF32_EPILOGUE`) in its vector form, with the
subnormal and non-finite domain routed to the scalar path. See `NUMERICS.md` and
`numerics_status.py`.
