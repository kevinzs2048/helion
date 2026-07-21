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
| public API, fast vs `execution="host"` | 0.06× | at M5-G the device path was **slower** than host at this shape; see the erratum |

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
blob push still in place.

**M6-T2** then made the blob resident and removed the last adb invocation — and
that was still not where the time was. With every adb process gone and a 2 ms kernel,
a warm call was 55.6 ms, and splitting the round trip from the host showed why:
the first reply byte arrived after 9.9 ms (transit plus the kernel, as expected)
and the **remaining bytes of that same 22 KB reply took a further 40.7 ms**. The
runner's stdout was default 4 KB-buffered on a pipe, so one reply left the device
as several adb packets. One `setvbuf` to a 1 MB buffer took the warm call to
8.5 ms.

So the warm wall clock had three causes, and only the third was the big one:

| removed | by | warm median |
|---|---|---|
| — (M5-G baseline) | | 173.0 ms |
| four of five adb invocations | T1 | 67.9 ms |
| the last adb invocation (resident weight) | T2 | 55.6 ms |
| the 4 KB stdout buffer on the reply | T2 | **8.5 ms** |

Measured innocent along the way, each after being suspected: blob bytes, PTY
allocation (`-T` is a real 7.0× on the transfer in isolation, 47,960 µs vs
6,873 µs for 44 KB, but was not the cause), `cin` buffering (no effect), and
rpcmem allocation (385 µs per call).

Current measured state (QCS8550 Hexagon v73 DSP/HVX, M8/K2048/N512, warm,
one resident session, warmup 10 + 50 measured):

| measurement | value |
|---|---|
| public API wall clock | median **8.5 ms**, p10 7.9, p90 12.2 |
| adb processes per warm call | **0** (was 5) |
| weight bytes per warm call | **0** (was 1,081,472) |
| device invoke (FastRPC) | 1.7 ms |
| cold first call | 1,703.8 ms, including the one `weight_put` |
| vs `execution="host"` (5.311 ms, same batch) | device **1.60× slower** (host 1.60× faster), was 32× |

Every ratio above is computed from ONE batch: 8,513 µs device against 5,311 µs
host, both medians of the same acceptance run — 20.32× over the 173.038 ms
baseline, 7.98× over T1's 67.851 ms, and 1.60× slower than host.

That last figure was first reported as 1.45×, which was wrong: 1.45 is
8,694 / 5,981 from an earlier exploratory run, and quoting it beside numbers from
the acceptance run silently spliced two batches. The commit message of `22d495e4`
still carries the stale 1.45×; it is not amended, for the same reason the M5-G
erratum did not rewrite `93d8e792` — a corrected record is worth more than a
clean one. **This table is the authority.**

The cold/warm split is the honest way to read this: the weight is uploaded once
per handle per session, and every call after that pays neither an adb process nor
a weight byte.

This erratum does not amend the M5-G commit. The number reported there was
correctly measured; only its explanation was wrong, and rewriting history would
hide a mistake worth being able to find.

Numerics: integer paths are exact; the float epilogue is bit-judged in its scalar
form and envelope-judged (`V73_QF32_EPILOGUE`) in its vector form, with the
subnormal and non-finite domain routed to the scalar path. See `NUMERICS.md` and
`numerics_status.py`.

---

## Two Q4 kernels, and how to choose between them

Q4 has two device kernels. They compute the same formula over the same packed
bytes with different float arithmetic, and neither is a strict improvement on the
other, so the choice is the caller's and routing never makes it.

| | mode 17 (`epilogue="default"`) | mode 18 (`epilogue="scalar_ieee"`) |
|---|---|---|
| role | **default, throughput** | **explicit, fidelity** |
| epilogue | qf32 vector | scalar IEEE fp32 |
| int32 partial | consumed in-register | per-RPC **VTCM** lease, 128B-aligned, canary-bracketed |
| judged by | `V73_QF32_EPILOGUE` envelope | **bit equality** with the frozen per-operation fp32 order |
| numerics status | `q4_fused_qf32_validated_v73` | `q4_fused_scalar_ieee_vtcm_validated_v73` |

Selecting mode 18:

```python
layer = HexagonQuantizedLinear.from_module(m, layout_id=api.LAYOUT_Q4,
                                           execution="device", path="fast",
                                           epilogue="scalar_ieee")
```

`epilogue` travels with the module through `deepcopy` and checkpointing.
AUTO and the default never select mode 18; an explicit request that cannot be
served (Q8 layout, non-v73 arch, K needing D > 16, N > 8192) raises
`RoutingUnsupported` rather than quietly running mode 17. `experimental_numerics`
still exists as a parameter so the D2.2/D4 assets reproduce, but it no longer
gates mode 18 and it authorises no other pending status.

### What mode 18 costs (measured, D2.1, one projection at a time)

| | mode 18 / mode 17 |
|---|---|
| M=1, 48-projection weighted | **1.512×** |
| M=28, 48-projection weighted | **2.114×** |
| one M=28 prefill + 15 M=1 decodes | **1.728×** |

The per-RPC VTCM acquire/release is inside every one of those numbers; nothing is
cached across calls. The lease the resource scheduler sees is **262144 B** on
every call, while the partial the algorithm touches is 768 B (D=3) or 3072 B
(D=12) -- two different numbers that are never reported as one.

At model level (D4) the DSP portion of a decode step is 121--137 ms against
mode 17's 82--88 ms, but the CPU side (attention, KV, lm_head, activation
quantisation and the correction) is 429--497 ms and dominates the step. Decode
medians overlapping is not evidence that mode 18 is free.

### What the fidelity evidence covers, and what it does not

Mode 18's model-level evidence is **GPT-2, three fixed prompts, 16 greedy tokens
each** (D4): tokens identical to both CPU references, and logits, final hidden
state and all 12 layers of KV bit-identical to the host bridge at every step,
decisive-gap ratio 0.0000. That is the whole claim. It is **not** a claim about
other prompts, other lengths, other models, sampling, or batch inference.

Unchanged and still true of both kernels: these are hand-written M5 C kernels
cross-compiled for Hexagon -- **the Helion compiler does not generate them**.
Only the 48 GPT-2 projections run on the DSP; embedding, LayerNorm, attention,
softmax, GELU, residuals, the KV cache and lm_head stay in PyTorch on the CPU.
The DSP is a DSP, not an "NPU" in any marketing sense.
