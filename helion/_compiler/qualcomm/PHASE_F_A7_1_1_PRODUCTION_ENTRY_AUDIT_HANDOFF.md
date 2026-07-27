# Phase F-A7.1.1 — corrected production-entry residency audit

**Track:** Worker-A, compiler emitter / runtime.  **Board:** `UNSET`.
**Performance:** `NOT_RUN`.  This is a board-free structural audit, not a
residency PASS and not an adb-hot-path claim.

## 1. Production entry, file:line

The historical Phase-D model-level device run is driven by the test programs,
not by one package-level model-forward wrapper:

```text
test/qualcomm_d4_board.py:210       HexagonDeviceRunner
test/qualcomm_d4_board.py:218       s3b.bridge_model(...)
test/qualcomm_d4_board.py:282       b1.run_capturing(...)
test/qualcomm_s3b_board.py:195      s3b.greedy_generate(...)
test/qualcomm_s3b_host.py:296       model(...)
helion/_compiler/qualcomm/torch_module.py:254  HexagonQuantizedLinear.forward
helion/_compiler/qualcomm/torch_module.py:262  torch custom op
helion/_compiler/qualcomm/torch_op.py:310      hexagon_quantized_matmul
helion/_compiler/qualcomm/device_runner.py:149 HexagonDeviceRunner.__call__
helion/_compiler/qualcomm/device_runner.py:206 ResidentSession.invoke
helion/_compiler/qualcomm/device/hexagon_runner.py:800/815 inline input/output
```

`phase_d_model.py:128` is a per-projection evidence backend; its callable
operation is `run_projection` at line 139 and it has no `forward`.  The A worktree
has no `test/qualcomm_phase_d/` directory.

## 2. Evidence boundary — mandatory

The injected observation session replaces the board session so the public torch
entry can execute with board `UNSET`.  It proves only what the production host
code decides before the session boundary:

- number, kind, dtype, logical shape, and byte length of inline payloads;
- number of consecutive `HexagonDeviceRunner.__call__` / session `invoke` calls;
- that production selects legacy inline `invoke`, not `invoke_resident`.

It cannot prove any of the following:

- backend allocation identity;
- device-tensor residency;
- adb behavior.

Every observer identity is therefore named
`identity_SIMULATED_NOT_EVIDENCE`.  Its `allocation_id` is a test UUID, its fd is
a tempfile OS fd rather than an rpcmem fd, and its generation is local observer
state.  Equality or inequality of those fields is constructed and is not an
acceptance verdict.  Observer descriptor fds have the same limitation; only the
logical call-shape fields are evidence.

The adb field is exactly:

```text
NOT_MEASURED (board UNSET; harness structurally cannot emit adb)
```

It is not `0`.  No board-free absence is promoted into an adb-hot-path result.

## 3. Structural basis for the NEGATIVE residency finding

The load-bearing evidence is production `runner.cpp`, not observer identity:

```text
2000: load_input_inline(in[i], b64, tag.c_str());
2023: out.mem = rpc_alloc(alloc_size(out.bytes));
2057: if (!from_slot[i]) rpc_free(in[i].mem);
2059: rpc_free(out.mem);
```

Legacy inline `invoke` creates transient rpcmem for non-weight inputs and output,
then releases both at the tail of that same invoke.  A following invoke cannot
consume the preceding output allocation through a resident descriptor.  This is
the independent structural reason the current production seam is not resident.

This board-free result remains `NEGATIVE`, not `PASS`.  Final residency and
adb-not-in-hot-path verdicts remain board gates under Worker-B's frozen ruler.

## 4. Three invokes and two seams

The audit drives an ordinary three-layer `nn.Module.forward` after the public
`torch_module.swap_layers` entry.  It observes three consecutive production-host
invokes and the two intervening seams.  For each invoke at `M=1, K=N=256`:

| traffic | count | bytes |
|---|---:|---:|
| activation H2D | 1 | 256 |
| activation-scale H2D | 1 | 4 |
| output D2H | 1 | 1,024 |
| hot invoke request/reply | 1 | 1,284 |
| first-use weight H2D, listed separately | 1 | 67,712 |
| first-use total raw H2D | 3 | 67,972 |

All three layers use different packed weights, so each audit invocation includes
one first-use weight upload.  That cold upload is never folded into the 1,284-byte
activation/scale/output call-shape number.

## 5. The production seam requires requantization

The conversion points are fixed by production source:

```text
device_runner.py:227-231  decodes the session result as np.float32 and returns it
torch_op.py:327           applies the correction on the host fp32 tensor
torch_op.py:366           returns out.contiguous() to the torch model
torch_module.py:260       quantize_activation_per_token on the next layer input
torch_module.py:262       sends the resulting quantized activation to the op
```

Both observed seams have the same logical call shape:

```text
producer: dtype=fp32, shape=(1, 256), logical_bytes=1024
consumer: dtype=uint8, shape=(1, 256), logical_bytes=256
```

The existing production chain is therefore:

```text
device fp32 output -> host fp32 correction -> host fp32-to-u8 requantize
                   -> uint8 inline input to the next device invoke
```

Passing the producer fd to the next kernel is not sufficient: the consumer ABI
requires a different dtype and byte footprint.  **An on-device requantize that
produces the next kernel's uint8 activation is a prerequisite for making this
seam resident.**  Designing or implementing that kernel is outside F-A7.1.1 and
F-A7.2 is not started here.

## 6. Verification

Interpreter: `/home/kevin/miniconda3/envs/main/bin/python`.

```text
python -m pytest \
  test/test_qualcomm_hexagon_f_a7_1_production_entry_residency.py -x -vv -s
# 3 passed

python -m pytest test/test_qualcomm_torch_bridge.py \
  test/test_qualcomm_phase_d_model.py -q --disable-warnings
# 41 passed, 1 skipped
```

The directed ledger records `3` invokes, `2` seams, the evidence-boundary block,
`identity_SIMULATED_NOT_EVIDENCE`, adb `NOT_MEASURED`, both fp32-to-u8 call-shape
transitions, and the per-invoke byte counts above.

## 7. Scope held

- no production-code modification;
- no proof-driver import;
- no board, performance collection, package install, or push;
- no Worker-B freeze, contract, or parent-gate file touched;
- Phase F remains incomplete.
