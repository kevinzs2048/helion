# Phase F-A8.3: A-side board-runbook commands

## Fixed adjudication input

Worker-B accepted A8.2 at B commit `b9539f8b` as
`F-A8.2_PUBLIC_ENTRY_OWNERSHIP_STRUCTURAL_PASS` under contract SHA-256
`5811b561494189f4df2a945040b80578714f1149ade0fc11b13c6f286d987d71`.
The accepted A material is `08f47b37` (code/test) plus `744af595` (docs).

This file supplies the A-owned substitutions for
`FB8_6_BOARD_READINESS.md`. It does not edit B's frozen runbook and is not a
board result.

## Structural-preflight substitution

Replace `<A8_2_STRUCTURAL_TEST>` in runbook section 3 with the tracked file
below:

```bash
cd /home/kevin/helion-torch
/home/kevin/miniconda3/envs/main/bin/python -m pytest -q -s \
  test/test_qualcomm_hexagon_f_a8_production_resident_route.py
```

The three A8.2-specific nodes are:

```text
test/test_qualcomm_hexagon_f_a8_production_resident_route.py::test_a8_2_public_modules_reach_route_and_owner_performs_terminal_d2h
test/test_qualcomm_hexagon_f_a8_production_resident_route.py::test_a8_2_resident_opt_in_requires_asymmetric_q8_and_explicit_owner
test/test_qualcomm_hexagon_f_a8_production_resident_route.py::test_a8_2_gpt2_48_projection_capacity_and_warm_ownership_bound
```

The whole-file command is normative because it also executes the derived A8.1
ledger, the byte-pinned legacy-default check, Q4 fail-loud refusal, and common
teardown test. At the accepted material it reports 8 passed.

## Public opt-in construction point

The board-bound production construction is exact and additive:

```python
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import torch_module
from helion._compiler.qualcomm import torch_op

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

The actual symbols are:

- owner creation: `torch_op.ResidentModelExecution` (`torch_op.py:215`);
- public forwarding: `torch_module.HexagonQuantizedLinear.forward`
  (`torch_module.py:283`);
- bridge: `torch_op.resident_quantized_linear` (`torch_op.py:367`);
- real-session construction when no test context is injected:
  `HexagonDeviceRunner._resident_context_for_call`
  (`device_runner.py:307-328`);
- descriptor route: `HexagonDeviceRunner._call_resident`
  (`device_runner.py:396-529`); and
- sole terminal materialization: `torch_module.materialize_resident_output`
  (`torch_module.py:380-390`) through
  `ResidentModelExecution.materialize` (`torch_op.py:338-349`).

`ResidentModelExecution()` uses `torch_op.device_runner()` and therefore binds
`DeviceConfig.from_env()`; it does not accept or synthesize a board identity.
The operator must set the runbook's real board environment before construction.

## Board-node inventory: no valid substitution yet

There is **no tracked A test or script** at accepted tip `744af595` that can
replace `<A8_2_PUBLIC_Q8_BOARD_TEST>` or `<A8_2_PUBLIC_Q8_PERF_TEST>` honestly.
The tracked A8.2 file always injects `_StructuralSession`; it is executable only
as the structural preflight above. It cannot emit board identity, adb/process
observation, reply statistics, or frozen three-prompt E2E outputs.

This is not a request to use a proof driver. The existing D4/S3-B board scripts
exercise the legacy Phase D route and therefore cannot certify the public
resident opt-in. Substituting either those scripts or the A8.2 structural test
into runbook sections 4–6 would violate the frozen gate.

The source boundary is also narrower than an actual GPT-2 forward:

- `ResidentActivation` is consumed only by the resident linear bridge;
- `phase_d_model.py:13-15` records LayerNorm, attention softmax, GELU, and
  embeddings as host operations; and
- the A8.2 48-projection observation constructs 48 shape-compatible test
  linears (`test_qualcomm_hexagon_f_a8_production_resident_route.py:445-457`).
  It establishes ownership/capacity arithmetic, not actual GPT-2 graph
  connectivity.

Therefore runbook section 3 is now `READY`, but sections 4–6 remain
`BLOCKED-ON-A` in addition to `BLOCKED-ON-BOARD`. Producing a genuine board node
requires a separately authorized production full-model integration and raw
evidence writer. F-A8.3 does not invent that missing command or expand into it.

## Evidence ceiling

The preflight is `STRUCTURAL`. Identity, actual residency, actual transfer
counts, adb hot-path activity, reply statistics, asymmetric E2E correctness,
and performance remain `NOT_MEASURED`/`NOT_RUN`; `board_binding=UNSET`.
