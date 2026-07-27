# Phase F-A8: asymmetric production resident route

## Scope and evidence grade

F-A8 is an additive, explicitly opted-in route on
`HexagonDeviceRunner.__call__`. The default remains the legacy `sess.invoke`
path. All route and teardown evidence in this handoff is board-free
`STRUCTURAL`: `board_binding` is `UNSET`; identity, runtime residency, adb, and
reply statistics are `NOT_MEASURED`. No proof driver, synthesized identity, or
simulated reply statistic is used as production evidence.

F-A7.3 mode 529 remains valid for the public symmetric default, but it is not
used here. The Phase D/S3-B gated primary is asymmetric
(`test/qualcomm_s3b_host.py:88-108`), so this route uses the already frozen
asymmetric mode 516.

## A8.0: one teardown sequence

`runner.cpp:817-824` defines `teardown_resident_session` in this exact order:

1. clear the legacy weight cache;
2. reset/unmap the persistent resident mapping registry;
3. reset coherency state;
4. free resident rpcmem buffers;
5. close the FastRPC domain; and
6. count the domain close.

Both explicit close (`runner.cpp:1230-1232`) and stdin EOF
(`runner.cpp:2088-2089`) call that same helper. Neither exit duplicates the
steps. This closes the former EOF defect where `resident_clear` freed rpcmem
before registry reset/unmap.

The board-free test does not assert two separately copied constant lists. It
extracts the one helper, verifies its ordering once, then proves both exit
branches call it and contain none of its component operations themselves
(`test/test_qualcomm_hexagon_f_a8_production_resident_route.py:99-127`).

## A8.1: explicit production route

`ResidentRoute` is the opt-in token (`device_runner.py:57-71`). Absence of that
keyword takes the frozen legacy block. The legacy block from
`if decision.selected_path ...` through `return t` is byte-identical to parent
`7459155a`, SHA-256
`80bda4158224e8e6b63a0f584ccf78c40d6a53429d90ff43ae971e8dfcd11144`.
`torch_module.py`, `torch_op.py`, and `quantized_api.py` are unchanged, so the
existing public default and S3-B primary call shape do not silently opt in.

The opted-in route lives at `device_runner.py:268-385`:

1. The genuine first input is staged once as an asymmetric envelope:
   `u8[M,K] ++ azp_u8 int32[M] ++ ascale fp32[M]`.
2. Packed Q8 weight and optional fp32 bias are staged in generic resident
   allocations and reused by content key within the session.
3. Mode 513 receives activation, packed weight, and qparam descriptors and
   writes a resident fp32 pre-bias output (`device_runner.py:344-353`). Mode 513
   owns activation zero-point correction in native code
   (`device/helion_resident_q8_native.c:145`). Host `apply_correction` is not
   called on this route.
4. If bias exists, mode 514 consumes the resident pre-bias and resident bias and
   writes another resident fp32 output (`device_runner.py:358-367`); its native
   arithmetic is at `device/helion_resident_q8_native.c:215`.
5. Frozen asymmetric mode 516 consumes that fp32 descriptor and writes the full
   resident u8/qparam envelope (`device_runner.py:369-378`; asymmetric contract
   at `device/helion_resident_mlp_native.c:48-52`).
6. `ResidentActivation` retains that envelope (`device_runner.py:74-93`). A
   consecutive call makes activation and qparam views from it and submits them
   as descriptors. It supplies neither host qparams nor an H2D/D2H transfer.

The route refuses Q4 because no resident Q4 projection mode exists. It also
refuses a resident activation from another context, a released activation,
host qparam substitution on an already resident mode-516 envelope, and a shape
or zero-point mismatch. These are fail-loud boundaries, never fallbacks.

## Board-free structural result

The structural test drives two consecutive calls through the real
`HexagonDeviceRunner.__call__` route over an observation-only session. The six
kernel requests are modes `513,514,516,513,514,516`. Every invoke carries only
operand/output descriptors. During the second call:

- H2D calls: `0`;
- D2H calls: `0`;
- inline activation bytes: `0`; and
- inline output bytes: `0`.

These are host protocol-construction facts only. The observation session is
structurally incapable of establishing backend allocation identity, actual DSP
residency, adb absence, or board reply statistics, so all four remain
`NOT_MEASURED`. The test's generated allocation fields are transport fixtures
and are not emitted in the ledger or used for a verdict.

## Remaining gates and limits

- The opt-in route is not evidence that the default production path is already
  resident. Describing it that way would confuse an optional route with the
  still-default legacy path.
- No terminal D2H is performed by `__call__`; terminal materialization and the
  full Phase D model ownership boundary remain a later integration/gate item.
- This board-free work does not demonstrate full-model registry capacity,
  runtime identity continuity, zero device transfer bytes, adb absence, or
  device numerical equivalence. Those are board gates under Worker-B's frozen
  contract.
- Callers retain ownership of `ResidentActivation` and must release it after its
  last consumer. `HexagonDeviceRunner.close` resets the context generation
  before the shared runner teardown, making any outstanding handle stale rather
  than silently reusable.

No residency PASS is claimed here.
