"""(b) lowering of the matmul region: one call to the slow scalar C function.

Segment-1 placeholder body. Emits, into the generated kernel, a SINGLE whole-
region call passing the live-in tensors (out, act, weight) and the M/N/K shape.
The c_ast_walker translates that call into the verified ``emit_slow_matmul_
region_c`` C definition plus the call. This is the (b) interface prototype:
region -> single call -> param passing -> result writeback. Segment 2 keeps this
chain and only swaps the callee body (slow -> parametrized slow/microkernel).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..ast_extension import statement_from_string

if TYPE_CHECKING:
    from ..generate_ast import CodegenState
    from .matmul_region_transform import QualcommMatmulRegionInfo

# The marker call name the walker recognizes in the generated kernel body.
REGION_CALL = "_qualcomm_matmul_region_call"


def codegen_slow_region_call(
    region: QualcommMatmulRegionInfo, state: CodegenState
) -> list[object]:
    """Emit the single whole-region slow-path call."""
    codegen = state.codegen
    df = codegen.device_function
    out_name = df.tensor_arg(region.out_tensor).name
    act_name = df.tensor_arg(region.act_tensor).name
    weight_name = df.tensor_arg(region.weight_tensor).name
    df.placeholder_args.add(out_name)
    # out, act, weight are pointers; M/N/K are compile-time ints. The walker
    # keys on REGION_CALL and emits the slow C function + this call.
    codegen.add_statement(
        statement_from_string(
            f"{REGION_CALL}({out_name}, {act_name}, {weight_name}, "
            f"{region.m}, {region.n}, {region.k})"
        )
    )
    return []
