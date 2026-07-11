"""Segment 1 of the matmul-region plumbing: the FX surgery.

Replaces a recognized+accepted K-loop matmul region with a single
``_qualcomm_matmul_region`` marker node, whose codegen is (for segment 1) a
PLACEHOLDER that lowers to the already-verified slow scalar emitter. The point
of segment 1 is to verify the surgery is semantics-preserving with ZERO real
codegen written -- the region node falls back to the slow path through the REAL
pipeline (reef 3), so "the rewritten graph is still a legal pipeline citizen" is
tested, not just "the emitter accepts these operands".

Reefs baked in:
* reef 1 -- redirection uses ``replace_all_uses_with`` (full), and the DCE check
  asserts on the expected SURVIVING node set, not a count.
* reef 2 -- the rewrite builds a fresh graph and swaps it in only on success;
  rollback is discarding the copy (atomic by construction).
* reef 3 -- the region node carries a placeholder codegen hook (the seam to
  segment 2); the milestone runs the full pipeline through it.
"""

from __future__ import annotations

import contextlib
import dataclasses
from typing import TYPE_CHECKING

from torch.fx import Graph
from torch.fx.node import Node
from torch.fx.node import map_arg

from ... import exc
from ...language import _decorators
from ...language import memory_ops
from ..device_ir import DeviceIR
from ..device_ir import NodeArgsGraphInfo
from ..device_ir import RootGraphInfo
from ..inductor_lowering import APIFuncLowering
from .matmul_graph_transform import HEXKL_Q8X4X2_V1
from .matmul_graph_transform import MatchResult
from .matmul_graph_transform import accept_matmul_region_shape
from .matmul_graph_transform import extract_region_operands
from ..matmul_region import iter_kloop_matmul_shapes

if TYPE_CHECKING:
    from ..generate_ast import CodegenState


@_decorators.api()
def _qualcomm_matmul_region(
    graph_id: int,
    begin: list[object],
    end: list[object],
    args: list[object],
) -> list[object]:
    """DeviceIR marker for a Qualcomm matmul-region-owned graph."""
    raise AssertionError("this should never be called")


@_decorators.codegen(_qualcomm_matmul_region, "qualcomm")
def _(state: CodegenState) -> list[object] | None:
    """Dispatch the synthetic marker to its owning region GraphInfo."""
    graph_info = state.get_graph(state.proxy_arg(0))
    return graph_info.codegen(state)


@dataclasses.dataclass
class QualcommMatmulRegionInfo(NodeArgsGraphInfo):
    """GraphInfo for one Qualcomm decode-matmul region.

    ``node_args`` is the explicit live-in set (reef: no implicit capture). The
    operand tensors and shape are the region's declared boundary; codegen may
    take only from these.
    """

    layout_version: int = HEXKL_Q8X4X2_V1
    k: int = 0
    m: int = 0
    n: int = 0
    act_tensor: object = None
    weight_tensor: object = None
    out_tensor: object = None

    @property
    def name(self) -> str:
        return f"qualcomm_matmul_region_{self.graph_id}"

    def kwargs(self) -> dict[str, object]:
        return {
            **super().kwargs(),
            "layout_version": self.layout_version,
            "k": self.k,
            "m": self.m,
            "n": self.n,
            "act_tensor": self.act_tensor,
            "weight_tensor": self.weight_tensor,
            "out_tensor": self.out_tensor,
        }

    def codegen(self, state: CodegenState) -> list[object]:
        # PLACEHOLDER body (segment-1): lowers the whole region to ONE call of
        # the verified slow scalar C function -- the (b) interface prototype that
        # segment 2 inherits (region -> single call -> param passing -> result
        # writeback). Segment 2 replaces THIS BODY (slow -> parametrized
        # slow/microkernel); anything it changes outside this method is a
        # layering violation.
        # PLACEHOLDER: replaced by parametrized body in criterion-2
        from .matmul_region_lower import codegen_slow_region_call

        return codegen_slow_region_call(self, state)


def rewrite_matmul_regions(device_ir: object) -> int:
    """Rewrite every accepted K-loop matmul region into a region marker node.

    Returns the number of regions rewritten. Recognition/acceptance is the same
    three-valued path as the tagging pass; only MATCH shapes are rewritten, and
    the rewrite either happens fully or not at all (built on a fresh graph,
    swapped in only on success).
    """
    assert isinstance(device_ir, DeviceIR)
    rewritten = 0
    for graph_info in list(device_ir.graphs):
        if not isinstance(graph_info, RootGraphInfo):
            continue
        for shape in iter_kloop_matmul_shapes(
            device_ir, graph_info, _is_region_target
        ):
            result, _ = accept_matmul_region_shape(shape)
            if result is not MatchResult.MATCH:
                continue  # rejection stays at the acceptance layer; no rewrite
            _rewrite_one_region(device_ir, graph_info, shape)
            rewritten += 1
    return rewritten


def _is_region_target(target: object) -> bool:
    from .matmul_graph_transform import _MATMUL_OPERAND_IDX

    return target in _MATMUL_OPERAND_IDX


def _rewrite_one_region(
    device_ir: DeviceIR, root_info: RootGraphInfo, shape: object
) -> None:
    """Append the region graph and swap the root's K-loop slice for a marker.

    Copy-swap (reef 2): a fresh root graph is built; the original is replaced
    only after the new graph is fully constructed.
    """
    operands = extract_region_operands(shape)
    region_id = _append_region_graph(device_ir, shape, operands)
    _swap_root_region(root_info, shape, region_id)


def _region_tensor(node: Node) -> object:
    """The underlying full tensor for an operand node (through casts/permutes)."""
    from ..cute.cute_mma import _trace_to_load_tensor

    traced = _trace_to_load_tensor(node)
    if traced is None:
        raise exc.BackendUnsupported(
            "qualcomm", "matmul region operand does not trace to a load tensor"
        )
    return traced[2]


def _append_region_graph(
    device_ir: DeviceIR, shape: object, operands: object
) -> int:
    """Append a QualcommMatmulRegionInfo and return its graph id."""
    from .matmul_graph_transform import _region_k

    region_graph = Graph()
    # Minimal region graph: the region owns its K iteration internally (K
    # sovereignty), so unlike Metal there is no epilogue graph to copy yet.
    acc = region_graph.placeholder(shape.mma_node.name)
    acc.meta.update(shape.mma_node.meta)
    region_graph.output((acc,))

    begin = shape.for_loop_node.args[1]
    end = shape.for_loop_node.args[2]
    assert isinstance(begin, list) and isinstance(end, list)

    act_tensor = _region_tensor(operands.act_node)
    weight_tensor = _region_tensor(operands.weight_node)
    store_node = _find_store_of(shape.phi_node)
    if store_node is None or not isinstance(store_node.args[0], Node):
        raise exc.BackendUnsupported("qualcomm", "matmul region: no output store")
    out_tensor = store_node.args[0].meta.get("val")

    def _dim(v: object) -> int:
        try:
            return int(v)  # concrete SymInt (static_shapes) or int
        except (TypeError, ValueError):
            return 0

    # Full matmul dims from the tensors (single-block whole-matmul region): out
    # is [M, N], act is [M, K]. Using the tile/mma shape instead would pick up
    # the padded block size, not the real dim.
    m = _dim(out_tensor.shape[0]) if hasattr(out_tensor, "shape") else 0
    n = _dim(out_tensor.shape[1]) if hasattr(out_tensor, "shape") else 0

    graph_id = len(device_ir.graphs)
    live_in = [operands.act_node, operands.weight_node]
    if operands.acc_node is not None:
        live_in.append(operands.acc_node)
    device_ir.graphs.append(
        QualcommMatmulRegionInfo(
            graph_id=graph_id,
            graph=region_graph,
            node_args=live_in,
            k=_region_k(shape) or 0,
            m=int(m) if isinstance(m, int) else 0,
            n=int(n) if isinstance(n, int) else 0,
            act_tensor=act_tensor,
            weight_tensor=weight_tensor,
            out_tensor=out_tensor,
        )
    )
    return graph_id


def _find_store_of(node: Node) -> Node | None:
    """Return the memory store that consumes *node* (acc's final value)."""
    for user in node.users:
        if user.op == "call_function" and user.target is memory_ops.store:
            return user
    return None


def _swap_root_region(
    root_info: RootGraphInfo, shape: object, region_id: int
) -> None:
    """Replace the K-loop region with a marker, on a fresh graph (copy-swap).

    The marker owns the whole region including the store (K sovereignty), so the
    for-loop / getitem / phi / store are all consumed; the marker has no result
    consumed in the root (val=[]). reef 2: built on ``new_graph`` and swapped in
    only after full construction.
    """
    store_node = _find_store_of(shape.phi_node)
    if store_node is None:
        raise exc.BackendUnsupported(
            "qualcomm", "matmul region: acc final value has no store to own"
        )
    consumed = {
        shape.for_loop_node,
        shape.getitem_node,
        shape.phi_node,
        store_node,
    }

    old_graph = root_info.graph
    new_graph = Graph()
    env: dict[Node, Node] = {}
    inserted = False

    def load_arg(n: Node) -> Node:
        return env[n]

    for node in old_graph.nodes:
        if node is shape.for_loop_node:
            marker = new_graph.call_function(
                _qualcomm_matmul_region,
                args=(region_id, node.args[1], node.args[2], []),
            )
            marker.meta["lowering"] = APIFuncLowering(_qualcomm_matmul_region)
            marker.meta["location"] = contextlib.nullcontext()
            marker.meta["val"] = []
            env[node] = marker
            inserted = True
            continue
        if node in consumed:
            continue
        if _is_dead_after_region(node, consumed):
            continue
        if node.op == "output":
            new_graph.output(map_arg(node.args[0], load_arg))
            continue
        if node in env:
            continue
        env[node] = new_graph.node_copy(node, load_arg)

    assert inserted, "expected to insert _qualcomm_matmul_region marker"
    root_info.graph = new_graph


def _is_dead_after_region(node: Node, consumed: set[Node]) -> bool:
    """A pure node used only by consumed nodes dies with the region."""
    return (
        node.op not in {"placeholder", "output"}
        and bool(node.users)
        and not node.is_impure()
        and all(user in consumed for user in node.users)
    )
