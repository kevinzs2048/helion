"""Shared structural predicate for K-loop matmul recognition.

Two backends (Metal MPP, Qualcomm microkernel) need to recognize the same
STRUCTURE in a DeviceIR root graph: a ``_for_loop`` (the K reduction) one of
whose returned values is a matmul accumulator, consumed single-owner as
``getitem -> _phi -> ... -> store``. That structural determination -- and the
conservative ownership checks that make the region safe to lift out -- is the
part worth sharing: it has already eaten a round of weird graph shapes in the
Metal path.

What is NOT shared is the ACCEPTANCE POLICY: which matmul targets count, and
what operand dtypes / layouts / dims a backend can actually lower. Metal accepts
fp; Qualcomm accepts only ``u8 x i8 -> i32`` in the v1 packed layout. So the
predicate here takes an ``is_matmul_target`` callback and returns only the
structural shape; each backend stacks its own contract filter on the result and
owns its region codegen. (Same "mechanism shared, policy private" split as the
general-layer ``full_expr`` fix -- the shared layer must never make an
acceptance decision on a backend's behalf.)
"""

from __future__ import annotations

import dataclasses
import operator
from typing import TYPE_CHECKING

from torch.fx.node import Node

from .device_ir import ForLoopGraphInfo
from .device_ir import RootGraphInfo
from helion.language import _tracing_ops

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from .device_ir import DeviceIR


@dataclasses.dataclass(frozen=True)
class MatmulRegionShape:
    """The backend-agnostic structural shape of one K-loop matmul region.

    Holds only the nodes that define the structure. A backend turns this into
    its own region (Metal ``MPPGraphInfo`` / Qualcomm microkernel region) after
    applying its acceptance policy to ``mma_node`` and its operands.
    """

    for_loop_node: Node
    getitem_node: Node
    mma_node: Node
    phi_node: Node
    k_loop_info: ForLoopGraphInfo


def is_for_loop_call(node: Node) -> bool:
    """Return whether *node* calls a DeviceIR for-loop graph."""
    return (
        node.op == "call_function"
        and _tracing_ops.is_for_loop_target(node.target)
        and bool(node.args)
        and isinstance(node.args[0], int)
    )


def for_loop_graph_info(
    device_ir: DeviceIR, node: Node
) -> ForLoopGraphInfo | None:
    """Return the ForLoopGraphInfo referenced by a for-loop call node."""
    graph_id = node.args[0]
    assert isinstance(graph_id, int)
    if not (0 <= graph_id < len(device_ir.graphs)):
        return None
    graph_info = device_ir.graphs[graph_id]
    if not isinstance(graph_info, ForLoopGraphInfo):
        return None
    return graph_info


def _getitem_users(for_loop_node: Node) -> list[Node]:
    """Return direct ``operator.getitem`` users of a for-loop result."""
    return [
        user
        for user in for_loop_node.users
        if user.op == "call_function" and user.target is operator.getitem
    ]


def _mma_output_for_getitem(
    k_loop_info: ForLoopGraphInfo,
    getitem_node: Node,
    is_matmul_target: Callable[[object], bool],
) -> Node | None:
    """Return the K-loop output selected by *getitem_node* if it is a matmul.

    ``is_matmul_target`` is the backend's acceptance of *which* ops count as a
    matmul; the structural check (single output tuple, valid index, the selected
    value is a call_function whose target the backend claims) is shared.
    """
    if len(getitem_node.args) < 2 or not isinstance(getitem_node.args[1], int):
        return None
    output_idx = getitem_node.args[1]
    output_nodes = list(k_loop_info.graph.find_nodes(op="output"))
    if len(output_nodes) != 1:
        return None
    output_value = output_nodes[0].args[0]
    if not isinstance(output_value, (tuple, list)):
        return None
    if not (0 <= output_idx < len(output_value)):
        return None
    candidate = output_value[output_idx]
    if not isinstance(candidate, Node) or candidate.op != "call_function":
        return None
    if not is_matmul_target(candidate.target):
        return None
    return candidate


def _is_phi_node(node: Node, value: Node) -> bool:
    """Return whether *node* is a phi that selects *value*."""
    return (
        node.op == "call_function"
        and node.target is _tracing_ops._phi
        and len(node.args) >= 2
        and node.args[1] is value
    )


def single_phi_user(getitem_node: Node) -> Node | None:
    """Return the unique root phi that consumes a K-loop getitem result."""
    phi_users = [
        user for user in getitem_node.users if _is_phi_node(user, getitem_node)
    ]
    if len(phi_users) != 1:
        return None
    return phi_users[0]


def iter_kloop_matmul_shapes(
    device_ir: DeviceIR,
    root_info: RootGraphInfo,
    is_matmul_target: Callable[[object], bool],
) -> Iterator[MatmulRegionShape]:
    """Yield the structural shape of every K-loop matmul region in *root_info*.

    Structural recognition only -- ``is_matmul_target`` decides which ops the
    caller considers a matmul, but the caller still applies its own dtype /
    layout / dim acceptance to each yielded shape. A shape being yielded means
    "this is structurally a liftable K-loop matmul accumulator", NOT "you can
    lower it".
    """
    for node in root_info.graph.nodes:
        if not is_for_loop_call(node):
            continue
        k_loop_info = for_loop_graph_info(device_ir, node)
        if k_loop_info is None:
            continue
        for getitem_node in _getitem_users(node):
            mma_node = _mma_output_for_getitem(
                k_loop_info, getitem_node, is_matmul_target
            )
            if mma_node is None:
                continue
            phi_node = single_phi_user(getitem_node)
            if phi_node is None:
                continue
            yield MatmulRegionShape(
                for_loop_node=node,
                getitem_node=getitem_node,
                mma_node=mma_node,
                phi_node=phi_node,
                k_loop_info=k_loop_info,
            )
