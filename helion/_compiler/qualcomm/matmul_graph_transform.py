"""Narrow DeviceIR entry for the Qualcomm decode-matmul microkernel.

Discipline (from the design review, points G + H):

* **Narrow, not wide.** Recognition is conservative: only a clean 2D int8
  matmul (the ``u8 x i8 -> i32`` decode dot-product this backend has a
  board-validated microkernel for) is claimed. Anything else -- a different
  dtype, a non-2D contraction, an fp matmul -- is NOT tagged and falls straight
  through to the normal (slow-path / scalar) lowering. A wide matcher that grabs
  more than it can lower is the failure mode this file exists to avoid.

* **Three-valued match, fail loud.** ``recognize_matmul`` returns MATCH,
  NOT_MY_DOMAIN (not a matmul at all -- silent fall-through is correct), or
  IN_DOMAIN_UNSUPPORTED (it IS a matmul but violates the microkernel contract --
  logged, so a matmul silently dropping to the scalar path is visible, not
  invisible).

* **Versioned layout tag.** A matched node carries the integer layout version
  ``HEXKL_Q8X4X2_V1``. The emitted microkernel preamble asserts on this exact
  integer (see the ``.so`` side): the weight repack convention (q8x4x2) is a
  nominal, opaque, versioned contract -- a structural stride check cannot tell
  two packings apart, so a mismatched layout must fail loud at dispatch, never
  silently feed the wrong bytes to vrmpy.
"""

from __future__ import annotations

import dataclasses
import enum
import logging

import torch
from torch.fx.node import Node

log = logging.getLogger(__name__)

# Layout-version integer. The microkernel preamble asserts layout_tag == this.
# Bump ONLY when the q8x4x2 repack convention changes; the assert then rejects
# any stale-packed weight instead of miscomputing on it.
HEXKL_Q8X4X2_V1 = 1
HEXKL_Q4X4X2_V2 = 2  # int4 symmetric (Q4_0) layout; v1/v2 coexist, body dispatched by tag

# The meta key a matched matmul node carries into codegen.
MICROKERNEL_META_KEY = "qualcomm_microkernel"

# Op targets that denote a 2D matmul contraction we could claim, each mapped to
# the (activation_arg_index, weight_arg_index) of its call. addmm is the form a
# clean tiled-K accumulation (`acc = torch.addmm(acc, a, w)`) actually produces:
# its FIRST arg is the running phi ACCUMULATOR (the K-reduction), NOT a user
# bias -- the shared predicate's getitem->single-phi check is exactly what
# confirms args[0] is that accumulator. So addmm-in-K-loop is the decode matmul,
# and its operands are args[1] (activation) x args[2] (weight). A genuine user
# bias is a separate post-K epilogue add, handled (rejected for now) there, not
# here.
_MATMUL_OPERAND_IDX = {
    torch.ops.aten.mm.default: (0, 1),
    torch.ops.aten.matmul.default: (0, 1),
    torch.ops.aten.addmm.default: (1, 2),
}
_MATMUL_TARGETS = tuple(_MATMUL_OPERAND_IDX)

# dtypes the board-validated microkernel accepts. NARROW on purpose: vrmpy is
# uint8 activation x int8 weight -- that is the EXACT math proven on silicon.
# int8 (signed) activation is NOT the same math: a negative activation (or a
# zero-point-offset asymmetric quant, u8 = s8 + 128) shifts the dot-product by a
# `128 * sum(w_col)` correction term. That correction is a real, precise
# extension (integer-domain, bit-judge still holds) but it adds a part that does
# NOT exist on the board-validated path, so it is a CONTRACT EXTENSION, not
# wiring -- deferred (see the "(ii)" note in perf_baseline / tolerance). For now
# s8 activation is IN_DOMAIN_UNSUPPORTED (visible), never silently miscomputed as
# if it were u8.
_SUPPORTED_ACT_DTYPES = (torch.uint8,)
# The weight arrives as an int8 CARRIER for both versions. int8 -> q8x4x2 v1;
# a symmetric-int4 weight rides the SAME int8 carrier (holding logical values in
# [-8,7]) and is marked v2 by an ANNOTATION, not by its dtype -- torch has no
# usable int4 matmul (torch.int4 exists since 2.12 but has no copy_/mm), so int4
# cannot flow through the real pipeline as its own dtype. The annotation routes
# pack + emit body; the activation stays uint8 for both (int4 is the WEIGHT).
_SUPPORTED_WEIGHT_DTYPES = (torch.int8, torch.int4)  # int4 = future dtype path

# Frontend annotation on the weight node: an int8 carrier holding symmetric-int4
# values, marked via this meta key so the graph routes v2 without a torch int4.
WEIGHT_QTYPE_META_KEY = "qualcomm_weight_qtype"
INT4_SYMMETRIC = "int4_symmetric"

# dtype fallback when a weight is NOT annotated. int4 kept as the FUTURE
# dtype-based path (migrate here when torch grows an int4 matmul); today the
# real path is int8-carrier + annotation, and unannotated int8 -> v1.
_WEIGHT_DTYPE_TO_LAYOUT = {
    torch.int8: HEXKL_Q8X4X2_V1,
    torch.int4: HEXKL_Q4X4X2_V2,
}


class MatchResult(enum.Enum):
    """Three-valued recognition, per fail-loud discipline."""

    MATCH = "match"
    NOT_MY_DOMAIN = "not_my_domain"  # not a matmul -- correct to fall through silently
    IN_DOMAIN_UNSUPPORTED = "in_domain_unsupported"  # a matmul, but breaks contract


def _node_dtype(node: object) -> torch.dtype | None:
    if isinstance(node, Node):
        val = node.meta.get("val")
        if isinstance(val, torch.Tensor):
            return val.dtype
    return None


def _node_ndim(node: object) -> int | None:
    if isinstance(node, Node):
        val = node.meta.get("val")
        if isinstance(val, torch.Tensor):
            return val.ndim
    return None


def recognize_matmul(node: Node) -> tuple[MatchResult, str]:
    """Classify *node* against the decode-matmul microkernel contract.

    Returns (result, reason). Only MATCH should be tagged; IN_DOMAIN_UNSUPPORTED
    is logged so a would-be matmul dropping to the scalar path stays visible.
    """
    if node.op != "call_function" or node.target not in _MATMUL_OPERAND_IDX:
        return MatchResult.NOT_MY_DOMAIN, "not a matmul op"

    act_idx, weight_idx = _MATMUL_OPERAND_IDX[node.target]
    if len(node.args) <= weight_idx:
        return MatchResult.IN_DOMAIN_UNSUPPORTED, "matmul missing tensor operands"
    act, weight = node.args[act_idx], node.args[weight_idx]

    a_ndim, w_ndim = _node_ndim(act), _node_ndim(weight)
    if a_ndim != 2 or w_ndim != 2:
        return (
            MatchResult.IN_DOMAIN_UNSUPPORTED,
            f"non-2D contraction (act ndim={a_ndim}, weight ndim={w_ndim})",
        )

    a_dt, w_dt = _node_dtype(act), _node_dtype(weight)
    if a_dt not in _SUPPORTED_ACT_DTYPES or w_dt not in _SUPPORTED_WEIGHT_DTYPES:
        return (
            MatchResult.IN_DOMAIN_UNSUPPORTED,
            f"unsupported dtype (act={a_dt}, weight={w_dt}); microkernel is "
            "u8xi8->i32 (v1) or u8x(sym-i4)->i32 (v2) only",
        )

    ver = "v1 (q8x4x2)" if w_dt is torch.int8 else "v2 (q4x4x2)"
    return MatchResult.MATCH, f"clean 2D decode matmul, {ver}"


def select_layout_version(node: Node) -> int:
    """Packed-layout version for a matched matmul: ANNOTATION-first, dtype-back.

    An int8-carrier weight annotated ``INT4_SYMMETRIC`` routes v2 (q4x4x2); an
    unannotated weight routes by dtype (int8 -> v1). One decision drives the pack
    (host) AND the emit body (device), so a mis-route packs one layout and reads
    another -- caught loud by the microkernel preamble's tag assert, never
    miscomputed silently.

    Annotation-based routing is one notch weaker than dtype-based (a convention,
    not type-system-enforced). It is enforced downstream: ``pack_q4x4x2`` rejects
    a carrier whose values leave [-8,7], so an annotation that LIES about its
    carrier fails loud at pack, not silently. HANGING POINT: migrate back to
    dtype-based when torch int4 grows a matmul.
    """
    _, weight_idx = _MATMUL_OPERAND_IDX[node.target]
    w = node.args[weight_idx]
    if isinstance(w, Node) and w.meta.get(WEIGHT_QTYPE_META_KEY) == INT4_SYMMETRIC:
        return HEXKL_Q4X4X2_V2
    return _WEIGHT_DTYPE_TO_LAYOUT[_node_dtype(w)]


def _classify_acc_init(node: object) -> str:
    """Classify an accumulator's phi-init as 'zero' / 'nonzero' / 'unknown'.

    The addmm canonical equals a pure matmul ONLY if the accumulator starts at
    zero. A non-zero init (e.g. a bias preloaded into acc -- a common
    hand-written idiom) makes the chain compute bias+mm while the microkernel
    computes only mm: silently off by a bias. Three outcomes, DELIBERATELY
    distinct because they need different answers downstream:

    * 'zero'    -- a recognized zero creation (full/zeros, fill 0) -> accept.
    * 'nonzero' -- a recognized creation with a non-zero fill -> a USER CONTRACT
                   ERROR (their kernel puts a bias in acc); answer is "fix the
                   kernel / use the epilogue extension".
    * 'unknown' -- the init is something the trace does not recognize (e.g. a
                   reshape/cast wrapping the zeros): a RECOGNIZER CAPABILITY
                   BOUNDARY, not a user error; answer is "extend our trace".

    Both non-'zero' outcomes reject (conservative), but the warning text must say
    which -- a future reader with the warning needs to know whether to fix their
    kernel or ask us to widen the trace.
    """
    if not isinstance(node, Node) or node.op != "call_function":
        return "unknown"
    if getattr(node.target, "__name__", "") not in ("full", "zeros"):
        return "unknown"
    # full(shape, fill_value, dtype, ...) -- fill_value is args[1]; zeros is 0.
    if len(node.args) < 2:
        return "unknown"
    return "zero" if node.args[1] == 0 else "nonzero"


def _region_k(shape: object) -> int | None:
    """Total K (contraction length) of a region, from the K-loop bounds.

    ``for_loop`` args are ``(graph_id, begin, end, carried)``; begin/end are
    per-dim lists. K = end[0] - begin[0].
    """
    args = shape.for_loop_node.args
    if len(args) < 3 or not isinstance(args[1], list) or not isinstance(args[2], list):
        return None
    if not args[1] or not args[2]:
        return None
    begin, end = args[1][0], args[2][0]
    if not isinstance(begin, int) or not isinstance(end, int):
        return None
    return end - begin


def accept_matmul_region_shape(shape: object) -> tuple[MatchResult, str]:
    """Full acceptance of a structurally-matched region, in graph context.

    Layers on top of the node-level ``recognize_matmul`` two checks that need the
    surrounding shape: (note 1) the accumulator's phi-init is zero -- so a bias
    cannot sneak in via a non-zero acc init; (note 3) K is a multiple of 4 -- the
    packed weight's q8x4x2 layout is chunked by 4, a non-4 K (or a K tail) would
    make the microkernel read the wrong chunk count. Both are the v1-tag
    discipline's shape companion clauses.
    """
    result, reason = recognize_matmul(shape.mma_node)
    if result is not MatchResult.MATCH:
        return result, reason

    # (note 1) accumulator must start at zero (addmm-as-pure-matmul precondition)
    if shape.mma_node.target is torch.ops.aten.addmm.default:
        init_kind = _classify_acc_init(shape.phi_node.args[0])
        if init_kind == "nonzero":
            return (
                MatchResult.IN_DOMAIN_UNSUPPORTED,
                "addmm accumulator init is confirmed NON-ZERO -- user contract "
                "error: a bias in acc would be silently dropped by the mm-only "
                "microkernel (use the epilogue extension for a real bias)",
            )
        if init_kind == "unknown":
            return (
                MatchResult.IN_DOMAIN_UNSUPPORTED,
                "addmm accumulator init could NOT be confirmed zero -- recognizer "
                "boundary, not a user error: the init traces through a node our "
                "zero-check does not understand (widen the trace to claim this)",
            )

    # (note 3) K must be a multiple of 4 (q8x4x2 chunk); tail K not supported.
    k = _region_k(shape)
    if k is None:
        return MatchResult.IN_DOMAIN_UNSUPPORTED, "could not determine region K"
    if k % 4 != 0:
        return (
            MatchResult.IN_DOMAIN_UNSUPPORTED,
            f"K={k} is not a multiple of 4 (q8x4x2 chunk); tail K unsupported",
        )

    return MatchResult.MATCH, "clean 2D u8xi8 decode matmul, zero-init, K%4==0"


@dataclasses.dataclass(frozen=True)
class RegionOperands:
    """The normalized live-in operands of a matmul region.

    The whole point of this normalization is note 2: mm/matmul/addmm must reduce
    to the SAME region structure (activation, weight, optional accumulator) so
    the region node -- and therefore all three codegen bodies (slow/fake/micro)
    -- is indistinguishable across canonical forms. Only the SOURCE args differ;
    the structure does not. ``acc_node`` is the phi accumulator for addmm (None
    for a bare mm/matmul, which starts from zero implicitly).
    """

    act_node: Node
    weight_node: Node
    acc_node: Node | None


def extract_region_operands(shape: object) -> RegionOperands:
    """Normalize a matmul region's operands across mm/matmul/addmm.

    Uses the per-target operand-index table so the caller never branches on the
    canonical form again -- mm.args[0]/[1] and addmm.args[1]/[2] both become
    ``(act_node, weight_node)``, and addmm's args[0] becomes ``acc_node``.
    """
    mma = shape.mma_node
    act_idx, weight_idx = _MATMUL_OPERAND_IDX[mma.target]
    acc_node = (
        mma.args[0] if mma.target is torch.ops.aten.addmm.default else None
    )
    return RegionOperands(
        act_node=mma.args[act_idx],
        weight_node=mma.args[weight_idx],
        acc_node=acc_node,
    )


def _is_qualcomm_matmul_target(target: object) -> bool:
    """Qualcomm's acceptance of which ops the microkernel could claim.

    Only the *target* set -- the shared structural predicate uses this to decide
    what counts as a matmul output; the dtype/dim/layout contract is applied
    separately by ``recognize_matmul`` on the matched node (mechanism shared,
    policy private). The predicate must never decide acceptance on our behalf.
    """
    return target in _MATMUL_TARGETS


def rewrite_matmul_graphs(device_ir: object) -> int:
    """Tag every clean int8 decode-matmul K-loop region + layout version.

    Structure comes from the shared ``iter_kloop_matmul_shapes`` predicate (the
    conservative K-loop -> matmul-output -> single-phi recognition Metal already
    hardened); the u8xi8->i32 / 2D / v1 acceptance is ours, applied per matched
    shape. A shape whose matmul breaks our contract is logged, not tagged -- a
    matmul dropping to the scalar path stays visible, never silent.
    """
    from ..device_ir import DeviceIR
    from ..device_ir import RootGraphInfo
    from ..matmul_region import iter_kloop_matmul_shapes

    assert isinstance(device_ir, DeviceIR)
    tagged = 0
    for graph_info in device_ir.graphs:
        if not isinstance(graph_info, RootGraphInfo):
            continue
        for shape in iter_kloop_matmul_shapes(
            device_ir, graph_info, _is_qualcomm_matmul_target
        ):
            result, reason = accept_matmul_region_shape(shape)
            if result is MatchResult.MATCH:
                shape.mma_node.meta[MICROKERNEL_META_KEY] = {
                    "kernel": "hexkl_matmul",
                    "layout_version": select_layout_version(shape.mma_node),
                }
                tagged += 1
                log.debug("matmul entry: tagged %s (%s)", shape.mma_node.name, reason)
            elif result is MatchResult.IN_DOMAIN_UNSUPPORTED:
                log.warning(
                    "matmul entry: %s is a matmul but unsupported (%s); falling "
                    "through to scalar path",
                    shape.mma_node.name,
                    reason,
                )
    return tagged
