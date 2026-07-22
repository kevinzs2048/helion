"""Python-AST → Hexagon C translator for @hexagon_jit kernels.

Consumes the per-tile *vector* Python that Helion codegen emits (design "乙":
``offset + tl.arange(0, BLOCK)`` indices, ``tl.load``/``tl.store`` whole-tile
ops) and lowers each vector op two ways (tech-lead directive):

- **fast path**: an HVX intrinsic (built later),
- **slow path**: a block-serial loop that is numerically equivalent and doubles
  as the golden reference; its reduction order is fixed (block-internal
  ascending) so three-way residuals (slow C vs fast C vs fp32 oracle) are
  attributable.

Unknown AST nodes must ``fail loudly`` rather than emit half-correct C, so a
coverage gap surfaces as an error, not as silently-wrong numerics.
"""

from __future__ import annotations

import ast
import warnings
from dataclasses import dataclass
from dataclasses import field

from ... import exc


_UNARYOP_C: dict[type[ast.unaryop], str] = {
    ast.USub: "-",
    ast.UAdd: "+",
}
_BINOP_C: dict[type[ast.operator], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    # combined tail masks (row-valid AND col-valid) -> bitwise-& on 0/1 bools
    ast.BitAnd: "&",
}

_CMP_C: dict[type[ast.cmpop], str] = {
    ast.Lt: "<",
    ast.Gt: ">",
    ast.LtE: "<=",
    ast.GtE: ">=",
    ast.Eq: "==",
    ast.NotEq: "!=",
}


def _is_none_expr(node: ast.expr | None) -> bool:
    return node is None or (isinstance(node, ast.Constant) and node.value is None)

# Host slow-path lowering of neutral math calls ({} = the argument).
# Golden reference uses the library transcendental (accurate host impl), NOT the
# fast path's polynomial approximation -- so the approximation error is visible
# in the fast-vs-golden residual and governed by the envelope, not cancelled by
# both sides sharing one approximation.
_MATH_HOST: dict[str, str] = {
    "sqrt": "sqrtf({})",
    "rsqrt": "(1.0f / sqrtf({}))",
    "exp": "expf({})",
    # Naive libm form on purpose (Rider 1/2): the slow-path golden stays a
    # *semantic* reference, formally independent of the fast path's stable
    # sign-select rewrite -- so a bug in that rewrite shows up in the residual
    # instead of cancelling. Safe here: the naive form is only infeasible under
    # qf32 (fast path), not in IEEE fp32 (this host build).
    "sigmoid": "(1.0f / (1.0f + expf(-({}))))",
    "tanh": "tanhf({})",
}


def _is_tl_call(node: ast.Call, attr: str) -> bool:
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == attr
        and isinstance(func.value, ast.Name)
        and func.value.id == "tl"
    )


def translate_expr(node: ast.expr, lane_var: str | None = None) -> str:
    """Translate a single Python expression node to a C expression string.

    ``lane_var`` is the block-loop index variable when translating inside the
    serial slow-path loop; the tile's ``tl.arange`` lowers to it.
    """
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return "1" if node.value else "0"
        if isinstance(node.value, int):
            return str(node.value)
        if isinstance(node.value, float):
            return f"{node.value!r}f"
        raise exc.BackendUnsupported(
            "qualcomm", f"C walker: unsupported constant {node.value!r}"
        )
    if isinstance(node, ast.UnaryOp):
        op = _UNARYOP_C.get(type(node.op))
        if op is None:
            raise exc.BackendUnsupported(
                "qualcomm",
                f"C walker: unsupported unary op {type(node.op).__name__}",
            )
        return f"({op}{translate_expr(node.operand, lane_var)})"
    if isinstance(node, ast.BinOp):
        op = _BINOP_C.get(type(node.op))
        if op is None:
            raise exc.BackendUnsupported(
                "qualcomm",
                f"C walker: unsupported binary op {type(node.op).__name__}",
            )
        left = translate_expr(node.left, lane_var)
        right = translate_expr(node.right, lane_var)
        return f"({left} {op} {right})"
    if isinstance(node, ast.Compare):
        # A cast ``static_cast<T>(x)`` parses as ``static_cast < T > x``.
        if isinstance(node.left, ast.Name) and node.left.id == "static_cast":
            target = translate_expr(node.comparators[0], lane_var)
            value = translate_expr(node.comparators[-1], lane_var)
            return f"static_cast<{target}>({value})"
        if len(node.ops) == 1 and type(node.ops[0]) in _CMP_C:
            left = translate_expr(node.left, lane_var)
            right = translate_expr(node.comparators[0], lane_var)
            return f"({left} {_CMP_C[type(node.ops[0])]} {right})"
        raise exc.BackendUnsupported(
            "qualcomm", "C walker: unsupported comparison expression"
        )
    if isinstance(node, ast.Subscript):
        # A newaxis broadcast (``v[:, None]``) is just the base at a fixed lane.
        if _is_broadcast_slice(node):
            return translate_expr(node.value, lane_var)
        value = translate_expr(node.value, lane_var)
        index = translate_expr(node.slice, lane_var)
        return f"{value}[{index}]"
    if isinstance(node, ast.Call):
        if _is_tl_call(node, "arange"):
            if lane_var is None:
                raise exc.BackendUnsupported(
                    "qualcomm",
                    "C walker: tl.arange outside a block-loop context",
                )
            return lane_var
        if _is_tl_call(node, "load"):
            ptr = translate_expr(node.args[0], lane_var)
            mask = node.args[1] if len(node.args) > 1 else None
            if _is_none_expr(mask):
                return f"(*({ptr}))"
            other = next(
                (k.value for k in node.keywords if k.arg == "other"), None
            )
            other_c = translate_expr(other, lane_var) if other is not None else "0"
            return f"({translate_expr(mask, lane_var)} ? (*({ptr})) : {other_c})"
        # Neutral math calls lowered for the host slow path (HVX intrinsics on
        # the device are a separate fast-path lowering).
        if isinstance(node.func, ast.Name) and node.func.id in _MATH_HOST:
            arg = translate_expr(node.args[0], lane_var)
            return _MATH_HOST[node.func.id].format(arg)
        raise exc.BackendUnsupported(
            "qualcomm",
            f"C walker: unsupported call {ast.dump(node.func)}",
        )
    raise exc.BackendUnsupported(
        "qualcomm",
        f"C walker: unsupported expression node {type(node).__name__}",
    )


def translate_stmt(node: ast.stmt, lane_var: str | None = None) -> str:
    """Translate a single Python statement to a C++ statement string.

    Locals are declared ``auto`` (the generated kernels compile as C++), so the
    slow path needs no separate type inference.
    """
    if isinstance(node, ast.Assign):
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            raise exc.BackendUnsupported(
                "qualcomm", "C walker: only single-name assignment targets"
            )
        target = node.targets[0].id
        return f"auto {target} = {translate_expr(node.value, lane_var)};"
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        call = node.value
        if _is_tl_call(call, "store"):
            ptr = translate_expr(call.args[0], lane_var)
            value = translate_expr(call.args[1], lane_var)
            mask = call.args[2] if len(call.args) > 2 else None
            if _is_none_expr(mask):
                return f"(*({ptr})) = {value};"
            guard = translate_expr(mask, lane_var)
            return f"if ({guard}) {{ (*({ptr})) = {value}; }}"
    raise exc.BackendUnsupported(
        "qualcomm",
        f"C walker: unsupported statement node {type(node).__name__}",
    )


# Arch-aware HVX op mapping. On v73 there is no direct sf+sf vector arithmetic;
# float ops accumulate in qf32 then convert back to IEEE (tech-lead: keep qf
# intermediate, convert at the boundary).
_HVX_BINOP_V73: dict[type[ast.operator], str] = {
    ast.Add: "Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf({a}, {b}))",
    ast.Sub: "Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf({a}, {b}))",
    ast.Mult: "Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf({a}, {b}))",
}


# HVX transcendental microkernels, transcribed bit-for-bit from the target
# validated on v73 silicon (exp 2.65e-6, sigmoid 2.42e-6 measured). Constants are
# hex-float so the text->fp32 round-trip is exact. hvx_exp_ps uses a
# product-rounding-limited reduction (full-precision hi, NO lo term) plus a
# |dk|<=1 range-correction (exhaustively verified over 268M fp32); hvx_sigmoid_ps
# is the numerically-stable sign-select form (naive 1/(1+exp(-a)) is infeasible
# under qf32). Composite error is charged at the call site (HEXKL_SIGMOID /
# HEXKL_EXP_*), not per constituent, so the helpers carry no marker strings.
_HVX_TRANSCENDENTAL_HELPERS = """\
/* HEXKL_HELPERS_BEGIN -- the qf32 intrinsics below are internal to composite
   microkernels; their error is charged at the call site via HEXKL_* markers,
   so the budget scan skips this block to avoid double-counting. */
static inline HVX_Vector _hx_spl(float c){ int u; __builtin_memcpy(&u,&c,4); return Q6_V_vsplat_R(u); }
static inline HVX_Vector _hx_mul(HVX_Vector a, HVX_Vector b){ return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a,b)); }
static inline HVX_Vector _hx_add(HVX_Vector a, HVX_Vector b){ return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a,b)); }
static inline HVX_Vector _hx_sub(HVX_Vector a, HVX_Vector b){ return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a,b)); }
static inline HVX_Vector hvx_exp_ps(HVX_Vector x){
    x = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x, _hx_spl(-88.0f)), _hx_spl(88.0f));
    HVX_Vector magic = _hx_spl(0x1.8p23f);
    HVX_Vector t = _hx_mul(x, _hx_spl(0x1.715476p+0f));
    HVX_Vector y = _hx_add(t, magic);
    HVX_Vector kf = _hx_sub(y, magic);
    HVX_Vector pk = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(y, magic), Q6_V_vsplat_R(127)), 23);
    HVX_Vector r = _hx_sub(x, _hx_mul(kf, _hx_spl(0x1.62e430p-1f)));
    HVX_Vector _half = _hx_spl(0x1.62e43p-2f), _ln2 = _hx_spl(0x1.62e43p-1f);
    HVX_VectorPred _rhi = Q6_Q_vcmp_gt_VsfVsf(r, _half);
    HVX_VectorPred _rlo = Q6_Q_vcmp_gt_VsfVsf(Q6_V_vor_VV(_half, Q6_V_vsplat_R((int)0x80000000)), r);
    r  = Q6_V_vmux_QVV(_rhi, _hx_sub(r, _ln2), r);
    pk = Q6_V_vmux_QVV(_rhi, _hx_mul(pk, _hx_spl(2.0f)), pk);
    r  = Q6_V_vmux_QVV(_rlo, _hx_add(r, _ln2), r);
    pk = Q6_V_vmux_QVV(_rlo, _hx_mul(pk, _hx_spl(0.5f)), pk);
    HVX_Vector p = _hx_spl(0x1.1254acp-7f);
    p = _hx_add(_hx_mul(p, r), _hx_spl(0x1.57338ap-5f));
    p = _hx_add(_hx_mul(p, r), _hx_spl(0x1.55543ap-3f));
    p = _hx_add(_hx_mul(p, r), _hx_spl(0x1.fffd9ap-2f));
    p = _hx_add(_hx_mul(p, r), _hx_spl(0x1.0p+0f));
    p = _hx_add(_hx_mul(p, r), _hx_spl(0x1.0p+0f));
    return _hx_mul(pk, p);
}
static inline HVX_Vector hvx_recip_ps(HVX_Vector d){
    HVX_Vector x = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF127EA), d);
    for (int _s = 0; _s < 3; _s++) x = _hx_mul(x, _hx_sub(_hx_spl(2.0f), _hx_mul(d, x)));
    return x;
}
static inline HVX_Vector hvx_sigmoid_ps(HVX_Vector a){
    HVX_Vector na = Q6_V_vor_VV(a, Q6_V_vsplat_R((int)0x80000000));
    HVX_Vector ea = hvx_exp_ps(na);
    HVX_Vector inv = hvx_recip_ps(_hx_add(ea, _hx_spl(1.0f)));
    HVX_VectorPred neg = Q6_Q_vcmp_gt_VsfVsf(_hx_spl(0.0f), a);
    return Q6_V_vmux_QVV(neg, _hx_mul(ea, inv), inv);
}
static inline HVX_Vector hvx_tanh_ps(HVX_Vector x){
    HVX_Vector s = hvx_sigmoid_ps(_hx_add(x, x));   /* sigmoid(2x) */
    return _hx_sub(_hx_add(s, s), _hx_spl(1.0f));   /* 2*sigmoid(2x) - 1 */
}
/* HEXKL_HELPERS_END */
"""

# HVX fast-path lowering of neutral transcendental calls, keyed by op name; the
# value is (helper call template, composite marker(s) charged to the budget).
_HVX_TRANSCENDENTAL: dict[str, tuple[str, tuple[str, ...]]] = {
    "sigmoid": ("hvx_sigmoid_ps({})", ("HEXKL_SIGMOID",)),
    "tanh": ("hvx_tanh_ps({})", ("HEXKL_TANH",)),
    "exp": ("hvx_exp_ps({})", ("HEXKL_EXP_REDUCE", "HEXKL_EXP_POLY_DEG5")),
}


def _uses_hvx_transcendental(stmts: list[ast.stmt]) -> bool:
    """Whether any statement calls a transcendental needing the HVX helpers."""
    return any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id in _HVX_TRANSCENDENTAL
        for s in stmts
        for n in ast.walk(s)
    )


def _strip_mask(stmt: ast.stmt) -> ast.stmt:
    """A copy of a tl.load / tl.store statement with its mask (and other=) gone.

    The 2D HVX skeleton guarantees validity structurally -- a scalar row guard
    for the row (M) mask and bounded N loops for the column (N) mask -- so the
    per-element mask is redundant. Stripping it keeps masked HVX out of the
    non-predicated fast path (masked-tail predication is a later block-body
    variant that plugs into the same skeleton).
    """
    if (
        isinstance(stmt, ast.Assign)
        and isinstance(stmt.value, ast.Call)
        and _is_tl_call(stmt.value, "load")
    ):
        c = stmt.value
        new = ast.Call(func=c.func, args=[c.args[0]], keywords=[])
        return ast.copy_location(
            ast.Assign(targets=stmt.targets, value=new), stmt
        )
    if _is_store_stmt(stmt):
        c = stmt.value  # type: ignore[attr-defined]
        new = ast.Call(func=c.func, args=c.args[:2], keywords=[])
        return ast.copy_location(ast.Expr(value=new), stmt)
    return stmt


def _emit_kernel_c_hvx_2d(
    name: str,
    params: list[tuple[str, str]],
    stmts: list[ast.stmt],
    block_sizes: dict[str, int],
    fake: bool = False,
    lanes_per_vec: int = 32,
    indent: str = "    ",
) -> str:
    """2D elementwise HVX fast path, emitted in two layers.

    Skeleton layer: outer row (M) loop, a scalar row guard for the M-tail mask,
    an inner N-vector loop, and an N scalar tail. Block-body layer: what each
    lane block emits -- HVX intrinsics (``fake=False``) or a scalar loop
    (``fake=True``). The skeleton is identical across the two, so the fake body
    is a zero-residual check of the split/index/tail logic before real HVX (and
    later, so masked-tail predication swaps only the block body).
    """
    axes = infer_axes(stmts)
    index_defs = [
        s
        for s in stmts
        if isinstance(s, ast.Assign) and _contains_tl(s.value, "arange")
    ]
    _m_def, m_size_var = _find_index_def(index_defs, "_BLOCK_SIZE")
    _n_def, n_size_var = _find_index_def(index_defs, "_RDIM_SIZE")
    # The N index runs to _RDIM_SIZE (padded); the REAL column count lives in the
    # N-tail mask (indices_1 < N). Loop to that real N so stripping the mask
    # cannot over-run: the loop bound *is* the column mask.
    n_bound = n_size_var
    outer: list[ast.stmt] = []
    inner: list[ast.stmt] = []
    row_guards: list[str] = []
    for s in stmts:
        if _is_store_stmt(s):
            inner.append(_strip_mask(s))
            continue
        var = s.targets[0].id
        spans_n = "N" in axes.get(var, frozenset())
        is_mask = isinstance(s.value, ast.Compare)
        if not spans_n:
            outer.append(s)
            if is_mask:  # a row (M) mask -> a scalar guard, not a per-elem mask
                row_guards.append(var)
        elif is_mask:  # a column (N) mask: its bound is the real N loop limit
            rhs = s.value.comparators[0]
            if not (
                len(s.value.ops) == 1
                and isinstance(s.value.ops[0], ast.Lt)
                and isinstance(rhs, ast.Constant)
            ):
                raise exc.BackendUnsupported(
                    "qualcomm", "HVX 2D: column mask is not `index < const`"
                )
            n_bound = str(rhs.value)
        else:  # per-element N data (redundant mask stripped)
            inner.append(_strip_mask(s))

    i2, i3, i4 = indent * 2, indent * 3, indent * 4
    g = indent if row_guards else ""  # extra indent inside the row guard
    param_str = ", ".join(f"{ct} {pn}" for ct, pn in params)
    param_str = f"{param_str}, const int* pid" if param_str else "const int* pid"
    lines = ["#include <cmath>"]
    if not fake:  # the fake body is pure scalar -> no HVX types/helpers, host-OK
        lines[:0] = ["#include <hexagon_types.h>", "#include <hexagon_protos.h>"]
        if _uses_hvx_transcendental(inner):
            lines.append(_HVX_TRANSCENDENTAL_HELPERS)
    lines.append(f'extern "C" void {name}({param_str}) {{')
    lines.append(f"{indent}const int {m_size_var} = {block_sizes[m_size_var]};")
    lines.append(f"{indent}for (int _m = 0; _m < {m_size_var}; _m++) {{")
    for s in outer:
        lines.append(f"{i2}{translate_stmt(s, '_m')}")
    if row_guards:
        lines.append(f"{i2}if ({' && '.join(row_guards)}) {{")

    def scalar_block(lane: str, pad: str) -> None:
        for s in inner:
            lines.append(f"{pad}{translate_stmt(s, lane)}")

    def hvx_block(base: str, pad: str) -> None:
        for s in inner:
            if s in index_defs:
                lines.append(f"{pad}{translate_stmt(s, base)}")
            else:
                lines.append(f"{pad}{translate_stmt_hvx(s)}")

    def scratch_block(base: str, pad: str) -> None:
        # HVX tail via an aligned padded scratch: scalar-copy the _tw valid
        # elements in (padding zeros), run the SAME HVX block body, scalar-copy
        # _tw out. No predicated store (aligned-only on this ISA), no OOB read
        # (scratch is in-bounds), no inter-row RMW -- last/non-last rows share
        # this one path. _tw's source is the skeleton's real-N bound (n_bound).
        lines.append(f"{pad}int _tw = {n_bound} - {base};")
        for s in inner:
            if s in index_defs:
                lines.append(f"{pad}{translate_stmt(s, base)}")
            elif (
                isinstance(s, ast.Assign)
                and isinstance(s.value, ast.Call)
                and _is_tl_call(s.value, "load")
            ):
                var = s.targets[0].id
                ptr = translate_expr(s.value.args[0])
                lines.append(
                    f"{pad}alignas(128) float _sc_{var}[{lanes_per_vec}] = {{0}};"
                )
                lines.append(
                    f"{pad}for (int _c = 0; _c < _tw; _c++) "
                    f"_sc_{var}[_c] = ({ptr})[_c];"
                )
                lines.append(
                    f"{pad}HVX_Vector {var} = *(HVX_Vector*)_sc_{var};"
                )
            elif _is_store_stmt(s):
                ptr = translate_expr(s.value.args[0])
                val = _translate_hvx_value(s.value.args[1])
                lines.append(f"{pad}alignas(128) float _sc_out[{lanes_per_vec}];")
                lines.append(f"{pad}*(HVX_Vector*)_sc_out = {val};")
                lines.append(
                    f"{pad}for (int _c = 0; _c < _tw; _c++) "
                    f"({ptr})[_c] = _sc_out[_c];"
                )
            else:
                lines.append(f"{pad}{translate_stmt_hvx(s)}")

    # inner N-vector loop (bounded by the REAL N, so the stripped mask is safe)
    lines.append(f"{g}{i2}int _n = 0;")
    lines.append(
        f"{g}{i2}for (; _n + {lanes_per_vec} <= {n_bound}; "
        f"_n += {lanes_per_vec}) {{"
    )
    if fake:  # skeleton with a scalar block body (zero-residual vs slow)
        lines.append(
            f"{g}{i3}for (int _c = _n; _c < _n + {lanes_per_vec}; _c++) {{"
        )
        scalar_block("_c", f"{g}{i4}")
        lines.append(f"{g}{i3}}}")
    else:
        hvx_block("_n", f"{g}{i3}")
    lines.append(f"{g}{i2}}}")
    # N tail: fake keeps a scalar loop (skeleton check); real runs the HVX poly
    # once over the remaining _tw columns via an aligned scratch (block-body
    # layer only -- the skeleton above is identical either way).
    if fake:
        lines.append(f"{g}{i2}for (; _n < {n_bound}; _n++) {{")
        scalar_block("_n", f"{g}{i3}")
        lines.append(f"{g}{i2}}}")
    else:
        lines.append(f"{g}{i2}if (_n < {n_bound}) {{")
        scratch_block("_n", f"{g}{i3}")
        lines.append(f"{g}{i2}}}")
    if row_guards:
        lines.append(f"{i2}}}")
    lines.append(f"{indent}}}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _translate_hvx_value(
    node: ast.expr, splat_map: dict[str, str] | None = None
) -> str:
    """Translate a value (vector) expression in the HVX fast path.

    ``splat_map`` maps a per-row scalar var to its splatted vector (a reduction
    result broadcast across the N lanes in the map phase).
    """
    splat_map = splat_map or {}
    if isinstance(node, ast.Name):
        return splat_map.get(node.id, node.id)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        # a literal scalar broadcast across all lanes
        return f"_hx_spl({float(node.value)!r}f)"
    if isinstance(node, ast.Subscript) and _is_broadcast_slice(node):
        return _translate_hvx_value(node.value, splat_map)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        # float negate = flip the sign bit (XOR), exact
        operand = _translate_hvx_value(node.operand, splat_map)
        return f"Q6_V_vxor_VV({operand}, Q6_V_vsplat_R((int)0x80000000))"
    if isinstance(node, ast.Call):
        if (
            isinstance(node.func, ast.Name)
            and node.func.id in _HVX_TRANSCENDENTAL
        ):
            tmpl, markers = _HVX_TRANSCENDENTAL[node.func.id]
            call = tmpl.format(_translate_hvx_value(node.args[0], splat_map))
            # charge the composite marker(s) to the budget at the call site
            return call + "".join(f" /* {m} */" for m in markers)
        raise exc.BackendUnsupported(
            "qualcomm", f"HVX: unsupported call {ast.dump(node.func)}"
        )
    if isinstance(node, ast.BinOp):
        a = _translate_hvx_value(node.left, splat_map)
        b = _translate_hvx_value(node.right, splat_map)
        if isinstance(node.op, ast.Div):
            # no vector divide: a/b = a * reciprocal(b) (3-step Newton)
            return (
                f"Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf({a}, "
                f"hvx_recip_ps({b}) /* HEXKL_RECIP_NEWTON */))"
            )
        tmpl = _HVX_BINOP_V73.get(type(node.op))
        if tmpl is None:
            raise exc.BackendUnsupported(
                "qualcomm", f"HVX: unsupported op {type(node.op).__name__}"
            )
        return tmpl.format(a=a, b=b)
    raise exc.BackendUnsupported(
        "qualcomm", f"HVX: unsupported value node {type(node).__name__}"
    )


def translate_stmt_hvx(
    node: ast.stmt, splat_map: dict[str, str] | None = None
) -> str:
    """Translate a data statement to a whole-vector HVX op (32 floats/op).

    Index math stays scalar (the pointer expressions); the loaded/stored/
    computed values are HVX vectors via unaligned vector load/store.
    """
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        target = node.targets[0].id
        value = node.value
        if isinstance(value, ast.Call) and _is_tl_call(value, "load"):
            _require_no_mask_hvx(value)
            ptr = translate_expr(value.args[0])
            return f"HVX_Vector {target} = (*((HVX_UVector*)({ptr})));"
        return f"HVX_Vector {target} = {_translate_hvx_value(value, splat_map)};"
    if _is_store_stmt(node):
        call = node.value  # type: ignore[attr-defined]
        _require_no_mask_hvx(call, store=True)
        ptr = translate_expr(call.args[0])
        value = _translate_hvx_value(call.args[1], splat_map)
        return f"*((HVX_UVector*)({ptr})) = {value};"
    raise exc.BackendUnsupported(
        "qualcomm", f"HVX: unsupported statement {type(node).__name__}"
    )


def _require_no_mask_hvx(call: ast.Call, store: bool = False) -> None:
    idx = 2 if store else 1
    mask = call.args[idx] if len(call.args) > idx else None
    if not _is_none_expr(mask):
        raise exc.BackendUnsupported(
            "qualcomm", "HVX: masked vector access (tail goes to the scalar loop)"
        )


def translate_body(
    stmts: list[ast.stmt],
    lane_var: str,
    block_size_var: str,
    indent: str = "    ",
) -> str:
    """Emit the serial slow-path block loop wrapping the kernel statements.

    Every statement runs inside a single ascending block loop (scalar values
    are recomputed each iteration -- correct, if redundant, for the golden slow
    path); the tile's ``tl.arange`` lowers to the loop index ``lane_var``.
    """
    inner = "\n".join(
        f"{indent}{indent}{translate_stmt(s, lane_var)}" for s in stmts
    )
    return (
        f"{indent}for (int {lane_var} = 0; "
        f"{lane_var} < {block_size_var}; {lane_var}++) {{\n"
        f"{inner}\n"
        f"{indent}}}"
    )


_DIM_TO_AXIS: dict[int, str] = {0: "M", 1: "N"}


def _is_broadcast_slice(node: ast.Subscript) -> bool:
    """True for a numpy-style newaxis subscript like ``v[:, None]``."""
    sl = node.slice
    if isinstance(sl, ast.Tuple):
        return any(isinstance(e, ast.Constant) and e.value is None for e in sl.elts)
    return isinstance(sl, ast.Constant) and sl.value is None


def _axes_of(node: ast.expr, axes: dict[str, frozenset[str]]) -> frozenset[str]:
    """The set of tile axes ({"M"}, {"N"}, {"M","N"}, or {}) a value spans."""
    if isinstance(node, ast.Name):
        return axes.get(node.id, frozenset())
    if isinstance(node, ast.Constant):
        return frozenset()
    if isinstance(node, ast.BinOp):
        return _axes_of(node.left, axes) | _axes_of(node.right, axes)
    if isinstance(node, ast.UnaryOp):
        return _axes_of(node.operand, axes)
    if isinstance(node, ast.Subscript):
        # Broadcast newaxis (``[:, None]``) repositions but doesn't change the
        # axis set; a plain index keeps the base's axes for our kernels.
        return _axes_of(node.value, axes)
    if isinstance(node, ast.Compare):
        # A cast ``static_cast<T>(expr)`` parses as ``static_cast < T > expr``;
        # its value is the final comparator.
        if isinstance(node.left, ast.Name) and node.left.id == "static_cast":
            return _axes_of(node.comparators[-1], axes)
        result_cmp: frozenset[str] = _axes_of(node.left, axes)
        for c in node.comparators:
            result_cmp |= _axes_of(c, axes)
        return result_cmp
    if isinstance(node, ast.Call):
        if _is_tl_call(node, "arange"):
            size = node.args[1]
            if isinstance(size, ast.Name):
                if size.id.startswith("_BLOCK_SIZE"):
                    return frozenset({"M"})
                if size.id.startswith("_RDIM_SIZE"):
                    return frozenset({"N"})
            return frozenset()
        if _is_tl_call(node, "sum") or _is_tl_call(node, "max") or _is_tl_call(
            node, "min"
        ):
            dim = node.args[1]
            reduced = (
                _DIM_TO_AXIS.get(dim.value)
                if isinstance(dim, ast.Constant)
                else None
            )
            base = _axes_of(node.args[0], axes)
            return base - {reduced} if reduced is not None else base
        # tl.load / math calls: union over the argument axes.
        result: frozenset[str] = frozenset()
        for a in node.args:
            result |= _axes_of(a, axes)
        return result
    # Conservative default: union over any referenced names.
    result = frozenset()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            result |= axes.get(sub.id, frozenset())
    return result


def infer_axes(stmts: list[ast.stmt]) -> dict[str, frozenset[str]]:
    """Tag each assigned variable with the tile axes it spans.

    ``{"M"}`` = tile (block) axis only, ``{"N"}`` = reduction axis only,
    ``{"M","N"}`` = full 2D tile, ``frozenset()`` = scalar. Seeded from the
    ``tl.arange`` size-var naming (``_BLOCK_SIZE_*`` -> M, ``_RDIM_SIZE_*`` -> N)
    and propagated through the body; ``tl.sum(v, dim)`` drops the reduced axis.
    """
    axes: dict[str, frozenset[str]] = {}
    for node in stmts:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(
            node.targets[0], ast.Name
        ):
            axes[node.targets[0].id] = _axes_of(node.value, axes)
    return axes


_REDUCTIONS = ("sum", "max", "min")


def _contains_tl(node: ast.expr, attr: str) -> bool:
    return any(
        isinstance(sub, ast.Call) and _is_tl_call(sub, attr)
        for sub in ast.walk(node)
    )


def has_reduction(stmts: list[ast.stmt]) -> bool:
    """Whether the kernel body contains a reduction (tl.sum/max/min) node."""
    return any(
        isinstance(s, ast.Assign)
        and any(_contains_tl(s.value, r) for r in _REDUCTIONS)
        for s in stmts
    )


def _is_store_stmt(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and _is_tl_call(node.value, "store")
    )


@dataclass
class PhaseSplit:
    """A kernel body split by the reduction scalar-barrier into loop phases.

    ``prelude`` (scalars, hoisted before the M loop), ``index_defs`` (the
    ``tl.arange`` tile/reduction index definitions -> loop headers), ``phase1``
    (per-element work feeding the reduction -> reduce loop over N),
    ``reduction`` (the ``tl.sum`` node), ``finalize`` (per-row scalar chain
    derived from the reduction -> between loops), ``phase2`` (per-element work
    after the reduction -> map loop over N), ``store``.
    """

    prelude: list[ast.stmt] = field(default_factory=list)
    index_defs: list[ast.stmt] = field(default_factory=list)
    phase1: list[ast.stmt] = field(default_factory=list)
    reduction: list[ast.stmt] = field(default_factory=list)
    finalize: list[ast.stmt] = field(default_factory=list)
    phase2: list[ast.stmt] = field(default_factory=list)
    store: list[ast.stmt] = field(default_factory=list)


def split_phases(
    stmts: list[ast.stmt], axes: dict[str, frozenset[str]]
) -> PhaseSplit:
    """Partition a kernel body into phases around the reduction barrier."""
    red_idx: int | None = None
    for i, s in enumerate(stmts):
        if isinstance(s, ast.Assign) and any(
            _contains_tl(s.value, r) for r in _REDUCTIONS
        ):
            red_idx = i
            break

    ph = PhaseSplit()
    for i, s in enumerate(stmts):
        if _is_store_stmt(s):
            ph.store.append(s)
            continue
        if not (
            isinstance(s, ast.Assign)
            and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Name)
        ):
            raise exc.BackendUnsupported(
                "qualcomm",
                f"C walker: unsupported top-level statement {type(s).__name__}",
            )
        if red_idx is not None and i == red_idx:
            ph.reduction.append(s)
            continue
        if _contains_tl(s.value, "arange"):
            ph.index_defs.append(s)
            continue
        has_n = "N" in axes.get(s.targets[0].id, frozenset())
        before = red_idx is None or i < red_idx
        if before:
            (ph.phase1 if has_n else ph.prelude).append(s)
        else:
            (ph.phase2 if has_n else ph.finalize).append(s)
    return ph


def _arange_size_var(stmt: ast.stmt) -> str | None:
    for sub in ast.walk(stmt):
        if isinstance(sub, ast.Call) and _is_tl_call(sub, "arange"):
            size = sub.args[1]
            if isinstance(size, ast.Name):
                return size.id
    return None


def _find_index_def(
    index_defs: list[ast.stmt], prefix: str
) -> tuple[ast.stmt, str]:
    for s in index_defs:
        var = _arange_size_var(s)
        if var is not None and var.startswith(prefix):
            return s, var
    raise exc.BackendUnsupported(
        "qualcomm", f"C walker: no index def for {prefix}"
    )


def _lower_reduction(
    stmt: ast.Assign, lane_var: str, acc: str
) -> tuple[str, str, str]:
    """Decompose a reduction assignment into (init, accumulate, finalize) lines.

    Order contract: accumulate runs over the loop in ascending lane order from
    the unit element; finalize applies any wrapping (e.g. a cast) to the drained
    accumulator. Only ``sum`` is implemented; others fail loudly.
    """
    target = stmt.targets[0].id
    value = stmt.value
    red_call = next(
        sub
        for sub in ast.walk(value)
        if isinstance(sub, ast.Call) and any(_is_tl_call(sub, r) for r in _REDUCTIONS)
    )
    func = red_call.func
    assert isinstance(func, ast.Attribute)
    input_c = translate_expr(red_call.args[0], lane_var)
    if func.attr == "sum":
        # sum accumulates from the unit element 0 in ascending lane order.
        init = f"float {acc} = 0.0f;"
        accumulate = f"{acc} += {input_c};"
    elif func.attr == "max":
        # max is EXACT (a selection, no arithmetic) -> zero numerical error; the
        # tree order and the ascending order give the identical result.
        init = f"float {acc} = -INFINITY;"
        accumulate = f"{acc} = fmaxf({acc}, {input_c});"
    elif func.attr == "min":
        init = f"float {acc} = INFINITY;"
        accumulate = f"{acc} = fminf({acc}, {input_c});"
    else:
        raise exc.BackendUnsupported(
            "qualcomm", f"C walker: reduction {func.attr!r} not implemented yet"
        )
    if value is red_call:
        finalize = f"auto {target} = {acc};"
    elif (
        isinstance(value, ast.Compare)
        and isinstance(value.left, ast.Name)
        and value.left.id == "static_cast"
    ):
        cast_t = translate_expr(value.comparators[0])
        finalize = f"auto {target} = static_cast<{cast_t}>({acc});"
    else:
        raise exc.BackendUnsupported(
            "qualcomm", "C walker: unsupported reduction wrapper"
        )
    return init, accumulate, finalize


def _names_in(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _needed_phase1(
    phase1: list[ast.stmt], consumers: list[ast.stmt]
) -> list[ast.stmt]:
    """The phase-1 statements phase-2 transitively depends on.

    Phase-2 re-runs phase-1's per-element work (it shares no state with the
    reduce loop) but only what it actually consumes -- e.g. it reloads the input
    tile but not the intermediate square that only fed the reduction.
    """
    needed: set[str] = set()
    for c in consumers:
        needed |= _names_in(c)
    kept: list[ast.stmt] = []
    for s in reversed(phase1):
        if (
            isinstance(s, ast.Assign)
            and isinstance(s.targets[0], ast.Name)
            and s.targets[0].id in needed
        ):
            kept.append(s)
            needed |= _names_in(s.value)
    kept.reverse()
    return kept


def _classify_elementwise(
    stmts: list[ast.stmt],
) -> tuple[list[ast.stmt], list[ast.stmt], list[ast.stmt]]:
    """Split an elementwise body into (prelude, index_defs, data).

    prelude = loop-invariant scalars; index_defs = the tl.arange tile index;
    data = the per-element loads/arithmetic/stores (tainted from tl.load).
    """
    prelude: list[ast.stmt] = []
    index_defs: list[ast.stmt] = []
    data: list[ast.stmt] = []
    data_vars: set[str] = set()
    for s in stmts:
        if _is_store_stmt(s):
            data.append(s)
            continue
        if not (
            isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name)
        ):
            raise exc.BackendUnsupported(
                "qualcomm", f"HVX: unsupported statement {type(s).__name__}"
            )
        target = s.targets[0].id
        if _contains_tl(s.value, "arange"):
            index_defs.append(s)
        elif _contains_tl(s.value, "load") or (_names_in(s.value) & data_vars):
            data.append(s)
            data_vars.add(target)
        else:
            prelude.append(s)
    return prelude, index_defs, data


def _split_multi_reduction(
    stmts: list[ast.stmt], axes: dict[str, frozenset[str]]
) -> tuple[
    list[ast.stmt],
    list[tuple[ast.stmt, list[ast.stmt], list[ast.stmt]]],
    list[ast.stmt],
    ast.stmt,
]:
    """Split a body with >=1 reduction into a phase SEQUENCE.

    Returns ``(m_setup, reductions, all_nmap, store)`` where m_setup is the
    per-row scalar/M setup (before any reduction), reductions is an ordered list
    of ``(reduction_stmt, nmap_before, scalars_after)`` -- the per-element (N)
    statements defined before that barrier and the per-row scalars (broadcasts)
    that follow it -- and all_nmap is every N statement (for the final map).
    """
    m_setup: list[ast.stmt] = []
    reductions: list[tuple[ast.stmt, list[ast.stmt], list[ast.stmt]]] = []
    all_nmap: list[ast.stmt] = []
    store: ast.stmt | None = None
    seen = 0
    for s in stmts:
        if _is_store_stmt(s):
            store = s
            continue
        is_red = isinstance(s, ast.Assign) and any(
            _contains_tl(s.value, r) for r in _REDUCTIONS
        )
        is_arange = isinstance(s, ast.Assign) and _contains_tl(s.value, "arange")
        spans_n = "N" in axes.get(
            s.targets[0].id if isinstance(s, ast.Assign) else "", frozenset()
        )
        if is_red:
            reductions.append((s, list(all_nmap), []))
            seen += 1
        elif is_arange:
            if s.targets[0].id.startswith("indices") and not spans_n:
                m_setup.append(s)  # the M index def
        elif spans_n:
            all_nmap.append(s)
        elif seen == 0:
            m_setup.append(s)
        else:
            reductions[-1][2].append(s)  # a broadcast scalar after this barrier
    assert store is not None
    return m_setup, reductions, all_nmap, store


def emit_multi_reduction_c(
    name: str,
    params: list[tuple[str, str]],
    stmts: list[ast.stmt],
    block_sizes: dict[str, int],
    indent: str = "    ",
) -> str:
    """Serial slow path for a body with a *sequence* of reductions (e.g. softmax:
    reduce-max -> map -> reduce-sum -> map). Each reduction closes a loop and
    defines a per-row scalar live-out; later loops re-emit only the per-element
    work they consume (no shared state with earlier reduce loops)."""
    axes = infer_axes(stmts)
    index_defs = [
        s
        for s in stmts
        if isinstance(s, ast.Assign) and _contains_tl(s.value, "arange")
    ]
    n_def, n_size_var = _find_index_def(index_defs, "_RDIM_SIZE")
    _m_def, m_size_var = _find_index_def(index_defs, "_BLOCK_SIZE")
    m_setup, reductions, all_nmap, store = _split_multi_reduction(stmts, axes)

    i2, i3 = indent * 2, indent * 3
    param_str = ", ".join(f"{ct} {pn}" for ct, pn in params)
    param_str = f"{param_str}, const int* pid" if param_str else "const int* pid"
    lines = ["#include <cmath>"]
    lines.append(f'extern "C" void {name}({param_str}) {{')
    lines.append(f"{indent}const int {m_size_var} = {block_sizes[m_size_var]};")
    lines.append(f"{indent}for (int _m = 0; _m < {m_size_var}; _m++) {{")
    for s in m_setup:
        lines.append(f"{i2}{translate_stmt(s, '_m')}")
    for k, (red, nmap_before, scalars_after) in enumerate(reductions):
        acc = f"_acc_{k}"
        init, accumulate, finalize = _lower_reduction(red, "_n", acc)
        lines.append(f"{i2}{init}")
        lines.append(f"{i2}for (int _n = 0; _n < {n_size_var}; _n++) {{")
        lines.append(f"{i3}{translate_stmt(n_def, '_n')}")
        for s in _needed_phase1(nmap_before, [red]):
            lines.append(f"{i3}{translate_stmt(s, '_n')}")
        lines.append(f"{i3}{accumulate}")
        lines.append(f"{i2}}}")
        lines.append(f"{i2}{finalize}")
        for s in scalars_after:
            lines.append(f"{i2}{translate_stmt(s)}")
    # final map loop
    lines.append(f"{i2}for (int _n = 0; _n < {n_size_var}; _n++) {{")
    lines.append(f"{i3}{translate_stmt(n_def, '_n')}")
    for s in _needed_phase1(all_nmap, [store]):
        lines.append(f"{i3}{translate_stmt(s, '_n')}")
    lines.append(f"{i3}{translate_stmt(store, '_n')}")
    lines.append(f"{i2}}}")
    lines.append(f"{indent}}}")
    lines.append("}")
    return "\n".join(lines) + "\n"


_HVX_RED_OPS = {
    # kind: (vacc init, vector accumulate, tree combine, scalar combine)
    "sum": (
        "Q6_V_vzero()",
        "Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf({v}, {x}))",
        "Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf({v}, Q6_V_vror_VR({v}, _b)))",
        "{a} += ((const float*)&{v})[0];",
    ),
    "max": (
        "_hx_spl(-INFINITY)",
        "Q6_Vsf_vmax_VsfVsf({v}, {x})",
        "Q6_Vsf_vmax_VsfVsf({v}, Q6_V_vror_VR({v}, _b))",
        "{a} = fmaxf({a}, ((const float*)&{v})[0]);",
    ),
    "min": (
        "_hx_spl(INFINITY)",
        "Q6_Vsf_vmin_VsfVsf({v}, {x})",
        "Q6_Vsf_vmin_VsfVsf({v}, Q6_V_vror_VR({v}, _b))",
        "{a} = fminf({a}, ((const float*)&{v})[0]);",
    ),
}


def emit_multi_reduction_c_hvx(
    name: str,
    params: list[tuple[str, str]],
    stmts: list[ast.stmt],
    block_sizes: dict[str, int],
    lanes_per_vec: int = 32,
    indent: str = "    ",
) -> str:
    """HVX fast path for a reduction SEQUENCE (softmax). Per row: each reduction
    runs an HVX vector accumulate + a rotate-tree horizontal reduce (add for sum,
    max/min otherwise) then a scalar tail; per-row scalar live-outs are splatted
    into the maps that feed later reductions and the final map."""
    axes = infer_axes(stmts)
    index_defs = [
        s
        for s in stmts
        if isinstance(s, ast.Assign) and _contains_tl(s.value, "arange")
    ]
    n_def, n_size_var = _find_index_def(index_defs, "_RDIM_SIZE")
    _m_def, m_size_var = _find_index_def(index_defs, "_BLOCK_SIZE")
    m_setup, reductions, all_nmap, store = _split_multi_reduction(stmts, axes)

    def red_info(red: ast.stmt) -> tuple[str, str]:
        call = next(
            sub
            for sub in ast.walk(red.value)
            if isinstance(sub, ast.Call)
            and any(_is_tl_call(sub, r) for r in _REDUCTIONS)
        )
        return call.func.attr, translate_expr(call.args[0])  # kind, input

    scalar_vars = {s.targets[0].id for s in m_setup if isinstance(s, ast.Assign)}
    for red, _nb, scalars_after in reductions:
        scalar_vars.add(red.targets[0].id)
        scalar_vars.update(s.targets[0].id for s in scalars_after)
    used: set[str] = set(_names_in(store))
    for red, nb, _sa in reductions:
        for s in _needed_phase1(nb, [red]):
            used |= _names_in(s)
    for s in _needed_phase1(all_nmap, [store]):
        used |= _names_in(s)
    splat_map = {
        n: f"_spl_{n}"
        for n in used
        if n in scalar_vars and "N" not in axes.get(n, frozenset())
    }

    i2, i3 = indent * 2, indent * 3
    param_str = ", ".join(f"{ct} {pn}" for ct, pn in params)
    param_str = f"{param_str}, const int* pid" if param_str else "const int* pid"
    lines = [
        "#include <hexagon_types.h>",
        "#include <hexagon_protos.h>",
        "#include <cmath>",
        _HVX_TRANSCENDENTAL_HELPERS,
    ]
    lines.append(f'extern "C" void {name}({param_str}) {{')
    lines.append(f"{indent}const int {m_size_var} = {block_sizes[m_size_var]};")
    lines.append(f"{indent}for (int _m = 0; _m < {m_size_var}; _m++) {{")
    for s in m_setup:
        lines.append(f"{i2}{translate_stmt(s, '_m')}")

    def splat_new(defined: set[str]) -> None:
        for var, spl in splat_map.items():
            if var in defined:
                lines.append(f"{i2}HVX_Vector {spl} = _hx_spl({var});")

    lines.append(f"{indent*2}int _n = 0;")
    for k, (red, nmap_before, scalars_after) in enumerate(reductions):
        kind, red_input = red_info(red)
        vinit, vacc_op, tree_op, scomb = _HVX_RED_OPS[kind]
        acc, vacc = f"_acc_{k}", f"_vacc_{k}"
        init, accumulate, finalize = _lower_reduction(red, "_n", acc)
        closure = _needed_phase1(nmap_before, [red])
        lines.append(f"{i2}{init}")
        lines.append(f"{i2}HVX_Vector {vacc} = {vinit};")
        lines.append(f"{i2}_n = 0;")
        lines.append(
            f"{i2}for (; _n + {lanes_per_vec} <= {n_size_var}; "
            f"_n += {lanes_per_vec}) {{"
        )
        lines.append(f"{i3}{translate_stmt(n_def, '_n')}")
        for s in closure:
            lines.append(f"{i3}{translate_stmt_hvx(s, splat_map)}")
        lines.append(f"{i3}{vacc} = {vacc_op.format(v=vacc, x=red_input)};")
        lines.append(f"{i2}}}")
        lines.append(
            f"{i2}for (int _b = 64; _b >= 4; _b >>= 1) "
            f"{vacc} = {tree_op.format(v=vacc)};"
        )
        lines.append(f"{i2}{scomb.format(a=acc, v=vacc)}")
        lines.append(f"{i2}for (; _n < {n_size_var}; _n++) {{")
        lines.append(f"{i3}{translate_stmt(n_def, '_n')}")
        for s in closure:
            lines.append(f"{i3}{translate_stmt(s, '_n')}")
        lines.append(f"{i3}{accumulate}")
        lines.append(f"{i2}}}")
        lines.append(f"{i2}{finalize}")
        for s in scalars_after:
            lines.append(f"{i2}{translate_stmt(s)}")
        splat_new({red.targets[0].id} | {s.targets[0].id for s in scalars_after})

    # final map: HVX vector loop + scalar tail
    final_closure = _needed_phase1(all_nmap, [store])
    lines.append(f"{i2}_n = 0;")
    lines.append(
        f"{i2}for (; _n + {lanes_per_vec} <= {n_size_var}; "
        f"_n += {lanes_per_vec}) {{"
    )
    lines.append(f"{i3}{translate_stmt(n_def, '_n')}")
    for s in [*final_closure, store]:
        lines.append(f"{i3}{translate_stmt_hvx(s, splat_map)}")
    lines.append(f"{i2}}}")
    lines.append(f"{i2}for (; _n < {n_size_var}; _n++) {{")
    lines.append(f"{i3}{translate_stmt(n_def, '_n')}")
    for s in [*final_closure, store]:
        lines.append(f"{i3}{translate_stmt(s, '_n')}")
    lines.append(f"{i2}}}")
    lines.append(f"{indent}}}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def emit_kernel_c_hvx(
    name: str,
    params: list[tuple[str, str]],
    stmts: list[ast.stmt],
    block_sizes: dict[str, int],
    ivar: str = "_i",
    lanes_per_vec: int = 32,
    indent: str = "    ",
) -> str:
    """Assemble an elementwise HVX fast-path kernel.

    A vector loop processes ``lanes_per_vec`` (32) floats per HVX op; a scalar
    tail loop (same body, slow-path lowering) handles the remainder. Index math
    is scalar in both; only the data statements differ (HVX vs scalar).
    """
    if len(block_sizes) != 1:
        raise exc.BackendUnsupported(
            "qualcomm", f"HVX: expected one block size, got {block_sizes}"
        )
    block_var, block_val = next(iter(block_sizes.items()))
    prelude, index_defs, data = _classify_elementwise(stmts)
    param_str = ", ".join(f"{ct} {pn}" for ct, pn in params)
    param_str = f"{param_str}, const int* pid" if param_str else "const int* pid"
    i2, i3 = indent * 2, indent * 3
    lines = ["#include <hexagon_types.h>", "#include <hexagon_protos.h>"]
    # the scalar tail uses the slow-path lowering, which may emit libm calls
    lines.append("#include <cmath>")
    if _uses_hvx_transcendental(data):
        lines.append(_HVX_TRANSCENDENTAL_HELPERS)
    lines.append(f'extern "C" void {name}({param_str}) {{')
    lines.append(f"{indent}const int {block_var} = {block_val};")
    for s in prelude:
        lines.append(f"{indent}{translate_stmt(s)}")
    lines.append(f"{indent}int {ivar} = 0;")
    # vector loop: full HVX vectors
    lines.append(
        f"{indent}for (; {ivar} + {lanes_per_vec} <= {block_var}; "
        f"{ivar} += {lanes_per_vec}) {{"
    )
    for s in [*index_defs, *data]:
        line = translate_stmt(s, ivar) if s in index_defs else translate_stmt_hvx(s)
        lines.append(f"{i2}{line}")
    lines.append(f"{indent}}}")
    # scalar tail: remaining lanes, slow-path lowering
    lines.append(f"{indent}for (; {ivar} < {block_var}; {ivar}++) {{")
    for s in [*index_defs, *data]:
        lines.append(f"{i2}{translate_stmt(s, ivar)}")
    lines.append(f"{indent}}}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def emit_reduction_kernel_c(
    name: str,
    params: list[tuple[str, str]],
    stmts: list[ast.stmt],
    block_sizes: dict[str, int],
    indent: str = "    ",
) -> str:
    """Assemble a 2D reduction kernel (serial slow path) as compilable C++.

    Structure: an outer loop over the tile (M) lanes; per lane a phase-1 reduce
    loop over the reduction axis (N) that accumulates from the unit element, a
    finalize (per-row scalars), then a phase-2 map loop over N. Phase-2 re-emits
    phase-1's per-element work so it shares no state with the reduce loop.
    """
    axes = infer_axes(stmts)
    ph = split_phases(stmts, axes)
    if len(ph.reduction) != 1:
        raise exc.BackendUnsupported(
            "qualcomm", f"C walker: expected one reduction, got {len(ph.reduction)}"
        )
    m_def, m_size_var = _find_index_def(ph.index_defs, "_BLOCK_SIZE")
    n_def, n_size_var = _find_index_def(ph.index_defs, "_RDIM_SIZE")
    if m_size_var not in block_sizes:
        raise exc.BackendUnsupported(
            "qualcomm", f"C walker: unknown block size {m_size_var}"
        )
    acc = "_acc_0"
    init, accumulate, finalize_red = _lower_reduction(ph.reduction[0], "_n", acc)

    i2, i3 = indent * 2, indent * 3
    lines: list[str] = ["#include <cmath>"]
    param_str = ", ".join(f"{ct} {pn}" for ct, pn in params)
    param_str = f"{param_str}, const int* pid" if param_str else "const int* pid"
    lines.append(f'extern "C" void {name}({param_str}) {{')
    lines.append(f"{indent}const int {m_size_var} = {block_sizes[m_size_var]};")
    lines.append(f"{indent}for (int _m = 0; _m < {m_size_var}; _m++) {{")
    # M-level setup (prelude scalars + the M index def, incl. any tail mask) in
    # source order -- e.g. mask = indices_0 < M must follow indices_0's decl.
    m_setup = {id(s) for s in ph.prelude} | {id(m_def)}
    for s in stmts:
        if id(s) in m_setup:
            lines.append(f"{i2}{translate_stmt(s, '_m')}")
    lines.append(f"{i2}{init}")
    # phase-1 reduce loop
    lines.append(f"{i2}for (int _n = 0; _n < {n_size_var}; _n++) {{")
    lines.append(f"{i3}{translate_stmt(n_def, '_n')}")
    for s in ph.phase1:
        lines.append(f"{i3}{translate_stmt(s, '_n')}")
    lines.append(f"{i3}{accumulate}")
    lines.append(f"{i2}}}")
    # finalize (per-row scalars)
    lines.append(f"{i2}{finalize_red}")
    for s in ph.finalize:
        lines.append(f"{i2}{translate_stmt(s)}")
    # phase-2 map loop (re-emit phase-1 per-element work, then the map + store)
    lines.append(f"{i2}for (int _n = 0; _n < {n_size_var}; _n++) {{")
    lines.append(f"{i3}{translate_stmt(n_def, '_n')}")
    reload_p1 = _needed_phase1(ph.phase1, [*ph.phase2, *ph.store])
    for s in [*reload_p1, *ph.phase2, *ph.store]:
        lines.append(f"{i3}{translate_stmt(s, '_n')}")
    lines.append(f"{i2}}}")
    lines.append(f"{indent}}}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def emit_reduction_kernel_c_hvx(
    name: str,
    params: list[tuple[str, str]],
    stmts: list[ast.stmt],
    block_sizes: dict[str, int],
    lanes_per_vec: int = 32,
    indent: str = "    ",
) -> str:
    """Assemble a 2D reduction kernel (RMSNorm-shaped) HVX fast path.

    Per tile (M) row: phase-1 accumulates ``lanes_per_vec`` squares per HVX op
    then a rotate-add tree collapses the vector to a scalar; the scalar finalize
    (mean, rsqrt) runs once; phase-2 maps over N in HVX with the per-row scalars
    splat across the lanes. A scalar tail (slow-path lowering) closes each loop.
    """
    axes = infer_axes(stmts)
    ph = split_phases(stmts, axes)
    if len(ph.reduction) != 1:
        raise exc.BackendUnsupported(
            "qualcomm", f"HVX: expected one reduction, got {len(ph.reduction)}"
        )
    m_def, m_size_var = _find_index_def(ph.index_defs, "_BLOCK_SIZE")
    n_def, n_size_var = _find_index_def(ph.index_defs, "_RDIM_SIZE")
    vacc, acc = "_vacc_0", "_acc_0"
    init, accumulate, finalize_red = _lower_reduction(ph.reduction[0], "_n", acc)
    red_call = next(
        sub
        for sub in ast.walk(ph.reduction[0].value)
        if isinstance(sub, ast.Call) and any(_is_tl_call(sub, r) for r in _REDUCTIONS)
    )
    red_input = translate_expr(red_call.args[0])

    scalar_vars = (
        {s.targets[0].id for s in ph.prelude}
        | {s.targets[0].id for s in ph.finalize}
        | {ph.reduction[0].targets[0].id}
    )
    p2_names: set[str] = set()
    for s in [*ph.phase2, *ph.store]:
        p2_names |= _names_in(s)
    splat_map = {
        n: f"_spl_{n}"
        for n in p2_names
        if n in scalar_vars and "N" not in axes.get(n, frozenset())
    }
    reload_p1 = _needed_phase1(ph.phase1, [*ph.phase2, *ph.store])

    i2, i3 = indent * 2, indent * 3
    param_str = ", ".join(f"{ct} {pn}" for ct, pn in params)
    param_str = f"{param_str}, const int* pid" if param_str else "const int* pid"
    lines = [
        "#include <hexagon_types.h>",
        "#include <hexagon_protos.h>",
        "#include <cmath>",
    ]
    lines.append(f'extern "C" void {name}({param_str}) {{')
    lines.append(f"{indent}const int {m_size_var} = {block_sizes[m_size_var]};")
    lines.append(f"{indent}for (int _m = 0; _m < {m_size_var}; _m++) {{")
    m_setup = {id(s) for s in ph.prelude} | {id(m_def)}
    for s in stmts:
        if id(s) in m_setup:
            lines.append(f"{i2}{translate_stmt(s, '_m')}")
    # phase-1: HVX accumulate + rotate-add horizontal reduce, then scalar tail
    lines.append(f"{i2}{init}")
    lines.append(f"{i2}HVX_Vector {vacc} = Q6_V_vzero();")
    lines.append(f"{i2}int _n = 0;")
    lines.append(
        f"{i2}for (; _n + {lanes_per_vec} <= {n_size_var}; _n += {lanes_per_vec}) {{"
    )
    lines.append(f"{i3}{translate_stmt(n_def, '_n')}")
    for s in ph.phase1:
        lines.append(f"{i3}{translate_stmt_hvx(s)}")
    lines.append(
        f"{i3}{vacc} = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf({vacc}, {red_input}));"
    )
    lines.append(f"{i2}}}")
    lines.append(
        f"{i2}for (int _b = 64; _b >= 4; _b >>= 1) {vacc} = "
        f"Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf({vacc}, Q6_V_vror_VR({vacc}, _b)));"
    )
    lines.append(f"{i2}{acc} += ((const float*)&{vacc})[0];")
    lines.append(f"{i2}for (; _n < {n_size_var}; _n++) {{")
    lines.append(f"{i3}{translate_stmt(n_def, '_n')}")
    for s in ph.phase1:
        lines.append(f"{i3}{translate_stmt(s, '_n')}")
    lines.append(f"{i3}{accumulate}")
    lines.append(f"{i2}}}")
    # finalize (per-row scalars), then splat the ones the map phase needs
    lines.append(f"{i2}{finalize_red}")
    for s in ph.finalize:
        lines.append(f"{i2}{translate_stmt(s)}")
    for var, spl in splat_map.items():
        lines.append(
            f"{i2}HVX_Vector {spl} = Q6_V_vsplat_R(*(const int*)(&{var}));"
        )
    # phase-2: HVX map, then scalar tail
    lines.append(f"{i2}int _n2 = 0;")
    lines.append(
        f"{i2}for (; _n2 + {lanes_per_vec} <= {n_size_var}; _n2 += {lanes_per_vec}) {{"
    )
    lines.append(f"{i3}{translate_stmt(n_def, '_n2')}")
    for s in [*reload_p1, *ph.phase2, *ph.store]:
        lines.append(f"{i3}{translate_stmt_hvx(s, splat_map)}")
    lines.append(f"{i2}}}")
    lines.append(f"{i2}for (; _n2 < {n_size_var}; _n2++) {{")
    lines.append(f"{i3}{translate_stmt(n_def, '_n2')}")
    for s in [*reload_p1, *ph.phase2, *ph.store]:
        lines.append(f"{i3}{translate_stmt(s, '_n2')}")
    lines.append(f"{i2}}}")
    lines.append(f"{indent}}}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _emit_kernel_c_2d(
    name: str,
    params: list[tuple[str, str]],
    stmts: list[ast.stmt],
    block_sizes: dict[str, int],
    indent: str = "    ",
) -> str:
    """2D elementwise slow path: outer loop over the tile (M) rows, inner over N.

    Shares the reduction kernel's loop-index conventions on purpose (``_m`` is
    the row lane, ``_n`` the column) so there is one nesting vocabulary, not two.
    A statement is placed in the inner N loop iff it spans the N axis (a load, a
    tail mask, or arithmetic tainted by them); everything else (loop-invariant
    scalars and the M row index) is outer setup. ``indices_0`` set once per row
    stays in scope for the inner loads.
    """
    axes = infer_axes(stmts)
    index_defs = [
        s
        for s in stmts
        if isinstance(s, ast.Assign) and _contains_tl(s.value, "arange")
    ]
    _m_def, m_size_var = _find_index_def(index_defs, "_BLOCK_SIZE")
    _n_def, n_size_var = _find_index_def(index_defs, "_RDIM_SIZE")
    if m_size_var not in block_sizes:
        raise exc.BackendUnsupported(
            "qualcomm", f"C walker: unknown block size {m_size_var}"
        )
    outer: list[ast.stmt] = []
    inner: list[ast.stmt] = []
    for s in stmts:
        if _is_store_stmt(s):
            inner.append(s)
            continue
        spans_n = "N" in axes.get(s.targets[0].id, frozenset())
        (inner if spans_n else outer).append(s)
    param_str = ", ".join(f"{ct} {pn}" for ct, pn in params)
    param_str = f"{param_str}, const int* pid" if param_str else "const int* pid"
    i2, i3 = indent * 2, indent * 3
    lines = ["#include <cmath>"]
    lines.append(f'extern "C" void {name}({param_str}) {{')
    lines.append(f"{indent}const int {m_size_var} = {block_sizes[m_size_var]};")
    lines.append(f"{indent}for (int _m = 0; _m < {m_size_var}; _m++) {{")
    for s in outer:
        lines.append(f"{i2}{translate_stmt(s, '_m')}")
    lines.append(f"{i2}for (int _n = 0; _n < {n_size_var}; _n++) {{")
    for s in inner:
        lines.append(f"{i3}{translate_stmt(s, '_n')}")
    lines.append(f"{i2}}}")
    lines.append(f"{indent}}}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def emit_kernel_c(
    name: str,
    params: list[tuple[str, str]],
    stmts: list[ast.stmt],
    block_sizes: dict[str, int],
    lane_var: str = "_lane",
) -> str:
    """Assemble a full compilable C++ kernel function (serial slow path).

    ``params`` are ``(c_type, name)`` for the tensor args; a trailing
    ``const int* pid`` carries the grid coordinate the launcher fills in.
    ``extern "C"`` keeps the symbol unmangled for host dlopen/ctypes. A body that
    spans the N axis (2D elementwise) is emitted as nested row/col loops.
    """
    if len(block_sizes) != 1:
        raise exc.BackendUnsupported(
            "qualcomm", f"C walker: expected exactly one block size, got {block_sizes}"
        )
    if any("N" in a for a in infer_axes(stmts).values()):
        return _emit_kernel_c_2d(name, params, stmts, block_sizes)
    block_var, block_val = next(iter(block_sizes.items()))
    param_str = ", ".join(f"{ctype} {pname}" for ctype, pname in params)
    param_str = f"{param_str}, const int* pid" if param_str else "const int* pid"
    body = translate_body(stmts, lane_var, block_var)
    return (
        "#include <cmath>\n"  # libm transcendentals (expf/sqrtf) for the golden
        f'extern "C" void {name}({param_str}) {{\n'
        f"    const int {block_var} = {block_val};\n"
        f"{body}\n"
        f"}}\n"
    )


# Dual-lowering paths. The fake-fast-path emits the slow-path code so the verify
# pipeline is checked at bitwise-zero residual before real HVX (with its own
# per-instruction error) is swapped in.
PATH_SLOW = "slow"
PATH_FAST_FAKE = "fast_fake"
PATH_FAST = "fast"


def _warn_if_naive_sigmoid(stmts: list[ast.stmt]) -> None:
    """Diagnose (do NOT rewrite) a hand-written 1/(1+exp(-x)) that bypassed the
    graph-layer sigmoid interception.

    When a user writes the naive decomposition directly (rather than a sigmoid
    op), the graph has no sigmoid to intercept, so the walker faithfully lowers
    it -- and on this target that yields ~1e-4 (the qf32 mismatch add of
    1+exp(-x) for x<0), a low-precision kernel the budget accounts for but the
    user did not intend. This is recognition only: an Inductor decomposition
    change just costs a missed warning, never correctness.
    """
    defs = {
        s.targets[0].id: s.value
        for s in stmts
        if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name)
    }
    def _is_neg(node: ast.expr) -> bool:
        # a negation, inline (-x) or via a var whose def is a negation (v = -x)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return True
        d = defs.get(node.id) if isinstance(node, ast.Name) else None
        return isinstance(d, ast.UnaryOp) and isinstance(d.op, ast.USub)

    exp_neg = {
        v
        for v, e in defs.items()
        if isinstance(e, ast.Call)
        and isinstance(e.func, ast.Name)
        and e.func.id == "exp"
        and e.args
        and _is_neg(e.args[0])
    }
    if not exp_neg:
        return
    for e in defs.values():
        if not (isinstance(e, ast.BinOp) and isinstance(e.op, ast.Div)):
            continue
        denom = e.right
        ddef = defs.get(denom.id) if isinstance(denom, ast.Name) else denom
        if isinstance(ddef, ast.BinOp) and isinstance(ddef.op, ast.Add):
            names = {n.id for n in ast.walk(ddef) if isinstance(n, ast.Name)}
            if names & exp_neg:
                warnings.warn(
                    "qualcomm: detected a hand-written 1/(1+exp(-x)) sigmoid. On "
                    "this target the naive form is ~1e-4 (qf32 mismatch add); use "
                    "torch.sigmoid so the walker emits the stable ~2.6e-6 "
                    "microkernel.",
                    stacklevel=2,
                )
                return


def _region_call_of(stmts: list[ast.stmt]) -> ast.Call | None:
    """Return the whole-region matmul call if the body is exactly one, else None.

    The region rewrite collapses the K-loop matmul to a single
    ``_qualcomm_matmul_region_call(out, act, weight, M, N, K)`` statement; the
    walker translates that whole call to the slow C region (segment 1) or the
    microkernel (later).
    """
    from .matmul_region_lower import REGION_CALL

    region_calls = [
        s.value
        for s in stmts
        if isinstance(s, ast.Expr)
        and isinstance(s.value, ast.Call)
        and isinstance(s.value.func, ast.Name)
        and s.value.func.id == REGION_CALL
    ]
    if len(region_calls) != 1:
        return None
    # The region owns the whole computation; any other statements are grid
    # setup (num_blocks assignments) the region does not need. Guard that
    # nothing else is a real computation (only Assign/Pass/Expr-docstring).
    for s in stmts:
        if isinstance(s, ast.Expr) and s.value is region_calls[0]:
            continue
        if isinstance(s, (ast.Assign, ast.Pass)):
            continue
        return None  # an unexpected statement -- not a clean region body
    return region_calls[0]


def _emit_matmul_region_c(
    name: str, params: list[tuple[str, str]], call: ast.Call, path: str
) -> str:
    """Emit the whole-region C: a body chosen by ``path``, plus the kernel call.

    The region's body is parametrized (criterion-2): the slow scalar body serves
    both the golden (PATH_SLOW) and the fake-fast pipeline check (PATH_FAST_FAKE)
    -- fake IS body=slow routed through the fast selection, so it is bit-for-bit
    the slow emit, which is exactly the criterion-2 regression. The microkernel
    body (PATH_FAST) is criterion-3. The dispatch layer itself must not perturb
    the slow body -- that transparency is the whole criterion-2 milestone.
    """
    from .matmul_graph_transform import HEXKL_Q8X4X2_V1
    from .matmul_region_codegen import emit_microkernel_matmul_region_c
    from .matmul_region_codegen import emit_slow_matmul_region_c
    from .matmul_target import TARGET_Q4_PARTIAL_I32
    from .matmul_target import TARGET_Q8_PARTIAL_I32
    from .matmul_target import matmul_target

    args = call.args
    m, n, k = (int(ast.literal_eval(a)) for a in args[3:6])
    out_name = call.args[0].id
    act_name = call.args[1].id
    weight_name = call.args[2].id

    # Internal stage-1 target: the SAME recognized region lowers to the int8
    # integer partial [M,D,N] out-gate instead of the merged [M,N] result. The
    # user-visible matmul semantics are unchanged; this is selected only under an
    # explicit compilation scope. The compute body is the shared generator, named
    # after the region so the manifest's generated_symbol traces back here.
    if matmul_target() == TARGET_Q8_PARTIAL_I32:
        return _emit_q8_partial_region_c(name, m, n, k, path)
    # The int4 sibling: the SAME recognized region lowers to the int32 [M,D,N]
    # nibble-partial out-gate. Selected only under an explicit compilation scope;
    # the merged [M,N] semantics are unchanged.
    if matmul_target() == TARGET_Q4_PARTIAL_I32:
        return _emit_q4_partial_region_c(name, m, n, k, path)

    region_fn = f"_hexkl_region_{name}"
    sig = ", ".join(f"{t} {nm}" for t, nm in params)
    if path in (PATH_SLOW, PATH_FAST_FAKE):
        # slow body: eats the LOGICAL weight, no pack (segment-1/2 chain).
        body_def = emit_slow_matmul_region_c(region_fn, m, n, k)
        call_stmt = f"    {region_fn}({act_name}, {weight_name}, {out_name});\n"
    else:  # PATH_FAST -- the microkernel body (criterion-3), q8x4x2 packed weight
        body_def = emit_microkernel_matmul_region_c(region_fn, m, n, k)
        # weight is the launcher's host-side pack of the logical weight (fast
        # body's private prelude); the v1 tag guards a mismatched packing.
        call_stmt = (
            f"    {region_fn}({act_name}, {weight_name}, {out_name}, "
            f"{HEXKL_Q8X4X2_V1});\n"
        )
    kernel = f'extern "C" void {name}({sig}) {{\n{call_stmt}}}\n'
    return body_def + "\n" + kernel


# K-block of the int8 integer partial (256 * 127**2 < 2**31 keeps it in int32).
_Q8_PARTIAL_K_BLOCK = 256
_Q8_PARTIAL_N_TILE = 64


def _emit_q8_partial_region_c(name: str, m: int, n: int, k: int, path: str) -> str:
    """Emit the int8 integer-partial compute kernel for a recognized region.

    Driven by the region's own (m, n, k) metadata: the shape is validated here
    (fail-loud, no tail path) and the compute body comes from the shared
    generator so it cannot drift from the mode-10 golden. The device-JIT layer
    wraps this with the hpk_check-validating adapter; this returns the compute
    kernel ONLY -- no [M,N] merge, no scale, no float, no adapter.
    """
    from .q8_partial_emit import partial_hvx_compute_c
    from .q8_partial_emit import partial_slow_compute_c

    if k % _Q8_PARTIAL_K_BLOCK != 0:
        raise exc.BackendUnsupported(
            "qualcomm",
            f"q8_partial region K={k} not a multiple of {_Q8_PARTIAL_K_BLOCK}")
    if n % _Q8_PARTIAL_N_TILE != 0:
        raise exc.BackendUnsupported(
            "qualcomm",
            f"q8_partial region N={n} not a multiple of {_Q8_PARTIAL_N_TILE}")
    symbol = f"_hexkl_q8_partial_{name.lstrip('_')}"
    if path == PATH_SLOW:
        return partial_slow_compute_c(symbol)
    if path == PATH_FAST:
        return partial_hvx_compute_c(symbol)
    raise exc.BackendUnsupported(
        "qualcomm",
        f"q8_partial target: path {path!r} is not wired (slow and fast are; "
        f"fast_fake is not a q8_partial target)")


# K-block / N-tile of the int4 nibble partial -- same geometry as int8 (K-block
# 256, N-tile 64); the packed body is half the bytes (2 nibbles/byte).
_Q4_PARTIAL_K_BLOCK = 256
_Q4_PARTIAL_N_TILE = 64


def _emit_q4_partial_region_c(name: str, m: int, n: int, k: int, path: str) -> str:
    """Emit the int4 nibble-partial compute kernel for a recognized region.

    The int4 sibling of ``_emit_q8_partial_region_c``: driven by the region's own
    (m, n, k) metadata, shape validated fail-loud, and the compute body comes from
    the shared generator so it cannot drift from the mode-11 golden. Returns the
    compute kernel ONLY -- no [M,N] merge, no scale, no float, no adapter; the
    nibble decode and ``-8*actsum`` midpoint fold stay inside the body and are
    never exposed at the int32 [M,D,N] gate. The device-JIT layer wraps this with
    the hpk_check-validating adapter.
    """
    from .q4_partial_emit import partial_hvx_compute_c
    from .q4_partial_emit import partial_slow_compute_c

    if k % _Q4_PARTIAL_K_BLOCK != 0:
        raise exc.BackendUnsupported(
            "qualcomm",
            f"q4_partial region K={k} not a multiple of {_Q4_PARTIAL_K_BLOCK}")
    if n % _Q4_PARTIAL_N_TILE != 0:
        raise exc.BackendUnsupported(
            "qualcomm",
            f"q4_partial region N={n} not a multiple of {_Q4_PARTIAL_N_TILE}")
    symbol = f"_hexkl_q4_partial_{name.lstrip('_')}"
    if path == PATH_SLOW:
        return partial_slow_compute_c(symbol)
    if path == PATH_FAST:
        return partial_hvx_compute_c(symbol)
    raise exc.BackendUnsupported(
        "qualcomm",
        f"q4_partial target: path {path!r} is not wired (slow and fast are; "
        f"fast_fake is not a q4_partial target)")


def emit_for_path(
    path: str,
    name: str,
    params: list[tuple[str, str]],
    stmts: list[ast.stmt],
    block_sizes: dict[str, int],
) -> str:
    """Emit a kernel for the given lowering path (slow / fake-fast / fast)."""
    if path not in (PATH_SLOW, PATH_FAST_FAKE, PATH_FAST):
        raise exc.BackendUnsupported("qualcomm", f"unknown lowering path {path!r}")
    # Internal q8 scalar fp32 epilogue target: a recognized reduction region
    # lowers to the dedicated whole-region epilogue emitter, NOT the generic
    # RMSNorm reduction path. Recognition is strict and fails loud on any
    # mismatch (no approximate match); nothing else routes here.
    from .matmul_target import TARGET_Q8_SCALAR_EPILOGUE_F32
    from .matmul_target import matmul_target
    if matmul_target() == TARGET_Q8_SCALAR_EPILOGUE_F32:
        from .q8_epilogue_emit import emit_q8_scalar_epilogue_c
        from .q8_epilogue_emit import recognize_scalar_epilogue
        recognize_scalar_epilogue(params, stmts)
        return emit_q8_scalar_epilogue_c(f"_hexkl_q8_epilogue_{name.lstrip('_')}")
    region_call = _region_call_of(stmts)
    if region_call is not None:
        return _emit_matmul_region_c(name, params, region_call, path)
    _warn_if_naive_sigmoid(stmts)
    reduction = has_reduction(stmts)
    n_red = sum(
        1
        for s in stmts
        if isinstance(s, ast.Assign)
        and any(_contains_tl(s.value, r) for r in _REDUCTIONS)
    )
    if n_red >= 2:  # a reduction SEQUENCE (softmax-shaped)
        if path in (PATH_SLOW, PATH_FAST_FAKE):
            return emit_multi_reduction_c(name, params, stmts, block_sizes)
        return emit_multi_reduction_c_hvx(name, params, stmts, block_sizes)
    is_2d = not reduction and any(
        "N" in a for a in infer_axes(stmts).values()
    )
    if is_2d:
        # 2D elementwise: the HVX skeleton (row loop x N-vector loop + tail) is
        # NOT the slow nesting, so the fake-fast path uses that skeleton with a
        # scalar block body -- verifying the split/index/tail before real HVX.
        if path == PATH_SLOW:
            return emit_kernel_c(name, params, stmts, block_sizes)
        return _emit_kernel_c_hvx_2d(
            name, params, stmts, block_sizes, fake=(path == PATH_FAST_FAKE)
        )
    if path in (PATH_SLOW, PATH_FAST_FAKE):
        emit = emit_reduction_kernel_c if reduction else emit_kernel_c
    else:
        emit = emit_reduction_kernel_c_hvx if reduction else emit_kernel_c_hvx
    return emit(name, params, stmts, block_sizes)
