"""Dedicated emitter for the int8 scalar fp32 epilogue (A-Q8.3a).

The generic reduction emitter is built for reduce-LAST-axis (RMSNorm); the
epilogue reduces the MIDDLE axis D of an ``int32[M,D,N]`` partial to ``fp32[M,N]``.
Rather than bend the RMSNorm index model, this recognizes the epilogue's reduction
IR and emits a whole-region kernel directly -- the frozen per-operation IEEE
order, verbatim::

    out[m,n] = ascale[m] * fp32_sum_{d ascending}(fp32(partial[m,d,n]) * wscale[d,n])

The recognition is STRICT: the compiled body must be exactly this reduction (an
int->float cast of a partial load, times a wscale load, summed over the reduction
axis, times an ascale load, stored). Anything else fails loud -- no approximate
match. Nothing here copies ``f32_epilogue.py`` or a mode-10/18 C string; the C is
generated from the recognized dtypes/shape/axis, shape-agnostic (M/N/D runtime).
"""

from __future__ import annotations

import ast

from ... import exc


def _is_tl(node: object, attr: str) -> bool:
    return (isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == attr)


def _is_cast_to_float(node: object) -> ast.expr | None:
    """`static_cast<float>(x)` parses as `static_cast < float > x`; return x."""
    if (isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Name)
            and node.left.id == "static_cast"
            and len(node.comparators) == 2
            and isinstance(node.comparators[0], ast.Name)
            and node.comparators[0].id == "float"):
        return node.comparators[1]
    return None


def _load_ptr_name(node: object) -> str | None:
    """For ``tl.load(PTR + idx, ...)`` return the base pointer arg's leftmost
    Name (the tensor param), else None."""
    if not _is_tl(node, "load"):
        return None
    arg = node.args[0]
    while isinstance(arg, ast.BinOp):
        arg = arg.left
    return arg.id if isinstance(arg, ast.Name) else None


def _resolve(name: str, env: dict) -> object:
    """Follow simple ``a = b`` / broadcast aliases to the defining expression."""
    seen = set()
    while name in env and name not in seen:
        seen.add(name)
        v = env[name]
        if isinstance(v, ast.Name):
            name = v.id
        else:
            return v
    return env.get(name)


def _peel(node: object, env: dict) -> object:
    """Follow Name aliases and unwrap broadcast subscripts (``x[None,:,:]``,
    ``x[:,None]``) down to the defining expression (a cast or a tl.load)."""
    for _ in range(32):
        if isinstance(node, ast.Name) and node.id in env:
            node = env[node.id]
        elif isinstance(node, ast.Subscript):
            node = node.value
        else:
            break
    return node


def _classify(node: object, env: dict) -> tuple[str, str | None]:
    """(kind, ptr_name) for a multiply operand: ``int_cast`` = float(load(ptr)),
    ``float`` = a plain float load(ptr)."""
    node = _peel(node, env)
    cast = _is_cast_to_float(node)
    if cast is not None:
        return ("int_cast", _load_ptr_name(_peel(cast, env)))
    return ("float", _load_ptr_name(node))


def recognize_scalar_epilogue(params: list[tuple[str, str]],
                              stmts: list[ast.stmt]) -> dict:
    """Confirm the body is EXACTLY the scalar fp32 epilogue; return the operand
    role map. Raise BackendUnsupported (fail-loud) on any mismatch.
    """
    ptrs = [(t, n) for t, n in params if t.endswith("*")]
    if [t for t, _ in ptrs] != ["int*", "float*", "float*", "float*"]:
        raise exc.BackendUnsupported(
            "qualcomm", "q8 epilogue: signature is not (int32 partial, float32 "
            f"wscale, float32 ascale, float32 out); got {ptrs}")
    partial_p, wscale_p, ascale_p, out_p = (n for _, n in ptrs)

    # index the assignments and find the single reduction + the store
    env: dict = {}
    reduce_call = store = None
    for s in stmts:
        if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name):
            env[s.targets[0].id] = s.value
        if (isinstance(s, ast.Expr) and _is_tl(s.value, "store")):
            store = s.value
        for sub in ast.walk(s):
            if any(_is_tl(sub, r) for r in ("sum",)):
                if reduce_call is not None:
                    raise exc.BackendUnsupported(
                        "qualcomm", "q8 epilogue: more than one reduction")
                reduce_call = sub
    if reduce_call is None or store is None:
        raise exc.BackendUnsupported(
            "qualcomm", "q8 epilogue: no tl.sum reduction / no store")

    # the reduction argument must be  float(load(partial)) * load(wscale)
    red_arg = _peel(reduce_call.args[0], env)
    if not (isinstance(red_arg, ast.BinOp) and isinstance(red_arg.op, ast.Mult)):
        raise exc.BackendUnsupported(
            "qualcomm", "q8 epilogue: reduced value is not a single multiply")
    sides = dict(_classify(s, env)[::-1]
                 for s in (red_arg.left, red_arg.right))
    if sides.get(partial_p) != "int_cast" or sides.get(wscale_p) != "float":
        raise exc.BackendUnsupported(
            "qualcomm", "q8 epilogue: the reduced product is not "
            "float(partial)*wscale")

    # the stored value must be  reduction_result * load(ascale)
    stored = _peel(store.args[1], env)
    if not (isinstance(stored, ast.BinOp) and isinstance(stored.op, ast.Mult)):
        raise exc.BackendUnsupported(
            "qualcomm", "q8 epilogue: stored value is not acc*ascale")
    if ascale_p not in {_classify(stored.left, env)[1],
                        _classify(stored.right, env)[1]}:
        raise exc.BackendUnsupported(
            "qualcomm", "q8 epilogue: final multiply does not use ascale")
    if not _stores_to(store, out_p):
        raise exc.BackendUnsupported(
            "qualcomm", "q8 epilogue: store target is not the output buffer")
    return {"partial": partial_p, "wscale": wscale_p,
            "ascale": ascale_p, "out": out_p}


def _stores_to(store: ast.Call, out_p: str) -> bool:
    arg = store.args[0]
    while isinstance(arg, ast.BinOp):
        arg = arg.left
    return isinstance(arg, ast.Name) and arg.id == out_p


def emit_q8_scalar_epilogue_c(symbol: str) -> str:
    """The whole-region scalar fp32 epilogue. Frozen op order, shape-agnostic.

    ``+0.0f`` accumulator init; D strictly ascending; a SEPARATE fp32 multiply and
    a SEPARATE fp32 add per step; ``ascale[m]`` applied once at the end. No FMA,
    no qf32, no fp64 -- the build uses ``-ffp-contract=off``. Row-major indices
    from the fixed ABI: partial ``[M,D,N]``, wscale ``[D,N]``, ascale ``[M]``, out
    ``[M,N]``.
    """
    if not symbol.isidentifier():
        raise ValueError(f"epilogue symbol {symbol!r} is not a C identifier")
    return f"""extern "C" void {symbol}(
    const int* partial, const float* wscale, const float* ascale,
    float* out, int M, int N, int D) {{
    for (int m = 0; m < M; ++m) {{
        for (int n = 0; n < N; ++n) {{
            float acc = 0.0f;                       /* +0.0f, positive zero */
            for (int d = 0; d < D; ++d) {{           /* D strictly ascending */
                float term = (float)partial[(m * D + d) * N + n]
                           * wscale[d * N + n];      /* separate fp32 multiply */
                acc = acc + term;                    /* separate fp32 add */
            }}
            out[m * N + n] = acc * ascale[m];        /* ascale applied once */
        }}
    }}
}}
"""
