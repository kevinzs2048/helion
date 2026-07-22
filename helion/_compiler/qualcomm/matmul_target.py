"""The internal compilation target for a recognized Qualcomm matmul region.

A user's ``@helion.kernel`` matmul has ONE user-visible meaning: the merged
``[M, N]`` result. That never changes. But the compiler may be asked, INTERNALLY,
to emit a different stage-1 product from the SAME recognized region -- the int8
integer partial ``[M, D, N]`` (D = K/256), which keeps the K-blocks unsummed so a
later float epilogue can apply the per-(K-block, column) weight scale correctly.

This module is how that internal request is made. It is NOT a user API and does
NOT alter the matmul's ``[M, N]`` semantics: it selects which device artifact the
region LOWERS to, for a compilation done explicitly under the scope. Like the
execution and path scopes in ``hexagon_jit``, it is a ``ContextVar`` -- per
thread, per async task, restored on every exit -- never a module-level mutable
global, so one compilation's target can never leak into another's.

Targets:

* ``merged_mn``       -- the default, the ordinary merged [M,N] matmul region;
* ``q8_partial_i32``  -- the int8 integer partial [M,D,N] stage-1 out-gate. No
                         D-merge, no scale, no zero-point, no float. Bit-exact.
* ``q4_partial_i32``  -- the int4 sibling: the SAME int32 [M,D,N] out-gate, one
                         extra internal term (the nibble midpoint fold), from a
                         nibble-packed weight. Same output shape/order; the
                         nibble decode and ``-8*actsum`` correction stay inside
                         the compute kernel and are never exposed at the gate.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
from typing import TYPE_CHECKING

from ... import exc

if TYPE_CHECKING:
    from collections.abc import Iterator

TARGET_MERGED_MN = "merged_mn"
TARGET_Q8_PARTIAL_I32 = "q8_partial_i32"
# The int4 nibble partial: the int8-partial sibling, same int32 [M,D,N] out-gate
# from a nibble-packed weight. Selected only under an explicit compilation scope;
# it does not change the matmul's user-visible merged [M,N] meaning.
TARGET_Q4_PARTIAL_I32 = "q4_partial_i32"
# The int8 scalar fp32 epilogue: a recognized reduction region lowers to the
# dedicated whole-region epilogue emitter (A-Q8.3a) instead of the generic
# RMSNorm reduction path. It does not change any default reduction behaviour.
TARGET_Q8_SCALAR_EPILOGUE_F32 = "q8_scalar_epilogue_f32"
VALID_TARGETS = (TARGET_MERGED_MN, TARGET_Q8_PARTIAL_I32, TARGET_Q4_PARTIAL_I32,
                 TARGET_Q8_SCALAR_EPILOGUE_F32)

_TARGET: ContextVar[str] = ContextVar(
    "helion_qualcomm_matmul_target", default=TARGET_MERGED_MN)


def matmul_target() -> str:
    """The matmul region target selected for THIS context (default merged_mn)."""
    return _TARGET.get()


@contextlib.contextmanager
def matmul_target_scope(target: str) -> Iterator[None]:
    """Select the internal matmul-region target for the duration of the block.

    Restores the previous target on every exit including exceptions, and nests.
    Selecting ``q8_partial_i32`` does not change what a matmul MEANS to the user;
    it changes which stage-1 artifact the recognized region lowers to under this
    scope.
    """
    if target not in VALID_TARGETS:
        raise exc.BackendUnsupported(
            "qualcomm",
            f"matmul target must be one of {VALID_TARGETS}, got {target!r}")
    token = _TARGET.set(target)
    try:
        yield
    finally:
        _TARGET.reset(token)
