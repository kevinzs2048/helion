"""QualcommOverrides — Inductor op overrides for the Hexagon backend.

Target-*neutral* by design: one generated intermediate feeds two targets (the
host x86 slow-path golden build and the Hexagon device build), so the op layer
must not bake in either target's function names. Arithmetic comes from the
generic Inductor ``OpOverrides`` (``a + b``, ``a * b`` — valid Python that the C
walker parses); target-specific math (host ``sqrtf`` vs an HVX rsqrt intrinsic)
is chosen by the walker's dual lowering, not here. This mirrors the tech-lead
principle "one model, two lowering qualities" at the op level.
"""

from __future__ import annotations

from torch._inductor.codegen.common import OpOverrides


class QualcommOverrides(OpOverrides):
    @staticmethod
    def where(a: object, b: object, c: object) -> str:
        # Python ternary so it parses as Python AST; the walker lowers it to a
        # C++ ternary (fast path) or a mask/select-consistent form.
        return f"({b} if {a} else {c})"

    # Math functions stay target-neutral: emitted as plain calls the walker
    # lowers per target (host sqrtf / an HVX rsqrt intrinsic), not baked here.
    @staticmethod
    def sqrt(x: object) -> str:
        return f"sqrt({x})"

    @staticmethod
    def rsqrt(x: object) -> str:
        return f"rsqrt({x})"

    @staticmethod
    def exp(x: object) -> str:
        # The base OpOverrides leaves exp unimplemented; the Hexagon backend
        # needs it (sigmoid decomposes to 1/(1+exp(-x))). Neutral call: the
        # walker lowers it to host libm expf (golden) or an HVX Cody-Waite
        # polynomial (fast path).
        return f"exp({x})"

    @staticmethod
    def tanh(x: object) -> str:
        # Like sigmoid: intercept as a first-class op. The base OpsHandler leaves
        # tanh unimplemented; the walker lowers it to libm tanhf (slow golden) or
        # the identity tanh(x) = 2*sigmoid(2x) - 1 reusing the stable sigmoid
        # microkernel (fast), which stays numerically well-behaved on qf32.
        return f"tanh({x})"

    @staticmethod
    def sigmoid(x: object) -> str:
        # Intercept sigmoid as a first-class op BEFORE the base class decomposes
        # it to 1/(1+exp(-x)). That naive decomposition is infeasible on this
        # target's qf32 arithmetic (the 1+exp(-a) add magnitude-mismatches for
        # a<0), so the fast path must use a numerically-stable sign-select form.
        # Keeping sigmoid a single op lets the walker attach that dual lowering
        # (slow: naive libm golden; fast: HVX stable microkernel), instead of
        # faithfully translating the naive statements and reproducing the error.
        return f"sigmoid({x})"
