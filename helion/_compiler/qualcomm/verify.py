"""Dual-lowering verification harness (tech-lead directive).

Runs a kernel through two lowering paths and compares. The fake-fast-path
(``fast_fake``) emits the same scalar code as the slow path, so verifying it
against the slow path yields **bitwise-zero** residual -- this validates the
verify pipeline itself (path selection + two-path execution) before real HVX
introduces its own per-instruction error, so a later nonzero residual is
attributable to an instruction, never to a pipeline bug.

This is the *verify* mode; production runs a single path and does not execute
the reference path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .c_ast_walker import PATH_FAST_FAKE
from .c_ast_walker import PATH_SLOW
from .hexagon_jit import _HexagonKernel

if TYPE_CHECKING:
    import torch

    from ...runtime.kernel import Kernel


def verify_paths(
    kernel: Kernel,
    args: tuple[object, ...],
    path_a: str = PATH_SLOW,
    path_b: str = PATH_FAST_FAKE,
) -> float:
    """Run ``kernel`` through two host-compilable lowering paths; return the max
    absolute output difference. ``fast_fake`` vs ``slow`` must be exactly 0.0.
    """
    from torch._inductor.codecache import PyCodeCache

    code = kernel.bind(args).to_code()
    module = PyCodeCache.load(code)
    device_fn = next(
        o for o in vars(module).values() if isinstance(o, _HexagonKernel)
    )
    host_fn = getattr(module, kernel.fn.__name__)

    def run(path: str) -> torch.Tensor:
        device_fn.path = path
        device_fn._cfn = None  # force recompile for this path
        return host_fn(*args)

    out_a = run(path_a)
    out_b = run(path_b)
    return float((out_a - out_b).abs().max())
