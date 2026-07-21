"""@hexagon_jit — decorator that JIT-compiles a Helion-generated Python
function to a Qualcomm Hexagon C kernel.

Helion's codegen produces a per-tile *vector* Python function decorated with
``@hexagon_jit`` (design "乙"): tile indices are whole vectors
(``offset + tl.arange(0, BLOCK)``) and loads/stores are whole-tile
(``tl.load``/``tl.store``). On first call the decorator parses the source,
translates the AST to C++ via the walker, compiles it, and returns a callable.

The C walker lowers each vector op two ways (tech-lead directive): an HVX
intrinsic *fast path*, and a block-serial *slow path* that is numerically
equivalent and doubles as the golden reference. The slow path is built first;
its host (x86) build is the fast-loop CI carrier for M0 -- the generated C++
compiles and runs on the dev host with g++, before any cross-compile/on-board
step.
"""

from __future__ import annotations

import ast
import ctypes
import inspect
import subprocess
import tempfile
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from ... import exc
from .c_ast_walker import PATH_SLOW
from .c_ast_walker import emit_for_path

if TYPE_CHECKING:
    from collections.abc import Callable

# torch dtype -> host (x86, g++) C type for the slow-path golden build.
_DTYPE_TO_HOST_C: dict[torch.dtype, str] = {
    torch.float32: "float",
    torch.int32: "int",
    torch.int8: "signed char",
    torch.uint8: "unsigned char",
}


def _host_param(arg: object) -> tuple[str, object]:
    """Map a call argument to its (C parameter type, ctypes argtype).

    Tensors pass as raw pointers; Python float/int scalars pass by value (the
    reduction-axis size and eps arrive this way).
    """
    if isinstance(arg, torch.Tensor):
        if arg.dtype not in _DTYPE_TO_HOST_C:
            raise exc.BackendUnsupported(
                "qualcomm", f"host build dtype: {arg.dtype}"
            )
        return f"{_DTYPE_TO_HOST_C[arg.dtype]}*", ctypes.c_void_p
    if isinstance(arg, bool):
        raise exc.BackendUnsupported("qualcomm", "host build arg type: bool")
    if isinstance(arg, float):
        return "float", ctypes.c_float
    if isinstance(arg, int):
        return "int", ctypes.c_int
    raise exc.BackendUnsupported("qualcomm", f"host build arg type: {type(arg)}")


# Process-level execution selection for the JIT. "host" is the default and the
# behaviour every existing caller gets; "device" is opt-in and never inferred.
# It is a module global rather than an environment variable on purpose: a board
# path that switches itself on because of a stray variable in a shell is exactly
# the kind of thing that makes a measurement unattributable.
_EXECUTION = "host"


def set_execution(execution: str) -> None:
    """Choose "host" (default, g++/ctypes) or "device" (Hexagon, one RPC)."""
    global _EXECUTION
    if execution not in ("host", "device"):
        raise exc.BackendUnsupported(
            "qualcomm", f"execution must be host|device, got {execution!r}")
    _EXECUTION = execution


def execution() -> str:
    return _EXECUTION


def hexagon_jit(fn: Callable[..., object]) -> _HexagonKernel:
    """Decorator that JIT-compiles a Python function to a Hexagon C kernel."""
    return _HexagonKernel(fn)


class _HexagonKernel:
    """Wrapped Hexagon kernel that translates Python AST to C++ on first call
    and compiles it (host g++ slow-path build for M0)."""

    def __init__(self, fn: Callable[..., object]) -> None:
        self._fn = fn
        self.name = fn.__name__
        self.path = PATH_SLOW
        self.c_source: str | None = None
        self._lib: ctypes.CDLL | None = None
        self._cfn: Callable[..., None] | None = None
        self.last_device_evidence: dict | None = None

    # -- device execution ---------------------------------------------------
    @property
    def handles_grid_on_device(self) -> bool:
        """True when this call must be launched as ONE device RPC."""
        return execution() == "device"

    def generate_source(self, *args: object) -> str:
        """Emit the C++ for these arguments WITHOUT compiling anything.

        Shared by both executions so the device runs the same text the host
        would have run -- the point of the whole exercise.
        """
        source = textwrap.dedent(inspect.getsource(self._fn))
        fn_def = next(
            n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef)
        )
        param_names = [a.arg for a in fn_def.args.args]
        params: list[tuple[str, str]] = []
        for name, arg in zip(param_names, args, strict=True):
            c_type, _argtype = _host_param(arg)
            params.append((c_type, name))
        block_sizes = {
            k: v
            for k, v in self._fn.__globals__.items()
            if k.startswith("_BLOCK_SIZE_")
        }
        return emit_for_path(self.path, self.name, params, fn_def.body,
                             block_sizes)

    def launch_on_device(self, grid0: int, *args: object) -> None:
        """Cross-compile and run on the DSP. Never falls back to the host."""
        from .device_jit import device_jit_runner

        if self.path != PATH_SLOW:
            raise exc.BackendUnsupported(
                "qualcomm", f"device execution supports {PATH_SLOW!r} only, "
                f"got {self.path!r}")
        tensors = [a for a in args if isinstance(a, torch.Tensor)]
        if len(tensors) != 3:
            raise exc.BackendUnsupported(
                "qualcomm",
                f"device execution expects two inputs and one output, "
                f"got {len(tensors)} tensors")
        self.c_source = self.generate_source(*args)
        x, y, out = tensors
        result, evidence = device_jit_runner().run(self.c_source, x, y)
        evidence["host_grid"] = grid0
        self.last_device_evidence = evidence
        out.copy_(result)

    def __call__(self, *args: object) -> Callable[..., None]:
        """Compile (once) and return the ctypes callable for the launcher."""
        if self._cfn is not None:
            return self._cfn

        source = textwrap.dedent(inspect.getsource(self._fn))
        fn_def = next(
            n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef)
        )
        param_names = [a.arg for a in fn_def.args.args]
        params: list[tuple[str, str]] = []
        argtypes: list[object] = []
        for name, arg in zip(param_names, args, strict=True):
            c_type, argtype = _host_param(arg)
            params.append((c_type, name))
            argtypes.append(argtype)
        block_sizes = {
            k: v
            for k, v in self._fn.__globals__.items()
            if k.startswith("_BLOCK_SIZE_")
        }
        self.c_source = emit_for_path(
            self.path, self.name, params, fn_def.body, block_sizes
        )

        tmp = Path(tempfile.mkdtemp(prefix="helion_hexagon_"))
        cpp = tmp / f"{self.name}.cpp"
        so = tmp / f"{self.name}.so"
        cpp.write_text(self.c_source)
        subprocess.run(
            ["g++", "-O2", "-std=c++17", "-shared", "-fPIC", str(cpp), "-o", str(so)],
            check=True,
            capture_output=True,
        )
        self._lib = ctypes.CDLL(str(so))
        cfn = getattr(self._lib, self.name)
        cfn.argtypes = [*argtypes, ctypes.POINTER(ctypes.c_int)]
        cfn.restype = None
        self._cfn = cfn
        return cfn
