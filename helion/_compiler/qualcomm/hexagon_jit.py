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
import contextlib
import ctypes
import inspect
import subprocess
import tempfile
import textwrap
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from ... import exc
from .c_ast_walker import PATH_FAST
from .c_ast_walker import PATH_FAST_FAKE
from .c_ast_walker import PATH_SLOW
from .c_ast_walker import emit_for_path

# Paths that may run on the device. PATH_FAST joined in B2.2b, after its v73
# instruction sequence was audited (B2.2a) and judged equivalent to the
# M4.4-validated fp32 add, so it runs under the fixed fp32_v73_qf32 envelope. A
# tail size still refuses at codegen (the 1-D HVX emitter will not emit a masked
# vector access); that refusal is raised before this gate, so it stays loud
# rather than degrading to slow.
DEVICE_PATHS = (PATH_SLOW, PATH_FAST_FAKE, PATH_FAST)

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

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


# Execution selection for the JIT, as a ContextVar rather than a module global.
#
# A global would be a process-wide switch: one thread choosing the device would
# silently reroute another thread's host call, and an exception mid-run would
# leave the process in whichever mode it happened to die in. Neither failure
# announces itself -- the second run just quietly measures the wrong thing.
#
# A ContextVar is per-thread and per-async-task, restores on scope exit however
# the scope ends, and nests. The default is "host" in every context that has not
# said otherwise, and it is never read from the environment.
VALID_EXECUTIONS = ("host", "device")

_EXECUTION: ContextVar[str] = ContextVar(
    "helion_hexagon_jit_execution", default="host")


def execution() -> str:
    """The execution selected for THIS context. "host" unless scoped."""
    return _EXECUTION.get()


@contextlib.contextmanager
def execution_scope(execution: str) -> Iterator[None]:
    """Select "host" or "device" for the duration of the block.

    Restores the previous value on every exit path, including exceptions, and
    nests: an inner scope does not clobber the outer one's choice.
    """
    if execution not in VALID_EXECUTIONS:
        raise exc.BackendUnsupported(
            "qualcomm",
            f"execution must be one of {VALID_EXECUTIONS}, got {execution!r}")
    token = _EXECUTION.set(execution)
    try:
        yield
    finally:
        _EXECUTION.reset(token)


# Lowering-path selection, the formal call-level API (Gap-B2.2a).
#
# There are two ways a path is chosen, in precedence order:
#
#   1. an active ``path_scope(...)`` -- a ContextVar override, per-thread and
#      per-async-task, restored on every exit including exceptions, and nesting;
#   2. the kernel instance's own ``.path`` attribute (default ``slow``), which
#      the accepted quantized machinery (verify.py, the mode 16/17/18 boards)
#      sets directly and which stays supported.
#
# The scope is the answer to two hazards the instance attribute cannot address
# on the compiler-JIT path: a ``_HexagonKernel`` is SHARED across every call of
# its shape, so mutating ``.path`` on it would let one context's choice leak into
# another's, and it would silently re-label an already-built slow instance as
# fast. The scope leaves the instance untouched -- selection is read per call,
# the build key carries the path, so a cached slow artifact is never in-place
# reinterpreted as fast. There is deliberately NO module-level mutable path.
VALID_PATHS = (PATH_SLOW, PATH_FAST_FAKE, PATH_FAST)

_PATH_OVERRIDE: ContextVar[str | None] = ContextVar(
    "helion_hexagon_jit_path", default=None)


def path_override() -> str | None:
    """The path forced by an active scope, or None when none is active."""
    return _PATH_OVERRIDE.get()


@contextlib.contextmanager
def path_scope(path: str) -> Iterator[None]:
    """Force the lowering path for the duration of the block.

    Takes precedence over every kernel's instance ``.path`` while active, and
    restores the previous selection on every exit path including exceptions.
    Nests, and is per-thread / per-async-task, so a device+fast context and a
    host+slow context running concurrently do not cross-contaminate.
    """
    if path not in VALID_PATHS:
        raise exc.BackendUnsupported(
            "qualcomm", f"path must be one of {VALID_PATHS}, got {path!r}")
    token = _PATH_OVERRIDE.set(path)
    try:
        yield
    finally:
        _PATH_OVERRIDE.reset(token)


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
        self._cfn_path: str | None = None
        self.last_device_evidence: dict | None = None

    @property
    def effective_path(self) -> str:
        """The path THIS call runs: an active scope wins, else instance ``.path``.

        Read fresh at every use so a ``path_scope`` selection is honoured without
        mutating the shared instance -- the property is the whole reason a cached
        slow instance is never re-labelled fast under a concurrent context.
        """
        return path_override() or self.path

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
        return emit_for_path(self.effective_path, self.name, params,
                             fn_def.body, block_sizes)

    def launch_on_device(self, grid0: int, *args: object) -> None:
        """Cross-compile and run on the DSP. Never falls back to the host."""
        from .device_jit import device_jit_runner

        requested = self.effective_path      # read ONCE, for this call
        if requested not in DEVICE_PATHS:
            raise exc.BackendUnsupported(
                "qualcomm", f"device execution supports {DEVICE_PATHS}, "
                f"got {requested!r}")
        tensors = [a for a in args if isinstance(a, torch.Tensor)]
        if len(tensors) != 3:
            raise exc.BackendUnsupported(
                "qualcomm",
                f"device execution expects two inputs and one output, "
                f"got {len(tensors)} tensors")
        chosen = execution()          # read ONCE, for this call
        self.c_source = self.generate_source(*args)
        x, y, out = tensors
        result, evidence = device_jit_runner().run(self.c_source, x, y,
                                                   requested)
        # the evidence reports the configuration THIS call ran under, not
        # whatever the context happens to hold by the time somebody reads it.
        # requested is what selection asked for; the runner's ``path`` is what
        # the artifact was compiled and executed as -- a B2.2b judge checks the
        # two agree, so ``requested`` is recorded rather than assumed equal.
        evidence["execution"] = chosen
        evidence["requested_path"] = requested
        evidence["host_grid"] = grid0
        self.last_device_evidence = evidence
        out.copy_(result)

    def __call__(self, *args: object) -> Callable[..., None]:
        """Compile (once per path) and return the ctypes callable.

        The compiled callable is cached per effective path: a ``path_scope`` or
        an instance ``.path`` change since the last build recompiles rather than
        returning the previous path's object. (verify.py forces this the old way
        by nulling ``_cfn``; that still works.)
        """
        path = self.effective_path
        if self._cfn is not None and self._cfn_path == path:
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
            path, self.name, params, fn_def.body, block_sizes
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
        self._cfn_path = path
        return cfn
