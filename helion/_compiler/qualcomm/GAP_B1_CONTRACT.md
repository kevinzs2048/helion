GAP-B1.0 -- WHAT THE HELION COMPILER ACTUALLY EMITS
====================================================
branch qualcomm-compiler-device-bridge, base 7905f448
audit  test/test_qualcomm_gap_b1_contract.py (20 tests, host only,
       named test_* so the repository's suite actually collects it)
scope  PATH_SLOW, fp32 elementwise add, one kernel. No adapter was written, no
       cross-compiler was called, no board was touched.

Everything below was CAPTURED from the real compilation chain by spying on the
JIT. Nothing here is an expected signature written first and satisfied later.

THE CARRIER
-----------
```python
@helion.kernel(backend="qualcomm", configs=[helion.Config(block_sizes=[32])])
def gap_b1_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + y[tile]
    return out
```
Defined at module top level in a real file: Helion reads the kernel with
`inspect.getsource`, so a kernel defined in a heredoc, an `exec` or a lambda
cannot be compiled at all. That is what killed the first attempt at this audit.
Three guards now make it impossible to reintroduce quietly.

THE EMITTED FUNCTION (n = 129, tail case, verbatim)
----------------------------------------------------
```c++
#include <cmath>
extern "C" void _helion_gap_b1_add(float* x, float* y, float* out, const int* pid) {
    const int _BLOCK_SIZE_0 = 32;
    for (int _lane = 0; _lane < _BLOCK_SIZE_0; _lane++) {
        auto pid_0 = pid[0];
        auto offset_0 = (pid_0 * _BLOCK_SIZE_0);
        auto indices_0 = (offset_0 + _lane);
        auto mask_0 = (indices_0 < 129);
        auto load = (mask_0 ? (*((x + (indices_0 * 1)))) : 0);
        auto load_1 = (mask_0 ? (*((y + (indices_0 * 1)))) : 0);
        auto v_0 = (load + load_1);
        if (mask_0) { (*((out + (indices_0 * 1)))) = v_0; }
    }
}
```

1. FROZEN FUNCTION CONTRACT
---------------------------
| item | value |
|---|---|
| function name | `_helion_gap_b1_add` -- `_helion_` + the Python kernel name |
| linkage | `extern "C"` |
| **source language** | **C++**, not C: `auto` and `#include <cmath>`. `extern "C"` is linkage only and does not make it C |
| parameter order | `x`, `y`, `out`, `pid` -- inputs first, output third, program id last |
| pointer types | `float*` for all three tensors; **no `const`** on the inputs |
| dtype | fp32 throughout |
| rank / shape | rank 1; the shape is NOT a parameter |
| stride | none passed; the emitted index arithmetic is `indices_0 * 1`, i.e. **contiguous is assumed, not checked** |
| numel at run time | **NO.** Compile-time specialised into the mask constant |
| M / N / K | absent from the signature entirely |
| output allocation | **caller-allocated**; the launcher does `torch.empty_like(x)` and passes the pointer. Not a return value, not an internal temporary |
| workspace / hidden context | none |
| extra scalars | none |
| tail handling | inside the kernel, by `mask_0`, per lane |
| work per call | **ONE TILE of `_BLOCK_SIZE_0` lanes** -- not the whole array |

2. SPECIALISATION -- MEASURED, NOT ASSUMED
-------------------------------------------
The work order warned against presuming "changing M does not recompile". It
does recompile, and the detail matters:

| n | generated source SHA256 (first 32) | mask |
|---|---|---|
| 31 | `bd2a0dd30c3982a586da2c87b0bc9e7a` | `indices_0 < 31` |
| 32 | `f9ca2cfda44f3d2dcbe5c5c231843924` | elided |
| 33 | `1c1f184d5ac4ca21d1e11a12d585b2d3` | `indices_0 < 33` |
| 127 | `114ab15e93bca7edb9451c7bca2d1695` | `indices_0 < 127` |
| 128 | `f9ca2cfda44f3d2dcbe5c5c231843924` | elided |
| 129 | `d06e160ab6e3c1a185154b6e8e0c2164` | `indices_0 < 129` |

* a **tail** size bakes its own numel into the C, so every tail size is its own
  translation unit;
* an **exact multiple** of the block elides the mask, so **32 and 128 emit
  byte-identical source** and differ only by the grid.

Consequence for B1: the build cache key must be the **generated source hash**,
not the kernel identity and not the shape. Keying on the kernel would serve one
size's code to another; keying on the shape would rebuild 128 when 32 already
produced the same object.

3. THE GRID -- WHO LOOPS
-------------------------
The generated launcher computes the grid with the numel baked in:

```python
_launcher(_helion_gap_b1_add, ((129 + _BLOCK_SIZE_0 - 1) // _BLOCK_SIZE_0,), x, y, out)
```

and `helion.runtime.default_hexagon_launcher` runs it:

```python
num_programs = grid[0] if grid else 1
for pid in range(num_programs):
    pid_arg = (ctypes.c_int * 1)(pid)
    ...
```

So the host currently performs `ceil(numel / block)` calls, one per tile, each
passing a one-element `pid` array. **Whatever drives the device must run the
same loop.** That is launch bookkeeping derived from `(numel, block)`; it is not
the add and it is not kernel-specific. It is called out here because it is the
one piece of the caller's job that is not pure marshalling, and B1.1 should not
discover it late.

4. HOST TOOLCHAIN (current, for contrast)
------------------------------------------
```
g++ -O2 -std=c++17 -shared -fPIC <kernel>.cpp -o <kernel>.so
```
loaded with `ctypes.CDLL`, argtypes `[c_void_p, c_void_p, c_void_p, POINTER(c_int)]`.
This is the x86 host path and it is what B1 must NOT silently fall back to.

5. ABI v2 MAPPING DRAFT
------------------------
| ABI field | Helion parameter | byte contract | checked by |
|---|---|---|---|
| `in0` | `x` (`float*`) | `numel * 4`, fp32, contiguous | generated adapter |
| `in1` | `y` (`float*`) | `numel * 4`, fp32, contiguous | generated adapter |
| `in2` | -- | **length MUST be 0** (the kernel has no third input) | generated adapter |
| `out0` | `out` (`float*`) | `numel * 4`, fp32, caller-allocated | generated adapter |
| `M` | -- | `numel`, runtime; drives the length checks AND the grid | generated adapter |
| `N`, `K` | -- | unused by this kernel; pin to a declared constant and reject anything else | generated adapter |
| `mode` | -- | a NEW mode id for compiler-generated kernels; never 16/17/18 | fixed skel wrapper |
| `pid` | `pid` (`const int*`) | **not an ABI buffer** -- synthesised per grid step | generated adapter |

Split of responsibilities:

* the **fixed skel wrapper** already checks the ABI version and dispatches on
  mode, and needs no change for B1;
* the **generated adapter** must check byte lengths against `M`, reject a
  non-empty `in2`, reject a short `out0`, cast the four octet buffers to
  `float*`, run the grid loop, and return a distinguishable kernel status.

Metadata the adapter generator needs, all available at compile time: the
generated function name, the parameter order with which are inputs and which is
the output, the element dtype and size, the block size, and which parameter is
the program id.

**Can the adapter be pure marshalling, with no add?** Yes. The arithmetic lives
entirely inside `_helion_gap_b1_add`; the adapter only validates, casts and
calls it once per tile. The audit asserts its own draft mapping contains no
arithmetic, so this claim is checked rather than promised.

6. FINDING: n = 1 DOES NOT COMPILE
-----------------------------------
```
helion.exc.BackendUnsupported: Backend 'qualcomm' does not support:
C walker: expected exactly one block size, got {}
```
At `n = 1` Helion specialises the tile away completely -- the launcher becomes
`tl.load(x + 0, None)` with grid `(1,)` and no `_BLOCK_SIZE_*` global -- and the
qualcomm walker requires exactly one block size, so it refuses.

This is a pre-existing limitation of the emitter, not something B1 introduced,
and it is **not** fixed here: the work order for B1.0 is an audit. The size is
kept in the audit's list with its refusal pinned by a test, so if a later change
makes it compile, the test fails and this document has to be updated.

The other six sizes (31, 32, 33, 127, 128, 129) compile and are bit-identical to
torch on the host path.

7. CALL CHAIN TODAY, AND THE FIRST SEAM
----------------------------------------
```
@helion.kernel(backend="qualcomm")
  -> BoundKernel.bind -> kernel_compiler.parse   (needs inspect.getsource)
  -> Helion codegen -> generated launcher .py with @hexagon_jit
  -> _HexagonKernel.__call__
       -> c_ast_walker.emit_for_path(PATH_SLOW)  <-- the generated C++ appears here
       -> g++ -shared  (x86)                     <-- THE SEAM
       -> ctypes.CDLL
  -> default_hexagon_launcher: grid loop, one call per pid
```

The first adapter seam is immediately after `emit_for_path`: the generated C++
exists, is complete, and has a stable signature. B1.1 would branch there on an
explicit `execution="device"` -- generating an adapter, calling
`cross_compile_skel` and invoking through a resident session -- while the
default keeps going to `g++`.

8. WHAT THIS DOCUMENT DOES NOT SAY
-----------------------------------
Nothing has been cross-compiled and nothing has run on a DSP. This is a contract
audit of the host path. The claim "a Helion-generated kernel ran on Hexagon" is
not made anywhere in B1.0 and would be false if made.
