A-Q8.1 STEP 1 -- FREEZE OF THE EXISTING int8 matmul EMITTER CONTRACT
====================================================================
Worker-A (compiler emitter track), base e362ddab.
Read-only audit; nothing changed. Answers the work order's step-1 questions from
the real code, then names the one decision that must be ruled before the emitter
is wired.

There are TWO independent int8 matmul code paths in the tree today, and they do
NOT meet. The freeze below reports each, because "the current emitter" is
ambiguous until they are told apart.

============================================================================
PATH 1 -- the WALKER matmul-region path (reachable from @helion.kernel)
============================================================================
Trigger:   a real @helion.kernel K-loop matmul, recognized by
           `matmul_region_transform.rewrite_matmul_regions`, rewritten to a
           `_qualcomm_matmul_region` marker -> `codegen_slow_region_call` emits
           `_qualcomm_matmul_region_call(out, act, weight, M, N, K)` into the
           generated kernel -> the walker's `_emit_matmul_region_c` emits the C.
Files:     matmul_region_transform.py, matmul_region_lower.py,
           matmul_region_codegen.py, c_ast_walker.py `_emit_matmul_region_c`.

| question | answer |
|---|---|
| output shape | **[M, N]** |
| cross-D merged? | **YES** -- one accumulator over the whole K, `out[mm*N+nn]` |
| weight input | PATH_SLOW: **raw LOGICAL int8 [K,N]** (`weight[kk*N+nn]`). PATH_FAST: **bare packed q8x4x2 body** (packed by a host-side launcher prelude), guarded by a `layout_tag` arg |
| HPK1 blob? | **NO** -- no `hpk_check`, no blob header; slow eats logical, fast eats a raw packed pointer |
| grid rank / tile | whole-region single call, no tiling; grid rank 1 |
| signature | `extern "C" void NAME(out*, act*, weight*)` (+`int layout_tag` for FAST) |
| reads HELION_Q8X4X2_KBLOCK_V1? | FAST references `HEXKL_Q8X4X2_V1` (matmul_graph_transform tag) as a runtime guard, but NOT the pack_format HPK1 `KBLOCK` layout/validator |
| slow vs fast math | same logical [M,N] math; pack is FAST's private prelude |
| reaches the device? | **NO** -- only host g++ (`_HexagonKernel.__call__`). device_jit does not carry it |

Verdict per the work order: this raw path is **cross-D merged [M,N]**, so it must
NOT be called `partial`. A new compiler-emitted partial contract is required.

============================================================================
PATH 2 -- q8_partial.py (the EXACT target contract, but not on the bridge)
============================================================================
Files:     q8_partial.py, pack_format.py (HPK1 blob + validator + statuses).

`q8_partial.py` ALREADY encodes the work order's partial contract verbatim:

```
partial[m,d,n] = SUM(k = d*256 .. d*256+255) act_u8[m,k] * weight_i8[k,n]
out: int32 [M, D=K/256, N], memory order [m][d][n], n fastest
no zero-point, no scale/sumw consumption, no fp32 -- bit-exact everywhere
```

| item | q8_partial.py |
|---|---|
| output shape / order | **[M, D, N]**, `out[(m*D+d)*N + n]` -- partial, NOT merged |
| kernels | `q8_partial_slow` (scalar, closed-form addressed into the PACKED body), `q8_partial_fast_fake` (vrmpy loop nest, scalar body), `q8_partial_hvx` (real `Q6_Vw_vrmpyacc_VwVubVb`, 2 accumulators) |
| weight input | **full HPK1 blob** in1 -> `hpk_check(in1, len, K, N, HPK_LAYOUT_HELION_Q8X4X2_KBLOCK_V1, &mp)` -> `mp.packed_off` -> packed body pointer |
| adapter | `adapter_c(kernel_fn)`: validate mode, M, `in2Len==0`, `hpk_check`, `in0Len==M*K`, `out0Len==M*D*N*4`, extract packed body, CALL the kernel. **No dot/vrmpy in the adapter** -- already the work order's rule |
| statuses | pack_format 230-234: IN2_NOT_EMPTY, ACT_LEN (M*K), OUT_LEN (M*D*N*4), BAD_M, PARTIAL_RANGE |
| golden | `reference_partial` = int64 einsum `mdk,dkn->mdn`, range-checked, narrowed to int32 |
| mode / adapter ABI | **mode 10**, entry `helion_kernel_entry(mode,M,N,K,eps,in0,in0Len,...)` -- the QUANTIZED adapter ABI |
| reaches the device? | via the quantized dispatch, **NOT** the compiler device-JIT bridge (mode 256, device_jit) |
| kernel source form | the three kernels are **fixed C string literals** (parametrize M/K/N at runtime), not walker-emitted per-shape |

So the partial contract, the HPK1 blob validation, the exact ABI lengths, and a
bit-exact golden ALL already exist and are what Worker-B's ruler is aligned to.
What is missing is: (1) the compute kernel being emitted through the WALKER from
a real @helion.kernel, and (2) it crossing the compiler device-JIT bridge (mode
256), whose LaunchSpec/adapter today only knows the 2xfp32 add.

============================================================================
THE BRIDGE, FROZEN (device_jit.py)
============================================================================
`launch_spec_from_source` hard-requires "exactly two inputs and one output", all
`float` (`_DTYPE_OF_C = {"float": ...}`); `run(c_source, x, y, path)` takes two
float32 tensors; `adapter_cpp` marshals only `float*`. Nothing else crosses. This
is the single thing that must generalize for the partial to reach silicon, and
its target ABI is already fixed by pack_format:

```
in0  = activation uint8  [M,K], exact M*K bytes
in1  = HELION_Q8X4X2_KBLOCK_V1 full HPK1 blob
in2  = empty (len 0)
out0 = int32 partial [M,D,N], exact M*D*N*4 bytes
M,N,K scalars; D = K/256; mode = 256
```

============================================================================
THE ONE DECISION TO RULE BEFORE WIRING THE EMITTER
============================================================================
A standard matmul is mathematically **[M,N]** (cross-D merged) -- that is what
the walker region path emits, correctly. The **partial [M,D,N]** keeps the
K-blocks unsummed; no standard torch op returns it. So "a real @helion.kernel
triggers matmul-region PATH_SLOW producing int32 partial [M,D,N]" needs a defined
trigger. Two shapes, and they lead to different emitter wiring:

(a) **Compiler emits the partial as stage-1 of an accepted u8xi8 matmul region.**
    The @helion.kernel is a normal quantized matmul; the region transform already
    recognizes it, but in Q8_PARTIAL mode the emitted DEVICE kernel is the
    [M,D,N] partial, with the D-merge + weight-scale left to the later epilogue
    milestone. Cost: the region's OUTPUT buffer must become [M,D,N] (bigger,
    D-dimensional), so the accepted region's out-tensor shape/allocation changes,
    which touches matmul_region_transform's acceptance/operand extraction.

(b) **A dedicated partial-shaped @helion.kernel** that explicitly allocates
    out[M,D,N] and writes per-K-block int32 partials (a K-blocked loop with no
    D-sum). The walker translates it directly to the partial C. Cost: it is not a
    "plain matmul"; it is a new kernel shape the region recognizer must accept.

Recommended: **(a)**, because it matches the milestone ladder ("partial is stage
1; the fp32 epilogue that does the D-merge+scale is a separate later milestone"),
keeps the front-end a natural quantized matmul, and reuses the region
recognizer. Under (a), the concrete build for A-Q8.1a is:

1. factor q8_partial.py's slow body into a PARAMETRIZED walker emitter (single
   source of the partial C, so mode-10 and the bridge cannot drift), reachable
   through `emit_for_path` on the region marker;
2. generalize device_jit: a structured `BufferSpec` (uint8 act / HPK1 blob /
   empty / int32 [M,D,N] out / M,N,K), fail-loud on anything else; an adapter
   that reuses pack_format's `hpk_check` (validate + extract packed body +
   marshal + pid launch, no compute); build key over source+LaunchSpec+adapter+
   layout+path+arch+deps;
3. fixed shapes S0(M1K256N64) S1(M1K512N128) S2(M4K512N128), exact-shape spec;
4. the handoff manifest (schema gapb.q8_partial_artifact.v1).

Under (a) I do NOT modify Worker-B's ground-truth or board assets, and the
compute kernel stays walker-emitted (no hand-written substitute crosses the
bridge). The fork only affects HOW the front-end triggers it; the bridge and the
partial ABI are identical either way, so bridge work can start immediately.
