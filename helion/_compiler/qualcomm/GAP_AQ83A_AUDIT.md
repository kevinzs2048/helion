A-Q8.3a STEP 1 -- SCALAR fp32 EPILOGUE CONTRACT AUDIT (STOP-AND-REPORT)
=======================================================================
Worker-A (compiler emitter track). No code committed beyond this report; the
probe changes were reverted so the tree is clean. No board, no numerics status.

Frozen target (read from f32_epilogue.reference_fp32_ops, NOT copied):
```
acc[m,n] = 0                                        # fp32
for d ASCENDING:                                    # order is the contract
    term = fp32(partial[m,d,n]) * wscale[d,n]        # a separate fp32 multiply
    acc  = acc + term                                # a separate fp32 add
out[m,n] = acc * ascale[m]                           # final fp32 multiply
```

1. THE REDUCTION LOWERING IS REAL, AND ITS NUMERICS ARE CORRECT
---------------------------------------------------------------
A real `@helion.kernel` epilogue -- output `[M,N]` fp32, body
`(partial.to(f32) * wscale).sum(dim=1)` reducing D, then `* ascale` -- routes
through the actual Helion reduction lowering to the walker's
`emit_reduction_kernel_c` (NOT a hand-written kernel, NOT f32_epilogue.py, NOT
mode-10/18). The generated device body, when it is emitted, is exactly the frozen
contract:

```
float _acc_0 = 0.0f;
for (int _n = 0; _n < _RDIM_SIZE_2; _n++) {   // _RDIM_SIZE_2 == D
    auto v_0 = static_cast<float>(load);       // fp32(partial[m,d,n])
    auto v_1 = wscale[d,n];
    auto v_2 = (v_0 * v_1);                     // separate fp32 multiply
    _acc_0 += v_2;                              // separate fp32 add, D ASCENDING
}
auto v_3 = (_acc_0 * ascale[m]);               // final fp32 multiply
```

So D-ascending, sequential, separate multiply and add -- the numeric contract is
satisfiable by the existing reduction path. `-ffp-contract=off` is already the
build flag; the host g++/`-O2` build carries no FMA and the DSP build uses it too.

2. BUT THE EMITTER CANNOT COMPILE THE EPILOGUE GEOMETRY (the blocker)
---------------------------------------------------------------------
`emit_reduction_kernel_c` is built for the RMSNorm shape -- **tile M, reduce the
LAST axis N, output [M,N]**. The epilogue reduces a **MIDDLE axis D** of a 3-D
`[M,D,N]` input to a 2-D `[M,N]` output, and neither tiling of it compiles:

* **2-D tile `[M,N]` + reduce D** (`block_sizes=[1,64]`): the emitter finds one
  `_BLOCK_SIZE` index (the N block) and loops it as if it were M, then DROPS the
  real M index -- the generated C references an undeclared `indices_0`, and g++
  fails: `'indices_0' was not declared in this scope`. (A second, smaller gap
  surfaces first: the 2-D tile grid decomposes the flat pid with
  `pid % num_blocks` / `pid // num_blocks`, and the walker has no `%`/`//` -- an
  easy, non-numeric add, but not sufficient on its own.)

* **M-only tile** (`block_sizes=[1]`, `partial[tm,:,:]`): now BOTH D and N are
  full-tensor aranges, so the lowering emits TWO reduction dims
  (`_RDIM_SIZE_1`, `_RDIM_SIZE_2`) and no `_BLOCK_SIZE` tile at all --
  `_find_index_def(_BLOCK_SIZE)` raises `no index def for _BLOCK_SIZE`.

The reduction emitter's index model assumes exactly one `_BLOCK_SIZE` tile axis
(M) plus one `_RDIM_SIZE` reduction axis (the last one), with the OTHER output
axis materialised by a phase-2 map. The epilogue's shape -- reduce the middle
axis, keep BOTH M and N as output spatial axes -- does not fit that model.

3. WHY THIS IS A STOP-AND-REPORT
---------------------------------
The numeric contract is sound (Section 1), so this is not the "cannot guarantee
D-ascending / independent fp32" trigger. It is a STRUCTURAL emitter gap:
`emit_reduction_kernel_c` needs a real extension (or a sibling emitter) for the
reduce-middle-axis -> 2-D-output geometry, and that touches the reduction path
several accepted kernels (RMSNorm-shaped) already depend on. That is a design
decision worth ruling before the surgery, hence this report rather than a
unilateral rewrite. Two shapes the fix must produce, both index-only (no numeric
change):

  (a) emit the M index (a grid-pid dim of block-size 1) ALONGSIDE the N block
      loop and the D reduction -- the minimal fix for the 2-D-tile form; or
  (b) a dedicated `emit_q8_epilogue_c` that takes [M,D,N]->[M,N] directly:
      `for m: for n: { acc=0; for d ascending: acc += fp32(partial)*wscale; }
       out = acc*ascale` -- the frozen contract verbatim, no dependence on the
      RMSNorm index model.

Recommendation: **(b)** -- a dedicated epilogue emitter, driven by the recognized
reduction region, keeps the RMSNorm reduction path untouched (no regression risk)
and expresses the frozen contract directly. It is still "produced by a real
`@helion.kernel` reduction lowering" (the region is recognized from the real
kernel; the emitter is selected by that recognition, exactly as the q8_partial
slow/fast emitters are selected under the internal target). The `%`/`//` grid
support is added as a prerequisite either way.

Also required for the ruling (not yet audited, flagged): the scale validation
contract. `f32_epilogue.py`/the frozen assets define float32 + contiguous + exact
shape + finite + `-0.0` fail-loud; whether `+0.0` is legal must be taken from the
existing assets, not chosen -- I will freeze that from the code, not invent it,
once the emitter approach is ruled.

4. WHAT IS NOT DONE
--------------------
No epilogue emitter, no device ABI/spec, no host bit-exact suite, no v73
cross-compile, no manifests -- all of that follows the ruling on (a) vs (b). The
audit establishes: the reduction lowering is real and numerically correct, and
the single blocker is the middle-axis-reduction index geometry, which needs a
structural (non-numeric) emitter extension.
