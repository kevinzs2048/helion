A-Q4.1b.0 -- int4 PATH_FAST COMPILER-ARTIFACT AUDIT (freeze, no manifests)
=========================================================================
Worker-A. Baseline `808a0dcc`. This hands off the FAST compiler REALITY only --
build identity + structural disassembly from a real fresh build. NO FAST
manifests, NO schema, NO board, NO numerics acceptance. B independently measures
and freezes `gapb.q4_partial_fast_artifact.v1` from its own fresh-build/objdump
(it does not trust this JSON). Slow source, the six v2 manifests, and the slow
build id are NOT modified.

REPRODUCIBILITY
---------------
Fresh SDK-6.5.0.0 build from the real
`@helion.kernel matmul_u8_i4 -> matmul-region -> q4_partial_i32 -> PATH_FAST`
lowering (`capture_partial_source(..., path="fast")`). The FAST-defining compiler
source lives at `0296e7b2` (`q4_partial_emit.py`, `q4_partial_device.py`,
`device_jit.build_q4_partial`) with `c_ast_walker._emit_q4_partial_region_c` in its
ancestor `8b6b06d5`, so the FAST artifact reproduces from compiler commit
`0296e7b2`. Nothing was swapped in.

IDENTITY (frozen)
-----------------
```
FAST build_id   30266ae9cefbd1bf18c365e120736d09
slow build_id   d2e31b54a5176705df3e07bc3043a144   (FAST != slow, proven)
q8 slow / fast  72575b67... / 8c440af7...          (distinct)
epilogue        1bad9fa3...                          (distinct)
target symbol   _hexkl_q4_partial_helion_matmul_u8_i4   (region-lowered)
source_origin   helion_codegen
SDK / toolchain 6.5.0.0 / QuIC LLVM Hexagon Clang 19.0.07   (v73, 128B HVX)
silicon_numerics = not_tested
```
Six distinct content hashes (generated_source / kernel / adapter / spec / ir /
artifact) in `test/qualcomm_aq41b_fast_audit/fast_audit.json`; the raw entry
disassembly is frozen in `.../fast_disasm.txt`.

STRUCTURAL HARD GATES (measured fresh, NOT transcribed)
-------------------------------------------------------
```
vrmpy = 12   vand = 6   vlsr = 6   vsub = 2   vmem = 8
qf32 = sfadd = sfmpy = fma = call = 0
scalar_kdot = 0            slow_or_mode11_call = 0
```
* `vrmpy > 0` -- the integer u8xu4 dot is vectorised; no scalar K-dot fallback.
* `vand > 0` and `vlsr > 0` -- the nibble is unpacked IN-REGISTER (low = `vand`
  mask, high = `vlsr` shift); no int8 weight image is materialised.
* `vsub > 0` -- the `-8*actsum` midpoint correction is IN the kernel.
* no float / qf32 / FMA / libcall; no call to the slow, mode-11, or any
  hand-written compute symbol.
The counts are recomputed from a fresh build by the test; the frozen numbers are
evidence, not the source of truth. B must re-derive them independently -- if B's
independent counts differ, STOP and report both, do not relax.

PUBLIC API (real signature -- do not change to unify docs)
----------------------------------------------------------
```python
run_q4_partial(act, full_blob, N, *, runner=None, lowering_path="slow")
```
The keyword is `lowering_path` (NOT `path`; earlier prose said `path=` -- the code
is authoritative). B calls FAST as:
```python
partial_i32_MDN, evidence = run_q4_partial(act_u8_MK, full_q4_blob, N,
                                           lowering_path="fast")
```
`act` uint8 `[M,K]`; `full_q4_blob` the COMPLETE Q4 HPK1 blob (layout id 2); same
mode 256 / RPC 1 / out int32 `[M,D,N]` `[m][d][n]` as slow. Evidence carries the
executed path=`fast`, the FAST build_id, and `correction_applied=True` +
`correction_owner=partial_kernel` + `blob_sumw_consumed=False` (the fold is proven
by this disassembly, not the label).

DELIVERY
--------
effective FAST audit tip = this commit; compiler commit `0296e7b2`; FAST build_id
`30266ae9cefbd1bf18c365e120736d09`; API `run_q4_partial(..., lowering_path="fast")`;
raw disassembly + structured counts under `test/qualcomm_aq41b_fast_audit/`. Stop
here: no FAST manifests (await B's frozen `gapb.q4_partial_fast_artifact.v1`), no
schema, no board.
