D-A0 -- COMPILER-BACKED GPT-2 PROJECTION VERTICAL SLICE (Worker-A)
=================================================================
Phase D branch from the Gap B compiler handoff `4b7b5161`. One real GPT-2
projection routed through the ACCEPTED Gap B compiler-generated Q8/Q4 two-RPC
chain, with an EXPLICIT backend selector. No board (Worker-B owns QCS8550); no
expansion to the full model; lm_head NOT silently CPU-executed.

1. SUPPORT MATRIX (GPT2_SUPPORT_MATRIX.md)
   c_attn / c_proj / c_fc / mlp.c_proj SUPPORTED (K%256, N%64); lm_head UNSUPPORTED
   (N=50257 tail 17), declared fail-loud -- never called compiler if unsupported.

2. EXPLICIT BACKEND SELECTION (phase_d_projection.py)
   ``run_projection(..., backend="handwritten"|"helion_codegen")``. Default is
   ``handwritten`` -- the UNCHANGED accepted path, supplied verbatim by the caller
   as ``handwritten_fn`` (this module never reimplements or alters it, and
   torch_op.quantized_linear is untouched: 29/29 bridge tests green). No env var,
   no monkeypatch, no global mutable state. Unknown backend / unsupported shape
   fail loud; NEVER downgraded to handwritten or host.

3. COMPILER PATH = the frozen Gap B staged chain, per projection:
   (1) run_q8_partial / run_q4_partial (lowering_path="fast") -> int32 [M,D,N];
   (2) the SAME first-RPC partial bytes -> run_q8_scalar_epilogue -> fp32 [M,N];
   (3) bias add on the PyTorch host, AFTER the fp32 epilogue.
   Exactly two RPCs. No mode 16/17/18, no host recompute/golden-substitution of the
   partial, no layout change before the epilogue, bias/GELU never in a kernel.
   wscale is read from the weight blob's own scale section; sumw consumed by neither
   stage.

4. WEIGHT / CACHE: reuses the accepted HPK1 packing + the generic build ids (Q8
   fast 30266ae9 shared across shapes; epilogue 1bad9fa3); Q8<->Q4 changes layout
   (1<->2) not logical weight identity; B2.3 bounded session pool; warm reuse.

5. EVIDENCE (published to the projection call): module name, layout, M/N/K/D,
   backend=helion_codegen, source_origin=helion_codegen, partial path + build id,
   epilogue build id, both symbols, rpc_total=2, intermediate partial SHA256 +
   continuity, input/blob/body/wscale/ascale/output/pre_bias hashes, bias_executed
   _on=host + bias_after_epilogue, sumw_consumed=False, resident hit / session pool
   / canary, handwritten_mode_16_17_18_used=False, host_fallback=False.

6. D-A0 HOST ACCEPTANCE (board-free via HostRefRunner, which loads no SDK/ADB/
   registry and computes the EXACT device references): real layer-0 mlp.c_fc,
   Q8/Q4 x M=1/M=28 --
   * first-RPC partial == independent int32 reference;
   * pre-bias == independent scalar fp32 epilogue reference (bit-exact);
   * post-bias == pre-bias + bias (host);
   * exactly two device ops (partial + epilogue); bias on host after epilogue;
   * no handwritten / host fallback / mode 16/17/18.
   Tests: test/test_qualcomm_phase_d_projection.py (16). Worker-B runs the
   authoritative QCS8550 bit-exact + provenance judgement.

DELIVERY: phase_d_projection.py (backend + staged chain + evidence + HostRefRunner),
GPT2_SUPPORT_MATRIX.md, this handoff, 16 host+structural tests. Stop here -- no full
model, no lm_head tail. Next (after B's four-case board green): expand to 48
projections, then three-prompt x 16-token greedy generation; lm_head adjudicated
separately.
