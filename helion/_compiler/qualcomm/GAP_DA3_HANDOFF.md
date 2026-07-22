D-A3 -- 48-PROJECTION GPT-2 COMPILER BACKEND (Worker-A)
======================================================
Q8/Q4 four-case projection slice closed (D-B2 `30a43b1a`). D-A3 delivers the
model-level backend that routes the 48 supported transformer projections through
the accepted Phase-D chain, plus the artifact-identity table and per-projection
evidence contract. Board-free (HostRefRunner forward + call counts); no final
board manifest (awaits B's model schema); no board; kernels/build ids unchanged.

1. THE 48 PROJECTIONS -- explicit model-level backend (phase_d_model.py):
   12 layers x {attn.c_attn(K768,N2304), attn.c_proj(768,768), mlp.c_fc(768,3072),
   mlp.c_proj(3072,768)}. `GPT2CompilerBackend(runner, dtype)` routes each through
   `run_projection_helion_codegen` = corrected partial RPC -> scalar epilogue RPC
   -> host bias. Q8: `-zp_u8*sumw`; Q4: `-8*Sum_act - zp_u8*logical_sumw`. Explicit
   dtype selector, no env/monkeypatch/global.

2. SHARED RUNNER / REUSE: ONE runner drives the whole session. The partial +
   epilogue artifacts are shape-agnostic, so a whole forward uses TWO device build
   ids per dtype -- build cache hits after the first, static weight blobs reused,
   no per-token recompile or re-upload. Cache/upload evidence flows from the
   runner.

3. ARTIFACT IDENTITY (GPT2_48_PROJECTION_IDENTITY.md): Q8 partial
   `e654b0cc...` and Q4 partial `807eb63c...` are each REUSED across all four
   shapes (1 distinct id/dtype); epilogue `1bad9fa3...` shared. Full
   {dtype,K,N -> build_id,symbol} table committed; `verify_artifact_identity`
   re-derives from fresh builds (no drift).

4. PER-PROJECTION EVIDENCE: module name + layer + dtype + M/K/N, partial &
   epilogue build ids, rpc_total=2, intermediate partial hash + continuity,
   blob/body/scale/sumw/ascale/zp/bias/output hashes, correction contract
   (owner=partial_kernel, weight_midpoint for Q4, sumw_semantics), and
   host_fallback / handwritten flags (both false). `ModelForwardEvidence.summary()`
   rolls up: n_compiler_projections, total_rpc, distinct build ids, any fallback.

5. BOUNDARIES: lm_head recorded as `host_tail_reference` (N=50257 tail; NOT
   compiler, NOT one of the 48). LayerNorm / attention softmax / GELU / embedding
   recorded as host boundaries. Nothing non-compiler is claimed as compiler.

6. VERIFIED (board-free): a 12-layer x 4-projection forward through HostRefRunner
   is exactly 48 compiler projections, 96 RPCs (48x2), one reused partial build id
   per dtype + shared epilogue, no host fallback / handwritten, lm_head =
   host_tail_reference. Tests: test/test_qualcomm_phase_d_model.py (10). Numeric
   correctness is the D-A1/D-A2 canonical tests; the full transformer reference
   (attention/LN/GELU/KV) is Worker-B's D-B3.

FOR WORKER-B (D-B3 Part 0): the model-level evidence contract A emits per
projection is above; the identity table gives the build-id fields to freeze in the
model schema. A generates the model handoff/manifests once B freezes
`phase_d.gpt2_model_codegen.*`. Convergence: A backend/identity -> B model schema
-> A manifests -> B Q8 then Q4 three-prompt x 16-token board. lm_head N-tail
adjudicated separately; Phase D is not closed until end-to-end tokens align and
every compiler-provenance gate passes.
