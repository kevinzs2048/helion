GPT-2 (small) COMPILER-BACKEND SUPPORT MATRIX -- D-A0
=====================================================
Which real GPT-2 linear projections the ACCEPTED Gap B compiler artifact supports.
The generic partial/epilogue artifact requires K % 256 == 0 (K-block) and
N % 64 == 0 (N-tile). Shape source: GPT-2 small (n_embd=768, n_inner=3072,
n_head=12, vocab=50257).

| projection   |   K   |   N   | D  | K%256 | N%64 | calls/model | compiler-supported |
|--------------|-------|-------|----|-------|------|-------------|--------------------|
| attn.c_attn  |  768  | 2304  | 3  |  0    |  0   |     12      | YES                |
| attn.c_proj  |  768  |  768  | 3  |  0    |  0   |     12      | YES                |
| mlp.c_fc     |  768  | 3072  | 3  |  0    |  0   |     12      | YES                |
| mlp.c_proj   | 3072  |  768  | 12 |  0    |  0   |     12      | YES                |
| lm_head      |  768  | 50257 | 3  |  0    |  17  |      1      | NO (N-tail 17)     |

* The FIRST FOUR (48 projections/model: 12 layers x {c_attn, c_proj, c_fc,
  c_proj}) satisfy the K%256 / N%64 contract and route through the compiler-
  generated staged chain.
* ``lm_head`` N=50257 is NOT a multiple of 64 (tail 17). It is NOT compiler-
  supported by the current generic artifact and MUST NOT be run as a silent CPU
  fallback dressed up as compiler execution. ``supportability(768, 50257)``
  returns ``supported=False`` and ``run_projection_helion_codegen`` raises
  ``ProjectionUnsupported`` for it. Its handling (padded-N artifact / a dedicated
  tail kernel / an explicit host-declared path) is a separate ruling, out of D-A0.

D-A0 board target (Worker-B, QCS8550): real layer-0 ``mlp.c_fc`` (K768, N3072),
Q8 and Q4, M=1 and M=28.
