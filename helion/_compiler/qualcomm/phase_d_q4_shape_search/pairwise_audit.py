"""D-A3.4 pairwise pruning audit (Tech Lead hard-gate #3).

`pairwise` was pruned from the 256-config search as a proven duplicate of
`ascending`. Tech Lead requires empirical confirmation on the ACTUAL corpus:
compare epilogue(mode="pairwise") vs epilogue(mode="ascending") bit-for-bit at
EVERY projection call over all 3 formal + 5 held-out prompts (greedy 16 tokens).
If any element differs, the search space is incomplete and pairwise candidates
must be run. Only exact equality on the full corpus proves redundancy.
"""
from __future__ import annotations

import importlib.util
import json

spec = importlib.util.spec_from_file_location("u", "/tmp/d_a34_unified.py")
U = importlib.util.module_from_spec(spec)
spec.loader.exec_module(U)

np = U.np
torch = U.torch

_orig_epilogue = U.epilogue
STATS = {"calls": 0, "elements": 0, "mismatched_elements": 0,
         "max_abs_diff": 0.0, "max_ulp": 0, "by_shape": {}}


def _instrumented(corr, wscale, ascale, bias, mode):
    out = _orig_epilogue(corr, wscale, ascale, bias, mode)
    # every projection runs as ascending in this audit; compare vs pairwise on
    # the exact same (corr, wscale, ascale, bias) operands.
    pw = _orig_epilogue(corr, wscale, ascale, bias, "pairwise")
    m, d, n = corr.shape
    key = f"K{d*U.K_BLOCK}_N{n}_D{d}"
    sh = STATS["by_shape"].setdefault(
        key, {"calls": 0, "elements": 0, "mismatched": 0, "max_abs_diff": 0.0})
    a = out.astype(np.float32)
    b = pw.astype(np.float32)
    # bitwise comparison via raw uint32 view (catches -0.0 / NaN-safe exactness)
    ai = a.view(np.uint32)
    bi = b.view(np.uint32)
    neq = ai != bi
    nmis = int(neq.sum())
    mad = float(np.abs(a - b).max()) if a.size else 0.0
    ulp = int(np.abs(ai.astype(np.int64) - bi.astype(np.int64)).max()) if a.size else 0
    STATS["calls"] += 1
    STATS["elements"] += a.size
    STATS["mismatched_elements"] += nmis
    STATS["max_abs_diff"] = max(STATS["max_abs_diff"], mad)
    STATS["max_ulp"] = max(STATS["max_ulp"], ulp)
    sh["calls"] += 1
    sh["elements"] += a.size
    sh["mismatched"] += nmis
    sh["max_abs_diff"] = max(sh["max_abs_diff"], mad)
    return out


def main():
    from transformers import GPT2TokenizerFast
    U.epilogue = _instrumented  # patch module ref used by Proj.forward

    tok = GPT2TokenizerFast.from_pretrained(U.MODEL_ID)
    fids = {k: (torch.tensor([U.LONG_IDS]) if k == "long"
                else tok([U.FORMAL[k]], return_tensors="pt").input_ids)
            for k in U.FORMAL}
    hids = [tok([p], return_tensors="pt").input_ids for p in U.HELDOUT]

    strat = {s: "ascending" for s in U.SHAPES}
    model = U.build(strat)

    prompts = list(fids.items()) + [(f"heldout{i}", ii) for i, ii in enumerate(hids)]
    for name, ids in prompts:
        U.greedy_full(model, ids)
        print(f"  ran {name}: cumulative calls={STATS['calls']} "
              f"mismatched={STATS['mismatched_elements']}", flush=True)

    verdict = ("redundant_bit_identical" if STATS["mismatched_elements"] == 0
               else "NOT_redundant_search_incomplete")
    out = {"schema": "phase_d.q4_pairwise_pruning_audit.v1",
           "method": ("bitwise uint32 compare of epilogue(pairwise) vs "
                      "epilogue(ascending) at every projection over 3 formal + "
                      "5 held-out prompts, greedy 16 tokens"),
           "shapes_D": {"K768": 3, "K3072": 12},
           "numpy_pairwise_threshold": 128,
           "note": ("numpy sums a length-D axis sequentially when D<=128; both "
                    "our D values (3, 12) are <=128, so stack().sum(0) reduces "
                    "in the same order as the ascending loop"),
           "stats": STATS,
           "verdict": verdict}
    with open("/tmp/d_a34_pairwise_audit.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nVERDICT={verdict}")
    print(f"calls={STATS['calls']} elements={STATS['elements']} "
          f"mismatched={STATS['mismatched_elements']} "
          f"max_abs_diff={STATS['max_abs_diff']} max_ulp={STATS['max_ulp']}")
    print("wrote /tmp/d_a34_pairwise_audit.json")


if __name__ == "__main__":
    main()
