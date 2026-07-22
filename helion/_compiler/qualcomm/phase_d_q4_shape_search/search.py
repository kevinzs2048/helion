"""D-A3.4 unified search: fixed {(K,N)->epilogue} mapping, corrected int partial
held byte-identical, only the fp32 epilogue varies by shape class. Success bar
(Tech-Lead raised): 3 formal prompts AND 5 held-out prompts all match torchao.
Any held-out failure => overfit => not a portable contract.

Epilogues are v73-deterministic, no BLAS, no native-layout/host-arch dependence,
no layer/prompt/token/data branching. Emits a full candidate matrix with
per-config first-failure step/top-k/margin.
"""

from __future__ import annotations

import itertools
import json
import sys
import time

import os
# pin BLAS to 1 thread so N shard processes use N cores cleanly (no oversubscribe);
# does not change arithmetic (m<=65 matmuls are order-stable single-threaded).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

torch.set_num_threads(1)

MODEL_ID = "openai-community/gpt2"
K_BLOCK = 256
SHAPES = [(768, 2304), (768, 768), (768, 3072), (3072, 768)]
# pairwise dropped: numpy sum along a D<=128 axis is sequential == ascending
# (verified bit-identical for D=3 and D=12), so it is a redundant duplicate.
EPILOGUES = ["ascending", "descending", "fp64", "ascale_term"]
LONG_IDS = [44, 2966, 9706, 1724, 262, 3354, 326, 4197, 262, 17763, 22939, 1057,
            319, 262, 4875, 6737, 12649, 290, 262, 3354, 326, 466, 407, 2652, 287,
            9485, 15884, 354, 11, 523, 262, 11525, 12083, 11, 262, 7679, 19444, 11,
            262, 3241, 1720, 11, 262, 2705, 9806, 11, 262, 29598, 19885, 11, 262,
            14916, 2163, 290, 262, 3303, 38591, 1182, 477, 3520, 319, 262, 2583,
            12649, 329, 783, 13]
FORMAL = {"short": "The DSP runs the projections.",
          "mid": ("The Hexagon DSP runs every quantized projection of this model "
                  "while PyTorch keeps the attention and the norms on the CPU "
                  "today."),
          "long": None}
HELDOUT = [
    "Quantized kernels on the DSP must match the reference exactly.",
    "A transformer layer projects the hidden state four times per block.",
    "The compiler emits a corrected integer partial and a scalar epilogue.",
    "Weights are packed into nibbles and unpacked on the accelerator.",
    "Attention keeps the norms on the host while the matmuls move to silicon.",
]


def log(*a):
    print(*a, flush=True)


def qweight(w_kn):
    from torchao.quantization import (Int8DynamicActivationIntxWeightConfig,
                                       quantize_)
    from torchao.quantization.granularity import PerGroup
    from torchao.quantization.quant_primitives import MappingType
    k, n = w_kn.shape
    lin = torch.nn.Linear(k, n, bias=False)
    with torch.no_grad():
        lin.weight.copy_(w_kn.t())
    h = torch.nn.Sequential(lin)
    quantize_(h, Int8DynamicActivationIntxWeightConfig(
        weight_dtype=torch.int4, weight_granularity=PerGroup(K_BLOCK),
        weight_mapping_type=MappingType.SYMMETRIC,
        act_mapping_type=MappingType.ASYMMETRIC))
    qw = h[0].weight
    return (qw.qdata.detach().to(torch.int64).t().contiguous().numpy().astype(np.int64),
            qw.scale.detach().t().contiguous().to(torch.float32).numpy().astype(np.float32))


def qact(x):
    from torchao.quantization.quant_primitives import (MappingType,
                                                       choose_qparams_affine,
                                                       quantize_affine)
    bs = (1, x.shape[1])
    sc, zp = choose_qparams_affine(x, MappingType.ASYMMETRIC, bs, torch.int8, -128, 127)
    q = quantize_affine(x, bs, sc, zp, torch.int8, -128, 127)
    return (q.to(torch.int64).numpy().astype(np.int8),
            sc.reshape(-1).to(torch.float32).numpy(),
            zp.reshape(-1).to(torch.int64).numpy())


def corr_partial(q_s8, zp_s8, w_logical):
    m, k = q_s8.shape
    n = w_logical.shape[1]
    d = k // K_BLOCK
    a_u8 = q_s8.astype(np.int64) + 128
    zp_u8 = zp_s8.astype(np.int64) + 128
    stored = w_logical + 8
    out = np.empty((m, d, n), np.int64)
    for di in range(d):
        sl = slice(di * K_BLOCK, (di + 1) * K_BLOCK)
        raw = a_u8[:, sl] @ stored[sl, :]
        sw = w_logical[sl, :].sum(0)
        out[:, di, :] = raw - zp_u8[:, None] * sw[None, :] - 8 * a_u8[:, sl].sum(1)[:, None]
    return out


def epilogue(corr, wscale, ascale, bias, mode):
    m, d, n = corr.shape
    if mode == "fp64":
        acc = np.zeros((m, n), np.float64)
        for di in range(d):
            acc += corr[:, di, :].astype(np.float64) * wscale[di].astype(np.float64)
        return (acc * ascale[:, None].astype(np.float64)
                + bias[None, :].astype(np.float64)).astype(np.float32)
    if mode == "pairwise":
        terms = np.stack([corr[:, di, :].astype(np.float32) * wscale[di].astype(np.float32)
                          for di in range(d)], 0)
        return (terms.sum(0) * ascale[:, None] + bias[None, :]).astype(np.float32)
    order = range(d) if mode != "descending" else range(d - 1, -1, -1)
    acc = np.zeros((m, n), np.float32)
    if mode == "ascale_term":
        for di in order:
            acc = acc + (corr[:, di, :].astype(np.float32) * wscale[di]) * ascale[:, None]
        return (acc + bias[None, :]).astype(np.float32)
    for di in order:
        acc = acc + corr[:, di, :].astype(np.float32) * wscale[di].astype(np.float32)
    return (acc * ascale[:, None] + bias[None, :]).astype(np.float32)


class Proj(nn.Module):
    def __init__(self, conv, strat):
        super().__init__()
        self.w_logical, self.wscale = qweight(conv.weight.detach())
        self.bias = conv.bias.detach().to(torch.float32).numpy()
        self.K, self.N = self.w_logical.shape
        self.strat = strat

    def forward(self, x):
        sh = x.shape
        x2 = x.reshape(-1, sh[-1]).to(torch.float32).numpy()
        q, sc, zp = qact(torch.from_numpy(x2))
        corr = corr_partial(q, zp, self.w_logical)
        out = epilogue(corr, self.wscale, sc, self.bias, self.strat[(self.K, self.N)])
        return torch.from_numpy(out).reshape(*sh[:-1], self.N)


def build(strat):
    from transformers import GPT2LMHeadModel
    m = GPT2LMHeadModel.from_pretrained(MODEL_ID).eval()
    for blk in m.transformer.h:
        for parent, attr in ((blk.attn, "c_attn"), (blk.attn, "c_proj"),
                             (blk.mlp, "c_fc"), (blk.mlp, "c_proj")):
            setattr(parent, attr, Proj(getattr(parent, attr), strat))
    return m


def build_torchao():
    from torchao.quantization import (Int8DynamicActivationIntxWeightConfig,
                                       quantize_)
    from torchao.quantization.granularity import PerGroup
    from torchao.quantization.quant_primitives import MappingType
    from transformers import GPT2LMHeadModel
    m = GPT2LMHeadModel.from_pretrained(MODEL_ID).eval()

    class LC(nn.Module):
        def __init__(self, lin):
            super().__init__()
            self.lin = lin

        def forward(self, x):
            return self.lin(x)
    for blk in m.transformer.h:
        for parent, attr in ((blk.attn, "c_attn"), (blk.attn, "c_proj"),
                             (blk.mlp, "c_fc"), (blk.mlp, "c_proj")):
            conv = getattr(parent, attr)
            k, n = conv.weight.shape
            lin = torch.nn.Linear(k, n, bias=True)
            with torch.no_grad():
                lin.weight.copy_(conv.weight.t())
                lin.bias.copy_(conv.bias)
            quantize_(lin, Int8DynamicActivationIntxWeightConfig(
                weight_dtype=torch.int4, weight_granularity=PerGroup(K_BLOCK),
                weight_mapping_type=MappingType.SYMMETRIC,
                act_mapping_type=MappingType.ASYMMETRIC))
            setattr(parent, attr, LC(lin))
    return m


def greedy_ref(model, ids, ref, n_new=16):
    """greedy with KV cache; stop at first token != ref. Returns
    (first_div_step or -1, detail dict at divergence)."""
    past, cur = None, ids
    with torch.no_grad():
        for step in range(n_new):
            out = model(cur, past_key_values=past, use_cache=True)
            past = out.past_key_values
            lg = out.logits[:, -1, :][0]
            nxt = int(lg.argmax(-1))
            if ref is not None and nxt != ref[step]:
                srt = np.sort(lg.numpy())[-2:]
                detail = {"step": step, "cand_token": nxt, "ref_token": ref[step],
                          "cand_logit": float(lg[nxt]),
                          "ref_logit": float(lg[ref[step]]),
                          "top2_margin": float(srt[1] - srt[0])}
                return step, detail
            cur = torch.tensor([[nxt]])
    return -1, None


def greedy_full(model, ids, n_new=16):
    past, cur, toks = None, ids, []
    with torch.no_grad():
        for _ in range(n_new):
            out = model(cur, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = int(out.logits[:, -1, :].argmax(-1)[0])
            toks.append(nxt)
            cur = torch.tensor([[nxt]])
    return toks


def main():
    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained(MODEL_ID)
    fids = {k: (torch.tensor([LONG_IDS]) if k == "long"
                else tok([FORMAL[k]], return_tensors="pt").input_ids)
            for k in FORMAL}
    hids = [tok([p], return_tensors="pt").input_ids for p in HELDOUT]

    log("torchao reference...")
    t0 = time.time()
    mt = build_torchao()
    fref = {k: greedy_full(mt, fids[k]) for k in fids}
    href = [greedy_full(mt, i) for i in hids]
    del mt
    log(f"  ref done in {time.time()-t0:.0f}s; formal={fref}")

    strat = {s: "ascending" for s in SHAPES}
    model = build(strat)

    def gate(cfg):
        # Evaluate ALL three formal prompts for every config (no cross-prompt
        # short-circuit) so each result carries per-prompt first-error info
        # (Tech-Lead hard-gate #1). greedy_ref still stops within a prompt at its
        # own first divergence. Not algorithm branching -- evaluation only.
        strat.clear(); strat.update(cfg)
        det = {}
        for k in ("short", "mid", "long"):
            fd, dd = greedy_ref(model, fids[k], fref[k])
            det[k] = {"pass": fd < 0, "first_div": fd, "at": dd}
        gp = all(v["pass"] for v in det.values())
        return gp, det

    def heldout(cfg):
        strat.clear(); strat.update(cfg)
        res = []
        for i, r in zip(hids, href):
            fd, dd = greedy_ref(model, i, r)
            res.append({"pass": fd < 0, "first_div": fd, "at": dd})
            if fd >= 0:
                return False, res
        return True, res

    matrix = []

    def record(cfg, note):
        gp, gdet = gate(cfg)
        entry = {"cfg": {f"{k[0]}x{k[1]}": v for k, v in cfg.items()},
                 "note": note, "gate_pass": gp,
                 "gate": {k: {"pass": v["pass"], "first_div": v["first_div"],
                              "at": v["at"]} for k, v in gdet.items()}}
        if gp:
            hp, hdet = heldout(cfg)
            entry["heldout_pass"] = hp
            entry["heldout"] = hdet
            entry["verdict"] = "portable_contract" if hp else "overfit_rejected"
        else:
            entry["verdict"] = "gate_fail"
        matrix.append(entry)
        log(f"  [{note}] gate={gp} verdict={entry['verdict']} "
            f"cfg={entry['cfg']}")
        return entry

    # ---- enumerate the FULL config space deterministically (index-stable) ----
    # search ALL four shapes: each can numerically change its projection output,
    # so soundness requires the full 4^len(EPILOGUES) product. long-first gate
    # makes non-fixers cheap. Ordering: baseline, then singles, then >=2-swaps.
    def cfg_of(combo):
        return {s: e for s, e in zip(SHAPES, combo)}

    all_cfgs = []  # list of (note, cfg)
    for combo in itertools.product(EPILOGUES, repeat=len(SHAPES)):
        cfg = cfg_of(combo)
        nz = [(s, e) for s, e in cfg.items() if e != "ascending"]
        if len(nz) == 0:
            note = "baseline"
        elif len(nz) == 1:
            s, e = nz[0]
            note = f"single:{s[0]}x{s[1]}={e}"
        else:
            note = "combo:" + ",".join(f"{s[0]}x{s[1]}={e}" for s, e in nz)
        all_cfgs.append((note, cfg))
    # stable order: baseline first, then by number of swaps, then insertion order
    all_cfgs.sort(key=lambda ne: sum(1 for v in ne[1].values() if v != "ascending"))

    shard_id = int(os.environ.get("SHARD_ID", "0"))
    shard_n = int(os.environ.get("SHARD_COUNT", "1"))
    mine = [(i, ne) for i, ne in enumerate(all_cfgs) if i % shard_n == shard_id]
    log(f"\n=== shard {shard_id}/{shard_n}: {len(mine)} of {len(all_cfgs)} "
        f"configs ===")
    t1 = time.time()
    for j, (i, (note, cfg)) in enumerate(mine):
        e = record(cfg, note)
        e["idx"] = i
        log(f"    ({j+1}/{len(mine)}) idx={i} {time.time()-t1:.0f}s elapsed")

    out = {"schema": "phase_d.q4_shape_strategy_search.v1",
           "shard_id": shard_id, "shard_count": shard_n,
           "formal_ref": fref, "heldout_ref": href, "heldout_prompts": HELDOUT,
           "shapes": [f"{s[0]}x{s[1]}" for s in SHAPES], "epilogues": EPILOGUES,
           "n_all_configs": len(all_cfgs), "n_shard_configs": len(matrix),
           "matrix": matrix}
    with open(f"/tmp/d_a34_shard{shard_id}.json", "w") as f:
        json.dump(out, f, indent=1)
    winners = [m for m in matrix if m.get("verdict") == "portable_contract"]
    log(f"\nshard {shard_id} DONE: {len(matrix)} configs, "
        f"{len(winners)} portable winners")
    log(f"wrote /tmp/d_a34_shard{shard_id}.json")


if __name__ == "__main__":
    main()
