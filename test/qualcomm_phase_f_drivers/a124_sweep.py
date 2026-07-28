"""F-A12.4: the FB10.15-governed robustness sweep + three-way comparison.

Aligned-history rule (FB10.15): at every step feed the pinned HOST greedy
winner to both arms and record the resident argmax before feeding it. Contexts
therefore never diverge, so all 384 decisions are comparable -- which is what
my A12.3 driver got wrong.

Three-way: resident / host-Q8 / UNQUANTIZED fp32, recorded at every decision so
the divergent ones can be adjudicated without cherry-picking.
"""
from __future__ import annotations
import json, os, sys, hashlib
from pathlib import Path
import numpy as np
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from a119_hostref import build
from helion._compiler.qualcomm import device_runner as dr
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm.phase_d_model_manifest import _quantize_weight

H, D = 12, 64; HID = H * D; EPS = 1e-5; KV_CAP = 96; NGEN = 16
BF = os.environ.get(
    "PHASE_F_B10_FREEZE",
    "/home/kevin/helion-torch-gapb-verify/test/qualcomm_phase_d/phase_f_b10_freeze")
CORPUS = os.environ.get("FB10_15_CORPUS",
                        f"{BF}/FB10_15_ROBUSTNESS_PROMPT_CORPUS.json")
POINTS = (("ln1_requant", 527, HID), ("ctx_requant", 526, HID),
          ("ln2_requant", 527, HID), ("gelu_requant", 516, 4 * HID))
OUTP = Path("/tmp/a124_sweep_out.json")
OUT = {"schema": "f_a12_4.governed_robustness.v1",
       "b_ruler_commit_at_start": Path("/tmp/b_ruler_at_start.txt").read_text().strip(),
       "b_ruler_contract_sha256_seen":
           "ff189dca1d6ad8202932f470fb17291dad48158f7a2d420afed4a5eabb72c33c",
       "b_ruler_prompt_corpus_sha256_seen": hashlib.sha256(
           open(CORPUS, "rb").read()).hexdigest(),
       "aligned_history_rule": ("host greedy winner fed to BOTH arms at every "
                               "step; resident argmax recorded before feeding"),
       "prompt_results": []}
corpus = json.load(open(CORPUS))["prompts"]
print("corpus sha256 recomputed:", OUT["b_ruler_prompt_corpus_sha256_seen"], flush=True)

flip_ev = {k: [] for k in ("prompt", "step", "layer", "point", "flat", "hc", "rc", "delta")}
agg = {"by_prompt": {}, "by_layer": {i: 0 for i in range(12)},
       "by_point": {p[0]: 0 for p in POINTS}, "by_step": {},
       "compared_codes": 0, "flipped_codes": 0,
       "delta_histogram": {}, "site_invocations": 0}


def qact_np(x):
    x = np.asarray(x, np.float32).reshape(1, -1)
    lo, hi = x.min(1), x.max(1)
    sc = np.maximum((hi - lo) / 255.0, 1e-12).astype(np.float32)
    zp = np.clip(np.round(-128.0 - lo / sc), -128, 127).astype(np.int32)
    q = np.clip(np.round(x / sc[:, None] + zp[:, None]), -128, 127).astype(np.int8)
    return (q.astype(np.int64) + 128).ravel()


hostm = build()                                   # quantized Q8 host reference
from transformers import GPT2LMHeadModel
unq = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()   # fp32, no quant
sd = unq.state_dict()
wte = sd["transformer.wte.weight"].numpy().astype(np.float32)
wpe = sd["transformer.wpe.weight"].numpy().astype(np.float32)


def host_arm(ids, winners):
    """Host Q8 arm over an aligned history; returns per-step logits + quant inputs."""
    logits, qin = [], []
    past, cap = None, {}
    seq = list(ids)
    for s in range(len(ids) + NGEN - 1):
        t = seq[s]
        cap.clear(); hs = []
        for li, blk in enumerate(hostm.transformer.h):
            hs += [blk.ln_1.register_forward_hook(
                       lambda mo,i,o,li=li: cap.__setitem__(("ln1_requant",li), o.detach().numpy())),
                   blk.ln_2.register_forward_hook(
                       lambda mo,i,o,li=li: cap.__setitem__(("ln2_requant",li), o.detach().numpy())),
                   blk.attn.c_proj.register_forward_pre_hook(
                       lambda mo,i,li=li: cap.__setitem__(("ctx_requant",li), i[0].detach().numpy())),
                   blk.mlp.c_proj.register_forward_pre_hook(
                       lambda mo,i,li=li: cap.__setitem__(("gelu_requant",li), i[0].detach().numpy()))]
        with torch.no_grad():
            o = hostm(input_ids=torch.tensor([[t]]), past_key_values=past, use_cache=True)
        past = o.past_key_values
        for x in hs: x.remove()
        qin.append({k: np.asarray(v).reshape(-1).copy() for k, v in cap.items()})
        if s >= len(ids) - 1:
            lg = o.logits[0, -1].numpy().astype(np.float32)
            logits.append(lg)
            if len(seq) <= s + 1:
                seq.append(int(lg.argmax()))
    kv = past.get_seq_length() if hasattr(past, "get_seq_length") else past[0][0].shape[-2]
    return seq, logits, qin, int(kv)


def unq_arm(seq):
    """UNQUANTIZED fp32 GPT-2 over the SAME aligned history."""
    out, past = [], None
    for s, t in enumerate(seq):
        with torch.no_grad():
            o = unq(input_ids=torch.tensor([[t]]), past_key_values=past, use_cache=True)
        past = o.past_key_values
        out.append(o.logits[0, -1].numpy().astype(np.float32))
    return out


r = dr.HexagonDeviceRunner()
try:
    ctx = r._resident_context_for_call()
    OUT["session_id"] = ctx._session.ready.get("session_id")
    print("session:", OUT["session_id"], flush=True)
    packs, biases = [], []
    for li in range(12):
        for nm in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"):
            b = f"transformer.h.{li}.{nm}"
            wl, ws = _quantize_weight(torch, sd[b + ".weight"], "Q8")
            packs.append(api.prepare_hexagon_weight(
                torch.from_numpy(wl), torch.from_numpy(ws), layout=api.LAYOUT_Q8))
            biases.append(sd[b + ".bias"].numpy().astype(np.float32))
    W = r.resident_weight_arena(packs, biases)
    lnp = []
    for li in range(12):
        for w in ("ln_1", "ln_2"):
            lnp.append((sd[f"transformer.h.{li}.{w}.weight"].numpy().astype(np.float32),
                        sd[f"transformer.h.{li}.{w}.bias"].numpy().astype(np.float32)))
    lnp.append((sd["transformer.ln_f.weight"].numpy().astype(np.float32),
                sd["transformer.ln_f.bias"].numpy().astype(np.float32)))
    P = r.resident_ln_param_arena(lnp)

    for ci, pr in enumerate(corpus):
        pid, ids = pr["id"], pr["input_ids"]
        nsteps = len(ids) + NGEN - 1
        seq, h_logits, h_qin, h_kv = host_arm(ids, None)
        u_logits = unq_arm(seq)                       # aligned history, unquantized
        ks = r.resident_kv_arena(slabs=12, capacity=KV_CAP, row_elems=HID)
        vs = r.resident_kv_arena(slabs=12, capacity=KV_CAP, row_elems=HID)
        d_logits, append_ok = [], True
        agg["by_prompt"][pid] = 0
        for step in range(nsteps):
            tid = seq[step]                            # ALIGNED: host winner both arms
            x = (wte[tid] + wpe[step]).reshape(1, HID).astype(np.float32)
            rx = r.resident_fp32_from_host(x); cur = rx
            for li in range(12):
                Wc, Wa, Wf, Wp = W[4*li], W[4*li+1], W[4*li+2], W[4*li+3]
                ln1 = r.resident_layernorm(cur, P[2*li], eps=EPS)
                e1 = r.resident_ln_requant(ln1)
                env = {}
                def take(actv, name, n):
                    eb = r.materialize_resident_envelope_bytes(actv, release=False)
                    dv = np.frombuffer(eb[:n], dtype=np.uint8).astype(np.int16)
                    hv = qact_np(h_qin[step][(name, li)]).astype(np.int16)
                    agg["compared_codes"] += n; agg["site_invocations"] += 1
                    nz = np.nonzero(dv != hv)[0]
                    if nz.size:
                        agg["flipped_codes"] += int(nz.size)
                        agg["by_prompt"][pid] += int(nz.size)
                        agg["by_layer"][li] += int(nz.size)
                        agg["by_point"][name] += int(nz.size)
                        agg["by_step"][step] = agg["by_step"].get(step, 0) + int(nz.size)
                        dl = (dv[nz] - hv[nz]).astype(np.int16)
                        for k, v in (("prompt", np.full(nz.size, ci, np.int16)),
                                     ("step", np.full(nz.size, step, np.int16)),
                                     ("layer", np.full(nz.size, li, np.int8)),
                                     ("point", np.full(nz.size, [p[0] for p in POINTS].index(name), np.int8)),
                                     ("flat", nz.astype(np.uint32)),
                                     ("hc", hv[nz].astype(np.uint8)),
                                     ("rc", dv[nz].astype(np.uint8)), ("delta", dl)):
                            flip_ev[k].append(v)
                        for d_, c_ in zip(*np.unique(dl, return_counts=True)):
                            agg["delta_histogram"][int(d_)] = \
                                agg["delta_histogram"].get(int(d_), 0) + int(c_)
                take(e1, "ln1_requant", HID)
                qkv_pre = r.resident_c_attn(e1, Wc)
                qkv = r.resident_bias_add_resident(qkv_pre, Wc)
                q = r.resident_slice(qkv, 0, HID); kr = r.resident_slice(qkv, HID, HID)
                vr = r.resident_slice(qkv, 2*HID, HID)
                kread = r.resident_kv_append_resident(ks[li], kr)
                vread = r.resident_kv_append_resident(vs[li], vr)
                sc = r.resident_qk_scaled(q, kread, heads=H, head_dim=D, scale=1.0/np.sqrt(D))
                prb = r.resident_softmax_causal(sc)
                cx = r.resident_v_aggregate(prb, vread, heads=H, head_dim=D)
                ce = r.resident_ctx_requant(cx)
                take(ce, "ctx_requant", HID)
                ap_pre = r.resident_attn_cproj(ce, Wa)
                ap = r.resident_bias_add_resident(ap_pre, Wa)
                res1 = r.resident_residual_add(ap, cur)
                ln2 = r.resident_layernorm(res1, P[2*li+1], eps=EPS)
                e2 = r.resident_ln_requant(ln2)
                take(e2, "ln2_requant", HID)
                fc_pre = r.resident_projection(e2, Wf)
                fc = r.resident_bias_add_resident(fc_pre, Wf)
                gl = r.resident_gelu(fc)
                e3 = r.resident_requant(gl)
                take(e3, "gelu_requant", 4*HID)
                cp_pre = r.resident_cproj(e3, Wp)
                cp = r.resident_bias_add_resident(cp_pre, Wp)
                nxt = r.resident_residual_add(cp, res1)
                for o in (ln1,qkv_pre,qkv,q,kr,vr,kread,vread,sc,prb,cx,
                          ap_pre,ap,ln2,fc_pre,fc,gl,cp_pre,cp):
                    if not o.released: o.release()
                for e in (e1,ce,e2,e3):
                    if not e.released: e.release()
                if cur is not rx and not cur.released: cur.release()
                if not res1.released: res1.release()
                cur = nxt
            fln = r.resident_layernorm(cur, P[-1], eps=EPS)
            fh = r.materialize_resident_fp32(fln, release=True)
            for o in (cur, rx):
                if not o.released: o.release()
            if step >= len(ids) - 1:
                d_logits.append((np.asarray(fh, np.float32).reshape(1, HID) @ wte.T).ravel())
        pos = [s.append_pos for s in ks]
        decisions = []
        for i, (hl, dl_, ul) in enumerate(zip(h_logits, d_logits, u_logits[len(ids)-1:])):
            y = int(hl.argmax()); z = int(dl_.argmax()); u = int(ul.argmax())
            order = np.argsort(hl)[::-1]
            ru = int(order[1])
            gapdiff = np.abs((dl_ - hl) - (dl_[y] - hl[y]))
            L = (hl[y] - hl) - (np.abs(dl_[y] - hl[y]) + np.abs(dl_ - hl))
            L[y] = np.inf
            worst = int(np.argmin(L))
            decisions.append({
                "step": len(ids) - 1 + i,
                "host_token": y, "resident_token": z, "host_runner_up": ru,
                "host_margin": float(hl[y] - hl[ru]),
                "max_abs_logit_delta": float(np.abs(dl_ - hl).max()),
                "worst_competitor": worst,
                "certificate_slack": float(L[worst]),
                "certificate_strictly_positive": bool(L[worst] > 0),
                # --- three-way adjudication data (task b) ---
                "unquantized_token": u,
                "resident_matches_unquantized": z == u,
                "host_matches_unquantized": y == u,
                "unq_logit_host_choice": float(ul[y]),
                "unq_logit_resident_choice": float(ul[z]),
                "unq_prefers": ("resident" if ul[z] > ul[y] else
                                "host" if ul[y] > ul[z] else "tie"),
                "divergent": z != y,
            })
        rec = {"prompt_id": pid, "bucket": pr["bucket"], "input_ids": ids,
               "evidence_class": "NON_ANCHOR_HOST_REFERENCE_ROBUSTNESS_CASE",
               "generated_tokens": NGEN,
               "kv_exact": bool(pos[0] == h_kv and len(set(pos)) == 1),
               "resident_kv": pos[0], "host_kv": h_kv,
               "append_positions_monotone": bool(len(set(pos)) == 1),
               "decisions": decisions,
               "n_divergent": sum(1 for d in decisions if d["divergent"]),
               "n_cert_positive": sum(1 for d in decisions if d["certificate_strictly_positive"]),
               "flips": agg["by_prompt"][pid]}
        OUT["prompt_results"].append(rec)
        # F-A12.5(c): persist aggregates and this prompt's flip events NOW.
        # A session teardown previously destroyed both because they were only
        # written in the finally block.
        OUT["flip_accounting_aggregates"] = agg
        OUTP.write_text(json.dumps(OUT, indent=2, default=str) + "\n")
        if flip_ev["step"]:
            np.savez_compressed("/tmp/a124_flips_%02d.npz" % ci,
                                **{k: np.concatenate(v) for k, v in flip_ev.items()})
            for k in flip_ev:
                flip_ev[k] = []
        print("[%2d/24] %-12s len=%-3d div=%-2d cert+=%2d/16 kv=%s flips=%d" % (
            ci+1, pid, len(ids), rec["n_divergent"], rec["n_cert_positive"],
            rec["kv_exact"], rec["flips"]), flush=True)
        if not ks[0]._arena.released: ks[0]._arena.release()
        if not vs[0]._arena.released: vs[0]._arena.release()
finally:
    OUT["flip_accounting_aggregates"] = agg
    OUTP.write_text(json.dumps(OUT, indent=2, default=str) + "\n")
    if flip_ev["step"]:
        np.savez_compressed("/tmp/a124_flips_tail.npz",
                            **{k: np.concatenate(v) for k, v in flip_ev.items()})
    r.close()
