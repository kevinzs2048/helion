"""F-A13.3: FB10.23-governed same-input discriminating search.

Population domain is RESIDENT: the fp32 vectors the resident LayerNorm actually
consumed on silicon, captured in this same board run and evaluated here. No
host-chain search, no seeds drawn from in-chain flip cells, no early stopping.

Run from a clean `git archive` extraction; the repo root is derived from
__file__ so no live worktree is on sys.path.
"""
from __future__ import annotations
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import torch
from transformers import GPT2LMHeadModel
from helion._compiler.qualcomm import device_runner as dr
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm.phase_d_model_manifest import _quantize_weight
from a119_hostref import build

H, D = 12, 64; HID = H * D; EPS = np.float32(1e-5); KV_CAP = 96; NGEN = 16
BF = os.environ.get("PHASE_F_B10_FREEZE",
    "/home/kevin/helion-torch-gapb-verify/test/qualcomm_phase_d/phase_f_b10_freeze")
CORPUS = os.environ.get("FB10_15_CORPUS", f"{BF}/FB10_15_ROBUSTNESS_PROMPT_CORPUS.json")
N_PROMPTS = int(os.environ.get("A133_N_PROMPTS", "8"))
OUT_PATH = Path(os.environ.get("A133_OUT", "/tmp/a133_out.json"))
SITES = ("ln1", "ln2")


# ---- the two shadows: ONE named mechanism differs (reduction order) --------
def _seq32(x):
    s = np.float32(0.0)
    for v in x: s = np.float32(s + v)
    return s
def _pair32(x):
    return np.asarray(x, np.float32).sum(dtype=np.float32)

def ln_shadow(x, g, b, S):
    """Transcription of helion_resident_layernorm_f32; S selects the reduction."""
    x = np.asarray(x, np.float32).reshape(-1); N = x.size
    inv_n = np.float32(1.0) / np.float32(N)
    mean = np.float32(S(x) * inv_n)
    d = (x - mean).astype(np.float32)
    var = np.float32(S((d * d).astype(np.float32)) * inv_n)
    inv = np.float32(np.float32(1.0) / np.float32(np.sqrt(np.float32(var + EPS))))
    return (np.float32(d * inv).astype(np.float32) * g + b).astype(np.float32)

def requant_frozen(row):
    """Transcription of helion_resident_requant_u8 (mlp_native.c:53-84)."""
    row = np.asarray(row, np.float32).reshape(-1)
    mn = np.float32(row[0]); mx = np.float32(row[0])
    for v in row[1:]:
        if v < mn: mn = np.float32(v)
        if v > mx: mx = np.float32(v)
    scale = np.float32((mx - mn) / np.float32(255.0))
    zp_s8 = int(np.rint(np.float32(np.float32(-128.0) - np.float32(mn / scale))))
    t = np.rint((row / scale).astype(np.float32)).astype(np.float32) + np.float32(zp_s8)
    q = (np.clip(t, -128.0, 127.0).astype(np.int32) + 128).astype(np.uint8)
    return q, zp_s8 + 128, scale


def main():
    corpus = json.load(open(CORPUS))["prompts"][:N_PROMPTS]
    steps_per = [len(p["input_ids"]) + NGEN - 1 for p in corpus]
    population_size = sum(steps_per) * 12 * len(SITES)
    OUT = {
        "schema": "f_a13_3.discriminating_search.v1",
        "b_ruler_commit_at_start": os.environ.get("B_RULER_COMMIT", ""),
        "b_ruler_contract_sha256_seen":
            "f1cac0dfd02a9b0546c8f047041caed7dfeadbde5ee88dad051959e0e0bcdadc",
        "population": {
            "input_domain": "RESIDENT",
            "definition": ("every resident mode-528 LayerNorm invocation -- both "
                           "ln1 and ln2, all 12 layers, every forward step -- over "
                           "the first %d prompts of the frozen FB10.15 corpus, run "
                           "under the aligned-history rule" % N_PROMPTS),
            "prompt_ids": [p["id"] for p in corpus],
            "steps_per_prompt": steps_per,
            "layers": 12, "sites": list(SITES),
            "size": population_size,
            "enumeration_order": "(prompt_index, forward_step, layer, site in (ln1, ln2))",
            "exhaustive": True,
            "adaptive_stopping": False,
        },
        "coordinates_evaluated": 0,
        "discriminating": [], "negative_controls": [],
        "producer_bitexact_candidate": 0, "producer_bitexact_baseline": 0,
    }
    print("POPULATION DECLARED size=%d over %s" % (
        population_size, OUT["population"]["prompt_ids"]), flush=True)

    hostm = build()
    sd = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval().state_dict()
    wte = sd["transformer.wte.weight"].numpy().astype(np.float32)
    wpe = sd["transformer.wpe.weight"].numpy().astype(np.float32)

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

        def evaluate(pid, step, li, site, prod_in, prod_out, env):
            """One population coordinate: both shadows on the resident's own input."""
            g, b = lnp[2 * li] if site == "ln1" else lnp[2 * li + 1]
            cand = ln_shadow(prod_in, g, b, _seq32)
            base = ln_shadow(prod_in, g, b, _pair32)
            po = np.asarray(prod_out, np.float32).reshape(-1)
            cand_bx = bool(np.array_equal(po, cand))
            base_bx = bool(np.array_equal(po, base))
            OUT["producer_bitexact_candidate"] += int(cand_bx)
            OUT["producer_bitexact_baseline"] += int(base_bx)
            dev_codes = np.frombuffer(env[:HID], dtype=np.uint8)
            azp = int(np.frombuffer(env[HID:HID + 4], dtype=np.int32)[0])
            asc = float(np.frombuffer(env[HID + 4:HID + 8], dtype=np.float32)[0])
            cq, cz, cs = requant_frozen(cand)
            bq, bz, bs = requant_frozen(base)
            cmatch = bool(np.array_equal(dev_codes, cq))
            bmatch = bool(np.array_equal(dev_codes, bq))
            rec = {"prompt_id": pid, "forward_step": step, "layer": li,
                   "semantic_point": site + "_requant", "producer_mode": 528,
                   "consumer_mode": 527,
                   "candidate_producer_bitexact": cand_bx,
                   "baseline_producer_bitexact": base_bx,
                   "producer_max_abs_baseline": float(np.abs(po - base).max()),
                   "candidate_reproduces_codes": cmatch,
                   "baseline_reproduces_codes": bmatch,
                   "codes_differing_baseline_vs_candidate": int((bq != cq).sum()),
                   "resident_activation_zero_point": azp,
                   "resident_activation_scale": asc,
                   "producer_input_sha256": hashlib.sha256(
                       np.ascontiguousarray(prod_in, "<f4").tobytes()).hexdigest()}
            OUT["coordinates_evaluated"] += 1
            if cmatch and not bmatch:
                OUT["discriminating"].append(rec)
                print("  DISCRIMINATING %s s%d L%d %s" % (pid, step, li, site), flush=True)
            elif cmatch and bmatch and len(OUT["negative_controls"]) < 8:
                OUT["negative_controls"].append(rec)

        for pi, p in enumerate(corpus):
            ids = p["input_ids"]; nsteps = len(ids) + NGEN - 1
            ks = r.resident_kv_arena(slabs=12, capacity=KV_CAP, row_elems=HID)
            vs = r.resident_kv_arena(slabs=12, capacity=KV_CAP, row_elems=HID)
            seq = list(ids)
            with torch.no_grad():
                past = None
                for s in range(nsteps):
                    o = hostm(input_ids=torch.tensor([[seq[s]]]),
                              past_key_values=past, use_cache=True)
                    past = o.past_key_values
                    if len(seq) <= s + 1:
                        seq.append(int(o.logits[0, -1].numpy().argmax()))
            for step in range(nsteps):
                x = (wte[seq[step]] + wpe[step]).reshape(1, HID).astype(np.float32)
                rx = r.resident_fp32_from_host(x); cur = rx
                for li in range(12):
                    Wc, Wa, Wf, Wp = W[4*li], W[4*li+1], W[4*li+2], W[4*li+3]
                    in1 = r.materialize_resident_fp32(cur, release=False)
                    ln1 = r.resident_layernorm(cur, P[2*li], eps=float(EPS))
                    o1 = r.materialize_resident_fp32(ln1, release=False)
                    e1 = r.resident_ln_requant(ln1)
                    ev1 = r.materialize_resident_envelope_bytes(e1, release=False)
                    evaluate(p["id"], step, li, "ln1", in1, o1, ev1)
                    qkv_pre = r.resident_c_attn(e1, Wc)
                    qkv = r.resident_bias_add_resident(qkv_pre, Wc)
                    q = r.resident_slice(qkv, 0, HID); kr = r.resident_slice(qkv, HID, HID)
                    vr = r.resident_slice(qkv, 2*HID, HID)
                    kread = r.resident_kv_append_resident(ks[li], kr)
                    vread = r.resident_kv_append_resident(vs[li], vr)
                    sc = r.resident_qk_scaled(q, kread, heads=H, head_dim=D,
                                              scale=1.0/np.sqrt(D))
                    prb = r.resident_softmax_causal(sc)
                    cx = r.resident_v_aggregate(prb, vread, heads=H, head_dim=D)
                    ce = r.resident_ctx_requant(cx)
                    ap_pre = r.resident_attn_cproj(ce, Wa)
                    ap = r.resident_bias_add_resident(ap_pre, Wa)
                    res1 = r.resident_residual_add(ap, cur)
                    in2 = r.materialize_resident_fp32(res1, release=False)
                    ln2 = r.resident_layernorm(res1, P[2*li+1], eps=float(EPS))
                    o2 = r.materialize_resident_fp32(ln2, release=False)
                    e2 = r.resident_ln_requant(ln2)
                    ev2 = r.materialize_resident_envelope_bytes(e2, release=False)
                    evaluate(p["id"], step, li, "ln2", in2, o2, ev2)
                    fc_pre = r.resident_projection(e2, Wf)
                    fc = r.resident_bias_add_resident(fc_pre, Wf)
                    gl = r.resident_gelu(fc); e3 = r.resident_requant(gl)
                    cp_pre = r.resident_cproj(e3, Wp)
                    cp = r.resident_bias_add_resident(cp_pre, Wp)
                    nxt = r.resident_residual_add(cp, res1)
                    for ob in (ln1, qkv_pre, qkv, q, kr, vr, kread, vread, sc, prb,
                               cx, ap_pre, ap, ln2, fc_pre, fc, gl, cp_pre, cp):
                        if not ob.released: ob.release()
                    for e in (e1, ce, e2, e3):
                        if not e.released: e.release()
                    if cur is not rx and not cur.released: cur.release()
                    if not res1.released: res1.release()
                    cur = nxt
                for ob in (cur, rx):
                    if not ob.released: ob.release()
            if not ks[0]._arena.released: ks[0]._arena.release()
            if not vs[0]._arena.released: vs[0]._arena.release()
            OUT["progress"] = {"prompts_done": pi + 1,
                               "coordinates_evaluated": OUT["coordinates_evaluated"],
                               "discriminating_so_far": len(OUT["discriminating"])}
            OUT_PATH.write_text(json.dumps(OUT, indent=2, default=str) + "\n")
            print("[%d/%d] %-12s coords=%d discriminating=%d" % (
                pi + 1, len(corpus), p["id"], OUT["coordinates_evaluated"],
                len(OUT["discriminating"])), flush=True)
    finally:
        OUT["population_fully_evaluated"] = (
            OUT["coordinates_evaluated"] == OUT["population"]["size"])
        OUT["total_discriminating_hits"] = len(OUT["discriminating"])
        OUT_PATH.write_text(json.dumps(OUT, indent=2, default=str) + "\n")
        r.close()
    print("\nRESULT coords=%d/%d discriminating=%d" % (
        OUT["coordinates_evaluated"], OUT["population"]["size"],
        len(OUT["discriminating"])), flush=True)


if __name__ == "__main__":
    main()
