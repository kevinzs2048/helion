"""F-A11.9 step 0: an independent host reference for the Phase D fixture.

Real GPT-2 with the 48 projections replaced by the production quantized path.
Its only purpose is to be VALIDATED against the frozen anchors -- if it
reproduces the frozen tokens and final_hidden SHAs it is a faithful stand-in,
and only then is it used as the reference for the sequential-prefill
equivalence check. Nothing from Worker-B's tree is imported.
"""
from __future__ import annotations
import hashlib, json, os, sys
from pathlib import Path
import numpy as np
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))
import torch
from torch import nn
from transformers import GPT2LMHeadModel
from helion._compiler.qualcomm.phase_d_model_manifest import _quantize_weight

MODEL_ID = "openai-community/gpt2"
K_BLOCK = 256
MAN = os.environ.get(
    "PHASE_D_MANIFEST",
    "/home/kevin/helion-torch-gapb-verify/test/qualcomm_phase_d"
    "/model_golden/manifest.json")


def qact(x: torch.Tensor):
    """Asymmetric per-token u8 activation quant (the envelope the DSP builds)."""
    lo = x.amin(dim=1); hi = x.amax(dim=1)
    scale = ((hi - lo) / 255.0).clamp(min=1e-12).to(torch.float32)
    zp = torch.round(-128.0 - lo / scale).clamp(-128, 127).to(torch.int32)
    q = torch.round(x / scale[:, None] + zp[:, None]).clamp(-128, 127).to(torch.int8)
    return q, scale, zp


class QProj(nn.Module):
    """Conv1D replacement computing the corrected-partial Q8 projection."""

    def __init__(self, conv1d):
        super().__init__()
        w_kn = conv1d.weight.detach()
        self.bias_np = conv1d.bias.detach().numpy().astype(np.float32)
        w_logical, wscale = _quantize_weight(torch, w_kn, "Q8")
        self.w = w_logical.astype(np.int64)
        self.ws = wscale.astype(np.float32)
        self.K, self.N = self.w.shape
        self.calls = 0

    def forward(self, x):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).to(torch.float32)
        q, sc, zp = qact(x2)
        a_u8 = q.numpy().astype(np.int64) + 128
        zp_u8 = zp.numpy().astype(np.int64) + 128
        acc = np.zeros((a_u8.shape[0], self.N), dtype=np.float32)
        for di in range(self.K // K_BLOCK):
            sl = slice(di * K_BLOCK, (di + 1) * K_BLOCK)
            raw = a_u8[:, sl] @ self.w[sl, :]
            corr = raw - zp_u8[:, None] * self.w[sl, :].sum(0)[None, :]
            acc += corr.astype(np.float32) * self.ws[di]
        out = acc * sc.numpy().astype(np.float32)[:, None] + self.bias_np[None, :]
        self.calls += 1
        return torch.from_numpy(out.astype(np.float32)).reshape(*shape[:-1], self.N)


def build():
    model = GPT2LMHeadModel.from_pretrained(MODEL_ID).eval()
    for blk in model.transformer.h:
        for parent, attr in ((blk.attn, "c_attn"), (blk.attn, "c_proj"),
                             (blk.mlp, "c_fc"), (blk.mlp, "c_proj")):
            setattr(parent, attr, QProj(getattr(parent, attr)))
    return model


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a, "<f4").tobytes()).hexdigest()


def generate(model, input_ids, n=16, sequential_prefill=False):
    """Phase-D timing: forward 1 is the prefill and emits token 1."""
    toks, logits_sha, past, final_hidden = [], [], None, None
    with torch.no_grad():
        if sequential_prefill:
            for i, t in enumerate(input_ids):
                o = model(input_ids=torch.tensor([[t]]), past_key_values=past,
                          use_cache=True, output_hidden_states=True)
                past = o.past_key_values
        else:
            o = model(input_ids=torch.tensor([input_ids]), past_key_values=None,
                      use_cache=True, output_hidden_states=True)
            past = o.past_key_values
        lg = o.logits[:, -1, :]
        logits_sha.append(sha(lg.numpy()))
        nt = int(lg.argmax(-1)); toks.append(nt)
        final_hidden = o.hidden_states[-1][:, -1:, :]
        for _ in range(n - 1):
            o = model(input_ids=torch.tensor([[nt]]), past_key_values=past,
                      use_cache=True, output_hidden_states=True)
            past = o.past_key_values
            lg = o.logits[:, -1, :]
            logits_sha.append(sha(lg.numpy()))
            nt = int(lg.argmax(-1)); toks.append(nt)
            final_hidden = o.hidden_states[-1]
    kv_len = past[0][0].shape[-2] if not hasattr(past, "get_seq_length") \
        else past.get_seq_length()
    return {"tokens": toks, "logits_step_sha256": logits_sha,
            "final_hidden_sha256": sha(final_hidden.numpy()),
            "final_hidden_shape": list(final_hidden.shape),
            "kv_seqlen": int(kv_len)}


if __name__ == "__main__":
    man = json.load(open(MAN))
    cases = [c for c in man["cases"] if c["layout"] == "Q8"]
    model = build()
    OUT = {"schema": "f_a11_9.host_reference_validation.v1", "cases": []}
    for c in cases:
        got = generate(model, c["input_ids"], n=16)
        rec = {
            "prompt": c["prompt"],
            "tokens_match": got["tokens"] == c["tokens"],
            "tokens_got": got["tokens"], "tokens_expected": c["tokens"],
            "kv_seqlen_got": got["kv_seqlen"],
            "kv_seqlen_expected": c["kv_seqlen"],
            "kv_seqlen_match": got["kv_seqlen"] == c["kv_seqlen"],
            "final_hidden_sha256_got": got["final_hidden_sha256"],
            "final_hidden_sha256_expected": c["final_hidden_sha256"],
            "final_hidden_sha256_match":
                got["final_hidden_sha256"] == c["final_hidden_sha256"],
            "final_hidden_shape_got": got["final_hidden_shape"],
            "logits_step_sha256_matches": sum(
                1 for a, b in zip(got["logits_step_sha256"],
                                  c["logits_step_sha256"]) if a == b),
            "logits_step_count": len(got["logits_step_sha256"]),
        }
        OUT["cases"].append(rec)
        print("%-6s tokens_match=%-5s (%d/16 ids equal)  kv %s/%s  "
              "final_hidden_sha_match=%-5s  logits_sha %d/16" % (
                  c["prompt"], rec["tokens_match"],
                  sum(1 for a, b in zip(got["tokens"], c["tokens"]) if a == b),
                  rec["kv_seqlen_got"], rec["kv_seqlen_expected"],
                  rec["final_hidden_sha256_match"],
                  rec["logits_step_sha256_matches"]), flush=True)
    Path("/tmp/a119_hostref_out.json").write_text(json.dumps(OUT, indent=2) + "\n")
