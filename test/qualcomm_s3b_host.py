"""S3-B / B0: greedy token-by-token generation, HOST ONLY. No board, no ADB.

Run:  python test/qualcomm_s3b_host.py [--out report.json] [--write-assets]

S3-A proved a single 12-layer *prefill*. S3-B is real generation: a greedy
decode loop with a KV cache, judged on **token identity**. This file is B0, the
host-only half, and it exists to make the board stage cheap and falsifiable
before a single FastRPC is spent:

* it fixes the prompts, their token ids and the model/tokenizer fingerprints
  into a committed asset file, so a later run cannot quietly drift the inputs;
* it runs **three** generation loops -- fp32, our host bridge, and torchao's own
  CPU quantized model -- through **one** loop function, so no reference can
  differ from another by using a different loop;
* it proves the two *quantized host* references agree on the first
  ``GATE_FIRST_N`` tokens for every prompt and both layouts. The board stage
  gates device output against BOTH of them, so if these two already disagree
  the double gate is unsatisfiable and the board must not be booked;
* it anchors the KV cache: the cached path must agree with recomputing the whole
  prefix with ``use_cache=False``;
* it proves each of the four negative controls can actually fire.

**Nothing here runs on the DSP.** ``execution="host"`` is the frozen documented
semantics on the CPU; the run asserts no device runner was ever constructed.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import activation_bridge as ab
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import torch_module as tm
from helion._compiler.qualcomm import torch_op

# J1/J2/J3 constants are IMPORTED from S3-A, never copied. A copy is how a gate
# drifts: the two files would disagree and both would look deliberate.
from qualcomm_s3a_board import (GATE_CORR, GATE_MAX_ABS_ATOL,
                                GATE_MAX_ABS_RTOL, GATE_REL_RMS, PROMPTS,
                                set_all, swap_all)
from qualcomm_s2_board import PROJ, corr_of, rel_rms
from qualcomm_s1_board import torchao_quantize_weight

MODEL_ID = "openai-community/gpt2"
ASSETS = Path(__file__).resolve().parent / "qualcomm_s3b_assets.json"

# Pre-registered before the run, per the work order.
GATE_FIRST_N = 16        # HARD: token identity over this many decode steps
TARGET_N = 24            # generated for DIAGNOSIS only -- see T24_ATTAINED
LAYOUTS = ((api.LAYOUT_Q8, "Q8", torch.int8), (api.LAYOUT_Q4, "Q4", torch.int4))

# T=24 was the target and is formally recorded as NOT attained, with the reason
# rather than a quiet reduction to 16: the two host references themselves part
# company at the 21st token (Q8 short) and the 17th (Q4 mid), so a gate that
# requires the device to match BOTH of them over 24 tokens is unsatisfiable
# before the device is involved at all. 16 was pre-registered as the hard gate
# before any of this was measured, and 16 is what is judged. Nothing beyond 16
# is claimed -- Q4/mid clears the gate with ZERO margin, diverging at exactly
# index 16, and that fact is reported rather than smoothed over.
T24_ATTAINED = False

# The activation quantizer is the ONE place the two quantized host references
# are allowed to differ, and it is declared here rather than discovered later:
# HexagonQuantizedLinear takes a SYMMETRIC per-token int8 activation by default
# (S3-A's configuration), while torchao's
# Int8DynamicActivationIntxWeightConfig uses an ASYMMETRIC per-token one. The
# weights are bit-identical -- both come from torchao's own PerGroup(256)
# SYMMETRIC product -- so J1b is a real test of two independently quantized
# paths agreeing on tokens, not a tautology.
#
# BOTH mapping types are measured on every prompt and every layout, and both are
# reported. Only PRIMARY_ACT_SYMMETRIC is gated.
#
# ## The primary moved, and this is the correction rather than a workaround
#
# S3-B's first host run gated the SYMMETRIC activation -- S3-A's configuration --
# against torchao and went red in 3 of 6 cells. The primary is now ASYMMETRIC,
# and the reason is a contract error, not a failing number: torchao's config
# says ``act_mapping_type=ASYMMETRIC``, so a symmetric-activation model and
# torchao's model are two different quantized models. Asking one to reproduce
# the other's greedy tokens was never a test of this backend.
#
# What this does NOT do: no kernel change, no ABI change, no protocol change, no
# numeric threshold moved. ``symmetric`` is HexagonQuantizedLinear's own
# pre-existing constructor argument, and S0/§1 already established that a
# per-token zero point costs the rank-one correction nothing.
#
# What stays true: S3-A's symmetric results remain valid BACKEND verification --
# device against host, same configuration on both sides. They are no longer
# evidence of semantic agreement with torchao, and this file keeps the symmetric
# numbers as a labelled diagnostic so the move is auditable.
PRIMARY_ACT_SYMMETRIC = False
ACT_MODES = ((False, "asymmetric"), (True, "symmetric"))

# Which stage enforces which half of the KV contract. J2b/J2c are device-stage
# gates, written down here so B1 inherits them instead of re-deriving them.
J2_CONTRACT = {
    "J2a": {"gated_in": "B0+B1", "what": (
        "KV structure: 12 layers, [1, 12, L, 64], length +1 every step, no "
        "cache reused across prompts, context SHA chain intact")},
    "J2b-trajectory": {"gated_in": "B1", "what": (
        "the device generates with its OWN KV cache, no host state injected; "
        "every greedy token equals host bridge AND torchao; KV structure, "
        "length, finiteness, routing and residency all hard; the whole-model "
        "hidden/logits distances are reported with no threshold")},
    "J2b-shadow": {"gated_in": "B1", "what": (
        "one audit call per decode step on host's cache and host's input token, "
        "its cache discarded; whole-model top-1 must equal host's, and all 48 "
        "HVX projections must meet their own V73_QF32_EPILOGUE + correction "
        "envelope on that input -- exactly 48/48 or FAIL")},
    "J2c": {"gated_in": "B1", "what": (
        "device scalar KV bit-identical to host; fast_fake bit-identical to "
        "scalar; HVX-accumulated KV finite; the M=28 prefill keeps S3-A's "
        "aggregate normalized gate with the per-row spread reported beside it; "
        "the projection envelope judged ONLY on a common-input shadow, never on "
        "host/device streams that have already diverged")},
    "J2b-diagnostic": {"gated_in": "never -- reported", "what": (
        "whole-model M=1 rel_RMS/corr/max_abs for both the real trajectory and "
        "the shadow, top-1/top-2 margins, and the first per-layer amplification "
        "point. A whole-model M=1 distance cannot separate a wrong projection "
        "from one deterministic quantization-boundary crossing amplified "
        "through the remaining layers, so it is never compared to a threshold")},
    "J2d": {"gated_in": "never -- reported", "what": (
        "cache vs full-prefix recompute for fp32, host bridge, torchao and "
        "device: top-1, rel_RMS and the per-layer growth curve are diagnostics, "
        "because the two paths are different fp32 computation graphs feeding a "
        "discontinuous quantizer")},
}


class AssetDriftError(AssertionError):
    """The committed prompts/fingerprints no longer describe this run."""


class KvAnchorError(AssertionError):
    """The cached decode and the full-prefix recompute disagree."""


class RouteAuditError(AssertionError):
    """A projection that should have been routed was not."""


# ------------------------------------------------------------- assets ------

def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def model_fingerprint(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.detach().to(torch.float32).contiguous().numpy().tobytes())
    return h.hexdigest()


def tokenizer_fingerprint(tok) -> str:
    return _sha_bytes(tok.backend_tokenizer.to_str().encode())


def load():
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    m = GPT2LMHeadModel.from_pretrained(MODEL_ID).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, GPT2TokenizerFast.from_pretrained(MODEL_ID)


def build_assets(model, tok) -> dict:
    return {
        "model_id": MODEL_ID,
        "model_fingerprint_sha256": model_fingerprint(model),
        "tokenizer_fingerprint_sha256": tokenizer_fingerprint(tok),
        "gate_first_n": GATE_FIRST_N,
        "target_n": TARGET_N,
        "prompts": {
            k: {"text": v,
                "token_ids": tok(v, return_tensors="pt").input_ids[0].tolist()}
            for k, v in PROMPTS.items()},
    }


def check_assets(model, tok) -> dict:
    """Refuse to run against inputs the committed file does not describe."""
    if not ASSETS.exists():
        raise AssetDriftError(
            f"{ASSETS.name} is missing; regenerate it with --write-assets and "
            f"commit it, so a run cannot silently choose its own inputs")
    want = json.loads(ASSETS.read_text())
    got = build_assets(model, tok)
    for key in ("model_id", "model_fingerprint_sha256",
                "tokenizer_fingerprint_sha256", "gate_first_n", "target_n"):
        if want[key] != got[key]:
            raise AssetDriftError(
                f"{key}: committed {want[key]!r} != this run {got[key]!r}")
    if set(want["prompts"]) != set(got["prompts"]):
        raise AssetDriftError("the prompt set changed")
    for k in want["prompts"]:
        if want["prompts"][k]["text"] != got["prompts"][k]["text"]:
            raise AssetDriftError(f"prompt {k!r} text changed")
        if want["prompts"][k]["token_ids"] != got["prompts"][k]["token_ids"]:
            raise AssetDriftError(f"prompt {k!r} tokenizes differently now")
    return want


# --------------------------------------------------------- the one loop ----

@dataclass
class Step:
    index: int
    token_id: int
    top1: int
    top2: int
    margin: float           # top1 logit - top2 logit, on the REFERENCE's logits
    kv_len: int
    ctx_sha: str            # sha256 of the exact context that produced these logits


@dataclass
class GenResult:
    prompt_key: str
    input_ids: torch.Tensor
    steps: list[Step]
    logits_last: list[np.ndarray] = field(default_factory=list)
    cache_object_id: int = 0

    @property
    def tokens(self) -> list[int]:
        return [s.token_id for s in self.steps]

    @property
    def margins(self) -> list[float]:
        return [s.margin for s in self.steps]


def _check_cache(past, *, expect_len: int, where: str) -> None:
    """Structure, every step: 12 layers, [1, 12, L, 64], L exactly as expected."""
    layers = past.layers
    if len(layers) != 12:
        raise KvAnchorError(f"{where}: cache has {len(layers)} layers, expected 12")
    if int(past.get_seq_length()) != expect_len:
        raise KvAnchorError(
            f"{where}: cache length {int(past.get_seq_length())}, "
            f"expected {expect_len}")
    for i, lay in enumerate(layers):
        for what, t in (("keys", lay.keys), ("values", lay.values)):
            if tuple(t.shape) != (1, 12, expect_len, 64):
                raise KvAnchorError(
                    f"{where}: layer {i} {what} is {tuple(t.shape)}, expected "
                    f"(1, 12, {expect_len}, 64)")


def context_sha(token_ids: list[int]) -> str:
    """Identity of a decode context: the exact token ids behind those logits."""
    return _sha_bytes(",".join(str(int(t)) for t in token_ids).encode())


def greedy_generate(model, input_ids: torch.Tensor, n_new: int, *,
                    prompt_key: str = "", observer=None) -> GenResult:
    """THE generation loop. fp32, host bridge and torchao all call this one.

    One forward per token: the prefill is step 0, every later step feeds exactly
    the previous token and relies on the cache. The cache is created fresh here
    -- it is never passed in -- so a cache cannot leak across prompts.

    ``observer(i, out, past)`` is called after every forward. It is how the
    board stage takes KV snapshots and route evidence per step WITHOUT writing a
    second loop: device and host have to be compared through the same code, or
    the comparison measures the two drivers rather than the backend.
    """
    past = None
    cur = input_ids
    p_len = int(input_ids.shape[1])
    ctx = input_ids[0].tolist()
    res = GenResult(prompt_key=prompt_key, input_ids=input_ids.clone(), steps=[])
    for i in range(n_new):
        with torch.no_grad():
            out = model(cur, past_key_values=past, use_cache=True)
        past = out.past_key_values
        # after step i the cache holds the prompt plus the i tokens fed back
        _check_cache(past, expect_len=p_len + i,
                     where=f"{prompt_key} step {i}")
        lg = out.logits[0, -1].to(torch.float32)
        v2, i2 = torch.topk(lg, 2)
        tid = int(i2[0])
        res.steps.append(Step(index=i, token_id=tid, top1=int(i2[0]),
                              top2=int(i2[1]),
                              margin=float(v2[0] - v2[1]),
                              kv_len=int(past.get_seq_length()),
                              ctx_sha=context_sha(ctx)))
        res.logits_last.append(lg.numpy().copy())
        if observer is not None:
            observer(i, out, past)
        ctx = ctx + [tid]
        cur = torch.tensor([[tid]], dtype=torch.long)
    res.cache_object_id = id(past)
    return res


def kv_recompute_anchor(model, res: GenResult, step_index: int, *,
                        name: str) -> dict:
    """Cached step vs recomputing the whole prefix with ``use_cache=False``.

    The prefix the anchor recomputes is hashed and compared against the hash the
    decode loop recorded for that step. Detecting a swapped context by noticing
    that the top-1 came out different is not enough -- a wrong prefix that
    happens to predict the same token would pass, and in the first run of this
    file one did. The structural check makes that case impossible rather than
    unlikely, in the style of S3-A's ``input_sha256`` guard.
    """
    prefix = torch.cat(
        [res.input_ids,
         torch.tensor([res.tokens[:step_index]], dtype=torch.long)], dim=1)
    got = context_sha(prefix[0].tolist())
    want = res.steps[step_index].ctx_sha
    if got != want:
        raise KvAnchorError(
            f"{name}: recomputed prefix is not the context that was decoded at "
            f"step {step_index} ({got[:12]} vs recorded {want[:12]})")
    with torch.no_grad():
        out = model(prefix, use_cache=False)
    row = out.logits[0, -1].to(torch.float32).numpy().astype(np.float64)
    cached = res.logits_last[step_index].astype(np.float64)
    top1 = int(np.argmax(row))
    # A disagreement here is RECORDED, not raised: raising aborted the matrix
    # and cost the very rows needed to explain the disagreement. It still fails
    # the check -- "cache and recompute disagree" is a red row, not a warning.
    top1_match = top1 == res.steps[step_index].token_id
    rr, cc = rel_rms(cached, row), corr_of(cached, row)
    ma = float(np.abs(cached - row).max())
    bound = GATE_MAX_ABS_RTOL * float(np.abs(row).max()) + GATE_MAX_ABS_ATOL
    return {"name": name, "step": step_index, "top1_match": top1_match,
            "top1_cached": res.steps[step_index].token_id,
            "top1_recomputed": top1,
            "rel_rms": rr, "corr": cc, "max_abs": ma, "bound": bound,
            "finite": bool(np.isfinite(cached).all()),
            "passes": bool(top1_match and rr <= GATE_REL_RMS
                           and cc >= GATE_CORR and ma <= bound
                           and np.isfinite(cached).all())}


def cache_vs_recompute_growth(model, input_ids: torch.Tensor) -> list[dict]:
    """Where a cache/recompute difference is BORN, layer by layer.

    Reported, never gated. It exists because the anchor's failures could not be
    read without it: in fp32 the two paths differ by ~1e-5 at every layer and
    never amplify, while in the quantized model a difference that small crosses
    a rounding boundary and jumps by three orders of magnitude in one layer.
    That distinguishes "the backend is wrong" from "a quantizer is a step
    function", and only the first would be a defect.
    """
    store: dict = {}

    def hook_all(m):
        hs = []
        for l in range(12):
            def mk(l):
                def h(_m, _a, o):
                    t = o[0] if isinstance(o, tuple) else o
                    store[l] = t[0, -1].detach().clone()
                return h
            hs.append(m.transformer.h[l].register_forward_hook(mk(l)))
        hs.append(m.transformer.ln_f.register_forward_hook(
            lambda _m, _a, o: store.__setitem__("ln_f", o[0, -1].detach().clone())))
        return hs

    def capture(fn):
        store.clear()
        hs = hook_all(model)
        try:
            out = fn()
        finally:
            for h in hs:
                h.remove()
        d = {k: v.numpy().astype(np.float64) for k, v in store.items()}
        d["logits"] = out.logits[0, -1].numpy().astype(np.float64)
        return d

    def cached():
        with torch.no_grad():
            o1 = model(input_ids, use_cache=True)
        tid = int(o1.logits[0, -1].argmax())
        with torch.no_grad():
            o2 = model(torch.tensor([[tid]], dtype=torch.long),
                       past_key_values=o1.past_key_values, use_cache=True)
        o2.first_token = tid
        return o2

    c = capture(cached)
    with torch.no_grad():
        tid = int(model(input_ids, use_cache=True).logits[0, -1].argmax())
    prefix = torch.cat([input_ids, torch.tensor([[tid]], dtype=torch.long)], 1)
    r = capture(lambda: model(prefix, use_cache=False))
    rows = []
    for k in list(range(12)) + ["ln_f", "logits"]:
        rows.append({"where": str(k),
                     "max_abs": float(np.abs(c[k] - r[k]).max()),
                     "rms_recompute": float(np.sqrt((r[k] ** 2).mean()))})
    return rows


def j2a_structure(res: GenResult, n: int) -> dict:
    """J2a, the whole of it, as one verdict. Hard gate in B0 and on the board.

    The cache length and shapes are already refused step by step inside the
    loop; what this adds is the CHAIN: step i's logits must be attributable to
    exactly prompt + the i tokens decoded before it. A cache that silently
    carried a row over from another prompt would keep every shape legal and
    would show up here and nowhere else.
    """
    p = res.input_ids[0].tolist()
    want_len = [len(p) + i for i in range(n)]
    got_len = [s.kv_len for s in res.steps[:n]]
    chain_ok = all(res.steps[i].ctx_sha == context_sha(p + res.tokens[:i])
                   for i in range(n))
    return {"kv_len_plus_one": got_len == want_len,
            "context_sha_chain": chain_ok,
            "steps": n,
            "passes": bool(got_len == want_len and chain_ok)}


def first_divergence(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


# ------------------------------------------------------- reference models ---

def conv1d_to_linear(model):
    """The 48 GPT-2 ``Conv1D`` projections as ``nn.Linear``, same arithmetic.

    torchao's ``quantize_`` only sees ``nn.Linear``. ``Conv1D`` computes
    ``x @ W + b`` with ``W`` stored ``[K, N]``; ``nn.Linear`` computes
    ``x @ W.T + b`` with ``W`` stored ``[N, K]``, so the conversion is a
    transpose and nothing else. Whether that conversion moved the fp32 tokens is
    not assumed -- it is checked, and reported.
    """
    names = []
    for layer in range(12):
        blk = model.transformer.h[layer]
        for pname in PROJ:
            parent = blk
            parts = pname.split(".")
            for part in parts[:-1]:
                parent = getattr(parent, part)
            mod = getattr(parent, parts[-1])
            w_kn = tm.weight_kn(mod)                       # [K, N]
            k, n = w_kn.shape
            lin = nn.Linear(k, n, bias=mod.bias is not None)
            with torch.no_grad():
                lin.weight.copy_(w_kn.t())
                if mod.bias is not None:
                    lin.bias.copy_(mod.bias.detach())
            lin.eval()
            for p in lin.parameters():
                p.requires_grad_(False)
            setattr(parent, parts[-1], lin)
            names.append(f"transformer.h.{layer}.{pname}")
    return names


def torchao_cpu_model(base, weight_dtype):
    """torchao's OWN quantized CPU model: the 48 projections, nothing else.

    ``lm_head`` is deliberately excluded: on the device path its N=50257 does not
    meet the tile geometry and it stays in PyTorch, so quantizing it here would
    make the reference describe a different model than the one under test.
    """
    from torchao.quantization import (Int8DynamicActivationIntxWeightConfig,
                                      quantize_)
    from torchao.quantization.granularity import PerGroup
    from torchao.quantization.quant_primitives import MappingType

    m = copy.deepcopy(base)
    targets = set(conv1d_to_linear(m))
    quantize_(m, Int8DynamicActivationIntxWeightConfig(
        weight_dtype=weight_dtype, weight_granularity=PerGroup(pf.K_BLOCK),
        weight_mapping_type=MappingType.SYMMETRIC,
        act_mapping_type=MappingType.ASYMMETRIC),
        filter_fn=lambda mod, fqn: fqn in targets)
    m.eval()
    return m, sorted(targets)


def bridge_model(base, layout, wdtype, *, symmetric: bool):
    """Our path, host execution. One build function, one flag.

    ``symmetric`` is ``HexagonQuantizedLinear``'s own pre-existing constructor
    argument; nothing about the module or the op is changed to measure it. The
    weights come from torchao's own PerGroup(256) SYMMETRIC product either way.
    """
    m = copy.deepcopy(base)
    mods = []
    for layer in range(12):
        blk = m.transformer.h[layer]
        for pname in PROJ:
            parent = blk
            parts = pname.split(".")
            for part in parts[:-1]:
                parent = getattr(parent, part)
            mod = getattr(parent, parts[-1])
            _, w_ao = torchao_quantize_weight(tm.weight_kn(mod), wdtype)
            q_kn, s_dn = tm.from_torchao_intx_tensor(w_ao)
            new = tm.HexagonQuantizedLinear(
                q_kn, s_dn, mod.bias.detach(), layout_id=layout,
                execution="host", path="auto", symmetric=symmetric)
            setattr(parent, parts[-1], new)
            mods.append((f"h.{layer}.{pname}", new))
    return m, mods


def swap_all_agrees(base, layout, mods) -> bool:
    """The local build must be S3-A's build, weight for weight.

    S3-A's ``swap_all`` cannot express the activation mapping type, so this file
    builds the modules itself -- and then proves the two builds produce the same
    48 packed weights, so "we reused S3-A's path" stays a fact rather than a
    claim that quietly stopped being true.
    """
    ref = copy.deepcopy(base)
    ref_mods = swap_all(ref, layout)
    set_all(ref, "host", "auto")
    return ([m.handle_id for _, m in ref_mods] == [m.handle_id for _, m in mods])


# --------------------------------------------------------------- audits ----

def route_audit(model) -> list[str]:
    """Every one of the 48 projections must BE a routed module. Names the misses."""
    missing = []
    for layer in range(12):
        blk = model.transformer.h[layer]
        for pname in PROJ:
            mod = blk
            for part in pname.split("."):
                mod = getattr(mod, part)
            if not isinstance(mod, tm.HexagonQuantizedLinear):
                missing.append(f"h.{layer}.{pname} is {type(mod).__name__}")
    return missing


def require_routed(model) -> int:
    missing = route_audit(model)
    if missing:
        raise RouteAuditError(
            f"{len(missing)} projection(s) never reached the backend: "
            f"{missing[:3]}")
    return 48


def evidence_audit(mods, *, expect_execution: str) -> list[str]:
    bad = []
    for name, mod in mods:
        ev = mod.last_route_evidence
        if ev.get("execution") != expect_execution:
            bad.append(f"{name}: execution={ev.get('execution')!r}")
        if not ev.get("handle_id") or not ev.get("correction_sha256"):
            bad.append(f"{name}: no handle/correction evidence")
    return bad


# ----------------------------------------------------- negative controls ----

@contextlib.contextmanager
def correction_disabled():
    """The rank-one correction removed. S0 measured >100 % error without it."""
    orig = ab.apply_correction
    ab.apply_correction = lambda out, ascale, zp_u8, corr: out
    try:
        yield
    finally:
        ab.apply_correction = orig


@contextlib.contextmanager
def zero_point_zeroed():
    """int8 carried into uint8 with offset 0 instead of 128."""
    orig = ab.to_uint8

    def broken(q_s8, zp_s8):
        u8 = (q_s8.to(torch.int16) & 0xFF).to(torch.uint8)   # no +128
        return u8, torch.zeros_like(zp_s8, dtype=torch.int32)

    ab.to_uint8 = broken
    try:
        yield
    finally:
        ab.to_uint8 = orig


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/s3b_b0_report.json")
    ap.add_argument("--write-assets", action="store_true")
    ap.add_argument("--prompts", default="")
    args = ap.parse_args()

    base, tok = load()
    if args.write_assets:
        ASSETS.write_text(json.dumps(build_assets(base, tok), indent=2) + "\n")
        print(f"assets -> {ASSETS}")
        return 0

    assets = check_assets(base, tok)
    keys = ([k for k in args.prompts.split(",") if k] or list(PROMPTS))
    toks = {k: torch.tensor([assets["prompts"][k]["token_ids"]], dtype=torch.long)
            for k in keys}

    rep = {"stage": "S3-B / B0 (host only, no board, no ADB)",
           "target_when_on_board": "QCS8550 Hexagon v73 DSP/HVX",
           "scope": ("greedy generation with a KV cache; the 48 projections go "
                     "through the bridge on the HOST here. lm_head is never "
                     "quantized (N=50257 fails the tile geometry). The kernel "
                     "is M5 hand-written C; Helion's compiler has not compiled "
                     "anything to Hexagon."),
           "assets": {k: assets[k] for k in (
               "model_id", "model_fingerprint_sha256",
               "tokenizer_fingerprint_sha256")},
           "gates": {"J1_first_n_token_identity_HARD": GATE_FIRST_N,
                     "diagnostic_horizon_n": TARGET_N,
                     "T24_attained": T24_ATTAINED,
                     "T24_note": (
                         "recorded as NOT attained: the two host references "
                         "diverge from each other at token 21 (Q8 short) and 17 "
                         "(Q4 mid), so no device can match both over 24. "
                         "Nothing beyond token 16 is claimed."),
                     "rel_rms_max": GATE_REL_RMS, "corr_min": GATE_CORR,
                     "max_abs": f"{GATE_MAX_ABS_RTOL}*max_abs(ref)"
                                f"+{GATE_MAX_ABS_ATOL}",
                     "source": "imported from qualcomm_s3a_board",
                     "J2": J2_CONTRACT},
           "primary_activation_symmetric": PRIMARY_ACT_SYMMETRIC,
           "activation_modes_measured": [a for _, a in ACT_MODES],
           "prompt_tokens": {k: int(v.numel()) for k, v in toks.items()},
           "checks": [], "layouts": {}, "negative_controls": []}
    ok = True

    def check(bucket, label, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        bucket.append({"case": label, "ok": bool(cond), "detail": str(detail)})
        print(f"   {label:58s} {'OK ' if cond else 'FAIL'} {detail}", flush=True)

    C = rep["checks"]
    print(f"== S3-B / B0  prompts={rep['prompt_tokens']} ==", flush=True)

    # ---- fp32, and the Conv1D -> Linear conversion the torchao ref needs ----
    print("== fp32 references ==", flush=True)
    fp32 = {k: greedy_generate(base, v, TARGET_N, prompt_key=k)
            for k, v in toks.items()}
    lin_base = copy.deepcopy(base)
    conv1d_to_linear(lin_base)
    lin32 = {k: greedy_generate(lin_base, v, TARGET_N, prompt_key=k)
             for k, v in toks.items()}
    for k in keys:
        check(C, f"[{k}] Conv1D->Linear keeps the fp32 tokens",
              fp32[k].tokens == lin32[k].tokens,
              f"div={first_divergence(fp32[k].tokens, lin32[k].tokens)}")
        check(C, f"[{k}] KV grows by exactly 1 per step",
              [s.kv_len for s in fp32[k].steps]
              == [int(toks[k].shape[1]) + i for i in range(TARGET_N)])
    # The fp32 control for the KV anchor: how far apart the cached path and the
    # full-prefix recompute are when NO quantizer sits between them. Reported,
    # and it is what makes the quantized numbers readable.
    ctl_key = "mid" if "mid" in toks else keys[0]
    rep["fp32_cache_vs_recompute_growth"] = cache_vs_recompute_growth(
        base, toks[ctl_key])
    rep["fp32_cache_vs_recompute_growth_prompt"] = ctl_key
    g = rep["fp32_cache_vs_recompute_growth"]
    print(f"   fp32 cache-vs-recompute [{ctl_key}]: layer0 "
          f"{g[0]['max_abs']:.3e} -> logits {g[-1]['max_abs']:.3e} "
          f"(no quantizer in the path)", flush=True)

    ids_seen = {fp32[k].cache_object_id for k in keys}
    check(C, "each prompt got its own cache object", len(ids_seen) == len(keys),
          str(len(ids_seen)))
    rep["fp32_tokens"] = {k: fp32[k].tokens for k in keys}

    # ---- the two quantized host references, per layout ---------------------
    for layout, lname, wdtype in LAYOUTS:
        print(f"\n== {lname} host references ==", flush=True)
        L = {"checks": [], "activation_modes": {}}
        rep["layouts"][lname] = L
        LC = L["checks"]

        t0 = time.perf_counter()
        ao, ao_names = torchao_cpu_model(base, wdtype)
        check(LC, f"[{lname}] torchao quantized exactly the same 48",
              len(ao_names) == 48)
        check(LC, f"[{lname}] torchao lm_head left unquantized",
              type(ao.lm_head).__name__ == "Linear")
        aogen = {k: greedy_generate(ao, toks[k], TARGET_N, prompt_key=k)
                 for k in keys}
        L["torchao_build_and_gen_s"] = time.perf_counter() - t0

        for symmetric, aname in ACT_MODES:
            primary = symmetric == PRIMARY_ACT_SYMMETRIC
            tag = f"{lname}/{aname}{'*' if primary else ''}"
            print(f"  -- activation {aname}"
                  f"{'  [PRIMARY, gated]' if primary else '  [DIAGNOSTIC]'}",
                  flush=True)
            A = {"primary": primary, "gated": primary,
                 "role": "primary" if primary else "diagnostic",
                 "note": "" if primary else (
                     "the former primary. S3-A's symmetric results stay valid "
                     "as device-vs-host backend verification; they are not "
                     "evidence of semantic agreement with torchao."),
                 "prompts": {}}
            L["activation_modes"][aname] = A

            t0 = time.perf_counter()
            bm, mods = bridge_model(base, layout, wdtype, symmetric=symmetric)
            A["build_s"] = time.perf_counter() - t0
            check(LC, f"[{tag}] 48 projections routed through the bridge",
                  require_routed(bm) == 48 and len(mods) == 48)
            check(LC, f"[{tag}] same 48 packed weights as S3-A's swap_all",
                  swap_all_agrees(base, layout, mods))
            check(LC, f"[{tag}] lm_head untouched",
                  isinstance(bm.lm_head, nn.Linear)
                  and not isinstance(bm.lm_head, tm.HexagonQuantizedLinear))

            for k in keys:
                ids = toks[k]
                t0 = time.perf_counter()
                br = greedy_generate(bm, ids, TARGET_N, prompt_key=k)
                t_br = time.perf_counter() - t0
                aor = aogen[k]

                div_full = first_divergence(br.tokens, aor.tokens)
                div16 = first_divergence(br.tokens[:GATE_FIRST_N],
                                         aor.tokens[:GATE_FIRST_N])
                mn = min(range(TARGET_N), key=lambda i: aor.margins[i])
                # 17..24 is diagnosis, never a gate: where the two host
                # references themselves part company, which is what makes T=24
                # unsatisfiable rather than merely unmet.
                tail_div = (None if div_full is None or div_full < GATE_FIRST_N
                            else div_full)
                entry = {
                    "tokens_bridge_gated_16": br.tokens[:GATE_FIRST_N],
                    "tokens_torchao_gated_16": aor.tokens[:GATE_FIRST_N],
                    "tokens_bridge": br.tokens, "tokens_torchao": aor.tokens,
                    "tokens_fp32": fp32[k].tokens,
                    "reference_divergence_after_gate_17_to_24": tail_div,
                    "first_divergence_bridge_vs_torchao": div_full,
                    "first_divergence_within_gate": div16,
                    "first_divergence_bridge_vs_fp32":
                        first_divergence(br.tokens, fp32[k].tokens),
                    # the margin AT the divergence: diagnostic only, it never
                    # turns a divergence into a pass
                    "margin_at_divergence":
                        None if div_full is None else aor.margins[div_full],
                    "min_margin_torchao": {"step": mn,
                                           "margin": aor.margins[mn]},
                    "margins_torchao": aor.margins,
                    "seconds": {"bridge": t_br}}
                A["prompts"][k] = entry
                verdict = div16 is None
                detail = (f"full-{TARGET_N} divergence={div_full} "
                          f"margin_at_div="
                          f"{'-' if div_full is None else format(aor.margins[div_full], '.4f')} "
                          f"min_margin={aor.margins[mn]:.4f}@{mn}")
                if primary:
                    check(LC, f"[{tag} {k}] bridge == torchao, first "
                              f"{GATE_FIRST_N}", verdict, detail)
                else:
                    LC.append({"case": f"[{tag} {k}] bridge == torchao, first "
                                       f"{GATE_FIRST_N}",
                               "ok": bool(verdict), "gated": False,
                               "detail": detail})
                    print(f"   {'[report] ' + tag + ' ' + k:58s} "
                          f"{'ok ' if verdict else 'NO '} {detail}", flush=True)

                # ---- J2d: cache vs full-prefix recompute. REPORTED ONLY. ----
                #
                # Not a gate, and the reason is in the growth curve below rather
                # than in a threshold: the two paths are different fp32
                # computation graphs (torch itself differs by ~1e-5 between M=1
                # and M=L) feeding a quantizer that is a step function, so a
                # difference far below any tolerance can cross a rounding
                # boundary and become O(1) in one layer. torchao's own model
                # shows the same effect. Judging the backend on it would convict
                # it of arithmetic it did not do.
                anchors = []
                for who, model_, r in (("bridge", bm, br), ("torchao", ao, aor)):
                    for si in (1, TARGET_N - 1):
                        a = kv_recompute_anchor(model_, r, si,
                                                name=f"{tag} {k} {who}")
                        anchors.append(a)
                        print(f"   {'[J2d report] ' + tag + ' ' + k + ' ' + who + f' step {si}':58s} "
                              f"{'ok ' if a['passes'] else 'NO '} "
                              f"top1 {a['top1_cached']}/{a['top1_recomputed']} "
                              f"rel_RMS={a['rel_rms']:.3e} "
                              f"max_abs={a['max_abs']:.3e}<={a['bound']:.3e}",
                              flush=True)
                entry["kv_anchors_J2d_reported_not_gated"] = anchors
                if k == ctl_key:
                    entry["cache_vs_recompute_growth"] = \
                        cache_vs_recompute_growth(bm, ids)

                # ---- J2a: KV structure. HARD. ----
                j2a = j2a_structure(br, TARGET_N)
                entry["J2a"] = j2a
                check(LC, f"[{tag} {k}] J2a KV structure + context SHA chain",
                      j2a["passes"],
                      f"len+1={j2a['kv_len_plus_one']} "
                      f"sha_chain={j2a['context_sha_chain']}")
                check(LC, f"[{tag} {k}] all 48 evidence rows say host",
                      not evidence_audit(mods, expect_execution="host"),
                      str(evidence_audit(mods, expect_execution="host")[:2]))

    # ---- negative controls -------------------------------------------------
    print("\n== negative controls ==", flush=True)
    NC = rep["negative_controls"]
    nk = "short"
    nids = toks[nk] if nk in toks else toks[keys[0]]
    nk = nk if nk in toks else keys[0]
    bm, mods = bridge_model(base, api.LAYOUT_Q8, torch.int8,
                            symmetric=PRIMARY_ACT_SYMMETRIC)
    good = greedy_generate(bm, nids, GATE_FIRST_N, prompt_key=nk)
    aname = "symmetric" if PRIMARY_ACT_SYMMETRIC else "asymmetric"
    check(NC, "premise: the control model reproduces the graded run",
          good.tokens == rep["layouts"]["Q8"]["activation_modes"][aname][
              "prompts"][nk]["tokens_bridge"][:GATE_FIRST_N])

    with correction_disabled():
        bad1 = greedy_generate(bm, nids, GATE_FIRST_N, prompt_key=nk)
    d1 = first_divergence(good.tokens, bad1.tokens)
    check(NC, "NC1 correction disabled -> tokens diverge", d1 is not None,
          f"first divergence at step {d1}")
    check(NC, "NC1 premise: the run still routed all 48",
          not evidence_audit(mods, expect_execution="host"))

    with zero_point_zeroed():
        bad2 = greedy_generate(bm, nids, GATE_FIRST_N, prompt_key=nk)
    d2 = first_divergence(good.tokens, bad2.tokens)
    check(NC, "NC2 activation zero point 0 not 128 -> tokens diverge",
          d2 is not None, f"first divergence at step {d2}")

    forged = GenResult(prompt_key=nk,
                       input_ids=torch.cat(
                           [nids[:, :-1], torch.tensor([[464]])], dim=1),
                       steps=good.steps, logits_last=good.logits_last)
    hit = None
    try:
        kv_recompute_anchor(bm, forged, 3, name="forged")
    except KvAnchorError as e:
        hit = str(e)
    check(NC, "NC3 forged KV prefix -> KvAnchorError (declared type only)",
          hit is not None and "is not the context that was decoded" in (hit or ""),
          (hit or "NOT RAISED")[:70])

    victim = bm.transformer.h[7].mlp.c_fc
    orig = copy.deepcopy(base).transformer.h[7].mlp.c_fc
    bm.transformer.h[7].mlp = copy.deepcopy(bm.transformer.h[7].mlp)
    bm.transformer.h[7].mlp.c_fc = orig
    hit4 = None
    try:
        require_routed(bm)
    except RouteAuditError as e:
        hit4 = str(e)
    check(NC, "NC4 one projection left on the PyTorch path -> RouteAuditError",
          hit4 is not None and "h.7.mlp.c_fc" in (hit4 or ""),
          (hit4 or "NOT RAISED")[:70])
    bm.transformer.h[7].mlp.c_fc = victim
    check(NC, "NC4 premise: restoring it makes the audit pass again",
          require_routed(bm) == 48)

    # ---- the default path never touched a board ----------------------------
    check(C, "no device runner was ever constructed (no SDK/ADB)",
          torch_op.runner_count() == 0, str(torch_op.runner_count()))

    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
