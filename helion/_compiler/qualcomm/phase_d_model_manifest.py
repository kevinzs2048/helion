"""D-A3.2: model-level static-asset manifests for the 48-projection GPT-2 backend.

Publishes, per dtype, the frozen table Worker-B's D-B3.x board judge consumes to
guard weight identity: for each of the 48 supported projections
(``transformer.h.{layer}.{module}``) the static blob / packed-body / wscale / sumw
/ bias sha256, the two device build ids + shared epilogue id, the model
fingerprint, the per-forward counts (48 projections x 2 RPC), the three-layer
execution contract, ``lm_head=host_tail_reference``, and -- for Q4 -- the
``acceptance=blocked`` fact carried through from B's D-B3.0 (Q4_long is NEVER
recorded token-passing until the D-A3.3 numeric contract lands).

The per-module hashes are computed with the SAME helpers ``run_projection_helion_
codegen`` uses (``pdp._sha``, ``pdp._wscale_from_blob``, ``pf.blob_geometry``,
``pf.build_blob``), so a manifest entry is byte-identical to the ``packed_body_
sha256`` / ``wscale_sha256`` / ``sumw_sha256`` the board evidence reports for that
module. B's ``assert_blob_identity`` then rejects any weight swap.

INTERFACE NOTE for Worker-B: the 12 layers of a given module type have DISTINCT
weights, so this table has 48 distinct entries keyed by the FULL module name
(``transformer.h.{layer}.{module}``), not 4 keyed by type. B's board weight-swap
guard must look up by (layer, module) -- the projection evidence carries both
``layer`` and ``module``. (B's ``assert_blob_identity`` currently keys by the short
``module`` name; that placeholder must key on the full name against this table.)

The static-asset core (``module_static_hashes`` / ``emit_model_manifest``) is
numpy-only and importable. The weight source (``generate_and_write``) loads real
GPT-2 and torchao and is run once to freeze the JSON artifacts.
"""

from __future__ import annotations

import numpy as np

from . import pack_format as pf
from . import phase_d_model as pdm
from . import phase_d_projection as pdp

SCHEMA_ID = "phase_d.gpt2_model_manifest.v1"
MODEL_ID = "openai-community/gpt2"
_LAYOUT_OF = {"q8": pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1,
              "q4": pf.LAYOUT_HELION_Q4X4X2_KBLOCK_V1}
K_BLOCK = 256


def full_module_name(layer: int, module: str) -> str:
    if module not in pdm.PROJECTIONS_PER_LAYER:
        raise ValueError(f"{module!r} is not one of the 48 projections")
    return f"transformer.h.{layer}.{module}"


def module_static_hashes(w_logical: np.ndarray, wscale: np.ndarray,
                         bias: np.ndarray, dtype: str) -> dict:
    """Build the HPK1 blob for one projection's static weights and return the
    exact section sha256s the board evidence reports (plus the bias hash).

    ``w_logical`` int8-range [K,N] logical weights; ``wscale`` fp32 [D,N] scale;
    ``bias`` fp32 [N]. Hashes are computed via the SAME helpers as
    ``run_projection_helion_codegen`` so a manifest entry == device evidence.
    """
    if dtype not in _LAYOUT_OF:
        raise ValueError(f"dtype must be q8/q4, got {dtype!r}")
    import torch
    layout_id = _LAYOUT_OF[dtype]
    k, n = w_logical.shape
    d = k // K_BLOCK
    blob = bytes(pf.build_blob(torch.from_numpy(np.ascontiguousarray(w_logical)),
                               torch.from_numpy(np.ascontiguousarray(wscale)),
                               layout_id=layout_id))
    geo = pf.blob_geometry(layout_id, k, n)
    body = blob[geo.packed_off:geo.packed_off + geo.packed_bytes]
    sumw_bytes = blob[geo.sumw_off:geo.sumw_off + geo.sumw_bytes]
    wscale_from_blob = pdp._wscale_from_blob(blob, k, n, layout_id)
    return {
        "K": int(k), "N": int(n), "D": int(d),
        "input_blob_sha256": pdp._sha(blob),
        "packed_body_sha256": pdp._sha(bytes(body)),
        "wscale_sha256": pdp._sha(np.ascontiguousarray(wscale_from_blob).tobytes()),
        "sumw_sha256": pdp._sha(bytes(sumw_bytes)),
        "bias_sha256": pdp._sha(np.ascontiguousarray(bias, np.float32).tobytes()),
        "blob_total_bytes": len(blob),
    }


def emit_model_manifest(dtype: str, module_assets: dict[str, dict], *,
                        model_state_sha256: str, compiler_commit: str,
                        q4_acceptance: str = "blocked") -> dict:
    """Assemble the ``phase_d.gpt2_model_manifest.v1`` manifest for one dtype.

    ``module_assets`` maps the FULL module name (transformer.h.L.module) to the
    ``module_static_hashes`` dict for that projection. Exactly 48 entries.
    """
    dt = dtype.lower()
    if dt not in ("q8", "q4"):
        raise ValueError(f"dtype must be q8/q4, got {dtype!r}")
    ident = pdm.artifact_identity_table(dt)
    # 48 entries, each present, shape matching the frozen module table
    expected = {full_module_name(li, mod)
                for li in range(pdm.N_LAYERS)
                for mod in pdm.PROJECTIONS_PER_LAYER}
    if set(module_assets) != expected:
        missing = sorted(expected - set(module_assets))
        extra = sorted(set(module_assets) - expected)
        raise ValueError(f"module_assets must be exactly the 48 projections; "
                         f"missing={missing[:3]} extra={extra[:3]}")
    modules = {}
    for li in range(pdm.N_LAYERS):
        for mod in pdm.PROJECTIONS_PER_LAYER:
            fn = full_module_name(li, mod)
            k, n = pdm.PROJECTION_SHAPE[mod]
            a = module_assets[fn]
            if (a["K"], a["N"]) != (k, n):
                raise ValueError(f"{fn}: (K,N)=({a['K']},{a['N']}) != frozen "
                                 f"{(k, n)}")
            modules[fn] = {"layer": li, "module": mod, **a}

    manifest = {
        "schema": SCHEMA_ID,
        "backend": "helion_codegen",
        "source_origin": "helion_codegen",
        "dtype": dt,
        "model_id": MODEL_ID,
        "model_state_sha256": model_state_sha256,
        "compiler_commit": compiler_commit,
        "handoff_ref": "9627841e",
        "n_projections_per_forward": pdm.N_PROJECTIONS,   # 48
        "rpc_total_per_projection": 2,
        "rpc_order": ["corrected_integer_partial", "scalar_fp32_epilogue"],
        # counts contract (per prompt, per dtype) -- B-audited (handoff sec.13)
        "counts": {
            "forwards_per_prompt": 16,
            "projections_per_forward": pdm.N_PROJECTIONS,
            "proj_calls_per_prompt": pdm.N_PROJECTIONS * 16,          # 768
            "rpc_per_prompt_device": pdm.N_PROJECTIONS * 16 * 2,      # 1536
            "kv_seqlen_formula": "prompt_len + 15",
        },
        # frozen artifact identity (handoff sec.12)
        "artifact_identity": {
            "partial_build_id": ident["rows"][pdm.PROJECTIONS_PER_LAYER[0]]
            ["partial_build_id"],
            "partial_symbol": pdm.CORRECTED_PARTIAL_SYMBOL[dt],
            "epilogue_build_id": pdm.EPILOGUE_BUILD_ID,
            "epilogue_symbol": pdm.EPILOGUE_SYMBOL,
            "sumw_semantics": "logical_int4" if dt == "q4" else "logical_int8",
            "weight_midpoint_correction": dt == "q4",
        },
        # three-layer execution contract the board evidence must satisfy
        "execution_contract": {
            "gate": "device",
            "fields": ["execution", "partial_execution", "epilogue_execution"],
            "rule": "top == device AND partial == device AND epilogue == device; "
                    "top is 'mixed' (rejected) unless partial == epilogue",
        },
        "correction_owner": "partial_kernel",
        "bias_executed_on": "host",
        "bias_after_epilogue": True,
        "lm_head": {"module": "lm_head", "K": 768, "N": 50257,
                    "status": "host_tail_reference", "compiler": False,
                    "execution": "host",
                    "reason": "N=50257 not a multiple of 64 (tail 17); NOT one of "
                              "the 48"},
        "modules": modules,
    }
    if dt == "q4":
        # carried from B D-B3.0: Q4_long is a genuine fp32 near-tie, blocked until
        # the D-A3.3 numeric contract lands. NEVER recorded token-passing here.
        manifest["acceptance"] = {
            "Q4_short": "passing", "Q4_mid": "passing", "Q4_long": q4_acceptance,
            "policy": "Q4_long acceptance=blocked; static assets/build ids are "
                      "frozen and board-runnable for host/manifest precheck, but "
                      "the three-prompt token gate is NOT satisfied for long until "
                      "D-A3.3 delivers a torchao-compatible numeric contract.",
        }
    else:
        manifest["acceptance"] = {"Q8_short": "passing", "Q8_mid": "passing",
                                  "Q8_long": "passing"}
    return manifest


# --------------------------------------------------------------------------
# Weight source: loads real GPT-2 + torchao, quantizes all 48 projections per
# dtype, and writes the two frozen manifest JSONs. Run once to freeze.
# --------------------------------------------------------------------------
def _model_state_sha256(model) -> str:
    import hashlib
    import torch
    h = hashlib.sha256()
    sd = model.state_dict()
    for name in sorted(sd):
        t = sd[name].detach().to(torch.float32).contiguous()
        h.update(name.encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _quantize_weight(torch, w_kn, layout: str):
    """torchao symmetric per-group(256) weight quant -> (w_logical[K,N] int,
    wscale[D,N] fp32). SAME config as B's bridge and torchao's own model, so the
    static weights this manifest hashes match what the board executes."""
    from torchao.quantization import (Int8DynamicActivationIntxWeightConfig,
                                       quantize_)
    from torchao.quantization.granularity import PerGroup
    from torchao.quantization.quant_primitives import MappingType
    wd = torch.int8 if layout == "Q8" else torch.int4
    k, n = w_kn.shape
    lin = torch.nn.Linear(k, n, bias=False)
    with torch.no_grad():
        lin.weight.copy_(w_kn.t())
    holder = torch.nn.Sequential(lin)
    quantize_(holder, Int8DynamicActivationIntxWeightConfig(
        weight_dtype=wd, weight_granularity=PerGroup(K_BLOCK),
        weight_mapping_type=MappingType.SYMMETRIC,
        act_mapping_type=MappingType.ASYMMETRIC))
    qw = holder[0].weight
    w_logical = qw.qdata.detach().to(torch.int64).t().contiguous().numpy()
    wscale = qw.scale.detach().t().contiguous().to(torch.float32).numpy()
    return w_logical.astype(np.int8), wscale.astype(np.float32)


def generate_and_write(out_dir: str, *, compiler_commit: str) -> dict:
    """Load real GPT-2, quantize the 48 projections for Q8 and Q4, compute the
    static-asset hashes, and write both manifest JSONs. Returns {dtype: path}."""
    import json
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from transformers import GPT2LMHeadModel

    model = GPT2LMHeadModel.from_pretrained(MODEL_ID).eval()
    state_sha = _model_state_sha256(model)

    # gather the raw [K,N] weight + bias for each of the 48 projections
    raw = {}
    for li, blk in enumerate(model.transformer.h):
        for mod, parent, attr in (
                ("attn.c_attn", blk.attn, "c_attn"),
                ("attn.c_proj", blk.attn, "c_proj"),
                ("mlp.c_fc", blk.mlp, "c_fc"),
                ("mlp.c_proj", blk.mlp, "c_proj")):
            conv = getattr(parent, attr)
            raw[full_module_name(li, mod)] = (
                conv.weight.detach().contiguous(),                 # [K,N]
                conv.bias.detach().to(torch.float32).numpy())      # [N]

    os.makedirs(out_dir, exist_ok=True)
    written = {}
    for dtype, layout in (("q8", "Q8"), ("q4", "Q4")):
        assets = {}
        for fn, (w_kn, bias) in raw.items():
            w_logical, wscale = _quantize_weight(torch, w_kn, layout)
            assets[fn] = module_static_hashes(w_logical, wscale, bias, dtype)
        manifest = emit_model_manifest(
            dtype, assets, model_state_sha256=state_sha,
            compiler_commit=compiler_commit)
        path = os.path.join(out_dir, f"{layout}_model_manifest.json")
        with open(path, "w") as f:
            json.dump(manifest, f, indent=1, sort_keys=True)
        written[dtype] = path
    return written
