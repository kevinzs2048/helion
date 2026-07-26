"""Regenerate the committed Phase F-A6 real-material fixture (full GPT-2 layer-0
block decode: ln_1 -> attention -> ln_2 -> MLP).

Run (in a torch + transformers environment with the cached GPT-2 checkpoint):
``python test/qualcomm_f_a6_fixtures/generate.py``

Why a committed fixture: the F-A6.3 full-block residency driver runs the REAL
GPT-2 layer-0 M=1 block subsegment through the frozen 21-invoke order

    528 527  520 514 521 522 523 524 526 525 514 519  528 527  513 514 515 516 517 514 519

but the driver's tests must run anywhere -- including CI without transformers or
the checkpoint on disk. So the block material is materialized ONCE here and
committed as opaque bytes:

* ``x0.bin``           -- the block input row fp32[1,768] (ln_1 pre-hook input,
                          position 6). The ONLY in-window H2D (3072B); serves BOTH
                          ln_1 (528 #1) input AND the attention residual (519 #1).
* ``ln1_gamma.bin`` / ``ln1_beta.bin`` -- ln_1 weight/bias fp32[768] (528 #1).
* ``ln2_gamma.bin`` / ``ln2_beta.bin`` -- ln_2 weight/bias fp32[768] (528 #2).
* ``cattn_blob.bin`` / ``cattn_bias.bin`` -- c_attn weight blob + bias (520,514).
* ``acproj_blob.bin`` / ``acproj_bias.bin`` -- ATTENTION c_proj blob + bias (525,514).
* ``cfc_blob.bin`` / ``cfc_bias.bin``   -- MLP c_fc weight blob + bias (513,514).
* ``mcproj_blob.bin`` / ``mcproj_bias.bin`` -- MLP c_proj blob + bias (517,514).
* ``k_slab_init.bin`` / ``v_slab_init.bin`` -- the two SEPARATE fp32[16,12,64] KV
                          slabs (past 6 rows + zeros), each H2D'd once out of
                          window; mode 521 appends the decode row.

All bytes are reproduced by
``resident_full_block_ref.generate_full_block_material_and_goldens`` from the
cached checkpoint (openai-community/gpt2 rev 607a30d7). The block reproduces its
OWN goldens from A's checkpoint -- no Worker-B branch dependency. The manifest's
file SHAs are the frozen fixture identity; the fixture identity test refuses any
drift.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from helion._compiler.qualcomm.device import resident_full_block_ref as blkref

_HERE = Path(__file__).resolve().parent

# name -> (return-dict key, dtype) for the operands written as raw bytes.
_F32 = np.float32
_I8 = np.int8
_FILES: tuple[tuple[str, str, type], ...] = (
    ("x0", "x0", _F32),
    ("ln1_gamma", "ln1_gamma", _F32),
    ("ln1_beta", "ln1_beta", _F32),
    ("ln2_gamma", "ln2_gamma", _F32),
    ("ln2_beta", "ln2_beta", _F32),
    ("cattn_blob", "cattn_blob", _I8),
    ("cattn_bias", "cattn_bias", _F32),
    ("acproj_blob", "acproj_blob", _I8),
    ("acproj_bias", "acproj_bias", _F32),
    ("cfc_blob", "cfc_blob", _I8),
    ("cfc_bias", "cfc_bias", _F32),
    ("mcproj_blob", "mcproj_blob", _I8),
    ("mcproj_bias", "mcproj_bias", _F32),
    ("k_slab_init", "k_slab_init", _F32),
    ("v_slab_init", "v_slab_init", _F32),
    # F-A6.5 two-token loop: the position-7 block input (an INDEPENDENT hidden
    # row, NOT t0's block_out). The sole in-window H2D for the SECOND decode
    # token (3072B); serves BOTH ln_1 (528 #1) input AND the attention residual
    # (519 #1) for t1. The 15 rows above are byte-identical to the single-token
    # F-A6 fixture (same checkpoint/prompt/position-6 row); this row is additive.
    ("x0_t1", "x0_t1", _F32),
)

# F-A6.6 cross-layer: layer-1's own weights / LN params / KV past, so the
# cross-layer runner can run the frozen 21-invoke chain a SECOND time for
# layer-1. layer-1's x0 is NOT a fixture byte -- it is layer-0's device
# ``block_out`` threaded across the seam (no H2D), so there is no ``l1_x0.bin``.
# The 15 layer-0 operands above are byte-identical between the two-token and the
# cross-layer generators (same checkpoint / prompt / position-6 row), so only the
# ``l1_*`` operands are additive.
_L1_FILES: tuple[tuple[str, str, type], ...] = (
    ("l1_ln1_gamma", "l1_ln1_gamma", _F32),
    ("l1_ln1_beta", "l1_ln1_beta", _F32),
    ("l1_ln2_gamma", "l1_ln2_gamma", _F32),
    ("l1_ln2_beta", "l1_ln2_beta", _F32),
    ("l1_cattn_blob", "l1_cattn_blob", _I8),
    ("l1_cattn_bias", "l1_cattn_bias", _F32),
    ("l1_acproj_blob", "l1_acproj_blob", _I8),
    ("l1_acproj_bias", "l1_acproj_bias", _F32),
    ("l1_cfc_blob", "l1_cfc_blob", _I8),
    ("l1_cfc_bias", "l1_cfc_bias", _F32),
    ("l1_mcproj_blob", "l1_mcproj_blob", _I8),
    ("l1_mcproj_bias", "l1_mcproj_bias", _F32),
    ("l1_k_slab_init", "l1_k_slab_init", _F32),
    ("l1_v_slab_init", "l1_v_slab_init", _F32),
)


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _to_bytes(val, dtype: type) -> bytes:
    if isinstance(val, (bytes, bytearray, memoryview)):
        return bytes(val)
    return np.ascontiguousarray(val, dtype=dtype).tobytes()


def main() -> None:
    r = blkref.generate_two_token_material_and_goldens()
    # F-A6.6 cross-layer: layer-1 material + per-layer goldens. Its layer-0
    # operands are byte-identical to ``r`` (asserted below) -- only the ``l1_*``
    # operands + the L1 goldens are additive.
    x = blkref.generate_cross_layer_material_and_goldens()

    written: list[str] = []
    for fname, key, dtype in _FILES:
        (_HERE / f"{fname}.bin").write_bytes(_to_bytes(r[key], dtype))
        written.append(fname)

    # The 15 layer-0 operands the cross-layer generator returns MUST byte-match
    # the committed two-token operands (same checkpoint / prompt / position).
    for fname, key, dtype in _FILES:
        if key == "x0_t1":
            continue  # two-token-only, absent from the cross-layer material.
        assert _to_bytes(r[key], dtype) == _to_bytes(x[key], dtype), (
            f"cross-layer layer-0 operand {key!r} drifted from two-token")

    l1_written: list[str] = []
    for fname, key, dtype in _L1_FILES:
        (_HERE / f"{fname}.bin").write_bytes(_to_bytes(x[key], dtype))
        l1_written.append(fname)

    all_written = written + l1_written
    sha256_file = {n: _sha_file(_HERE / f"{n}.bin") for n in all_written}
    nbytes = {n: (_HERE / f"{n}.bin").stat().st_size for n in all_written}
    goldens = {k: r["sha256"][k] for k in ("x0", "ln1_out", "ln2_out",
                                           "attn_out", "block_out")}
    goldens["x0_t1"] = r["sha256"]["x0_t1"]
    # F-A6.5 token-1 goldens (t1 sub-dict). These bind Worker-B's frozen F-B7.6
    # two-token material: block_out 6f0ea2b6, attn_out 1f358dea.
    goldens_t1 = {k: r["t1_sha256"][k] for k in ("ln1_out", "ln2_out",
                                                 "attn_out", "block_out")}
    # F-A6.6 cross-layer goldens: layer-0 reproduces the frozen single-token
    # anchors; layer-1 lands the B-derived F-B7.7 goldens. The cross-layer alias
    # (l1_x0 == l0_block_out bytes) and the negative control (device != pure-HF)
    # are recorded so the fixture identity test can pin them.
    goldens_cross_layer = {
        "l0_block_out": x["l0_sha256"]["block_out"],
        "l0_attn_out": x["l0_sha256"]["attn_out"],
        "l1_block_out": x["l1_sha256"]["block_out"],
        "l1_attn_out": x["l1_sha256"]["attn_out"],
        "l1_ln1_out": x["l1_sha256"]["ln1_out"],
        "l1_ln2_out": x["l1_sha256"]["ln2_out"],
        "l1_x0": x["x0_l1_sha"],
        "l1_x0_hf": x["x0_l1_hf_sha"],
        "cross_layer_alias": x["cross_layer_alias"],
        "device_layer1_input_ne_pure_hf": x["device_layer1_input_ne_pure_hf"],
    }

    manifest = {
        "note": (
            "Phase F-A6 real GPT-2 layer-0 M=1 full-block decode material "
            "(ln_1 -> attention -> ln_2 -> MLP) for the full-block residency "
            "chain. Bytes are opaque; reconstructible via generate.py "
            "(resident_full_block_ref.generate_full_block_material_and_goldens) "
            "from the cached checkpoint. x0 is the sole in-window H2D (3072B) "
            "and serves BOTH ln_1 input AND the attention residual. K/V initial "
            "slabs are two SEPARATE fp32[16,12,64] storages, H2D'd once out of "
            "window; mode 521 appends the decode row."),
        "schema": "phase_f.a6.fixture.v1",
        "model_case": "gpt2.layer0.block",
        "binds_b_freeze": "F-B7 470fc8c9 (single-value M=1 full-block contract)",
        "invoke_order": list(blkref.BLOCK_INVOKE_ORDER),
        "shape": {
            "M": 1,
            "heads": blkref.HEADS,
            "head_dim": blkref.HEAD_DIM,
            "hidden": blkref.HIDDEN,
            "qkv_fanout": blkref.QKV_FANOUT,
            "mlp_inner": blkref.MLP_INNER,
            "cattn": {"K": blkref.HIDDEN, "N": blkref.QKV_FANOUT},
            "acproj": {"K": blkref.HIDDEN, "N": blkref.HIDDEN},
            "cfc": {"K": blkref.HIDDEN, "N": blkref.MLP_INNER},
            "mcproj": {"K": blkref.MLP_INNER, "N": blkref.HIDDEN},
            "kv": {"capacity": blkref.attnref.KV_CAPACITY,
                   "past_len": blkref.PAST_LEN, "append_pos": blkref.APPEND_POS,
                   "row_bytes": 3072, "slab_bytes": 49152,
                   "append_byte_offset": blkref.APPEND_POS * 3072},
            "ln_envelope_bytes": blkref.HIDDEN + 8,
        },
        "layout_name": "LAYOUT_HELION_Q8X4X2_KBLOCK_V1",
        "scale": blkref.SCALE,
        "eps": blkref.LN_EPS,
        "prompt": "The DSP runs the projections.",
        "files": {n: f"{n}.bin" for n in all_written},
        "nbytes": nbytes,
        "sha256_file": sha256_file,
        "goldens_sha256": goldens,
        "goldens_sha256_token1": goldens_t1,
        "goldens_sha256_cross_layer": goldens_cross_layer,
        "greedy_next_token_id": r["greedy_next_token_id"],
        "note_goldens": (
            "Block boundary goldens (x0, ln1_out, ln2_out, attn_out, block_out) "
            "are A's own, reproduced by resident_full_block_ref and cross-checked "
            "by Worker-B in F-B7.1. attn_out e2de6318 and ln1_out afac98b9 match "
            "the accepted F-A5/F-A6.1.1 values."),
        "provenance": {
            "model_id": "openai-community/gpt2",
            "model_revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
            "weight_state_keys": [
                "transformer.h.0.attn.c_attn.weight",
                "transformer.h.0.attn.c_proj.weight",
                "transformer.h.0.mlp.c_fc.weight",
                "transformer.h.0.mlp.c_proj.weight"],
            "ln_state_keys": [
                "transformer.h.0.ln_1.weight", "transformer.h.0.ln_1.bias",
                "transformer.h.0.ln_2.weight", "transformer.h.0.ln_2.bias"],
            "x0_source": (
                "block input, last token (block-0 ln_1 forward_pre_hook, "
                "position 6)"),
            "kv_init_source": (
                "real c_attn forward K/V split, past 6 rows reshaped [6,12,64] "
                "into a zero [16,12,64] slab"),
            "cross_layer": {
                "l1_weight_state_keys": [
                    "transformer.h.1.attn.c_attn.weight",
                    "transformer.h.1.attn.c_proj.weight",
                    "transformer.h.1.mlp.c_fc.weight",
                    "transformer.h.1.mlp.c_proj.weight"],
                "l1_ln_state_keys": [
                    "transformer.h.1.ln_1.weight", "transformer.h.1.ln_1.bias",
                    "transformer.h.1.ln_2.weight", "transformer.h.1.ln_2.bias"],
                "l1_x0_source": (
                    "layer-0 device block_out threaded across the seam (NO "
                    "fixture byte, NO H2D); the negative control l1_x0_hf is the "
                    "block-1 ln_1 forward_pre_hook input at position 6"),
                "l1_kv_init_source": (
                    "real block-1 c_attn forward K/V split, past 6 rows reshaped "
                    "[6,12,64] into its OWN zero [16,12,64] slab"),
            },
        },
    }
    (_HERE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    for name in all_written:
        print(f"{name}.bin", sha256_file[name])
    print("manifest.json", _sha_file(_HERE / "manifest.json"))


if __name__ == "__main__":
    main()
