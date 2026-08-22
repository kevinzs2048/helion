"""Local-only production bootstrap for the resident GPT-2 text engine."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Final

from helion._compiler.qualcomm import resident_gpt2_model
from helion._compiler.qualcomm.resident_gpt2_api import ResidentGPT2TextEngine
from helion._compiler.qualcomm.resident_gpt2_generation import (
    ResidentGPT2GenerationError,
)
from helion._compiler.qualcomm.resident_gpt2_generation import (
    build_resident_gpt2_q8_generation_model,
)
from helion._compiler.qualcomm.resident_gpt2_text import (
    load_pinned_local_gpt2_tokenizer,
)


RESIDENT_GPT2_LOCAL_BOOTSTRAP_CONTRACT_ID: Final = (
    "helion.qualcomm.resident_gpt2_local_snapshot_bootstrap.v1"
)
Q8_MODEL_MANIFEST_SHA256: Final = (
    "4ae4e58bcd19085ad738f38af476014e4d8e66b15a706ca5f76b7b73962ea8a0"
)
_Q8_MODEL_MANIFEST_PATH: Final = (
    Path(__file__).resolve().parent
    / "phase_d_model_manifests/Q8_model_manifest.json"
)


def _authenticated_q8_model_manifest() -> bytes:
    path = _Q8_MODEL_MANIFEST_PATH
    if not path.is_file() or path.is_symlink():
        raise ResidentGPT2GenerationError(
            "packaged Q8 model manifest is not a regular file"
        )
    try:
        content = path.read_bytes()
    except OSError as error:
        raise ResidentGPT2GenerationError(
            "packaged Q8 model manifest could not be read"
        ) from error
    if hashlib.sha256(content).hexdigest() != Q8_MODEL_MANIFEST_SHA256:
        raise ResidentGPT2GenerationError(
            "packaged Q8 model manifest SHA-256 mismatch"
        )
    return content


def _gpt2_lm_head_model_class() -> type:
    from transformers import GPT2LMHeadModel

    return GPT2LMHeadModel


def create_resident_gpt2_text_engine_from_local_snapshot(
    snapshot_directory: str | Path,
    *,
    runner: object | None = None,
) -> ResidentGPT2TextEngine:
    """Build a complete engine from one authenticated, local-only snapshot."""

    tokenizer = load_pinned_local_gpt2_tokenizer(snapshot_directory)
    manifest_json = _authenticated_q8_model_manifest()
    model_class = _gpt2_lm_head_model_class()
    import torch

    loaded = model_class.from_pretrained(
        Path(snapshot_directory),
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        dtype=torch.float32,
    )
    if type(loaded) is not model_class or loaded.eval() is not loaded:
        raise ResidentGPT2GenerationError(
            "local snapshot did not produce an exact evaluated GPT-2 model"
        )
    state = loaded.state_dict()
    assets = resident_gpt2_model.build_resident_gpt2_q8_assets(
        state.items(),
        manifest_json,
    )
    bound_model = build_resident_gpt2_q8_generation_model(
        assets,
        state.items(),
    )
    return ResidentGPT2TextEngine(
        bound_model,
        tokenizer,
        runner=runner,
    )


__all__ = (
    "Q8_MODEL_MANIFEST_SHA256",
    "RESIDENT_GPT2_LOCAL_BOOTSTRAP_CONTRACT_ID",
    "create_resident_gpt2_text_engine_from_local_snapshot",
)
