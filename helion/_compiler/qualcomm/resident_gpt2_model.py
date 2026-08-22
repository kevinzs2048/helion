"""Static model-input contracts for the resident GPT-2 Q8 owner.

This module validates borrowed GPT-2 124M state tensors and the legacy Phase-D
Q8 manifest strictly as static-asset inputs.  It does not load a model, perform
generation, select a runtime route, or make device-evidence claims.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import metadata
from types import MappingProxyType
from typing import Any

import numpy as np
import torch

from . import pack_format as pf
from . import quantized_api as api
from .resident_gpt2 import GPT2_HIDDEN_SIZE
from .resident_gpt2 import GPT2_LAYERNORM_ORDER
from .resident_gpt2 import GPT2_Q8_PROJECTION_ORDER
from .resident_gpt2 import GPT2LayerNorm
from .resident_gpt2 import GPT2Q8Projection
from .resident_gpt2 import ResidentGPT2Q8Request
from .resident_gpt2 import ResidentGPT2I129SessionModel


MODEL_ID = "openai-community/gpt2"
MANIFEST_SCHEMA = "phase_d.gpt2_model_manifest.v1"
MANIFEST_SCOPE = "static_asset_hashes_only"
Q8_QUANTIZATION_CONTRACT_ID = (
    "torchao.int8_dynamic_activation.int8_weight.per_group_256."
    "symmetric_weight.asymmetric_activation.v1"
)

_TORCHAO_DISTRIBUTION_VERSION = metadata.version("torchao")

_HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_TIED_NAMES = frozenset(
    {"transformer.wte.weight", "lm_head.weight"}
)
_PROJECTION_SPECS = (
    ("attn.c_attn", 768, 2304),
    ("attn.c_proj", 768, 768),
    ("mlp.c_fc", 768, 3072),
    ("mlp.c_proj", 3072, 768),
)
_PROJECTION_GEOMETRY = MappingProxyType(
    {
        f"transformer.h.{layer}.{suffix}": (k, n)
        for layer in range(12)
        for suffix, k, n in _PROJECTION_SPECS
    }
)


def _state_shapes() -> MappingProxyType[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        "transformer.wte.weight": (50257, GPT2_HIDDEN_SIZE),
        "transformer.wpe.weight": (1024, GPT2_HIDDEN_SIZE),
    }
    for layer in range(12):
        prefix = f"transformer.h.{layer}"
        shapes[f"{prefix}.ln_1.weight"] = (GPT2_HIDDEN_SIZE,)
        shapes[f"{prefix}.ln_1.bias"] = (GPT2_HIDDEN_SIZE,)
        for suffix, k, n in _PROJECTION_SPECS[:2]:
            shapes[f"{prefix}.{suffix}.weight"] = (k, n)
            shapes[f"{prefix}.{suffix}.bias"] = (n,)
        shapes[f"{prefix}.ln_2.weight"] = (GPT2_HIDDEN_SIZE,)
        shapes[f"{prefix}.ln_2.bias"] = (GPT2_HIDDEN_SIZE,)
        for suffix, k, n in _PROJECTION_SPECS[2:]:
            shapes[f"{prefix}.{suffix}.weight"] = (k, n)
            shapes[f"{prefix}.{suffix}.bias"] = (n,)
    shapes["transformer.ln_f.weight"] = (GPT2_HIDDEN_SIZE,)
    shapes["transformer.ln_f.bias"] = (GPT2_HIDDEN_SIZE,)
    shapes["lm_head.weight"] = (50257, GPT2_HIDDEN_SIZE)
    if len(shapes) != 149:
        raise AssertionError(f"internal GPT-2 state schema has {len(shapes)} keys")
    return MappingProxyType(shapes)


GPT2_STATE_SHAPES = _state_shapes()

_MANIFEST_TOP_KEYS = frozenset(
    {
        "acceptance",
        "artifact_identity",
        "backend",
        "bias_after_epilogue",
        "bias_executed_on",
        "compiler_commit",
        "correction_owner",
        "counts",
        "dtype",
        "execution_contract",
        "handoff_ref",
        "lm_head",
        "model_id",
        "model_state_sha256",
        "modules",
        "n_projections_per_forward",
        "rpc_order",
        "rpc_total_per_projection",
        "schema",
        "source_origin",
    }
)
_MANIFEST_MODULE_KEYS = frozenset(
    {
        "D",
        "K",
        "N",
        "bias_sha256",
        "blob_total_bytes",
        "input_blob_sha256",
        "layer",
        "module",
        "packed_body_sha256",
        "sumw_sha256",
        "wscale_sha256",
    }
)
_LEGACY_SCHEMA_FACTS = MappingProxyType(
    {
        "acceptance": {
            "Q8_long": "passing",
            "Q8_mid": "passing",
            "Q8_short": "passing",
        },
        "artifact_identity": {
            "epilogue_build_id": "1bad9fa393cb3975518b883bdeae6a6e",
            "epilogue_symbol": (
                "_hexkl_q8_epilogue_helion_q8_scalar_epilogue"
            ),
            "partial_build_id": "e654b0ccb69d8b9e303d31b69e49404c",
            "partial_symbol": "_hexkl_q8_corrected_partial_slow",
            "sumw_semantics": "logical_int8",
            "weight_midpoint_correction": False,
        },
        "bias_after_epilogue": True,
        "bias_executed_on": "host",
        "compiler_commit": "9627841e",
        "correction_owner": "partial_kernel",
        "counts": {
            "forwards_per_prompt": 16,
            "kv_seqlen_formula": "prompt_len + 15",
            "proj_calls_per_prompt": 768,
            "projections_per_forward": 48,
            "rpc_per_prompt_device": 1536,
        },
        "execution_contract": {
            "fields": [
                "execution",
                "partial_execution",
                "epilogue_execution",
            ],
            "gate": "device",
            "rule": (
                "top == device AND partial == device AND epilogue == device; "
                "top is 'mixed' (rejected) unless partial == epilogue"
            ),
        },
        "handoff_ref": "9627841e",
        "lm_head": {
            "K": 768,
            "N": 50257,
            "compiler": False,
            "execution": "host",
            "module": "lm_head",
            "reason": (
                "N=50257 not a multiple of 64 (tail 17); NOT one of the 48"
            ),
            "status": "host_tail_reference",
        },
        "rpc_order": [
            "corrected_integer_partial",
            "scalar_fp32_epilogue",
        ],
        "rpc_total_per_projection": 2,
    }
)


class ResidentGPT2ModelError(ValueError):
    """A host-side GPT-2 state, manifest, or immutable-asset violation."""


if (
    type(_TORCHAO_DISTRIBUTION_VERSION) is not str
    or not _TORCHAO_DISTRIBUTION_VERSION
):
    raise ResidentGPT2ModelError(
        "torchao distribution version must be a non-empty exact string"
    )


@dataclass(frozen=True)
class _ManifestProjection:
    name: str
    layer: int
    module: str
    k: int
    n: int
    d: int
    input_blob_sha256: str
    packed_body_sha256: str
    wscale_sha256: str
    sumw_sha256: str
    bias_sha256: str
    blob_total_bytes: int


@dataclass(frozen=True)
class _StaticManifest:
    model_id: str
    model_state_sha256: str
    manifest_sha256: str
    modules: tuple[_ManifestProjection, ...]
    manifest_scope: str = MANIFEST_SCOPE


@dataclass(frozen=True)
class _StateContentObservation:
    model_state_sha256: str
    tensor_sha256: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "tensor_sha256",
            MappingProxyType(dict(self.tensor_sha256)),
        )


@dataclass(frozen=True)
class _ValidatedState:
    tensors: Mapping[str, torch.Tensor]
    content: _StateContentObservation

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "tensors",
            MappingProxyType(dict(self.tensors)),
        )


@dataclass(frozen=True)
class _StorageSpan:
    storage_identity: int
    storage_base: int
    relative_start: int
    relative_end: int
    absolute_start: int
    absolute_end: int


def _validate_sha256(value: Any, *, path: str) -> str:
    if type(value) is not str or _HEX_SHA256.fullmatch(value) is None:
        raise ResidentGPT2ModelError(
            f"{path} must be a lowercase 64-hex SHA256"
        )
    return value


def _require_keys(
    value: Any, expected: frozenset[str], *, path: str
) -> dict[str, Any]:
    if type(value) is not dict:
        raise ResidentGPT2ModelError(f"{path} must be a JSON object")
    got = set(value)
    if got != expected:
        missing = sorted(expected - got)
        extra = sorted(got - expected)
        raise ResidentGPT2ModelError(
            f"{path} key mismatch: missing={missing}, extra={extra}"
        )
    return value


def _deep_require_exact(value: Any, expected: Any, *, path: str) -> None:
    if type(value) is not type(expected):
        raise ResidentGPT2ModelError(
            f"{path} has type {type(value).__name__}, expected "
            f"{type(expected).__name__}"
        )
    if isinstance(expected, dict):
        got_dict = _require_keys(value, frozenset(expected), path=path)
        for key, expected_item in expected.items():
            _deep_require_exact(
                got_dict[key], expected_item, path=f"{path}.{key}"
            )
        return
    if isinstance(expected, list):
        if len(value) != len(expected):
            raise ResidentGPT2ModelError(
                f"{path} has length {len(value)}, expected {len(expected)}"
            )
        for index, (item, expected_item) in enumerate(
            zip(value, expected, strict=True)
        ):
            _deep_require_exact(
                item, expected_item, path=f"{path}[{index}]"
            )
        return
    if value != expected:
        raise ResidentGPT2ModelError(
            f"{path} must equal {expected!r}, got {value!r}"
        )


def _reject_duplicate_object(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ResidentGPT2ModelError(
                f"manifest JSON contains duplicate key {key!r}"
            )
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ResidentGPT2ModelError(
        f"manifest JSON contains non-standard constant {value!r}"
    )


def _parse_manifest_json(manifest_json: bytes) -> dict[str, Any]:
    if type(manifest_json) is not bytes:
        raise ResidentGPT2ModelError("manifest_json must be exact bytes")
    try:
        text = manifest_json.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ResidentGPT2ModelError(
            "manifest_json must be valid UTF-8"
        ) from error
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_object,
            parse_constant=_reject_json_constant,
        )
    except json.JSONDecodeError as error:
        raise ResidentGPT2ModelError(
            f"manifest_json is malformed JSON: {error.msg}"
        ) from error
    if type(parsed) is not dict:
        raise ResidentGPT2ModelError("manifest JSON root must be an object")
    return parsed


def _require_explicit_int(value: Any, *, expected: int, path: str) -> int:
    if type(value) is not int:
        raise ResidentGPT2ModelError(
            f"{path} must be an explicit integer, got "
            f"{type(value).__name__}"
        )
    if value != expected:
        raise ResidentGPT2ModelError(
            f"{path} must equal {expected}, got {value}"
        )
    return value


def _validate_manifest(manifest_json: bytes) -> _StaticManifest:
    parsed = _require_keys(
        _parse_manifest_json(manifest_json),
        _MANIFEST_TOP_KEYS,
        path="manifest",
    )
    for key, expected in (
        ("schema", MANIFEST_SCHEMA),
        ("model_id", MODEL_ID),
        ("backend", "helion_codegen"),
        ("source_origin", "helion_codegen"),
        ("dtype", "q8"),
    ):
        _deep_require_exact(parsed[key], expected, path=f"manifest.{key}")
    _require_explicit_int(
        parsed["n_projections_per_forward"],
        expected=48,
        path="manifest.n_projections_per_forward",
    )
    for key, expected in _LEGACY_SCHEMA_FACTS.items():
        _deep_require_exact(parsed[key], expected, path=f"manifest.{key}")

    model_state_sha256 = _validate_sha256(
        parsed["model_state_sha256"],
        path="manifest.model_state_sha256",
    )
    modules = _require_keys(
        parsed["modules"],
        frozenset(GPT2_Q8_PROJECTION_ORDER),
        path="manifest.modules",
    )
    validated_modules: list[_ManifestProjection] = []
    hashes_by_kind: dict[str, list[str]] = {
        key: []
        for key in (
            "input_blob_sha256",
            "packed_body_sha256",
            "wscale_sha256",
            "sumw_sha256",
            "bias_sha256",
        )
    }
    for name in GPT2_Q8_PROJECTION_ORDER:
        record = _require_keys(
            modules[name],
            _MANIFEST_MODULE_KEYS,
            path=f"manifest.modules.{name}",
        )
        prefix = name.rsplit(".", 2)[0]
        layer = int(prefix.split(".")[2])
        expected_module = name.split(f"transformer.h.{layer}.", 1)[1]
        k, n = _PROJECTION_GEOMETRY[name]
        d = k // pf.K_BLOCK
        _require_explicit_int(
            record["layer"], expected=layer, path=f"{name}.layer"
        )
        _deep_require_exact(
            record["module"], expected_module, path=f"{name}.module"
        )
        _require_explicit_int(record["K"], expected=k, path=f"{name}.K")
        _require_explicit_int(record["N"], expected=n, path=f"{name}.N")
        _require_explicit_int(record["D"], expected=d, path=f"{name}.D")
        expected_bytes = pf.blob_geometry(api.LAYOUT_Q8, k, n).total_bytes
        _require_explicit_int(
            record["blob_total_bytes"],
            expected=expected_bytes,
            path=f"{name}.blob_total_bytes",
        )
        hashes = {
            key: _validate_sha256(record[key], path=f"{name}.{key}")
            for key in hashes_by_kind
        }
        for key, digest in hashes.items():
            hashes_by_kind[key].append(digest)
        validated_modules.append(
            _ManifestProjection(
                name=name,
                layer=layer,
                module=expected_module,
                k=k,
                n=n,
                d=d,
                blob_total_bytes=expected_bytes,
                **hashes,
            )
        )
    for key, hashes in hashes_by_kind.items():
        if len(set(hashes)) != 48:
            raise ResidentGPT2ModelError(
                f"manifest {key} values must be distinct across 48 modules"
            )
    return _StaticManifest(
        model_id=MODEL_ID,
        model_state_sha256=model_state_sha256,
        manifest_sha256=hashlib.sha256(manifest_json).hexdigest(),
        modules=tuple(validated_modules),
    )


def _index_state_entries(
    state_entries: Iterable[tuple[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    try:
        iterator = iter(state_entries)
    except TypeError as error:
        raise ResidentGPT2ModelError(
            "state_entries must be an iterable of exact 2-tuples"
        ) from error
    indexed: dict[str, torch.Tensor] = {}
    for ordinal, entry in enumerate(iterator):
        if type(entry) is not tuple or len(entry) != 2:
            raise ResidentGPT2ModelError(
                f"state entry {ordinal} must be an exact 2-tuple"
            )
        name, tensor = entry
        if type(name) is not str:
            raise ResidentGPT2ModelError(
                f"state entry {ordinal} name must be an exact str"
            )
        if not isinstance(tensor, torch.Tensor):
            raise ResidentGPT2ModelError(
                f"state entry {name!r} value must be a torch.Tensor"
            )
        if name in indexed:
            raise ResidentGPT2ModelError(
                f"state_entries contains duplicate name {name!r}"
            )
        indexed[name] = tensor
    got = set(indexed)
    expected = set(GPT2_STATE_SHAPES)
    if got != expected:
        missing = sorted(expected - got)
        extra = sorted(got - expected)
        raise ResidentGPT2ModelError(
            f"state key mismatch: missing={missing}, extra={extra}"
        )
    return {
        name: indexed[name]
        for name in GPT2_STATE_SHAPES
    }


def _validate_state_tensor_metadata(
    name: str, tensor: torch.Tensor
) -> None:
    expected_shape = GPT2_STATE_SHAPES[name]
    if tensor.device.type != "cpu":
        raise ResidentGPT2ModelError(
            f"{name} must be on CPU, got {tensor.device}"
        )
    if tensor.layout is not torch.strided:
        raise ResidentGPT2ModelError(
            f"{name} must have torch.strided layout, got {tensor.layout}"
        )
    if tensor.dtype is not torch.float32:
        raise ResidentGPT2ModelError(
            f"{name} must have dtype torch.float32, got {tensor.dtype}"
        )
    if tuple(tensor.shape) != expected_shape:
        raise ResidentGPT2ModelError(
            f"{name} must have shape {expected_shape}, got "
            f"{tuple(tensor.shape)}"
        )
    if not tensor.is_contiguous(memory_format=torch.contiguous_format):
        raise ResidentGPT2ModelError(f"{name} must be C-contiguous")


def _storage_span(tensor: torch.Tensor) -> _StorageSpan:
    storage = tensor.untyped_storage()
    element_bytes = tensor.element_size()
    relative_start = tensor.storage_offset() * element_bytes
    relative_end = relative_start + tensor.numel() * element_bytes
    storage_base = storage.data_ptr()
    return _StorageSpan(
        storage_identity=int(storage._cdata),
        storage_base=storage_base,
        relative_start=relative_start,
        relative_end=relative_end,
        absolute_start=storage_base + relative_start,
        absolute_end=storage_base + relative_end,
    )


def _spans_overlap(left: _StorageSpan, right: _StorageSpan) -> bool:
    return max(left.absolute_start, right.absolute_start) < min(
        left.absolute_end, right.absolute_end
    )


def _validate_state_aliases(
    tensors: Mapping[str, torch.Tensor],
) -> None:
    spans = {
        name: _storage_span(tensor)
        for name, tensor in tensors.items()
    }
    names = list(tensors)
    tied_shared_exact_span = False
    for index, left_name in enumerate(names):
        left = spans[left_name]
        for right_name in names[index + 1 :]:
            right = spans[right_name]
            pair = frozenset({left_name, right_name})
            same_storage = left.storage_identity == right.storage_identity
            overlap = _spans_overlap(left, right)
            if pair == _TIED_NAMES:
                if same_storage:
                    same_span = (
                        left.relative_start == right.relative_start
                        and left.relative_end == right.relative_end
                    )
                    if not same_span:
                        raise ResidentGPT2ModelError(
                            "tied wte/lm_head shared storage must use the "
                            "identical byte span"
                        )
                    tied_shared_exact_span = True
                elif overlap:
                    raise ResidentGPT2ModelError(
                        "independent tied wte/lm_head storages must not overlap"
                    )
                continue
            if same_storage:
                raise ResidentGPT2ModelError(
                    f"forbidden shared storage between {left_name!r} and "
                    f"{right_name!r}"
                )
            if overlap:
                raise ResidentGPT2ModelError(
                    f"forbidden storage overlap between {left_name!r} and "
                    f"{right_name!r}"
                )

    wte = tensors.get("transformer.wte.weight")
    lm_head = tensors.get("lm_head.weight")
    if wte is None or lm_head is None:
        return
    if not tied_shared_exact_span and not torch.equal(
        wte.detach().view(torch.uint8),
        lm_head.detach().view(torch.uint8),
    ):
        raise ResidentGPT2ModelError(
            "transformer.wte.weight and lm_head.weight must be bit-equal"
        )


def _tensor_is_finite(tensor: torch.Tensor) -> bool:
    flat = tensor.detach().reshape(-1)
    chunk_elements = 1 << 20
    for start in range(0, flat.numel(), chunk_elements):
        if not bool(
            torch.isfinite(flat[start : start + chunk_elements]).all()
        ):
            return False
    return True


def _tensor_byte_view(tensor: torch.Tensor) -> memoryview:
    array = tensor.detach().numpy()
    return memoryview(array).toreadonly().cast("B")


def _observe_state_content(
    tensors: Mapping[str, torch.Tensor],
) -> _StateContentObservation:
    before = {
        name: (tensor._version, _storage_span(tensor))
        for name, tensor in tensors.items()
    }
    model_hasher = hashlib.sha256()
    tensor_sha256: dict[str, str] = {}
    for name in sorted(tensors):
        tensor = tensors[name]
        if not _tensor_is_finite(tensor):
            raise ResidentGPT2ModelError(
                f"{name} must contain only finite float32 values"
            )
        byte_view = _tensor_byte_view(tensor)
        model_hasher.update(name.encode("utf-8"))
        model_hasher.update(byte_view)
        tensor_sha256[name] = hashlib.sha256(byte_view).hexdigest()
    for name, tensor in tensors.items():
        version, span = before[name]
        if tensor._version != version or _storage_span(tensor) != span:
            raise ResidentGPT2ModelError(
                f"{name} changed while its content was observed"
            )
    return _StateContentObservation(
        model_state_sha256=model_hasher.hexdigest(),
        tensor_sha256=tensor_sha256,
    )


def _index_and_validate_state(
    state_entries: Iterable[tuple[str, torch.Tensor]],
    *,
    expected_model_state_sha256: str,
) -> _ValidatedState:
    _validate_sha256(
        expected_model_state_sha256,
        path="expected_model_state_sha256",
    )
    tensors = _index_state_entries(state_entries)
    for name, tensor in tensors.items():
        _validate_state_tensor_metadata(name, tensor)
    _validate_state_aliases(tensors)
    content = _observe_state_content(tensors)
    if content.model_state_sha256 != expected_model_state_sha256:
        raise ResidentGPT2ModelError(
            "model state SHA256 does not match manifest: "
            f"got {content.model_state_sha256}, "
            f"expected {expected_model_state_sha256}"
        )
    return _ValidatedState(tensors=tensors, content=content)


def _observe_source_sha256(
    tensor: torch.Tensor,
    *,
    path: str,
) -> str:
    before = (tensor._version, _storage_span(tensor))
    if not _tensor_is_finite(tensor):
        raise ResidentGPT2ModelError(
            f"{path} must contain only finite float32 values"
        )
    digest = hashlib.sha256(_tensor_byte_view(tensor)).hexdigest()
    after = (tensor._version, _storage_span(tensor))
    if after != before:
        raise ResidentGPT2ModelError(
            f"{path} changed while its content was observed"
        )
    return digest


def _require_source_sha256(
    name: str,
    tensor: torch.Tensor,
    expected_sha256: str,
    *,
    phase: str,
) -> None:
    got = _observe_source_sha256(tensor, path=name)
    if got != expected_sha256:
        raise ResidentGPT2ModelError(
            f"{name} content changed {phase}: got {got}, "
            f"expected {expected_sha256}"
        )


def _require_source_guard_unchanged(
    name: str,
    tensor: torch.Tensor,
    before: tuple[int, _StorageSpan],
    *,
    phase: str,
) -> None:
    after = (tensor._version, _storage_span(tensor))
    if after != before:
        raise ResidentGPT2ModelError(
            f"{name} version or storage changed {phase}"
        )


def _quantize_q8_weight(
    weight_kn: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return torchao's frozen Q8 PerGroup(256) logical weight and scale."""
    from torchao.quantization import Int8DynamicActivationIntxWeightConfig
    from torchao.quantization import quantize_
    from torchao.quantization.granularity import PerGroup
    from torchao.quantization.quant_primitives import MappingType

    k, n = weight_kn.shape
    linear = torch.nn.Linear(
        k,
        n,
        bias=False,
        device=weight_kn.device,
        dtype=weight_kn.dtype,
    )
    with torch.no_grad():
        linear.weight.copy_(weight_kn.detach().t())
    holder = torch.nn.Sequential(linear)
    quantize_(
        holder,
        Int8DynamicActivationIntxWeightConfig(
            weight_dtype=torch.int8,
            weight_granularity=PerGroup(pf.K_BLOCK),
            weight_mapping_type=MappingType.SYMMETRIC,
            act_mapping_type=MappingType.ASYMMETRIC,
        ),
    )
    quantized_weight: Any = holder[0].weight
    logical = (
        quantized_weight.qdata.detach()
        .to(torch.int64)
        .t()
        .contiguous()
        .to(torch.int8)
    )
    scale = (
        quantized_weight.scale.detach()
        .t()
        .contiguous()
        .to(torch.float32)
    )
    return logical, scale


def _quantize_source_unchanged(
    name: str,
    tensor: torch.Tensor,
    expected_sha256: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    source_guard = (tensor._version, _storage_span(tensor))
    _require_source_sha256(
        name,
        tensor,
        expected_sha256,
        phase="immediately before quantization",
    )
    try:
        result = _quantize_q8_weight(tensor)
    except Exception:
        _require_source_sha256(
            name,
            tensor,
            expected_sha256,
            phase="after failed quantization",
        )
        _require_source_guard_unchanged(
            name,
            tensor,
            source_guard,
            phase="during failed quantization",
        )
        raise
    _require_source_sha256(
        name,
        tensor,
        expected_sha256,
        phase="immediately after quantization",
    )
    _require_source_guard_unchanged(
        name,
        tensor,
        source_guard,
        phase="during quantization",
    )
    if type(result) is not tuple or len(result) != 2:
        raise ResidentGPT2ModelError(
            f"{name} quantizer must return an exact (logical, scale) tuple"
        )
    return result


def _validate_quantized_output(
    name: str,
    logical: Any,
    scale: Any,
    *,
    k: int,
    n: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if type(logical) is not torch.Tensor:
        raise ResidentGPT2ModelError(
            f"{name} quantizer logical output must be an exact torch.Tensor"
        )
    if logical.device.type != "cpu":
        raise ResidentGPT2ModelError(
            f"{name} quantizer logical output must be on CPU"
        )
    if logical.layout is not torch.strided:
        raise ResidentGPT2ModelError(
            f"{name} quantizer logical output must be torch.strided"
        )
    if logical.dtype is not torch.int8:
        raise ResidentGPT2ModelError(
            f"{name} quantizer logical output must have dtype torch.int8"
        )
    if tuple(logical.shape) != (k, n):
        raise ResidentGPT2ModelError(
            f"{name} quantizer logical output must have shape {(k, n)}, "
            f"got {tuple(logical.shape)}"
        )
    if not logical.is_contiguous(memory_format=torch.contiguous_format):
        raise ResidentGPT2ModelError(
            f"{name} quantizer logical output must be C-contiguous"
        )

    if type(scale) is not torch.Tensor:
        raise ResidentGPT2ModelError(
            f"{name} quantizer scale output must be an exact torch.Tensor"
        )
    if scale.device.type != "cpu":
        raise ResidentGPT2ModelError(
            f"{name} quantizer scale output must be on CPU"
        )
    if scale.layout is not torch.strided:
        raise ResidentGPT2ModelError(
            f"{name} quantizer scale output must be torch.strided"
        )
    if scale.dtype is not torch.float32:
        raise ResidentGPT2ModelError(
            f"{name} quantizer scale output must have dtype torch.float32"
        )
    expected_scale_shape = (k // pf.K_BLOCK, n)
    if tuple(scale.shape) != expected_scale_shape:
        raise ResidentGPT2ModelError(
            f"{name} quantizer scale output must have shape "
            f"{expected_scale_shape}, got {tuple(scale.shape)}"
        )
    if not scale.is_contiguous(memory_format=torch.contiguous_format):
        raise ResidentGPT2ModelError(
            f"{name} quantizer scale output must be C-contiguous"
        )
    if not bool(torch.isfinite(scale).all()):
        raise ResidentGPT2ModelError(
            f"{name} quantizer scale output must contain only finite values"
        )
    if bool(torch.signbit(scale).any()):
        raise ResidentGPT2ModelError(
            f"{name} quantizer scale output must be nonnegative and may not "
            "contain negative zero"
        )
    return logical, scale


def _prepare_q8_weight(
    logical: torch.Tensor,
    scale: torch.Tensor,
) -> api.PackedWeightHandle:
    return api.prepare_hexagon_weight(
        logical,
        scale,
        layout=api.LAYOUT_Q8,
    )


def _snapshot_source_vector(
    name: str,
    tensor: torch.Tensor,
    expected_sha256: str,
    *,
    length: int,
) -> np.ndarray:
    source_guard = (tensor._version, _storage_span(tensor))
    _require_source_sha256(
        name,
        tensor,
        expected_sha256,
        phase="immediately before snapshot",
    )
    immutable_bytes = _tensor_byte_view(tensor).tobytes()
    snapshot_sha256 = hashlib.sha256(immutable_bytes).hexdigest()
    if snapshot_sha256 != expected_sha256:
        raise ResidentGPT2ModelError(
            f"{name} immutable snapshot SHA256 mismatch: "
            f"got {snapshot_sha256}, expected {expected_sha256}"
        )
    snapshot = np.frombuffer(
        immutable_bytes,
        dtype=np.float32,
    ).reshape(length)
    _require_source_sha256(
        name,
        tensor,
        expected_sha256,
        phase="immediately after snapshot",
    )
    _require_source_guard_unchanged(
        name,
        tensor,
        source_guard,
        phase="during snapshot",
    )
    return snapshot


def _manifest_field_matches(
    name: str,
    field: str,
    got: Any,
    expected: Any,
) -> None:
    if type(got) is not type(expected) or got != expected:
        raise ResidentGPT2ModelError(
            f"{name} manifest {field} mismatch: "
            f"got {got!r}, expected {expected!r}"
        )


def _verify_projection_handle(
    name: str,
    handle: Any,
    manifest: _ManifestProjection,
    *,
    bias_sha256: str,
) -> api.PackedWeightHandle:
    if type(handle) is not api.PackedWeightHandle:
        raise ResidentGPT2ModelError(
            f"{name} prepare output must be an exact PackedWeightHandle"
        )
    if type(handle.blob) is not bytes:
        raise ResidentGPT2ModelError(
            f"{name} prepared blob must be immutable bytes"
        )
    expected_geometry = (
        api.LAYOUT_Q8,
        pf.PACK_FORMAT_VERSION,
        manifest.k,
        manifest.n,
        manifest.d,
    )
    got_geometry = (
        handle.layout_id,
        handle.format_version,
        handle.k,
        handle.n,
        handle.d,
    )
    if got_geometry != expected_geometry:
        raise ResidentGPT2ModelError(
            f"{name} prepared handle geometry mismatch: "
            f"got {got_geometry}, expected {expected_geometry}"
        )
    handle.validate()
    geometry = pf.blob_geometry(api.LAYOUT_Q8, manifest.k, manifest.n)
    blob = handle.blob
    body = blob[
        geometry.packed_off : geometry.packed_off + geometry.packed_bytes
    ]
    wscale = blob[
        geometry.scale_off : geometry.scale_off + geometry.scale_bytes
    ]
    sumw = blob[
        geometry.sumw_off : geometry.sumw_off + geometry.sumw_bytes
    ]
    actual = {
        "blob_total_bytes": len(blob),
        "input_blob_sha256": hashlib.sha256(blob).hexdigest(),
        "packed_body_sha256": hashlib.sha256(body).hexdigest(),
        "wscale_sha256": hashlib.sha256(wscale).hexdigest(),
        "sumw_sha256": hashlib.sha256(sumw).hexdigest(),
        "bias_sha256": bias_sha256,
    }
    _manifest_field_matches(
        name,
        "handle.blob_sha256",
        handle.blob_sha256,
        actual["input_blob_sha256"],
    )
    expected = {
        "blob_total_bytes": manifest.blob_total_bytes,
        "input_blob_sha256": manifest.input_blob_sha256,
        "packed_body_sha256": manifest.packed_body_sha256,
        "wscale_sha256": manifest.wscale_sha256,
        "sumw_sha256": manifest.sumw_sha256,
        "bias_sha256": manifest.bias_sha256,
    }
    _manifest_field_matches(
        name,
        "blob_total_bytes (public_blob_geometry.total_bytes)",
        geometry.total_bytes,
        manifest.blob_total_bytes,
    )
    for field in expected:
        _manifest_field_matches(name, field, actual[field], expected[field])
    return handle


def _immutable_fp32_vector(
    value: Any, *, length: int, path: str
) -> np.ndarray:
    if type(value) is not np.ndarray:
        raise ResidentGPT2ModelError(f"{path} must be an exact numpy.ndarray")
    if value.dtype != np.float32:
        raise ResidentGPT2ModelError(
            f"{path} must have dtype float32, got {value.dtype}"
        )
    if value.shape != (length,):
        raise ResidentGPT2ModelError(
            f"{path} must have shape ({length},), got {value.shape}"
        )
    if not value.flags.c_contiguous:
        raise ResidentGPT2ModelError(f"{path} must be C-contiguous")
    # Avoid all: lazy numpy._core._methods imports violate the controlled
    # static graph.
    if not bool(np.logical_and.reduce(np.isfinite(value), initial=True)):
        raise ResidentGPT2ModelError(f"{path} must contain only finite values")
    immutable_bytes = value.tobytes(order="C")
    return np.frombuffer(immutable_bytes, dtype=np.float32).reshape(length)


@dataclass(frozen=True)
class ResidentGPT2Q8Provenance:
    """Immutable static-only provenance for canonical resident Q8 assets."""

    model_id: str
    model_state_sha256: str
    manifest_sha256: str
    quantization_contract_id: str
    torch_version: str
    torchao_version: str
    projection_blob_sha256s: tuple[str, ...]
    projection_cache_ids: tuple[str, ...]
    manifest_scope: str = MANIFEST_SCOPE

    def __post_init__(self) -> None:
        if self.model_id != MODEL_ID:
            raise ResidentGPT2ModelError(
                f"provenance model_id must be {MODEL_ID!r}"
            )
        _validate_sha256(
            self.model_state_sha256,
            path="provenance.model_state_sha256",
        )
        _validate_sha256(
            self.manifest_sha256,
            path="provenance.manifest_sha256",
        )
        if self.quantization_contract_id != Q8_QUANTIZATION_CONTRACT_ID:
            raise ResidentGPT2ModelError(
                "provenance quantization contract does not match frozen Q8 "
                "contract"
            )
        if type(self.torch_version) is not str or not self.torch_version:
            raise ResidentGPT2ModelError(
                "provenance torch_version must be a non-empty str"
            )
        if type(self.torchao_version) is not str or not self.torchao_version:
            raise ResidentGPT2ModelError(
                "provenance torchao_version must be a non-empty str"
            )
        if self.manifest_scope != MANIFEST_SCOPE:
            raise ResidentGPT2ModelError(
                f"provenance manifest_scope must be {MANIFEST_SCOPE!r}"
            )
        if (
            type(self.projection_blob_sha256s) is not tuple
            or len(self.projection_blob_sha256s) != 48
        ):
            raise ResidentGPT2ModelError(
                "provenance needs exactly 48 canonical blob SHA256 values"
            )
        for index, digest in enumerate(self.projection_blob_sha256s):
            _validate_sha256(
                digest,
                path=f"provenance.projection_blob_sha256s[{index}]",
            )
        if len(set(self.projection_blob_sha256s)) != 48:
            raise ResidentGPT2ModelError(
                "provenance projection blob SHA256 values must be distinct"
            )
        if (
            type(self.projection_cache_ids) is not tuple
            or len(self.projection_cache_ids) != 48
            or any(
                type(cache_id) is not str or not cache_id
                for cache_id in self.projection_cache_ids
            )
        ):
            raise ResidentGPT2ModelError(
                "provenance needs exactly 48 non-empty cache IDs"
            )
        if len(set(self.projection_cache_ids)) != 48:
            raise ResidentGPT2ModelError(
                "provenance projection cache IDs must be distinct"
            )


@dataclass(frozen=True)
class ResidentGPT2Q8Assets:
    """Immutable canonical host assets reusable across resident requests."""

    projections: Mapping[str, GPT2Q8Projection]
    layer_norms: Mapping[str, GPT2LayerNorm]
    provenance: ResidentGPT2Q8Provenance

    def __post_init__(self) -> None:
        if not isinstance(self.provenance, ResidentGPT2Q8Provenance):
            raise ResidentGPT2ModelError(
                "assets provenance must be ResidentGPT2Q8Provenance"
            )
        if not isinstance(self.projections, Mapping):
            raise ResidentGPT2ModelError("assets projections must be a mapping")
        if set(self.projections) != set(GPT2_Q8_PROJECTION_ORDER):
            raise ResidentGPT2ModelError(
                "assets projections must contain exactly the canonical 48"
            )
        canonical_projections: dict[str, GPT2Q8Projection] = {}
        for name, expected_blob_sha, expected_cache_id in zip(
            GPT2_Q8_PROJECTION_ORDER,
            self.provenance.projection_blob_sha256s,
            self.provenance.projection_cache_ids,
            strict=True,
        ):
            record = self.projections[name]
            if not isinstance(record, GPT2Q8Projection):
                raise ResidentGPT2ModelError(
                    f"assets projection {name} has wrong record type"
                )
            handle = record.packed_weight
            if not isinstance(handle, api.PackedWeightHandle):
                raise ResidentGPT2ModelError(
                    f"assets projection {name} needs PackedWeightHandle"
                )
            k, n = _PROJECTION_GEOMETRY[name]
            if (
                handle.layout_id != api.LAYOUT_Q8
                or (handle.k, handle.n, handle.d) != (k, n, k // pf.K_BLOCK)
            ):
                raise ResidentGPT2ModelError(
                    f"assets projection {name} has wrong Q8 geometry"
                )
            if type(handle.blob) is not bytes:
                raise ResidentGPT2ModelError(
                    f"assets projection {name} blob must be immutable bytes"
                )
            try:
                handle.validate()
            except api.QuantizedApiError as error:
                raise ResidentGPT2ModelError(
                    f"assets projection {name} handle validation failed"
                ) from error
            if (
                handle.blob_sha256 != expected_blob_sha
                or handle.cache_id != expected_cache_id
            ):
                raise ResidentGPT2ModelError(
                    f"assets projection {name} disagrees with provenance"
                )
            bias = _immutable_fp32_vector(
                record.bias,
                length=n,
                path=f"assets.projections.{name}.bias",
            )
            canonical_projections[name] = GPT2Q8Projection(handle, bias)

        if not isinstance(self.layer_norms, Mapping):
            raise ResidentGPT2ModelError("assets layer_norms must be a mapping")
        if set(self.layer_norms) != set(GPT2_LAYERNORM_ORDER):
            raise ResidentGPT2ModelError(
                "assets layer_norms must contain exactly the canonical 25"
            )
        canonical_layer_norms: dict[str, GPT2LayerNorm] = {}
        for name in GPT2_LAYERNORM_ORDER:
            record = self.layer_norms[name]
            if not isinstance(record, GPT2LayerNorm):
                raise ResidentGPT2ModelError(
                    f"assets LayerNorm {name} has wrong record type"
                )
            gamma = _immutable_fp32_vector(
                record.gamma,
                length=GPT2_HIDDEN_SIZE,
                path=f"assets.layer_norms.{name}.gamma",
            )
            beta = _immutable_fp32_vector(
                record.beta,
                length=GPT2_HIDDEN_SIZE,
                path=f"assets.layer_norms.{name}.beta",
            )
            canonical_layer_norms[name] = GPT2LayerNorm(gamma, beta)
        object.__setattr__(
            self,
            "projections",
            MappingProxyType(canonical_projections),
        )
        object.__setattr__(
            self,
            "layer_norms",
            MappingProxyType(canonical_layer_norms),
        )

    def create_request(
        self,
        runner: Any,
        *,
        kv_capacity: int,
        layer_norm_epsilon: float = 1.0e-5,
        use_i128_fused_blocks: bool = False,
    ) -> ResidentGPT2Q8Request:
        """Delegate device ownership to the accepted M1.1 request owner."""
        fused_option = (
            {"use_i128_fused_blocks": True}
            if use_i128_fused_blocks
            else {}
        )
        return ResidentGPT2Q8Request(
            runner,
            self.projections,
            self.layer_norms,
            kv_capacity=kv_capacity,
            layer_norm_epsilon=layer_norm_epsilon,
            **fused_option,
        )

    def create_request_with_resident_embeddings(
        self,
        runner: Any,
        *,
        token_embedding: np.ndarray,
        position_embedding: np.ndarray,
        kv_capacity: int,
        layer_norm_epsilon: float = 1.0e-5,
        use_i128_fused_blocks: bool = False,
    ) -> ResidentGPT2Q8Request:
        """I123 additive owner: stage WTE/WPE for scalar-id token ingress."""
        fused_option = (
            {"use_i128_fused_blocks": True}
            if use_i128_fused_blocks
            else {}
        )
        return ResidentGPT2Q8Request(
            runner,
            self.projections,
            self.layer_norms,
            kv_capacity=kv_capacity,
            layer_norm_epsilon=layer_norm_epsilon,
            token_embedding=token_embedding,
            position_embedding=position_embedding,
            **fused_option,
        )

    def create_i129_session_model(
        self,
        runner: Any,
        *,
        token_embedding: np.ndarray,
        position_embedding: np.ndarray,
    ) -> ResidentGPT2I129SessionModel:
        """Cold-stage one explicit session-scoped I128 immutable owner."""

        return ResidentGPT2I129SessionModel(
            runner,
            self.projections,
            self.layer_norms,
            token_embedding,
            position_embedding,
        )

    def create_request_from_i129_session(
        self,
        runner: Any,
        session_model: ResidentGPT2I129SessionModel,
        *,
        kv_capacity: int,
        layer_norm_epsilon: float = 1.0e-5,
    ) -> ResidentGPT2Q8Request:
        """Create one state-only request borrowing an explicit session owner."""

        if type(session_model) is not ResidentGPT2I129SessionModel:
            raise ResidentGPT2ModelError(
                "session_model must be an exact ResidentGPT2I129SessionModel"
            )
        if not session_model._matches_source_assets(
            self.projections, self.layer_norms
        ):
            raise ResidentGPT2ModelError(
                "session_model belongs to different immutable model assets"
            )
        return ResidentGPT2Q8Request(
            runner,
            self.projections,
            self.layer_norms,
            kv_capacity=kv_capacity,
            layer_norm_epsilon=layer_norm_epsilon,
            use_i128_fused_blocks=True,
            i129_session_model=session_model,
        )


def build_resident_gpt2_q8_assets(
    state_entries: Iterable[tuple[str, torch.Tensor]],
    manifest_json: bytes,
) -> ResidentGPT2Q8Assets:
    """Build canonical immutable host assets from caller-owned static inputs.

    Schema and adapter contract failures raise ``ResidentGPT2ModelError``.
    Exceptions raised by torchao, the public Hexagon preparer, or handle
    validation propagate unchanged so their original diagnostics are retained.
    No model loading, device execution, generation, or runtime evidence occurs.
    """
    manifest = _validate_manifest(manifest_json)
    state = _index_and_validate_state(
        state_entries,
        expected_model_state_sha256=manifest.model_state_sha256,
    )
    initial_content = state.content
    manifest_modules = {
        module.name: module
        for module in manifest.modules
    }

    projections: dict[str, GPT2Q8Projection] = {}
    verified_handles: list[api.PackedWeightHandle] = []
    for name in GPT2_Q8_PROJECTION_ORDER:
        module = manifest_modules[name]
        weight_name = f"{name}.weight"
        bias_name = f"{name}.bias"
        logical, scale = _quantize_source_unchanged(
            weight_name,
            state.tensors[weight_name],
            initial_content.tensor_sha256[weight_name],
        )
        logical, scale = _validate_quantized_output(
            name,
            logical,
            scale,
            k=module.k,
            n=module.n,
        )
        handle = _prepare_q8_weight(logical, scale)
        bias = _snapshot_source_vector(
            bias_name,
            state.tensors[bias_name],
            initial_content.tensor_sha256[bias_name],
            length=module.n,
        )
        verified_handle = _verify_projection_handle(
            name,
            handle,
            module,
            bias_sha256=hashlib.sha256(memoryview(bias)).hexdigest(),
        )
        projections[name] = GPT2Q8Projection(verified_handle, bias)
        verified_handles.append(verified_handle)

    blob_sha256s = tuple(
        handle.blob_sha256
        for handle in verified_handles
    )
    cache_ids = tuple(
        handle.cache_id
        for handle in verified_handles
    )
    if len(set(blob_sha256s)) != 48:
        raise ResidentGPT2ModelError(
            "prepared projection blob SHA256 values must be distinct"
        )
    if (
        any(type(cache_id) is not str or not cache_id for cache_id in cache_ids)
        or len(set(cache_ids)) != 48
    ):
        raise ResidentGPT2ModelError(
            "prepared projection cache IDs must be non-empty and distinct"
        )

    layer_norms: dict[str, GPT2LayerNorm] = {}
    for name in GPT2_LAYERNORM_ORDER:
        weight_name = f"{name}.weight"
        bias_name = f"{name}.bias"
        gamma = _snapshot_source_vector(
            weight_name,
            state.tensors[weight_name],
            initial_content.tensor_sha256[weight_name],
            length=GPT2_HIDDEN_SIZE,
        )
        beta = _snapshot_source_vector(
            bias_name,
            state.tensors[bias_name],
            initial_content.tensor_sha256[bias_name],
            length=GPT2_HIDDEN_SIZE,
        )
        layer_norms[name] = GPT2LayerNorm(gamma, beta)

    final_content = _observe_state_content(state.tensors)
    if (
        final_content.model_state_sha256
        != initial_content.model_state_sha256
        or dict(final_content.tensor_sha256)
        != dict(initial_content.tensor_sha256)
    ):
        raise ResidentGPT2ModelError(
            "state content changed during resident Q8 asset construction"
        )

    provenance = ResidentGPT2Q8Provenance(
        model_id=manifest.model_id,
        model_state_sha256=initial_content.model_state_sha256,
        manifest_sha256=manifest.manifest_sha256,
        quantization_contract_id=Q8_QUANTIZATION_CONTRACT_ID,
        torch_version=str(torch.__version__),
        torchao_version=_TORCHAO_DISTRIBUTION_VERSION,
        projection_blob_sha256s=blob_sha256s,
        projection_cache_ids=cache_ids,
        manifest_scope=manifest.manifest_scope,
    )
    return ResidentGPT2Q8Assets(
        projections=projections,
        layer_norms=layer_norms,
        provenance=provenance,
    )
