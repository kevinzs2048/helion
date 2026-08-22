"""Observed-Torch host Q8 executor for the explicit canonical-prefix schedule.

This module is board-free and opt-in.  It validates the immutable M1 assets,
unpacks each logical weight only for the duration of one validation or
projection call, and implements the M7 observed rowwise activation contract
with public Torch operations.  It does not change the generic M8 protocol or
make device, product-route, default-route, high-performance, reproduced-M7, or
current-equivalence claims.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import torch
import torch.nn.functional as torch_functional

from . import pack_format as pf
from . import quantized_api as api
from . import resident_gpt2_experimental_canonical_prefix as canonical_prefix
from . import resident_gpt2_generation as generation
from . import resident_gpt2_model as model_adapter
from .resident_gpt2 import GPT2_HEAD_COUNT
from .resident_gpt2 import GPT2_HEAD_DIM
from .resident_gpt2 import GPT2_HIDDEN_SIZE
from .resident_gpt2 import GPT2_LAYER_COUNT
from .resident_gpt2 import GPT2_LAYERNORM_ORDER
from .resident_gpt2 import GPT2_Q8_PROJECTION_ORDER
from .resident_gpt2 import GPT2LayerNorm
from .resident_gpt2 import GPT2Q8Projection
from .weight_pack import pack_q8x4x2
from .weight_pack import unpack_q8x4x2


__all__ = [
    "CanonicalPrefixHostQ8AssetReceipt",
    "CanonicalPrefixHostQ8Error",
    "CanonicalPrefixHostQ8LayerNormReceipt",
    "CanonicalPrefixHostQ8ProjectionReceipt",
    "CanonicalPrefixHostQ8Result",
    "CanonicalPrefixHostQ8RunReceipt",
    "ObservedTorchRowwiseQ8",
    "ResidentGPT2CanonicalPrefixHostQ8Executor",
    "bind_resident_gpt2_canonical_prefix_host_q8",
    "host_q8_corrected_projection",
    "observed_torch_rowwise_q8",
    "run_bound_resident_gpt2_canonical_prefix_host_q8",
]


HOST_Q8_CONTRACT_ID = (
    "gpt2_124m_q8.experimental_canonical_prefix.host_observed_q8.v1"
)
HOST_Q8_RECEIPT_SCHEMA = (
    "helion.qualcomm.e2e_m10.canonical_prefix_bound_host_q8.v1"
)
HOST_Q8_OWN_ARM = "M10_BOUND_CANONICAL_PREFIX_HOST_Q8_OWN_ARM"
_VOCAB_SIZE = 50257
_POSITION_COUNT = 1024
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PACKER_SOURCE_SHA256 = re.compile(r"^[0-9a-f]{16}$")
_PROJECTION_SUFFIXES = (
    "attn.c_attn",
    "attn.c_proj",
    "mlp.c_fc",
    "mlp.c_proj",
)
_PROJECTION_GEOMETRY = {
    "attn.c_attn": (768, 2304),
    "attn.c_proj": (768, 768),
    "mlp.c_fc": (768, 3072),
    "mlp.c_proj": (3072, 768),
}
_MANIFEST_PROJECTION_KEYS = frozenset(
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


class CanonicalPrefixHostQ8Error(ValueError):
    """A host-Q8 binding, execution, receipt, or lifecycle violation."""


@dataclass(frozen=True)
class _HostQ8ManifestProjection:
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


def _require_sha256(value: Any, *, path: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise CanonicalPrefixHostQ8Error(
            f"{path} must be a lowercase 64-hex SHA256"
        )
    return value


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if type(key) is not str or key in result:
            raise CanonicalPrefixHostQ8Error(
                "manifest JSON object keys must be unique exact strings"
            )
        result[key] = value
    return result


def _parse_manifest_projections(
    manifest_json: Any,
    *,
    expected_manifest_sha256: str,
    expected_model_state_sha256: str,
) -> tuple[_HostQ8ManifestProjection, ...]:
    if type(manifest_json) is not bytes:
        raise CanonicalPrefixHostQ8Error(
            "manifest_json must be immutable exact bytes"
        )
    if _sha256_bytes(manifest_json) != expected_manifest_sha256:
        raise CanonicalPrefixHostQ8Error(
            "manifest_json SHA256 disagrees with asset provenance"
        )
    try:
        parsed = json.loads(
            manifest_json,
            object_pairs_hook=_json_object,
        )
    except CanonicalPrefixHostQ8Error:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CanonicalPrefixHostQ8Error(
            "manifest_json must contain valid unique-key JSON"
        ) from error
    if type(parsed) is not dict:
        raise CanonicalPrefixHostQ8Error(
            "manifest_json top level must be an exact JSON object"
        )
    required = {
        "model_id": model_adapter.MODEL_ID,
        "model_state_sha256": expected_model_state_sha256,
        "schema": model_adapter.MANIFEST_SCHEMA,
        "dtype": "q8",
    }
    for field_name, expected in required.items():
        actual = parsed.get(field_name)
        if type(actual) is not str or actual != expected:
            raise CanonicalPrefixHostQ8Error(
                f"manifest_json {field_name} drifted"
            )
    modules = parsed.get("modules")
    if (
        type(modules) is not dict
        or frozenset(modules) != frozenset(GPT2_Q8_PROJECTION_ORDER)
    ):
        raise CanonicalPrefixHostQ8Error(
            "manifest_json modules must be the canonical exact 48"
        )
    records = []
    for index, name in enumerate(GPT2_Q8_PROJECTION_ORDER):
        value = modules[name]
        if (
            type(value) is not dict
            or frozenset(value) != _MANIFEST_PROJECTION_KEYS
        ):
            raise CanonicalPrefixHostQ8Error(
                f"manifest_json module {name} keys drifted"
            )
        layer = index // len(_PROJECTION_SUFFIXES)
        module = name.removeprefix(f"transformer.h.{layer}.")
        k, n = _PROJECTION_GEOMETRY[module]
        exact = (
            ("layer", int, layer),
            ("module", str, module),
            ("K", int, k),
            ("N", int, n),
            ("D", int, k // pf.K_BLOCK),
            (
                "blob_total_bytes",
                int,
                pf.blob_geometry(api.LAYOUT_Q8, k, n).total_bytes,
            ),
        )
        for field_name, exact_type, expected in exact:
            actual = value[field_name]
            if type(actual) is not exact_type or actual != expected:
                raise CanonicalPrefixHostQ8Error(
                    f"manifest_json module {name} {field_name} drifted"
                )
        hashes = {}
        for field_name in (
            "input_blob_sha256",
            "packed_body_sha256",
            "wscale_sha256",
            "sumw_sha256",
            "bias_sha256",
        ):
            hashes[field_name] = _require_sha256(
                value[field_name],
                path=f"manifest_json.modules.{name}.{field_name}",
            )
        records.append(
            _HostQ8ManifestProjection(
                name=name,
                layer=layer,
                module=module,
                k=k,
                n=n,
                d=k // pf.K_BLOCK,
                input_blob_sha256=hashes["input_blob_sha256"],
                packed_body_sha256=hashes["packed_body_sha256"],
                wscale_sha256=hashes["wscale_sha256"],
                sumw_sha256=hashes["sumw_sha256"],
                bias_sha256=hashes["bias_sha256"],
                blob_total_bytes=value["blob_total_bytes"],
            )
        )
    return tuple(records)


def _array_bytes(value: np.ndarray) -> bytes:
    return value.tobytes(order="C")


def _array_sha256(value: np.ndarray) -> str:
    return _sha256_bytes(_array_bytes(value))


def _bytes_root(value: np.ndarray) -> Any:
    root: Any = value
    while isinstance(root, np.ndarray):
        root = root.base
    return root


def _require_immutable_fp32_array(
    value: Any,
    *,
    shape: tuple[int, ...],
    path: str,
) -> np.ndarray:
    if (
        type(value) is not np.ndarray
        or value.dtype != np.float32
        or value.shape != shape
        or not value.flags.c_contiguous
        or value.flags.writeable
        or type(_bytes_root(value)) is not bytes
        or not bool(
            np.logical_and.reduce(np.isfinite(value).reshape(-1), initial=True)
        )
    ):
        raise CanonicalPrefixHostQ8Error(
            f"{path} must be finite readonly bytes-rooted C-fp32 {shape}"
        )
    return value


def _require_rows(
    value: Any,
    *,
    width: int | None,
    path: str,
) -> torch.Tensor:
    if (
        type(value) is not torch.Tensor
        or value.device.type != "cpu"
        or value.layout is not torch.strided
        or value.dtype is not torch.float32
        or value.ndim != 2
        or value.shape[0] <= 0
        or (width is not None and value.shape[1] != width)
        or not value.is_contiguous()
        or not bool(torch.isfinite(value).all())
    ):
        raise CanonicalPrefixHostQ8Error(
            f"{path} must be finite contiguous CPU torch.float32 rows"
        )
    return value


def _numpy_to_torch(
    value: Any,
    *,
    shape: tuple[int, ...],
    path: str,
) -> torch.Tensor:
    if (
        type(value) is not np.ndarray
        or value.dtype != np.float32
        or value.shape != shape
        or not value.flags.c_contiguous
        or not bool(
            np.logical_and.reduce(np.isfinite(value).reshape(-1), initial=True)
        )
    ):
        raise CanonicalPrefixHostQ8Error(
            f"{path} must be finite C-contiguous numpy.float32 {shape}"
        )
    owned = np.array(value, dtype=np.float32, order="C", copy=True)
    return torch.from_numpy(owned)


def _torch_to_numpy(value: torch.Tensor) -> np.ndarray:
    return np.array(
        value.detach().cpu().to(torch.float32).contiguous().numpy(),
        dtype=np.float32,
        order="C",
        copy=True,
    )


@dataclass(frozen=True)
class ObservedTorchRowwiseQ8:
    """Transient outputs of the frozen observed-Torch rowwise contract."""

    q_s8: torch.Tensor
    q_u8: torch.Tensor
    zero_point_s8: torch.Tensor
    zero_point_u8: torch.Tensor
    scale: torch.Tensor


def observed_torch_rowwise_q8(rows: torch.Tensor) -> ObservedTorchRowwiseQ8:
    """Quantize fp32 rows with the exact public-Torch M7 observation formula."""
    rows = _require_rows(
        rows,
        width=None,
        path="rows",
    )
    minimum = rows.amin(dim=1)
    maximum = rows.amax(dim=1)
    scale = ((maximum - minimum) / 255.0).clamp(min=1.0e-12)
    scale = scale.to(torch.float32)
    zero_point_s8 = torch.round(-128.0 - minimum / scale)
    zero_point_s8 = zero_point_s8.clamp(-128, 127).to(torch.int32)
    q_s8 = torch.round(
        rows / scale[:, None] + zero_point_s8[:, None]
    ).clamp(-128, 127).to(torch.int8)
    q_u8 = (q_s8.to(torch.int16) + 128).to(torch.uint8)
    zero_point_u8 = zero_point_s8 + 128
    return ObservedTorchRowwiseQ8(
        q_s8=q_s8.contiguous(),
        q_u8=q_u8.contiguous(),
        zero_point_s8=zero_point_s8.contiguous(),
        zero_point_u8=zero_point_u8.contiguous(),
        scale=scale.contiguous(),
    )


@dataclass(frozen=True)
class CanonicalPrefixHostQ8ProjectionReceipt:
    name: str
    k: int
    n: int
    d: int
    blob_total_bytes: int
    blob_sha256: str
    packed_body_sha256: str
    logical_weight_sha256: str
    weight_scale_sha256: str
    sumw_sha256: str
    bias_sha256: str
    cache_id: str
    layout_id: int
    format_version: int
    packer_version: str
    packer_source_sha256: str

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name:
            raise CanonicalPrefixHostQ8Error(
                "projection receipt name must be a non-empty str"
            )
        if any(type(value) is not int or value <= 0 for value in (
            self.k,
            self.n,
            self.d,
            self.blob_total_bytes,
            self.layout_id,
            self.format_version,
        )):
            raise CanonicalPrefixHostQ8Error(
                "projection receipt geometry must use positive exact ints"
            )
        if self.d != self.k // pf.K_BLOCK:
            raise CanonicalPrefixHostQ8Error(
                "projection receipt D must equal K/256"
            )
        for field_name in (
            "blob_sha256",
            "packed_body_sha256",
            "logical_weight_sha256",
            "weight_scale_sha256",
            "sumw_sha256",
            "bias_sha256",
        ):
            _require_sha256(
                getattr(self, field_name),
                path=f"projection_receipt.{field_name}",
            )
        if type(self.cache_id) is not str or not self.cache_id:
            raise CanonicalPrefixHostQ8Error(
                "projection receipt cache_id must be a non-empty str"
            )
        if (
            self.layout_id != api.LAYOUT_Q8
            or self.format_version != pf.PACK_FORMAT_VERSION
            or type(self.packer_version) is not str
            or not self.packer_version
        ):
            raise CanonicalPrefixHostQ8Error(
                "projection receipt pack identity drifted"
            )
        if (
            type(self.packer_source_sha256) is not str
            or _PACKER_SOURCE_SHA256.fullmatch(
                self.packer_source_sha256
            )
            is None
        ):
            raise CanonicalPrefixHostQ8Error(
                "projection receipt packer_source_sha256 must match the "
                "public handle's lowercase 16-hex truncated source digest"
            )


@dataclass(frozen=True)
class CanonicalPrefixHostQ8LayerNormReceipt:
    name: str
    gamma_sha256: str
    beta_sha256: str

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name:
            raise CanonicalPrefixHostQ8Error(
                "LayerNorm receipt name must be a non-empty str"
            )
        _require_sha256(
            self.gamma_sha256,
            path="layer_norm_receipt.gamma_sha256",
        )
        _require_sha256(
            self.beta_sha256,
            path="layer_norm_receipt.beta_sha256",
        )


@dataclass(frozen=True)
class CanonicalPrefixHostQ8AssetReceipt:
    model_id: str
    model_state_sha256: str
    manifest_sha256: str
    manifest_scope: str
    quantization_contract_id: str
    torch_version: str
    torchao_version: str
    projection_receipts: tuple[
        CanonicalPrefixHostQ8ProjectionReceipt, ...
    ]
    layer_norm_receipts: tuple[
        CanonicalPrefixHostQ8LayerNormReceipt, ...
    ]
    token_embedding_sha256: str
    position_embedding_sha256: str
    lm_head_weight_sha256: str
    tied_lm_head_reused: bool
    contract_id: str = HOST_Q8_CONTRACT_ID

    def __post_init__(self) -> None:
        if self.model_id != model_adapter.MODEL_ID:
            raise CanonicalPrefixHostQ8Error("asset receipt model_id drifted")
        _require_sha256(
            self.model_state_sha256,
            path="asset_receipt.model_state_sha256",
        )
        _require_sha256(
            self.manifest_sha256,
            path="asset_receipt.manifest_sha256",
        )
        if self.manifest_scope != model_adapter.MANIFEST_SCOPE:
            raise CanonicalPrefixHostQ8Error(
                "asset receipt manifest_scope drifted"
            )
        if (
            self.quantization_contract_id
            != model_adapter.Q8_QUANTIZATION_CONTRACT_ID
        ):
            raise CanonicalPrefixHostQ8Error(
                "asset receipt quantization contract drifted"
            )
        if (
            type(self.torch_version) is not str
            or not self.torch_version
            or type(self.torchao_version) is not str
            or not self.torchao_version
        ):
            raise CanonicalPrefixHostQ8Error(
                "asset receipt runtime versions must be non-empty strings"
            )
        if (
            type(self.projection_receipts) is not tuple
            or any(
                type(record) is not CanonicalPrefixHostQ8ProjectionReceipt
                for record in self.projection_receipts
            )
            or tuple(record.name for record in self.projection_receipts)
            != GPT2_Q8_PROJECTION_ORDER
        ):
            raise CanonicalPrefixHostQ8Error(
                "asset receipt needs the canonical 48 projections"
            )
        if (
            len(
                {
                    record.blob_sha256
                    for record in self.projection_receipts
                }
            )
            != 48
            or len(
                {record.cache_id for record in self.projection_receipts}
            )
            != 48
        ):
            raise CanonicalPrefixHostQ8Error(
                "asset receipt projection blob SHA and cache ID inventories "
                "must be distinct"
            )
        if (
            type(self.layer_norm_receipts) is not tuple
            or any(
                type(record) is not CanonicalPrefixHostQ8LayerNormReceipt
                for record in self.layer_norm_receipts
            )
            or tuple(record.name for record in self.layer_norm_receipts)
            != GPT2_LAYERNORM_ORDER
        ):
            raise CanonicalPrefixHostQ8Error(
                "asset receipt needs the canonical 25 LayerNorms"
            )
        _require_sha256(
            self.token_embedding_sha256,
            path="asset_receipt.token_embedding_sha256",
        )
        _require_sha256(
            self.position_embedding_sha256,
            path="asset_receipt.position_embedding_sha256",
        )
        _require_sha256(
            self.lm_head_weight_sha256,
            path="asset_receipt.lm_head_weight_sha256",
        )
        if (
            self.tied_lm_head_reused is not True
            or self.lm_head_weight_sha256
            != self.token_embedding_sha256
        ):
            raise CanonicalPrefixHostQ8Error(
                "asset receipt must reuse the exact tied lm-head"
            )
        if self.contract_id != HOST_Q8_CONTRACT_ID:
            raise CanonicalPrefixHostQ8Error(
                "asset receipt contract_id drifted"
            )

    @property
    def binding_sha256(self) -> str:
        payload = {
            "contract_id": self.contract_id,
            "model_id": self.model_id,
            "model_state_sha256": self.model_state_sha256,
            "manifest_sha256": self.manifest_sha256,
            "manifest_scope": self.manifest_scope,
            "quantization_contract_id": self.quantization_contract_id,
            "torch_version": self.torch_version,
            "torchao_version": self.torchao_version,
            "token_embedding_sha256": self.token_embedding_sha256,
            "position_embedding_sha256": self.position_embedding_sha256,
            "lm_head_weight_sha256": self.lm_head_weight_sha256,
            "tied_lm_head_reused": self.tied_lm_head_reused,
            "projections": [
                {
                    "name": record.name,
                    "k": record.k,
                    "n": record.n,
                    "d": record.d,
                    "blob_total_bytes": record.blob_total_bytes,
                    "blob_sha256": record.blob_sha256,
                    "packed_body_sha256": record.packed_body_sha256,
                    "logical_weight_sha256": (
                        record.logical_weight_sha256
                    ),
                    "weight_scale_sha256": record.weight_scale_sha256,
                    "sumw_sha256": record.sumw_sha256,
                    "bias_sha256": record.bias_sha256,
                    "cache_id": record.cache_id,
                    "layout_id": record.layout_id,
                    "format_version": record.format_version,
                    "packer_version": record.packer_version,
                    "packer_source_sha256": (
                        record.packer_source_sha256
                    ),
                }
                for record in self.projection_receipts
            ],
            "layer_norms": [
                {
                    "name": record.name,
                    "gamma_sha256": record.gamma_sha256,
                    "beta_sha256": record.beta_sha256,
                }
                for record in self.layer_norm_receipts
            ],
        }
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return _sha256_bytes(encoded)


@dataclass(frozen=True)
class CanonicalPrefixHostQ8RunReceipt:
    prompt_token_ids: tuple[int, ...]
    prompt_token_ids_sha256: str
    prompt_length: int
    qkv_batch_calls: int
    native_sdpa_calls: int
    layer_tail_batch_calls: int
    final_layer_norm_calls: int
    logical_projection_batch_calls: int
    logical_projection_row_equivalents: int
    asset_binding_sha256: str
    ingress_hidden_sha256: str
    key_cache_sha256s: tuple[str, ...]
    value_cache_sha256s: tuple[str, ...]
    final_hidden_sha256: str
    own_arm_label: str = HOST_Q8_OWN_ARM
    observed_torch_authority: str = (
        canonical_prefix.EXPERIMENTAL_CANONICAL_PREFIX_M7_AUTHORITY
    )
    executor_provenance_verified: bool = True
    m7_evidence_basis_only: bool = True
    m7_current_run_reproduced: bool = False
    canonical_prefix_equivalence_claimed: bool = False
    device_execution_claimed: bool = False
    product_route_eligible: bool = False
    default_route_eligible: bool = False
    high_performance: bool = False
    high_performance_batched: bool = False
    schema: str = HOST_Q8_RECEIPT_SCHEMA
    contract_id: str = HOST_Q8_CONTRACT_ID

    def __post_init__(self) -> None:
        if (
            type(self.prompt_token_ids) is not tuple
            or len(self.prompt_token_ids) != self.prompt_length
            or any(
                type(token_id) is not int
                or not 0 <= token_id < _VOCAB_SIZE
                for token_id in self.prompt_token_ids
            )
        ):
            raise CanonicalPrefixHostQ8Error(
                "run receipt prompt token inventory drifted"
            )
        expected_prompt_sha = _sha256_bytes(
            np.asarray(
                self.prompt_token_ids,
                dtype="<i8",
            ).tobytes(order="C")
        )
        if self.prompt_token_ids_sha256 != expected_prompt_sha:
            raise CanonicalPrefixHostQ8Error(
                "run receipt prompt token SHA drifted"
            )
        if (
            type(self.prompt_length) is not int
            or not 1 <= self.prompt_length <= _POSITION_COUNT
        ):
            raise CanonicalPrefixHostQ8Error(
                "run receipt prompt_length must be in [1,1024]"
            )
        expected = (
            ("qkv_batch_calls", self.qkv_batch_calls, GPT2_LAYER_COUNT),
            (
                "native_sdpa_calls",
                self.native_sdpa_calls,
                GPT2_LAYER_COUNT * self.prompt_length,
            ),
            (
                "layer_tail_batch_calls",
                self.layer_tail_batch_calls,
                GPT2_LAYER_COUNT,
            ),
            ("final_layer_norm_calls", self.final_layer_norm_calls, 1),
            (
                "logical_projection_batch_calls",
                self.logical_projection_batch_calls,
                4 * GPT2_LAYER_COUNT,
            ),
            (
                "logical_projection_row_equivalents",
                self.logical_projection_row_equivalents,
                4 * GPT2_LAYER_COUNT * self.prompt_length,
            ),
        )
        for field_name, actual, wanted in expected:
            if type(actual) is not int or actual != wanted:
                raise CanonicalPrefixHostQ8Error(
                    f"run receipt {field_name} must be {wanted}"
                )
        _require_sha256(
            self.asset_binding_sha256,
            path="run_receipt.asset_binding_sha256",
        )
        _require_sha256(
            self.ingress_hidden_sha256,
            path="run_receipt.ingress_hidden_sha256",
        )
        if (
            type(self.key_cache_sha256s) is not tuple
            or type(self.value_cache_sha256s) is not tuple
            or len(self.key_cache_sha256s) != GPT2_LAYER_COUNT
            or len(self.value_cache_sha256s) != GPT2_LAYER_COUNT
        ):
            raise CanonicalPrefixHostQ8Error(
                "run receipt needs exact 12-layer K/V SHA inventories"
            )
        for path, values in (
            ("key_cache_sha256s", self.key_cache_sha256s),
            ("value_cache_sha256s", self.value_cache_sha256s),
        ):
            for index, digest in enumerate(values):
                _require_sha256(
                    digest,
                    path=f"run_receipt.{path}[{index}]",
                )
        _require_sha256(
            self.final_hidden_sha256,
            path="run_receipt.final_hidden_sha256",
        )
        if (
            self.own_arm_label != HOST_Q8_OWN_ARM
            or self.observed_torch_authority
            != canonical_prefix.EXPERIMENTAL_CANONICAL_PREFIX_M7_AUTHORITY
        ):
            raise CanonicalPrefixHostQ8Error(
                "run receipt arm or quant authority drifted"
            )
        frozen = (
            ("executor_provenance_verified", True),
            ("m7_evidence_basis_only", True),
            ("m7_current_run_reproduced", False),
            ("canonical_prefix_equivalence_claimed", False),
            ("device_execution_claimed", False),
            ("product_route_eligible", False),
            ("default_route_eligible", False),
            ("high_performance", False),
            ("high_performance_batched", False),
        )
        for field_name, wanted in frozen:
            if getattr(self, field_name) is not wanted:
                raise CanonicalPrefixHostQ8Error(
                    f"run receipt {field_name} drifted"
                )
        if (
            self.schema != HOST_Q8_RECEIPT_SCHEMA
            or self.contract_id != HOST_Q8_CONTRACT_ID
        ):
            raise CanonicalPrefixHostQ8Error(
                "run receipt schema or contract_id drifted"
            )


@dataclass(frozen=True)
class CanonicalPrefixHostQ8Result:
    state: canonical_prefix.ExperimentalCanonicalPrefixState
    asset_receipt: CanonicalPrefixHostQ8AssetReceipt
    run_receipt: CanonicalPrefixHostQ8RunReceipt

    def __post_init__(self) -> None:
        if type(self.state) is not canonical_prefix.ExperimentalCanonicalPrefixState:
            raise CanonicalPrefixHostQ8Error(
                "M10 result state must be the exact public M8 state"
            )
        if type(self.asset_receipt) is not CanonicalPrefixHostQ8AssetReceipt:
            raise CanonicalPrefixHostQ8Error(
                "M10 result asset receipt has the wrong type"
            )
        if type(self.run_receipt) is not CanonicalPrefixHostQ8RunReceipt:
            raise CanonicalPrefixHostQ8Error(
                "M10 result run receipt has the wrong type"
            )
        if (
            self.run_receipt.asset_binding_sha256
            != self.asset_receipt.binding_sha256
        ):
            raise CanonicalPrefixHostQ8Error(
                "M10 result receipts disagree on asset binding"
            )
        state = self.state
        run = self.run_receipt
        schedule = state.schedule_evidence
        if (
            state.prompt_token_ids != run.prompt_token_ids
            or state.model_state_sha256
            != self.asset_receipt.model_state_sha256
            or state.quantization_contract_id
            != self.asset_receipt.quantization_contract_id
            or schedule.prompt_length != run.prompt_length
            or schedule.qkv_batch_calls != run.qkv_batch_calls
            or schedule.native_sdpa_calls != run.native_sdpa_calls
            or schedule.layer_tail_batch_calls
            != run.layer_tail_batch_calls
            or schedule.final_layer_norm_calls
            != run.final_layer_norm_calls
            or schedule.logical_projection_batch_calls
            != run.logical_projection_batch_calls
            or schedule.logical_projection_row_equivalents
            != run.logical_projection_row_equivalents
            or tuple(_array_sha256(value) for value in state.key_cache)
            != run.key_cache_sha256s
            or tuple(_array_sha256(value) for value in state.value_cache)
            != run.value_cache_sha256s
            or _array_sha256(state.final_hidden)
            != run.final_hidden_sha256
        ):
            raise CanonicalPrefixHostQ8Error(
                "M10 result state disagrees with its bound run receipt"
            )


@dataclass(frozen=True)
class _ProjectionMaterial:
    logical: torch.Tensor
    scale: torch.Tensor
    sumw: torch.Tensor
    bias: torch.Tensor
    receipt: CanonicalPrefixHostQ8ProjectionReceipt


def _projection_material(
    packed_weight: Any,
    bias: Any,
    *,
    name: str,
    manifest: _HostQ8ManifestProjection | None,
) -> _ProjectionMaterial:
    if type(packed_weight) is not api.PackedWeightHandle:
        raise CanonicalPrefixHostQ8Error(
            f"{name} packed weight must have the exact handle type"
        )
    if (
        packed_weight.layout_id != api.LAYOUT_Q8
        or packed_weight.format_version != pf.PACK_FORMAT_VERSION
        or type(packed_weight.blob) is not bytes
    ):
        raise CanonicalPrefixHostQ8Error(
            f"{name} packed weight is not the frozen Q8 blob format"
        )
    try:
        packed_weight.validate()
    except api.QuantizedApiError as error:
        raise CanonicalPrefixHostQ8Error(
            f"{name} packed handle validation failed"
        ) from error
    k, n, d = packed_weight.k, packed_weight.n, packed_weight.d
    if d != k // pf.K_BLOCK:
        raise CanonicalPrefixHostQ8Error(f"{name} handle D drifted")
    if (
        type(bias) is not np.ndarray
        or bias.dtype != np.float32
        or bias.shape != (n,)
        or not bias.flags.c_contiguous
        or not bool(
            np.logical_and.reduce(np.isfinite(bias).reshape(-1), initial=True)
        )
    ):
        raise CanonicalPrefixHostQ8Error(
            f"{name} bias must be finite C-fp32 [{n}]"
        )
    if manifest is not None and (
        bias.flags.writeable or type(_bytes_root(bias)) is not bytes
    ):
        raise CanonicalPrefixHostQ8Error(
            f"{name} bound bias must be readonly and bytes-rooted"
        )
    geometry = pf.blob_geometry(api.LAYOUT_Q8, k, n)
    blob = packed_weight.blob
    body = blob[
        geometry.packed_off : geometry.packed_off + geometry.packed_bytes
    ]
    scale_bytes = blob[
        geometry.scale_off : geometry.scale_off + geometry.scale_bytes
    ]
    sumw_bytes = blob[
        geometry.sumw_off : geometry.sumw_off + geometry.sumw_bytes
    ]
    logical = unpack_q8x4x2(
        torch.frombuffer(bytearray(body), dtype=torch.int8),
        k,
        n,
    ).contiguous()
    logical_sha256 = _sha256_bytes(logical.numpy().tobytes(order="C"))
    if logical_sha256 != packed_weight.weight_sha256:
        raise CanonicalPrefixHostQ8Error(
            f"{name} logical SHA disagrees with prepared handle semantics"
        )
    repacked = pack_q8x4x2(logical).numpy().tobytes(order="C")
    if repacked != body:
        raise CanonicalPrefixHostQ8Error(
            f"{name} public pack/unpack body round-trip failed"
        )
    if _sha256_bytes(scale_bytes) != packed_weight.scale_sha256:
        raise CanonicalPrefixHostQ8Error(
            f"{name} scale SHA disagrees with handle"
        )
    scale = torch.frombuffer(
        bytearray(scale_bytes),
        dtype=torch.float32,
    ).reshape(d, n).contiguous()
    if (
        not bool(torch.isfinite(scale).all())
        or bool(torch.signbit(scale).any())
    ):
        raise CanonicalPrefixHostQ8Error(
            f"{name} scale must be finite, nonnegative, and not negative zero"
        )
    sumw = torch.frombuffer(
        bytearray(sumw_bytes),
        dtype=torch.int32,
    ).reshape(d, n).contiguous()
    semantic_sumw = pf.sumw_for(logical).contiguous()
    if not torch.equal(sumw, semantic_sumw):
        raise CanonicalPrefixHostQ8Error(
            f"{name} blob sumw disagrees with unpacked logical weight"
        )
    bias_sha256 = _array_sha256(bias)
    body_sha256 = _sha256_bytes(body)
    scale_sha256 = _sha256_bytes(scale_bytes)
    sumw_sha256 = _sha256_bytes(sumw_bytes)
    if manifest is not None:
        if type(manifest) is not _HostQ8ManifestProjection:
            raise CanonicalPrefixHostQ8Error(
                f"{name} manifest record has the wrong exact type"
            )
        expected_layer = int(name.split(".")[2])
        expected_module = name.removeprefix(
            f"transformer.h.{expected_layer}."
        )
        expected = (
            manifest.name == name,
            type(manifest.layer) is int,
            manifest.layer == expected_layer,
            type(manifest.module) is str,
            manifest.module == expected_module,
            type(manifest.k) is int,
            type(manifest.n) is int,
            type(manifest.d) is int,
            (manifest.k, manifest.n, manifest.d) == (k, n, d),
            type(manifest.blob_total_bytes) is int,
            manifest.blob_total_bytes == len(blob) == geometry.total_bytes,
            manifest.input_blob_sha256 == packed_weight.blob_sha256,
            manifest.packed_body_sha256 == body_sha256,
            manifest.wscale_sha256 == scale_sha256,
            manifest.sumw_sha256 == sumw_sha256,
            manifest.bias_sha256 == bias_sha256,
        )
        if not all(expected):
            raise CanonicalPrefixHostQ8Error(
                f"{name} disagrees with public manifest provenance"
            )
    bias_tensor = torch.from_numpy(
        np.array(bias, dtype=np.float32, order="C", copy=True)
    )
    return _ProjectionMaterial(
        logical=logical,
        scale=scale,
        sumw=sumw,
        bias=bias_tensor,
        receipt=CanonicalPrefixHostQ8ProjectionReceipt(
            name=name,
            k=k,
            n=n,
            d=d,
            blob_total_bytes=len(blob),
            blob_sha256=packed_weight.blob_sha256,
            packed_body_sha256=body_sha256,
            logical_weight_sha256=logical_sha256,
            weight_scale_sha256=scale_sha256,
            sumw_sha256=sumw_sha256,
            bias_sha256=bias_sha256,
            cache_id=packed_weight.cache_id,
            layout_id=packed_weight.layout_id,
            format_version=packed_weight.format_version,
            packer_version=packed_weight.packer_version,
            packer_source_sha256=packed_weight.packer_source_sha256,
        ),
    )


def host_q8_corrected_projection(
    rows: torch.Tensor,
    packed_weight: api.PackedWeightHandle,
    bias: np.ndarray,
) -> torch.Tensor:
    """Execute one public host Q8 projection with variable-ZP correction."""
    rows = _require_rows(
        rows,
        width=packed_weight.k,
        path="projection.rows",
    )
    material = _projection_material(
        packed_weight,
        bias,
        name="public_host_q8_projection",
        manifest=None,
    )
    quantized = observed_torch_rowwise_q8(rows)
    activation = quantized.q_u8.to(torch.int64)
    zero_point = quantized.zero_point_u8.to(torch.int64)
    accumulator = torch.zeros(
        (rows.shape[0], packed_weight.n),
        dtype=torch.float32,
    )
    for depth in range(packed_weight.d):
        section = slice(
            depth * pf.K_BLOCK,
            (depth + 1) * pf.K_BLOCK,
        )
        logical_group = material.logical[section].to(torch.int64)
        raw = activation[:, section] @ logical_group
        corrected = (
            raw
            - zero_point[:, None]
            * material.sumw[depth].to(torch.int64)[None, :]
        )
        term = corrected.to(torch.float32) * material.scale[depth]
        accumulator = accumulator + term
    return (
        accumulator * quantized.scale[:, None] + material.bias[None, :]
    ).to(torch.float32).contiguous()


@dataclass(frozen=True)
class _BindingGuard:
    model_identity: int
    assets_identity: int
    binding_sha256: str


def _validate_bound_assets(
    value: Any,
    manifest_json: bytes,
) -> tuple[
    generation.ResidentGPT2Q8GenerationModel,
    CanonicalPrefixHostQ8AssetReceipt,
    tuple[_HostQ8ManifestProjection, ...],
]:
    if type(value) is not generation.ResidentGPT2Q8GenerationModel:
        raise CanonicalPrefixHostQ8Error(
            "generation_model must have the exact public generation type"
        )
    assets = value.assets
    if type(assets) is not model_adapter.ResidentGPT2Q8Assets:
        raise CanonicalPrefixHostQ8Error(
            "generation_model.assets must have the exact public asset type"
        )
    provenance = assets.provenance
    if type(provenance) is not model_adapter.ResidentGPT2Q8Provenance:
        raise CanonicalPrefixHostQ8Error(
            "assets provenance must have the exact public type"
        )
    if (
        provenance.model_id != model_adapter.MODEL_ID
        or provenance.manifest_scope != model_adapter.MANIFEST_SCOPE
        or provenance.quantization_contract_id
        != model_adapter.Q8_QUANTIZATION_CONTRACT_ID
    ):
        raise CanonicalPrefixHostQ8Error(
            "assets provenance disagrees with the frozen model contract"
        )
    _require_sha256(
        provenance.model_state_sha256,
        path="provenance.model_state_sha256",
    )
    _require_sha256(
        provenance.manifest_sha256,
        path="provenance.manifest_sha256",
    )
    manifest_records = _parse_manifest_projections(
        manifest_json,
        expected_manifest_sha256=provenance.manifest_sha256,
        expected_model_state_sha256=provenance.model_state_sha256,
    )
    if (
        type(assets.projections) is not MappingProxyType
        or tuple(assets.projections) != GPT2_Q8_PROJECTION_ORDER
        or type(provenance.projection_blob_sha256s) is not tuple
        or type(provenance.projection_cache_ids) is not tuple
        or len(provenance.projection_blob_sha256s) != 48
        or len(provenance.projection_cache_ids) != 48
    ):
        raise CanonicalPrefixHostQ8Error(
            "assets must expose the canonical immutable 48 projections"
        )
    projection_receipts = []
    for index, name in enumerate(GPT2_Q8_PROJECTION_ORDER):
        projection = assets.projections[name]
        if type(projection) is not GPT2Q8Projection:
            raise CanonicalPrefixHostQ8Error(
                f"{name} projection record has the wrong exact type"
            )
        handle = projection.packed_weight
        if (
            handle.blob_sha256
            != provenance.projection_blob_sha256s[index]
            or handle.cache_id != provenance.projection_cache_ids[index]
        ):
            raise CanonicalPrefixHostQ8Error(
                f"{name} handle disagrees with provenance tuples"
            )
        material = _projection_material(
            handle,
            projection.bias,
            name=name,
            manifest=manifest_records[index],
        )
        projection_receipts.append(material.receipt)
    if (
        type(assets.layer_norms) is not MappingProxyType
        or tuple(assets.layer_norms) != GPT2_LAYERNORM_ORDER
    ):
        raise CanonicalPrefixHostQ8Error(
            "assets must expose the canonical immutable 25 LayerNorms"
        )
    layer_norm_receipts = []
    for name in GPT2_LAYERNORM_ORDER:
        layer_norm = assets.layer_norms[name]
        if type(layer_norm) is not GPT2LayerNorm:
            raise CanonicalPrefixHostQ8Error(
                f"{name} LayerNorm has the wrong exact record type"
            )
        gamma = _require_immutable_fp32_array(
            layer_norm.gamma,
            shape=(GPT2_HIDDEN_SIZE,),
            path=f"{name}.gamma",
        )
        beta = _require_immutable_fp32_array(
            layer_norm.beta,
            shape=(GPT2_HIDDEN_SIZE,),
            path=f"{name}.beta",
        )
        layer_norm_receipts.append(
            CanonicalPrefixHostQ8LayerNormReceipt(
                name=name,
                gamma_sha256=_array_sha256(gamma),
                beta_sha256=_array_sha256(beta),
            )
        )
    token_embedding = _require_immutable_fp32_array(
        value.token_embedding,
        shape=(_VOCAB_SIZE, GPT2_HIDDEN_SIZE),
        path="generation_model.token_embedding",
    )
    position_embedding = _require_immutable_fp32_array(
        value.position_embedding,
        shape=(_POSITION_COUNT, GPT2_HIDDEN_SIZE),
        path="generation_model.position_embedding",
    )
    if value.lm_head_weight is not token_embedding:
        raise CanonicalPrefixHostQ8Error(
            "generation model must reuse the exact WTE object as lm_head"
        )
    receipt = CanonicalPrefixHostQ8AssetReceipt(
        model_id=provenance.model_id,
        model_state_sha256=provenance.model_state_sha256,
        manifest_sha256=provenance.manifest_sha256,
        manifest_scope=provenance.manifest_scope,
        quantization_contract_id=provenance.quantization_contract_id,
        torch_version=provenance.torch_version,
        torchao_version=provenance.torchao_version,
        projection_receipts=tuple(projection_receipts),
        layer_norm_receipts=tuple(layer_norm_receipts),
        token_embedding_sha256=_array_sha256(token_embedding),
        position_embedding_sha256=_array_sha256(position_embedding),
        lm_head_weight_sha256=_array_sha256(value.lm_head_weight),
        tied_lm_head_reused=True,
    )
    return value, receipt, manifest_records


def _binding_guard(
    model: generation.ResidentGPT2Q8GenerationModel,
    receipt: CanonicalPrefixHostQ8AssetReceipt,
) -> _BindingGuard:
    return _BindingGuard(
        model_identity=id(model),
        assets_identity=id(model.assets),
        binding_sha256=receipt.binding_sha256,
    )


class ResidentGPT2CanonicalPrefixHostQ8Executor:
    """Stateful exact-shape executor for one bound M8 canonical-prefix run."""

    def __init__(self) -> None:
        raise CanonicalPrefixHostQ8Error(
            "use bind_resident_gpt2_canonical_prefix_host_q8"
        )

    @classmethod
    def _from_bound(
        cls,
        model: generation.ResidentGPT2Q8GenerationModel,
        receipt: CanonicalPrefixHostQ8AssetReceipt,
        manifest_records: tuple[_HostQ8ManifestProjection, ...],
    ) -> ResidentGPT2CanonicalPrefixHostQ8Executor:
        instance = object.__new__(cls)
        instance._model = model
        instance._assets = model.assets
        instance._asset_receipt = receipt
        instance._manifest_records = manifest_records
        instance._guard = _binding_guard(model, receipt)
        instance._phase = "qkv"
        instance._layer = 0
        instance._sdpa_step = 0
        instance._prompt_length = None
        instance._qkv_calls = 0
        instance._sdpa_calls = 0
        instance._tail_calls = 0
        instance._final_ln_calls = 0
        instance._projection_calls = 0
        instance._projection_row_equivalents = 0
        return instance

    @property
    def asset_receipt(self) -> CanonicalPrefixHostQ8AssetReceipt:
        self._require_live()
        return self._asset_receipt

    @property
    def binding_guard(self) -> _BindingGuard:
        self._require_live()
        return self._guard

    def _require_live(self) -> None:
        if self._phase == "closed":
            raise CanonicalPrefixHostQ8Error("host Q8 executor is closed")
        if self._phase == "poisoned":
            raise CanonicalPrefixHostQ8Error("host Q8 executor is poisoned")

    def _poison(self) -> None:
        if self._phase != "closed":
            self._phase = "poisoned"

    def _projection(
        self,
        layer: int,
        suffix: str,
        rows: torch.Tensor,
    ) -> torch.Tensor:
        name = f"transformer.h.{layer}.{suffix}"
        index = layer * len(_PROJECTION_SUFFIXES) + (
            _PROJECTION_SUFFIXES.index(suffix)
        )
        projection = self._assets.projections[name]
        manifest = self._manifest_records[index]
        material = _projection_material(
            projection.packed_weight,
            projection.bias,
            name=name,
            manifest=manifest,
        )
        quantized = observed_torch_rowwise_q8(rows)
        activation = quantized.q_u8.to(torch.int64)
        zero_point = quantized.zero_point_u8.to(torch.int64)
        accumulator = torch.zeros(
            (rows.shape[0], projection.packed_weight.n),
            dtype=torch.float32,
        )
        for depth in range(projection.packed_weight.d):
            section = slice(
                depth * pf.K_BLOCK,
                (depth + 1) * pf.K_BLOCK,
            )
            logical_group = material.logical[section].to(torch.int64)
            raw = activation[:, section] @ logical_group
            corrected = (
                raw
                - zero_point[:, None]
                * material.sumw[depth].to(torch.int64)[None, :]
            )
            accumulator = accumulator + (
                corrected.to(torch.float32) * material.scale[depth]
            )
        output = (
            accumulator * quantized.scale[:, None]
            + material.bias[None, :]
        ).to(torch.float32).contiguous()
        self._projection_calls += 1
        self._projection_row_equivalents += int(rows.shape[0])
        return output

    def _layer_norm(
        self,
        name: str,
        rows: torch.Tensor,
    ) -> torch.Tensor:
        record = self._assets.layer_norms[name]
        gamma = torch.from_numpy(
            np.array(record.gamma, dtype=np.float32, order="C", copy=True)
        )
        beta = torch.from_numpy(
            np.array(record.beta, dtype=np.float32, order="C", copy=True)
        )
        return torch_functional.layer_norm(
            rows,
            (GPT2_HIDDEN_SIZE,),
            gamma,
            beta,
            1.0e-5,
        ).to(torch.float32).contiguous()

    def experimental_canonical_prefix_batched_qkv(
        self,
        layer: int,
        hidden: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        try:
            self._require_live()
            if (
                self._phase != "qkv"
                or type(layer) is not int
                or layer != self._layer
            ):
                raise CanonicalPrefixHostQ8Error(
                    "batched_qkv call order or layer drifted"
                )
            if type(hidden) is not np.ndarray or hidden.ndim != 2:
                raise CanonicalPrefixHostQ8Error(
                    "batched_qkv hidden must be a rank-2 NumPy array"
                )
            prompt_length = hidden.shape[0]
            if (
                prompt_length <= 0
                or hidden.shape[1] != GPT2_HIDDEN_SIZE
            ):
                raise CanonicalPrefixHostQ8Error(
                    "batched_qkv hidden shape drifted"
                )
            if self._prompt_length is None:
                self._prompt_length = prompt_length
            elif self._prompt_length != prompt_length:
                raise CanonicalPrefixHostQ8Error(
                    "batched_qkv prompt length changed between layers"
                )
            rows = _numpy_to_torch(
                hidden,
                shape=(prompt_length, GPT2_HIDDEN_SIZE),
                path="batched_qkv.hidden",
            )
            normalized = self._layer_norm(
                f"transformer.h.{layer}.ln_1",
                rows,
            )
            qkv = self._projection(
                layer,
                "attn.c_attn",
                normalized,
            ).reshape(
                prompt_length,
                3,
                GPT2_HEAD_COUNT,
                GPT2_HEAD_DIM,
            )
            outputs = tuple(
                _torch_to_numpy(
                    qkv[:, index].permute(1, 0, 2).unsqueeze(0)
                )
                for index in range(3)
            )
            self._qkv_calls += 1
            self._sdpa_step = 0
            self._phase = "sdpa"
            return outputs
        except BaseException:
            self._poison()
            raise

    def experimental_canonical_prefix_native_sdpa(
        self,
        query: np.ndarray,
        key: np.ndarray,
        value: np.ndarray,
        *,
        attn_mask: None,
        dropout_p: float,
        is_causal: bool,
        scale: None,
    ) -> np.ndarray:
        try:
            self._require_live()
            if self._phase != "sdpa" or self._prompt_length is None:
                raise CanonicalPrefixHostQ8Error(
                    "native_sdpa call is outside its state-machine phase"
                )
            if (
                attn_mask is not None
                or type(dropout_p) is not float
                or dropout_p != 0.0
                or type(is_causal) is not bool
                or is_causal
                or scale is not None
            ):
                raise CanonicalPrefixHostQ8Error(
                    "native_sdpa kwargs drifted from the M8 Q1-prefix contract"
                )
            prefix_length = self._sdpa_step + 1
            one_shape = (
                1,
                GPT2_HEAD_COUNT,
                1,
                GPT2_HEAD_DIM,
            )
            prefix_shape = (
                1,
                GPT2_HEAD_COUNT,
                prefix_length,
                GPT2_HEAD_DIM,
            )
            q = _numpy_to_torch(
                query,
                shape=one_shape,
                path="native_sdpa.query",
            )
            k = _numpy_to_torch(
                key,
                shape=prefix_shape,
                path="native_sdpa.key",
            )
            v = _numpy_to_torch(
                value,
                shape=prefix_shape,
                path="native_sdpa.value",
            )
            output = torch_functional.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                scale=None,
            )
            self._sdpa_step += 1
            self._sdpa_calls += 1
            if self._sdpa_step == self._prompt_length:
                self._phase = "tail"
            return _torch_to_numpy(output)
        except BaseException:
            self._poison()
            raise

    def experimental_canonical_prefix_batched_layer_tail(
        self,
        layer: int,
        hidden: np.ndarray,
        merged_context: np.ndarray,
    ) -> np.ndarray:
        try:
            self._require_live()
            if (
                self._phase != "tail"
                or self._prompt_length is None
                or type(layer) is not int
                or layer != self._layer
            ):
                raise CanonicalPrefixHostQ8Error(
                    "batched_layer_tail call order or layer drifted"
                )
            shape = (self._prompt_length, GPT2_HIDDEN_SIZE)
            rows = _numpy_to_torch(
                hidden,
                shape=shape,
                path="batched_layer_tail.hidden",
            )
            context = _numpy_to_torch(
                merged_context,
                shape=shape,
                path="batched_layer_tail.merged_context",
            )
            attention = self._projection(
                layer,
                "attn.c_proj",
                context,
            )
            attention_residual = rows + attention
            normalized = self._layer_norm(
                f"transformer.h.{layer}.ln_2",
                attention_residual,
            )
            cfc = self._projection(layer, "mlp.c_fc", normalized)
            gelu = (
                0.5
                * cfc
                * (
                    1.0
                    + torch.tanh(
                        math.sqrt(2.0 / math.pi)
                        * (
                            cfc
                            + 0.044715
                            * torch.pow(cfc, 3.0)
                        )
                    )
                )
            )
            mlp = self._projection(layer, "mlp.c_proj", gelu)
            output = (attention_residual + mlp).to(torch.float32)
            self._tail_calls += 1
            self._layer += 1
            self._phase = (
                "final" if self._layer == GPT2_LAYER_COUNT else "qkv"
            )
            return _torch_to_numpy(output)
        except BaseException:
            self._poison()
            raise

    def experimental_canonical_prefix_final_layer_norm(
        self,
        hidden: np.ndarray,
    ) -> np.ndarray:
        try:
            self._require_live()
            if self._phase != "final" or self._prompt_length is None:
                raise CanonicalPrefixHostQ8Error(
                    "final_layer_norm call is outside its final phase"
                )
            rows = _numpy_to_torch(
                hidden,
                shape=(self._prompt_length, GPT2_HIDDEN_SIZE),
                path="final_layer_norm.hidden",
            )
            output = self._layer_norm("transformer.ln_f", rows)
            self._final_ln_calls += 1
            self._phase = "complete"
            return _torch_to_numpy(output)
        except BaseException:
            self._poison()
            raise

    def _require_complete(self) -> None:
        self._require_live()
        if (
            self._phase != "complete"
            or self._prompt_length is None
            or self._qkv_calls != GPT2_LAYER_COUNT
            or self._sdpa_calls
            != GPT2_LAYER_COUNT * self._prompt_length
            or self._tail_calls != GPT2_LAYER_COUNT
            or self._final_ln_calls != 1
            or self._projection_calls != 4 * GPT2_LAYER_COUNT
            or self._projection_row_equivalents
            != 4 * GPT2_LAYER_COUNT * self._prompt_length
        ):
            raise CanonicalPrefixHostQ8Error(
                "host Q8 executor did not complete the exact M8 schedule"
            )

    def close(self) -> None:
        if self._phase == "closed":
            return
        self._model = None
        self._assets = None
        self._asset_receipt = None
        self._manifest_records = None
        self._guard = None
        self._phase = "closed"


def bind_resident_gpt2_canonical_prefix_host_q8(
    generation_model: generation.ResidentGPT2Q8GenerationModel,
    manifest_json: bytes,
) -> ResidentGPT2CanonicalPrefixHostQ8Executor:
    """Validate and bind one exact generation model to a host-Q8 executor."""
    model, receipt, manifest_records = _validate_bound_assets(
        generation_model,
        manifest_json,
    )
    return ResidentGPT2CanonicalPrefixHostQ8Executor._from_bound(
        model,
        receipt,
        manifest_records,
    )


def _require_prompt(value: Any) -> tuple[int, ...]:
    if type(value) is not tuple or not 1 <= len(value) <= _POSITION_COUNT:
        raise CanonicalPrefixHostQ8Error(
            "prompt_token_ids must be a non-empty exact tuple of length <= 1024"
        )
    for index, token_id in enumerate(value):
        if type(token_id) is not int or not 0 <= token_id < _VOCAB_SIZE:
            raise CanonicalPrefixHostQ8Error(
                f"prompt_token_ids[{index}] is not an in-range exact int"
            )
    return value


def run_bound_resident_gpt2_canonical_prefix_host_q8(
    generation_model: generation.ResidentGPT2Q8GenerationModel,
    manifest_json: bytes,
    prompt_token_ids: tuple[int, ...],
) -> CanonicalPrefixHostQ8Result:
    """Run one fully bound public M8 prefix and return derived M10 receipts."""
    prompt = _require_prompt(prompt_token_ids)
    executor = bind_resident_gpt2_canonical_prefix_host_q8(
        generation_model,
        manifest_json,
    )
    try:
        asset_receipt = executor.asset_receipt
        guard = executor.binding_guard
        positions = np.arange(len(prompt), dtype=np.int64)
        tokens = np.asarray(prompt, dtype=np.int64)
        hidden = np.array(
            generation_model.token_embedding[tokens]
            + generation_model.position_embedding[positions],
            dtype=np.float32,
            order="C",
            copy=True,
        )
        state = canonical_prefix.run_experimental_canonical_prefix(
            executor=executor,
            hidden=hidden,
            prompt_token_ids=prompt,
            model_state_sha256=asset_receipt.model_state_sha256,
            quantization_contract_id=(
                asset_receipt.quantization_contract_id
            ),
        )
        executor._require_complete()
        _, post_receipt, post_manifest_records = _validate_bound_assets(
            generation_model,
            manifest_json,
        )
        post_guard = _binding_guard(generation_model, post_receipt)
        if (
            post_guard != guard
            or post_receipt != asset_receipt
            or post_manifest_records != executor._manifest_records
        ):
            raise CanonicalPrefixHostQ8Error(
                "bound model or assets changed during canonical-prefix run"
            )
        run_receipt = CanonicalPrefixHostQ8RunReceipt(
            prompt_token_ids=prompt,
            prompt_token_ids_sha256=_sha256_bytes(
                np.asarray(prompt, dtype="<i8").tobytes(order="C")
            ),
            prompt_length=len(prompt),
            qkv_batch_calls=executor._qkv_calls,
            native_sdpa_calls=executor._sdpa_calls,
            layer_tail_batch_calls=executor._tail_calls,
            final_layer_norm_calls=executor._final_ln_calls,
            logical_projection_batch_calls=executor._projection_calls,
            logical_projection_row_equivalents=(
                executor._projection_row_equivalents
            ),
            asset_binding_sha256=asset_receipt.binding_sha256,
            ingress_hidden_sha256=_array_sha256(hidden),
            key_cache_sha256s=tuple(
                _array_sha256(value) for value in state.key_cache
            ),
            value_cache_sha256s=tuple(
                _array_sha256(value) for value in state.value_cache
            ),
            final_hidden_sha256=_array_sha256(state.final_hidden),
        )
        result = CanonicalPrefixHostQ8Result(
            state=state,
            asset_receipt=asset_receipt,
            run_receipt=run_receipt,
        )
    except BaseException as body_error:
        try:
            executor.close()
        except BaseException as close_error:
            raise body_error from close_error
        raise
    executor.close()
    return result
