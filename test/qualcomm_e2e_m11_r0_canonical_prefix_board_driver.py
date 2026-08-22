"""One-shot physical-board driver for the M11 R0 structural claim.

Importing this module is host-local and inert.  The live path is entered only
when its exact opt-in environment variable is ``1`` and the byte source seal
has already been verified.  R0 does not establish numeric equivalence,
performance, product eligibility, or a default route.
"""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
from typing import Any, Callable

from test import qualcomm_e2e_m11_i72_r0m_inert_contract as i72_contract


SCHEMA = "helion.qualcomm.e2e_m11.r0_board_driver.v1"
SOURCE_SEAL_SCHEMA = "helion.qualcomm.e2e_m11.r0_source_seal.v1"
LIVE_ENV = "HELION_QUALCOMM_E2E_M11_R0_SINGLE_AUTHORIZED_ATTEMPT"
SEAL_DIGEST_ENV = "HELION_QUALCOMM_E2E_M11_R0_SOURCE_SEAL_SHA256"
OUTPUT_ENV = "HELION_QUALCOMM_E2E_M11_R0_REDACTED_OUTPUT"
PURPOSE = "M11-R0-STRUCTURAL-PROVENANCE-PHYSICAL-BOARD-GATE"
GIT_TIP = "f7c2027801dbcb3d7e74ca6df32de58fc8cabe50"
SOURCE_PROVENANCE = "BYTE_FROZEN_UNCOMMITTED"
LOCK_MODULE_SHA256 = (
    "9b1271492d9c51fda84697f8a6e2822caea73c9651bf23404a4f24fc35709c42"
)
REPO_ROOT = Path(__file__).resolve().parents[1]
SIBLING_ROOT = Path("/home/kevin/helion-torch-gapb-verify")
LOCK_MODULE_PATH = (
    SIBLING_ROOT
    / "test/qualcomm_phase_d/phase_f_b9_freeze/"
    "phase_f_b9_1_board_lock.py"
)
SOURCE_SEAL_PATH = (
    REPO_ROOT / "test/qualcomm_e2e_m11_r0_source_seal.json"
)
LOCK_LOGICAL_PATH = (
    "sibling:test/qualcomm_phase_d/phase_f_b9_freeze/"
    "phase_f_b9_1_board_lock.py"
)
MEASURED_LOGICAL_PATH = (
    "repo:helion/_compiler/qualcomm/"
    "resident_gpt2_experimental_canonical_prefix_measured_q8.py"
)
DRIVER_LOGICAL_PATH = (
    "repo:test/qualcomm_e2e_m11_r0_canonical_prefix_board_driver.py"
)
TEST_LOGICAL_PATH = (
    "repo:test/test_qualcomm_hexagon_e2e_m11_r0_canonical_prefix_board.py"
)
MODEL_MANIFEST_LOGICAL_PATH = (
    "repo:helion/_compiler/qualcomm/"
    "phase_d_model_manifests/Q8_model_manifest.json"
)

NOT_ATTEMPTED_PREFLIGHT_FAILED = "NOT_ATTEMPTED_PREFLIGHT_FAILED"
ATTEMPT_CONSUMED_INFRA_PRE_BUILD = "ATTEMPT_CONSUMED_INFRA_PRE_BUILD"
ATTEMPT_CONSUMED_INFRA_PRE_SESSION = "ATTEMPT_CONSUMED_INFRA_PRE_SESSION"
ATTEMPT_CONSUMED_INFRA_PRE_SAMPLE = "ATTEMPT_CONSUMED_INFRA_PRE_SAMPLE"
ATTEMPT_CONSUMED_AFTER_SAMPLE_FAILURE = (
    "ATTEMPT_CONSUMED_AFTER_SAMPLE_FAILURE"
)
R0_STRUCTURAL_REJECT = "R0_STRUCTURAL_REJECT"
R0_STRUCTURAL_PROVENANCE_PASS = "R0_STRUCTURAL_PROVENANCE_PASS"

PROMPT = (464, 360, 4303, 4539, 262, 19887, 13)
RUN_COUNTS = (12, 84, 12, 1, 48, 336)
ASSET_BINDING_SHA256 = (
    "87d16f8cf3687a698aa4ad0c5e82477bc29d8d3f2bb9e0dc889dbab2fedc35e4"
)
FINAL_HIDDEN_SHA256 = (
    "c952aaf793ca30cd1c51c18dd3fe5ce9308925bee2b984f7e95ba0849c62a51c"
)
FIRST_TOKEN_ID = 198
FIRST_LOGITS_SHA256 = (
    "aa89394a7cdf163a9780be293d33f906863ef44549901d102846506a78193462"
)
I8_ORACLE_SCHEMA = (
    "helion.qualcomm.e2e_m11.i8_offboard_canonical_decode_numeric_oracle.v1"
)
I9_NUMERIC_SUMMARY_SCHEMA = (
    "helion.qualcomm.e2e_m11.i9_canonical_decode_numeric_comparison.v1"
)
I9_NUMERIC_SUMMARY_SCOPE = "EXACT_CANONICAL_PREFIX_ONE_DECODE"
I8_ORACLE_CLASSIFICATION = "REFERENCE_ONLY"
I8_MAX_NEW_TOKENS = 2
I8_GENERATED_TOKEN_IDS = (198, 198)
I8_SELECTION_LOGITS_SHA256S = (
    FIRST_LOGITS_SHA256,
    "244d87315af877efe7be0fca86557713f57efaef1a51102bf9319c84d9bf082a",
)
I8_DECODE_INGRESS_SHA256S = (
    "44b55a6e09de6dc5228571db8c79a9e650f619140d1064035f04687b4345d1cd",
)
I8_REFERENCE_NUMERIC_OPERATION_COUNT = 433
I8_REFERENCE_KV_APPEND_COUNT = 192
I8_REFERENCE_MATERIALIZATION_COUNT = 1
I8_REFERENCE_ARENA_COUNT = 15
I8_REFERENCE_TEMPORARY_COUNT = 470
MODEL_STATE_SHA256 = (
    "dba84d2c855de566de82c528dfbb95cca860ca1e9fe345cfc0abbb53fb7460af"
)
MANIFEST_SHA256 = (
    "4ae4e58bcd19085ad738f38af476014e4d8e66b15a706ca5f76b7b73962ea8a0"
)
KV_INVENTORY_SHA256 = (
    "27449492a746b1e2df669df8fc6d78673b94007028c5fefc7078fd12cff5cef1"
)
Q8_CONTRACT_ID = (
    "torchao.int8_dynamic_activation.int8_weight.per_group_256."
    "symmetric_weight.asymmetric_activation.v1"
)
RUNTIME_VERSIONS = {
    "numpy": "2.4.4",
    "torch": "2.12.0+cpu",
    "torchao": "0.17.0+git02105d46",
    "transformers": "5.0.0rc1",
}
HEXAGON_COMPILER_VERSION = "QuIC LLVM Hexagon Clang version 19.0.07"
HEXAGON_DSP_ARCH = "v73"
NDK_COMPILER_VERSION = (
    "Android (12470979, +pgo, +bolt, +lto, +mlgo, based on r522817c) "
    "clang version 18.0.3 "
    "(https://android.googlesource.com/toolchain/llvm-project "
    "d8003a456d14a3deb8054cdaa529ffbf02d9b262)"
)
SDK_BASENAME = "6.5.0.0"
NDK_BASENAME = "android-ndk-r27c"
MIN_AVAILABLE_RAM_BYTES = 8 * 1024**3

SNAPSHOT_LOGICAL = (
    ".cache/huggingface/hub/models--openai-community--gpt2/"
    "snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e"
)
STATE_BLOB_LOGICAL = (
    ".cache/huggingface/hub/models--openai-community--gpt2/blobs/"
    "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
)
CONFIG_BLOB_LOGICAL = (
    ".cache/huggingface/hub/models--openai-community--gpt2/blobs/"
    "10c66461e4c109db5a2196bff4bb59be30396ed8"
)
STATE_SHA256 = (
    "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
)
CONFIG_SHA256 = (
    "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4"
)

REQUIRED_SEAL_PATHS = {
    LOCK_LOGICAL_PATH,
    MEASURED_LOGICAL_PATH,
    DRIVER_LOGICAL_PATH,
    TEST_LOGICAL_PATH,
    MODEL_MANIFEST_LOGICAL_PATH,
    "repo:helion/_compiler/qualcomm/resident_gpt2.py",
    (
        "repo:helion/_compiler/qualcomm/"
        "resident_gpt2_experimental_canonical_prefix.py"
    ),
    (
        "repo:helion/_compiler/qualcomm/"
        "resident_gpt2_experimental_canonical_prefix_host_q8.py"
    ),
    "repo:helion/_compiler/qualcomm/resident_gpt2_generation.py",
    "repo:helion/_compiler/qualcomm/resident_gpt2_model.py",
    "repo:helion/_compiler/qualcomm/device/abi.py",
    "repo:helion/_compiler/qualcomm/device/hexagon_bridge.py",
    "repo:helion/_compiler/qualcomm/device/hexagon_cross.py",
    "repo:helion/_compiler/qualcomm/device/hexagon_device_tensor.py",
    "repo:helion/_compiler/qualcomm/device/hexagon_runner.py",
    "repo:helion/_compiler/qualcomm/device_runner.py",
    "repo:helion/_compiler/qualcomm/hexagon_device.py",
    "repo:helion/_compiler/qualcomm/fused.py",
    "repo:helion/_compiler/qualcomm/f32_epilogue.py",
    "repo:helion/_compiler/qualcomm/matmul_graph_transform.py",
    "repo:helion/_compiler/qualcomm/numerics_status.py",
    "repo:helion/_compiler/qualcomm/pack_format.py",
    "repo:helion/_compiler/qualcomm/q4_partial.py",
    "repo:helion/_compiler/qualcomm/q8_partial.py",
    "repo:helion/_compiler/qualcomm/quantized_api.py",
    "repo:helion/_compiler/qualcomm/routing.py",
    "repo:helion/_compiler/qualcomm/weight_pack.py",
    (
        "repo:helion/_compiler/qualcomm/device/"
        "hexagon_session_observe.py"
    ),
    *{
        f"repo:helion/_compiler/qualcomm/device/{name}"
        for name in (
            "helion_f32_epilogue.h",
            "helion_hexagon.h",
            "helion_hexagon.idl",
            "helion_hexagon_abi.h",
            "helion_hexagon_skel.c",
            "helion_hexagon_stub.c",
            "helion_jit_abi.h",
            "helion_pack_format.h",
            "helion_q4_partial.h",
            "helion_q8_partial.h",
            "helion_resident.c",
            "helion_resident.h",
            "helion_resident_attention_native.c",
            "helion_resident_embedding_native.c",
            "helion_resident_cache_maint.h",
            "helion_resident_coherency.h",
            "helion_resident_kernels.c",
            "helion_resident_layernorm_native.c",
            "helion_resident_map_plan.h",
            "helion_resident_map_registry.h",
            "helion_resident_mlp_native.c",
            "helion_resident_q8_native.c",
            "helion_resident_symmetric_requant_native.c",
            "helion_vtcm.c",
            "helion_vtcm.h",
            "runner.cpp",
            "skel_wrapper.c",
        )
    },
}

_ATTEMPT_CONSUMED = False


class PreflightError(RuntimeError):
    """A host-only prerequisite failed before the board lock was acquired."""


@dataclass(frozen=True)
class LockLease:
    token: str
    record: dict[str, object]


class ConsumedAcquireError(RuntimeError):
    """The canonical lock exists for us although its ledger append failed."""

    def __init__(self, lease: LockLease) -> None:
        super().__init__("canonical acquire failed after publishing our lock")
        self.lease = lease


class SingleCallStages:
    """Fail loud if build, session, or sample is attempted more than once."""

    def __init__(self) -> None:
        self.counts = {"build": 0, "session": 0, "sample": 0}

    def call(
        self,
        stage: str,
        operation: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if stage not in self.counts:
            raise ValueError("unknown one-shot stage")
        if self.counts[stage] != 0:
            raise RuntimeError(f"{stage} was already attempted")
        self.counts[stage] += 1
        return operation(*args, **kwargs)


PreparedM10 = i72_contract.PreparedM10


@dataclass(frozen=True)
class I8ReferenceOracleRecord:
    """Immutable off-board canonical-decode oracle evidence."""

    schema: str
    classification: str
    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    selection_logits_sha256s: tuple[str, ...]
    decode_ingress_sha256s: tuple[str, ...]
    asset_binding_sha256: str
    model_state_sha256: str
    manifest_sha256: str
    imported_final_hidden_sha256: str
    kv_inventory_sha256: str
    m10_run_counts: tuple[int, ...]
    max_new_tokens: int
    finish_reason: str
    canonical_prefix_seeded: bool
    canonical_prefix_host_to_resident_row_count: int
    decode_token_step_count: int
    decode_terminal_materialization_count: int
    reference_numeric_operation_count: int
    reference_kv_append_count: int
    reference_materialization_count: int
    reference_arena_count: int
    reference_temporary_count: int
    live_reference_resource_count: int
    reference_arena_release_exact: bool
    reference_temporary_release_exact: bool
    borrowed_runner_close_count: int
    performance_claimed: bool
    product_route_eligible: bool
    default_route_eligible: bool
    device_execution_claimed: bool
    m7_evidence_basis_only: bool
    m7_current_run_reproduced: bool
    executor_provenance_verified: bool
    canonical_prefix_equivalence_claimed: bool


@dataclass(frozen=True)
class I9NumericSummary:
    schema: str
    scope: str
    oracle_exact: bool
    prompt_exact: bool
    generated_tokens_exact: bool
    ordered_logits_exact: bool
    decode_ingress_exact: bool
    imported_prefix_anchor_exact: bool
    generation_shape_exact: bool
    decode_counts_exact: bool
    honesty_scope_exact: bool
    all_exact: bool


@dataclass(frozen=True)
class HostEnvironment:
    cfg: Any
    cross_toolchain: Any
    ndk_toolchain: Any
    runtime_identity: dict[str, object]


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def capture_selector_f32_be(
    step_index: int,
    logits: object,
    sink: Callable[[int, bytes], object],
) -> tuple[int, str]:
    """Select a token while emitting one immutable ordered-logits capture."""
    import numpy as np

    if (
        type(step_index) is not int
        or step_index < 0
        or type(logits) is not np.ndarray
        or logits.dtype != np.dtype(np.float32)
        or logits.shape != (1, 50257)
        or not logits.flags.c_contiguous
        or not callable(sink)
    ):
        raise PreflightError("ordered-logits capture input is malformed")
    if not bool(np.isfinite(logits).all()):
        raise PreflightError("ordered-logits capture input is malformed")

    token_id = int(np.argmax(logits[0]))
    little_endian = logits.astype(np.dtype("<f4"), copy=False)
    digest = hashlib.sha256(
        memoryview(little_endian).cast("B")
    ).hexdigest()
    payload = logits.astype(np.dtype(">f4"), copy=True).tobytes(order="C")
    if type(payload) is not bytes or len(payload) != 50257 * 4:
        raise PreflightError("ordered-logits capture conversion failed")

    try:
        accepted = sink(step_index, payload)
    except Exception:
        raise PreflightError("ordered-logits capture sink failed") from None
    if accepted is not None:
        raise PreflightError("ordered-logits capture sink failed")
    return token_id, digest


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        type(value) is str
        and re.fullmatch(r"[0-9a-f]{64}", value) is not None
    )


def _logical_path(name: str) -> Path:
    if name.startswith("repo:"):
        relative = name.removeprefix("repo:")
        root = REPO_ROOT
    elif name.startswith("sibling:"):
        relative = name.removeprefix("sibling:")
        root = SIBLING_ROOT
    else:
        raise PreflightError("source seal path namespace is invalid")
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise PreflightError("source seal path is not logical-relative")
    return root / candidate


def verify_source_seal(
    expected_digest: str,
    *,
    seal_path: Path = SOURCE_SEAL_PATH,
) -> dict[str, object]:
    if not _is_sha256(expected_digest):
        raise PreflightError("mandatory source seal digest is malformed")
    seal_bytes = seal_path.read_bytes()
    if _sha256_bytes(seal_bytes) != expected_digest:
        raise PreflightError("source seal byte digest drifted")
    try:
        seal = json.loads(seal_bytes)
    except json.JSONDecodeError as error:
        raise PreflightError("source seal is not JSON") from error
    if (
        type(seal) is not dict
        or seal.get("schema") != SOURCE_SEAL_SCHEMA
        or seal.get("source_provenance") != SOURCE_PROVENANCE
        or seal.get("git_tip_base_only") is not True
        or seal.get("git_tip") != GIT_TIP
    ):
        raise PreflightError("source seal provenance header drifted")
    files = seal.get("files")
    if type(files) is not dict or not REQUIRED_SEAL_PATHS <= set(files):
        raise PreflightError("source seal runtime inventory is incomplete")
    for logical_name, expected_sha256 in files.items():
        if type(logical_name) is not str or not _is_sha256(expected_sha256):
            raise PreflightError("source seal entry is malformed")
        if _file_sha256(_logical_path(logical_name)) != expected_sha256:
            raise PreflightError("source-sealed byte input drifted")
    if files.get(LOCK_LOGICAL_PATH) != LOCK_MODULE_SHA256:
        raise PreflightError("canonical lock module seal drifted")
    return seal


def _forbidden_durable_markers(encoded: str) -> tuple[str, ...]:
    findings: list[str] = []
    rules = {
        "ipv4_port": r"\b(?:\d{1,3}\.){3}\d{1,3}:\d+\b",
        "home_path": r"/home/",
        "raw_session_id": r'"session_id"\s*:',
        "raw_allocation_id": r'"allocation_id"\s*:',
        "raw_fd": r'"fd"\s*:',
        "raw_dsp_addr": r'"dsp_addr"\s*:',
        "raw_adb_processes": r'"adb_procs"\s*:',
        "raw_uuid_token": (
            r"\b[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-"
            r"[89ab][0-9a-f]{3}-[0-9a-f]{12}\b"
        ),
    }
    for label, pattern in rules.items():
        if re.search(pattern, encoded, flags=re.IGNORECASE):
            findings.append(label)
    hostname = socket.gethostname()
    if hostname and hostname in encoded:
        findings.append("hostname")
    return tuple(sorted(findings))


def assert_durable_redacted(payload: object) -> None:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    findings = _forbidden_durable_markers(encoded)
    if findings:
        raise ValueError(
            "durable observation contains forbidden raw provenance classes"
        )


def scanner_self_test() -> None:
    controls = (
        {"value": "198.51.100.7:5555"},
        {"value": "/home/synthetic/secret"},
        {"session_id": "synthetic"},
        {"allocation_id": "synthetic"},
        {"fd": 71},
        {"dsp_addr": 1234},
        {"adb_procs": ["synthetic"]},
        {"value": "12345678-1234-4abc-8abc-1234567890ab"},
        {"value": socket.gethostname()},
    )
    observed: set[str] = set()
    for control in controls:
        encoded = json.dumps(
            control,
            sort_keys=True,
            separators=(",", ":"),
        )
        findings = set(_forbidden_durable_markers(encoded))
        if not findings:
            raise PreflightError("durable scanner positive control failed")
        observed.update(findings)
    expected = {
        "ipv4_port",
        "home_path",
        "raw_session_id",
        "raw_allocation_id",
        "raw_fd",
        "raw_dsp_addr",
        "raw_adb_processes",
        "raw_uuid_token",
        "hostname",
    }
    if observed != expected:
        raise PreflightError("durable scanner finding inventory drifted")
    assert_durable_redacted(
        {
            "storage_label": "resident_storage_0001",
            "session_label": "resident_session_0001",
            "fd_count": 0,
            "classification": R0_STRUCTURAL_PROVENANCE_PASS,
        }
    )


def _stable_stat(
    path: Path,
    *,
    follow_symlinks: bool = True,
) -> tuple[int, ...]:
    value = path.stat() if follow_symlinks else path.lstat()
    return (
        value.st_mode,
        value.st_dev,
        value.st_ino,
        value.st_nlink,
        value.st_uid,
        value.st_gid,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _cache_paths() -> dict[str, Path]:
    home_root = Path.home()
    snapshot = home_root / SNAPSHOT_LOGICAL
    return {
        "state_link": snapshot / "model.safetensors",
        "config_link": snapshot / "config.json",
        "state_blob": home_root / STATE_BLOB_LOGICAL,
        "config_blob": home_root / CONFIG_BLOB_LOGICAL,
        "manifest": _logical_path(MODEL_MANIFEST_LOGICAL_PATH),
    }


def _cache_identity() -> tuple[
    dict[str, tuple[int, ...]],
    dict[str, str],
]:
    paths = _cache_paths()
    if (
        not paths["state_link"].is_symlink()
        or paths["state_link"].resolve(strict=True) != paths["state_blob"]
        or not paths["config_link"].is_symlink()
        or paths["config_link"].resolve(strict=True) != paths["config_blob"]
    ):
        raise PreflightError("frozen model cache symlink identity drifted")
    stats = {
        "state_link_lstat": _stable_stat(
            paths["state_link"],
            follow_symlinks=False,
        ),
        "state_link_stat": _stable_stat(paths["state_link"]),
        "config_link_lstat": _stable_stat(
            paths["config_link"],
            follow_symlinks=False,
        ),
        "config_link_stat": _stable_stat(paths["config_link"]),
        "state_blob": _stable_stat(paths["state_blob"]),
        "config_blob": _stable_stat(paths["config_blob"]),
        "manifest": _stable_stat(paths["manifest"]),
    }
    hashes = {
        name: _file_sha256(path)
        for name, path in paths.items()
    }
    expected = {
        "state_link": STATE_SHA256,
        "config_link": CONFIG_SHA256,
        "state_blob": STATE_SHA256,
        "config_blob": CONFIG_SHA256,
        "manifest": MANIFEST_SHA256,
    }
    if hashes != expected:
        raise PreflightError("frozen model cache content drifted")
    return stats, hashes


def _tensor_guard(torch: Any, tensor: Any) -> tuple[object, ...]:
    storage = tensor.untyped_storage()
    relative_start = tensor.storage_offset() * tensor.element_size()
    relative_end = relative_start + tensor.numel() * tensor.element_size()
    content = tensor.detach().cpu().contiguous().numpy().tobytes(order="C")
    return (
        id(tensor),
        tensor._version,
        int(storage._cdata),
        storage.data_ptr(),
        relative_start,
        relative_end,
        tuple(tensor.shape),
        tuple(tensor.stride()),
        str(tensor.dtype),
        str(tensor.device),
        _sha256_bytes(content),
    )


def _capture_tensor_guards(
    torch: Any,
    state: dict[str, Any],
    expected_shapes: dict[str, tuple[int, ...]],
) -> dict[str, tuple[object, ...]]:
    if tuple(state) != tuple(expected_shapes):
        raise PreflightError("model state inventory drifted")
    guards: dict[str, tuple[object, ...]] = {}
    for name, shape in expected_shapes.items():
        tensor = state[name]
        if (
            type(tensor) is not torch.Tensor
            or tensor.device.type != "cpu"
            or tensor.layout is not torch.strided
            or tensor.dtype is not torch.float32
            or tuple(tensor.shape) != shape
            or not tensor.is_contiguous()
            or not bool(torch.isfinite(tensor).all())
        ):
            raise PreflightError("model tensor metadata drifted")
        guards[name] = _tensor_guard(torch, tensor)
    if len(guards) != 149:
        raise PreflightError("model tensor guard inventory is not 149")
    return guards


class _TripwireRunner:
    def __init__(self) -> None:
        self.touched = False

    def __getattr__(self, name: str) -> Any:
        self.touched = True
        raise PreflightError(
            f"M10 max_new_tokens=1 unexpectedly touched runner method {name}"
        )


def _kv_inventory_digest(run_receipt: Any) -> str:
    encoded = json.dumps(
        {
            "key_cache_sha256s": list(run_receipt.key_cache_sha256s),
            "value_cache_sha256s": list(run_receipt.value_cache_sha256s),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return _sha256_bytes(encoded)


def _honesty_exact(schedule: Any, *, provenance: bool) -> bool:
    return (
        schedule.executor_provenance_verified is provenance
        and schedule.m7_evidence_basis_only is True
        and schedule.m7_current_run_reproduced is False
        and schedule.canonical_prefix_equivalence_claimed is False
        and schedule.device_execution_claimed is False
        and schedule.product_route_eligible is False
        and schedule.default_route_eligible is False
        and schedule.high_performance is False
        and schedule.high_performance_batched is False
    )


def rebuild_m10_prelock() -> PreparedM10:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    import numpy
    import torch
    import torchao
    import transformers
    from transformers import GPT2LMHeadModel

    from helion._compiler.qualcomm import (
        resident_gpt2_experimental_canonical_prefix as m8,
    )
    from helion._compiler.qualcomm import (
        resident_gpt2_experimental_canonical_prefix_host_q8 as m10,
    )
    from helion._compiler.qualcomm import (
        resident_gpt2_experimental_canonical_prefix_measured_q8 as m11,
    )
    from helion._compiler.qualcomm import (
        resident_gpt2_generation as generation,
    )
    from helion._compiler.qualcomm import resident_gpt2_model as model_adapter

    observed_versions = {
        "numpy": str(numpy.__version__),
        "torch": str(torch.__version__),
        "torchao": str(torchao.__version__),
        "transformers": str(transformers.__version__),
    }
    if observed_versions != RUNTIME_VERSIONS:
        raise PreflightError("frozen runtime versions drifted")
    cache_stats, cache_hashes = _cache_identity()
    paths = _cache_paths()
    manifest_json = paths["manifest"].read_bytes()
    model = GPT2LMHeadModel.from_pretrained(
        paths["state_link"].parent,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.float32,
    ).eval()
    state = model.state_dict()
    expected_shapes = dict(model_adapter.GPT2_STATE_SHAPES)
    tensor_guards = _capture_tensor_guards(
        torch,
        state,
        expected_shapes,
    )
    assets = model_adapter.build_resident_gpt2_q8_assets(
        state.items(),
        manifest_json,
    )
    if (
        assets.provenance.model_state_sha256 != MODEL_STATE_SHA256
        or assets.provenance.manifest_sha256 != MANIFEST_SHA256
        or assets.provenance.quantization_contract_id != Q8_CONTRACT_ID
    ):
        raise PreflightError("M10 asset provenance anchors drifted")
    bound_model = generation.build_resident_gpt2_q8_generation_model(
        assets,
        state.items(),
    )
    prefix_result = (
        m10.run_bound_resident_gpt2_canonical_prefix_host_q8(
            bound_model,
            manifest_json,
            PROMPT,
        )
    )
    tripwire = _TripwireRunner()
    first = bound_model.generate_from_experimental_canonical_prefix(
        tripwire,
        prefix_result.state,
        max_new_tokens=1,
        eos_token_id=None,
    )
    run = prefix_result.run_receipt
    schedule = prefix_result.state.schedule_evidence
    observed_counts = (
        run.qkv_batch_calls,
        run.native_sdpa_calls,
        run.layer_tail_batch_calls,
        run.final_layer_norm_calls,
        run.logical_projection_batch_calls,
        run.logical_projection_row_equivalents,
    )
    if (
        type(prefix_result.state) is not m8.ExperimentalCanonicalPrefixState
        or prefix_result.state.prompt_token_ids != PROMPT
        or run.prompt_token_ids != PROMPT
        or observed_counts != RUN_COUNTS
        or prefix_result.asset_receipt.binding_sha256
        != ASSET_BINDING_SHA256
        or prefix_result.asset_receipt.model_state_sha256
        != MODEL_STATE_SHA256
        or prefix_result.asset_receipt.manifest_sha256
        != MANIFEST_SHA256
        or prefix_result.asset_receipt.quantization_contract_id
        != Q8_CONTRACT_ID
        or run.final_hidden_sha256 != FINAL_HIDDEN_SHA256
        or first.generated_token_ids != (FIRST_TOKEN_ID,)
        or first.selection_logits_sha256s != (FIRST_LOGITS_SHA256,)
        or first.canonical_prefix_seeded is not False
        or first.canonical_prefix_host_to_resident_row_count != 0
        or first.resident_decode_token_step_count != 0
        or first.resident_decode_terminal_materialization_count != 0
        or len(first.generated_token_ids) != 1
        or len(first.selection_logits_sha256s) != 1
        or tripwire.touched
        or _kv_inventory_digest(run) != KV_INVENTORY_SHA256
        or not _honesty_exact(schedule, provenance=False)
        or not _honesty_exact(run, provenance=True)
    ):
        raise PreflightError("exact M10 offboard anchors drifted")
    prepared = PreparedM10(
        torch=torch,
        m8=m8,
        m11=m11,
        generation=generation,
        model_adapter=model_adapter,
        bound_model=bound_model,
        prefix_result=prefix_result,
        state=state,
        expected_shapes=expected_shapes,
        cache_stats=cache_stats,
        cache_hashes=cache_hashes,
        tensor_guards=tensor_guards,
    )
    verify_prepared_unchanged(prepared)
    return prepared


def verify_prepared_unchanged(prepared: PreparedM10) -> None:
    cache_stats, cache_hashes = _cache_identity()
    tensor_guards = _capture_tensor_guards(
        prepared.torch,
        prepared.state,
        prepared.expected_shapes,
    )
    if (
        cache_stats != prepared.cache_stats
        or cache_hashes != prepared.cache_hashes
        or tensor_guards != prepared.tensor_guards
    ):
        raise PreflightError("model cache or tensor identity changed")


def _assert_i8_prepared_m10_exact(prepared: PreparedM10) -> None:
    if type(prepared) is not PreparedM10:
        raise PreflightError("I8 requires an exact prepared M10 input")
    verify_prepared_unchanged(prepared)
    prefix = prepared.prefix_result
    state = prefix.state
    run = prefix.run_receipt
    schedule = state.schedule_evidence
    observed_counts = (
        run.qkv_batch_calls,
        run.native_sdpa_calls,
        run.layer_tail_batch_calls,
        run.final_layer_norm_calls,
        run.logical_projection_batch_calls,
        run.logical_projection_row_equivalents,
    )
    if (
        type(state) is not prepared.m8.ExperimentalCanonicalPrefixState
        or type(prepared.bound_model)
        is not prepared.generation.ResidentGPT2Q8GenerationModel
        or state.prompt_token_ids != PROMPT
        or run.prompt_token_ids != PROMPT
        or observed_counts != RUN_COUNTS
        or prefix.asset_receipt.binding_sha256 != ASSET_BINDING_SHA256
        or prefix.asset_receipt.model_state_sha256 != MODEL_STATE_SHA256
        or prefix.asset_receipt.manifest_sha256 != MANIFEST_SHA256
        or prefix.asset_receipt.quantization_contract_id != Q8_CONTRACT_ID
        or state.model_state_sha256 != MODEL_STATE_SHA256
        or state.quantization_contract_id != Q8_CONTRACT_ID
        or run.final_hidden_sha256 != FINAL_HIDDEN_SHA256
        or _kv_inventory_digest(run) != KV_INVENTORY_SHA256
        or not _honesty_exact(schedule, provenance=False)
        or not _honesty_exact(run, provenance=True)
    ):
        raise PreflightError("I8 prepared M10 anchors drifted")


def _i8_expected_kv_append_records() -> tuple[
    tuple[str, int, int, int], ...
]:
    prompt = tuple(
        (role, layer, position, position + 1)
        for position in range(len(PROMPT))
        for layer in range(12)
        for role in ("key_kv", "value_kv")
    )
    decode = tuple(
        (role, layer, len(PROMPT), len(PROMPT) + 1)
        for layer in range(12)
        for role in ("key_kv", "value_kv")
    )
    return prompt + decode


def _expected_i8_reference_oracle_record() -> I8ReferenceOracleRecord:
    return I8ReferenceOracleRecord(
        schema=I8_ORACLE_SCHEMA,
        classification=I8_ORACLE_CLASSIFICATION,
        prompt_token_ids=PROMPT,
        generated_token_ids=I8_GENERATED_TOKEN_IDS,
        selection_logits_sha256s=I8_SELECTION_LOGITS_SHA256S,
        decode_ingress_sha256s=I8_DECODE_INGRESS_SHA256S,
        asset_binding_sha256=ASSET_BINDING_SHA256,
        model_state_sha256=MODEL_STATE_SHA256,
        manifest_sha256=MANIFEST_SHA256,
        imported_final_hidden_sha256=FINAL_HIDDEN_SHA256,
        kv_inventory_sha256=KV_INVENTORY_SHA256,
        m10_run_counts=RUN_COUNTS,
        max_new_tokens=I8_MAX_NEW_TOKENS,
        finish_reason="max_new_tokens",
        canonical_prefix_seeded=True,
        canonical_prefix_host_to_resident_row_count=168,
        decode_token_step_count=1,
        decode_terminal_materialization_count=1,
        reference_numeric_operation_count=(
            I8_REFERENCE_NUMERIC_OPERATION_COUNT
        ),
        reference_kv_append_count=I8_REFERENCE_KV_APPEND_COUNT,
        reference_materialization_count=(
            I8_REFERENCE_MATERIALIZATION_COUNT
        ),
        reference_arena_count=I8_REFERENCE_ARENA_COUNT,
        reference_temporary_count=I8_REFERENCE_TEMPORARY_COUNT,
        live_reference_resource_count=0,
        reference_arena_release_exact=True,
        reference_temporary_release_exact=True,
        borrowed_runner_close_count=0,
        performance_claimed=False,
        product_route_eligible=False,
        default_route_eligible=False,
        device_execution_claimed=False,
        m7_evidence_basis_only=True,
        m7_current_run_reproduced=False,
        executor_provenance_verified=False,
        canonical_prefix_equivalence_claimed=False,
    )


def _assert_i8_reference_oracle_record_exact(
    record: I8ReferenceOracleRecord,
) -> None:
    if type(record) is not I8ReferenceOracleRecord:
        raise PreflightError("I8 oracle record type drifted")
    tuple_fields = (
        record.prompt_token_ids,
        record.generated_token_ids,
        record.selection_logits_sha256s,
        record.decode_ingress_sha256s,
        record.m10_run_counts,
    )
    integer_fields = (
        record.max_new_tokens,
        record.canonical_prefix_host_to_resident_row_count,
        record.decode_token_step_count,
        record.decode_terminal_materialization_count,
        record.reference_numeric_operation_count,
        record.reference_kv_append_count,
        record.reference_materialization_count,
        record.reference_arena_count,
        record.reference_temporary_count,
        record.live_reference_resource_count,
        record.borrowed_runner_close_count,
    )
    boolean_fields = (
        record.canonical_prefix_seeded,
        record.reference_arena_release_exact,
        record.reference_temporary_release_exact,
        record.performance_claimed,
        record.product_route_eligible,
        record.default_route_eligible,
        record.device_execution_claimed,
        record.m7_evidence_basis_only,
        record.m7_current_run_reproduced,
        record.executor_provenance_verified,
        record.canonical_prefix_equivalence_claimed,
    )
    if (
        not all(type(value) is tuple for value in tuple_fields)
        or not all(type(value) is int for value in integer_fields)
        or not all(type(value) is bool for value in boolean_fields)
        or record != _expected_i8_reference_oracle_record()
    ):
        raise PreflightError("I8 oracle record does not match frozen evidence")


def _validate_i9_oracle_shape(record: I8ReferenceOracleRecord) -> None:
    if type(record) is not I8ReferenceOracleRecord:
        raise PreflightError("I9 oracle input type drifted")
    digest_fields = (
        record.asset_binding_sha256,
        record.model_state_sha256,
        record.manifest_sha256,
        record.imported_final_hidden_sha256,
        record.kv_inventory_sha256,
    )
    digest_tuples = (
        record.selection_logits_sha256s,
        record.decode_ingress_sha256s,
    )
    token_tuples = (
        record.prompt_token_ids,
        record.generated_token_ids,
    )
    integer_fields = (
        record.max_new_tokens,
        record.canonical_prefix_host_to_resident_row_count,
        record.decode_token_step_count,
        record.decode_terminal_materialization_count,
        record.reference_numeric_operation_count,
        record.reference_kv_append_count,
        record.reference_materialization_count,
        record.reference_arena_count,
        record.reference_temporary_count,
        record.live_reference_resource_count,
        record.borrowed_runner_close_count,
    )
    boolean_fields = (
        record.canonical_prefix_seeded,
        record.reference_arena_release_exact,
        record.reference_temporary_release_exact,
        record.performance_claimed,
        record.product_route_eligible,
        record.default_route_eligible,
        record.device_execution_claimed,
        record.m7_evidence_basis_only,
        record.m7_current_run_reproduced,
        record.executor_provenance_verified,
        record.canonical_prefix_equivalence_claimed,
    )
    if (
        type(record.schema) is not str
        or type(record.classification) is not str
        or type(record.finish_reason) is not str
        or any(type(value) is not tuple for value in token_tuples)
        or any(
            type(token) is not int
            for values in token_tuples
            for token in values
        )
        or any(type(value) is not tuple for value in digest_tuples)
        or any(
            not _is_sha256(digest)
            for values in digest_tuples
            for digest in values
        )
        or any(not _is_sha256(value) for value in digest_fields)
        or type(record.m10_run_counts) is not tuple
        or any(type(value) is not int for value in record.m10_run_counts)
        or any(type(value) is not int for value in integer_fields)
        or any(type(value) is not bool for value in boolean_fields)
    ):
        raise PreflightError("I9 oracle input is malformed")


def _i9_false_numeric_summary() -> I9NumericSummary:
    return I9NumericSummary(
        schema=I9_NUMERIC_SUMMARY_SCHEMA,
        scope=I9_NUMERIC_SUMMARY_SCOPE,
        oracle_exact=False,
        prompt_exact=False,
        generated_tokens_exact=False,
        ordered_logits_exact=False,
        decode_ingress_exact=False,
        imported_prefix_anchor_exact=False,
        generation_shape_exact=False,
        decode_counts_exact=False,
        honesty_scope_exact=False,
        all_exact=False,
    )


def compare_i9_numeric(
    oracle: I8ReferenceOracleRecord,
    measurement: object,
) -> I9NumericSummary:
    """Compare one measured physical result to the exact I8 host oracle."""
    from helion._compiler.qualcomm import resident_gpt2_generation as generation
    from helion._compiler.qualcomm import (
        resident_gpt2_experimental_canonical_prefix_measured_q8 as measured,
    )

    if type(oracle) is not I8ReferenceOracleRecord:
        raise PreflightError("I9 oracle input type drifted")
    if type(measurement) is not measured.MeasuredR0GenerationResult:
        raise PreflightError("I9 measurement input type drifted")
    result = measurement.generation_result
    receipt = measurement.receipt
    if (
        type(result)
        is not generation.ExperimentalCanonicalPrefixGenerationResult
        or type(receipt) is not measured.MeasuredR0Receipt
    ):
        raise PreflightError("I9 measured generation input type drifted")

    _validate_i9_oracle_shape(oracle)
    token_tuples = (
        result.prompt_token_ids,
        result.generated_token_ids,
        result.all_token_ids,
        receipt.prompt_token_ids,
        receipt.generated_token_ids,
    )
    digest_tuples = (
        result.selection_logits_sha256s,
        result.decode_ingress_sha256s,
    )
    result_integer_fields = (
        result.max_new_tokens,
        result.canonical_prefix_host_to_resident_row_count,
        result.resident_decode_token_step_count,
        result.resident_decode_terminal_materialization_count,
        receipt.generated_token_count,
        receipt.selection_logits_count,
        receipt.generation_seed_row_count,
        receipt.generation_decode_step_count,
        receipt.generation_materialization_count,
    )
    result_boolean_fields = (
        result.canonical_prefix_seeded,
        result.high_performance,
        result.product_route_eligible,
        result.default_route_eligible,
        result.device_execution_claimed,
        result.m7_evidence_basis_only,
        result.m7_current_run_reproduced,
        result.executor_provenance_verified,
        result.canonical_prefix_equivalence_claimed,
        receipt.board_authoritative,
        receipt.control,
        receipt.generation_seeded,
    )
    if (
        any(type(value) is not tuple for value in token_tuples)
        or any(
            type(token) is not int
            for values in token_tuples
            for token in values
        )
        or any(type(value) is not tuple for value in digest_tuples)
        or any(
            not _is_sha256(digest)
            for values in digest_tuples
            for digest in values
        )
        or not _is_sha256(result.imported_final_hidden_sha256)
        or type(result.finish_reason) is not str
        or (
            result.eos_token_id is not None
            and type(result.eos_token_id) is not int
        )
        or type(result.orchestration_scope) is not str
        or type(result.orchestration_contract_id) is not str
        or type(receipt.schema) is not str
        or type(receipt.evidence_level) is not str
        or any(type(value) is not int for value in result_integer_fields)
        or any(type(value) is not bool for value in result_boolean_fields)
    ):
        raise PreflightError("I9 measured generation input is malformed")

    try:
        _assert_i8_reference_oracle_record_exact(oracle)
    except PreflightError:
        return _i9_false_numeric_summary()

    prompt_exact = (
        result.prompt_token_ids
        == receipt.prompt_token_ids
        == oracle.prompt_token_ids
    )
    generated_tokens_exact = (
        result.generated_token_ids
        == receipt.generated_token_ids
        == oracle.generated_token_ids
    )
    ordered_logits_exact = (
        result.selection_logits_sha256s
        == oracle.selection_logits_sha256s
    )
    decode_ingress_exact = (
        result.decode_ingress_sha256s
        == oracle.decode_ingress_sha256s
    )
    imported_prefix_anchor_exact = (
        result.imported_final_hidden_sha256
        == oracle.imported_final_hidden_sha256
    )
    generation_shape_exact = (
        result.all_token_ids
        == result.prompt_token_ids + result.generated_token_ids
        and result.max_new_tokens == oracle.max_new_tokens
        and result.eos_token_id is None
        and result.finish_reason == oracle.finish_reason
        and result.canonical_prefix_seeded
        is oracle.canonical_prefix_seeded
        and result.canonical_prefix_host_to_resident_row_count
        == oracle.canonical_prefix_host_to_resident_row_count
        and receipt.generated_token_count
        == len(result.generated_token_ids)
        and receipt.selection_logits_count
        == len(result.selection_logits_sha256s)
        and receipt.generation_seeded
        is result.canonical_prefix_seeded
        and receipt.generation_seed_row_count
        == result.canonical_prefix_host_to_resident_row_count
    )
    decode_counts_exact = (
        result.resident_decode_token_step_count
        == oracle.decode_token_step_count
        and result.resident_decode_terminal_materialization_count
        == oracle.decode_terminal_materialization_count
        and receipt.generation_decode_step_count
        == result.resident_decode_token_step_count
        and receipt.generation_materialization_count
        == result.resident_decode_terminal_materialization_count
    )
    honesty_scope_exact = (
        result.high_performance is False
        and result.product_route_eligible is False
        and result.default_route_eligible is False
        and result.device_execution_claimed is False
        and result.m7_evidence_basis_only is True
        and result.m7_current_run_reproduced is False
        and result.executor_provenance_verified is False
        and result.canonical_prefix_equivalence_claimed is False
        and result.orchestration_scope
        == generation.EXPERIMENTAL_CANONICAL_PREFIX_GENERATION_SCOPE
        and result.orchestration_contract_id
        == generation.EXPERIMENTAL_CANONICAL_PREFIX_GENERATION_CONTRACT_ID
        and receipt.schema == measured.R0_SCHEMA
        and receipt.evidence_level == "MEASURED"
        and receipt.board_authoritative is True
        and receipt.control is False
    )
    axes = (
        True,
        prompt_exact,
        generated_tokens_exact,
        ordered_logits_exact,
        decode_ingress_exact,
        imported_prefix_anchor_exact,
        generation_shape_exact,
        decode_counts_exact,
        honesty_scope_exact,
    )
    return I9NumericSummary(
        schema=I9_NUMERIC_SUMMARY_SCHEMA,
        scope=I9_NUMERIC_SUMMARY_SCOPE,
        oracle_exact=True,
        prompt_exact=prompt_exact,
        generated_tokens_exact=generated_tokens_exact,
        ordered_logits_exact=ordered_logits_exact,
        decode_ingress_exact=decode_ingress_exact,
        imported_prefix_anchor_exact=imported_prefix_anchor_exact,
        generation_shape_exact=generation_shape_exact,
        decode_counts_exact=decode_counts_exact,
        honesty_scope_exact=honesty_scope_exact,
        all_exact=all(value is True for value in axes),
    )


def build_i8_reference_oracle_record(
    prepared: PreparedM10,
) -> I8ReferenceOracleRecord:
    """Reproduce one canonical decode step through a fresh board-free runner."""
    from test import qualcomm_e2e_m2_reference_runner as reference

    _assert_i8_prepared_m10_exact(prepared)
    runner = reference.BoardFreeQ8ReferenceRunner()
    if type(runner) is not reference.BoardFreeQ8ReferenceRunner:
        raise PreflightError("I8 runner must be a fresh exact reference runner")

    result = prepared.bound_model.generate_from_experimental_canonical_prefix(
        runner,
        prepared.prefix_result.state,
        max_new_tokens=I8_MAX_NEW_TOKENS,
        eos_token_id=None,
    )
    arena_release_exact = all(
        arena.release_count == 1 and arena.release_attempts == 1
        for arena in runner.arenas
    )
    temporary_release_exact = all(
        temporary.release_count == 1
        and temporary.release_attempts == 1
        for temporary in runner.temporaries
    )
    live_resources = sum(
        not arena.released for arena in runner.arenas
    ) + sum(
        not temporary.released for temporary in runner.temporaries
    )
    if (
        result.prompt_token_ids != PROMPT
        or result.generated_token_ids != I8_GENERATED_TOKEN_IDS
        or result.max_new_tokens != I8_MAX_NEW_TOKENS
        or result.finish_reason != "max_new_tokens"
        or result.canonical_prefix_seeded is not True
        or result.canonical_prefix_host_to_resident_row_count != 168
        or result.selection_logits_sha256s
        != I8_SELECTION_LOGITS_SHA256S
        or result.decode_ingress_sha256s != I8_DECODE_INGRESS_SHA256S
        or result.imported_final_hidden_sha256 != FINAL_HIDDEN_SHA256
        or result.resident_decode_token_step_count != 1
        or result.resident_decode_terminal_materialization_count != 1
        or result.high_performance is not False
        or result.product_route_eligible is not False
        or result.default_route_eligible is not False
        or result.device_execution_claimed is not False
        or result.m7_evidence_basis_only is not True
        or result.m7_current_run_reproduced is not False
        or result.executor_provenance_verified is not False
        or result.canonical_prefix_equivalence_claimed is not False
        or len(runner.numeric_operations)
        != I8_REFERENCE_NUMERIC_OPERATION_COUNT
        or runner.kv_append_records != _i8_expected_kv_append_records()
        or runner.materialization_count
        != I8_REFERENCE_MATERIALIZATION_COUNT
        or len(runner.arenas) != I8_REFERENCE_ARENA_COUNT
        or len(runner.temporaries) != I8_REFERENCE_TEMPORARY_COUNT
        or not arena_release_exact
        or not temporary_release_exact
        or live_resources != 0
        or runner.runner_close_calls != 0
    ):
        raise PreflightError("I8 canonical decode reproduction drifted")

    record = I8ReferenceOracleRecord(
        schema=I8_ORACLE_SCHEMA,
        classification=I8_ORACLE_CLASSIFICATION,
        prompt_token_ids=result.prompt_token_ids,
        generated_token_ids=result.generated_token_ids,
        selection_logits_sha256s=result.selection_logits_sha256s,
        decode_ingress_sha256s=result.decode_ingress_sha256s,
        asset_binding_sha256=prepared.prefix_result.asset_receipt.binding_sha256,
        model_state_sha256=prepared.prefix_result.asset_receipt.model_state_sha256,
        manifest_sha256=prepared.prefix_result.asset_receipt.manifest_sha256,
        imported_final_hidden_sha256=result.imported_final_hidden_sha256,
        kv_inventory_sha256=_kv_inventory_digest(
            prepared.prefix_result.run_receipt
        ),
        m10_run_counts=RUN_COUNTS,
        max_new_tokens=result.max_new_tokens,
        finish_reason=result.finish_reason,
        canonical_prefix_seeded=result.canonical_prefix_seeded,
        canonical_prefix_host_to_resident_row_count=(
            result.canonical_prefix_host_to_resident_row_count
        ),
        decode_token_step_count=result.resident_decode_token_step_count,
        decode_terminal_materialization_count=(
            result.resident_decode_terminal_materialization_count
        ),
        reference_numeric_operation_count=len(runner.numeric_operations),
        reference_kv_append_count=len(runner.kv_append_records),
        reference_materialization_count=runner.materialization_count,
        reference_arena_count=len(runner.arenas),
        reference_temporary_count=len(runner.temporaries),
        live_reference_resource_count=live_resources,
        reference_arena_release_exact=arena_release_exact,
        reference_temporary_release_exact=temporary_release_exact,
        borrowed_runner_close_count=runner.runner_close_calls,
        performance_claimed=result.high_performance,
        product_route_eligible=result.product_route_eligible,
        default_route_eligible=result.default_route_eligible,
        device_execution_claimed=result.device_execution_claimed,
        m7_evidence_basis_only=result.m7_evidence_basis_only,
        m7_current_run_reproduced=result.m7_current_run_reproduced,
        executor_provenance_verified=result.executor_provenance_verified,
        canonical_prefix_equivalence_claimed=(
            result.canonical_prefix_equivalence_claimed
        ),
    )
    _assert_i8_reference_oracle_record_exact(record)
    return record


def adjudicate_i8_reference_oracle_records(
    first: I8ReferenceOracleRecord,
    second: I8ReferenceOracleRecord,
) -> I8ReferenceOracleRecord:
    """Accept only two independently reproduced, exact I8 records."""
    _assert_i8_reference_oracle_record_exact(first)
    _assert_i8_reference_oracle_record_exact(second)
    if first != second:
        raise PreflightError("independent I8 oracle reproductions disagree")
    return first


def _load_lock_module() -> Any:
    if _file_sha256(LOCK_MODULE_PATH) != LOCK_MODULE_SHA256:
        raise PreflightError("canonical board lock module bytes drifted")
    spec = importlib.util.spec_from_file_location(
        "m11_canonical_board_lock",
        LOCK_MODULE_PATH,
    )
    if spec is None or spec.loader is None:
        raise PreflightError("canonical board lock module cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_no_prior_attempt(lock_module: Any) -> None:
    if lock_module.LOCK_PATH.exists():
        raise PreflightError("canonical board lock is already held")
    ledger_path = lock_module.LEDGER_PATH
    if not ledger_path.exists():
        return
    try:
        events = [
            json.loads(line)
            for line in ledger_path.read_text().splitlines()
            if line
        ]
    except json.JSONDecodeError as error:
        raise PreflightError("canonical lock ledger is malformed") from error
    if any(event.get("purpose") == PURPOSE for event in events):
        raise PreflightError("the global M11 R0 attempt was already consumed")


def _matching_lease(record: object) -> LockLease | None:
    if type(record) is not dict:
        return None
    token = record.get("token")
    if (
        type(token) is str
        and record.get("holder") == "A"
        and record.get("purpose") == PURPOSE
        and record.get("measurement_kind") == "correctness"
        and record.get("git_tip") == GIT_TIP
        and record.get("pid") == os.getpid()
    ):
        return LockLease(token=token, record=dict(record))
    return None


def acquire_once(lock_module: Any) -> LockLease:
    global _ATTEMPT_CONSUMED
    if _ATTEMPT_CONSUMED:
        raise PreflightError("process-local M11 attempt was already consumed")
    try:
        record = lock_module.acquire(
            holder="A",
            purpose=PURPOSE,
            measurement_kind="correctness",
            git_tip=GIT_TIP,
        )
    except BaseException as error:
        try:
            live = lock_module.read_live()
        except BaseException:
            raise PreflightError(
                "canonical lock acquire failed without publishing our lock"
            ) from error
        recovered = _matching_lease(live)
        if recovered is None:
            raise PreflightError(
                "canonical lock acquire collided with another holder"
            ) from error
        _ATTEMPT_CONSUMED = True
        raise ConsumedAcquireError(recovered) from error
    lease = _matching_lease(record)
    if lease is None:
        raise PreflightError("canonical acquire returned a mismatched lock")
    _ATTEMPT_CONSUMED = True
    return lease


def release_exact(lock_module: Any, lease: LockLease) -> None:
    live = lock_module.read_live()
    matched = _matching_lease(live)
    if matched is None or matched.token != lease.token:
        raise RuntimeError("live lock no longer matches the acquired token")
    released = lock_module.release(holder="A", token=lease.token)
    if (
        type(released) is not dict
        or released.get("token") != lease.token
        or released.get("holder") != "A"
        or released.get("purpose") != PURPOSE
        or type(released.get("end_ts")) is not str
        or not released.get("end_ts")
        or not _is_sha256(released.get("release_ledger_sha256"))
        or lock_module.LOCK_PATH.exists()
    ):
        raise RuntimeError("canonical lock release receipt mismatched")


def _validate_worktree_status(
    *,
    seal: dict[str, object],
    records: list[str],
    sealed_tracked_paths: tuple[str, ...] = (),
) -> None:
    if (
        type(records) is not list
        or any(type(record) is not str for record in records)
        or type(sealed_tracked_paths) is not tuple
        or any(type(path) is not str for path in sealed_tracked_paths)
        or len(set(sealed_tracked_paths)) != len(sealed_tracked_paths)
    ):
        raise PreflightError("working tree policy is malformed")
    untracked = [
        record[3:] for record in records if record.startswith("?? ")
    ]
    tracked = [
        record for record in records if not record.startswith("?? ")
    ]
    if not sealed_tracked_paths:
        if tracked:
            raise PreflightError("tracked working tree bytes are dirty")
    else:
        expected_records: set[str] = set()
        files = seal.get("files")
        if type(files) is not dict:
            raise PreflightError("sealed tracked policy is malformed")
        for path in sealed_tracked_paths:
            candidate = Path(path)
            if (
                not path
                or candidate.is_absolute()
                or ".." in candidate.parts
            ):
                raise PreflightError("sealed tracked path is malformed")
            expected_records.add(f" M {path}")
            expected_sha256 = files.get(f"repo:{path}")
            if (
                not _is_sha256(expected_sha256)
                or _file_sha256(REPO_ROOT / candidate) != expected_sha256
            ):
                raise PreflightError("sealed tracked byte input drifted")
        if (
            len(tracked) != len(expected_records)
            or set(tracked) != expected_records
        ):
            raise PreflightError("sealed tracked inventory drifted")
    blockers = _release_blockers(seal)
    if (
        len(untracked) != len(blockers)
        or set(untracked) != set(blockers)
    ):
        raise PreflightError("untracked release blocker inventory drifted")


def _host_preflight(
    *,
    seal: dict[str, object],
    lock_module: Any,
    hx: Any,
    hr: Any,
    device_config_type: Any,
    resident_abi: Any,
    resident_tensor_abi_version: int,
    sealed_tracked_paths: tuple[str, ...] = (),
) -> HostEnvironment:
    if subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip() != GIT_TIP:
        raise PreflightError("git tip base anchor drifted")
    for tool in ("git", "readelf"):
        if shutil.which(tool) is None:
            raise PreflightError("required host tool is absent")
    cfg = device_config_type.from_env()
    cross_toolchain = hx.CrossToolchain.from_env()
    ndk_toolchain = hr.NdkToolchain.from_env()
    adb_executable = shutil.which(cfg.adb)
    if adb_executable is None:
        candidate = Path(cfg.adb)
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            raise PreflightError("configured transport executable is absent")
    if (
        cfg.device != lock_module.BOARD_DEVICE
        or Path(cfg.sdk_root).resolve() != cross_toolchain.sdk_root.resolve()
        or cross_toolchain.sdk_root.name != SDK_BASENAME
        or cross_toolchain.version != HEXAGON_COMPILER_VERSION
        or cross_toolchain.dsp_arch != HEXAGON_DSP_ARCH
        or ndk_toolchain.root.name != NDK_BASENAME
        or ndk_toolchain.version != NDK_COMPILER_VERSION
    ):
        raise PreflightError("frozen board or toolchain identity drifted")
    if shutil.disk_usage(tempfile.gettempdir()).free < 4 * 1024**3:
        raise PreflightError("insufficient temporary disk for fresh builds")
    available_ram = 0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available_ram = int(line.split()[1]) * 1024
            break
    if available_ram < MIN_AVAILABLE_RAM_BYTES:
        raise PreflightError("insufficient available RAM for the frozen run")
    for command_line in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            text = command_line.read_bytes().replace(b"\0", b" ").decode(
                errors="replace"
            )
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if (
            ("helion_runner" in text and "--resident" in text)
            or cfg.device in text
        ):
            raise PreflightError("a resident runner process is already active")
    status = subprocess.run(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "-z",
        ],
        capture_output=True,
        check=True,
    ).stdout
    records = [
        record.decode(errors="surrogateescape")
        for record in status.split(b"\0")
        if record
    ]
    _validate_worktree_status(
        seal=seal,
        records=records,
        sealed_tracked_paths=sealed_tracked_paths,
    )
    runtime_identity = {
        **RUNTIME_VERSIONS,
        "hexagon_compiler_version": cross_toolchain.version,
        "hexagon_dsp_arch": cross_toolchain.dsp_arch,
        "hexagon_codegen_flags": list(hx.CODEGEN_FLAGS),
        "ndk_compiler_version": ndk_toolchain.version,
        "ndk_runner_cflags": list(hr.RUNNER_CFLAGS),
        "ndk_runner_ldflags": list(hr.RUNNER_LDFLAGS),
        "host_abi_version": resident_abi.ABI_VERSION,
        "runner_protocol_version": hr.RUNNER_PROTOCOL_VERSION,
        "resident_entry_abi_version": (
            resident_abi.RESIDENT_ENTRY_ABI_VERSION
        ),
        "resident_tensor_abi_version": resident_tensor_abi_version,
    }
    if (
        runtime_identity["host_abi_version"] != 2
        or runtime_identity["runner_protocol_version"] != 5
        or runtime_identity["resident_entry_abi_version"] != 3
        or runtime_identity["resident_tensor_abi_version"] != 2
    ):
        raise PreflightError("host ABI identity drifted")
    return HostEnvironment(
        cfg=cfg,
        cross_toolchain=cross_toolchain,
        ndk_toolchain=ndk_toolchain,
        runtime_identity=runtime_identity,
    )


def _artifact_identity(
    build: Any,
    runner_build: Any,
    *,
    dsp_machine: str,
    runner_machine: str,
) -> dict[str, object]:
    fingerprint = json.dumps(
        build.fingerprint,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    runner_fingerprint = json.dumps(
        runner_build.fingerprint,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return {
        "resident_build_id": build.build_id,
        "resident_so_sha256": _file_sha256(build.so_path),
        "resident_fingerprint_sha256": _sha256_bytes(fingerprint),
        "resident_only": build.fingerprint.get("resident_only") is True,
        "resident_elf_machine": dsp_machine,
        "runner_bin_sha256": _file_sha256(runner_build.path),
        "runner_fingerprint_sha256": _sha256_bytes(runner_fingerprint),
        "runner_elf_machine": runner_machine,
    }


def _write_raw_observation(path: Path, payload: object) -> None:
    encoded = (
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        + b"\n"
    )
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        remaining = memoryview(encoded)
        while remaining:
            written = os.write(fd, remaining)
            if written <= 0:
                raise OSError("raw observation write made no progress")
            remaining = remaining[written:]
        os.fsync(fd)
    finally:
        os.close(fd)
    if path.stat().st_mode & 0o777 != 0o600:
        raise RuntimeError("raw observation permissions are not 0600")


def _write_durable_once(path: Path, payload: object) -> None:
    assert_durable_redacted(payload)
    encoded = (
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        + b"\n"
    )
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        remaining = memoryview(encoded)
        while remaining:
            written = os.write(fd, remaining)
            if written <= 0:
                raise OSError("durable observation write made no progress")
            remaining = remaining[written:]
        os.fsync(fd)
    finally:
        os.close(fd)
    if path.stat().st_mode & 0o777 != 0o600:
        raise RuntimeError("durable observation permissions are not 0600")


def _preflight_output_path(path: Path) -> None:
    if path.exists():
        raise PreflightError("redacted output already exists")
    if not path.is_absolute():
        raise PreflightError("redacted output path must be absolute")
    if not path.parent.is_dir():
        raise PreflightError("redacted output parent is absent")
    if not os.access(path.parent, os.W_OK | os.X_OK):
        raise PreflightError("redacted output parent is not writable")


def _build_fresh_artifacts(
    hx: Any,
    hr: Any,
    host: HostEnvironment,
    temp_root: Path,
) -> tuple[
    Any,
    Any,
    dict[str, object],
]:
    build = hx.cross_compile_skel(
        "/* fixed resident kernels; no JIT kernel source */\n",
        "",
        temp_root / "resident_build",
        toolchain=host.cross_toolchain,
        omit_adapter_c=True,
        resident_only=True,
    )
    runner_build = hr.build_runner(
        temp_root / "runner_build",
        tc=host.ndk_toolchain,
        sdk_root=host.cross_toolchain.sdk_root,
    )
    dsp_machine = hx.assert_hexagon_elf(build.so_path)
    runner_machine = hr.assert_aarch64_elf(runner_build.path)
    hx.assert_loadable(
        build.so_path.parent,
        build.fingerprint,
    )
    hr.assert_runner_loadable(
        runner_build.path.parent,
        runner_build.fingerprint,
    )
    if build.fingerprint.get("resident_only") is not True:
        raise RuntimeError("fresh skel is not resident-only")
    identity = _artifact_identity(
        build,
        runner_build,
        dsp_machine=dsp_machine,
        runner_machine=runner_machine,
    )
    return build, runner_build, identity


def _open_public_stack(
    *,
    prepared: PreparedM10,
    session_type: Any,
    context_type: Any,
    delegate_type: Any,
    cfg: Any,
    build: Any,
    runner_build: Any,
    temp_root: Path,
    ownership: dict[str, object],
    expected_ready: dict[str, object],
) -> tuple[Any, Any, Any, dict[str, object]]:
    session = session_type(
        cfg,
        build.so_path,
        runner_build.path,
        build.build_id,
    )
    ownership["session"] = session
    if type(session) is not session_type:
        raise RuntimeError("session type is not exact ResidentSession")
    ready = session.open()
    for name, expected in expected_ready.items():
        if ready.get(name) != expected:
            raise RuntimeError("public READY identity drifted")
    sanitized_ready = {
        name: ready[name]
        for name in (
            "event",
            "build_id",
            "abi_version",
            "protocol_version",
            "resident_tensor_abi",
            "fd_count",
            "canary_bytes",
        )
    }
    context = prepared.m11.MeasuredHexagonDeviceContext(session)
    ownership["context"] = context
    if type(context) is not context_type:
        raise RuntimeError("context type is not exact measured context")
    delegate = delegate_type(
        cfg,
        workdir=temp_root / "device_runner",
        resident_context=context,
    )
    if type(delegate) is not delegate_type:
        raise RuntimeError("delegate type is not exact device runner")
    measured_runner = prepared.m11.MeasuredHexagonDeviceRunner(
        delegate,
        context,
    )
    return session, context, measured_runner, sanitized_ready


def _release_blockers(seal: dict[str, object]) -> list[str]:
    blockers = seal.get("release_blockers")
    if (
        type(blockers) is not list
        or not blockers
        or not all(
            type(item) is str
            and not Path(item).is_absolute()
            and ".." not in Path(item).parts
            for item in blockers
        )
    ):
        raise PreflightError("source seal release blockers are malformed")
    return sorted(blockers)


def _redacted_payload(
    *,
    classification: str,
    seal_digest: str,
    release_blockers: list[str],
    artifact_identity: dict[str, object],
    runtime_identity: dict[str, object],
    live_attempt_consumed: bool,
    stage_counts: dict[str, int],
    measurement: object | None,
    decision: object | None,
    failure_phase: str | None,
    cleanup_exact: bool,
) -> dict[str, object]:
    claims = {
        "numeric_equivalence": "NOT_RUN",
        "product_route_eligible": False,
        "default_route_eligible": False,
        "performance_claimed": False,
        "q4_claimed": False,
        "r1_claimed": False,
        "r2_claimed": False,
    }
    return {
        "schema": SCHEMA,
        "classification": classification,
        "source_provenance": SOURCE_PROVENANCE,
        "source_seal_sha256": seal_digest,
        "git_tip": GIT_TIP,
        "git_tip_base_only": True,
        "release_blocked": True,
        "release_blockers": release_blockers,
        "purpose": PURPOSE,
        "failure_phase": failure_phase,
        "cleanup_exact": cleanup_exact,
        "live_attempt_consumed": live_attempt_consumed,
        "one_shot_stage_counts": dict(stage_counts),
        "runtime_identity": runtime_identity,
        "artifact_identity": artifact_identity,
        "r0_receipt": (
            None if measurement is None else asdict(measurement.receipt)
        ),
        "r0_decision": (
            None if decision is None else asdict(decision)
        ),
        "claims": claims,
    }


def _execute_live(
    seal: dict[str, object],
    seal_digest: str,
    output_path: Path,
) -> dict[str, object]:
    prepared: PreparedM10 | None = None
    host: HostEnvironment | None = None
    lock_module: Any = None
    lease: LockLease | None = None
    session: Any = None
    context: Any = None
    measurement: Any = None
    decision: Any = None
    artifact_identity: dict[str, object] = {}
    classification = NOT_ATTEMPTED_PREFLIGHT_FAILED
    failure_phase: str | None = "PREFLIGHT"
    cleanup_exact = False
    temp_root: Path | None = None
    sample_started = False
    stages = SingleCallStages()
    ownership: dict[str, object] = {}
    try:
        scanner_self_test()
        _preflight_output_path(output_path)

        from helion._compiler.qualcomm.device import abi as resident_abi
        from helion._compiler.qualcomm.device import hexagon_cross as hx
        from helion._compiler.qualcomm.device import hexagon_runner as hr
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            RESIDENT_TENSOR_ABI_VERSION,
        )
        from helion._compiler.qualcomm.device_runner import HexagonDeviceRunner
        from helion._compiler.qualcomm.hexagon_device import DeviceConfig

        lock_module = _load_lock_module()
        host = _host_preflight(
            seal=seal,
            lock_module=lock_module,
            hx=hx,
            hr=hr,
            device_config_type=DeviceConfig,
            resident_abi=resident_abi,
            resident_tensor_abi_version=(
                RESIDENT_TENSOR_ABI_VERSION
            ),
        )
        _assert_no_prior_attempt(lock_module)
        prepared = rebuild_m10_prelock()
        verify_prepared_unchanged(prepared)
        _assert_no_prior_attempt(lock_module)
        try:
            lease = acquire_once(lock_module)
        except ConsumedAcquireError as error:
            lease = error.lease
            classification = ATTEMPT_CONSUMED_INFRA_PRE_BUILD
            failure_phase = "LOCK_LEDGER_APPEND"
            raise
        classification = ATTEMPT_CONSUMED_INFRA_PRE_BUILD
        failure_phase = "BUILD"

        temp_root = Path(
            tempfile.mkdtemp(prefix="helion_m11_r0_", dir=None)
        )
        temp_root.chmod(0o700)
        build, runner_build, artifact_identity = stages.call(
            "build",
            _build_fresh_artifacts,
            hx,
            hr,
            host,
            temp_root,
        )
        classification = ATTEMPT_CONSUMED_INFRA_PRE_SESSION
        failure_phase = "SESSION"
        session, context, measured_runner, ready_identity = stages.call(
            "session",
            _open_public_stack,
            prepared=prepared,
            session_type=hr.ResidentSession,
            context_type=prepared.m11.MeasuredHexagonDeviceContext,
            delegate_type=HexagonDeviceRunner,
            cfg=host.cfg,
            build=build,
            runner_build=runner_build,
            temp_root=temp_root,
            ownership=ownership,
            expected_ready={
                "event": "ready",
                "build_id": build.build_id,
                "abi_version": 2,
                "protocol_version": 5,
                "resident_tensor_abi": 2,
                "fd_count": 0,
                "canary_bytes": 64,
            },
        )
        artifact_identity["ready"] = ready_identity
        classification = ATTEMPT_CONSUMED_INFRA_PRE_SAMPLE
        failure_phase = "SAMPLE"
        sample_started = True
        measurement = stages.call(
            "sample",
            prepared.m11.run_measured_r0_generation,
            prepared.bound_model,
            measured_runner,
            prepared.prefix_result.state,
        )
        close_stats = session.close()
        measurement = measurement.with_session_close_stats(close_stats)
        raw_path = temp_root / "raw_observation.json"
        _write_raw_observation(
            raw_path,
            {
                "schema": SCHEMA,
                "receipt": asdict(measurement.receipt),
                "artifact_identity": artifact_identity,
            },
        )
        decision = prepared.m11.evaluate_measured_r0(measurement)
        classification = decision.classification
        failure_phase = None
    except BaseException:
        if lease is None:
            classification = NOT_ATTEMPTED_PREFLIGHT_FAILED
        elif sample_started:
            classification = ATTEMPT_CONSUMED_AFTER_SAMPLE_FAILURE
        cleanup_exact = False
    finally:
        cleanup_errors = 0
        if session is None:
            session = ownership.get("session")
        if context is None:
            context = ownership.get("context")
        if context is not None and session is not None:
            try:
                if context.live_allocation_ids():
                    context.context_reset()
            except BaseException:
                cleanup_errors += 1
        if session is not None:
            try:
                session.__exit__(None, None, None)
            except BaseException:
                cleanup_errors += 1
        if prepared is not None:
            try:
                verify_prepared_unchanged(prepared)
            except BaseException:
                cleanup_errors += 1
        try:
            verify_source_seal(seal_digest)
        except BaseException:
            cleanup_errors += 1
        if lease is not None and lock_module is not None:
            try:
                release_exact(lock_module, lease)
            except BaseException:
                cleanup_errors += 1
        if temp_root is not None:
            try:
                shutil.rmtree(temp_root)
            except BaseException:
                cleanup_errors += 1
        cleanup_exact = cleanup_errors == 0
        if not cleanup_exact and lease is not None:
            failure_phase = "CLEANUP"
            if sample_started:
                classification = ATTEMPT_CONSUMED_AFTER_SAMPLE_FAILURE
            elif classification not in {
                ATTEMPT_CONSUMED_INFRA_PRE_BUILD,
                ATTEMPT_CONSUMED_INFRA_PRE_SESSION,
                ATTEMPT_CONSUMED_INFRA_PRE_SAMPLE,
            }:
                classification = ATTEMPT_CONSUMED_INFRA_PRE_BUILD
    payload = _redacted_payload(
        classification=classification,
        seal_digest=seal_digest,
        release_blockers=_release_blockers(seal),
        artifact_identity=artifact_identity,
        runtime_identity=(
            {} if host is None else host.runtime_identity
        ),
        live_attempt_consumed=lease is not None,
        stage_counts=stages.counts,
        measurement=measurement,
        decision=decision,
        failure_phase=failure_phase,
        cleanup_exact=cleanup_exact,
    )
    _write_durable_once(output_path, payload)
    return payload


def main(
    *,
    environ: dict[str, str] | os._Environ[str] | None = None,
    emit: Any = print,
    execute_live: Any = _execute_live,
) -> int:
    active_environment = os.environ if environ is None else environ
    if active_environment.get(LIVE_ENV) != "1":
        try:
            emit(
                json.dumps(
                    {
                        "schema": SCHEMA,
                        "classification": "DORMANT",
                        "live_attempt_consumed": False,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
        except BaseException:
            return 1
        return 0
    seal_digest = active_environment.get(SEAL_DIGEST_ENV, "")
    output_name = active_environment.get(OUTPUT_ENV, "")
    try:
        if not output_name:
            raise PreflightError("redacted output path is mandatory")
        seal = verify_source_seal(seal_digest)
        payload = execute_live(seal, seal_digest, Path(output_name))
        assert_durable_redacted(payload)
    except BaseException:
        payload = {
            "schema": SCHEMA,
            "classification": (
                ATTEMPT_CONSUMED_AFTER_SAMPLE_FAILURE
                if _ATTEMPT_CONSUMED
                else NOT_ATTEMPTED_PREFLIGHT_FAILED
            ),
            "source_provenance": SOURCE_PROVENANCE,
            "source_seal_sha256": (
                seal_digest if _is_sha256(seal_digest) else "NOT_VERIFIED"
            ),
            "git_tip": GIT_TIP,
            "git_tip_base_only": True,
            "release_blocked": True,
            "live_attempt_consumed": _ATTEMPT_CONSUMED,
            "failure_phase": (
                "CLEANUP" if _ATTEMPT_CONSUMED else "PREFLIGHT"
            ),
            "cleanup_exact": False,
            "claims": {
                "numeric_equivalence": "NOT_RUN",
                "product_route_eligible": False,
                "default_route_eligible": False,
                "performance_claimed": False,
                "q4_claimed": False,
                "r1_claimed": False,
                "r2_claimed": False,
            },
        }
        assert_durable_redacted(payload)
        if output_name:
            try:
                output_path = Path(output_name)
                if not output_path.exists():
                    _preflight_output_path(output_path)
                    _write_durable_once(output_path, payload)
            except BaseException:
                pass
    summary = {
        "schema": SCHEMA,
        "classification": payload["classification"],
        "source_provenance": SOURCE_PROVENANCE,
        "git_tip_base_only": True,
        "live_attempt_consumed": payload.get(
            "live_attempt_consumed",
            _ATTEMPT_CONSUMED,
        ),
    }
    try:
        emit(
            json.dumps(
                summary,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
    except BaseException:
        return 1
    return (
        0
        if payload["classification"] == R0_STRUCTURAL_PROVENANCE_PASS
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
