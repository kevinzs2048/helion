"""Pure durable artifact contract for one measured full-16 diagnostic."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
import types
from typing import Any, Final, NoReturn

from test import (
    qualcomm_e2e_m11_i59_r0h_resident_decode_coarse_boundary_diagnostic as i59,
)
from test import (
    qualcomm_e2e_m11_i60_r0h_resident_decode_capture_transport_boundary as i60,
)
from test import (
    qualcomm_e2e_m11_i79_r0r_full16_unverified_generation_witness as i79,
)
from test import (
    qualcomm_e2e_m11_i81_r0t_full16_live_in_memory_bridge as i81,
)


SCHEMA: Final = "qualcomm-e2e-m11-i82-r0u-durable-full16-artifact-v1"
STATUS: Final = "DIAGNOSTIC_FULL16_UNVERIFIED_CONTENT_RELEASE_BLOCKED"
DOMAIN: Final = b"helion.qualcomm.e2e.m11.i82.r0u.durable-full16-artifact.v1"
MAX_CANONICAL_BYTES: Final = 256 * 1024
REFUSAL: Final = "i82 durable full16 artifact refused"
FIELD_ORDER: Final = (
    "schema",
    "status",
    "diagnostic_only",
    "release_authorized",
    "full16_unverified_generation_witness",
    "first_decode_diagnostic_package",
    "first_decode_oracle_consensus_package_sha256",
    "first_decode_measured_package_sha256",
    "board_authoritative",
    "evidence_level",
    "control",
    "physical_materialize_count",
    "resident_invoke_count",
    "resident_invoke_inventory",
    "seed_host_append_count",
    "resident_append_count",
    "kv_capacity",
    "all_resources_released",
    "live_allocations_after_request",
    "guard_opened_at",
    "guard_closed_at",
    "adb_in_window",
    "same_session",
    "runner_close_count",
    "full16_content_verified",
    "root_cause_claimed",
    "release_claimed",
    "release_blocked",
    "artifact_sha256",
)
PACKAGE_FIELDS: Final = (
    "schema",
    "manifest",
    "terminal_sha256",
    "pre_ln_resident",
)
DIGEST_FIELDS: Final = (
    "layer",
    "tap",
    "boundary",
    "shape",
    "dtype",
    "byte_order",
    "layout",
    "sha256",
)
PRE_LN_FIELDS: Final = (
    "capture_point",
    "ingress_sha256",
    "gamma_sha256",
    "beta_sha256",
)
FROZEN_CODEC_FIELDS: Final = (
    "validate",
    "canonical",
    "parse",
    "artifact_sha256",
)
_LOWER_SHA256 = re.compile(r"[0-9a-f]{64}").fullmatch


class DurableFull16ArtifactError(ValueError):
    """The pure i82 durable artifact contract was violated."""


@dataclass(frozen=True, slots=True)
class FrozenDurableFull16ArtifactCodec:
    validate: object
    canonical: object
    parse: object
    artifact_sha256: object


def _fail() -> NoReturn:
    raise DurableFull16ArtifactError(REFUSAL) from None


def _canonical_unchecked(value: dict[str, Any]) -> bytes:
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("ascii") + b"\n"
    except (TypeError, ValueError, UnicodeError):
        _fail()
    if not encoded or len(encoded) > MAX_CANONICAL_BYTES:
        _fail()
    return encoded


def _expected_hash(value: dict[str, Any]) -> str:
    try:
        unsigned = {name: value[name] for name in FIELD_ORDER[:-1]}
    except BaseException:
        _fail()
    return hashlib.sha256(
        DOMAIN + b"\x00" + _canonical_unchecked(unsigned)
    ).hexdigest()


def _package_from_projection(value: Any) -> i60.CaptureDigestPackage:
    try:
        if (
            type(value) is not dict
            or tuple(value) != PACKAGE_FIELDS
            or type(value["schema"]) is not str
            or value["schema"] != i81.PACKAGE_SCHEMA
            or type(value["manifest"]) is not list
            or len(value["manifest"]) != i59.MANIFEST_COUNT
            or type(value["terminal_sha256"]) is not str
            or _LOWER_SHA256(value["terminal_sha256"]) is None
            or type(value["pre_ln_resident"]) is not dict
            or tuple(value["pre_ln_resident"]) != PRE_LN_FIELDS
        ):
            _fail()
        boundaries = dict(i59.BOUNDARIES)
        manifest = []
        for record, coordinate in zip(
            value["manifest"],
            i59.canonical_coordinates(),
            strict=True,
        ):
            layer, tap = coordinate
            if (
                type(record) is not dict
                or tuple(record) != DIGEST_FIELDS
                or type(record["layer"]) is not int
                or record["layer"] != layer
                or type(record["tap"]) is not str
                or record["tap"] != tap
                or type(record["boundary"]) is not str
                or record["boundary"] != boundaries[tap]
                or type(record["shape"]) is not list
                or len(record["shape"]) != len(i59.SHAPE)
                or not all(type(item) is int for item in record["shape"])
                or tuple(record["shape"]) != i59.SHAPE
                or type(record["dtype"]) is not str
                or record["dtype"] != i59.DTYPE
                or type(record["byte_order"]) is not str
                or record["byte_order"] != i59.BYTE_ORDER
                or type(record["layout"]) is not str
                or record["layout"] != i59.LAYOUT
                or type(record["sha256"]) is not str
                or _LOWER_SHA256(record["sha256"]) is None
            ):
                _fail()
            manifest.append(
                i59.CoarseBoundaryDigest(
                    layer=record["layer"],
                    tap=record["tap"],
                    boundary=record["boundary"],
                    shape=tuple(record["shape"]),
                    dtype=record["dtype"],
                    byte_order=record["byte_order"],
                    layout=record["layout"],
                    sha256=record["sha256"],
                )
            )
        pre_ln = value["pre_ln_resident"]
        for name in PRE_LN_FIELDS:
            if type(pre_ln[name]) is not str:
                _fail()
        if (
            pre_ln["capture_point"] != i60.PRE_LN_CAPTURE_POINT
            or any(
                _LOWER_SHA256(pre_ln[name]) is None
                for name in ("ingress_sha256", "gamma_sha256", "beta_sha256")
            )
        ):
            _fail()
        package = i60.CaptureDigestPackage(
            manifest=tuple(manifest),
            terminal_sha256=value["terminal_sha256"],
            pre_ln_resident=i60.PreLNResidentDigestCapture(
                capture_point=pre_ln["capture_point"],
                ingress_sha256=pre_ln["ingress_sha256"],
                gamma_sha256=pre_ln["gamma_sha256"],
                beta_sha256=pre_ln["beta_sha256"],
            ),
        )
        if (
            i60.validate_capture_digest_package(package) is not True
            or json.loads(
                i81.canonical_first_decode_diagnostic_package(package).decode(
                    "ascii"
                )
            )
            != value
        ):
            _fail()
        return package
    except DurableFull16ArtifactError:
        raise
    except BaseException:
        _fail()


def _validate_or_raise(value: Any) -> None:
    try:
        if (
            type(value) is not dict
            or not all(type(key) is str for key in value)
            or tuple(value) != FIELD_ORDER
            or type(value["schema"]) is not str
            or value["schema"] != SCHEMA
            or type(value["status"]) is not str
            or value["status"] != STATUS
            or value["diagnostic_only"] is not True
            or value["release_authorized"] is not False
            or type(value["full16_unverified_generation_witness"]) is not dict
            or i79.validate_full16_unverified_generation_witness(
                value["full16_unverified_generation_witness"]
            )
            is not True
        ):
            _fail()
        witness = value["full16_unverified_generation_witness"]
        if (
            i79.parse_full16_unverified_generation_witness(
                i79.canonical_full16_unverified_generation_witness(witness)
            )
            != witness
        ):
            _fail()
        package = _package_from_projection(
            value["first_decode_diagnostic_package"]
        )
        package_sha = i81.first_decode_diagnostic_package_sha256(package)
        if (
            type(value["first_decode_oracle_consensus_package_sha256"])
            is not str
            or _LOWER_SHA256(
                value["first_decode_oracle_consensus_package_sha256"]
            )
            is None
            or type(value["first_decode_measured_package_sha256"]) is not str
            or _LOWER_SHA256(value["first_decode_measured_package_sha256"])
            is None
            or value["first_decode_oracle_consensus_package_sha256"]
            != package_sha
            or value["first_decode_measured_package_sha256"] != package_sha
            or value["board_authoritative"] is not True
            or type(value["evidence_level"]) is not str
            or value["evidence_level"] != "MEASURED"
            or value["control"] is not False
        ):
            _fail()
        inventory = value["resident_invoke_inventory"]
        expected_inventory = [list(item) for item in i81.EXPECTED_FULL15_INVENTORY]
        if (
            type(inventory) is not list
            or inventory != expected_inventory
            or not all(
                type(item) is list
                and len(item) == 2
                and type(item[0]) is str
                and type(item[1]) is int
                for item in inventory
            )
        ):
            _fail()
        exact_counts = (
            ("physical_materialize_count", 54),
            ("resident_invoke_count", 4143),
            ("seed_host_append_count", 168),
            ("resident_append_count", 360),
            ("kv_capacity", 22),
            ("live_allocations_after_request", 0),
            ("adb_in_window", 0),
            ("runner_close_count", 0),
        )
        if any(
            type(value[name]) is not int or value[name] != expected
            for name, expected in exact_counts
        ):
            _fail()
        if (
            sum(item[1] for item in inventory)
            != value["resident_invoke_count"]
            or value["all_resources_released"] is not True
            or type(value["guard_opened_at"]) is not int
            or value["guard_opened_at"] < 0
            or type(value["guard_closed_at"]) is not int
            or value["guard_closed_at"] <= value["guard_opened_at"]
            or value["same_session"] is not True
            or value["full16_content_verified"] is not False
            or value["root_cause_claimed"] is not False
            or value["release_claimed"] is not False
            or value["release_blocked"] is not True
            or type(value["artifact_sha256"]) is not str
            or _LOWER_SHA256(value["artifact_sha256"]) is None
            or value["artifact_sha256"] != _expected_hash(value)
        ):
            _fail()
    except DurableFull16ArtifactError:
        raise
    except BaseException:
        _fail()


def validate_durable_full16_artifact(value: Any) -> bool:
    try:
        _validate_or_raise(value)
    except BaseException:
        return False
    return True


def compose_durable_full16_artifact(result: Any) -> dict[str, Any]:
    try:
        if (
            type(result) is not i81.Full16LiveInMemoryBridgeResult
            or i81.validate_full16_live_in_memory_bridge_result(result) is not True
        ):
            _fail()
        witness = i79.parse_full16_unverified_generation_witness(
            i79.canonical_full16_unverified_generation_witness(
                result.full16_unverified_generation_witness
            )
        )
        package_projection = json.loads(
            i81.canonical_first_decode_diagnostic_package(
                result.first_decode_diagnostic_package
            ).decode("ascii")
        )
        artifact: dict[str, Any] = {
            "schema": SCHEMA,
            "status": STATUS,
            "diagnostic_only": True,
            "release_authorized": False,
            "full16_unverified_generation_witness": witness,
            "first_decode_diagnostic_package": package_projection,
            "first_decode_oracle_consensus_package_sha256": (
                result.first_decode_oracle_consensus_package_sha256
            ),
            "first_decode_measured_package_sha256": (
                result.first_decode_measured_package_sha256
            ),
            "board_authoritative": result.board_authoritative,
            "evidence_level": result.evidence_level,
            "control": result.control,
            "physical_materialize_count": result.physical_materialize_count,
            "resident_invoke_count": result.resident_invoke_count,
            "resident_invoke_inventory": [
                list(item) for item in result.resident_invoke_inventory
            ],
            "seed_host_append_count": result.seed_host_append_count,
            "resident_append_count": result.resident_append_count,
            "kv_capacity": result.kv_capacity,
            "all_resources_released": result.all_resources_released,
            "live_allocations_after_request": (
                result.live_allocations_after_request
            ),
            "guard_opened_at": result.guard_opened_at,
            "guard_closed_at": result.guard_closed_at,
            "adb_in_window": result.adb_in_window,
            "same_session": result.same_session,
            "runner_close_count": result.runner_close_count,
            "full16_content_verified": False,
            "root_cause_claimed": False,
            "release_claimed": False,
            "release_blocked": True,
            "artifact_sha256": "",
        }
    except DurableFull16ArtifactError:
        raise
    except BaseException:
        _fail()
    artifact["artifact_sha256"] = _expected_hash(artifact)
    if validate_durable_full16_artifact(artifact) is not True:
        _fail()
    return artifact


def canonical_durable_full16_artifact(value: Any) -> bytes:
    if validate_durable_full16_artifact(value) is not True:
        _fail()
    return _canonical_unchecked(value)


def parse_durable_full16_artifact(raw: Any) -> dict[str, Any]:
    if type(raw) is not bytes or not raw or len(raw) > MAX_CANONICAL_BYTES:
        _fail()

    def pairs_hook(pairs: list[tuple[Any, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if type(key) is not str or key in result:
                _fail()
            result[key] = item
        return result

    def reject_number(_value: str) -> NoReturn:
        _fail()

    try:
        parsed = json.loads(
            raw.decode("ascii"),
            object_pairs_hook=pairs_hook,
            parse_float=reject_number,
            parse_constant=reject_number,
        )
    except DurableFull16ArtifactError:
        raise
    except BaseException:
        _fail()
    if (
        validate_durable_full16_artifact(parsed) is not True
        or _canonical_unchecked(parsed) != raw
    ):
        _fail()
    return parsed


def durable_full16_artifact_sha256(value: Any) -> str:
    if validate_durable_full16_artifact(value) is not True:
        _fail()
    return value["artifact_sha256"]


def _build_frozen_durable_full16_artifact_codec() -> object:
    """Clone the pure codec into a private immutable global-value snapshot."""

    try:
        builtin_values = globals()["__builtins__"]
        hash_facade = types.SimpleNamespace(sha256=hashlib.sha256)
        json_facade = types.SimpleNamespace(
            dumps=json.dumps,
            loads=json.loads,
        )

        def clone_facade(
            source: object,
            *,
            function_names: tuple[str, ...],
            values: dict[str, object],
            exports: tuple[str, ...],
        ) -> object:
            private_globals = {
                "__builtins__": builtin_values,
                **values,
            }
            for name in function_names:
                function = getattr(source, name)
                if type(function) is not types.FunctionType:
                    _fail()
                clone = types.FunctionType(
                    function.__code__,
                    private_globals,
                    function.__name__,
                    function.__defaults__,
                    function.__closure__,
                )
                clone.__kwdefaults__ = function.__kwdefaults__
                private_globals[name] = clone
            if any(name not in private_globals for name in exports):
                _fail()
            return types.SimpleNamespace(
                **{name: private_globals[name] for name in exports}
            )

        frozen_i59 = clone_facade(
            i59,
            function_names=(
                "_boundary_for",
                "canonical_coordinates",
                "validate_boundary_digest",
                "validate_manifest",
            ),
            values={
                "LAYER_COUNT": i59.LAYER_COUNT,
                "TAPS": i59.TAPS,
                "BOUNDARIES": i59.BOUNDARIES,
                "SHAPE": i59.SHAPE,
                "DTYPE": i59.DTYPE,
                "BYTE_ORDER": i59.BYTE_ORDER,
                "LAYOUT": i59.LAYOUT,
                "MANIFEST_COUNT": i59.MANIFEST_COUNT,
                "SHA256_RE": i59.SHA256_RE,
                "CoarseBoundaryDigest": i59.CoarseBoundaryDigest,
            },
            exports=(
                "LAYER_COUNT",
                "TAPS",
                "BOUNDARIES",
                "SHAPE",
                "DTYPE",
                "BYTE_ORDER",
                "LAYOUT",
                "MANIFEST_COUNT",
                "CoarseBoundaryDigest",
                "canonical_coordinates",
                "validate_manifest",
            ),
        )
        frozen_i60 = clone_facade(
            i60,
            function_names=(
                "validate_capture_digest_package",
                "validate_pre_ln_resident_digest_capture",
            ),
            values={
                "i59": frozen_i59,
                "SHA256_RE": i60.SHA256_RE,
                "PRE_LN_CAPTURE_POINT": i60.PRE_LN_CAPTURE_POINT,
                "CaptureDigestPackage": i60.CaptureDigestPackage,
                "PreLNResidentDigestCapture": i60.PreLNResidentDigestCapture,
            },
            exports=(
                "PRE_LN_CAPTURE_POINT",
                "CaptureDigestPackage",
                "PreLNResidentDigestCapture",
                "validate_capture_digest_package",
            ),
        )
        frozen_i79 = clone_facade(
            i79,
            function_names=(
                "_fail",
                "_token_list",
                "_digest_list",
                "_canonical_unchecked",
                "_expected_hash",
                "_validate_or_raise",
                "validate_full16_unverified_generation_witness",
                "canonical_full16_unverified_generation_witness",
                "parse_full16_unverified_generation_witness",
            ),
            values={
                "hashlib": hash_facade,
                "json": json_facade,
                "SCHEMA": i79.SCHEMA,
                "STATUS": i79.STATUS,
                "SCOPE": i79.SCOPE,
                "CONTRACT_ID": i79.CONTRACT_ID,
                "DOMAIN": i79.DOMAIN,
                "REFUSAL": i79.REFUSAL,
                "MAX_CANONICAL_BYTES": i79.MAX_CANONICAL_BYTES,
                "GPT2_VOCAB_SIZE": i79.GPT2_VOCAB_SIZE,
                "PROMPT": i79.PROMPT,
                "FIELD_ORDER": i79.FIELD_ORDER,
                "_LOWER_SHA256": i79._LOWER_SHA256,
                "Full16UnverifiedGenerationWitnessError": (
                    i79.Full16UnverifiedGenerationWitnessError
                ),
            },
            exports=(
                "validate_full16_unverified_generation_witness",
                "canonical_full16_unverified_generation_witness",
                "parse_full16_unverified_generation_witness",
            ),
        )
        frozen_i81 = clone_facade(
            i81,
            function_names=(
                "_refuse",
                "_package_projection",
                "canonical_first_decode_diagnostic_package",
                "first_decode_diagnostic_package_sha256",
            ),
            values={
                "hashlib": hash_facade,
                "json": json_facade,
                "i59": frozen_i59,
                "i60": frozen_i60,
                "REFUSAL": i81.REFUSAL,
                "PACKAGE_SCHEMA": i81.PACKAGE_SCHEMA,
                "PACKAGE_DOMAIN": i81.PACKAGE_DOMAIN,
                "_DIGEST_FIELDS": i81._DIGEST_FIELDS,
                "_PRE_LN_FIELDS": i81._PRE_LN_FIELDS,
                "EXPECTED_FULL15_INVENTORY": i81.EXPECTED_FULL15_INVENTORY,
                "Full16LiveInMemoryBridgeRefusedError": (
                    i81.Full16LiveInMemoryBridgeRefusedError
                ),
            },
            exports=(
                "PACKAGE_SCHEMA",
                "EXPECTED_FULL15_INVENTORY",
                "canonical_first_decode_diagnostic_package",
                "first_decode_diagnostic_package_sha256",
            ),
        )

        source_globals = globals()
        frozen_globals = {
            "__builtins__": builtin_values,
            "hashlib": hash_facade,
            "json": json_facade,
            "i59": frozen_i59,
            "i60": frozen_i60,
            "i79": frozen_i79,
            "i81": frozen_i81,
            "SCHEMA": SCHEMA,
            "STATUS": STATUS,
            "DOMAIN": DOMAIN,
            "MAX_CANONICAL_BYTES": MAX_CANONICAL_BYTES,
            "REFUSAL": REFUSAL,
            "FIELD_ORDER": FIELD_ORDER,
            "PACKAGE_FIELDS": PACKAGE_FIELDS,
            "DIGEST_FIELDS": DIGEST_FIELDS,
            "PRE_LN_FIELDS": PRE_LN_FIELDS,
            "_LOWER_SHA256": _LOWER_SHA256,
            "DurableFull16ArtifactError": DurableFull16ArtifactError,
        }
        for name in (
            "_fail",
            "_canonical_unchecked",
            "_expected_hash",
            "_package_from_projection",
            "_validate_or_raise",
            "validate_durable_full16_artifact",
            "canonical_durable_full16_artifact",
            "parse_durable_full16_artifact",
            "durable_full16_artifact_sha256",
        ):
            function = source_globals[name]
            clone = types.FunctionType(
                function.__code__,
                frozen_globals,
                function.__name__,
                function.__defaults__,
                function.__closure__,
            )
            clone.__kwdefaults__ = function.__kwdefaults__
            frozen_globals[name] = clone
        codec = FrozenDurableFull16ArtifactCodec(
            validate=frozen_globals["validate_durable_full16_artifact"],
            canonical=frozen_globals["canonical_durable_full16_artifact"],
            parse=frozen_globals["parse_durable_full16_artifact"],
            artifact_sha256=frozen_globals["durable_full16_artifact_sha256"],
        )
        if (
            type(codec) is not FrozenDurableFull16ArtifactCodec
            or tuple(type(codec).__dataclass_fields__) != FROZEN_CODEC_FIELDS
            or any(
                type(operation) is not types.FunctionType
                for operation in (
                    codec.validate,
                    codec.canonical,
                    codec.parse,
                    codec.artifact_sha256,
                )
            )
        ):
            _fail()
        return codec
    except DurableFull16ArtifactError:
        raise
    except BaseException:
        _fail()
