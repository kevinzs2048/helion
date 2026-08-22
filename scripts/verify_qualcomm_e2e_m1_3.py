#!/usr/bin/env python3
"""Read-only verifier for the persisted Qualcomm GPT-2 E2E-M1.3 chain."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import sys
from typing import Callable


REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from test import (  # noqa: E402
    qualcomm_e2e_m11_i165_launch_authority as authority,
)
from test import (  # noqa: E402
    qualcomm_e2e_m11_i166_offboard_replay_bundle as replay,
)
from test import (  # noqa: E402
    qualcomm_e2e_m11_i167_offboard_bundle_persistence as persist,
)


CONTRACT_ID = "helion.qualcomm.e2e.m11.i168.offboard-verifier-cli.v1"
SCHEMA = 1
I166_BUNDLE_SHA256 = (
    "e2d3f7a9e3cd2a086bdcbe25d309f663ebc722fa20a602383abded76f23addb7"
)


@dataclass(frozen=True, slots=True)
class VerificationSummary:
    schema: int
    contract_id: str
    result: str
    physical_state: str
    case_count: int
    i160_receipt_raw_sha256: str
    i160_receipt_self_sha256: str
    i161_seal_raw_sha256: str
    i161_seal_self_sha256: str
    output_inventory_sha256: str
    i166_bundle_sha256: str
    i167_plan_sha256: str
    i167_bundle_raw_sha256: str
    i167_receipt_raw_sha256: str
    i167_receipt_self_sha256: str
    board_contacted: bool
    physical_subprocess_executed: bool
    qualification_authorized: bool
    release_blocked: bool
    summary_sha256: str


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _summary_projection(value: VerificationSummary) -> dict[str, object]:
    result = asdict(value)
    result.pop("summary_sha256")
    return result


def _summary_sha256(value: VerificationSummary) -> str:
    return _sha256(
        b"helion.i168.offboard-verifier-summary.v1\0"
        + _canonical(_summary_projection(value))
    )


def canonical_summary_bytes(value: VerificationSummary) -> bytes:
    return _canonical(asdict(value)) + b"\n"


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate key")
        value[key] = item
    return value


def validate_summary(value: object) -> bool:
    try:
        assert type(value) is VerificationSummary
        assert type(value.schema) is int and value.schema == SCHEMA
        assert value.contract_id == CONTRACT_ID
        assert value.result == "VERIFIED"
        assert value.physical_state == "PHYSICAL_PASS"
        assert type(value.case_count) is int and value.case_count == 3
        assert not isinstance(value.case_count, bool)
        for digest in (
            value.i160_receipt_raw_sha256,
            value.i160_receipt_self_sha256,
            value.i161_seal_raw_sha256,
            value.i161_seal_self_sha256,
            value.output_inventory_sha256,
            value.i166_bundle_sha256,
            value.i167_plan_sha256,
            value.i167_bundle_raw_sha256,
            value.i167_receipt_raw_sha256,
            value.i167_receipt_self_sha256,
            value.summary_sha256,
        ):
            assert _is_sha256(digest)
        assert value.i160_receipt_raw_sha256 == authority.I160_RECEIPT_RAW_SHA256
        assert value.i160_receipt_self_sha256 == (
            authority.I160_RECEIPT_SELF_SHA256
        )
        assert value.i161_seal_raw_sha256 == authority.I161_SEAL_RAW_SHA256
        assert value.i161_seal_self_sha256 == authority.I161_SEAL_SELF_SHA256
        assert value.output_inventory_sha256 == (
            "509d976c7d40eef10e2573df01383d296026f2fd253e3fd58710cb7a5ffa7cb2"
        )
        assert value.i166_bundle_sha256 == I166_BUNDLE_SHA256
        assert value.i167_plan_sha256 == persist.CURRENT_PLAN_SHA256
        assert value.i167_bundle_raw_sha256 == (
            persist.CURRENT_BUNDLE_RAW_SHA256
        )
        assert value.i167_receipt_raw_sha256 == (
            persist.CURRENT_RECEIPT_RAW_SHA256
        )
        assert value.i167_receipt_self_sha256 == (
            persist.CURRENT_RECEIPT_SELF_SHA256
        )
        assert value.board_contacted is False
        assert value.physical_subprocess_executed is False
        assert value.qualification_authorized is False
        assert value.release_blocked is True
        assert value.summary_sha256 == _summary_sha256(value)
        return True
    except (AssertionError, TypeError, ValueError):
        return False


def validate_summary_raw(
    raw: object,
    value: VerificationSummary,
) -> bool:
    try:
        if (
            type(raw) is not bytes
            or not raw
            or len(raw) > 16 * 1024
            or not raw.endswith(b"\n")
            or raw.endswith(b"\n\n")
            or b"\r" in raw
            or b"\x00" in raw
            or raw.startswith(b"\xef\xbb\xbf")
        ):
            return False
        decoded = json.loads(
            raw[:-1].decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=lambda _value: (_ for _ in ()).throw(
                ValueError("nonfinite")
            ),
        )
        expected = json.loads(_canonical(asdict(value)))
        return bool(
            type(decoded) is dict
            and decoded == expected
            and raw == canonical_summary_bytes(value)
            and validate_summary(value)
        )
    except (UnicodeError, ValueError, TypeError):
        return False


def verify_current() -> VerificationSummary:
    bundle = replay.build_current_offboard_replay_bundle()
    if not replay.validate_bundle(bundle):
        raise RuntimeError("I166 verification failed")
    plan = persist.build_plan(bundle)
    receipt = persist.readback(plan, bundle)
    receipt_raw_sha256 = persist.CURRENT_RECEIPT_RAW_SHA256
    value = VerificationSummary(
        SCHEMA,
        CONTRACT_ID,
        "VERIFIED",
        "PHYSICAL_PASS",
        3,
        authority.I160_RECEIPT_RAW_SHA256,
        authority.I160_RECEIPT_SELF_SHA256,
        authority.I161_SEAL_RAW_SHA256,
        authority.I161_SEAL_SELF_SHA256,
        bundle.completion_after.output_inventory_sha256,
        bundle.bundle_sha256,
        plan.plan_sha256,
        plan.bundle_raw_sha256,
        receipt_raw_sha256,
        receipt.receipt_self_sha256,
        False,
        False,
        False,
        True,
        "",
    )
    sealed = replace(value, summary_sha256=_summary_sha256(value))
    if not validate_summary(sealed):
        raise RuntimeError("I168 summary validation failed")
    return sealed


Verifier = Callable[[], VerificationSummary]


def main(
    argv: list[str] | None = None,
    verifier: Verifier = verify_current,
) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments:
        sys.stderr.write("i168 verifier: arguments are not accepted\n")
        return 64
    try:
        summary = verifier()
        if not validate_summary(summary):
            raise RuntimeError("invalid summary")
        raw = canonical_summary_bytes(summary)
        if not validate_summary_raw(raw, summary):
            raise RuntimeError("invalid summary bytes")
    except (MemoryError, SystemExit, KeyboardInterrupt, GeneratorExit):
        raise
    except BaseException:
        sys.stderr.write("i168 verifier: verification failed\n")
        return 2
    sys.stdout.buffer.write(raw)
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
