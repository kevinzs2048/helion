"""I60 R0H resident-decode capture transport boundary contract."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Final

from test import (
    qualcomm_e2e_m11_i59_r0h_resident_decode_coarse_boundary_diagnostic as i59,
)


WORK_ORDER: Final = (
    "M11-R0H-OFFBOARD-RESIDENT-DECODE-CAPTURE-TRANSPORT-BOUNDARY-PACKAGE"
)
PURPOSE: Final = "M11-R0H-RESIDENT-DECODE-CAPTURE-TRANSPORT-BOUNDARY"
REFUSAL: Final = "OFFBOARD_I60_R0H_CAPTURE_TRANSPORT_BOUNDARY_REFUSED"
PAYLOAD_NBYTES: Final = 3072
TERMINAL_BOUNDARY: Final = "terminal_anchor"
PRE_LN_CAPTURE_POINT: Final = "layer0_mode528_preinvoke_resident_inputs"
SHA256_RE: Final = re.compile(r"[0-9a-f]{64}\Z")


class R0HCaptureTransportBoundaryRefusedError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class BoundaryCaptureBytes:
    layer: int
    tap: str
    boundary: str
    shape: tuple[int, int]
    dtype: str
    byte_order: str
    layout: str
    payload: bytes


@dataclass(frozen=True, slots=True)
class TerminalCaptureBytes:
    boundary: str
    shape: tuple[int, int]
    dtype: str
    byte_order: str
    layout: str
    payload: bytes


@dataclass(frozen=True, slots=True)
class PreLNResidentDigestCapture:
    capture_point: str
    ingress_sha256: str
    gamma_sha256: str
    beta_sha256: str


@dataclass(frozen=True, slots=True)
class CaptureDigestPackage:
    manifest: tuple[i59.CoarseBoundaryDigest, ...]
    terminal_sha256: str
    pre_ln_resident: PreLNResidentDigestCapture | None = None


def _boundary_for(tap: str) -> str | None:
    return next(
        (boundary for key, boundary in i59.BOUNDARIES if key == tap),
        None,
    )


def _valid_metadata(
    *,
    shape: object,
    dtype: object,
    byte_order: object,
    layout: object,
) -> bool:
    return (
        type(shape) is tuple
        and len(shape) == 2
        and all(type(dimension) is int for dimension in shape)
        and shape == i59.SHAPE
        and type(dtype) is str
        and dtype == i59.DTYPE
        and type(byte_order) is str
        and byte_order == i59.BYTE_ORDER
        and type(layout) is str
        and layout == i59.LAYOUT
    )


def validate_boundary_capture(
    value: object,
    *,
    expected_layer: object,
    expected_tap: object,
) -> bool:
    return (
        type(value) is BoundaryCaptureBytes
        and type(expected_layer) is int
        and type(expected_tap) is str
        and type(value.layer) is int
        and value.layer == expected_layer
        and 0 <= value.layer < i59.LAYER_COUNT
        and type(value.tap) is str
        and value.tap == expected_tap
        and type(value.boundary) is str
        and value.boundary == _boundary_for(expected_tap)
        and _valid_metadata(
            shape=value.shape,
            dtype=value.dtype,
            byte_order=value.byte_order,
            layout=value.layout,
        )
        and type(value.payload) is bytes
        and len(value.payload) == PAYLOAD_NBYTES
    )


def validate_boundary_captures(value: object) -> bool:
    return (
        type(value) is tuple
        and len(value) == i59.MANIFEST_COUNT
        and all(
            validate_boundary_capture(
                capture,
                expected_layer=layer,
                expected_tap=tap,
            )
            for capture, (layer, tap) in zip(
                value,
                i59.canonical_coordinates(),
            )
        )
    )


def validate_terminal_capture(value: object) -> bool:
    return (
        type(value) is TerminalCaptureBytes
        and type(value.boundary) is str
        and value.boundary == TERMINAL_BOUNDARY
        and _valid_metadata(
            shape=value.shape,
            dtype=value.dtype,
            byte_order=value.byte_order,
            layout=value.layout,
        )
        and type(value.payload) is bytes
        and len(value.payload) == PAYLOAD_NBYTES
    )


def validate_capture_digest_package(value: object) -> bool:
    return (
        type(value) is CaptureDigestPackage
        and i59.validate_manifest(value.manifest) is True
        and type(value.terminal_sha256) is str
        and SHA256_RE.fullmatch(value.terminal_sha256) is not None
        and (
            value.pre_ln_resident is None
            or validate_pre_ln_resident_digest_capture(value.pre_ln_resident)
            is True
        )
    )


def validate_pre_ln_resident_digest_capture(value: object) -> bool:
    return (
        type(value) is PreLNResidentDigestCapture
        and type(value.capture_point) is str
        and value.capture_point == PRE_LN_CAPTURE_POINT
        and all(
            type(digest) is str and SHA256_RE.fullmatch(digest) is not None
            for digest in (
                value.ingress_sha256,
                value.gamma_sha256,
                value.beta_sha256,
            )
        )
    )


def build_capture_digest_package(
    *,
    captures: object,
    terminal: object,
    pre_ln_resident: object = None,
) -> CaptureDigestPackage:
    try:
        if (
            validate_boundary_captures(captures) is not True
            or validate_terminal_capture(terminal) is not True
            or (
                pre_ln_resident is not None
                and validate_pre_ln_resident_digest_capture(pre_ln_resident)
                is not True
            )
        ):
            raise RuntimeError
        assert type(captures) is tuple
        assert type(terminal) is TerminalCaptureBytes
        manifest = tuple(
            i59.CoarseBoundaryDigest(
                layer=capture.layer,
                tap=capture.tap,
                boundary=capture.boundary,
                shape=capture.shape,
                dtype=capture.dtype,
                byte_order=capture.byte_order,
                layout=capture.layout,
                sha256=hashlib.sha256(capture.payload).hexdigest(),
            )
            for capture in captures
        )
        package = CaptureDigestPackage(
            manifest=manifest,
            terminal_sha256=hashlib.sha256(terminal.payload).hexdigest(),
            pre_ln_resident=pre_ln_resident,
        )
        if validate_capture_digest_package(package) is not True:
            raise RuntimeError
        return package
    except BaseException:
        raise R0HCaptureTransportBoundaryRefusedError(REFUSAL) from None
