"""Versioned legacy-ABI identity material for the mode-512 fused / mode-256
partial build-cache compatibility projection.

Why this exists
---------------
``device_jit`` derives the mode-512 fused (and mode-256 partial) runtime
identity -- ``cache_id`` (== ``build_id``, the ``_builds[cid]`` key AND the
``pool.acquire`` session-pool key) -- partly from a hash of the C headers the
build reads, including ``helion_hexagon_abi.h``. Hashing the WHOLE header folded
the F-A3 resident-evidence region into that identity, drifting the legacy cid on
every additive resident-side edit even though no legacy translation unit
references a resident define (B's Gate 2 ``legacy_mode512_runtime_identity_drift``).

The Tech-Lead-approved remedy is a *legacy ABI compatibility projection*: the
legacy dependency digest for ``helion_hexagon_abi.h`` is computed over

    current_base_region + FROZEN_CF57_RESIDENT_SUFFIX

where ``current_base_region`` is everything in today's header BEFORE the resident
marker (the bytes a legacy TU actually compiles against) and the frozen suffix is
the resident-only region captured at ``cf57b575`` -- the pre-F-A3 baseline whose
full legacy runtime identity the Tech Lead chose to preserve.

Because the base region is byte-identical at ``cf57b575`` and today
(``410d49c0``, 1073 bytes), the projection reconstructs the pre-F-A3 header
byte-for-byte, so the full legacy ``deps_sha`` / ``cid`` / ``_builds`` key /
session-pool key equal their pre-F-A3 values EXACTLY. A future edit to the base
region still moves the legacy identity (a real ABI break is still caught); an
edit to the current resident region does NOT (immunity). The resident skel
fingerprint in ``hexagon_cross`` continues to fold the WHOLE current header, so
resident-Q8 keeps an independent identity that includes the new ABI/evidence.

This material is IDENTITY MATERIAL ONLY. It is never compiled and never placed on
the include path. Only ``device_jit``'s legacy dependency digest reads it.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

# The resident FD+offset entrypoint marker: base region is everything before it,
# resident-only region everything from it to EOF.
ABI_RESIDENT_MARKER = b"/* resident FD+offset entrypoint (F-A2.2) */"

# Provenance of the frozen suffix (versioned identity material).
FROZEN_SUFFIX_SOURCE_COMMIT = "cf57b575"  # Phase F-A2.6 HANDOFF, pre-F-A3
FROZEN_SUFFIX_FILENAME = "abi_resident_suffix_cf57b575.bin"
FROZEN_SUFFIX_SHA256 = (
    "69c57586edae5a58d389726b6a73cbba6ab9146d6f11c222cb53355d46e61e4c"
)
FROZEN_SUFFIX_BYTES = 3904

# The resident-only namespace: every identifier defined in the resident suffix
# must match one of these prefixes. A legacy identifier appearing after the
# marker is a layering error (a legacy dep in the frozen region) and must fail.
RESIDENT_ONLY_PREFIXES = ("HELION_RESIDENT", "RESIDENT", "HEX_ERR_RES_")


def _material_path() -> Path:
    return Path(__file__).with_name(FROZEN_SUFFIX_FILENAME)


def frozen_cf57_resident_suffix() -> bytes:
    """The frozen ``cf57b575`` resident-only suffix, validated against its
    recorded length + SHA256 so a corrupted or swapped file fails loud rather
    than silently redefining the legacy runtime identity."""
    data = _material_path().read_bytes()
    if len(data) != FROZEN_SUFFIX_BYTES:
        raise LegacyIdentityMaterialError(
            f"frozen suffix length {len(data)} != recorded {FROZEN_SUFFIX_BYTES}")
    got = hashlib.sha256(data).hexdigest()
    if got != FROZEN_SUFFIX_SHA256:
        raise LegacyIdentityMaterialError(
            f"frozen suffix sha256 {got} != recorded {FROZEN_SUFFIX_SHA256}")
    if not data.startswith(ABI_RESIDENT_MARKER):
        raise LegacyIdentityMaterialError(
            "frozen suffix does not start with the resident marker")
    return data


class LegacyIdentityMaterialError(RuntimeError):
    """The frozen legacy-identity material or a current header failed a
    structural guard; the legacy runtime identity must not be computed from
    corrupt or mislayered material."""


def split_current_abi(abi_text: bytes) -> tuple[bytes, bytes]:
    """Split today's ``helion_hexagon_abi.h`` bytes into (base, resident_suffix)
    at the resident marker. The marker MUST appear exactly once."""
    n = abi_text.count(ABI_RESIDENT_MARKER)
    if n != 1:
        raise LegacyIdentityMaterialError(
            f"resident marker must appear exactly once, found {n}")
    idx = abi_text.index(ABI_RESIDENT_MARKER)
    return abi_text[:idx], abi_text[idx:]
