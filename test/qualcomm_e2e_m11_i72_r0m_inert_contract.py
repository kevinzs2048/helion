"""Inert I72 value and field contracts with no board or importlib authority."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final


PREPARED_FIELDS: Final = (
    "torch",
    "m8",
    "m11",
    "generation",
    "model_adapter",
    "bound_model",
    "prefix_result",
    "state",
    "expected_shapes",
    "cache_stats",
    "cache_hashes",
    "tensor_guards",
)
HANDOFF_FIELDS: Final = ("model", "state", "oracle", "provenance_guard")
AUTHORIZATION_FIELDS: Final = (
    "envelope_sha256",
    "child_sha256",
    "seal_sha256",
    "launcher_sha256",
    "purpose",
    "attempt_budget",
    "authorization_sha256",
)
AUTHORIZATION_PURPOSE: Final = "M11-R0M-PHYSICAL-OPEN-BOUNDARY-DIAGNOSTIC"
ATTEMPT_BUDGET: Final = 1


@dataclass
class PreparedM10:
    torch: Any
    m8: Any
    m11: Any
    generation: Any
    model_adapter: Any
    bound_model: Any
    prefix_result: Any
    state: dict[str, Any]
    expected_shapes: dict[str, tuple[int, ...]]
    cache_stats: dict[str, tuple[int, ...]]
    cache_hashes: dict[str, str]
    tensor_guards: dict[str, tuple[object, ...]]


@dataclass(frozen=True, slots=True)
class ActualPhysicalArtifacts:
    build: object
    runner_build: object
    identity: dict[str, object]


if tuple(PreparedM10.__dataclass_fields__) != PREPARED_FIELDS:
    raise RuntimeError
