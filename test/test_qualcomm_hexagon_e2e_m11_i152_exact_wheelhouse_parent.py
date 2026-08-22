"""Frozen historical I152 codec replay and wheelhouse tests."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import stat

import pytest

from test import qualcomm_e2e_m11_i152_exact_wheelhouse_parent as parent
from test import qualcomm_e2e_m11_i153_revision_transition_contract as transition


@pytest.fixture(scope="module")
def external() -> dict[str, object]:
    repo = Path.cwd()
    manifest_raw, manifest = parent.load_manifest(repo)
    historical_i151 = transition.validate_frozen_receipt(transition.I151_ANCHOR)
    historical_i152 = transition.validate_frozen_receipt(transition.I152_ANCHOR)
    wheelhouse = parent.validate_wheelhouse(repo, manifest)
    return {
        "repo": repo,
        "manifest_raw": manifest_raw,
        "manifest": manifest,
        "historical": historical_i152["historical_i151_binding"],
        "historical_i151": historical_i151,
        "historical_i152": historical_i152,
        "wheelhouse": wheelhouse,
        "sources": historical_i152["source_files"],
    }


def _unsigned(external: dict[str, object]) -> dict[str, object]:
    repo = external["repo"]
    manifest_raw = external["manifest_raw"]
    manifest = external["manifest"]
    return {
        "schema": parent.SCHEMA,
        "status": parent.STATUS,
        "purpose": parent.PURPOSE,
        "qualification_scope": manifest["qualification_scope"],
        "board_or_adb_executed": False,
        "package_install_executed": False,
        "pip_subcommand_executed": False,
        "network_access_used": True,
        "manual_wheel_mutation_used": False,
        "code_ready": True,
        "physical_pass": False,
        "dependency_closure_physical_pass": False,
        "release_blocked": True,
        "qualification_authorized": False,
        "historical_i151_binding": external["historical"],
        "manifest_binding": {
            "path": str(repo / "test" / parent.MANIFEST_BASENAME),
            "raw_sha256": parent._sha256(manifest_raw),
            "schema": manifest["schema"],
            "artifact_map_sha256": manifest["artifact_map_sha256"],
            "active_edge_map_sha256": manifest["active_edge_map_sha256"],
            "selected_versions_sha256": manifest["selected_versions_sha256"],
        },
        "wheelhouse_binding": external["wheelhouse"],
        "source_files": external["sources"],
        "source_checkpoint_count": 2,
        "receipt_domain_sha256": "",
        "receipt_self_sha256": "",
    }


def _patch_frozen_i152_codec(monkeypatch, external: dict[str, object]) -> None:
    monkeypatch.setattr(
        parent,
        "load_manifest",
        lambda _repo: (external["manifest_raw"], external["manifest"]),
    )
    monkeypatch.setattr(
        parent,
        "validate_historical_i151",
        lambda _manifest: external["historical"],
    )
    monkeypatch.setattr(
        parent,
        "validate_wheelhouse",
        lambda _repo, _manifest: external["wheelhouse"],
    )
    monkeypatch.setattr(
        parent,
        "_source_hashes",
        lambda _repo: external["sources"],
    )


def _tamper(
    value: dict[str, object],
    path: tuple[object, ...],
    replacement: object,
) -> dict[str, object]:
    result = copy.deepcopy(value)
    target = result
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = replacement
    return result


def test_frozen_historical_i152_external_graph_and_transition(external) -> None:
    manifest = external["manifest"]
    with pytest.raises(
        parent.I152ExactWheelhouseError,
        match="historical I151 receipt binding",
    ):
        parent.validate_historical_i151(manifest)
    assert not transition.i151.validate_receipt(external["historical_i151"])
    assert tuple(
        transition.validate_frozen_receipt(anchor)
        for anchor in transition.ANCHORS
    )
    wheelhouse = external["wheelhouse"]
    assert wheelhouse["artifact_sources"] == {
        "stage": 28,
        "cache": 17,
        "i151": 1,
    }
    assert wheelhouse["staging_wheel_count"] == 28
    assert wheelhouse["staging_part_count"] == 0
    assert wheelhouse["resolver"]["selected_artifacts"] == 46
    assert wheelhouse["resolver"]["active_edges"] == 73
    assert wheelhouse["resolver"]["missing"] == []
    assert wheelhouse["resolver"]["specifier_conflicts"] == []


def test_frozen_historical_i152_canonical_codec_and_seal_refusal(
    external, monkeypatch
) -> None:
    _patch_frozen_i152_codec(monkeypatch, external)
    receipt = parent._seal_receipt(_unsigned(external))
    assert parent.validate_receipt(receipt)
    serialized = parent._canonical(receipt)
    assert serialized == parent._canonical(json.loads(serialized))
    assert parent.validate_receipt(json.loads(serialized))
    with pytest.raises(parent.I152ExactWheelhouseError, match="nonempty"):
        parent._seal_receipt(receipt)


@pytest.mark.parametrize(
    "path,replacement",
    (
        (("unexpected",), True),
        (("board_or_adb_executed",), True),
        (("package_install_executed",), True),
        (("pip_subcommand_executed",), True),
        (("network_access_used",), False),
        (("manual_wheel_mutation_used",), True),
        (("physical_pass",), True),
        (("dependency_closure_physical_pass",), True),
        (("release_blocked",), False),
        (("historical_i151_binding", "raw_sha256"), "0" * 64),
        (("manifest_binding", "artifact_map_sha256"), "0" * 64),
        (("wheelhouse_binding", "artifact_sources", "stage"), 27),
        (("wheelhouse_binding", "resolver", "missing"), ["torch"]),
        (("wheelhouse_binding", "resolver", "active_edges"), 72),
        (("wheelhouse_binding", "torch_sha256"), "0" * 64),
        (("source_files", parent.SOURCE_FILES[-1]), "0" * 64),
        (("source_checkpoint_count",), 1),
    ),
)
def test_frozen_historical_i152_critical_nested_tamper_refused(
    external, monkeypatch, path: tuple[object, ...], replacement: object
) -> None:
    _patch_frozen_i152_codec(monkeypatch, external)
    bad = parent._seal_receipt(_tamper(_unsigned(external), path, replacement))
    assert not parent.validate_receipt(bad)


def test_safe_short_write_mode_0600_and_directory_fsync(
    tmp_path, monkeypatch
) -> None:
    tmp_path.chmod(0o700)
    original_write = parent.os.write

    def short_write(fd: int, payload: object) -> int:
        return original_write(fd, payload[:3])

    monkeypatch.setattr(parent.os, "write", short_write)
    parent._publish(tmp_path, b"abcdefgh")
    output = tmp_path / parent.RECEIPT_BASENAME
    assert output.read_bytes() == b"abcdefgh"
    assert output.stat().st_uid == os.getuid()
    assert stat.S_IMODE(output.stat().st_mode) == 0o600


def test_frozen_historical_i152_codec_publishes_board_free_receipt(
    external, tmp_path, monkeypatch
) -> None:
    tmp_path.chmod(0o700)
    _patch_frozen_i152_codec(monkeypatch, external)
    output = parent.execute_code_gate(str(tmp_path))
    raw = output.read_bytes()
    value = json.loads(raw)
    assert raw == parent._canonical(value)
    assert parent.validate_receipt(value)
    assert value["physical_pass"] is False
    assert value["package_install_executed"] is False
