"""Frozen-contract tests for the I152 exact dependency wheelhouse."""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path

from test import qualcomm_e2e_m11_i152_exact_wheelhouse_parent as parent


def test_manifest_raw_maps_counts_sources_and_flags() -> None:
    raw, value = parent.load_manifest(Path.cwd())
    assert hashlib.sha256(raw).hexdigest() == parent.MANIFEST_RAW_SHA256
    assert value["counts"] == {
        "active_edges": 73,
        "cache_artifacts": 17,
        "i151_artifacts": 1,
        "selected_artifacts": 46,
        "staging_artifacts": 28,
    }
    assert Counter(
        artifact["source"] for artifact in value["artifacts"].values()
    ) == {"stage": 28, "cache": 17, "i151": 1}
    assert value["flags"] == {
        "board_or_adb_executed": False,
        "dependency_closure_physical_pass": False,
        "manual_wheel_mutation_used": False,
        "network_access_used": True,
        "package_install_executed": False,
        "physical_pass": False,
        "pip_subcommand_executed": False,
    }


def test_exact_physical_versions_and_filecheck_fallback_are_frozen() -> None:
    _raw, value = parent.load_manifest(Path.cwd())
    artifacts = value["artifacts"]
    assert artifacts["torch"]["version"] == "2.12.0+cpu"
    assert artifacts["torchao"]["version"] == "0.17.0+git02105d46"
    assert artifacts["transformers"]["version"] == "5.0.0rc1"
    assert artifacts["tokenizers"]["version"] == "0.23.0rc0"
    assert artifacts["safetensors"]["version"] == "0.8.0rc0"
    assert artifacts["numpy"]["version"] == "2.4.4"
    assert artifacts["scikit-learn"]["version"] == "1.7.1"
    assert value["filecheck_fallback"][
        "physical_environment_had_distribution"
    ] is False
    assert value["filecheck_fallback"]["selected_stable_version"] == "1.0.3"


def test_target_and_historical_anchor_are_exact() -> None:
    _raw, value = parent.load_manifest(Path.cwd())
    target = value["target_environment"]
    assert target["python_version"] == "3.11"
    assert target["platform_machine"] == "x86_64"
    assert target["sys_platform"] == "linux"
    assert target["root_extra"] == "qualcomm-gpt2"
    assert value["allowed_network_hosts"] == [
        "download.pytorch.org",
        "files.pythonhosted.org",
        "pypi.org",
    ]
    assert value["historical_i151"]["raw_sha256"] == (
        "edcbc53008eb66b724e0fb94118b42fe310b5dc1144abb415fe69cf0ae1087a8"
    )


def test_active_qualcomm_root_has_no_triton_edge() -> None:
    _raw, value = parent.load_manifest(Path.cwd())
    root_edges = [
        edge
        for edge in value["active_edges"]
        if edge["parent"] == "helion"
        and edge["parent_extra"] == "qualcomm-gpt2"
    ]
    assert len(root_edges) == 11
    assert all(edge["dependency"] != "triton" for edge in root_edges)
