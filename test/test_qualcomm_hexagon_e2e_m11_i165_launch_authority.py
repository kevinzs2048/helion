"""Pure and read-only gates for the I165 launch authority."""

from __future__ import annotations

import builtins
from dataclasses import replace
import errno
import os
import subprocess

import pytest

from test import qualcomm_e2e_m11_i165_launch_authority as authority


def _reseal(
    value: authority.LaunchAuthorityManifest,
) -> authority.LaunchAuthorityManifest:
    return replace(value, manifest_sha256=authority._manifest_sha256(value))


def test_current_manifest_is_pure_canonical_and_self_sealed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def reject(*_args: object, **_kwargs: object) -> object:
        calls.append("unexpected")
        raise AssertionError("pure manifest touched an external boundary")

    monkeypatch.setattr(builtins, "open", reject)
    monkeypatch.setattr(os, "open", reject)
    monkeypatch.setattr(os, "stat", reject)
    monkeypatch.setattr(os, "lstat", reject)
    monkeypatch.setattr(subprocess, "Popen", reject)
    plan = authority.build_current_plan()
    manifest = authority.build_manifest(plan)
    assert authority.validate_manifest(manifest, plan)
    assert manifest.plan_sha256 == plan.plan_sha256
    assert manifest.console.sha256 == (
        "8625e790386a6773b9619bc03e48c2fd0ba53fb885dff2fb8d88bcd9174cef2c"
    )
    assert len(manifest.snapshot_assets) == 7
    assert manifest.snapshot_assets[3].regular.size == 548105171
    assert calls == []


@pytest.mark.parametrize(
    "field",
    (
        "plan_sha256",
        "console_path",
        "cwd_mode",
        "snapshot_path",
        "snapshot_assets",
        "source_files",
        "i160_receipt_raw_sha256",
        "i161_seal_self_sha256",
    ),
)
def test_manifest_stale_and_attacker_reseal_are_rejected(field: str) -> None:
    plan = authority.build_current_plan()
    manifest = authority.build_manifest(plan)
    if field in {"cwd_mode"}:
        value: object = 0o755
    elif field in {"snapshot_assets", "source_files"}:
        value = getattr(manifest, field)[:-1]
    else:
        value = "0" * 64 if field.endswith("sha256") else "/attacker"
    drifted = replace(manifest, **{field: value})
    for candidate in (drifted, _reseal(drifted)):
        with pytest.raises(authority.I165AuthorityError):
            authority.validate_manifest(candidate, plan)


def test_plan_path_and_environment_reseal_cannot_change_authority() -> None:
    plan = authority.build_current_plan()
    manifest = authority.build_manifest(plan)
    environment = dict(plan.environment)
    environment["HELION_HEXAGON_DEVICE"] = "192.0.2.1:5555"
    drifted = replace(
        plan,
        environment=tuple(sorted(environment.items())),
    )
    resealed = replace(
        drifted,
        plan_sha256=authority.orchestration._plan_sha256(drifted),
    )
    with pytest.raises(authority.orchestration.I163OrchestrationError):
        authority.validate_manifest(manifest, resealed)


def test_current_launch_authority_is_fd_bound_and_complete() -> None:
    plan = authority.build_current_plan()
    manifest = authority.build_manifest(plan)
    evidence = authority.verify_current_authority(manifest, plan)
    assert authority.validate_runtime_evidence(evidence, manifest, plan)
    assert evidence.console.sha256 == manifest.console.sha256
    assert evidence.cwd.entries == ()
    assert evidence.snapshot.entries == tuple(
        asset.name for asset in manifest.snapshot_assets
    )
    assert tuple(item.link_target for item in evidence.snapshot_links) == tuple(
        item.link_target for item in manifest.snapshot_assets
    )
    assert tuple(item.sha256 for item in evidence.snapshot_assets) == tuple(
        item.regular.sha256 for item in manifest.snapshot_assets
    )
    assert tuple(item.sha256 for item in evidence.source_files) == tuple(
        digest for _path, digest in manifest.source_files
    )
    assert tuple(item.sha256 for item in evidence.receipts) == (
        authority.I160_RECEIPT_RAW_SHA256,
        authority.I161_SEAL_RAW_SHA256,
    )
    assert len(
        {(item.device, item.inode) for item in evidence.snapshot_assets}
    ) == len(manifest.snapshot_assets)


@pytest.mark.parametrize(
    "attack",
    ("bool-device", "source-sha", "link-target", "snapshot-set", "identity"),
)
def test_runtime_evidence_coordinated_reseal_is_rejected(attack: str) -> None:
    plan = authority.build_current_plan()
    manifest = authority.build_manifest(plan)
    evidence = authority.verify_current_authority(manifest, plan)
    if attack == "bool-device":
        drifted = replace(
            evidence,
            console=replace(evidence.console, device=True),
        )
    elif attack == "source-sha":
        source = replace(evidence.source_files[0], sha256="0" * 64)
        drifted = replace(
            evidence,
            source_files=(source, *evidence.source_files[1:]),
        )
    elif attack == "link-target":
        link = replace(evidence.snapshot_links[0], link_target="../../attacker")
        drifted = replace(
            evidence,
            snapshot_links=(link, *evidence.snapshot_links[1:]),
        )
    elif attack == "snapshot-set":
        drifted = replace(
            evidence,
            snapshot=replace(
                evidence.snapshot,
                entries=evidence.snapshot.entries[:-1],
            ),
        )
    else:
        receipt = replace(
            evidence.receipts[0],
            device=evidence.source_files[0].device,
            inode=evidence.source_files[0].inode,
        )
        drifted = replace(evidence, receipts=(receipt, evidence.receipts[1]))
    resealed = replace(
        drifted,
        evidence_sha256=authority._evidence_sha256(drifted),
    )
    assert not authority.validate_runtime_evidence(resealed, manifest, plan)


def test_midstream_read_failure_closes_every_owned_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = authority.build_current_plan()
    manifest = authority.build_manifest(plan)
    original_open = authority.os.open
    original_read = authority.os.read
    original_fstat = authority.os.fstat
    descriptors: list[int] = []
    read_calls = 0

    def opened(*args: object, **kwargs: object) -> int:
        descriptor = original_open(*args, **kwargs)
        descriptors.append(descriptor)
        return descriptor

    def read(descriptor: int, size: int) -> bytes:
        nonlocal read_calls
        read_calls += 1
        if read_calls == 3:
            raise OSError(errno.EIO, "attacker read detail")
        return original_read(descriptor, size)

    monkeypatch.setattr(authority.os, "open", opened)
    monkeypatch.setattr(authority.os, "read", read)
    with pytest.raises(authority.I165AuthorityError) as captured:
        authority.verify_current_authority(manifest, plan)
    assert "attacker" not in str(captured.value)
    assert read_calls == 3 and descriptors
    for descriptor in descriptors:
        with pytest.raises(OSError) as closed:
            original_fstat(descriptor)
        assert closed.value.errno == errno.EBADF


def test_transient_stream_eintr_is_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = authority.build_current_plan()
    manifest = authority.build_manifest(plan)
    original_read = authority.os.read
    calls = 0

    def read(descriptor: int, size: int) -> bytes:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError(errno.EINTR, "transient")
        return original_read(descriptor, size)

    monkeypatch.setattr(authority.os, "read", read)
    evidence = authority.verify_current_authority(manifest, plan)
    assert authority.validate_runtime_evidence(evidence, manifest, plan)
    assert calls > 1


def test_close_after_effect_is_proven_and_does_not_mask_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = authority.build_current_plan()
    manifest = authority.build_manifest(plan)
    original_close = authority.os.close
    close_calls = 0

    def close(descriptor: int) -> None:
        nonlocal close_calls
        close_calls += 1
        original_close(descriptor)
        if close_calls == 1:
            raise OSError(errno.EIO, "after effect")

    monkeypatch.setattr(authority.os, "close", close)
    evidence = authority.verify_current_authority(manifest, plan)
    assert authority.validate_runtime_evidence(evidence, manifest, plan)
    assert close_calls > 20


def test_persistent_close_failure_retains_only_exact_unreleased_fd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = authority.build_current_plan()
    manifest = authority.build_manifest(plan)
    original_open = authority.os.open
    original_close = authority.os.close
    original_fstat = authority.os.fstat
    descriptors: list[int] = []
    blocked: list[int] = []

    def opened(*args: object, **kwargs: object) -> int:
        descriptor = original_open(*args, **kwargs)
        descriptors.append(descriptor)
        return descriptor

    def close(descriptor: int) -> None:
        if not blocked:
            blocked.append(descriptor)
        if descriptor == blocked[0]:
            raise OSError(errno.EIO, "persistent close detail")
        original_close(descriptor)

    monkeypatch.setattr(authority.os, "open", opened)
    monkeypatch.setattr(authority.os, "close", close)
    try:
        with pytest.raises(
            authority.I165AuthorityError,
            match="descriptor cleanup",
        ):
            authority.verify_current_authority(manifest, plan)
        assert blocked and descriptors
        open_descriptors = []
        for descriptor in descriptors:
            try:
                original_fstat(descriptor)
            except OSError as error:
                assert error.errno == errno.EBADF
            else:
                open_descriptors.append(descriptor)
        assert open_descriptors == blocked
    finally:
        if blocked:
            original_close(blocked[0])
            with pytest.raises(OSError) as closed:
                original_fstat(blocked[0])
            assert closed.value.errno == errno.EBADF


def test_runtime_opens_are_componentwise_nofollow_and_links_are_never_opened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = authority.build_current_plan()
    manifest = authority.build_manifest(plan)
    original_open = authority.os.open
    calls: list[tuple[object, int, object]] = []

    def opened(
        path: object,
        flags: int,
        *args: object,
        **kwargs: object,
    ) -> int:
        calls.append((path, flags, kwargs.get("dir_fd")))
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(authority.os, "open", opened)
    evidence = authority.verify_current_authority(manifest, plan)
    assert authority.validate_runtime_evidence(evidence, manifest, plan)
    assert calls
    absolute = [call for call in calls if call[0] == "/"]
    relative = [call for call in calls if call[0] != "/"]
    assert absolute and all(call[2] is None for call in absolute)
    assert all(
        type(path) is str
        and "/" not in path
        and type(parent) is int
        and flags & os.O_NOFOLLOW
        and flags & os.O_CLOEXEC
        for path, flags, parent in relative
    )
    opened_names = {str(path) for path, _flags, _parent in relative}
    assert not opened_names.intersection(
        asset.name for asset in manifest.snapshot_assets
    )


@pytest.mark.parametrize("target", ("console", "snapshot-link"))
def test_post_open_or_readlink_name_replacement_is_refused_without_mutation(
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> None:
    plan = authority.build_current_plan()
    manifest = authority.build_manifest(plan)
    original = authority._nofollow_stat
    victim = authority.CONSOLE.name if target == "console" else "config.json"
    replacement = "python" if target == "console" else "generation_config.json"
    victim_calls = 0

    def nofollow(parent: int, name: str) -> os.stat_result:
        nonlocal victim_calls
        if name == victim:
            victim_calls += 1
            if victim_calls == 2:
                return original(parent, replacement)
        return original(parent, name)

    monkeypatch.setattr(authority, "_nofollow_stat", nofollow)
    with pytest.raises(authority.I165AuthorityError):
        authority.verify_current_authority(manifest, plan)
    assert victim_calls == 2
