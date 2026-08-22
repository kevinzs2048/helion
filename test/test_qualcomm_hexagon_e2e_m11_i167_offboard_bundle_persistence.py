"""Pure gates for the I167 off-board persistence plan."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import errno
import os
from pathlib import Path
import stat
import subprocess

import pytest

from test import qualcomm_e2e_m11_i166_offboard_replay_bundle as replay
from test import qualcomm_e2e_m11_i167_offboard_bundle_persistence as persist


@pytest.fixture(scope="module")
def current_bundle() -> replay.OffboardReplayBundle:
    return replay.build_current_offboard_replay_bundle()


def test_current_persistence_plan_is_sealed_and_canonical(
    current_bundle: replay.OffboardReplayBundle,
) -> None:
    plan = persist.build_plan(current_bundle)
    assert persist.validate_plan(plan, current_bundle)
    assert plan.approved_root == "/home/kevin/.helion"
    assert plan.output_name == "i167-offboard-replay-bundle-1"
    assert plan.bundle_sha256 == current_bundle.bundle_sha256
    assert plan.directory_mode == 0o700
    assert plan.file_mode == 0o600
    assert plan.absence_first is plan.no_overwrite is True
    assert plan.physical_subprocess_executed is False
    assert plan.board_contacted is False
    assert plan.acceptance_authorized is False
    assert plan.release_blocked is True
    raw = persist.canonical_plan_bytes(plan)
    assert persist.validate_plan_raw(raw, plan, current_bundle)
    assert raw.endswith(b"\n") and not raw.endswith(b"\n\n")


def test_current_persisted_bundle_has_exact_readback(
    current_bundle: replay.OffboardReplayBundle,
) -> None:
    plan = persist.build_plan(current_bundle)
    assert plan.plan_sha256 == persist.CURRENT_PLAN_SHA256
    assert plan.bundle_raw_sha256 == persist.CURRENT_BUNDLE_RAW_SHA256
    receipt = persist.readback(plan, current_bundle)
    assert receipt.receipt_self_sha256 == persist.CURRENT_RECEIPT_SELF_SHA256
    output = persist.HELION_ROOT / plan.output_name
    receipt_path = output / plan.receipt_name
    assert hashlib.sha256(receipt_path.read_bytes()).hexdigest() == (
        persist.CURRENT_RECEIPT_RAW_SHA256
    )
    assert stat.S_IMODE(output.lstat().st_mode) == 0o700
    assert stat.S_IMODE(receipt_path.lstat().st_mode) == 0o600
    assert receipt_path.lstat().st_nlink == 1
    assert receipt.board_contacted is False
    assert receipt.physical_subprocess_executed is False
    assert receipt.acceptance_authorized is False
    assert receipt.release_blocked is True


@pytest.mark.parametrize(
    "field,value",
    (
        ("approved_root", "/"),
        ("output_name", "../escape"),
        ("bundle_name", "other.json"),
        ("receipt_name", "other.json"),
        ("source_files", ()),
        ("bundle_sha256", "0" * 64),
        ("bundle_raw_sha256", "0" * 64),
        ("bundle_raw_size", True),
        ("owner_uid", True),
        ("directory_mode", 0o755),
        ("file_mode", 0o644),
        ("absence_first", False),
        ("no_overwrite", False),
        ("physical_subprocess_executed", True),
        ("board_contacted", True),
        ("acceptance_authorized", True),
        ("release_blocked", False),
    ),
)
def test_semantic_drift_is_rejected_even_after_reseal(
    current_bundle: replay.OffboardReplayBundle,
    field: str,
    value: object,
) -> None:
    plan = persist.build_plan(current_bundle)
    drifted = replace(plan, **{field: value})
    resealed = replace(
        drifted,
        plan_sha256=persist._plan_sha256(drifted),
    )
    assert not persist.validate_plan(drifted, current_bundle)
    assert not persist.validate_plan(resealed, current_bundle)


def test_plan_raw_framing_is_strict(
    current_bundle: replay.OffboardReplayBundle,
) -> None:
    plan = persist.build_plan(current_bundle)
    raw = persist.canonical_plan_bytes(plan)
    for malformed in (
        raw[:-1],
        raw + b"\n",
        b"\xef\xbb\xbf" + raw,
        raw.replace(b"{", b"{ ", 1),
        b'{"duplicate":1,"duplicate":1}\n',
        b'{"value":NaN}\n',
        b"\xff\n",
    ):
        assert not persist.validate_plan_raw(
            malformed,
            plan,
            current_bundle,
        )


def test_plan_builder_and_validator_are_filesystem_pure(
    current_bundle: replay.OffboardReplayBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def reject(*_args: object, **_kwargs: object) -> object:
        calls.append("filesystem")
        raise AssertionError("filesystem access is forbidden")

    monkeypatch.setattr(os, "open", reject)
    monkeypatch.setattr(os, "stat", reject)
    monkeypatch.setattr(os, "lstat", reject)
    monkeypatch.setattr(Path, "open", reject)
    monkeypatch.setattr(Path, "read_bytes", reject)
    plan = persist.build_plan(current_bundle)
    assert persist.validate_plan(plan, current_bundle)
    assert calls == []


@pytest.mark.parametrize(
    "field,value",
    (
        ("state", "PHYSICAL_PASS"),
        ("plan_sha256", "0" * 64),
        ("bundle_raw_size", True),
        ("source_evidence", ()),
        ("owner_uid", True),
        ("directory_mode", 0o755),
        ("physical_subprocess_executed", True),
        ("board_contacted", True),
        ("acceptance_authorized", True),
        ("release_blocked", False),
    ),
)
def test_receipt_semantic_drift_and_reseal_are_rejected(
    current_bundle: replay.OffboardReplayBundle,
    field: str,
    value: object,
) -> None:
    plan = persist.build_plan(current_bundle)
    receipt = persist.build_receipt(
        plan,
        current_bundle,
        persist._verify_source_files(),
    )
    drifted = replace(receipt, **{field: value})
    resealed = replace(
        drifted,
        receipt_self_sha256=persist._receipt_self_sha256(drifted),
    )
    assert not persist.validate_receipt(drifted, plan, current_bundle)
    assert not persist.validate_receipt(resealed, plan, current_bundle)


def _synthetic_root(tmp_path: Path) -> Path:
    root = tmp_path / "helion-root"
    root.mkdir(mode=0o700)
    root.chmod(0o700)
    return root


def test_synthetic_persistence_and_readback_are_exact(
    current_bundle: replay.OffboardReplayBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process_calls: list[str] = []

    def reject_process(*_args: object, **_kwargs: object) -> object:
        process_calls.append("process")
        raise AssertionError("process execution is forbidden")

    monkeypatch.setattr(subprocess, "Popen", reject_process)
    monkeypatch.setattr(subprocess, "run", reject_process)
    root = _synthetic_root(tmp_path)
    plan = persist.build_plan(current_bundle, root)
    receipt = persist.persist_bundle(plan, current_bundle)
    assert persist.validate_receipt(receipt, plan, current_bundle)
    assert persist.readback(plan, current_bundle) == receipt
    output = root / plan.output_name
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    assert sorted(path.name for path in output.iterdir()) == sorted(
        (plan.bundle_name, plan.receipt_name)
    )
    bundle_path = output / plan.bundle_name
    receipt_path = output / plan.receipt_name
    assert stat.S_IMODE(bundle_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(receipt_path.stat().st_mode) == 0o600
    assert bundle_path.stat().st_nlink == receipt_path.stat().st_nlink == 1
    bundle_raw = bundle_path.read_bytes()
    receipt_raw = receipt_path.read_bytes()
    assert hashlib.sha256(bundle_raw).hexdigest() == plan.bundle_raw_sha256
    assert persist.validate_receipt_raw(
        receipt_raw,
        receipt,
        plan,
        current_bundle,
    )
    before = tuple(
        (path.name, path.read_bytes(), path.stat().st_mode)
        for path in sorted(output.iterdir())
    )
    with pytest.raises(persist.I167PersistenceError, match="output exists"):
        persist.persist_bundle(plan, current_bundle)
    after = tuple(
        (path.name, path.read_bytes(), path.stat().st_mode)
        for path in sorted(output.iterdir())
    )
    assert after == before
    assert process_calls == []


@pytest.mark.parametrize("kind", ("directory", "symlink"))
def test_preexisting_output_is_preserved_without_following_symlink(
    current_bundle: replay.OffboardReplayBundle,
    tmp_path: Path,
    kind: str,
) -> None:
    root = _synthetic_root(tmp_path)
    output = root / persist.OUTPUT_NAME
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o700)
    marker = outside / "marker"
    marker.write_bytes(b"outside-sentinel")
    marker.chmod(0o640)
    if kind == "directory":
        output.mkdir(mode=0o700)
        local_marker = output / "local-marker"
        local_marker.write_bytes(b"local-sentinel")
        local_marker.chmod(0o640)
    else:
        output.symlink_to(outside, target_is_directory=True)
    plan = persist.build_plan(current_bundle, root)
    marker_before = (
        marker.read_bytes(),
        marker.lstat().st_ino,
        marker.lstat().st_nlink,
        stat.S_IMODE(marker.lstat().st_mode),
    )
    with pytest.raises(persist.I167PersistenceError, match="output exists"):
        persist.persist_bundle(plan, current_bundle)
    assert output.is_symlink() is (kind == "symlink")
    assert (
        marker.read_bytes(),
        marker.lstat().st_ino,
        marker.lstat().st_nlink,
        stat.S_IMODE(marker.lstat().st_mode),
    ) == marker_before
    if kind == "directory":
        assert (output / "local-marker").read_bytes() == b"local-sentinel"


@pytest.mark.parametrize(
    "fault_stage",
    (
        "directory:after_mkdir",
        "directory:after_chmod",
        "directory:after_self_fsync",
        "directory:after_root_fsync",
        "bundle:after_open",
        "bundle:after_chmod",
        "bundle:after_write",
        "bundle:after_file_fsync",
        "bundle:after_close",
        "bundle:after_directory_fsync",
        "receipt:after_open",
        "receipt:after_chmod",
        "receipt:after_write",
        "receipt:after_file_fsync",
        "receipt:after_close",
        "receipt:after_directory_fsync",
        "transaction:before_readback",
        "transaction:after_readback",
    ),
)
def test_fault_after_each_effect_rolls_back_exact_owned_output(
    current_bundle: replay.OffboardReplayBundle,
    tmp_path: Path,
    fault_stage: str,
) -> None:
    root = _synthetic_root(tmp_path)
    plan = persist.build_plan(current_bundle, root)
    calls: list[str] = []

    def hook(stage: str) -> None:
        calls.append(stage)
        if stage == fault_stage:
            raise RuntimeError("attacker transaction detail")

    with pytest.raises(
        persist.I167PersistenceError,
        match="transaction",
    ) as captured:
        persist.persist_bundle(plan, current_bundle, hook)
    assert calls.count(fault_stage) == 1
    assert captured.value.rollback_complete is True
    assert captured.value.committed is False
    assert not (root / plan.output_name).exists()
    assert tuple(root.iterdir()) == ()


def test_fault_with_bundle_name_replacement_preserves_replacement(
    current_bundle: replay.OffboardReplayBundle,
    tmp_path: Path,
) -> None:
    root = _synthetic_root(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o700)
    marker = outside / "marker"
    marker.write_bytes(b"outside-sentinel")
    marker.chmod(0o640)
    plan = persist.build_plan(current_bundle, root)
    output = root / plan.output_name
    backup = output / "owned-backup"
    replacement = output / plan.bundle_name

    def hook(stage: str) -> None:
        if stage != "bundle:after_write":
            return
        replacement.rename(backup)
        replacement.symlink_to(marker)
        raise RuntimeError("attacker replacement detail")

    marker_before = (
        marker.read_bytes(),
        marker.lstat().st_ino,
        marker.lstat().st_nlink,
        stat.S_IMODE(marker.lstat().st_mode),
    )
    with pytest.raises(
        persist.I167PersistenceError,
        match="transaction",
    ) as captured:
        persist.persist_bundle(plan, current_bundle, hook)
    assert captured.value.rollback_complete is False
    assert captured.value.committed is False
    assert replacement.is_symlink()
    assert replacement.readlink() == marker
    assert backup.is_file()
    assert (
        marker.read_bytes(),
        marker.lstat().st_ino,
        marker.lstat().st_nlink,
        stat.S_IMODE(marker.lstat().st_mode),
    ) == marker_before
    assert sorted(path.name for path in output.iterdir()) == sorted(
        (plan.bundle_name, backup.name)
    )


def test_readback_rejects_same_size_bundle_tamper_without_mutation(
    current_bundle: replay.OffboardReplayBundle,
    tmp_path: Path,
) -> None:
    root = _synthetic_root(tmp_path)
    plan = persist.build_plan(current_bundle, root)
    persist.persist_bundle(plan, current_bundle)
    bundle_path = root / plan.output_name / plan.bundle_name
    original = bundle_path.read_bytes()
    replacement = bytes((original[0] ^ 1,)) + original[1:]
    bundle_path.write_bytes(replacement)
    bundle_path.chmod(0o600)
    before = (
        bundle_path.read_bytes(),
        bundle_path.lstat().st_ino,
        bundle_path.lstat().st_nlink,
        stat.S_IMODE(bundle_path.lstat().st_mode),
    )
    with pytest.raises(persist.I167PersistenceError, match="bundle readback"):
        persist.readback(plan, current_bundle)
    assert (
        bundle_path.read_bytes(),
        bundle_path.lstat().st_ino,
        bundle_path.lstat().st_nlink,
        stat.S_IMODE(bundle_path.lstat().st_mode),
    ) == before


def test_readback_rejects_receipt_symlink_without_reading_outside(
    current_bundle: replay.OffboardReplayBundle,
    tmp_path: Path,
) -> None:
    root = _synthetic_root(tmp_path)
    plan = persist.build_plan(current_bundle, root)
    persist.persist_bundle(plan, current_bundle)
    output = root / plan.output_name
    receipt_path = output / plan.receipt_name
    receipt_path.unlink()
    outside = tmp_path / "outside-receipt"
    outside.write_bytes(b"outside-receipt-sentinel")
    outside.chmod(0o640)
    receipt_path.symlink_to(outside)
    outside_before = (
        outside.read_bytes(),
        outside.lstat().st_ino,
        outside.lstat().st_nlink,
        stat.S_IMODE(outside.lstat().st_mode),
    )
    with pytest.raises(persist.I167PersistenceError, match="file metadata"):
        persist.readback(plan, current_bundle)
    assert receipt_path.is_symlink()
    assert receipt_path.readlink() == outside
    assert (
        outside.read_bytes(),
        outside.lstat().st_ino,
        outside.lstat().st_nlink,
        stat.S_IMODE(outside.lstat().st_mode),
    ) == outside_before


def test_readback_rejects_and_preserves_extra_inventory_entry(
    current_bundle: replay.OffboardReplayBundle,
    tmp_path: Path,
) -> None:
    root = _synthetic_root(tmp_path)
    plan = persist.build_plan(current_bundle, root)
    persist.persist_bundle(plan, current_bundle)
    output = root / plan.output_name
    extra = output / "extra"
    extra.write_bytes(b"extra-sentinel")
    extra.chmod(0o640)
    before = (
        extra.read_bytes(),
        extra.lstat().st_ino,
        extra.lstat().st_nlink,
        stat.S_IMODE(extra.lstat().st_mode),
    )
    with pytest.raises(persist.I167PersistenceError, match="inventory"):
        persist.readback(plan, current_bundle)
    assert (
        extra.read_bytes(),
        extra.lstat().st_ino,
        extra.lstat().st_nlink,
        stat.S_IMODE(extra.lstat().st_mode),
    ) == before


@pytest.mark.parametrize("effect", ("before", "after"))
def test_bundle_file_close_fault_is_probed_and_recovers(
    current_bundle: replay.OffboardReplayBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    effect: str,
) -> None:
    root = _synthetic_root(tmp_path)
    plan = persist.build_plan(current_bundle, root)
    original_close = os.close
    close_calls = 0
    injected = False
    awaiting_retry = False

    def close(descriptor: int) -> None:
        nonlocal close_calls, injected, awaiting_retry
        try:
            path = os.readlink(f"/proc/self/fd/{descriptor}")
        except OSError:
            path = ""
        if path.endswith(f"/{plan.bundle_name}"):
            if not injected:
                injected = True
                close_calls += 1
                if effect == "after":
                    original_close(descriptor)
                else:
                    awaiting_retry = True
                raise OSError(errno.EIO, "attacker close detail")
            if awaiting_retry:
                awaiting_retry = False
                close_calls += 1
        original_close(descriptor)

    monkeypatch.setattr(os, "close", close)
    receipt = persist.persist_bundle(plan, current_bundle)
    assert persist.validate_receipt(receipt, plan, current_bundle)
    assert close_calls == (2 if effect == "before" else 1)
    assert persist.readback(plan, current_bundle) == receipt


@pytest.mark.parametrize("resource", ("root", "output", "file"))
def test_post_open_fstat_failure_closes_new_descriptor(
    current_bundle: replay.OffboardReplayBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    resource: str,
) -> None:
    root = _synthetic_root(tmp_path)
    plan = persist.build_plan(current_bundle, root)
    root_fd = -1
    directory_fd = -1
    captured = -1
    original_fstat = os.fstat
    armed = True

    if resource in {"output", "file"}:
        (root / plan.output_name).mkdir(mode=0o700)
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    if resource == "file":
        directory_fd = os.open(
            root / plan.output_name,
            os.O_RDONLY | os.O_DIRECTORY,
        )

    def fstat(descriptor: int) -> os.stat_result:
        nonlocal armed, captured
        observed = original_fstat(descriptor)
        target = (
            resource == "root"
            or (resource == "output" and descriptor != root_fd)
            or (resource == "file" and descriptor != directory_fd)
        )
        if armed and target:
            armed = False
            captured = descriptor
            raise RuntimeError("attacker fstat detail")
        return observed

    monkeypatch.setattr(os, "fstat", fstat)
    with pytest.raises(RuntimeError, match="attacker fstat detail"):
        if resource == "root":
            persist._open_root(plan)
        elif resource == "output":
            persist._open_output(root_fd, plan)
        else:
            persist._create_file(
                directory_fd,
                "probe",
                b"probe",
                0o600,
                [],
                persist._no_fault,
                "probe",
            )
    assert captured >= 0
    with pytest.raises(OSError) as closed:
        original_fstat(captured)
    assert closed.value.errno == errno.EBADF
    if directory_fd >= 0:
        original_close = os.close
        original_close(directory_fd)
    if root_fd >= 0:
        os.close(root_fd)


@pytest.mark.parametrize("effect", ("before", "after"))
def test_mkdir_fault_reports_exact_rollback_outcome(
    current_bundle: replay.OffboardReplayBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    effect: str,
) -> None:
    root = _synthetic_root(tmp_path)
    plan = persist.build_plan(current_bundle, root)
    original_mkdir = os.mkdir
    injected = False

    def mkdir(
        path: object,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal injected
        if path == plan.output_name and not injected:
            injected = True
            if effect == "after":
                original_mkdir(path, mode, dir_fd=dir_fd)
            raise OSError(errno.EIO, "attacker mkdir detail")
        original_mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "mkdir", mkdir)
    with pytest.raises(
        persist.I167PersistenceError,
        match="transaction",
    ) as captured:
        persist.persist_bundle(plan, current_bundle)
    output = root / plan.output_name
    assert captured.value.rollback_complete is (effect == "before")
    assert output.exists() is (effect == "after")
    assert tuple(output.iterdir()) == () if output.exists() else True
    if output.exists():
        output.rmdir()


def test_output_fstat_failure_uses_prearmed_identity_for_rollback(
    current_bundle: replay.OffboardReplayBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _synthetic_root(tmp_path)
    plan = persist.build_plan(current_bundle, root)
    original_fstat = os.fstat
    original_source_verify = persist._verify_source_files
    injected = False
    armed = False

    def verify_sources() -> tuple[replay.authority.RuntimeNode, ...]:
        nonlocal armed
        result = original_source_verify()
        armed = True
        return result

    def fstat(descriptor: int) -> os.stat_result:
        nonlocal injected
        observed = original_fstat(descriptor)
        if (
            armed
            and not injected
            and stat.S_ISDIR(observed.st_mode)
            and observed.st_ino != root.lstat().st_ino
        ):
            injected = True
            raise RuntimeError("attacker output fstat detail")
        return observed

    monkeypatch.setattr(persist, "_verify_source_files", verify_sources)
    monkeypatch.setattr(os, "fstat", fstat)
    with pytest.raises(
        persist.I167PersistenceError,
        match="transaction",
    ) as captured:
        persist.persist_bundle(plan, current_bundle)
    assert captured.value.rollback_complete is True
    assert not (root / plan.output_name).exists()
    assert tuple(root.iterdir()) == ()


def test_persistent_file_close_is_reported_and_exact_output_rolls_back(
    current_bundle: replay.OffboardReplayBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _synthetic_root(tmp_path)
    plan = persist.build_plan(current_bundle, root)
    original_close = os.close
    captured_fd = -1
    close_calls = 0

    def close(descriptor: int) -> None:
        nonlocal captured_fd, close_calls
        try:
            path = os.readlink(f"/proc/self/fd/{descriptor}")
        except OSError:
            path = ""
        if path.endswith(f"/{plan.bundle_name}"):
            captured_fd = descriptor
            close_calls += 1
            raise OSError(errno.EIO, "attacker persistent close detail")
        original_close(descriptor)

    monkeypatch.setattr(os, "close", close)
    with pytest.raises(
        persist.I167PersistenceError,
        match="file close",
    ) as captured:
        persist.persist_bundle(plan, current_bundle)
    assert close_calls == 2
    assert captured.value.rollback_complete is True
    assert captured.value.unreleased_resources == 1
    assert captured_fd >= 0
    opened = os.fstat(captured_fd)
    assert stat.S_ISREG(opened.st_mode)
    assert not (root / plan.output_name).exists()
    original_close(captured_fd)
    with pytest.raises(OSError) as closed:
        os.fstat(captured_fd)
    assert closed.value.errno == errno.EBADF


@pytest.mark.parametrize("operation", ("unlink", "fsync", "rmdir"))
def test_rollback_mutation_failure_is_honest_and_cleanup_continues(
    current_bundle: replay.OffboardReplayBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    root = _synthetic_root(tmp_path)
    plan = persist.build_plan(current_bundle, root)
    rollback_active = False
    injected = False
    original_unlink = os.unlink
    original_fsync = os.fsync
    original_rmdir = os.rmdir

    def hook(stage: str) -> None:
        nonlocal rollback_active
        if stage == "transaction:before_readback":
            rollback_active = True
            raise RuntimeError("forward failure")

    def unlink(
        path: object,
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal injected
        original_unlink(path, dir_fd=dir_fd)
        if rollback_active and operation == "unlink" and not injected:
            injected = True
            raise OSError(errno.EIO, "rollback unlink detail")

    def fsync(descriptor: int) -> None:
        nonlocal injected
        original_fsync(descriptor)
        if rollback_active and operation == "fsync" and not injected:
            injected = True
            raise OSError(errno.EIO, "rollback fsync detail")

    def rmdir(
        path: object,
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal injected
        original_rmdir(path, dir_fd=dir_fd)
        if rollback_active and operation == "rmdir" and not injected:
            injected = True
            raise OSError(errno.EIO, "rollback rmdir detail")

    monkeypatch.setattr(os, "unlink", unlink)
    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "rmdir", rmdir)
    with pytest.raises(
        persist.I167PersistenceError,
        match="transaction",
    ) as captured:
        persist.persist_bundle(plan, current_bundle, hook)
    assert injected is True
    assert captured.value.rollback_complete is False
    assert not (root / plan.output_name).exists()
    assert tuple(root.iterdir()) == ()


@pytest.mark.parametrize("resource", ("root", "output"))
def test_readback_directory_close_after_effect_is_proven_closed(
    current_bundle: replay.OffboardReplayBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    resource: str,
) -> None:
    root = _synthetic_root(tmp_path)
    plan = persist.build_plan(current_bundle, root)
    receipt = persist.persist_bundle(plan, current_bundle)
    original_close = os.close
    injected = False
    close_calls = 0

    def close(descriptor: int) -> None:
        nonlocal injected, close_calls
        try:
            path = os.readlink(f"/proc/self/fd/{descriptor}")
        except OSError:
            path = ""
        matches = (
            path == str(root)
            if resource == "root"
            else path.endswith(f"/{plan.output_name}")
        )
        if matches and not injected:
            injected = True
            close_calls += 1
            original_close(descriptor)
            raise OSError(errno.EIO, "attacker close detail")
        original_close(descriptor)

    monkeypatch.setattr(os, "close", close)
    assert persist.readback(plan, current_bundle) == receipt
    assert close_calls == 1


@pytest.mark.parametrize("resource", ("root", "output"))
def test_readback_persistent_close_reports_unreleased_descriptor(
    current_bundle: replay.OffboardReplayBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    resource: str,
) -> None:
    root = _synthetic_root(tmp_path)
    plan = persist.build_plan(current_bundle, root)
    persist.persist_bundle(plan, current_bundle)
    original_close = os.close
    captured_fd = -1
    close_calls = 0

    def close(descriptor: int) -> None:
        nonlocal captured_fd, close_calls
        try:
            path = os.readlink(f"/proc/self/fd/{descriptor}")
        except OSError:
            path = ""
        matches = (
            path == str(root)
            if resource == "root"
            else path.endswith(f"/{plan.output_name}")
        )
        if matches:
            captured_fd = descriptor
            close_calls += 1
            raise OSError(errno.EIO, "attacker persistent close detail")
        original_close(descriptor)

    monkeypatch.setattr(os, "close", close)
    with pytest.raises(
        persist.I167PersistenceError,
        match="readback close",
    ) as captured:
        persist.readback(plan, current_bundle)
    assert close_calls == 2
    assert captured.value.unreleased_resources == 1
    assert captured_fd >= 0
    opened = os.fstat(captured_fd)
    assert stat.S_ISDIR(opened.st_mode)
    original_close(captured_fd)
    with pytest.raises(OSError) as closed:
        os.fstat(captured_fd)
    assert closed.value.errno == errno.EBADF


def test_readback_refuses_output_name_replacement_after_file_reads(
    current_bundle: replay.OffboardReplayBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _synthetic_root(tmp_path)
    plan = persist.build_plan(current_bundle, root)
    persist.persist_bundle(plan, current_bundle)
    output = root / plan.output_name
    backup = root / "owned-backup"
    outside = tmp_path / "outside-directory"
    outside.mkdir(mode=0o700)
    marker = outside / "marker"
    marker.write_bytes(b"outside-sentinel")
    marker.chmod(0o640)
    original_read = persist._read_file
    reads = 0

    def read_file(*args: object, **kwargs: object) -> bytes:
        nonlocal reads
        raw = original_read(*args, **kwargs)
        reads += 1
        if reads == 2:
            output.rename(backup)
            output.symlink_to(outside, target_is_directory=True)
        return raw

    monkeypatch.setattr(persist, "_read_file", read_file)
    marker_before = (
        marker.read_bytes(),
        marker.lstat().st_ino,
        marker.lstat().st_nlink,
        stat.S_IMODE(marker.lstat().st_mode),
    )
    with pytest.raises(
        persist.I167PersistenceError,
        match="output replacement",
    ):
        persist.readback(plan, current_bundle)
    assert reads == 2
    assert output.is_symlink()
    assert output.readlink() == outside
    assert sorted(path.name for path in backup.iterdir()) == sorted(
        (plan.bundle_name, plan.receipt_name)
    )
    assert (
        marker.read_bytes(),
        marker.lstat().st_ino,
        marker.lstat().st_nlink,
        stat.S_IMODE(marker.lstat().st_mode),
    ) == marker_before


def test_source_drift_after_readback_rolls_back_persisted_output(
    current_bundle: replay.OffboardReplayBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _synthetic_root(tmp_path)
    plan = persist.build_plan(current_bundle, root)
    observed = persist._verify_source_files()
    calls = 0

    def verify_sources() -> tuple[replay.authority.RuntimeNode, ...]:
        nonlocal calls
        calls += 1
        if calls < 3:
            return observed
        changed = replace(observed[0], ctime_ns=observed[0].ctime_ns + 1)
        return (changed, *observed[1:])

    monkeypatch.setattr(persist, "_verify_source_files", verify_sources)
    with pytest.raises(
        persist.I167PersistenceError,
        match="source drift",
    ) as captured:
        persist.persist_bundle(plan, current_bundle)
    assert calls == 3
    assert captured.value.rollback_complete is True
    assert not (root / plan.output_name).exists()
    assert tuple(root.iterdir()) == ()
