"""Host-only synthetic tests for the I154 stdlib wheel installer."""

from __future__ import annotations

import base64
import csv
from dataclasses import asdict
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import zipfile

from packaging.tags import Tag
import pytest

from test import qualcomm_e2e_m11_i154_stdlib_wheel_installer as installer


def _target(tmp_path: Path) -> installer.TargetScheme:
    root = tmp_path / "target"
    return installer.TargetScheme(
        root,
        root / "bin/python",
        root / "lib/pure",
        root / "lib/plat",
        root / "bin",
        root,
        root / "include",
    )


def _materialized_target(tmp_path: Path) -> installer.TargetScheme:
    target = _target(tmp_path)
    target.environment.mkdir(mode=0o700)
    target.interpreter.parent.mkdir(mode=0o755)
    target.interpreter.write_bytes(b"synthetic interpreter\n")
    target.interpreter.chmod(0o755)
    return target


def _wheel(
    tmp_path: Path,
    *,
    corrupt_record: bool = False,
    data_member: bool = False,
    data_script: bytes | None = None,
    data_script_name: str | None = None,
    console_script: bool = False,
    file_directory_collision: str | None = None,
    filename_tag: str = "py3-none-any",
    declared_tag: str = "py3-none-any",
    extra_members: dict[str, bytes] | None = None,
    project: str = "demo",
    purelib: bool = True,
    shared_payload: bool = False,
) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / f"{project}-1.0-{filename_tag}.whl"
    dist_info = f"{project}-1.0.dist-info"
    members = {
        f"{project}/__init__.py": b"VALUE = 1\n",
        f"{dist_info}/METADATA": (
            f"Name: {project}\nVersion: 1.0\n".encode("utf-8")
        ),
        f"{dist_info}/WHEEL": (
            "Wheel-Version: 1.0\n"
            f"Root-Is-Purelib: {str(purelib).lower()}\n"
            f"Tag: {declared_tag}\n"
        ).encode(
            "utf-8"
        ),
    }
    if data_member:
        members[f"{project}-1.0.data/data/share/man/man1/{project}.1"] = (
            b"manual\n"
        )
    if data_script is not None:
        script_name = data_script_name or f"{project}-tool"
        members[f"{project}-1.0.data/scripts/{script_name}"] = data_script
    if console_script:
        members[f"{dist_info}/entry_points.txt"] = (
            f"[console_scripts]\n{project}-cli = {project}:main\n"
            "[synthetic.metadata]\nkept = demo:VALUE\n"
        ).encode("utf-8")
    collision_members = {
        "collision": b"file\n",
        "collision/child.py": b"child\n",
    }
    if file_directory_collision == "child_first":
        collision_members = dict(reversed(tuple(collision_members.items())))
    if file_directory_collision is not None:
        members.update(collision_members)
    if shared_payload:
        members["shared.py"] = project.encode("utf-8")
    if extra_members is not None:
        if set(extra_members) & set(members):
            raise AssertionError("extra wheel member collision")
        members.update(extra_members)
    rows = []
    for name, raw in members.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=")
        rows.append((name, f"sha256={digest.decode()}", str(len(raw))))
    rows.append((f"{dist_info}/RECORD", "", ""))
    output = io.StringIO()
    csv.writer(output, lineterminator="\n").writerows(rows)
    record = output.getvalue().encode()
    if corrupt_record:
        record = record.replace(b"sha256=", b"sha512=", 1)
    members[f"{dist_info}/RECORD"] = record
    with zipfile.ZipFile(path, "w") as archive:
        for name, raw in members.items():
            info = zipfile.ZipInfo(name)
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, raw)
    return path


def _expected(
    path: Path,
    logical_filename: str | None = None,
) -> installer.ExpectedWheel:
    raw = path.read_bytes()
    return installer.ExpectedWheel(
        path.resolve(),
        logical_filename or path.name,
        len(raw),
        hashlib.sha256(raw).hexdigest(),
    )


def test_preflight_is_mutation_free_and_maps_purelib(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path)
    target = _target(tmp_path)
    plan = installer.preflight_wheel(
        _expected(wheel),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    assert plan.project == "demo"
    assert plan.root_scheme == "purelib"
    assert plan.record_path == "demo-1.0.dist-info/RECORD"
    assert plan.record_destination == (
        target.purelib / "demo-1.0.dist-info/RECORD"
    )
    assert {item.destination for item in plan.files} == {
        target.purelib / "demo/__init__.py",
        target.purelib / "demo-1.0.dist-info/METADATA",
        target.purelib / "demo-1.0.dist-info/WHEEL",
    }
    assert not target.environment.exists()


def test_result_schema_uses_canonical_relative_inventory(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path / "wheel", console_script=True)
    target = _target(tmp_path)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    payload = installer._relative_inventory_payload(plan)
    assert tuple(payload) == tuple(sorted(payload))
    assert len(payload) == plan.destination_count
    assert all(not name.startswith("/") for name in payload)
    assert all(".." not in name.split("/") for name in payload)
    assert set(installer.InstallResult.__slots__) == {
        "contract_id",
        "plan_sha256",
        "environment_device",
        "environment_inode",
        "environment_uid",
        "wheel_count",
        "console_count",
        "record_count",
        "installed_file_count",
        "installed_bytes",
        "relative_inventory_sha256",
        "installed_record_map_sha256",
        "managed_projection_sha256",
        "managed_tree_sha256",
        "managed_entry_count",
        "managed_file_bytes",
        "preexisting_pyc_count",
        "generated_pyc_count",
        "direct_url_created",
        "rollback_performed",
        "static_verified",
        "durability_complete",
    }
    assert len(installer._relative_inventory_sha256(plan)) == 64
    assert not target.environment.exists()


@pytest.mark.parametrize("aliased", (False, True))
def test_managed_site_projection_is_pure_canonical_and_exact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    aliased: bool,
) -> None:
    pure = _wheel(tmp_path / "pure", project="demo")
    plat = _wheel(
        tmp_path / "plat",
        project="native",
        purelib=False,
    )
    root = tmp_path / "target"
    pure_root = root / ("lib/site" if aliased else "lib/pure")
    plat_root = root / ("lib/site" if aliased else "lib/plat")
    target = installer.TargetScheme(
        root,
        root / "bin/python",
        pure_root,
        plat_root,
        root / "bin",
        root,
        root / "include",
    )
    plan = installer.preflight_install(
        (_expected(pure), _expected(plat)),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )

    def forbidden_fs(*_args, **_kwargs):
        raise AssertionError("managed projection attempted filesystem I/O")

    for name in ("stat", "lstat", "open", "mkdir", "scandir"):
        monkeypatch.setattr(installer.os, name, forbidden_fs)
    projection = installer.project_managed_site_roots(plan)
    assert projection == installer.project_managed_site_roots(plan)
    expected_roots = (("lib", "site"),) if aliased else (
        ("lib", "plat"),
        ("lib", "pure"),
    )
    assert tuple(item.environment_relative for item in projection.roots) == (
        expected_roots
    )
    if aliased:
        assert projection.roots[0].schemes == ("platlib", "purelib")
        expected_projects = ("demo", "native")
    else:
        assert tuple(item.schemes for item in projection.roots) == (
            ("platlib",),
            ("purelib",),
        )
        expected_projects = ("native", "demo")
    for root_projection, project in zip(
        projection.roots,
        expected_projects,
        strict=True,
    ):
        projects = expected_projects if aliased else (project,)
        expected_directories = tuple(
            sorted(
                (value,)
                for value in (
                    *(f"{item}-1.0.dist-info" for item in projects),
                    *projects,
                )
            )
        )
        assert root_projection.directories == expected_directories
        expected_paths = tuple(
            sorted(
                path
                for item in projects
                for path in (
                    (f"{item}-1.0.dist-info", "INSTALLER"),
                    (f"{item}-1.0.dist-info", "METADATA"),
                    (f"{item}-1.0.dist-info", "RECORD"),
                    (f"{item}-1.0.dist-info", "WHEEL"),
                    (item, "__init__.py"),
                )
            )
        )
        assert tuple(leaf.path for leaf in root_projection.leaves) == (
            expected_paths
        )
        assert {leaf.kind for leaf in root_projection.leaves} == {
            "archive",
            "installer",
            "record",
        }
        assert all(leaf.mode == 0o644 for leaf in root_projection.leaves)
        if aliased:
            break
    payload = installer._managed_projection_payload(
        projection.roots,
        projection.canonical_path_bytes,
    )
    expected_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert projection.projection_sha256 == expected_hash
    assert 0 < projection.canonical_path_bytes < (
        installer.MAX_MANAGED_PROJECTION_PATH_BYTES
    )


def test_managed_site_scanner_success_alias_and_absent_empty_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for aliased in (False, True):
        case = tmp_path / ("alias" if aliased else "distinct")
        wheel = _wheel(case / "wheel")
        target = _materialized_target(case)
        if aliased:
            site = target.environment / "lib/site"
            target = installer.TargetScheme(
                target.environment,
                target.interpreter,
                site,
                site,
                target.scripts,
                target.data,
                target.headers,
            )
        plan = installer.preflight_install(
            (_expected(wheel),),
            target,
            frozenset({Tag("py3", "none", "any")}),
        )
        result = installer.apply_install_plan(plan)
        assert result.static_verified is True
        assert result.durability_complete is True
        projection = installer.project_managed_site_roots(plan)
        environment_fd = installer._open_environment_fd(target)
        original_open = installer.os.open
        original_fstat = installer.os.fstat
        captured = set()

        def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
            descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
            captured.add(descriptor)
            return descriptor

        with monkeypatch.context() as patcher:
            patcher.setattr(installer.os, "open", tracked_open)
            try:
                evidence = installer.scan_managed_site_roots(
                    plan,
                    environment_fd,
                )
            finally:
                installer.os.close(environment_fd)
        assert evidence.projection_sha256 == projection.projection_sha256
        assert len(evidence.evidence_sha256) == 64
        assert str(target.environment) not in repr(evidence)
        if aliased:
            assert len(evidence.roots) == 1
            present = evidence.roots[0]
            assert present.aliases == (("lib", "site"),)
            assert present.schemes == ("platlib", "purelib")
        else:
            assert len(evidence.roots) == 2
            absent, present = evidence.roots
            assert absent.aliases == (("lib", "plat"),)
            assert absent.present is False
            assert absent.root_state is None
            assert absent.directories == absent.leaves == ()
            assert present.aliases == (("lib", "pure"),)
        assert present.present is True
        root_relative = present.aliases[0]
        assert tuple(item.path for item in present.directories) == (
            (*root_relative, "demo"),
            (*root_relative, "demo-1.0.dist-info"),
        )
        assert tuple(item.path for item in present.leaves) == tuple(
            sorted(
                (
                    (*root_relative, "demo-1.0.dist-info", "INSTALLER"),
                    (*root_relative, "demo-1.0.dist-info", "METADATA"),
                    (*root_relative, "demo-1.0.dist-info", "RECORD"),
                    (*root_relative, "demo-1.0.dist-info", "WHEEL"),
                    (*root_relative, "demo", "__init__.py"),
                )
            )
        )
        assert evidence.entry_count == 7
        assert evidence.file_bytes == sum(
            item.size for item in projection.roots[-1].leaves
        )
        for descriptor in captured:
            with pytest.raises(OSError) as closed:
                original_fstat(descriptor)
            assert closed.value.errno == errno.EBADF
        with pytest.raises(OSError) as closed:
            original_fstat(environment_fd)
        assert closed.value.errno == errno.EBADF


@pytest.mark.parametrize("seam", ("next_fstat", "parent_close"))
def test_managed_root_open_failure_closes_all_owned_descriptors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seam: str,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    site = target.environment / "lib/site"
    target = installer.TargetScheme(
        target.environment,
        target.interpreter,
        site,
        site,
        target.scripts,
        target.data,
        target.headers,
    )
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    installer.apply_install_plan(plan)
    installed = {
        target.environment.joinpath(*item.relative): (
            target.environment.joinpath(*item.relative).read_bytes(),
            target.environment.joinpath(*item.relative).stat(),
        )
        for item in installer._relative_inventory_entries(plan)
    }
    site_stat = site.stat()
    site_identity = site_stat.st_dev, site_stat.st_ino
    environment_fd = installer._open_environment_fd(target)
    original_open = installer.os.open
    original_close = installer.os.close
    original_fstat = installer.os.fstat
    original_write = installer.os.write
    original_unlink = installer.os.unlink
    original_rmdir = installer.os.rmdir
    original_mkdir = installer.os.mkdir
    captured = set()
    target_next = set()
    parent_descriptor = -1
    fired = False
    mutations = 0
    injected = RuntimeError(f"injected managed root {seam}")

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal parent_descriptor
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        captured.add(descriptor)
        observed = original_fstat(descriptor)
        if (observed.st_dev, observed.st_ino) == site_identity:
            target_next.add(descriptor)
        if path == "." and dir_fd == environment_fd:
            parent_descriptor = descriptor
        return descriptor

    def failing_fstat(descriptor):
        nonlocal fired
        if seam == "next_fstat" and descriptor in target_next and not fired:
            fired = True
            raise injected
        return original_fstat(descriptor)

    def failing_close(descriptor):
        nonlocal fired
        if (
            seam == "parent_close"
            and descriptor == parent_descriptor
            and not fired
        ):
            fired = True
            original_close(descriptor)
            raise injected
        return original_close(descriptor)

    def tracked_write(descriptor, payload):
        nonlocal mutations
        mutations += 1
        return original_write(descriptor, payload)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal mutations
        mutations += 1
        return original_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal mutations
        mutations += 1
        return original_rmdir(path, dir_fd=dir_fd)

    def tracked_mkdir(path, mode=0o777, *, dir_fd=None):
        nonlocal mutations
        mutations += 1
        return original_mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "close", failing_close)
    monkeypatch.setattr(installer.os, "fstat", failing_fstat)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    monkeypatch.setattr(installer.os, "unlink", tracked_unlink)
    monkeypatch.setattr(installer.os, "rmdir", tracked_rmdir)
    monkeypatch.setattr(installer.os, "mkdir", tracked_mkdir)
    try:
        with pytest.raises(RuntimeError) as error:
            installer.scan_managed_site_roots(plan, environment_fd)
        assert error.value is injected
    finally:
        installer.os.close(environment_fd)
    monkeypatch.undo()
    assert fired and mutations == 0
    assert captured
    for descriptor in captured:
        with pytest.raises(OSError) as closed:
            original_fstat(descriptor)
        assert closed.value.errno == errno.EBADF
    with pytest.raises(OSError) as closed:
        original_fstat(environment_fd)
    assert closed.value.errno == errno.EBADF
    for path, (payload, before) in installed.items():
        after = path.stat()
        assert path.read_bytes() == payload
        assert (after.st_dev, after.st_ino, after.st_nlink, after.st_mode) == (
            before.st_dev,
            before.st_ino,
            before.st_nlink,
            before.st_mode,
        )


def test_managed_root_persistent_parent_close_reports_unreleased(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    site = target.environment / "lib/site"
    target = installer.TargetScheme(
        target.environment,
        target.interpreter,
        site,
        site,
        target.scripts,
        target.data,
        target.headers,
    )
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    installer.apply_install_plan(plan)
    installed = {
        target.environment.joinpath(*item.relative): (
            target.environment.joinpath(*item.relative).read_bytes(),
            target.environment.joinpath(*item.relative).stat(),
        )
        for item in installer._relative_inventory_entries(plan)
    }
    environment_fd = installer._open_environment_fd(target)
    original_open = installer.os.open
    original_close = installer.os.close
    original_fstat = installer.os.fstat
    original_write = installer.os.write
    original_unlink = installer.os.unlink
    original_rmdir = installer.os.rmdir
    original_mkdir = installer.os.mkdir
    captured = set()
    parent_descriptor = -1
    parent_identity = None
    close_attempts = 0
    mutations = 0
    initial_error = RuntimeError("persistent parent initial")
    retry_error = RuntimeError("persistent parent retry")

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal parent_descriptor, parent_identity
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        captured.add(descriptor)
        if path == "." and dir_fd == environment_fd:
            parent_descriptor = descriptor
            observed = original_fstat(descriptor)
            parent_identity = observed.st_dev, observed.st_ino
        return descriptor

    def persistent_close(descriptor):
        nonlocal close_attempts
        if descriptor == parent_descriptor and close_attempts < 2:
            close_attempts += 1
            raise initial_error if close_attempts == 1 else retry_error
        return original_close(descriptor)

    def tracked_write(descriptor, payload):
        nonlocal mutations
        mutations += 1
        return original_write(descriptor, payload)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal mutations
        mutations += 1
        return original_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal mutations
        mutations += 1
        return original_rmdir(path, dir_fd=dir_fd)

    def tracked_mkdir(path, mode=0o777, *, dir_fd=None):
        nonlocal mutations
        mutations += 1
        return original_mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "close", persistent_close)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    monkeypatch.setattr(installer.os, "unlink", tracked_unlink)
    monkeypatch.setattr(installer.os, "rmdir", tracked_rmdir)
    monkeypatch.setattr(installer.os, "mkdir", tracked_mkdir)
    try:
        with pytest.raises(installer.I154WheelInstallError) as error:
            installer.scan_managed_site_roots(plan, environment_fd)
    finally:
        installer.os.close(environment_fd)
    assert error.value.__cause__ is initial_error
    assert str(error.value) == (
        "i154 managed root close failed count=3: "
        "parent:initial:RuntimeError:persistent parent initial | "
        "parent:retry:RuntimeError:persistent parent retry | "
        "parent:unreleased"
    )
    assert close_attempts == 2 and mutations == 0
    assert parent_descriptor in captured and parent_identity is not None
    try:
        retained_stat = original_fstat(parent_descriptor)
        assert (retained_stat.st_dev, retained_stat.st_ino) == parent_identity
        for descriptor in captured - {parent_descriptor}:
            with pytest.raises(OSError) as closed:
                original_fstat(descriptor)
            assert closed.value.errno == errno.EBADF
        with pytest.raises(OSError) as closed:
            original_fstat(environment_fd)
        assert closed.value.errno == errno.EBADF
    finally:
        original_close(parent_descriptor)
    with pytest.raises(OSError) as closed:
        original_fstat(parent_descriptor)
    assert closed.value.errno == errno.EBADF
    for path, (payload, before) in installed.items():
        after = path.stat()
        assert path.read_bytes() == payload
        assert (after.st_dev, after.st_ino, after.st_nlink, after.st_mode) == (
            before.st_dev,
            before.st_ino,
            before.st_nlink,
            before.st_mode,
        )


def test_managed_site_scanner_refuses_rogue_regular_without_opening_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    result = installer.apply_install_plan(plan)
    assert result.static_verified is True
    assert result.durability_complete is True
    installed = {
        target.environment.joinpath(*item.relative): (
            target.environment.joinpath(*item.relative).read_bytes(),
            target.environment.joinpath(*item.relative).stat(),
        )
        for item in installer._relative_inventory_entries(plan)
    }
    rogue = target.purelib / "00_rogue_shadow.py"
    rogue.write_bytes(b"ROGUE = True\n")
    rogue.chmod(0o640)
    rogue_stat = rogue.stat()
    rogue_identity = rogue_stat.st_dev, rogue_stat.st_ino
    environment_fd = installer._open_environment_fd(target)
    original_open = installer.os.open
    original_read = installer.os.read
    original_write = installer.os.write
    original_unlink = installer.os.unlink
    original_rmdir = installer.os.rmdir
    original_mkdir = installer.os.mkdir
    original_fstat = installer.os.fstat
    captured = set()
    rogue_opens = 0
    rogue_reads = 0
    mutations = 0

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal rogue_opens
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        captured.add(descriptor)
        observed = original_fstat(descriptor)
        if (observed.st_dev, observed.st_ino) == rogue_identity:
            rogue_opens += 1
        return descriptor

    def tracked_read(descriptor, size):
        nonlocal rogue_reads
        observed = original_fstat(descriptor)
        if (observed.st_dev, observed.st_ino) == rogue_identity:
            rogue_reads += 1
        return original_read(descriptor, size)

    def tracked_write(descriptor, payload):
        nonlocal mutations
        mutations += 1
        return original_write(descriptor, payload)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal mutations
        mutations += 1
        return original_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal mutations
        mutations += 1
        return original_rmdir(path, dir_fd=dir_fd)

    def tracked_mkdir(path, mode=0o777, *, dir_fd=None):
        nonlocal mutations
        mutations += 1
        return original_mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    monkeypatch.setattr(installer.os, "unlink", tracked_unlink)
    monkeypatch.setattr(installer.os, "rmdir", tracked_rmdir)
    monkeypatch.setattr(installer.os, "mkdir", tracked_mkdir)
    try:
        with pytest.raises(
            installer.I154WheelInstallError,
            match="managed scan unexpected entry",
        ):
            installer.scan_managed_site_roots(plan, environment_fd)
    finally:
        installer.os.close(environment_fd)
    monkeypatch.undo()
    assert rogue_opens == rogue_reads == mutations == 0
    for descriptor in captured:
        with pytest.raises(OSError) as closed:
            original_fstat(descriptor)
        assert closed.value.errno == errno.EBADF
    with pytest.raises(OSError) as closed:
        original_fstat(environment_fd)
    assert closed.value.errno == errno.EBADF
    after_rogue = rogue.stat()
    assert rogue.read_bytes() == b"ROGUE = True\n"
    assert (
        after_rogue.st_dev,
        after_rogue.st_ino,
        after_rogue.st_nlink,
        stat.S_IMODE(after_rogue.st_mode),
    ) == (
        rogue_stat.st_dev,
        rogue_stat.st_ino,
        rogue_stat.st_nlink,
        stat.S_IMODE(rogue_stat.st_mode),
    )
    for path, (payload, before) in installed.items():
        after = path.stat()
        assert path.read_bytes() == payload
        assert (after.st_dev, after.st_ino, after.st_nlink, after.st_mode) == (
            before.st_dev,
            before.st_ino,
            before.st_nlink,
            before.st_mode,
        )


def test_installed_verifier_refuses_late_managed_rogue_regular(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    result = installer.apply_install_plan(plan)
    assert result.static_verified is True
    assert result.durability_complete is True
    installed = {
        target.environment.joinpath(*item.relative): (
            target.environment.joinpath(*item.relative).read_bytes(),
            target.environment.joinpath(*item.relative).stat(),
        )
        for item in installer._relative_inventory_entries(plan)
    }
    environment_fd = installer._open_environment_fd(target)
    original_scan = installer.scan_managed_site_roots
    original_open = installer.os.open
    original_read = installer.os.read
    original_write = installer.os.write
    original_unlink = installer.os.unlink
    original_rmdir = installer.os.rmdir
    original_mkdir = installer.os.mkdir
    original_fstat = installer.os.fstat
    scan_calls = 0
    injecting = False
    rogue = target.purelib / "00_late_rogue.py"
    rogue_stat = None
    rogue_identity = None
    rogue_opens = 0
    rogue_reads = 0
    mutations = 0
    captured = set()

    def inject_after_initial_scan(value_plan, descriptor):
        nonlocal scan_calls, injecting, rogue_stat, rogue_identity
        scan_calls += 1
        evidence = original_scan(value_plan, descriptor)
        if scan_calls == 1:
            injecting = True
            try:
                rogue.write_bytes(b"LATE_ROGUE = True\n")
                rogue.chmod(0o640)
                rogue_stat = rogue.stat()
                rogue_identity = rogue_stat.st_dev, rogue_stat.st_ino
            finally:
                injecting = False
        return evidence

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal rogue_opens
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        captured.add(descriptor)
        observed = original_fstat(descriptor)
        if (observed.st_dev, observed.st_ino) == rogue_identity:
            rogue_opens += 1
        return descriptor

    def tracked_read(descriptor, size):
        nonlocal rogue_reads
        observed = original_fstat(descriptor)
        if (observed.st_dev, observed.st_ino) == rogue_identity:
            rogue_reads += 1
        return original_read(descriptor, size)

    def tracked_write(descriptor, payload):
        nonlocal mutations
        if not injecting:
            mutations += 1
        return original_write(descriptor, payload)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal mutations
        if not injecting:
            mutations += 1
        return original_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal mutations
        if not injecting:
            mutations += 1
        return original_rmdir(path, dir_fd=dir_fd)

    def tracked_mkdir(path, mode=0o777, *, dir_fd=None):
        nonlocal mutations
        if not injecting:
            mutations += 1
        return original_mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(
        installer,
        "scan_managed_site_roots",
        inject_after_initial_scan,
    )
    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    monkeypatch.setattr(installer.os, "unlink", tracked_unlink)
    monkeypatch.setattr(installer.os, "rmdir", tracked_rmdir)
    monkeypatch.setattr(installer.os, "mkdir", tracked_mkdir)
    try:
        with pytest.raises(
            installer.I154WheelInstallError,
            match="managed scan unexpected entry",
        ):
            installer.verify_installed_environment(plan, environment_fd)
    finally:
        installer.os.close(environment_fd)
    monkeypatch.undo()
    assert scan_calls == 2
    assert rogue_stat is not None and rogue_identity is not None
    assert rogue_opens == rogue_reads == mutations == 0
    for descriptor in captured:
        with pytest.raises(OSError) as closed:
            original_fstat(descriptor)
        assert closed.value.errno == errno.EBADF
    with pytest.raises(OSError) as closed:
        original_fstat(environment_fd)
    assert closed.value.errno == errno.EBADF
    after_rogue = rogue.stat()
    assert rogue.read_bytes() == b"LATE_ROGUE = True\n"
    assert (
        after_rogue.st_dev,
        after_rogue.st_ino,
        after_rogue.st_nlink,
        stat.S_IMODE(after_rogue.st_mode),
    ) == (
        rogue_stat.st_dev,
        rogue_stat.st_ino,
        rogue_stat.st_nlink,
        stat.S_IMODE(rogue_stat.st_mode),
    )
    for path, (payload, before) in installed.items():
        after = path.stat()
        assert path.read_bytes() == payload
        assert (after.st_dev, after.st_ino, after.st_nlink, after.st_mode) == (
            before.st_dev,
            before.st_ino,
            before.st_nlink,
            before.st_mode,
        )


def test_managed_site_scanner_refuses_rogue_symlink_without_target_io(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    result = installer.apply_install_plan(plan)
    assert result.static_verified is True
    assert result.durability_complete is True
    installed = {
        target.environment.joinpath(*item.relative): (
            target.environment.joinpath(*item.relative).read_bytes(),
            target.environment.joinpath(*item.relative).stat(),
        )
        for item in installer._relative_inventory_entries(plan)
    }
    outside = tmp_path / "outside-a9d"
    outside.mkdir()
    sentinel = outside / "sentinel"
    sentinel.write_bytes(b"outside a9d\n")
    sentinel.chmod(0o640)
    sentinel_stat = sentinel.stat()
    outside_list = tuple(sorted(path.name for path in outside.iterdir()))
    rogue = target.purelib / "00_rogue_shadow.py"
    rogue.symlink_to(sentinel)
    rogue_stat = rogue.lstat()
    rogue_target = os.readlink(rogue)
    protected = {
        (rogue_stat.st_dev, rogue_stat.st_ino),
        (sentinel_stat.st_dev, sentinel_stat.st_ino),
    }
    environment_fd = installer._open_environment_fd(target)
    original_open = installer.os.open
    original_read = installer.os.read
    original_write = installer.os.write
    original_unlink = installer.os.unlink
    original_rmdir = installer.os.rmdir
    original_mkdir = installer.os.mkdir
    original_fstat = installer.os.fstat
    captured = set()
    protected_opens = 0
    protected_reads = 0
    protected_writes = 0
    mutations = 0

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal protected_opens
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        captured.add(descriptor)
        observed = original_fstat(descriptor)
        if (observed.st_dev, observed.st_ino) in protected:
            protected_opens += 1
        return descriptor

    def tracked_read(descriptor, size):
        nonlocal protected_reads
        observed = original_fstat(descriptor)
        if (observed.st_dev, observed.st_ino) in protected:
            protected_reads += 1
        return original_read(descriptor, size)

    def tracked_write(descriptor, payload):
        nonlocal mutations, protected_writes
        mutations += 1
        observed = original_fstat(descriptor)
        if (observed.st_dev, observed.st_ino) in protected:
            protected_writes += 1
        return original_write(descriptor, payload)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal mutations
        mutations += 1
        return original_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal mutations
        mutations += 1
        return original_rmdir(path, dir_fd=dir_fd)

    def tracked_mkdir(path, mode=0o777, *, dir_fd=None):
        nonlocal mutations
        mutations += 1
        return original_mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    monkeypatch.setattr(installer.os, "unlink", tracked_unlink)
    monkeypatch.setattr(installer.os, "rmdir", tracked_rmdir)
    monkeypatch.setattr(installer.os, "mkdir", tracked_mkdir)
    try:
        with pytest.raises(
            installer.I154WheelInstallError,
            match="managed scan unexpected entry",
        ):
            installer.scan_managed_site_roots(plan, environment_fd)
    finally:
        installer.os.close(environment_fd)
    monkeypatch.undo()
    assert protected_opens == protected_reads == protected_writes == 0
    assert mutations == 0
    for descriptor in captured:
        with pytest.raises(OSError) as closed:
            original_fstat(descriptor)
        assert closed.value.errno == errno.EBADF
    with pytest.raises(OSError) as closed:
        original_fstat(environment_fd)
    assert closed.value.errno == errno.EBADF
    after_rogue = rogue.lstat()
    assert (
        after_rogue.st_dev,
        after_rogue.st_ino,
        after_rogue.st_nlink,
        stat.S_IMODE(after_rogue.st_mode),
        os.readlink(rogue),
    ) == (
        rogue_stat.st_dev,
        rogue_stat.st_ino,
        rogue_stat.st_nlink,
        stat.S_IMODE(rogue_stat.st_mode),
        rogue_target,
    )
    after_sentinel = sentinel.stat()
    assert sentinel.read_bytes() == b"outside a9d\n"
    assert (
        after_sentinel.st_dev,
        after_sentinel.st_ino,
        after_sentinel.st_nlink,
        stat.S_IMODE(after_sentinel.st_mode),
    ) == (
        sentinel_stat.st_dev,
        sentinel_stat.st_ino,
        sentinel_stat.st_nlink,
        stat.S_IMODE(sentinel_stat.st_mode),
    )
    assert tuple(sorted(path.name for path in outside.iterdir())) == outside_list
    for path, (payload, before) in installed.items():
        after = path.stat()
        assert path.read_bytes() == payload
        assert (after.st_dev, after.st_ino, after.st_nlink, after.st_mode) == (
            before.st_dev,
            before.st_ino,
            before.st_nlink,
            before.st_mode,
        )


@pytest.mark.parametrize("object_kind", ("directory", "fifo"))
def test_managed_site_scanner_refuses_extra_directory_or_fifo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    object_kind: str,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    result = installer.apply_install_plan(plan)
    assert result.static_verified is True
    assert result.durability_complete is True
    installed = {
        target.environment.joinpath(*item.relative): (
            target.environment.joinpath(*item.relative).read_bytes(),
            target.environment.joinpath(*item.relative).stat(),
        )
        for item in installer._relative_inventory_entries(plan)
    }
    if object_kind == "directory":
        rogue = target.purelib / "rogue_pkg"
        rogue.mkdir(mode=0o711)
        rogue.chmod(0o711)
        object_list = tuple(sorted(path.name for path in rogue.iterdir()))
    else:
        rogue = target.purelib / "rogue_pipe"
        os.mkfifo(rogue, 0o640)
        rogue.chmod(0o640)
        object_list = None
    rogue_stat = rogue.lstat()
    rogue_identity = rogue_stat.st_dev, rogue_stat.st_ino
    environment_fd = installer._open_environment_fd(target)
    original_open = installer.os.open
    original_read = installer.os.read
    original_write = installer.os.write
    original_unlink = installer.os.unlink
    original_rmdir = installer.os.rmdir
    original_mkdir = installer.os.mkdir
    original_fstat = installer.os.fstat
    captured = set()
    object_opens = 0
    object_reads = 0
    mutations = 0

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal object_opens
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        captured.add(descriptor)
        observed = original_fstat(descriptor)
        if (observed.st_dev, observed.st_ino) == rogue_identity:
            object_opens += 1
        return descriptor

    def tracked_read(descriptor, size):
        nonlocal object_reads
        observed = original_fstat(descriptor)
        if (observed.st_dev, observed.st_ino) == rogue_identity:
            object_reads += 1
        return original_read(descriptor, size)

    def tracked_write(descriptor, payload):
        nonlocal mutations
        mutations += 1
        return original_write(descriptor, payload)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal mutations
        mutations += 1
        return original_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal mutations
        mutations += 1
        return original_rmdir(path, dir_fd=dir_fd)

    def tracked_mkdir(path, mode=0o777, *, dir_fd=None):
        nonlocal mutations
        mutations += 1
        return original_mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    monkeypatch.setattr(installer.os, "unlink", tracked_unlink)
    monkeypatch.setattr(installer.os, "rmdir", tracked_rmdir)
    monkeypatch.setattr(installer.os, "mkdir", tracked_mkdir)
    try:
        try:
            with pytest.raises(
                installer.I154WheelInstallError,
                match="managed scan unexpected entry",
            ):
                installer.scan_managed_site_roots(plan, environment_fd)
        finally:
            installer.os.close(environment_fd)
        monkeypatch.undo()
        assert object_opens == object_reads == mutations == 0
        for descriptor in captured:
            with pytest.raises(OSError) as closed:
                original_fstat(descriptor)
            assert closed.value.errno == errno.EBADF
        with pytest.raises(OSError) as closed:
            original_fstat(environment_fd)
        assert closed.value.errno == errno.EBADF
        after_rogue = rogue.lstat()
        assert (
            after_rogue.st_dev,
            after_rogue.st_ino,
            after_rogue.st_nlink,
            stat.S_IMODE(after_rogue.st_mode),
            stat.S_IFMT(after_rogue.st_mode),
        ) == (
            rogue_stat.st_dev,
            rogue_stat.st_ino,
            rogue_stat.st_nlink,
            stat.S_IMODE(rogue_stat.st_mode),
            stat.S_IFMT(rogue_stat.st_mode),
        )
        if object_kind == "directory":
            assert tuple(sorted(path.name for path in rogue.iterdir())) == (
                object_list
            )
        for path, (payload, before) in installed.items():
            after = path.stat()
            assert path.read_bytes() == payload
            assert (after.st_dev, after.st_ino, after.st_nlink, after.st_mode) == (
                before.st_dev,
                before.st_ino,
                before.st_nlink,
                before.st_mode,
            )
    finally:
        monkeypatch.undo()
        if object_kind == "directory":
            if rogue.is_dir():
                rogue.rmdir()
        elif rogue.exists():
            rogue.unlink()


def test_preflight_refuses_record_corruption_without_writes(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path, corrupt_record=True)
    target = _target(tmp_path)
    with pytest.raises(installer.I154WheelInstallError, match="RECORD"):
        installer.preflight_wheel(
            _expected(wheel),
            target,
            frozenset({Tag("py3", "none", "any")}),
        )
    assert not target.environment.exists()


def test_preflight_refuses_target_tag_mismatch(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path)
    with pytest.raises(installer.I154WheelInstallError, match="target tags"):
        installer.preflight_wheel(
            _expected(wheel),
            _target(tmp_path),
            frozenset({Tag("cp311", "cp311", "linux_aarch64")}),
        )


def test_physical_cache_body_uses_explicit_logical_filename(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path)
    body = wheel.rename(tmp_path / "frozen-cache-entry.body")
    plan = installer.preflight_wheel(
        _expected(body, "demo-1.0-py3-none-any.whl"),
        _target(tmp_path),
        frozenset({Tag("py3", "none", "any")}),
    )
    assert plan.expected.physical_path.name == "frozen-cache-entry.body"
    assert plan.expected.logical_filename == "demo-1.0-py3-none-any.whl"


def test_compressed_tags_expand_exactly_and_mismatch_is_refused(
    tmp_path: Path,
) -> None:
    tags = frozenset(
        {
            Tag("py2", "none", "any"),
            Tag("py3", "none", "any"),
        }
    )
    wheel = _wheel(
        tmp_path,
        filename_tag="py2.py3-none-any",
        declared_tag="py2.py3-none-any",
    )
    assert installer.preflight_wheel(_expected(wheel), _target(tmp_path), tags)
    mismatch = _wheel(
        tmp_path,
        filename_tag="py2.py3-none-any",
        declared_tag="py3-none-any",
    )
    with pytest.raises(installer.I154WheelInstallError, match="WHEEL tags"):
        installer.preflight_wheel(_expected(mismatch), _target(tmp_path), tags)


def test_data_scheme_maps_to_prefix_without_duplicate_share(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path, data_member=True)
    target = _target(tmp_path)
    plan = installer.preflight_wheel(
        _expected(wheel),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    data = next(item for item in plan.files if ".data/data/" in item.archive_path)
    assert data.destination == target.environment / "share/man/man1/demo.1"


def test_multiwheel_preflight_maps_all_five_data_schemes(tmp_path: Path) -> None:
    alpha = _wheel(
        tmp_path / "alpha",
        project="alpha",
        extra_members={
            "alpha-1.0.data/purelib/alpha_extra/pure.py": b"PURE = 1\n",
            "alpha-1.0.data/scripts/alpha-tool": b"#!python\nprint('a')\n",
            "alpha-1.0.data/data/share/alpha.txt": b"alpha data\n",
        },
    )
    beta = _wheel(
        tmp_path / "beta",
        project="beta",
        purelib=False,
        extra_members={
            "beta-1.0.data/platlib/beta_extra/plat.py": b"PLAT = 1\n",
            "beta-1.0.data/headers/beta/header.h": b"#define BETA 1\n",
        },
    )
    target = _target(tmp_path)
    plan = installer.preflight_install(
        (_expected(alpha), _expected(beta)),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    mapped = {
        item.archive_path: item.destination
        for wheel in plan.wheels
        for item in wheel.files
        if ".data/" in item.archive_path
    }
    assert mapped == {
        "alpha-1.0.data/purelib/alpha_extra/pure.py": (
            target.purelib / "alpha_extra/pure.py"
        ),
        "alpha-1.0.data/scripts/alpha-tool": (
            target.scripts / "alpha-tool"
        ),
        "alpha-1.0.data/data/share/alpha.txt": (
            target.environment / "share/alpha.txt"
        ),
        "beta-1.0.data/platlib/beta_extra/plat.py": (
            target.platlib / "beta_extra/plat.py"
        ),
        "beta-1.0.data/headers/beta/header.h": (
            target.headers / "beta/header.h"
        ),
    }
    script = next(
        item
        for wheel in plan.wheels
        for item in wheel.files
        if item.archive_path.endswith("data/scripts/alpha-tool")
    )
    assert script.rewrite_python_shebang is True
    assert script.executable is True


def test_multiwheel_all_schemes_apply_and_static_evidence(tmp_path: Path) -> None:
    alpha_members = {
        "alpha-1.0.data/purelib/alpha_extra/pure.py": b"PURE = 1\n",
        "alpha-1.0.data/scripts/alpha-tool": b"#!python\nprint('a')\n",
        "alpha-1.0.data/data/share/alpha.txt": b"alpha data\n",
    }
    beta_members = {
        "beta-1.0.data/platlib/beta_extra/plat.py": b"PLAT = 1\n",
        "beta-1.0.data/headers/beta/header.h": b"#define BETA 1\n",
    }
    alpha = _wheel(
        tmp_path / "alpha",
        project="alpha",
        console_script=True,
        extra_members=alpha_members,
    )
    beta = _wheel(
        tmp_path / "beta",
        project="beta",
        purelib=False,
        console_script=True,
        extra_members=beta_members,
    )
    target = _materialized_target(tmp_path)
    plan = installer.preflight_install(
        (_expected(alpha), _expected(beta)),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    result = installer.apply_install_plan(plan)
    assert result.static_verified is True
    assert result.durability_complete is True
    assert result.wheel_count == result.record_count == 2
    assert result.console_count == 2
    assert result.direct_url_created is result.rollback_performed is False
    assert all(
        value != "0" * 64 and len(value) == 64
        for value in (
            result.relative_inventory_sha256,
            result.installed_record_map_sha256,
            result.managed_projection_sha256,
            result.managed_tree_sha256,
        )
    )
    expected_payloads = {
        target.purelib / "alpha_extra/pure.py": (b"PURE = 1\n", 0o644),
        target.platlib / "beta_extra/plat.py": (b"PLAT = 1\n", 0o644),
        target.environment / "share/alpha.txt": (b"alpha data\n", 0o644),
        target.headers / "beta/header.h": (b"#define BETA 1\n", 0o644),
        target.scripts / "alpha-tool": (
            f"#!{target.interpreter}\n".encode() + b"print('a')\n",
            0o755,
        ),
    }
    for destination, (payload, mode) in expected_payloads.items():
        assert destination.read_bytes() == payload
        assert stat.S_IMODE(destination.stat().st_mode) == mode
    for console in plan.console_scripts:
        assert console.destination.read_bytes() == console.payload
        assert stat.S_IMODE(console.destination.stat().st_mode) == 0o755
    generated_by_project = {
        wheel.project: tuple(
            item for item in plan.generated_files if item.project == wheel.project
        )
        for wheel in plan.wheels
    }
    for wheel_plan in plan.wheels:
        generated = generated_by_project[wheel_plan.project]
        record = next(item for item in generated if item.kind == "record")
        actual = record.destination.read_bytes()
        assert actual == record.payload
        rows = list(csv.reader(io.StringIO(actual.decode("utf-8"))))
        assert all(len(row) == 3 for row in rows)
        assert len({row[0] for row in rows}) == len(rows)
        base = wheel_plan.record_destination.parent.parent
        expected_rows = {}
        for item in wheel_plan.files:
            path = installer._installed_record_path(
                base,
                item.destination,
                target,
            )
            digest = base64.urlsafe_b64encode(
                bytes.fromhex(item.installed_sha256)
            ).rstrip(b"=")
            expected_rows[path] = (
                f"sha256={digest.decode('ascii')}",
                str(item.installed_size),
            )
        for item in generated:
            if item.kind == "record":
                continue
            path = installer._installed_record_path(
                base,
                item.destination,
                target,
            )
            digest = base64.urlsafe_b64encode(
                hashlib.sha256(item.payload).digest()
            ).rstrip(b"=")
            expected_rows[path] = (
                f"sha256={digest.decode('ascii')}",
                str(len(item.payload)),
            )
        self_path = installer._installed_record_path(
            base,
            wheel_plan.record_destination,
            target,
        )
        assert rows[-1] == [self_path, "", ""]
        assert {
            row[0]: (row[1], row[2]) for row in rows[:-1]
        } == expected_rows
        assert any(path.startswith("../") for path in expected_rows)
        assert not (wheel_plan.record_destination.parent / "direct_url.json").exists()
    environment_fd = installer._open_environment_fd(target)
    try:
        standalone = installer.verify_installed_environment(plan, environment_fd)
        managed = installer.scan_managed_site_roots(plan, environment_fd)
    finally:
        installer.os.close(environment_fd)
    assert standalone.static_verified is True
    assert standalone.durability_complete is False
    durable_payload = asdict(result)
    standalone_payload = asdict(standalone)
    durable_payload.pop("durability_complete")
    standalone_payload.pop("durability_complete")
    assert durable_payload == standalone_payload
    projection = installer.project_managed_site_roots(plan)
    assert len(projection.roots) == len(managed.roots) == 2
    for expected_root, observed_root in zip(
        projection.roots,
        managed.roots,
        strict=True,
    ):
        root = expected_root.environment_relative
        assert observed_root.aliases == (root,)
        assert observed_root.schemes == expected_root.schemes
        assert tuple(item.path for item in observed_root.directories) == tuple(
            sorted((*root, *path) for path in expected_root.directories)
        )
        assert tuple(item.path for item in observed_root.leaves) == tuple(
            sorted((*root, *item.path) for item in expected_root.leaves)
        )
    assert managed.entry_count == sum(
        len(root.directories) + len(root.leaves) for root in projection.roots
    )


@pytest.mark.parametrize("ordering", ("parent_first", "child_first"))
def test_plan_refuses_file_directory_destination_collision(
    tmp_path: Path,
    ordering: str,
) -> None:
    wheel = _wheel(tmp_path, file_directory_collision=ordering)
    with pytest.raises(
        installer.I154WheelInstallError,
        match="file-directory collision",
    ):
        installer.preflight_install(
            (_expected(wheel),),
            _target(tmp_path),
            frozenset({Tag("py3", "none", "any")}),
        )


def test_plan_refuses_aliased_purelib_platlib_collision(tmp_path: Path) -> None:
    pure = _wheel(tmp_path / "pure", project="pure", shared_payload=True)
    plat = _wheel(
        tmp_path / "plat",
        project="plat",
        purelib=False,
        shared_payload=True,
    )
    root = tmp_path / "target"
    site = root / "site"
    target = installer.TargetScheme(
        root,
        root / "bin/python",
        site,
        site,
        root / "bin",
        root,
        root / "include",
    )
    with pytest.raises(
        installer.I154WheelInstallError,
        match="cross-wheel destination collision",
    ):
        installer.preflight_install(
            (_expected(pure), _expected(plat)),
            target,
            frozenset({Tag("py3", "none", "any")}),
        )


def test_synthetic_transaction_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wheel = _wheel(
        tmp_path / "wheel",
        data_script=b"#!python\nprint('synthetic')\n",
        console_script=True,
    )
    target = _materialized_target(tmp_path)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_scan = installer.scan_managed_site_roots
    managed_evidence = []

    def tracked_scan(value_plan, environment_fd):
        evidence = original_scan(value_plan, environment_fd)
        managed_evidence.append(evidence)
        return evidence

    monkeypatch.setattr(installer, "scan_managed_site_roots", tracked_scan)
    result = installer.apply_install_plan(plan)
    assert len(managed_evidence) == 2
    assert managed_evidence[0] == managed_evidence[1]
    record = target.purelib / "demo-1.0.dist-info/RECORD"
    installed = target.purelib / "demo/__init__.py"
    assert result.installed_file_count == 8
    assert result.plan_sha256 == plan.plan_sha256
    assert result.wheel_count == result.record_count == 1
    assert result.console_count == 1
    assert result.relative_inventory_sha256 == (
        installer._relative_inventory_sha256(plan)
    )
    record_key = "lib/pure/demo-1.0.dist-info/RECORD"
    record_map = {
        record_key: hashlib.sha256(record.read_bytes()).hexdigest(),
    }
    expected_record_map = hashlib.sha256(
        json.dumps(
            record_map,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    assert result.installed_record_map_sha256 == expected_record_map
    assert result.installed_record_map_sha256 != "0" * 64
    assert result.environment_uid == target.environment.stat().st_uid
    assert result.environment_device == target.environment.stat().st_dev
    assert result.environment_inode == target.environment.stat().st_ino
    assert result.rollback_performed is False
    assert result.static_verified is True
    assert result.durability_complete is True
    assert result.generated_pyc_count == 0
    assert {
        path.name for path in target.purelib.glob("*.dist-info")
    } == {"demo-1.0.dist-info"}
    assert not any(
        str(target.environment) in str(value)
        for name in installer.InstallResult.__slots__
        for value in (getattr(result, name),)
    )
    assert installed.read_bytes() == b"VALUE = 1\n"
    assert (record.parent / "INSTALLER").read_bytes() == installer.INSTALLER_BYTES
    assert record.read_bytes() != zipfile.ZipFile(wheel).read(
        "demo-1.0.dist-info/RECORD"
    )
    assert installed.stat().st_nlink == 1
    assert stat.S_IMODE(installed.stat().st_mode) == 0o644
    script = target.scripts / "demo-tool"
    assert script.read_bytes().startswith(f"#!{target.interpreter}\n".encode())
    assert stat.S_IMODE(script.stat().st_mode) == 0o755
    console = target.scripts / "demo-cli"
    assert console.read_bytes() == plan.console_scripts[0].payload
    assert stat.S_IMODE(console.stat().st_mode) == 0o755
    environment_fd = installer._open_environment_fd(target)
    try:
        standalone = installer.verify_installed_environment(
            plan,
            environment_fd,
        )
    finally:
        installer.os.close(environment_fd)
    assert standalone.static_verified is True
    assert standalone.durability_complete is False
    durable_payload = asdict(result)
    standalone_payload = asdict(standalone)
    durable_payload.pop("durability_complete")
    standalone_payload.pop("durability_complete")
    assert durable_payload == standalone_payload
    managed_fd = installer._open_environment_fd(target)
    try:
        managed = installer.scan_managed_site_roots(plan, managed_fd)
    finally:
        installer.os.close(managed_fd)
    assert result.managed_projection_sha256 == managed.projection_sha256
    assert result.managed_tree_sha256 == managed.evidence_sha256
    assert result.managed_entry_count == managed.entry_count
    assert result.managed_file_bytes == managed.file_bytes
    rows = list(csv.reader(io.StringIO(record.read_text())))
    assert [row[0] for row in rows] == [
        "../../bin/demo-cli",
        "../../bin/demo-tool",
        "demo-1.0.dist-info/INSTALLER",
        "demo-1.0.dist-info/METADATA",
        "demo-1.0.dist-info/WHEEL",
        "demo-1.0.dist-info/entry_points.txt",
        "demo/__init__.py",
        "demo-1.0.dist-info/RECORD",
    ]
    assert rows[-1][1:] == ["", ""]
    assert not list(target.environment.glob(".i154-stage-*"))


def test_static_verifier_refuses_same_size_first_leaf_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel", console_script=True)
    target = _materialized_target(tmp_path)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    result = installer.apply_install_plan(plan)
    entries = installer._relative_inventory_entries(plan)
    first = entries[0]
    assert first.kind != "record"
    assert first.size > 0
    destinations = {
        item.relative: target.environment.joinpath(*item.relative)
        for item in entries
    }
    identities = {
        (path.stat().st_dev, path.stat().st_ino): relative
        for relative, path in destinations.items()
    }
    victim = destinations[first.relative]
    original = victim.read_bytes()
    original_mode = stat.S_IMODE(victim.stat().st_mode)
    victim.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    assert len(victim.read_bytes()) == first.size
    environment_fd = installer._open_environment_fd(target)
    original_open = installer.os.open
    original_read = installer.os.read
    original_write = installer.os.write
    original_unlink = installer.os.unlink
    original_scan = installer.scan_managed_site_roots
    descriptor_relative = {}
    read_bytes = {item.relative: 0 for item in entries}
    read_calls = {item.relative: 0 for item in entries}
    leaf_opens = []
    managed_opens = []
    managed_reads = {}
    managed_leaves = {
        (*root.environment_relative, *leaf.path): leaf
        for root in installer.project_managed_site_roots(plan).roots
        for leaf in root.leaves
    }
    scan_calls = 0
    inside_managed_scan = False
    absolute_reopens = 0
    writes = 0
    unlinks = 0

    def tracked_scan(value_plan, descriptor):
        nonlocal scan_calls, inside_managed_scan
        scan_calls += 1
        inside_managed_scan = True
        try:
            return original_scan(value_plan, descriptor)
        finally:
            inside_managed_scan = False

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal absolute_reopens
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = installer.os.fstat(descriptor)
        relative = identities.get((observed.st_dev, observed.st_ino))
        if relative is not None:
            descriptor_relative[descriptor] = (
                relative,
                inside_managed_scan,
            )
            opened = (relative, path, flags, dir_fd)
            if inside_managed_scan:
                managed_opens.append(opened)
            else:
                leaf_opens.append(opened)
            if os.path.isabs(path):
                absolute_reopens += 1
        return descriptor

    def tracked_read(descriptor, size):
        payload = original_read(descriptor, size)
        tracked = descriptor_relative.get(descriptor)
        if tracked is not None:
            relative, managed = tracked
            if managed:
                values = managed_reads.setdefault(relative, [0, 0])
                values[0] += 1
                values[1] += len(payload)
            else:
                read_calls[relative] += 1
                read_bytes[relative] += len(payload)
        return payload

    def tracked_write(descriptor, payload):
        nonlocal writes
        writes += 1
        return original_write(descriptor, payload)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal unlinks
        unlinks += 1
        return original_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(installer, "scan_managed_site_roots", tracked_scan)
    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    monkeypatch.setattr(installer.os, "unlink", tracked_unlink)
    try:
        with pytest.raises(
            installer.I154WheelInstallError,
            match="file verification",
        ):
            installer.verify_installed_environment(plan, environment_fd)
    finally:
        installer.os.close(environment_fd)
    assert result.static_verified is True
    assert result.durability_complete is True
    assert scan_calls == 1
    assert sorted(item[0] for item in managed_opens) == sorted(managed_leaves)
    assert len(managed_opens) == len(managed_leaves)
    assert set(managed_reads) == set(managed_leaves)
    assert all(
        managed_reads[relative][0] >= 2
        and managed_reads[relative][1] == leaf.size
        for relative, leaf in managed_leaves.items()
    )
    assert leaf_opens == [
        (
            first.relative,
            first.relative[-1],
            installer.os.O_RDONLY
            | installer.os.O_CLOEXEC
            | installer.os.O_NOFOLLOW,
            leaf_opens[0][3],
        )
    ]
    assert leaf_opens[0][3] is not None
    assert absolute_reopens == writes == unlinks == 0
    assert read_bytes[first.relative] == first.size
    assert read_calls[first.relative] >= 2
    assert all(read_bytes[item.relative] == 0 for item in entries[1:])
    assert all(read_calls[item.relative] == 0 for item in entries[1:])
    assert victim.read_bytes() != original
    assert stat.S_IMODE(victim.stat().st_mode) == original_mode
    with pytest.raises(OSError) as closed:
        installer.os.fstat(environment_fd)
    assert closed.value.errno == errno.EBADF


def test_static_verifier_refuses_expected_leaf_symlink_without_target_io(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel", console_script=True)
    target = _materialized_target(tmp_path)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    result = installer.apply_install_plan(plan)
    assert result.static_verified is True
    assert result.durability_complete is True
    entries = installer._relative_inventory_entries(plan)
    first = entries[0]
    assert first.kind != "record"
    installed = {
        item.relative: target.environment.joinpath(*item.relative)
        for item in entries
    }
    snapshots = {
        relative: (path.read_bytes(), path.stat())
        for relative, path in installed.items()
    }
    victim = installed[first.relative]
    victim_payload, victim_stat = snapshots[first.relative]
    victim_parent_stat = victim.parent.stat()
    backup = victim.with_name(f".{victim.name}.i154-a7-backup")
    victim.rename(backup)
    outside = tmp_path / "outside-a7"
    outside.mkdir()
    sentinel = outside / "sentinel"
    sentinel.write_bytes(b"outside a7 sentinel\n")
    sentinel.chmod(0o640)
    sentinel_stat = sentinel.stat()
    outside_list = tuple(sorted(path.name for path in outside.iterdir()))
    victim.symlink_to(sentinel)
    symlink_stat = victim.lstat()
    symlink_target = os.readlink(victim)
    environment_fd = installer._open_environment_fd(target)
    original_open = installer.os.open
    original_read = installer.os.read
    original_write = installer.os.write
    original_unlink = installer.os.unlink
    original_rmdir = installer.os.rmdir
    original_fstat = installer.os.fstat
    original_scan = installer.scan_managed_site_roots
    captured = set()
    victim_attempts = []
    sentinel_opens = 0
    sentinel_reads = 0
    sentinel_writes = 0
    suffix_reads = {item.relative: [0, 0] for item in entries[1:]}
    suffix_identities = {
        (snapshots[item.relative][1].st_dev,
         snapshots[item.relative][1].st_ino): item.relative
        for item in entries[1:]
    }
    managed_leaves = {
        (*root.environment_relative, *leaf.path): leaf
        for root in installer.project_managed_site_roots(plan).roots
        for leaf in root.leaves
    }
    managed_identities = {
        (snapshots[relative][1].st_dev, snapshots[relative][1].st_ino): relative
        for relative in managed_leaves
    }
    managed_descriptors = {}
    managed_opens = []
    managed_reads = {}
    scan_calls = 0
    inside_managed_scan = False
    writes = 0
    unlinks = 0
    rmdirs = 0

    def tracked_scan(value_plan, descriptor):
        nonlocal scan_calls, inside_managed_scan
        scan_calls += 1
        inside_managed_scan = True
        try:
            return original_scan(value_plan, descriptor)
        finally:
            inside_managed_scan = False

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal sentinel_opens
        if (
            not inside_managed_scan
            and path == victim.name
            and dir_fd is not None
        ):
            parent = original_fstat(dir_fd)
            victim_attempts.append(
                (path, flags, parent.st_dev, parent.st_ino)
            )
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        captured.add(descriptor)
        observed = original_fstat(descriptor)
        if (observed.st_dev, observed.st_ino) == (
            sentinel_stat.st_dev,
            sentinel_stat.st_ino,
        ):
            sentinel_opens += 1
        relative = managed_identities.get((observed.st_dev, observed.st_ino))
        if inside_managed_scan and relative is not None:
            managed_descriptors[descriptor] = relative
            managed_opens.append(relative)
        return descriptor

    def tracked_read(descriptor, size):
        nonlocal sentinel_reads
        observed = original_fstat(descriptor)
        identity = observed.st_dev, observed.st_ino
        if identity == (sentinel_stat.st_dev, sentinel_stat.st_ino):
            sentinel_reads += 1
        relative = suffix_identities.get(identity)
        payload = original_read(descriptor, size)
        managed = managed_descriptors.get(descriptor)
        if managed is not None:
            values = managed_reads.setdefault(managed, [0, 0])
            values[0] += 1
            values[1] += len(payload)
        if not inside_managed_scan and relative is not None:
            suffix_reads[relative][0] += 1
            suffix_reads[relative][1] += len(payload)
        return payload

    def tracked_write(descriptor, payload):
        nonlocal writes, sentinel_writes
        writes += 1
        observed = original_fstat(descriptor)
        if (observed.st_dev, observed.st_ino) == (
            sentinel_stat.st_dev,
            sentinel_stat.st_ino,
        ):
            sentinel_writes += 1
        return original_write(descriptor, payload)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal unlinks
        unlinks += 1
        return original_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal rmdirs
        rmdirs += 1
        return original_rmdir(path, dir_fd=dir_fd)

    monkeypatch.setattr(installer, "scan_managed_site_roots", tracked_scan)
    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    monkeypatch.setattr(installer.os, "unlink", tracked_unlink)
    monkeypatch.setattr(installer.os, "rmdir", tracked_rmdir)
    try:
        try:
            with pytest.raises(
                installer.I154WheelInstallError,
                match="file reopen",
            ):
                installer.verify_installed_environment(plan, environment_fd)
        finally:
            installer.os.close(environment_fd)
        monkeypatch.undo()
        assert scan_calls == 1
        assert sorted(managed_opens) == sorted(managed_leaves)
        assert set(managed_reads) == set(managed_leaves)
        assert all(
            managed_reads[relative][0] >= 2
            and managed_reads[relative][1] == leaf.size
            for relative, leaf in managed_leaves.items()
        )
        assert len(victim_attempts) == 1
        attempt = victim_attempts[0]
        assert attempt[0] == victim.name
        assert attempt[1] & installer.os.O_NOFOLLOW
        assert attempt[2:] == (
            victim_parent_stat.st_dev,
            victim_parent_stat.st_ino,
        )
        assert sentinel_opens == sentinel_reads == sentinel_writes == 0
        assert writes == unlinks == rmdirs == 0
        assert all(value == [0, 0] for value in suffix_reads.values())
        for descriptor in captured:
            with pytest.raises(OSError) as closed:
                original_fstat(descriptor)
            assert closed.value.errno == errno.EBADF
        with pytest.raises(OSError) as closed:
            original_fstat(environment_fd)
        assert closed.value.errno == errno.EBADF
        after_link = victim.lstat()
        assert (
            after_link.st_dev,
            after_link.st_ino,
            after_link.st_nlink,
            stat.S_IMODE(after_link.st_mode),
            os.readlink(victim),
        ) == (
            symlink_stat.st_dev,
            symlink_stat.st_ino,
            symlink_stat.st_nlink,
            stat.S_IMODE(symlink_stat.st_mode),
            symlink_target,
        )
        after_backup = backup.stat()
        assert backup.read_bytes() == victim_payload
        assert (
            after_backup.st_dev,
            after_backup.st_ino,
            after_backup.st_nlink,
            stat.S_IMODE(after_backup.st_mode),
        ) == (
            victim_stat.st_dev,
            victim_stat.st_ino,
            victim_stat.st_nlink,
            stat.S_IMODE(victim_stat.st_mode),
        )
        after_sentinel = sentinel.stat()
        assert sentinel.read_bytes() == b"outside a7 sentinel\n"
        assert (
            after_sentinel.st_dev,
            after_sentinel.st_ino,
            after_sentinel.st_nlink,
            stat.S_IMODE(after_sentinel.st_mode),
        ) == (
            sentinel_stat.st_dev,
            sentinel_stat.st_ino,
            sentinel_stat.st_nlink,
            stat.S_IMODE(sentinel_stat.st_mode),
        )
        assert tuple(sorted(path.name for path in outside.iterdir())) == (
            outside_list
        )
        for item in entries[1:]:
            path = installed[item.relative]
            payload, before = snapshots[item.relative]
            after = path.stat()
            assert path.read_bytes() == payload
            assert (after.st_dev, after.st_ino, after.st_nlink, after.st_mode) == (
                before.st_dev,
                before.st_ino,
                before.st_nlink,
                before.st_mode,
            )
    finally:
        monkeypatch.undo()
        if victim.is_symlink():
            victim.unlink()
        if backup.exists():
            backup.rename(victim)
    restored = victim.stat()
    assert victim.read_bytes() == victim_payload
    assert (
        restored.st_dev,
        restored.st_ino,
        restored.st_nlink,
        stat.S_IMODE(restored.st_mode),
    ) == (
        victim_stat.st_dev,
        victim_stat.st_ino,
        victim_stat.st_nlink,
        stat.S_IMODE(victim_stat.st_mode),
    )


def test_dist_info_root_fstat_failure_closes_untransferred_fd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    installer.apply_install_plan(plan)
    installed = {
        target.environment.joinpath(*item.relative): (
            target.environment.joinpath(*item.relative).read_bytes(),
            target.environment.joinpath(*item.relative).stat(),
        )
        for item in installer._relative_inventory_entries(plan)
    }
    root_stat = target.purelib.stat()
    root_identity = root_stat.st_dev, root_stat.st_ino
    environment_fd = installer._open_environment_fd(target)
    original_open = installer.os.open
    original_fstat = installer.os.fstat
    captured = set()
    injected = RuntimeError("injected dist-info root fstat")
    fired = False

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = original_fstat(descriptor)
        if (observed.st_dev, observed.st_ino) == root_identity:
            captured.add(descriptor)
        return descriptor

    def failing_fstat(descriptor):
        nonlocal fired
        if descriptor in captured and not fired:
            fired = True
            raise injected
        return original_fstat(descriptor)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "fstat", failing_fstat)
    try:
        with pytest.raises(RuntimeError) as error:
            installer.verify_installed_environment(plan, environment_fd)
        assert error.value is injected
    finally:
        installer.os.close(environment_fd)
    assert fired and len(captured) == 1
    for descriptor in captured:
        with pytest.raises(OSError) as closed:
            original_fstat(descriptor)
        assert closed.value.errno == errno.EBADF
    with pytest.raises(OSError) as closed:
        original_fstat(environment_fd)
    assert closed.value.errno == errno.EBADF
    for path, (payload, before) in installed.items():
        after = path.stat()
        assert path.read_bytes() == payload
        assert (after.st_dev, after.st_ino, after.st_nlink, after.st_mode) == (
            before.st_dev,
            before.st_ino,
            before.st_nlink,
            before.st_mode,
        )


def test_dist_info_scanner_refuses_extra_directory_without_opening_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    result = installer.apply_install_plan(plan)
    assert result.static_verified is True
    assert result.durability_complete is True
    installed = {
        target.environment.joinpath(*item.relative): (
            target.environment.joinpath(*item.relative).read_bytes(),
            target.environment.joinpath(*item.relative).stat(),
        )
        for item in installer._relative_inventory_entries(plan)
    }
    evil = target.purelib / "evil-0.dist-info"
    evil.mkdir(mode=0o700)
    marker = evil / "marker"
    marker.write_bytes(b"evil marker\n")
    marker.chmod(0o640)
    evil_stat = evil.stat()
    marker_stat = marker.stat()
    evil_list = tuple(sorted(path.name for path in evil.iterdir()))
    protected = {
        (evil_stat.st_dev, evil_stat.st_ino),
        (marker_stat.st_dev, marker_stat.st_ino),
    }
    locked = {
        (before.st_dev, before.st_ino)
        for _path, (_payload, before) in installed.items()
    }
    environment_fd = installer._open_environment_fd(target)
    original_open = installer.os.open
    original_read = installer.os.read
    original_write = installer.os.write
    original_unlink = installer.os.unlink
    original_rmdir = installer.os.rmdir
    captured = set()
    protected_opens = 0
    protected_reads = 0
    locked_opens = 0
    locked_reads = 0
    writes = 0
    unlinks = 0
    rmdirs = 0

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal protected_opens, locked_opens
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        captured.add(descriptor)
        observed = installer.os.fstat(descriptor)
        identity = observed.st_dev, observed.st_ino
        if identity in protected:
            protected_opens += 1
        if identity in locked:
            locked_opens += 1
        return descriptor

    def tracked_read(descriptor, size):
        nonlocal protected_reads, locked_reads
        observed = installer.os.fstat(descriptor)
        identity = observed.st_dev, observed.st_ino
        if identity in protected:
            protected_reads += 1
        if identity in locked:
            locked_reads += 1
        return original_read(descriptor, size)

    def tracked_write(descriptor, payload):
        nonlocal writes
        writes += 1
        return original_write(descriptor, payload)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal unlinks
        unlinks += 1
        return original_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal rmdirs
        rmdirs += 1
        return original_rmdir(path, dir_fd=dir_fd)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    monkeypatch.setattr(installer.os, "unlink", tracked_unlink)
    monkeypatch.setattr(installer.os, "rmdir", tracked_rmdir)
    try:
        with pytest.raises(
            installer.I154WheelInstallError,
            match="dist-info exact set",
        ):
            installer.verify_installed_environment(plan, environment_fd)
    finally:
        installer.os.close(environment_fd)
    monkeypatch.undo()
    assert protected_opens == protected_reads == 0
    assert locked_opens == locked_reads == 0
    assert writes == unlinks == rmdirs == 0
    for descriptor in captured:
        with pytest.raises(OSError) as closed:
            installer.os.fstat(descriptor)
        assert closed.value.errno == errno.EBADF
    with pytest.raises(OSError) as closed:
        installer.os.fstat(environment_fd)
    assert closed.value.errno == errno.EBADF
    after_evil = evil.stat()
    after_marker = marker.stat()
    assert (
        after_evil.st_dev,
        after_evil.st_ino,
        after_evil.st_nlink,
        stat.S_IMODE(after_evil.st_mode),
    ) == (
        evil_stat.st_dev,
        evil_stat.st_ino,
        evil_stat.st_nlink,
        stat.S_IMODE(evil_stat.st_mode),
    )
    assert (
        after_marker.st_dev,
        after_marker.st_ino,
        after_marker.st_nlink,
        stat.S_IMODE(after_marker.st_mode),
    ) == (
        marker_stat.st_dev,
        marker_stat.st_ino,
        marker_stat.st_nlink,
        stat.S_IMODE(marker_stat.st_mode),
    )
    assert marker.read_bytes() == b"evil marker\n"
    assert tuple(sorted(path.name for path in evil.iterdir())) == evil_list
    for path, (payload, before) in installed.items():
        after = path.stat()
        assert path.read_bytes() == payload
        assert (after.st_dev, after.st_ino, after.st_nlink, after.st_mode) == (
            before.st_dev,
            before.st_ino,
            before.st_nlink,
            before.st_mode,
        )


def test_final_dist_info_snapshot_refuses_mid_verification_extra(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    result = installer.apply_install_plan(plan)
    assert result.static_verified is True
    assert result.durability_complete is True
    installed = {
        target.environment.joinpath(*item.relative): (
            target.environment.joinpath(*item.relative).read_bytes(),
            target.environment.joinpath(*item.relative).stat(),
        )
        for item in installer._relative_inventory_entries(plan)
    }
    outside = tmp_path / "outside-a8"
    outside.mkdir()
    sentinel = outside / "sentinel"
    sentinel.write_bytes(b"outside a8 sentinel\n")
    sentinel.chmod(0o640)
    sentinel_stat = sentinel.stat()
    outside_list = tuple(sorted(path.name for path in outside.iterdir()))
    environment_fd = installer._open_environment_fd(target)
    original_scan = installer.scan_managed_site_roots
    original_policy = installer._verify_exact_dist_info_set
    original_open = installer.os.open
    original_read = installer.os.read
    original_write = installer.os.write
    original_unlink = installer.os.unlink
    original_rmdir = installer.os.rmdir
    original_fstat = installer.os.fstat
    scan_calls = 0
    policy_calls = 0
    injecting = False
    attack_path = None
    marker = None
    attack_snapshot = None
    marker_snapshot = None
    protected = set()
    protected_opens = 0
    protected_reads = 0
    protected_writes = 0
    writes = 0
    unlinks = 0
    rmdirs = 0
    captured = set()

    def inject_after_initial_scan(value_plan, descriptor):
        nonlocal scan_calls, injecting
        nonlocal attack_path, marker, attack_snapshot, marker_snapshot
        scan_calls += 1
        value = original_scan(value_plan, descriptor)
        if scan_calls != 2:
            return value
        injecting = True
        try:
            attack_path = target.purelib / "evil-a8.dist-info"
            attack_path.mkdir(mode=0o700)
            marker = attack_path / "marker"
            marker.write_bytes(b"a8 marker\n")
            marker.chmod(0o640)
            attack_snapshot = attack_path.stat()
            marker_snapshot = marker.stat()
            protected.update(
                {
                    (attack_snapshot.st_dev, attack_snapshot.st_ino),
                    (marker_snapshot.st_dev, marker_snapshot.st_ino),
                    (sentinel_stat.st_dev, sentinel_stat.st_ino),
                }
            )
        finally:
            injecting = False
        return value

    def tracked_policy(value_plan, descriptor):
        nonlocal policy_calls
        policy_calls += 1
        return original_policy(value_plan, descriptor)

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal protected_opens
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        if not injecting:
            captured.add(descriptor)
            observed = original_fstat(descriptor)
            if (observed.st_dev, observed.st_ino) in protected:
                protected_opens += 1
        return descriptor

    def tracked_read(descriptor, size):
        nonlocal protected_reads
        observed = original_fstat(descriptor)
        if (observed.st_dev, observed.st_ino) in protected:
            protected_reads += 1
        return original_read(descriptor, size)

    def tracked_write(descriptor, payload):
        nonlocal writes, protected_writes
        if not injecting:
            writes += 1
            observed = original_fstat(descriptor)
            if (observed.st_dev, observed.st_ino) in protected:
                protected_writes += 1
        return original_write(descriptor, payload)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal unlinks
        if not injecting:
            unlinks += 1
        return original_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal rmdirs
        if not injecting:
            rmdirs += 1
        return original_rmdir(path, dir_fd=dir_fd)

    monkeypatch.setattr(
        installer,
        "scan_managed_site_roots",
        inject_after_initial_scan,
    )
    monkeypatch.setattr(
        installer,
        "_verify_exact_dist_info_set",
        tracked_policy,
    )
    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    monkeypatch.setattr(installer.os, "unlink", tracked_unlink)
    monkeypatch.setattr(installer.os, "rmdir", tracked_rmdir)
    try:
        with pytest.raises(
            installer.I154WheelInstallError,
            match="dist-info exact set",
        ):
            installer.verify_installed_environment(plan, environment_fd)
    finally:
        installer.os.close(environment_fd)
    monkeypatch.undo()
    assert scan_calls == 2
    assert policy_calls == 2
    assert attack_path is not None and marker is not None
    assert attack_snapshot is not None and marker_snapshot is not None
    assert protected_opens == protected_reads == protected_writes == 0
    assert writes == unlinks == rmdirs == 0
    for descriptor in captured:
        with pytest.raises(OSError) as closed:
            original_fstat(descriptor)
        assert closed.value.errno == errno.EBADF
    with pytest.raises(OSError) as closed:
        original_fstat(environment_fd)
    assert closed.value.errno == errno.EBADF
    after_attack = attack_path.stat()
    after_marker = marker.stat()
    assert (
        after_attack.st_dev,
        after_attack.st_ino,
        after_attack.st_nlink,
        stat.S_IMODE(after_attack.st_mode),
    ) == (
        attack_snapshot.st_dev,
        attack_snapshot.st_ino,
        attack_snapshot.st_nlink,
        stat.S_IMODE(attack_snapshot.st_mode),
    )
    assert (
        after_marker.st_dev,
        after_marker.st_ino,
        after_marker.st_nlink,
        stat.S_IMODE(after_marker.st_mode),
    ) == (
        marker_snapshot.st_dev,
        marker_snapshot.st_ino,
        marker_snapshot.st_nlink,
        stat.S_IMODE(marker_snapshot.st_mode),
    )
    assert marker.read_bytes() == b"a8 marker\n"
    after_sentinel = sentinel.stat()
    assert sentinel.read_bytes() == b"outside a8 sentinel\n"
    assert (
        after_sentinel.st_dev,
        after_sentinel.st_ino,
        after_sentinel.st_nlink,
        stat.S_IMODE(after_sentinel.st_mode),
    ) == (
        sentinel_stat.st_dev,
        sentinel_stat.st_ino,
        sentinel_stat.st_nlink,
        stat.S_IMODE(sentinel_stat.st_mode),
    )
    assert tuple(sorted(path.name for path in outside.iterdir())) == outside_list
    for path, (payload, before) in installed.items():
        after = path.stat()
        assert path.read_bytes() == payload
        assert (after.st_dev, after.st_ino, after.st_nlink, after.st_mode) == (
            before.st_dev,
            before.st_ino,
            before.st_nlink,
            before.st_mode,
        )


@pytest.mark.parametrize("attack_kind", ("regular", "symlink"))
def test_final_direct_url_snapshot_refuses_mid_verification_object(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attack_kind: str,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    result = installer.apply_install_plan(plan)
    assert result.static_verified is True
    assert result.durability_complete is True
    installed = {
        target.environment.joinpath(*item.relative): (
            target.environment.joinpath(*item.relative).read_bytes(),
            target.environment.joinpath(*item.relative).stat(),
        )
        for item in installer._relative_inventory_entries(plan)
    }
    environment_fd = installer._open_environment_fd(target)
    original_policy = installer._verify_direct_urls_absent
    original_scan = installer.scan_managed_site_roots
    original_open = installer.os.open
    original_read = installer.os.read
    original_write = installer.os.write
    original_unlink = installer.os.unlink
    original_rmdir = installer.os.rmdir
    original_fstat = installer.os.fstat
    policy_calls = 0
    scan_calls = 0
    injecting = False
    attack = target.purelib / "demo-1.0.dist-info/direct_url.json"
    outside = tmp_path / "outside-late-a8"
    outside.mkdir()
    sentinel = outside / "sentinel"
    sentinel.write_bytes(b"outside late a8\n")
    sentinel.chmod(0o640)
    sentinel_stat = sentinel.stat()
    outside_list = tuple(sorted(path.name for path in outside.iterdir()))
    attack_stat = None
    protected = set()
    protected_opens = 0
    protected_reads = 0
    protected_writes = 0
    writes = 0
    unlinks = 0
    rmdirs = 0
    captured = set()

    def inject_after_initial_policy(value_plan, descriptor):
        nonlocal policy_calls
        policy_calls += 1
        return original_policy(value_plan, descriptor)

    def inject_after_final_managed_scan(value_plan, descriptor):
        nonlocal scan_calls, injecting, attack_stat
        scan_calls += 1
        value = original_scan(value_plan, descriptor)
        if scan_calls != 2:
            return value
        injecting = True
        try:
            if attack_kind == "regular":
                attack.write_bytes(b'{"url":"late-a8"}\n')
                attack.chmod(0o640)
            else:
                attack.symlink_to(sentinel)
            attack_stat = attack.lstat()
            protected.update(
                {
                    (attack_stat.st_dev, attack_stat.st_ino),
                    (sentinel_stat.st_dev, sentinel_stat.st_ino),
                }
            )
        finally:
            injecting = False
        return value

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal protected_opens
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        if not injecting:
            captured.add(descriptor)
            observed = original_fstat(descriptor)
            if (observed.st_dev, observed.st_ino) in protected:
                protected_opens += 1
        return descriptor

    def tracked_read(descriptor, size):
        nonlocal protected_reads
        observed = original_fstat(descriptor)
        if (observed.st_dev, observed.st_ino) in protected:
            protected_reads += 1
        return original_read(descriptor, size)

    def tracked_write(descriptor, payload):
        nonlocal writes, protected_writes
        if not injecting:
            writes += 1
            observed = original_fstat(descriptor)
            if (observed.st_dev, observed.st_ino) in protected:
                protected_writes += 1
        return original_write(descriptor, payload)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal unlinks
        if not injecting:
            unlinks += 1
        return original_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal rmdirs
        if not injecting:
            rmdirs += 1
        return original_rmdir(path, dir_fd=dir_fd)

    monkeypatch.setattr(
        installer,
        "_verify_direct_urls_absent",
        inject_after_initial_policy,
    )
    monkeypatch.setattr(
        installer,
        "scan_managed_site_roots",
        inject_after_final_managed_scan,
    )
    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    monkeypatch.setattr(installer.os, "unlink", tracked_unlink)
    monkeypatch.setattr(installer.os, "rmdir", tracked_rmdir)
    try:
        with pytest.raises(
            installer.I154WheelInstallError,
            match="direct_url forbidden",
        ):
            installer.verify_installed_environment(plan, environment_fd)
    finally:
        installer.os.close(environment_fd)
    monkeypatch.undo()
    assert policy_calls == 2
    assert scan_calls == 2
    assert attack_stat is not None
    assert protected_opens == protected_reads == protected_writes == 0
    assert writes == unlinks == rmdirs == 0
    for descriptor in captured:
        with pytest.raises(OSError) as closed:
            original_fstat(descriptor)
        assert closed.value.errno == errno.EBADF
    with pytest.raises(OSError) as closed:
        original_fstat(environment_fd)
    assert closed.value.errno == errno.EBADF
    after_attack = attack.lstat()
    if attack_kind == "regular":
        assert attack.read_bytes() == b'{"url":"late-a8"}\n'
    else:
        assert os.readlink(attack) == str(sentinel)
    assert (
        after_attack.st_dev,
        after_attack.st_ino,
        after_attack.st_nlink,
        stat.S_IMODE(after_attack.st_mode),
    ) == (
        attack_stat.st_dev,
        attack_stat.st_ino,
        attack_stat.st_nlink,
        stat.S_IMODE(attack_stat.st_mode),
    )
    after_sentinel = sentinel.stat()
    assert sentinel.read_bytes() == b"outside late a8\n"
    assert (
        after_sentinel.st_dev,
        after_sentinel.st_ino,
        after_sentinel.st_nlink,
        stat.S_IMODE(after_sentinel.st_mode),
    ) == (
        sentinel_stat.st_dev,
        sentinel_stat.st_ino,
        sentinel_stat.st_nlink,
        stat.S_IMODE(sentinel_stat.st_mode),
    )
    assert tuple(sorted(path.name for path in outside.iterdir())) == outside_list
    for path, (payload, before) in installed.items():
        after = path.stat()
        assert path.read_bytes() == payload
        assert (after.st_dev, after.st_ino, after.st_nlink, after.st_mode) == (
            before.st_dev,
            before.st_ino,
            before.st_nlink,
            before.st_mode,
        )


@pytest.mark.parametrize("attack_kind", ("regular", "symlink"))
def test_static_verifier_refuses_direct_url_object_without_opening_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attack_kind: str,
) -> None:
    wheel = _wheel(tmp_path / "wheel", console_script=True)
    target = _materialized_target(tmp_path)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    result = installer.apply_install_plan(plan)
    assert result.static_verified is True
    assert result.durability_complete is True
    entries = installer._relative_inventory_entries(plan)
    installed = {
        target.environment.joinpath(*item.relative): (
            target.environment.joinpath(*item.relative).read_bytes(),
            target.environment.joinpath(*item.relative).stat(),
        )
        for item in entries
    }
    direct_url = target.purelib / "demo-1.0.dist-info/direct_url.json"
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "sentinel"
    sentinel.write_bytes(b"outside sentinel\n")
    sentinel.chmod(0o640)
    outside_list = tuple(sorted(path.name for path in outside.iterdir()))
    sentinel_stat = sentinel.stat()
    if attack_kind == "regular":
        direct_url.write_bytes(b'{"url":"frozen"}\n')
        direct_url.chmod(0o640)
    else:
        direct_url.symlink_to(sentinel)
    attack_stat = direct_url.lstat()
    attack_bytes = (
        direct_url.read_bytes() if attack_kind == "regular" else None
    )
    attack_link = os.readlink(direct_url) if attack_kind == "symlink" else None
    environment_fd = installer._open_environment_fd(target)
    original_open = installer.os.open
    original_read = installer.os.read
    original_write = installer.os.write
    original_unlink = installer.os.unlink
    captured = set()
    attack_opens = 0
    attack_reads = 0
    attack_writes = 0
    verifier_writes = 0
    verifier_unlinks = 0
    protected = {
        (attack_stat.st_dev, attack_stat.st_ino),
        (sentinel_stat.st_dev, sentinel_stat.st_ino),
    }

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal attack_opens
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        captured.add(descriptor)
        observed = installer.os.fstat(descriptor)
        if (observed.st_dev, observed.st_ino) in protected:
            attack_opens += 1
        return descriptor

    def tracked_read(descriptor, size):
        nonlocal attack_reads
        observed = installer.os.fstat(descriptor)
        if (observed.st_dev, observed.st_ino) in protected:
            attack_reads += 1
        return original_read(descriptor, size)

    def tracked_write(descriptor, payload):
        nonlocal attack_writes, verifier_writes
        verifier_writes += 1
        observed = installer.os.fstat(descriptor)
        if (observed.st_dev, observed.st_ino) in protected:
            attack_writes += 1
        return original_write(descriptor, payload)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal verifier_unlinks
        verifier_unlinks += 1
        return original_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    monkeypatch.setattr(installer.os, "unlink", tracked_unlink)
    try:
        with pytest.raises(
            installer.I154WheelInstallError,
            match="direct_url forbidden",
        ):
            installer.verify_installed_environment(plan, environment_fd)
    finally:
        installer.os.close(environment_fd)
    monkeypatch.undo()
    assert attack_opens == attack_reads == attack_writes == 0
    assert verifier_writes == verifier_unlinks == 0
    for descriptor in captured:
        with pytest.raises(OSError) as closed:
            installer.os.fstat(descriptor)
        assert closed.value.errno == errno.EBADF
    with pytest.raises(OSError) as closed:
        installer.os.fstat(environment_fd)
    assert closed.value.errno == errno.EBADF
    after_attack = direct_url.lstat()
    assert (after_attack.st_dev, after_attack.st_ino) == (
        attack_stat.st_dev,
        attack_stat.st_ino,
    )
    assert after_attack.st_nlink == attack_stat.st_nlink
    assert stat.S_IMODE(after_attack.st_mode) == stat.S_IMODE(
        attack_stat.st_mode
    )
    if attack_kind == "regular":
        assert direct_url.read_bytes() == attack_bytes
    else:
        assert os.readlink(direct_url) == attack_link
    after_sentinel = sentinel.stat()
    assert (
        after_sentinel.st_dev,
        after_sentinel.st_ino,
        after_sentinel.st_nlink,
        stat.S_IMODE(after_sentinel.st_mode),
    ) == (
        sentinel_stat.st_dev,
        sentinel_stat.st_ino,
        sentinel_stat.st_nlink,
        stat.S_IMODE(sentinel_stat.st_mode),
    )
    assert sentinel.read_bytes() == b"outside sentinel\n"
    assert tuple(sorted(path.name for path in outside.iterdir())) == outside_list
    for path, (payload, before) in installed.items():
        after = path.stat()
        assert path.read_bytes() == payload
        assert (after.st_dev, after.st_ino, after.st_nlink, after.st_mode) == (
            before.st_dev,
            before.st_ino,
            before.st_nlink,
            before.st_mode,
        )


def test_preflight_refuses_pythonw_script_without_target_writes(
    tmp_path: Path,
) -> None:
    wheel = _wheel(tmp_path / "wheel", data_script=b"#!pythonw\npass\n")
    target = _target(tmp_path)
    with pytest.raises(installer.I154WheelInstallError, match="pythonw"):
        installer.preflight_install(
            (_expected(wheel),),
            target,
            frozenset({Tag("py3", "none", "any")}),
        )
    assert not target.environment.exists()


def test_console_refuses_data_script_destination_collision(tmp_path: Path) -> None:
    wheel = _wheel(
        tmp_path / "wheel",
        data_script=b"#!/bin/sh\nexit 0\n",
        data_script_name="demo-cli",
        console_script=True,
    )
    target = _target(tmp_path)
    with pytest.raises(
        installer.I154WheelInstallError,
        match="destination collision",
    ):
        installer.preflight_install(
            (_expected(wheel),),
            target,
            frozenset({Tag("py3", "none", "any")}),
        )
    assert not target.environment.exists()


@pytest.mark.parametrize(
    "failure_seam",
    ("before_source_open:1", "after_source_open:1"),
)
def test_second_source_open_failure_closes_every_source_fd(
    tmp_path: Path,
    monkeypatch,
    failure_seam: str,
) -> None:
    first = _wheel(tmp_path / "first", project="first")
    second = _wheel(tmp_path / "second", project="second", purelib=False)
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"preserve\n")
    plan = installer.preflight_install(
        (_expected(first), _expected(second)),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    source_paths = {first.resolve(), second.resolve()}
    captured = []
    original_open = installer.os.open

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        if dir_fd is None and Path(path) in source_paths:
            captured.append(descriptor)
        return descriptor

    def fail_at_second_source(seam: str, _path: Path) -> None:
        if seam == failure_seam:
            raise RuntimeError("injected source-open failure")

    monkeypatch.setattr(installer.os, "open", tracked_open)
    with pytest.raises(RuntimeError, match="source-open failure"):
        installer.apply_install_plan(plan, fail_at_second_source)
    assert captured
    for descriptor in captured:
        with pytest.raises(OSError) as error:
            installer.os.fstat(descriptor)
        assert error.value.errno == errno.EBADF
    assert sentinel.read_bytes() == b"preserve\n"
    assert not target.purelib.exists()
    assert not target.platlib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))


def test_first_source_close_after_effect_closes_all_committed_resources(
    tmp_path: Path,
    monkeypatch,
) -> None:
    first = _wheel(tmp_path / "first", project="first")
    second = _wheel(tmp_path / "second", project="second")
    target = _materialized_target(tmp_path)
    plan = installer.preflight_install(
        (_expected(first), _expected(second)),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    source_paths = {first.resolve(), second.resolve()}
    original_open = installer.os.open
    original_fdopen = installer.os.fdopen
    source_fds = []
    target_fds = []
    fdopen_count = 0

    class CloseAfterEffect:
        def __init__(self, wrapped) -> None:
            self.wrapped = wrapped

        @property
        def closed(self) -> bool:
            return self.wrapped.closed

        def close(self) -> None:
            self.wrapped.close()
            raise RuntimeError("injected first source close after effect")

        def __getattr__(self, name: str):
            return getattr(self.wrapped, name)

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        if not (dir_fd is None and Path(path) in source_paths):
            observed = Path(installer.os.readlink(
                f"/proc/self/fd/{descriptor}"
            ))
            if target.environment in (observed, *observed.parents):
                target_fds.append(descriptor)
        return descriptor

    def tracked_fdopen(descriptor: int, mode: str):
        nonlocal fdopen_count
        source = original_fdopen(descriptor, mode)
        fdopen_count += 1
        if fdopen_count > len(plan.wheels):
            source_fds.append(descriptor)
        if fdopen_count == len(plan.wheels) + 1:
            return CloseAfterEffect(source)
        return source

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "fdopen", tracked_fdopen)
    with pytest.raises(
        installer.I154WheelInstallError,
        match="committed install resource close failed count=1",
    ) as error:
        installer.apply_install_plan(plan)
    assert error.value.__cause__ is None
    assert "source:first:RuntimeError:injected first source close" in str(
        error.value
    )
    assert len(source_fds) == 2 and target_fds
    for descriptor in (*source_fds, *target_fds):
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF
    expected = {
        *(
            item.destination
            for wheel_plan in plan.wheels
            for item in wheel_plan.files
        ),
        *(item.destination for item in plan.generated_files),
    }
    assert expected and all(path.is_file() for path in expected)
    for wheel_plan in plan.wheels:
        for item in wheel_plan.files:
            raw = item.destination.read_bytes()
            assert len(raw) == item.installed_size
            assert hashlib.sha256(raw).hexdigest() == item.installed_sha256
    for item in plan.generated_files:
        assert item.destination.read_bytes() == item.payload
        assert stat.S_IMODE(item.destination.stat().st_mode) == item.mode
    assert not list(target.environment.glob(".i154-stage-*"))


def test_stage_close_after_effect_rolls_back_and_reopens_owned_stage(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(item.destination for item in plan.wheels[0].files),
        *(item.destination for item in plan.generated_files),
    }
    original_open = installer.os.open
    original_close = installer.os.close
    original_fdopen = installer.os.fdopen
    original_close_stage = installer._close_stage_fd
    source_fds = []
    stage_fds = []
    environment_fds = []
    fdopen_count = 0
    close_failed = False
    closing_owned_stage = False

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        if observed == target.environment:
            environment_fds.append(descriptor)
        return descriptor

    def tracked_fdopen(descriptor: int, mode: str):
        nonlocal fdopen_count
        source = original_fdopen(descriptor, mode)
        fdopen_count += 1
        if fdopen_count > len(plan.wheels):
            source_fds.append(descriptor)
        return source

    def close_stage_after_effect(descriptor: int) -> None:
        nonlocal close_failed
        if not close_failed and closing_owned_stage:
            close_failed = True
            original_close(descriptor)
            raise RuntimeError("injected stage close after effect")
        original_close(descriptor)

    def tracked_close_stage(reservation) -> None:
        nonlocal closing_owned_stage
        if reservation is not None and reservation.stage_fd >= 0:
            stage_fds.append(reservation.stage_fd)
        closing_owned_stage = True
        try:
            original_close_stage(reservation)
        finally:
            closing_owned_stage = False

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "fdopen", tracked_fdopen)
    monkeypatch.setattr(installer.os, "close", close_stage_after_effect)
    monkeypatch.setattr(installer, "_close_stage_fd", tracked_close_stage)
    with pytest.raises(RuntimeError, match="stage close after effect") as error:
        installer.apply_install_plan(plan)
    assert "committed install resource close" not in str(error.value)
    assert close_failed and len(stage_fds) == 2
    assert source_fds and environment_fds
    for descriptor in (*stage_fds, *source_fds, *environment_fds):
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF
    assert all(not path.exists() for path in destinations)
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))


def test_environment_close_after_effect_preserves_committed_install(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_environment_open = installer._open_environment_fd
    original_open = installer.os.open
    original_close = installer.os.close
    original_fdopen = installer.os.fdopen
    environment_fds = []
    source_fds = []
    stage_fds = []
    fdopen_count = 0
    close_failed = False

    def tracked_environment_open(scheme) -> int:
        descriptor = original_environment_open(scheme)
        environment_fds.append(descriptor)
        return descriptor

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        if (
            observed.parent == target.environment
            and observed.name.startswith(".i154-stage-")
        ):
            stage_fds.append(descriptor)
        return descriptor

    def tracked_fdopen(descriptor: int, mode: str):
        nonlocal fdopen_count
        source = original_fdopen(descriptor, mode)
        fdopen_count += 1
        if fdopen_count > len(plan.wheels):
            source_fds.append(descriptor)
        return source

    def close_environment_after_effect(descriptor: int) -> None:
        nonlocal close_failed
        if not close_failed and descriptor in environment_fds:
            close_failed = True
            original_close(descriptor)
            raise RuntimeError("injected environment close after effect")
        original_close(descriptor)

    monkeypatch.setattr(
        installer,
        "_open_environment_fd",
        tracked_environment_open,
    )
    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "fdopen", tracked_fdopen)
    monkeypatch.setattr(installer.os, "close", close_environment_after_effect)
    with pytest.raises(
        installer.I154WheelInstallError,
        match="committed install resource close failed count=1",
    ) as error:
        installer.apply_install_plan(plan)
    assert error.value.__cause__ is None
    assert "environment:RuntimeError:injected environment close" in str(
        error.value
    )
    assert close_failed and environment_fds and source_fds and stage_fds
    for descriptor in (*environment_fds, *source_fds, *stage_fds):
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF
    for wheel_plan in plan.wheels:
        for item in wheel_plan.files:
            raw = item.destination.read_bytes()
            assert len(raw) == item.installed_size
            assert hashlib.sha256(raw).hexdigest() == item.installed_sha256
    for item in plan.generated_files:
        assert item.destination.read_bytes() == item.payload
        assert stat.S_IMODE(item.destination.stat().st_mode) == item.mode
    assert not list(target.environment.glob(".i154-stage-*"))


def test_resource_closer_retains_unreleased_stage_fd(
    tmp_path: Path,
    monkeypatch,
) -> None:
    stage = tmp_path / ".i154-stage-direct"
    stage.mkdir(mode=0o700)
    descriptor = installer.os.open(
        stage,
        installer.os.O_RDONLY | installer.os.O_DIRECTORY,
    )
    observed = installer.os.fstat(descriptor)
    reservation = installer._StageReservation(
        stage.name,
        stage,
        True,
        False,
        observed.st_dev,
        observed.st_ino,
        descriptor,
    )
    original_close = installer.os.close

    def refuse_stage_close(candidate: int) -> None:
        if candidate == descriptor:
            raise RuntimeError("injected persistent stage close")
        original_close(candidate)

    monkeypatch.setattr(installer.os, "close", refuse_stage_close)
    try:
        count, details = installer._close_resources({}, reservation, -1)
        assert count == 3
        assert details == (
            "stage:RuntimeError:injected persistent stage close",
            "stage:retry:RuntimeError:injected persistent stage close",
            "stage:unreleased",
        )
        assert reservation.stage_fd == descriptor
        assert installer.os.fstat(descriptor).st_ino == observed.st_ino
    finally:
        original_close(descriptor)


def test_active_error_with_source_close_after_effect_is_exact_composite(
    tmp_path: Path,
    monkeypatch,
) -> None:
    first = _wheel(tmp_path / "first", project="first")
    second = _wheel(tmp_path / "second", project="second")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"active close sentinel\n")
    sentinel.chmod(0o600)
    plan = installer.preflight_install(
        (_expected(first), _expected(second)),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(
            item.destination
            for wheel_plan in plan.wheels
            for item in wheel_plan.files
        ),
        *(item.destination for item in plan.generated_files),
    }
    source_paths = {first.resolve(), second.resolve()}
    original_open = installer.os.open
    original_fdopen = installer.os.fdopen
    source_fds = []
    target_fds = []
    fdopen_count = 0
    original_error = RuntimeError("injected active publish failure")

    class CloseAfterEffect:
        def __init__(self, wrapped) -> None:
            self.wrapped = wrapped

        @property
        def closed(self) -> bool:
            return self.wrapped.closed

        def close(self) -> None:
            self.wrapped.close()
            raise RuntimeError("injected first source close after effect")

        def __getattr__(self, name: str):
            return getattr(self.wrapped, name)

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        if not (dir_fd is None and Path(path) in source_paths):
            observed = Path(installer.os.readlink(
                f"/proc/self/fd/{descriptor}"
            ))
            if target.environment in (observed, *observed.parents):
                target_fds.append(descriptor)
        return descriptor

    def tracked_fdopen(descriptor: int, mode: str):
        nonlocal fdopen_count
        source = original_fdopen(descriptor, mode)
        fdopen_count += 1
        if fdopen_count > len(plan.wheels):
            source_fds.append(descriptor)
        if fdopen_count == len(plan.wheels) + 1:
            return CloseAfterEffect(source)
        return source

    def fail_before_first_publish(seam: str, _path: Path) -> None:
        if seam == "before_publish:0":
            raise original_error

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "fdopen", tracked_fdopen)
    with pytest.raises(installer.I154WheelInstallError) as error:
        installer.apply_install_plan(plan, fail_before_first_publish)
    expected_message = (
        "i154 resource close failed during active failure count=1: "
        "source:first:RuntimeError:injected first source close after effect"
    )
    assert str(error.value) == expected_message
    assert error.value.__cause__ is original_error
    assert len(source_fds) == 2 and target_fds
    for descriptor in (*source_fds, *target_fds):
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF
    assert all(not path.exists() for path in destinations)
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))
    assert sentinel.read_bytes() == b"active close sentinel\n"
    assert stat.S_IMODE(sentinel.stat().st_mode) == 0o600


def test_active_error_with_persistent_source_close_retains_exact_owner(
    tmp_path: Path,
    monkeypatch,
) -> None:
    first = _wheel(tmp_path / "first", project="first")
    second = _wheel(tmp_path / "second", project="second")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"persistent close sentinel\n")
    sentinel.chmod(0o600)
    plan = installer.preflight_install(
        (_expected(first), _expected(second)),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(
            item.destination
            for wheel_plan in plan.wheels
            for item in wheel_plan.files
        ),
        *(item.destination for item in plan.generated_files),
    }
    source_paths = {first.resolve(), second.resolve()}
    original_open = installer.os.open
    original_fdopen = installer.os.fdopen
    source_fds = []
    target_fds = []
    first_identity = []
    first_real_closers = []
    real_close_calls = 0
    fdopen_count = 0
    original_error = RuntimeError("injected persistent active failure")

    class PersistentCloseFailure:
        def __init__(self, wrapped) -> None:
            self.wrapped = wrapped

        @property
        def closed(self) -> bool:
            return self.wrapped.closed

        def close(self) -> None:
            raise RuntimeError("injected persistent first source close")

        def __getattr__(self, name: str):
            return getattr(self.wrapped, name)

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        if not (dir_fd is None and Path(path) in source_paths):
            observed = Path(installer.os.readlink(
                f"/proc/self/fd/{descriptor}"
            ))
            if target.environment in (observed, *observed.parents):
                target_fds.append(descriptor)
        return descriptor

    def tracked_fdopen(descriptor: int, mode: str):
        nonlocal fdopen_count
        source = original_fdopen(descriptor, mode)
        fdopen_count += 1
        if fdopen_count > len(plan.wheels):
            source_fds.append(descriptor)
        if fdopen_count == len(plan.wheels) + 1:
            observed = installer.os.fstat(descriptor)
            first_identity.append((observed.st_dev, observed.st_ino))

            def close_first_source() -> None:
                nonlocal real_close_calls
                real_close_calls += 1
                source.close()

            first_real_closers.append(close_first_source)
            return PersistentCloseFailure(source)
        return source

    def fail_before_first_publish(seam: str, _path: Path) -> None:
        if seam == "before_publish:0":
            raise original_error

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "fdopen", tracked_fdopen)
    try:
        with pytest.raises(installer.I154WheelInstallError) as error:
            installer.apply_install_plan(plan, fail_before_first_publish)
        expected_message = (
            "i154 resource close failed during active failure count=3: "
            "source:first:RuntimeError:injected persistent first source close"
            " | source:first:retry:RuntimeError:injected persistent first "
            "source close | source:first:unreleased"
        )
        assert str(error.value) == expected_message
        assert error.value.__cause__ is original_error
        assert "committed install resource close" not in str(error.value)
        assert len(source_fds) == 2
        assert len(first_identity) == 1 and len(first_real_closers) == 1
        observed = installer.os.fstat(source_fds[0])
        assert (observed.st_dev, observed.st_ino) == first_identity[0]
        for descriptor in (source_fds[1], *target_fds):
            with pytest.raises(OSError) as descriptor_error:
                installer.os.fstat(descriptor)
            assert descriptor_error.value.errno == errno.EBADF
        assert all(not path.exists() for path in destinations)
        assert not target.purelib.exists()
        assert not list(target.environment.glob(".i154-stage-*"))
        assert sentinel.read_bytes() == b"persistent close sentinel\n"
        assert stat.S_IMODE(sentinel.stat().st_mode) == 0o600
    finally:
        if first_real_closers:
            first_real_closers[0]()
    assert real_close_calls == 1
    with pytest.raises(OSError) as closed_error:
        installer.os.fstat(source_fds[0])
    assert closed_error.value.errno == errno.EBADF


@pytest.mark.parametrize(
    "failure_mode",
    ("mkdir_before", "mkdir_after", "fchmod"),
)
def test_stage_reservation_failure_is_owned_and_removed(
    tmp_path: Path,
    monkeypatch,
    failure_mode: str,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"preserve\n")
    sentinel.chmod(0o600)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_open = installer.os.open
    original_mkdir = installer.os.mkdir
    original_fchmod = installer.os.fchmod
    environment_fds = []
    stage_fds = []

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        if dir_fd is None and Path(path) == target.environment:
            environment_fds.append(descriptor)
        elif (
            dir_fd is not None
            and type(path) is str
            and path.startswith(".i154-stage-")
        ):
            stage_fds.append(descriptor)
        return descriptor

    def failing_mkdir(path, mode=0o777, *, dir_fd=None):
        if (
            dir_fd is not None
            and type(path) is str
            and path.startswith(".i154-stage-")
        ):
            if failure_mode == "mkdir_after":
                original_mkdir(path, mode, dir_fd=dir_fd)
            if failure_mode in {"mkdir_before", "mkdir_after"}:
                raise RuntimeError(f"injected {failure_mode}")
        return original_mkdir(path, mode, dir_fd=dir_fd)

    def failing_fchmod(descriptor: int, mode: int) -> None:
        if failure_mode == "fchmod" and descriptor in stage_fds:
            raise RuntimeError("injected fchmod")
        original_fchmod(descriptor, mode)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "mkdir", failing_mkdir)
    monkeypatch.setattr(installer.os, "fchmod", failing_fchmod)
    with pytest.raises(RuntimeError, match="injected"):
        installer.apply_install_plan(plan)
    assert environment_fds
    assert bool(stage_fds) is (failure_mode != "mkdir_before")
    for descriptor in (*environment_fds, *stage_fds):
        with pytest.raises(OSError) as error:
            installer.os.fstat(descriptor)
        assert error.value.errno == errno.EBADF
    assert sentinel.read_bytes() == b"preserve\n"
    assert stat.S_IMODE(sentinel.stat().st_mode) == 0o600
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))


def test_stage_fchmod_swap_refuses_replacement_cleanup(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"preserve\n")
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_open = installer.os.open
    original_fchmod = installer.os.fchmod
    environment_fds = []
    stage_fds = []
    replacement_paths = []
    replacement_markers = []
    owned_paths = []

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        if dir_fd is None and Path(path) == target.environment:
            environment_fds.append(descriptor)
        elif (
            dir_fd is not None
            and type(path) is str
            and path.startswith(".i154-stage-")
        ):
            stage_fds.append(descriptor)
        return descriptor

    def swap_then_fail_fchmod(descriptor: int, mode: int) -> None:
        if descriptor in stage_fds:
            stage_path = Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
            bound_path = stage_path.with_name(f"{stage_path.name}.bound")
            stage_path.rename(bound_path)
            stage_path.mkdir(mode=0o711)
            marker = stage_path / "replacement-marker"
            marker.write_bytes(b"adversarial replacement\n")
            marker.chmod(0o640)
            replacement_paths.append(stage_path)
            replacement_markers.append(marker)
            owned_paths.append(bound_path)
            raise RuntimeError("injected swapped fchmod")
        original_fchmod(descriptor, mode)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "fchmod", swap_then_fail_fchmod)
    try:
        with pytest.raises(RuntimeError, match="injected swapped fchmod"):
            installer.apply_install_plan(plan)
        assert len(replacement_paths) == len(owned_paths) == 1
        assert replacement_paths[0].is_dir()
        assert stat.S_IMODE(replacement_paths[0].stat().st_mode) == 0o711
        assert replacement_markers[0].read_bytes() == b"adversarial replacement\n"
        assert stat.S_IMODE(replacement_markers[0].stat().st_mode) == 0o640
        assert not owned_paths[0].exists()
        assert sentinel.read_bytes() == b"preserve\n"
        assert not target.purelib.exists()
        for descriptor in (*environment_fds, *stage_fds):
            with pytest.raises(OSError) as error:
                installer.os.fstat(descriptor)
            assert error.value.errno == errno.EBADF
    finally:
        for marker in replacement_markers:
            marker.unlink()
        for path in replacement_paths:
            path.rmdir()


def test_synthetic_transaction_rolls_back_after_first_publish(
    tmp_path: Path,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"preserve\n")
    sentinel.chmod(0o600)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )

    def fail_after_first_publish(seam: str, _path: Path) -> None:
        if seam == "after_publish:0":
            raise RuntimeError("injected publish failure")

    with pytest.raises(RuntimeError, match="injected publish failure"):
        installer.apply_install_plan(plan, fail_after_first_publish)
    assert sentinel.read_bytes() == b"preserve\n"
    assert stat.S_IMODE(sentinel.stat().st_mode) == 0o600
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))


@pytest.mark.parametrize("position", ("first", "middle", "last"))
def test_after_publish_overlap_matrix_has_exact_pending_ownership(
    tmp_path: Path,
    monkeypatch,
    position: str,
) -> None:
    wheel = _wheel(tmp_path / "wheel", console_script=True)
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"overlap matrix sentinel\n")
    sentinel.chmod(0o600)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(item.destination for item in plan.wheels[0].files),
        *(item.destination for item in plan.generated_files),
    }
    ordered = sorted(
        destinations,
        key=lambda path: path.relative_to(target.environment).parts,
    )
    assert len(ordered) >= 5
    indexes = {"first": 0, "middle": len(ordered) // 2, "last": len(ordered) - 1}
    fail_index = indexes[position]
    forward_error = RuntimeError(f"injected overlap {position}")
    original_open = installer.os.open
    original_unlink = installer.os.unlink
    original_fsync = installer.os.fsync
    original_pending = installer._rollback_pending
    original_published = installer._rollback_published
    captured = []
    current_relative = None
    inside_pending = None
    pending_parent = None
    pending_events = []
    pending_outcomes = []
    published_outcomes = []
    current_target_unlinks = 0

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def fd_identity(descriptor: int) -> tuple[int, int]:
        observed = installer.os.fstat(descriptor)
        assert stat.S_ISDIR(observed.st_mode)
        return observed.st_dev, observed.st_ino

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = fd_path(descriptor)
        if (
            (dir_fd is None and Path(path) == wheel.resolve())
            or (
                observed is not None
                and target.environment in (observed, *observed.parents)
            )
        ):
            captured.append(descriptor)
        return descriptor

    def tracked_unlink(path, *, dir_fd=None) -> None:
        nonlocal current_target_unlinks, pending_parent
        parent = fd_path(dir_fd) if dir_fd is not None else None
        candidate = parent / str(path) if parent is not None else None
        relative = None
        if candidate is not None:
            try:
                relative = candidate.relative_to(target.environment).parts
            except ValueError:
                pass
        if relative == current_relative and ".i154-stage-" not in str(parent):
            current_target_unlinks += 1
        original_unlink(path, dir_fd=dir_fd)
        if inside_pending == relative:
            pending_parent = fd_identity(dir_fd)
            pending_events.append(("unlink", relative, pending_parent))

    def tracked_fsync(descriptor: int) -> None:
        if inside_pending is None:
            original_fsync(descriptor)
            return
        identity = fd_identity(descriptor)
        if identity == pending_parent:
            pending_events.append(("fsync", inside_pending, identity))
        original_fsync(descriptor)

    def tracked_pending(item, environment_fd):
        nonlocal inside_pending
        inside_pending = item.relative
        try:
            outcome = original_pending(item, environment_fd)
        finally:
            inside_pending = None
        pending_outcomes.append((item.relative, outcome))
        return outcome

    def tracked_published(item, environment_fd):
        outcome = original_published(item, environment_fd)
        published_outcomes.append((item.relative, outcome))
        return outcome

    def fail_at_position(seam: str, _path: Path) -> None:
        nonlocal current_relative
        if seam == f"after_publish:{fail_index}":
            assert all(path.is_file() for path in ordered[: fail_index + 1])
            assert all(not path.exists() for path in ordered[fail_index + 1 :])
            current_relative = ordered[fail_index].relative_to(
                target.environment
            ).parts
            raise forward_error

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "unlink", tracked_unlink)
    monkeypatch.setattr(installer.os, "fsync", tracked_fsync)
    monkeypatch.setattr(installer, "_rollback_pending", tracked_pending)
    monkeypatch.setattr(installer, "_rollback_published", tracked_published)
    with pytest.raises(RuntimeError) as error:
        installer.apply_install_plan(plan, fail_at_position)
    assert error.value is forward_error
    expected_relatives = [
        path.relative_to(target.environment).parts
        for path in ordered[: fail_index + 1]
    ]
    assert pending_outcomes == [(expected_relatives[-1], "exact_removed")]
    assert published_outcomes == [
        (expected_relatives[-1], "absent"),
        *(
            (relative, "exact_removed")
            for relative in reversed(expected_relatives[:-1])
        ),
    ]
    assert [event[0] for event in pending_events] == ["unlink", "fsync"]
    assert all(event[1] == expected_relatives[-1] for event in pending_events)
    assert pending_events[0][2] == pending_events[1][2]
    assert current_target_unlinks == 1
    assert all(not path.exists() for path in destinations)
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))
    assert sentinel.read_bytes() == b"overlap matrix sentinel\n"
    assert stat.S_IMODE(sentinel.stat().st_mode) == 0o600
    for descriptor in captured:
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF


def test_destination_parent_symlink_swap_is_confined(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    target.purelib.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "sentinel"
    sentinel.write_bytes(b"outside remains exact\n")
    sentinel.chmod(0o600)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    directory_fds = []
    original_open = installer.os.open
    swapped = []

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        if flags & installer.os.O_DIRECTORY:
            directory_fds.append(descriptor)
        return descriptor

    def swap_parent(seam: str, destination: Path) -> None:
        if seam != "before_publish:0":
            return
        parent = destination.parent
        parent.rmdir()
        parent.symlink_to(outside, target_is_directory=True)
        swapped.append(parent)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    try:
        with pytest.raises(
            installer.I154WheelInstallError,
            match="rooted directory open",
        ):
            installer.apply_install_plan(plan, swap_parent)
        assert len(swapped) == 1
        assert swapped[0].is_symlink()
        assert sentinel.read_bytes() == b"outside remains exact\n"
        assert stat.S_IMODE(sentinel.stat().st_mode) == 0o600
        assert list(outside.iterdir()) == [sentinel]
        assert not list(target.environment.glob(".i154-stage-*"))
        for descriptor in directory_fds:
            with pytest.raises(OSError) as error:
                installer.os.fstat(descriptor)
            assert error.value.errno == errno.EBADF
    finally:
        for path in swapped:
            path.unlink()


@pytest.mark.parametrize(
    "failure_mode",
    (
        "mkdir_after",
        "post_mkdir_stat",
        "child_open",
        "child_fstat",
        "fchmod",
    ),
)
def test_destination_parent_creation_failure_rolls_back_owned_directory(
    tmp_path: Path,
    monkeypatch,
    failure_mode: str,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"preexisting bytes\n")
    sentinel.chmod(0o600)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_mkdir = installer.os.mkdir
    original_open = installer.os.open
    original_stat = installer.os.stat
    original_fstat = installer.os.fstat
    original_fchmod = installer.os.fchmod
    directory_fds = []
    made_lib = False
    open_failed = False
    stat_failed = False
    fstat_failed = False

    def is_target_environment(descriptor: int | None) -> bool:
        if descriptor is None:
            return False
        try:
            return Path(installer.os.readlink(
                f"/proc/self/fd/{descriptor}"
            )) == target.environment
        except OSError:
            return False

    def failing_mkdir(path, mode=0o777, *, dir_fd=None):
        nonlocal made_lib
        result = original_mkdir(path, mode, dir_fd=dir_fd)
        if path == "lib" and is_target_environment(dir_fd):
            made_lib = True
            if failure_mode == "mkdir_after":
                raise RuntimeError("injected destination mkdir after effect")
        return result

    def failing_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal open_failed
        if (
            failure_mode == "child_open"
            and made_lib
            and not open_failed
            and path == "lib"
            and flags & installer.os.O_DIRECTORY
            and is_target_environment(dir_fd)
        ):
            open_failed = True
            raise OSError(errno.EIO, "injected destination child open")
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        if flags & installer.os.O_DIRECTORY:
            directory_fds.append(descriptor)
        return descriptor

    def failing_stat(path, *, dir_fd=None, follow_symlinks=True):
        nonlocal stat_failed
        if (
            failure_mode == "post_mkdir_stat"
            and made_lib
            and not stat_failed
            and path == "lib"
            and is_target_environment(dir_fd)
            and follow_symlinks is False
        ):
            stat_failed = True
            raise RuntimeError("injected post-mkdir stat")
        return original_stat(
            path,
            dir_fd=dir_fd,
            follow_symlinks=follow_symlinks,
        )

    def failing_fstat(descriptor: int):
        nonlocal fstat_failed
        try:
            path = Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            path = None
        if (
            failure_mode == "child_fstat"
            and made_lib
            and not fstat_failed
            and path == target.environment / "lib"
        ):
            fstat_failed = True
            raise RuntimeError("injected child fstat")
        return original_fstat(descriptor)

    def failing_fchmod(descriptor: int, mode: int) -> None:
        path = Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        if failure_mode == "fchmod" and path == target.environment / "lib":
            raise RuntimeError("injected destination fchmod")
        original_fchmod(descriptor, mode)

    monkeypatch.setattr(installer.os, "mkdir", failing_mkdir)
    monkeypatch.setattr(installer.os, "open", failing_open)
    monkeypatch.setattr(installer.os, "stat", failing_stat)
    monkeypatch.setattr(installer.os, "fstat", failing_fstat)
    monkeypatch.setattr(installer.os, "fchmod", failing_fchmod)
    error = RuntimeError if failure_mode != "child_open" else (
        installer.I154WheelInstallError
    )
    match = {
        "mkdir_after": "mkdir after effect",
        "post_mkdir_stat": "post-mkdir stat",
        "child_open": "rooted directory create",
        "child_fstat": "child fstat",
        "fchmod": "destination fchmod",
    }[failure_mode]
    with pytest.raises(error, match=match):
        installer.apply_install_plan(plan)
    assert made_lib
    assert not (target.environment / "lib").exists()
    assert sentinel.read_bytes() == b"preexisting bytes\n"
    assert stat.S_IMODE(sentinel.stat().st_mode) == 0o600
    assert not list(target.environment.glob(".i154-stage-*"))
    for descriptor in directory_fds:
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF


def test_destination_parent_fileexists_race_is_not_owned(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_mkdir = installer.os.mkdir
    raced = target.environment / "lib"
    marker = raced / "attacker-marker"

    def is_target_environment(descriptor: int | None) -> bool:
        if descriptor is None:
            return False
        try:
            return Path(installer.os.readlink(
                f"/proc/self/fd/{descriptor}"
            )) == target.environment
        except OSError:
            return False

    def raced_mkdir(path, mode=0o777, *, dir_fd=None):
        if path == "lib" and is_target_environment(dir_fd):
            original_mkdir(path, 0o711, dir_fd=dir_fd)
            marker.write_bytes(b"attacker bytes\n")
            raise FileExistsError(errno.EEXIST, "injected mkdir race")
        return original_mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(installer.os, "mkdir", raced_mkdir)
    try:
        with pytest.raises(
            installer.I154WheelInstallError,
            match="create race",
        ):
            installer.apply_install_plan(plan)
        assert raced.is_dir()
        assert stat.S_IMODE(raced.stat().st_mode) == 0o711
        assert marker.read_bytes() == b"attacker bytes\n"
        assert not list(target.environment.glob(".i154-stage-*"))
    finally:
        marker.unlink()
        raced.rmdir()


def test_destination_parent_after_open_seam_closes_owned_fd(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"preserve exact\n")
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_open = installer.os.open
    captured = []

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        if path == "lib" and flags & installer.os.O_DIRECTORY:
            observed = Path(installer.os.readlink(
                f"/proc/self/fd/{descriptor}"
            ))
            if observed == target.environment / "lib":
                captured.append(descriptor)
        return descriptor

    def fail_after_open(seam: str, _path: Path) -> None:
        if seam == "after_destination_parent_open:lib":
            raise RuntimeError("injected after destination child open")

    monkeypatch.setattr(installer.os, "open", tracked_open)
    with pytest.raises(RuntimeError, match="after destination child open"):
        installer.apply_install_plan(plan, fail_after_open)
    assert len(captured) == 2
    for descriptor in captured:
        with pytest.raises(OSError) as error:
            installer.os.fstat(descriptor)
        assert error.value.errno == errno.EBADF
    assert not (target.environment / "lib").exists()
    assert sentinel.read_bytes() == b"preserve exact\n"
    assert not list(target.environment.glob(".i154-stage-*"))


def test_stage_child_symlink_is_unlinked_without_following(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    outside = tmp_path / "outside-stage"
    outside.mkdir(mode=0o711)
    sentinel = outside / "sentinel"
    sentinel.write_bytes(b"outside stage bytes\n")
    sentinel.chmod(0o640)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_open = installer.os.open
    directory_fds = []

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        if flags & installer.os.O_DIRECTORY:
            directory_fds.append(descriptor)
        return descriptor

    def insert_symlink(seam: str, stage: Path) -> None:
        if seam == "after_stage_directory":
            (stage / "lib").symlink_to(outside, target_is_directory=True)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    with pytest.raises(
        installer.I154WheelInstallError,
        match="rooted directory open",
    ):
        installer.apply_install_plan(plan, insert_symlink)
    assert sentinel.read_bytes() == b"outside stage bytes\n"
    assert stat.S_IMODE(sentinel.stat().st_mode) == 0o640
    assert stat.S_IMODE(outside.stat().st_mode) == 0o711
    assert list(outside.iterdir()) == [sentinel]
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))
    for descriptor in directory_fds:
        with pytest.raises(OSError) as error:
            installer.os.fstat(descriptor)
        assert error.value.errno == errno.EBADF


@pytest.mark.parametrize("failure_mode", ("write", "fchmod", "verify_reopen"))
def test_stage_file_failure_closes_parent_and_removes_stage(
    tmp_path: Path,
    monkeypatch,
    failure_mode: str,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"target sentinel\n")
    sentinel.chmod(0o600)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_open = installer.os.open
    original_write = installer.os.write
    original_fchmod = installer.os.fchmod
    captured = []
    injected = False

    def stage_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal injected
        if (
            failure_mode == "verify_reopen"
            and not injected
            and dir_fd is not None
            and flags & installer.os.O_ACCMODE == installer.os.O_RDONLY
            and not flags & installer.os.O_DIRECTORY
            and ".i154-stage-" in str(stage_path(dir_fd))
        ):
            injected = True
            raise RuntimeError("injected stage verify reopen")
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed_path = stage_path(descriptor)
        if observed_path is not None and ".i154-stage-" in str(observed_path):
            captured.append(descriptor)
        return descriptor

    def failing_write(descriptor: int, payload: bytes) -> int:
        nonlocal injected
        if (
            failure_mode == "write"
            and not injected
            and ".i154-stage-" in str(stage_path(descriptor))
        ):
            injected = True
            raise RuntimeError("injected stage write")
        return original_write(descriptor, payload)

    def failing_fchmod(descriptor: int, mode: int) -> None:
        nonlocal injected
        observed = installer.os.fstat(descriptor)
        if (
            failure_mode == "fchmod"
            and not injected
            and stat.S_ISREG(observed.st_mode)
            and ".i154-stage-" in str(stage_path(descriptor))
        ):
            injected = True
            raise RuntimeError("injected stage fchmod")
        original_fchmod(descriptor, mode)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "write", failing_write)
    monkeypatch.setattr(installer.os, "fchmod", failing_fchmod)
    expected_error = f"injected stage {failure_mode.split('_')[0]}"
    with pytest.raises(RuntimeError, match=expected_error):
        installer.apply_install_plan(plan)
    assert injected
    assert sentinel.read_bytes() == b"target sentinel\n"
    assert stat.S_IMODE(sentinel.stat().st_mode) == 0o600
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))
    for descriptor in captured:
        with pytest.raises(OSError) as error:
            installer.os.fstat(descriptor)
        assert error.value.errno == errno.EBADF


def test_generated_stage_write_closes_parent_and_removes_stage(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel", console_script=True)
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"generated sentinel\n")
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_open = installer.os.open
    original_write = installer.os.write
    captured = []
    generated_active = False
    injected = False

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = fd_path(descriptor)
        if observed is not None and ".i154-stage-" in str(observed):
            captured.append(descriptor)
        return descriptor

    def fail_generated_write(descriptor: int, payload: bytes) -> int:
        nonlocal injected
        if (
            generated_active
            and not injected
            and ".i154-stage-" in str(fd_path(descriptor))
        ):
            injected = True
            raise RuntimeError("injected generated stage write")
        return original_write(descriptor, payload)

    def mark_generated(seam: str, _path: Path) -> None:
        nonlocal generated_active
        if seam == "before_stage_generated":
            generated_active = True

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "write", fail_generated_write)
    with pytest.raises(RuntimeError, match="injected generated stage write"):
        installer.apply_install_plan(plan, mark_generated)
    assert generated_active and injected
    assert sentinel.read_bytes() == b"generated sentinel\n"
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))
    for descriptor in captured:
        with pytest.raises(OSError) as error:
            installer.os.fstat(descriptor)
        assert error.value.errno == errno.EBADF


@pytest.mark.parametrize("position", ("first", "middle", "last"))
def test_after_finalize_item_matrix_reads_exact_prefix(
    tmp_path: Path,
    monkeypatch,
    position: str,
) -> None:
    wheel = _wheel(tmp_path / "wheel", console_script=True)
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"finalize matrix sentinel\n")
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    finalize_paths = [
        *(item.destination for item in plan.wheels[0].files),
        *(item.destination for item in plan.generated_files),
    ]
    assert len(finalize_paths) >= 5
    finalize_relatives = [
        path.relative_to(target.environment).parts for path in finalize_paths
    ]
    publication_relatives = sorted(finalize_relatives)
    indexes = {
        "first": 0,
        "middle": len(finalize_paths) // 2,
        "last": len(finalize_paths) - 1,
    }
    fail_index = indexes[position]
    forward_error = RuntimeError(f"injected finalize {position}")
    original_open = installer.os.open
    original_read = installer.os.read
    original_unlink = installer.os.unlink
    original_fsync = installer.os.fsync
    original_verify = installer._verify_published_file
    original_pending = installer._rollback_pending
    original_published = installer._rollback_published
    captured = []
    verified = []
    read_counts = {relative: 0 for relative in finalize_relatives}
    pending_calls = 0
    published_outcomes = []
    rollback_events = []
    unlink_counts = {relative: 0 for relative in publication_relatives}
    inside_verify = None
    inside_published = None
    published_parent = None

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def fd_identity(descriptor: int) -> tuple[int, int]:
        observed = installer.os.fstat(descriptor)
        assert stat.S_ISDIR(observed.st_mode)
        return observed.st_dev, observed.st_ino

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = fd_path(descriptor)
        if (
            (dir_fd is None and Path(path) == wheel.resolve())
            or (
                observed is not None
                and target.environment in (observed, *observed.parents)
            )
        ):
            captured.append(descriptor)
        return descriptor

    def tracked_read(descriptor: int, size: int) -> bytes:
        if inside_verify is not None:
            read_counts[inside_verify] += 1
        return original_read(descriptor, size)

    def tracked_verify(item, published, environment_fd) -> None:
        nonlocal inside_verify
        inside_verify = item.destination_relative
        verified.append(inside_verify)
        try:
            original_verify(item, published, environment_fd)
        finally:
            inside_verify = None

    def tracked_pending(item, environment_fd):
        nonlocal pending_calls
        pending_calls += 1
        return original_pending(item, environment_fd)

    def tracked_unlink(path, *, dir_fd=None) -> None:
        nonlocal published_parent
        original_unlink(path, dir_fd=dir_fd)
        if inside_published is not None:
            published_parent = fd_identity(dir_fd)
            unlink_counts[inside_published] += 1
            rollback_events.append(
                ("unlink", inside_published, published_parent)
            )

    def tracked_fsync(descriptor: int) -> None:
        if inside_published is not None:
            identity = fd_identity(descriptor)
            if identity == published_parent:
                rollback_events.append(
                    ("fsync", inside_published, identity)
                )
        original_fsync(descriptor)

    def tracked_published(item, environment_fd):
        nonlocal inside_published, published_parent
        inside_published = item.relative
        published_parent = None
        try:
            outcome = original_published(item, environment_fd)
        finally:
            inside_published = None
        published_outcomes.append((item.relative, outcome))
        return outcome

    def fail_after_item(seam: str, _path: Path) -> None:
        if seam == f"after_finalize_item:{fail_index}":
            prefix = finalize_relatives[: fail_index + 1]
            suffix = finalize_relatives[fail_index + 1 :]
            assert verified == prefix
            assert all(0 < read_counts[item] <= 2 for item in prefix)
            assert all(read_counts[item] == 0 for item in suffix)
            assert all(path.is_file() for path in finalize_paths)
            raise forward_error

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "unlink", tracked_unlink)
    monkeypatch.setattr(installer.os, "fsync", tracked_fsync)
    monkeypatch.setattr(installer, "_verify_published_file", tracked_verify)
    monkeypatch.setattr(installer, "_rollback_pending", tracked_pending)
    monkeypatch.setattr(installer, "_rollback_published", tracked_published)
    with pytest.raises(RuntimeError) as error:
        installer.apply_install_plan(plan, fail_after_item)
    assert error.value is forward_error
    prefix = finalize_relatives[: fail_index + 1]
    suffix = finalize_relatives[fail_index + 1 :]
    assert verified == prefix
    assert all(0 < read_counts[item] <= 2 for item in prefix)
    assert all(read_counts[item] == 0 for item in suffix)
    assert pending_calls == 0
    assert published_outcomes == [
        (relative, "exact_removed")
        for relative in reversed(publication_relatives)
    ]
    assert all(unlink_counts[relative] == 1 for relative in publication_relatives)
    assert len(rollback_events) == 2 * len(publication_relatives)
    for mutation, durable in zip(
        rollback_events[::2],
        rollback_events[1::2],
        strict=True,
    ):
        assert mutation[:2] == ("unlink", durable[1])
        assert durable[0] == "fsync" and mutation[2] == durable[2]
    assert all(not path.exists() for path in finalize_paths)
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))
    assert sentinel.read_bytes() == b"finalize matrix sentinel\n"
    for descriptor in captured:
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF


def test_finalize_refuses_regular_inode_replacement_before_read(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    dist_info = target.purelib / "demo-1.0.dist-info"
    dist_info.mkdir(parents=True)
    victim = dist_info / "INSTALLER"
    replacement = b"X" * len(installer.INSTALLER_BYTES)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(item.destination for wheel_plan in plan.wheels for item in wheel_plan.files),
        *(item.destination for item in plan.generated_files),
    }
    original_open = installer.os.open
    original_read = installer.os.read
    captured = []
    attacker_identity = None
    attacker_reads = 0

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = fd_path(descriptor)
        if observed is not None and target.environment in observed.parents:
            captured.append(descriptor)
        return descriptor

    def tracked_read(descriptor: int, size: int) -> bytes:
        nonlocal attacker_reads
        observed = installer.os.fstat(descriptor)
        if attacker_identity == (observed.st_dev, observed.st_ino):
            attacker_reads += 1
        return original_read(descriptor, size)

    def replace_before_finalize(seam: str, _path: Path) -> None:
        nonlocal attacker_identity
        if seam != "before_finalize":
            return
        victim.unlink()
        victim.write_bytes(replacement)
        victim.chmod(0o644)
        observed = victim.stat()
        attacker_identity = (observed.st_dev, observed.st_ino)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    with pytest.raises(
        installer.I154WheelInstallError,
        match="pre-read verification",
    ):
        installer.apply_install_plan(plan, replace_before_finalize)
    assert attacker_identity is not None
    assert attacker_reads == 0
    for descriptor in captured:
        with pytest.raises(OSError) as error:
            installer.os.fstat(descriptor)
        assert error.value.errno == errno.EBADF
    assert victim.read_bytes() == replacement
    assert stat.S_IMODE(victim.stat().st_mode) == 0o644
    assert all(not path.exists() for path in destinations - {victim})
    assert not (target.purelib / "demo").exists()
    assert not list(target.environment.glob(".i154-stage-*"))


def test_finalize_refuses_symlink_replacement_without_outside_io(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    dist_info = target.purelib / "demo-1.0.dist-info"
    dist_info.mkdir(parents=True)
    victim = dist_info / "INSTALLER"
    outside = tmp_path / "outside-finalize"
    outside.mkdir(mode=0o711)
    sentinel = outside / "sentinel"
    sentinel.write_bytes(b"outside finalize exact\n")
    sentinel.chmod(0o640)
    sentinel_stat = sentinel.stat()
    sentinel_identity = (sentinel_stat.st_dev, sentinel_stat.st_ino)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(
            item.destination
            for wheel_plan in plan.wheels
            for item in wheel_plan.files
        ),
        *(item.destination for item in plan.generated_files),
    }
    original_open = installer.os.open
    original_read = installer.os.read
    original_write = installer.os.write
    captured = []
    outside_opens = 0
    outside_reads = 0
    outside_writes = 0

    def fd_identity(descriptor: int) -> tuple[int, int] | None:
        try:
            observed = installer.os.fstat(descriptor)
        except OSError:
            return None
        return observed.st_dev, observed.st_ino

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal outside_opens
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        if fd_identity(descriptor) == sentinel_identity:
            outside_opens += 1
        observed = fd_path(descriptor)
        if observed is not None and target.environment in observed.parents:
            captured.append(descriptor)
        return descriptor

    def tracked_read(descriptor: int, size: int) -> bytes:
        nonlocal outside_reads
        if fd_identity(descriptor) == sentinel_identity:
            outside_reads += 1
        return original_read(descriptor, size)

    def tracked_write(descriptor: int, payload: bytes) -> int:
        nonlocal outside_writes
        if fd_identity(descriptor) == sentinel_identity:
            outside_writes += 1
        return original_write(descriptor, payload)

    def replace_before_finalize(seam: str, _path: Path) -> None:
        if seam == "before_finalize":
            victim.unlink()
            victim.symlink_to(sentinel)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    with pytest.raises(
        installer.I154WheelInstallError,
        match="staged file reopen",
    ):
        installer.apply_install_plan(plan, replace_before_finalize)
    assert (outside_opens, outside_reads, outside_writes) == (0, 0, 0)
    for descriptor in captured:
        with pytest.raises(OSError) as error:
            installer.os.fstat(descriptor)
        assert error.value.errno == errno.EBADF
    assert victim.is_symlink()
    assert victim.readlink() == sentinel
    assert sentinel.read_bytes() == b"outside finalize exact\n"
    final_sentinel = sentinel.stat()
    assert (final_sentinel.st_dev, final_sentinel.st_ino) == sentinel_identity
    assert final_sentinel.st_nlink == sentinel_stat.st_nlink
    assert stat.S_IMODE(final_sentinel.st_mode) == 0o640
    assert stat.S_IMODE(outside.stat().st_mode) == 0o711
    assert list(outside.iterdir()) == [sentinel]
    assert all(not path.exists() for path in destinations - {victim})
    assert not (target.purelib / "demo").exists()
    assert not list(target.environment.glob(".i154-stage-*"))


def test_link_after_effect_error_rolls_back_exact_target(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"link sentinel\n")
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(
            item.destination
            for wheel_plan in plan.wheels
            for item in wheel_plan.files
        ),
        *(item.destination for item in plan.generated_files),
    }
    original_link = installer.os.link
    original_open = installer.os.open
    original_pending = installer._PendingPublication
    captured = []
    injected = False
    pending_entered = False

    def tracked_pending(*args, **kwargs):
        nonlocal pending_entered
        pending_entered = True
        return original_pending(*args, **kwargs)

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        try:
            observed = Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            observed = None
        if observed is not None and target.environment in observed.parents:
            captured.append(descriptor)
        return descriptor

    def link_then_raise(
        source,
        target_name,
        *,
        src_dir_fd=None,
        dst_dir_fd=None,
        follow_symlinks=True,
    ) -> None:
        nonlocal injected
        assert pending_entered
        original_link(
            source,
            target_name,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=follow_symlinks,
        )
        if not injected:
            injected = True
            raise RuntimeError("injected link after effect")

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "link", link_then_raise)
    monkeypatch.setattr(installer, "_PendingPublication", tracked_pending)
    with pytest.raises(RuntimeError, match="injected link after effect"):
        installer.apply_install_plan(plan)
    assert pending_entered and injected
    for descriptor in captured:
        with pytest.raises(OSError) as error:
            installer.os.fstat(descriptor)
        assert error.value.errno == errno.EBADF
    assert sentinel.read_bytes() == b"link sentinel\n"
    assert all(not path.exists() for path in destinations)
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))


@pytest.mark.parametrize(
    "failure_seam",
    ("after_link_before_return", "after_return_before_append"),
)
def test_pending_publication_spans_return_and_append_windows(
    tmp_path: Path,
    monkeypatch,
    failure_seam: str,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"pending sentinel\n")
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(
            item.destination
            for wheel_plan in plan.wheels
            for item in wheel_plan.files
        ),
        *(item.destination for item in plan.generated_files),
    }
    original_open = installer.os.open
    captured = []

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        try:
            observed = Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            observed = None
        if observed is not None and target.environment in observed.parents:
            captured.append(descriptor)
        return descriptor

    def fail_window(seam: str, _path: Path) -> None:
        if seam == failure_seam:
            raise RuntimeError(f"injected {failure_seam}")

    monkeypatch.setattr(installer.os, "open", tracked_open)
    with pytest.raises(RuntimeError, match=f"injected {failure_seam}"):
        installer.apply_install_plan(plan, fail_window)
    for descriptor in captured:
        with pytest.raises(OSError) as error:
            installer.os.fstat(descriptor)
        assert error.value.errno == errno.EBADF
    assert sentinel.read_bytes() == b"pending sentinel\n"
    assert all(not path.exists() for path in destinations)
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))


def test_pending_probe_failure_does_not_short_circuit_cleanup(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    (target.purelib / "demo-1.0.dist-info").mkdir(parents=True)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"composite sentinel\n")
    outside = tmp_path / "pending-outside"
    outside.mkdir(mode=0o711)
    outside_sentinel = outside / "sentinel"
    outside_sentinel.write_bytes(b"outside pending exact\n")
    outside_sentinel.chmod(0o640)
    outside_stat = outside_sentinel.stat()
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_open = installer.os.open
    original_rollback_pending = installer._rollback_pending
    captured = []
    returned = []
    probe_failed = False

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        try:
            observed = Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            observed = None
        if observed is not None and target.environment in observed.parents:
            captured.append(descriptor)
        return descriptor

    def fail_second_return(seam: str, path: Path) -> None:
        if seam != "after_return_before_append":
            return
        returned.append(path)
        if len(returned) == 2:
            raise RuntimeError("injected second return window")

    def fail_pending_probe(item, environment_fd):
        nonlocal probe_failed
        if not probe_failed:
            probe_failed = True
            raise RuntimeError("injected pending probe")
        return original_rollback_pending(item, environment_fd)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer, "_rollback_pending", fail_pending_probe)
    try:
        with pytest.raises(
            installer.I154WheelInstallError,
            match="composite rollback failed",
        ) as error:
            installer.apply_install_plan(plan, fail_second_return)
        assert isinstance(error.value.__cause__, RuntimeError)
        assert str(error.value.__cause__) == "injected second return window"
        assert "injected pending probe" in str(error.value)
        assert probe_failed and len(returned) == 2
        for descriptor in captured:
            with pytest.raises(OSError) as descriptor_error:
                installer.os.fstat(descriptor)
            assert descriptor_error.value.errno == errno.EBADF
        assert not returned[0].exists()
        assert returned[1].is_file()
        assert sentinel.read_bytes() == b"composite sentinel\n"
        final_outside = outside_sentinel.stat()
        assert outside_sentinel.read_bytes() == b"outside pending exact\n"
        assert (final_outside.st_dev, final_outside.st_ino) == (
            outside_stat.st_dev,
            outside_stat.st_ino,
        )
        assert final_outside.st_nlink == outside_stat.st_nlink
        assert stat.S_IMODE(final_outside.st_mode) == 0o640
        assert stat.S_IMODE(outside.stat().st_mode) == 0o711
        assert list(outside.iterdir()) == [outside_sentinel]
        assert not list(target.environment.glob(".i154-stage-*"))
    finally:
        if len(returned) >= 2:
            returned[1].unlink(missing_ok=True)


def test_pending_rollback_fsync_failure_continues_all_phases(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"rollback fsync sentinel\n")
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(
            item.destination
            for wheel_plan in plan.wheels
            for item in wheel_plan.files
        ),
        *(item.destination for item in plan.generated_files),
    }
    original_open = installer.os.open
    original_unlink = installer.os.unlink
    original_rmdir = installer.os.rmdir
    original_fsync = installer.os.fsync
    original_rollback_pending = installer._rollback_pending
    captured = []
    returned = []
    rollback_active = False
    fsync_failed = False
    events = []
    pending_mutation_identity = None

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def fd_identity(descriptor: int) -> tuple[int, int]:
        observed = installer.os.fstat(descriptor)
        assert stat.S_ISDIR(observed.st_mode)
        return observed.st_dev, observed.st_ino

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = fd_path(descriptor)
        if observed is not None and target.environment in observed.parents:
            captured.append(descriptor)
        return descriptor

    def tracked_unlink(path, *, dir_fd=None) -> None:
        nonlocal pending_mutation_identity
        original_unlink(path, dir_fd=dir_fd)
        parent = fd_path(dir_fd) if dir_fd is not None else None
        if rollback_active and parent is not None and ".i154-stage-" not in str(parent):
            pending_mutation_identity = fd_identity(dir_fd)
            events.append(("mutation", pending_mutation_identity, "unlink"))

    def tracked_rmdir(path, *, dir_fd=None) -> None:
        nonlocal pending_mutation_identity
        original_rmdir(path, dir_fd=dir_fd)
        parent = fd_path(dir_fd) if dir_fd is not None else None
        if (
            rollback_active
            and parent is not None
            and ".i154-stage-" not in str(parent)
            and not str(path).startswith(".i154-stage-")
        ):
            pending_mutation_identity = fd_identity(dir_fd)
            events.append(("mutation", pending_mutation_identity, "rmdir"))

    def tracked_fsync(descriptor: int) -> None:
        nonlocal fsync_failed, pending_mutation_identity
        if not rollback_active:
            original_fsync(descriptor)
            return
        observed = installer.os.fstat(descriptor)
        if not stat.S_ISDIR(observed.st_mode):
            original_fsync(descriptor)
            return
        parent = fd_path(descriptor)
        identity = observed.st_dev, observed.st_ino
        if (
            rollback_active
            and parent is not None
            and pending_mutation_identity == identity
        ):
            original_fsync(descriptor)
            events.append(("fsync", identity, "directory"))
            pending_mutation_identity = None
            if not fsync_failed:
                fsync_failed = True
                raise RuntimeError("injected pending rollback fsync")
            return
        original_fsync(descriptor)

    def fail_second_return(seam: str, path: Path) -> None:
        if seam == "after_return_before_append":
            returned.append(path)
            if len(returned) == 2:
                raise RuntimeError("injected rollback fsync origin")

    def mark_pending_rollback(item, environment_fd):
        nonlocal rollback_active
        rollback_active = True
        return original_rollback_pending(item, environment_fd)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "unlink", tracked_unlink)
    monkeypatch.setattr(installer.os, "rmdir", tracked_rmdir)
    monkeypatch.setattr(installer.os, "fsync", tracked_fsync)
    monkeypatch.setattr(installer, "_rollback_pending", mark_pending_rollback)
    with pytest.raises(
        installer.I154WheelInstallError,
        match="composite rollback failed",
    ) as error:
        installer.apply_install_plan(plan, fail_second_return)
    assert isinstance(error.value.__cause__, RuntimeError)
    assert str(error.value.__cause__) == "injected rollback fsync origin"
    assert "pending:" in str(error.value)
    assert "injected pending rollback fsync" in str(error.value)
    assert fsync_failed and len(returned) == 2
    assert events and len(events) % 2 == 0
    for mutation, durable in zip(events[::2], events[1::2], strict=True):
        assert mutation[0] == "mutation"
        assert durable[0] == "fsync"
        assert mutation[1] == durable[1]
    for descriptor in captured:
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF
    assert sentinel.read_bytes() == b"rollback fsync sentinel\n"
    assert all(not path.exists() for path in destinations)
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))


def test_pending_unlink_after_effect_is_durable_and_cleanup_continues(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"pending unlink sentinel\n")
    sentinel.chmod(0o600)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(item.destination for item in plan.wheels[0].files),
        *(item.destination for item in plan.generated_files),
    }
    source_path = wheel.resolve()
    original_open = installer.os.open
    original_unlink = installer.os.unlink
    original_fsync = installer.os.fsync
    captured = []
    returned = []
    pending_target = []
    pending_parent_identity = []
    pending_parent_fsync = []
    unlink_injected = False
    forward_error = RuntimeError("injected pending unlink forward error")

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = fd_path(descriptor)
        if (
            (dir_fd is None and Path(path) == source_path)
            or (
                observed is not None
                and target.environment in (observed, *observed.parents)
            )
        ):
            captured.append(descriptor)
        return descriptor

    def unlink_after_effect(path, *, dir_fd=None) -> None:
        nonlocal unlink_injected
        parent = fd_path(dir_fd) if dir_fd is not None else None
        candidate = parent / str(path) if parent is not None else None
        if (
            pending_target
            and not unlink_injected
            and candidate == pending_target[0]
        ):
            identity = installer.os.fstat(dir_fd)
            pending_parent_identity.append((identity.st_dev, identity.st_ino))
            original_unlink(path, dir_fd=dir_fd)
            unlink_injected = True
            raise RuntimeError("injected pending unlink after effect")
        original_unlink(path, dir_fd=dir_fd)

    def tracked_fsync(descriptor: int) -> None:
        observed = installer.os.fstat(descriptor)
        identity = observed.st_dev, observed.st_ino
        if (
            unlink_injected
            and pending_parent_identity == [identity]
            and not pending_parent_fsync
        ):
            with pytest.raises(FileNotFoundError):
                installer.os.stat(
                    pending_target[0].name,
                    dir_fd=descriptor,
                    follow_symlinks=False,
                )
            pending_parent_fsync.append(identity)
        original_fsync(descriptor)

    def fail_second_return(seam: str, path: Path) -> None:
        if seam == "after_return_before_append":
            returned.append(path)
            if len(returned) == 2:
                pending_target.append(path)
                raise forward_error

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "unlink", unlink_after_effect)
    monkeypatch.setattr(installer.os, "fsync", tracked_fsync)
    with pytest.raises(
        installer.I154WheelInstallError,
        match="composite rollback failed",
    ) as error:
        installer.apply_install_plan(plan, fail_second_return)
    assert error.value.__cause__ is forward_error
    assert "pending:" in str(error.value)
    assert "injected pending unlink after effect" in str(error.value)
    assert len(returned) == 2 and unlink_injected
    assert pending_parent_fsync == pending_parent_identity
    assert not returned[0].exists() and not returned[1].exists()
    for descriptor in captured:
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF
    assert all(not path.exists() for path in destinations)
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))
    assert sentinel.read_bytes() == b"pending unlink sentinel\n"
    assert stat.S_IMODE(sentinel.stat().st_mode) == 0o600


def test_published_unlink_after_effect_is_durable_and_cleanup_continues(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"published unlink sentinel\n")
    sentinel.chmod(0o600)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(item.destination for item in plan.wheels[0].files),
        *(item.destination for item in plan.generated_files),
    }
    assert len(destinations) > 1
    source_path = wheel.resolve()
    original_open = installer.os.open
    original_unlink = installer.os.unlink
    original_fsync = installer.os.fsync
    captured = []
    injected_target = []
    injected_parent_identity = []
    injected_parent_fsync = []
    rollback_active = False
    forward_error = RuntimeError("injected published unlink forward error")

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = fd_path(descriptor)
        if (
            (dir_fd is None and Path(path) == source_path)
            or (
                observed is not None
                and target.environment in (observed, *observed.parents)
            )
        ):
            captured.append(descriptor)
        return descriptor

    def unlink_after_effect(path, *, dir_fd=None) -> None:
        parent = fd_path(dir_fd) if dir_fd is not None else None
        candidate = parent / str(path) if parent is not None else None
        if (
            rollback_active
            and not injected_target
            and candidate in destinations
        ):
            observed = installer.os.fstat(dir_fd)
            injected_target.append(candidate)
            injected_parent_identity.append(
                (observed.st_dev, observed.st_ino)
            )
            original_unlink(path, dir_fd=dir_fd)
            raise RuntimeError("injected published unlink after effect")
        original_unlink(path, dir_fd=dir_fd)

    def tracked_fsync(descriptor: int) -> None:
        observed = installer.os.fstat(descriptor)
        identity = observed.st_dev, observed.st_ino
        if (
            injected_target
            and injected_parent_identity == [identity]
            and not injected_parent_fsync
        ):
            with pytest.raises(FileNotFoundError):
                installer.os.stat(
                    injected_target[0].name,
                    dir_fd=descriptor,
                    follow_symlinks=False,
                )
            injected_parent_fsync.append(identity)
        original_fsync(descriptor)

    def fail_before_finalize(seam: str, _path: Path) -> None:
        nonlocal rollback_active
        if seam == "before_finalize":
            rollback_active = True
            raise forward_error

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "unlink", unlink_after_effect)
    monkeypatch.setattr(installer.os, "fsync", tracked_fsync)
    with pytest.raises(
        installer.I154WheelInstallError,
        match="composite rollback failed",
    ) as error:
        installer.apply_install_plan(plan, fail_before_finalize)
    assert error.value.__cause__ is forward_error
    assert "published:" in str(error.value)
    assert "injected published unlink after effect" in str(error.value)
    assert len(injected_target) == 1
    assert injected_parent_fsync == injected_parent_identity
    assert all(not path.exists() for path in destinations)
    for descriptor in captured:
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))
    assert sentinel.read_bytes() == b"published unlink sentinel\n"
    assert stat.S_IMODE(sentinel.stat().st_mode) == 0o600


def test_published_unlink_metadata_drift_preserves_same_inode(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"metadata drift sentinel\n")
    sentinel.chmod(0o600)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(item.destination for item in plan.wheels[0].files),
        *(item.destination for item in plan.generated_files),
    }
    original_open = installer.os.open
    original_read = installer.os.read
    original_unlink = installer.os.unlink
    captured = []
    preserved = []
    preserved_before = []
    wrapper_calls = 0
    actual_delete_calls = 0
    target_open_calls = 0
    target_read_calls = 0
    rollback_active = False
    forward_error = RuntimeError("injected metadata drift forward error")

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal target_open_calls
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed_path = fd_path(descriptor)
        if (
            observed_path is not None
            and target.environment in (observed_path, *observed_path.parents)
        ):
            captured.append(descriptor)
        if preserved:
            observed = installer.os.fstat(descriptor)
            expected = preserved_before[0]
            if (observed.st_dev, observed.st_ino) == (
                expected.st_dev,
                expected.st_ino,
            ):
                target_open_calls += 1
        return descriptor

    def tracked_read(descriptor: int, size: int) -> bytes:
        nonlocal target_read_calls
        if preserved:
            observed = installer.os.fstat(descriptor)
            expected = preserved_before[0]
            if (observed.st_dev, observed.st_ino) == (
                expected.st_dev,
                expected.st_ino,
            ):
                target_read_calls += 1
        return original_read(descriptor, size)

    def drift_instead_of_unlink(path, *, dir_fd=None) -> None:
        nonlocal actual_delete_calls, wrapper_calls
        parent = fd_path(dir_fd) if dir_fd is not None else None
        candidate = parent / str(path) if parent is not None else None
        if rollback_active and not preserved and candidate in destinations:
            wrapper_calls += 1
            observed = installer.os.stat(
                path,
                dir_fd=dir_fd,
                follow_symlinks=False,
            )
            preserved.append(candidate)
            preserved_before.append(observed)
            installer.os.chmod(
                path,
                0o600,
                dir_fd=dir_fd,
                follow_symlinks=False,
            )
            raise RuntimeError("injected published unlink metadata drift")
        if preserved and candidate == preserved[0]:
            wrapper_calls += 1
            actual_delete_calls += 1
        original_unlink(path, dir_fd=dir_fd)

    def fail_before_finalize(seam: str, _path: Path) -> None:
        nonlocal rollback_active
        if seam == "before_finalize":
            rollback_active = True
            raise forward_error

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "unlink", drift_instead_of_unlink)
    try:
        with pytest.raises(
            installer.I154WheelInstallError,
            match="composite rollback failed",
        ) as error:
            installer.apply_install_plan(plan, fail_before_finalize)
        assert error.value.__cause__ is forward_error
        assert "published unlink replacement preserved" in str(error.value)
        assert wrapper_calls == 1 and actual_delete_calls == 0
        assert target_open_calls == 0 and target_read_calls == 0
        assert len(preserved) == 1 and preserved[0].is_file()
        before = preserved_before[0]
        after = preserved[0].stat()
        assert (after.st_dev, after.st_ino) == (before.st_dev, before.st_ino)
        assert after.st_ctime_ns != before.st_ctime_ns
        assert after.st_nlink == before.st_nlink == 1
        assert stat.S_IMODE(after.st_mode) == 0o600
        expected = next(
            item
            for wheel_plan in plan.wheels
            for item in wheel_plan.files
            if item.destination == preserved[0]
        ) if any(
            item.destination == preserved[0]
            for wheel_plan in plan.wheels
            for item in wheel_plan.files
        ) else next(
            item for item in plan.generated_files
            if item.destination == preserved[0]
        )
        raw = preserved[0].read_bytes()
        expected_raw = getattr(expected, "payload", None)
        if expected_raw is None:
            assert hashlib.sha256(raw).hexdigest() == expected.installed_sha256
            assert len(raw) == expected.installed_size
        else:
            assert raw == expected_raw
        assert all(
            path == preserved[0] or not path.exists()
            for path in destinations
        )
        assert not list(target.environment.glob(".i154-stage-*"))
        assert sentinel.read_bytes() == b"metadata drift sentinel\n"
        assert stat.S_IMODE(sentinel.stat().st_mode) == 0o600
        for descriptor in captured:
            with pytest.raises(OSError) as descriptor_error:
                installer.os.fstat(descriptor)
            assert descriptor_error.value.errno == errno.EBADF
    finally:
        if preserved:
            original_unlink(preserved[0])
            parent = preserved[0].parent
            while parent != target.environment:
                parent.rmdir()
                parent = parent.parent


def test_created_directory_rmdir_after_effect_is_durable_and_continues(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"directory rmdir sentinel\n")
    sentinel.chmod(0o600)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(item.destination for item in plan.wheels[0].files),
        *(item.destination for item in plan.generated_files),
    }
    source_path = wheel.resolve()
    original_open = installer.os.open
    original_rmdir = installer.os.rmdir
    original_fsync = installer.os.fsync
    captured = []
    removed_directory = []
    removed_parent_identity = []
    removed_parent_fsync = []
    rollback_active = False
    forward_error = RuntimeError("injected directory rmdir forward error")

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = fd_path(descriptor)
        if (
            (dir_fd is None and Path(path) == source_path)
            or (
                observed is not None
                and target.environment in (observed, *observed.parents)
            )
        ):
            captured.append(descriptor)
        return descriptor

    def rmdir_after_effect(path, *, dir_fd=None) -> None:
        parent = fd_path(dir_fd) if dir_fd is not None else None
        candidate = parent / str(path) if parent is not None else None
        if (
            rollback_active
            and not removed_directory
            and candidate is not None
            and target.environment in candidate.parents
            and ".i154-stage-" not in str(candidate)
        ):
            observed = installer.os.fstat(dir_fd)
            removed_directory.append(candidate)
            removed_parent_identity.append((observed.st_dev, observed.st_ino))
            original_rmdir(path, dir_fd=dir_fd)
            raise RuntimeError("injected directory rmdir after effect")
        original_rmdir(path, dir_fd=dir_fd)

    def tracked_fsync(descriptor: int) -> None:
        observed = installer.os.fstat(descriptor)
        identity = observed.st_dev, observed.st_ino
        if (
            removed_directory
            and removed_parent_identity == [identity]
            and not removed_parent_fsync
        ):
            with pytest.raises(FileNotFoundError):
                installer.os.stat(
                    removed_directory[0].name,
                    dir_fd=descriptor,
                    follow_symlinks=False,
                )
            removed_parent_fsync.append(identity)
        original_fsync(descriptor)

    def fail_before_first_publish(seam: str, _path: Path) -> None:
        nonlocal rollback_active
        if seam == "before_publish:0":
            rollback_active = True
            raise forward_error

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "rmdir", rmdir_after_effect)
    monkeypatch.setattr(installer.os, "fsync", tracked_fsync)
    with pytest.raises(
        installer.I154WheelInstallError,
        match="composite rollback failed",
    ) as error:
        installer.apply_install_plan(plan, fail_before_first_publish)
    assert error.value.__cause__ is forward_error
    assert "directory:" in str(error.value)
    assert "injected directory rmdir after effect" in str(error.value)
    assert len(removed_directory) == 1
    assert removed_parent_fsync == removed_parent_identity
    assert not removed_directory[0].exists()
    assert all(not path.exists() for path in destinations)
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))
    assert sentinel.read_bytes() == b"directory rmdir sentinel\n"
    assert stat.S_IMODE(sentinel.stat().st_mode) == 0o600
    for descriptor in captured:
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF


def test_created_directory_metadata_drift_is_preserved_without_rmdir(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"directory drift sentinel\n")
    sentinel.chmod(0o600)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_open = installer.os.open
    original_read = installer.os.read
    original_rmdir = installer.os.rmdir
    captured = []
    preserved = []
    preserved_before = []
    wrapper_calls = 0
    actual_rmdir_calls = 0
    target_read_calls = 0
    rollback_active = False
    forward_error = RuntimeError("injected directory drift forward error")

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = fd_path(descriptor)
        if (
            observed is not None
            and target.environment in (observed, *observed.parents)
        ):
            captured.append(descriptor)
        return descriptor

    def tracked_read(descriptor: int, size: int) -> bytes:
        nonlocal target_read_calls
        if preserved:
            observed = installer.os.fstat(descriptor)
            before = preserved_before[0]
            if (observed.st_dev, observed.st_ino) == (
                before.st_dev,
                before.st_ino,
            ):
                target_read_calls += 1
        return original_read(descriptor, size)

    def drift_instead_of_rmdir(path, *, dir_fd=None) -> None:
        nonlocal actual_rmdir_calls, wrapper_calls
        parent = fd_path(dir_fd) if dir_fd is not None else None
        candidate = parent / str(path) if parent is not None else None
        if (
            rollback_active
            and not preserved
            and candidate is not None
            and target.environment in candidate.parents
            and ".i154-stage-" not in str(candidate)
        ):
            wrapper_calls += 1
            before = installer.os.stat(
                path,
                dir_fd=dir_fd,
                follow_symlinks=False,
            )
            preserved.append(candidate)
            preserved_before.append(before)
            installer.os.chmod(
                path,
                0o700,
                dir_fd=dir_fd,
                follow_symlinks=False,
            )
            raise RuntimeError("injected directory rmdir metadata drift")
        if preserved and candidate == preserved[0]:
            wrapper_calls += 1
            actual_rmdir_calls += 1
        original_rmdir(path, dir_fd=dir_fd)

    def fail_before_first_publish(seam: str, _path: Path) -> None:
        nonlocal rollback_active
        if seam == "before_publish:0":
            rollback_active = True
            raise forward_error

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "rmdir", drift_instead_of_rmdir)
    try:
        with pytest.raises(
            installer.I154WheelInstallError,
            match="composite rollback failed",
        ) as error:
            installer.apply_install_plan(plan, fail_before_first_publish)
        assert error.value.__cause__ is forward_error
        assert "directory rmdir replacement preserved" in str(error.value)
        assert wrapper_calls == 1 and actual_rmdir_calls == 0
        assert target_read_calls == 0
        assert len(preserved) == 1 and preserved[0].is_dir()
        before = preserved_before[0]
        after = preserved[0].stat()
        assert (after.st_dev, after.st_ino) == (before.st_dev, before.st_ino)
        assert after.st_ctime_ns != before.st_ctime_ns
        assert stat.S_IMODE(after.st_mode) == 0o700
        assert list(preserved[0].iterdir()) == []
        assert not list(target.environment.glob(".i154-stage-*"))
        assert sentinel.read_bytes() == b"directory drift sentinel\n"
        assert stat.S_IMODE(sentinel.stat().st_mode) == 0o600
        for descriptor in captured:
            with pytest.raises(OSError) as descriptor_error:
                installer.os.fstat(descriptor)
            assert descriptor_error.value.errno == errno.EBADF
    finally:
        if preserved:
            original_rmdir(preserved[0])


def test_link_before_effect_failure_has_absent_pending_outcome(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"before-link sentinel\n")
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )

    def fail_before_link(*_args, **_kwargs) -> None:
        raise RuntimeError("injected link before effect")

    monkeypatch.setattr(installer.os, "link", fail_before_link)
    with pytest.raises(RuntimeError, match="injected link before effect") as error:
        installer.apply_install_plan(plan)
    assert not getattr(error.value, "__notes__", ())
    assert sentinel.read_bytes() == b"before-link sentinel\n"
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))


@pytest.mark.parametrize("replacement_kind", ("regular", "symlink"))
def test_link_after_effect_replacement_is_preserved_without_io(
    tmp_path: Path,
    monkeypatch,
    replacement_kind: str,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    dist_info = target.purelib / "demo-1.0.dist-info"
    dist_info.mkdir(parents=True)
    outside = tmp_path / "link-outside"
    outside.mkdir(mode=0o711)
    outside_sentinel = outside / "sentinel"
    outside_sentinel.write_bytes(b"outside link exact\n")
    outside_sentinel.chmod(0o640)
    outside_stat = outside_sentinel.stat()
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_link = installer.os.link
    original_open = installer.os.open
    original_read = installer.os.read
    original_write = installer.os.write
    original_rollback_pending = installer._rollback_pending
    captured = []
    calls = 0
    victim = None
    attacker_identity = None
    attacker_stat = None
    rollback_active = False
    attacker_opens = 0
    attacker_reads = 0
    attacker_writes = 0

    def fd_identity(descriptor: int) -> tuple[int, int] | None:
        try:
            observed = installer.os.fstat(descriptor)
        except OSError:
            return None
        return observed.st_dev, observed.st_ino

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal attacker_opens
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        if rollback_active and fd_identity(descriptor) == attacker_identity:
            attacker_opens += 1
        try:
            observed = Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            observed = None
        if observed is not None and target.environment in observed.parents:
            captured.append(descriptor)
        return descriptor

    def tracked_read(descriptor: int, size: int) -> bytes:
        nonlocal attacker_reads
        if rollback_active and fd_identity(descriptor) == attacker_identity:
            attacker_reads += 1
        return original_read(descriptor, size)

    def tracked_write(descriptor: int, payload: bytes) -> int:
        nonlocal attacker_writes
        if rollback_active and fd_identity(descriptor) == attacker_identity:
            attacker_writes += 1
        return original_write(descriptor, payload)

    def link_replace_then_raise(
        source,
        target_name,
        *,
        src_dir_fd=None,
        dst_dir_fd=None,
        follow_symlinks=True,
    ) -> None:
        nonlocal calls, victim, attacker_identity, attacker_stat
        calls += 1
        original_link(
            source,
            target_name,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=follow_symlinks,
        )
        if calls != 2:
            return
        parent = Path(installer.os.readlink(f"/proc/self/fd/{dst_dir_fd}"))
        victim = parent / target_name
        installer.os.unlink(target_name, dir_fd=dst_dir_fd)
        if replacement_kind == "regular":
            descriptor = original_open(
                target_name,
                installer.os.O_WRONLY
                | installer.os.O_CREAT
                | installer.os.O_EXCL
                | installer.os.O_CLOEXEC
                | installer.os.O_NOFOLLOW,
                0o600,
                dir_fd=dst_dir_fd,
            )
            try:
                original_write(descriptor, b"attacker regular\n")
            finally:
                installer.os.close(descriptor)
        else:
            installer.os.symlink(
                outside_sentinel,
                target_name,
                dir_fd=dst_dir_fd,
            )
        attacker_stat = installer.os.stat(
            target_name,
            dir_fd=dst_dir_fd,
            follow_symlinks=False,
        )
        if replacement_kind == "regular":
            attacker_identity = (attacker_stat.st_dev, attacker_stat.st_ino)
        else:
            attacker_identity = (
                outside_stat.st_dev,
                outside_stat.st_ino,
            )
        raise RuntimeError(f"injected {replacement_kind} link replacement")

    def mark_rollback(item, environment_fd):
        nonlocal rollback_active
        rollback_active = True
        return original_rollback_pending(item, environment_fd)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    monkeypatch.setattr(installer.os, "link", link_replace_then_raise)
    monkeypatch.setattr(installer, "_rollback_pending", mark_rollback)
    try:
        expected = f"injected {replacement_kind} link replacement"
        with pytest.raises(RuntimeError, match=expected) as error:
            installer.apply_install_plan(plan)
        assert calls == 2 and victim is not None and attacker_stat is not None
        relative = victim.relative_to(target.environment).as_posix()
        assert error.value.__notes__ == [
            f"i154 rollback preserved replacements: pending:{relative}"
        ]
        assert (attacker_opens, attacker_reads, attacker_writes) == (0, 0, 0)
        for descriptor in captured:
            with pytest.raises(OSError) as descriptor_error:
                installer.os.fstat(descriptor)
            assert descriptor_error.value.errno == errno.EBADF
        assert victim.exists() or victim.is_symlink()
        final_attacker = victim.lstat()
        assert (final_attacker.st_dev, final_attacker.st_ino) == (
            attacker_stat.st_dev,
            attacker_stat.st_ino,
        )
        assert final_attacker.st_nlink == attacker_stat.st_nlink
        if replacement_kind == "regular":
            assert victim.read_bytes() == b"attacker regular\n"
            assert stat.S_IMODE(final_attacker.st_mode) == 0o600
        else:
            assert victim.readlink() == outside_sentinel
        final_outside = outside_sentinel.stat()
        assert outside_sentinel.read_bytes() == b"outside link exact\n"
        assert (final_outside.st_dev, final_outside.st_ino) == (
            outside_stat.st_dev,
            outside_stat.st_ino,
        )
        assert final_outside.st_nlink == outside_stat.st_nlink
        assert stat.S_IMODE(final_outside.st_mode) == 0o640
        assert stat.S_IMODE(outside.stat().st_mode) == 0o711
        assert list(outside.iterdir()) == [outside_sentinel]
        assert not list(target.environment.glob(".i154-stage-*"))
        assert list(dist_info.iterdir()) == [victim]
    finally:
        if victim is not None:
            victim.unlink(missing_ok=True)


@pytest.mark.parametrize(
    "failure_mode",
    (
        "after_stage_unlink_before_freeze",
        "after_freeze_before_pending_commit",
        "stage_unlink_after_effect",
    ),
)
def test_pending_spans_stage_unlink_and_freeze_windows(
    tmp_path: Path,
    monkeypatch,
    failure_mode: str,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"late pending sentinel\n")
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(
            item.destination
            for wheel_plan in plan.wheels
            for item in wheel_plan.files
        ),
        *(item.destination for item in plan.generated_files),
    }
    original_open = installer.os.open
    original_unlink = installer.os.unlink
    captured = []
    unlink_injected = False

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        try:
            observed = Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            observed = None
        if observed is not None and target.environment in observed.parents:
            captured.append(descriptor)
        return descriptor

    def unlink_then_raise(path, *, dir_fd=None) -> None:
        nonlocal unlink_injected
        original_unlink(path, dir_fd=dir_fd)
        if failure_mode != "stage_unlink_after_effect" or unlink_injected:
            return
        try:
            parent = Path(installer.os.readlink(f"/proc/self/fd/{dir_fd}"))
        except OSError:
            parent = None
        if parent is not None and ".i154-stage-" in str(parent):
            unlink_injected = True
            raise RuntimeError("injected stage unlink after effect")

    def fail_late_window(seam: str, _path: Path) -> None:
        if failure_mode == seam:
            raise RuntimeError(f"injected {failure_mode}")

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "unlink", unlink_then_raise)
    expected = (
        "injected stage unlink after effect"
        if failure_mode == "stage_unlink_after_effect"
        else f"injected {failure_mode}"
    )
    with pytest.raises(RuntimeError, match=expected) as error:
        installer.apply_install_plan(plan, fail_late_window)
    assert not getattr(error.value, "__notes__", ())
    assert unlink_injected is (failure_mode == "stage_unlink_after_effect")
    for descriptor in captured:
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF
    assert sentinel.read_bytes() == b"late pending sentinel\n"
    assert all(not path.exists() for path in destinations)
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))


@pytest.mark.parametrize(
    "failure_mode",
    ("before_call", "after_call", "after_seam"),
)
def test_target_parent_fsync_failures_keep_pending_owned(
    tmp_path: Path,
    monkeypatch,
    failure_mode: str,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"target fsync sentinel\n")
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(
            item.destination
            for wheel_plan in plan.wheels
            for item in wheel_plan.files
        ),
        *(item.destination for item in plan.generated_files),
    }
    destination_parents = {item.parent for item in destinations}
    original_open = installer.os.open
    original_fsync = installer.os.fsync
    captured = []
    fsynced_parent = None
    fsynced_identity = None
    real_fsync_called = False

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = fd_path(descriptor)
        if observed is not None and target.environment in observed.parents:
            captured.append(descriptor)
        return descriptor

    def fsync_then_raise(descriptor: int) -> None:
        nonlocal fsynced_parent, fsynced_identity, real_fsync_called
        observed_path = fd_path(descriptor)
        observed = installer.os.fstat(descriptor)
        if (
            fsynced_parent is None
            and stat.S_ISDIR(observed.st_mode)
            and observed_path in destination_parents
        ):
            fsynced_parent = observed_path
            fsynced_identity = (
                observed.st_dev,
                observed.st_ino,
                observed.st_mode,
            )
            if failure_mode == "before_call":
                raise RuntimeError("injected target parent fsync before call")
            original_fsync(descriptor)
            real_fsync_called = True
            if failure_mode == "after_call":
                raise RuntimeError("injected target parent fsync after call")
            return
        original_fsync(descriptor)

    def fail_after_seam(seam: str, _path: Path) -> None:
        if failure_mode == "after_seam" and seam == "after_target_parent_fsync":
            raise RuntimeError("injected after target parent fsync seam")

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "fsync", fsync_then_raise)
    expected = {
        "before_call": "target parent fsync before call",
        "after_call": "target parent fsync after call",
        "after_seam": "after target parent fsync seam",
    }[failure_mode]
    with pytest.raises(RuntimeError, match=expected) as error:
        installer.apply_install_plan(plan, fail_after_seam)
    assert not getattr(error.value, "__notes__", ())
    assert real_fsync_called is (failure_mode != "before_call")
    assert fsynced_parent in destination_parents
    assert fsynced_identity is not None
    assert stat.S_ISDIR(fsynced_identity[2])
    for descriptor in captured:
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF
    assert sentinel.read_bytes() == b"target fsync sentinel\n"
    assert all(not path.exists() for path in destinations)
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))


@pytest.mark.parametrize(
    "failure_mode",
    ("before_call", "after_call", "after_seam"),
)
def test_stage_parent_fsync_failures_keep_pending_owned(
    tmp_path: Path,
    monkeypatch,
    failure_mode: str,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"stage fsync sentinel\n")
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(
            item.destination
            for wheel_plan in plan.wheels
            for item in wheel_plan.files
        ),
        *(item.destination for item in plan.generated_files),
    }
    original_open = installer.os.open
    original_unlink = installer.os.unlink
    original_fsync = installer.os.fsync
    captured = []
    fsynced_parent = None
    fsynced_identity = None
    real_fsync_called = False
    stage_source_absent = False

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = fd_path(descriptor)
        if observed is not None and target.environment in observed.parents:
            captured.append(descriptor)
        return descriptor

    def tracked_unlink(path, *, dir_fd=None) -> None:
        nonlocal stage_source_absent
        parent = fd_path(dir_fd) if dir_fd is not None else None
        original_unlink(path, dir_fd=dir_fd)
        if (
            not stage_source_absent
            and parent is not None
            and ".i154-stage-" in str(parent)
        ):
            with pytest.raises(FileNotFoundError):
                installer.os.stat(
                    path,
                    dir_fd=dir_fd,
                    follow_symlinks=False,
                )
            stage_source_absent = True

    def fsync_then_raise(descriptor: int) -> None:
        nonlocal fsynced_parent, fsynced_identity, real_fsync_called
        observed_path = fd_path(descriptor)
        observed = installer.os.fstat(descriptor)
        if (
            fsynced_parent is None
            and stage_source_absent
            and stat.S_ISDIR(observed.st_mode)
            and observed_path is not None
            and ".i154-stage-" in str(observed_path)
        ):
            assert stage_source_absent
            fsynced_parent = observed_path
            fsynced_identity = (
                observed.st_dev,
                observed.st_ino,
                observed.st_mode,
            )
            if failure_mode == "before_call":
                raise RuntimeError("injected stage parent fsync before call")
            original_fsync(descriptor)
            real_fsync_called = True
            if failure_mode == "after_call":
                raise RuntimeError("injected stage parent fsync after call")
            return
        original_fsync(descriptor)

    def fail_after_seam(seam: str, _path: Path) -> None:
        if failure_mode == "after_seam" and seam == "after_stage_parent_fsync":
            raise RuntimeError("injected after stage parent fsync seam")

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "unlink", tracked_unlink)
    monkeypatch.setattr(installer.os, "fsync", fsync_then_raise)
    expected = {
        "before_call": "stage parent fsync before call",
        "after_call": "stage parent fsync after call",
        "after_seam": "after stage parent fsync seam",
    }[failure_mode]
    with pytest.raises(RuntimeError, match=expected) as error:
        installer.apply_install_plan(plan, fail_after_seam)
    assert not getattr(error.value, "__notes__", ())
    assert stage_source_absent
    assert real_fsync_called is (failure_mode != "before_call")
    assert fsynced_parent is not None and ".i154-stage-" in str(fsynced_parent)
    assert fsynced_identity is not None
    assert stat.S_ISDIR(fsynced_identity[2])
    for descriptor in captured:
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF
    assert sentinel.read_bytes() == b"stage fsync sentinel\n"
    assert all(not path.exists() for path in destinations)
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))


@pytest.mark.parametrize("failure_mode", ("before_call", "after_call"))
def test_stage_create_environment_fsync_failure_cleans_stage(
    tmp_path: Path,
    monkeypatch,
    failure_mode: str,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"stage create sentinel\n")
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_open = installer.os.open
    original_mkdir = installer.os.mkdir
    original_rmdir = installer.os.rmdir
    original_fsync = installer.os.fsync
    captured = []
    events = []
    injected = False

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def fd_identity(descriptor: int) -> tuple[int, int]:
        observed = installer.os.fstat(descriptor)
        assert stat.S_ISDIR(observed.st_mode)
        return observed.st_dev, observed.st_ino

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = fd_path(descriptor)
        if observed is not None and target.environment in (
            observed,
            *observed.parents,
        ):
            captured.append(descriptor)
        return descriptor

    def tracked_mkdir(path, mode=0o777, *, dir_fd=None):
        result = original_mkdir(path, mode, dir_fd=dir_fd)
        if str(path).startswith(".i154-stage-"):
            events.append(("mkdir", fd_identity(dir_fd)))
        return result

    def tracked_rmdir(path, *, dir_fd=None) -> None:
        original_rmdir(path, dir_fd=dir_fd)
        if str(path).startswith(".i154-stage-"):
            events.append(("rmdir", fd_identity(dir_fd)))

    def fsync_failure(descriptor: int) -> None:
        nonlocal injected
        path = fd_path(descriptor)
        identity = fd_identity(descriptor)
        if path is not None and ".i154-stage-" in str(path):
            original_fsync(descriptor)
            events.append(("stage_fsync", identity))
            return
        if path == target.environment:
            events.append(("environment_fsync", identity))
            if not injected:
                injected = True
                if failure_mode == "before_call":
                    raise RuntimeError("injected create env fsync before call")
                original_fsync(descriptor)
                raise RuntimeError("injected create env fsync after call")
        original_fsync(descriptor)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "mkdir", tracked_mkdir)
    monkeypatch.setattr(installer.os, "rmdir", tracked_rmdir)
    monkeypatch.setattr(installer.os, "fsync", fsync_failure)
    expected = f"injected create env fsync {failure_mode.replace('_', ' ')}"
    with pytest.raises(RuntimeError, match=expected):
        installer.apply_install_plan(plan)
    assert injected
    assert events[0][0] == "mkdir"
    assert events[1][0] == "stage_fsync"
    assert events[2] == ("environment_fsync", events[0][1])
    assert any(event[0] == "rmdir" for event in events)
    assert events[-1] == ("environment_fsync", events[0][1])
    for descriptor in captured:
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF
    assert sentinel.read_bytes() == b"stage create sentinel\n"
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))


def test_final_stage_rmdir_environment_fsync_after_effect_is_stable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"stage removal sentinel\n")
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(
            item.destination
            for wheel_plan in plan.wheels
            for item in wheel_plan.files
        ),
        *(item.destination for item in plan.generated_files),
    }
    original_open = installer.os.open
    original_rmdir = installer.os.rmdir
    original_fsync = installer.os.fsync
    captured = []
    environment_fsyncs = 0
    stage_rmdir_count = 0
    stage_rmdir_identity = None
    stage_root_fsync_pending = False

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def fd_identity(descriptor: int) -> tuple[int, int]:
        observed = installer.os.fstat(descriptor)
        return observed.st_dev, observed.st_ino

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = fd_path(descriptor)
        if observed is not None and target.environment in (
            observed,
            *observed.parents,
        ):
            captured.append(descriptor)
        return descriptor

    def tracked_rmdir(path, *, dir_fd=None) -> None:
        nonlocal stage_rmdir_count, stage_rmdir_identity
        nonlocal stage_root_fsync_pending
        original_rmdir(path, dir_fd=dir_fd)
        if str(path).startswith(".i154-stage-"):
            stage_rmdir_count += 1
            stage_rmdir_identity = fd_identity(dir_fd)
            stage_root_fsync_pending = True

    def fail_final_environment_fsync(descriptor: int) -> None:
        nonlocal environment_fsyncs, stage_root_fsync_pending
        identity = fd_identity(descriptor)
        if (
            stage_root_fsync_pending
            and fd_path(descriptor) == target.environment
            and identity == stage_rmdir_identity
        ):
            stage_root_fsync_pending = False
            environment_fsyncs += 1
            original_fsync(descriptor)
            if environment_fsyncs == 1:
                raise RuntimeError("injected final stage env fsync after effect")
            return
        original_fsync(descriptor)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "rmdir", tracked_rmdir)
    monkeypatch.setattr(installer.os, "fsync", fail_final_environment_fsync)
    with pytest.raises(
        RuntimeError,
        match="final stage env fsync after effect",
    ) as error:
        installer.apply_install_plan(plan)
    assert not getattr(error.value, "__notes__", ())
    assert environment_fsyncs == 1
    assert stage_rmdir_count == 1
    assert stage_rmdir_identity is not None
    for descriptor in captured:
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF
    assert sentinel.read_bytes() == b"stage removal sentinel\n"
    assert all(not path.exists() for path in destinations)
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))


def test_reserved_stage_self_fsync_after_effect_rolls_back_durably(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"stage self sentinel\n")
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_open = installer.os.open
    original_rmdir = installer.os.rmdir
    original_fsync = installer.os.fsync
    captured = []
    stage_identity = None
    stage_fsync_failed = False
    stage_rmdir_seen = False
    environment_fsyncs = 0

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def fd_identity(descriptor: int) -> tuple[int, int]:
        observed = installer.os.fstat(descriptor)
        assert stat.S_ISDIR(observed.st_mode)
        return observed.st_dev, observed.st_ino

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = fd_path(descriptor)
        if observed is not None and target.environment in (
            observed,
            *observed.parents,
        ):
            captured.append(descriptor)
        return descriptor

    def tracked_rmdir(path, *, dir_fd=None) -> None:
        nonlocal stage_rmdir_seen
        original_rmdir(path, dir_fd=dir_fd)
        if str(path).startswith(".i154-stage-"):
            stage_rmdir_seen = True
            assert fd_path(dir_fd) == target.environment

    def fail_stage_self_fsync(descriptor: int) -> None:
        nonlocal stage_identity, stage_fsync_failed, environment_fsyncs
        path = fd_path(descriptor)
        if (
            not stage_fsync_failed
            and path is not None
            and ".i154-stage-" in str(path)
        ):
            stage_identity = fd_identity(descriptor)
            original_fsync(descriptor)
            stage_fsync_failed = True
            raise RuntimeError("injected reserved stage self fsync")
        if path == target.environment:
            environment_fsyncs += 1
            assert stage_rmdir_seen
        original_fsync(descriptor)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "rmdir", tracked_rmdir)
    monkeypatch.setattr(installer.os, "fsync", fail_stage_self_fsync)
    with pytest.raises(
        RuntimeError,
        match="reserved stage self fsync",
    ) as error:
        installer.apply_install_plan(plan)
    assert not getattr(error.value, "__notes__", ())
    assert stage_fsync_failed and stage_identity is not None
    assert stage_rmdir_seen and environment_fsyncs == 1
    for descriptor in captured:
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF
    assert sentinel.read_bytes() == b"stage self sentinel\n"
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))


@pytest.mark.parametrize(
    ("scope", "failure_point"),
    (
        ("stage", "self"),
        ("stage", "parent"),
        ("destination", "self"),
        ("destination", "parent"),
    ),
)
def test_new_rooted_directory_fsync_failure_rolls_back(
    tmp_path: Path,
    monkeypatch,
    scope: str,
    failure_point: str,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"rooted durability sentinel\n")
    outside = tmp_path / "rooted-outside"
    outside.mkdir(mode=0o711)
    outside_sentinel = outside / "sentinel"
    outside_sentinel.write_bytes(b"outside rooted exact\n")
    outside_sentinel.chmod(0o640)
    outside_stat = outside_sentinel.stat()
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_open = installer.os.open
    original_mkdir = installer.os.mkdir
    original_fsync = installer.os.fsync
    captured = []
    active_parent = None
    active_child = None
    events = []
    injected = False

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def fd_identity(descriptor: int) -> tuple[int, int]:
        observed = installer.os.fstat(descriptor)
        assert stat.S_ISDIR(observed.st_mode)
        return observed.st_dev, observed.st_ino

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = fd_path(descriptor)
        if observed is not None and target.environment in (
            observed,
            *observed.parents,
        ):
            captured.append(descriptor)
        return descriptor

    def tracked_mkdir(path, mode=0o777, *, dir_fd=None):
        nonlocal active_parent, active_child
        result = original_mkdir(path, mode, dir_fd=dir_fd)
        parent = fd_path(dir_fd) if dir_fd is not None else None
        is_stage = parent is not None and ".i154-stage-" in str(parent)
        if path == "lib" and is_stage is (scope == "stage"):
            active_parent = parent
            active_child = parent / "lib"
            events.append(("mkdir", fd_identity(dir_fd)))
        return result

    def fsync_then_raise(descriptor: int) -> None:
        nonlocal injected
        path = fd_path(descriptor)
        if active_child is not None and path == active_child and not injected:
            identity = fd_identity(descriptor)
            original_fsync(descriptor)
            events.append(("child_fsync", identity))
            if failure_point == "self":
                injected = True
                raise RuntimeError(f"injected {scope} child self fsync")
            return
        if active_parent is not None and path == active_parent and not injected:
            identity = fd_identity(descriptor)
            original_fsync(descriptor)
            events.append(("parent_fsync", identity))
            if failure_point == "parent":
                injected = True
                raise RuntimeError(f"injected {scope} child parent fsync")
            return
        original_fsync(descriptor)

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "mkdir", tracked_mkdir)
    monkeypatch.setattr(installer.os, "fsync", fsync_then_raise)
    expected = f"injected {scope} child {failure_point} fsync"
    with pytest.raises(RuntimeError, match=expected) as error:
        installer.apply_install_plan(plan)
    assert not getattr(error.value, "__notes__", ())
    assert injected and events[0][0] == "mkdir"
    assert events[1][0] == "child_fsync"
    assert events[1][1] != events[0][1]
    if failure_point == "parent":
        assert events[2] == ("parent_fsync", events[0][1])
    for descriptor in captured:
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF
    final_outside = outside_sentinel.stat()
    assert outside_sentinel.read_bytes() == b"outside rooted exact\n"
    assert (final_outside.st_dev, final_outside.st_ino) == (
        outside_stat.st_dev,
        outside_stat.st_ino,
    )
    assert final_outside.st_nlink == outside_stat.st_nlink
    assert stat.S_IMODE(final_outside.st_mode) == 0o640
    assert stat.S_IMODE(outside.stat().st_mode) == 0o711
    assert list(outside.iterdir()) == [outside_sentinel]
    assert sentinel.read_bytes() == b"rooted durability sentinel\n"
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))


@pytest.mark.parametrize("stage_kind", ("archive", "generated"))
def test_staged_file_parent_fsync_occurs_after_regular_close(
    tmp_path: Path,
    monkeypatch,
    stage_kind: str,
) -> None:
    wheel = _wheel(tmp_path / "wheel", console_script=True)
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"staged parent sentinel\n")
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_open = installer.os.open
    original_fsync = installer.os.fsync
    captured = []
    generated_active = False
    regular_fd = None
    regular_path = None
    expected_parent_identity = None
    parent_identity = None
    parent_fsync_failed = False

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = fd_path(descriptor)
        if observed is not None and target.environment in (
            observed,
            *observed.parents,
        ):
            captured.append(descriptor)
        return descriptor

    def fail_stage_parent_fsync(descriptor: int) -> None:
        nonlocal regular_fd, regular_path, expected_parent_identity
        nonlocal parent_identity, parent_fsync_failed
        observed = installer.os.fstat(descriptor)
        path = fd_path(descriptor)
        desired = generated_active is (stage_kind == "generated")
        if (
            regular_fd is None
            and desired
            and stat.S_ISREG(observed.st_mode)
            and path is not None
            and ".i154-stage-" in str(path)
        ):
            regular_fd = descriptor
            regular_path = path
            parent_stat = path.parent.stat()
            expected_parent_identity = (
                parent_stat.st_dev,
                parent_stat.st_ino,
            )
            original_fsync(descriptor)
            return
        if (
            regular_fd is not None
            and not parent_fsync_failed
            and stat.S_ISDIR(observed.st_mode)
            and path == regular_path.parent
        ):
            with pytest.raises(OSError) as error:
                installer.os.fstat(regular_fd)
            assert error.value.errno == errno.EBADF
            parent_identity = (observed.st_dev, observed.st_ino)
            original_fsync(descriptor)
            parent_fsync_failed = True
            raise RuntimeError(f"injected {stage_kind} parent fsync")
        original_fsync(descriptor)

    def mark_generated(seam: str, _path: Path) -> None:
        nonlocal generated_active
        if seam == "before_stage_generated":
            generated_active = True

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "fsync", fail_stage_parent_fsync)
    with pytest.raises(
        RuntimeError,
        match=f"injected {stage_kind} parent fsync",
    ) as error:
        installer.apply_install_plan(plan, mark_generated)
    assert not getattr(error.value, "__notes__", ())
    assert regular_fd is not None and regular_path is not None
    assert parent_fsync_failed
    assert parent_identity == expected_parent_identity
    for descriptor in captured:
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF
    assert sentinel.read_bytes() == b"staged parent sentinel\n"
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))


@pytest.mark.parametrize("stage_kind", ("archive", "generated"))
def test_staged_file_success_orders_parent_fsync_before_verify(
    tmp_path: Path,
    monkeypatch,
    stage_kind: str,
) -> None:
    wheel = _wheel(tmp_path / "wheel", console_script=True)
    target = _materialized_target(tmp_path)
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_open = installer.os.open
    original_close = installer.os.close
    original_fsync = installer.os.fsync
    generated_active = False
    selected_fd = None
    selected_basename = None
    selected_parent = None
    selected_parent_identity = None
    selected_closed = False
    verify_fd = None
    events = []

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal selected_fd, selected_basename, selected_parent
        nonlocal selected_parent_identity, verify_fd
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        parent = fd_path(dir_fd) if dir_fd is not None else None
        desired = generated_active is (stage_kind == "generated")
        access = flags & installer.os.O_ACCMODE
        if (
            selected_fd is None
            and desired
            and access == installer.os.O_WRONLY
            and parent is not None
            and ".i154-stage-" in str(parent)
        ):
            selected_fd = descriptor
            selected_basename = str(path)
            selected_parent = parent
            parent_stat = parent.stat()
            selected_parent_identity = (
                parent_stat.st_dev,
                parent_stat.st_ino,
            )
        elif (
            selected_closed
            and verify_fd is None
            and str(path) == selected_basename
            and parent == selected_parent
            and access == installer.os.O_RDONLY
            and flags & installer.os.O_NOFOLLOW
        ):
            verify_fd = descriptor
            events.append("verify_reopen")
        return descriptor

    def tracked_close(descriptor: int) -> None:
        nonlocal selected_closed
        original_close(descriptor)
        if descriptor == selected_fd and not selected_closed:
            selected_closed = True
            events.append("data_close")

    def tracked_fsync(descriptor: int) -> None:
        path = fd_path(descriptor)
        observed = installer.os.fstat(descriptor)
        original_fsync(descriptor)
        if descriptor == selected_fd and not selected_closed:
            assert stat.S_ISREG(observed.st_mode)
            events.append("data_fsync")
        elif (
            selected_closed
            and "parent_fsync" not in events
            and path == selected_parent
        ):
            assert stat.S_ISDIR(observed.st_mode)
            assert (observed.st_dev, observed.st_ino) == selected_parent_identity
            events.append("parent_fsync")

    def mark_generated(seam: str, _path: Path) -> None:
        nonlocal generated_active
        if seam == "before_stage_generated":
            generated_active = True

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "close", tracked_close)
    monkeypatch.setattr(installer.os, "fsync", tracked_fsync)
    result = installer.apply_install_plan(plan, mark_generated)
    assert result.rollback_performed is False
    assert events == [
        "data_fsync",
        "data_close",
        "parent_fsync",
        "verify_reopen",
    ]
    assert selected_fd is not None and verify_fd is not None
    for descriptor in (selected_fd, verify_fd):
        with pytest.raises(OSError) as error:
            installer.os.fstat(descriptor)
        assert error.value.errno == errno.EBADF
    assert not list(target.environment.glob(".i154-stage-*"))


def test_stage_tree_unlink_fsync_failure_continues_cleanup(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    outside = tmp_path / "cleanup-outside"
    outside.mkdir(mode=0o711)
    outside_sentinel = outside / "sentinel"
    outside_sentinel.write_bytes(b"cleanup outside exact\n")
    outside_sentinel.chmod(0o640)
    outside_stat = outside_sentinel.stat()
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_open = installer.os.open
    original_unlink = installer.os.unlink
    original_rmdir = installer.os.rmdir
    original_fsync = installer.os.fsync
    captured = []
    rollback_active = False
    fsync_failed = False
    env_fsync_attempted = False
    events = []

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def fd_identity(descriptor: int) -> tuple[int, int]:
        observed = installer.os.fstat(descriptor)
        assert stat.S_ISDIR(observed.st_mode)
        return observed.st_dev, observed.st_ino

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = fd_path(descriptor)
        if observed is not None and target.environment in (
            observed,
            *observed.parents,
        ):
            captured.append(descriptor)
        return descriptor

    def tracked_unlink(path, *, dir_fd=None) -> None:
        parent = fd_path(dir_fd) if dir_fd is not None else None
        observed = installer.os.stat(
            path,
            dir_fd=dir_fd,
            follow_symlinks=False,
        )
        original_unlink(path, dir_fd=dir_fd)
        if rollback_active and parent is not None and ".i154-stage-" in str(parent):
            kind = "symlink" if stat.S_ISLNK(observed.st_mode) else "regular"
            events.append(("mutation", fd_identity(dir_fd), kind))

    def tracked_rmdir(path, *, dir_fd=None) -> None:
        parent = fd_path(dir_fd) if dir_fd is not None else None
        original_rmdir(path, dir_fd=dir_fd)
        if rollback_active and parent is not None:
            if ".i154-stage-" in str(parent) or str(path).startswith(
                ".i154-stage-"
            ):
                events.append(("mutation", fd_identity(dir_fd), "directory"))

    def tracked_fsync(descriptor: int) -> None:
        nonlocal fsync_failed, env_fsync_attempted
        path = fd_path(descriptor)
        if rollback_active and path is not None:
            if ".i154-stage-" in str(path):
                identity = fd_identity(descriptor)
                original_fsync(descriptor)
                events.append(("fsync", identity, "directory"))
                if not fsync_failed:
                    fsync_failed = True
                    raise RuntimeError("injected stage entry parent fsync")
                return
            if path == target.environment:
                identity = fd_identity(descriptor)
                original_fsync(descriptor)
                if (
                    events
                    and events[-1][0] == "mutation"
                    and events[-1][1] == identity
                ):
                    env_fsync_attempted = True
                    events.append(("fsync", identity, "directory"))
                return
        original_fsync(descriptor)

    def fail_before_publish(seam: str, stage_or_destination: Path) -> None:
        nonlocal rollback_active
        if seam == "after_stage_directory":
            (stage_or_destination / "outside-link").symlink_to(outside_sentinel)
        elif seam == "before_publish:0":
            rollback_active = True
            raise RuntimeError("injected cleanup origin")

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "unlink", tracked_unlink)
    monkeypatch.setattr(installer.os, "rmdir", tracked_rmdir)
    monkeypatch.setattr(installer.os, "fsync", tracked_fsync)
    with pytest.raises(
        installer.I154WheelInstallError,
        match="composite rollback failed",
    ) as error:
        installer.apply_install_plan(plan, fail_before_publish)
    assert isinstance(error.value.__cause__, RuntimeError)
    assert str(error.value.__cause__) == "injected cleanup origin"
    assert "stage cleanup durability count=1" in str(error.value)
    assert "stage-entry-parent-fsync:" in str(error.value)
    assert fsync_failed and env_fsync_attempted
    kinds = {event[2] for event in events if event[0] == "mutation"}
    assert {"regular", "symlink", "directory"} <= kinds
    assert len(events) % 2 == 0
    for mutation, durable in zip(events[::2], events[1::2], strict=True):
        assert mutation[0] == "mutation" and durable[0] == "fsync"
        assert mutation[1] == durable[1]
    for descriptor in captured:
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF
    final_outside = outside_sentinel.stat()
    assert outside_sentinel.read_bytes() == b"cleanup outside exact\n"
    assert (final_outside.st_dev, final_outside.st_ino) == (
        outside_stat.st_dev,
        outside_stat.st_ino,
    )
    assert final_outside.st_nlink == outside_stat.st_nlink
    assert stat.S_IMODE(final_outside.st_mode) == 0o640
    assert stat.S_IMODE(outside.stat().st_mode) == 0o711
    assert list(outside.iterdir()) == [outside_sentinel]
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))


def test_stage_child_rmdir_fsync_failure_finishes_forward_cleanup(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"child rmdir sentinel\n")
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(
            item.destination
            for wheel_plan in plan.wheels
            for item in wheel_plan.files
        ),
        *(item.destination for item in plan.generated_files),
    }
    original_rmdir = installer.os.rmdir
    original_fsync = installer.os.fsync
    child_rmdir_parent = None
    fsync_failed = False
    stage_root_rmdirs = 0
    env_fsync_attempted = False

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def fd_identity(descriptor: int) -> tuple[int, int]:
        observed = installer.os.fstat(descriptor)
        return observed.st_dev, observed.st_ino

    def tracked_rmdir(path, *, dir_fd=None) -> None:
        nonlocal child_rmdir_parent, stage_root_rmdirs
        parent = fd_path(dir_fd) if dir_fd is not None else None
        original_rmdir(path, dir_fd=dir_fd)
        if parent is not None and ".i154-stage-" in str(parent):
            if child_rmdir_parent is None:
                child_rmdir_parent = fd_identity(dir_fd)
        elif str(path).startswith(".i154-stage-"):
            stage_root_rmdirs += 1

    def fail_child_rmdir_fsync(descriptor: int) -> None:
        nonlocal fsync_failed, env_fsync_attempted
        path = fd_path(descriptor)
        if (
            child_rmdir_parent is not None
            and not fsync_failed
            and fd_identity(descriptor) == child_rmdir_parent
        ):
            original_fsync(descriptor)
            fsync_failed = True
            raise RuntimeError("injected child rmdir parent fsync")
        if path == target.environment and stage_root_rmdirs:
            env_fsync_attempted = True
        original_fsync(descriptor)

    monkeypatch.setattr(installer.os, "rmdir", tracked_rmdir)
    monkeypatch.setattr(installer.os, "fsync", fail_child_rmdir_fsync)
    with pytest.raises(
        installer.I154WheelInstallError,
        match="stage cleanup durability",
    ) as error:
        installer.apply_install_plan(plan)
    assert error.value.__cause__ is None
    assert "stage cleanup durability count=1" in str(error.value)
    assert "stage-child-parent-fsync:" in str(error.value)
    assert fsync_failed and env_fsync_attempted
    assert stage_root_rmdirs == 1
    assert sentinel.read_bytes() == b"child rmdir sentinel\n"
    assert all(not path.exists() for path in destinations)
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))


def test_stage_child_rmdir_after_effect_is_durable_and_continues(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"stage child rmdir sentinel\n")
    outside = tmp_path / "child-rmdir-outside"
    outside.mkdir(mode=0o711)
    outside_sentinel = outside / "sentinel"
    outside_sentinel.write_bytes(b"outside child rmdir exact\n")
    outside_sentinel.chmod(0o640)
    outside_stat = outside_sentinel.stat()
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(item.destination for item in plan.wheels[0].files),
        *(item.destination for item in plan.generated_files),
    }
    original_open = installer.os.open
    original_read = installer.os.read
    original_write = installer.os.write
    original_rmdir = installer.os.rmdir
    original_fsync = installer.os.fsync
    captured = []
    removed = []
    removed_parent = []
    parent_fsync = []
    outside_opens = 0
    outside_reads = 0
    outside_writes = 0
    rollback_active = False
    forward_error = RuntimeError("injected stage child forward error")

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def is_outside(descriptor: int) -> bool:
        try:
            observed = installer.os.fstat(descriptor)
        except OSError:
            return False
        return (observed.st_dev, observed.st_ino) == (
            outside_stat.st_dev,
            outside_stat.st_ino,
        )

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal outside_opens
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed = fd_path(descriptor)
        if (
            observed is not None
            and target.environment in (observed, *observed.parents)
        ):
            captured.append(descriptor)
        if rollback_active and is_outside(descriptor):
            outside_opens += 1
        return descriptor

    def tracked_read(descriptor: int, size: int) -> bytes:
        nonlocal outside_reads
        if rollback_active and is_outside(descriptor):
            outside_reads += 1
        return original_read(descriptor, size)

    def tracked_write(descriptor: int, raw: bytes) -> int:
        nonlocal outside_writes
        if rollback_active and is_outside(descriptor):
            outside_writes += 1
        return original_write(descriptor, raw)

    def rmdir_after_effect(path, *, dir_fd=None) -> None:
        parent = fd_path(dir_fd) if dir_fd is not None else None
        if (
            rollback_active
            and not removed
            and parent is not None
            and ".i154-stage-" in str(parent)
        ):
            observed = installer.os.fstat(dir_fd)
            removed.append(parent / str(path))
            removed_parent.append((observed.st_dev, observed.st_ino))
            original_rmdir(path, dir_fd=dir_fd)
            raise RuntimeError("injected stage child rmdir after effect")
        original_rmdir(path, dir_fd=dir_fd)

    def tracked_fsync(descriptor: int) -> None:
        observed = installer.os.fstat(descriptor)
        identity = observed.st_dev, observed.st_ino
        if removed and removed_parent == [identity] and not parent_fsync:
            with pytest.raises(FileNotFoundError):
                installer.os.stat(
                    removed[0].name,
                    dir_fd=descriptor,
                    follow_symlinks=False,
                )
            parent_fsync.append(identity)
        original_fsync(descriptor)

    def fail_after_publication(seam: str, stage_or_path: Path) -> None:
        nonlocal rollback_active
        if seam == "after_stage_directory":
            (stage_or_path / "extra-empty").mkdir()
            (stage_or_path / "outside-link").symlink_to(outside_sentinel)
        elif seam == "before_finalize":
            rollback_active = True
            raise forward_error

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    monkeypatch.setattr(installer.os, "rmdir", rmdir_after_effect)
    monkeypatch.setattr(installer.os, "fsync", tracked_fsync)
    with pytest.raises(
        installer.I154WheelInstallError,
        match="composite rollback failed",
    ) as error:
        installer.apply_install_plan(plan, fail_after_publication)
    assert error.value.__cause__ is forward_error
    assert "stage-child-rmdir:" in str(error.value)
    assert "injected stage child rmdir after effect" in str(error.value)
    assert len(removed) == 1 and not removed[0].exists()
    assert parent_fsync == removed_parent
    assert outside_opens == outside_reads == outside_writes == 0
    final_outside = outside_sentinel.stat()
    assert outside_sentinel.read_bytes() == b"outside child rmdir exact\n"
    assert (final_outside.st_dev, final_outside.st_ino) == (
        outside_stat.st_dev,
        outside_stat.st_ino,
    )
    assert final_outside.st_nlink == outside_stat.st_nlink
    assert stat.S_IMODE(final_outside.st_mode) == 0o640
    assert list(outside.iterdir()) == [outside_sentinel]
    assert all(not path.exists() for path in destinations)
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))
    assert sentinel.read_bytes() == b"stage child rmdir sentinel\n"
    for descriptor in captured:
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF


def test_stage_child_replacement_quarantine_survives_outer_retry(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    outside = tmp_path / "quarantine-outside"
    outside.mkdir(mode=0o711)
    outside_sentinel = outside / "sentinel"
    outside_sentinel.write_bytes(b"quarantine outside exact\n")
    outside_sentinel.chmod(0o640)
    outside_stat = outside.stat()
    sentinel_stat = outside_sentinel.stat()
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(item.destination for item in plan.wheels[0].files),
        *(item.destination for item in plan.generated_files),
    }
    original_open = installer.os.open
    original_read = installer.os.read
    original_write = installer.os.write
    original_unlink = installer.os.unlink
    original_rmdir = installer.os.rmdir
    original_raise_cleanup = installer._raise_cleanup_durability
    captured = []
    cleanup_errors = []
    stage_root = None
    owned_renamed = None
    replacement = None
    quarantined = set()
    wrapper_calls = 0
    actual_rmdir_calls = 0
    quarantined_unlinks = 0
    outside_opens = 0
    outside_reads = 0
    outside_writes = 0
    cleanup_active = False

    def fd_identity(descriptor: int) -> tuple[int, int] | None:
        try:
            observed = installer.os.fstat(descriptor)
        except OSError:
            return None
        return observed.st_dev, observed.st_ino

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    outside_identities = {
        (outside_stat.st_dev, outside_stat.st_ino),
        (sentinel_stat.st_dev, sentinel_stat.st_ino),
    }

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal outside_opens
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed_path = fd_path(descriptor)
        if (
            observed_path is not None
            and target.environment in (observed_path, *observed_path.parents)
        ):
            captured.append(descriptor)
        if cleanup_active and fd_identity(descriptor) in outside_identities:
            outside_opens += 1
        return descriptor

    def tracked_read(descriptor: int, size: int) -> bytes:
        nonlocal outside_reads
        if cleanup_active and fd_identity(descriptor) in outside_identities:
            outside_reads += 1
        return original_read(descriptor, size)

    def tracked_write(descriptor: int, raw: bytes) -> int:
        nonlocal outside_writes
        if cleanup_active and fd_identity(descriptor) in outside_identities:
            outside_writes += 1
        return original_write(descriptor, raw)

    def tracked_unlink(path, *, dir_fd=None) -> None:
        nonlocal quarantined_unlinks
        try:
            observed = installer.os.stat(
                path,
                dir_fd=dir_fd,
                follow_symlinks=False,
            )
        except OSError:
            observed = None
        if observed is not None and (
            observed.st_dev,
            observed.st_ino,
        ) in quarantined:
            quarantined_unlinks += 1
        original_unlink(path, dir_fd=dir_fd)

    def replace_instead_of_rmdir(path, *, dir_fd=None) -> None:
        nonlocal actual_rmdir_calls, owned_renamed, replacement
        nonlocal wrapper_calls
        parent = fd_path(dir_fd) if dir_fd is not None else None
        if cleanup_active and str(path) == "attack-child" and not quarantined:
            wrapper_calls += 1
            before = installer.os.stat(
                path,
                dir_fd=dir_fd,
                follow_symlinks=False,
            )
            installer.os.rename(
                path,
                "owned-renamed",
                src_dir_fd=dir_fd,
                dst_dir_fd=dir_fd,
            )
            installer.os.symlink(outside, path, dir_fd=dir_fd)
            owned_renamed = parent / "owned-renamed"
            replacement = parent / str(path)
            after = installer.os.stat(
                path,
                dir_fd=dir_fd,
                follow_symlinks=False,
            )
            quarantined.update({
                (before.st_dev, before.st_ino),
                (after.st_dev, after.st_ino),
            })
            raise RuntimeError("injected stage child replacement")
        if str(path) in {"attack-child", "owned-renamed"}:
            actual_rmdir_calls += 1
        original_rmdir(path, dir_fd=dir_fd)

    def track_cleanup_error(errors) -> None:
        try:
            original_raise_cleanup(errors)
        except installer.I154WheelInstallError as error:
            cleanup_errors.append(error)
            raise

    def arm_forward_cleanup(seam: str, stage_or_path: Path) -> None:
        nonlocal cleanup_active, stage_root
        if seam == "after_stage_directory":
            stage_root = stage_or_path
            (stage_or_path / "attack-child").mkdir()
            (stage_or_path / "safe-sibling").mkdir()
        elif seam == "before_stage_cleanup":
            cleanup_active = True

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    monkeypatch.setattr(installer.os, "unlink", tracked_unlink)
    monkeypatch.setattr(installer.os, "rmdir", replace_instead_of_rmdir)
    monkeypatch.setattr(installer, "_raise_cleanup_durability", track_cleanup_error)
    try:
        with pytest.raises(
            installer.I154WheelInstallError,
            match="composite rollback failed",
        ) as error:
            installer.apply_install_plan(plan, arm_forward_cleanup)
        assert cleanup_errors and error.value.__cause__ is cleanup_errors[0]
        combined = str(error.value) + " | " + str(cleanup_errors[0])
        assert "stage-child-rmdir-replacement:attack-child" in combined
        assert "stage-quarantine-preserved:" in str(error.value)
        assert wrapper_calls == 1 and actual_rmdir_calls == 0
        assert quarantined_unlinks == 0
        assert outside_opens == outside_reads == outside_writes == 0
        assert owned_renamed is not None and owned_renamed.is_dir()
        assert replacement is not None and replacement.is_symlink()
        assert stage_root is not None and stage_root.is_dir()
        assert set(stage_root.iterdir()) == {owned_renamed, replacement}
        assert all(not path.exists() for path in destinations)
        assert not target.purelib.exists()
        final_outside = outside_sentinel.stat()
        assert outside_sentinel.read_bytes() == b"quarantine outside exact\n"
        assert (final_outside.st_dev, final_outside.st_ino) == (
            sentinel_stat.st_dev,
            sentinel_stat.st_ino,
        )
        assert final_outside.st_nlink == sentinel_stat.st_nlink
        assert stat.S_IMODE(final_outside.st_mode) == 0o640
        assert list(outside.iterdir()) == [outside_sentinel]
        for descriptor in captured:
            with pytest.raises(OSError) as descriptor_error:
                installer.os.fstat(descriptor)
            assert descriptor_error.value.errno == errno.EBADF
    finally:
        if replacement is not None and replacement.is_symlink():
            original_unlink(replacement)
        if owned_renamed is not None and owned_renamed.is_dir():
            original_rmdir(owned_renamed)
        if stage_root is not None and stage_root.is_dir():
            original_rmdir(stage_root)


def test_stage_child_close_after_effect_continues_cleanup(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"child close sentinel\n")
    outside = tmp_path / "child-close-outside"
    outside.mkdir(mode=0o711)
    outside_sentinel = outside / "sentinel"
    outside_sentinel.write_bytes(b"child close outside exact\n")
    outside_sentinel.chmod(0o640)
    outside_stat = outside_sentinel.stat()
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(item.destination for item in plan.wheels[0].files),
        *(item.destination for item in plan.generated_files),
    }
    original_open = installer.os.open
    original_close = installer.os.close
    original_read = installer.os.read
    original_write = installer.os.write
    captured = []
    close_child_identity = None
    close_calls = 0
    outside_opens = 0
    outside_reads = 0
    outside_writes = 0
    cleanup_active = False
    forward_error = RuntimeError("injected child close forward error")

    def identity(descriptor: int) -> tuple[int, int] | None:
        try:
            observed = installer.os.fstat(descriptor)
        except OSError:
            return None
        return observed.st_dev, observed.st_ino

    outside_identity = (outside_stat.st_dev, outside_stat.st_ino)

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal outside_opens
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        try:
            observed_path = Path(installer.os.readlink(
                f"/proc/self/fd/{descriptor}"
            ))
        except OSError:
            observed_path = None
        if observed_path is not None and target.environment in (
            observed_path,
            *observed_path.parents,
        ):
            captured.append(descriptor)
        if cleanup_active and identity(descriptor) == outside_identity:
            outside_opens += 1
        return descriptor

    def close_after_effect(descriptor: int) -> None:
        nonlocal close_calls
        if (
            cleanup_active
            and close_calls == 0
            and identity(descriptor) == close_child_identity
        ):
            close_calls += 1
            original_close(descriptor)
            raise RuntimeError("injected stage child close after effect")
        original_close(descriptor)

    def tracked_read(descriptor: int, size: int) -> bytes:
        nonlocal outside_reads
        if cleanup_active and identity(descriptor) == outside_identity:
            outside_reads += 1
        return original_read(descriptor, size)

    def tracked_write(descriptor: int, raw: bytes) -> int:
        nonlocal outside_writes
        if cleanup_active and identity(descriptor) == outside_identity:
            outside_writes += 1
        return original_write(descriptor, raw)

    def fail_before_publish(seam: str, stage_or_path: Path) -> None:
        nonlocal cleanup_active, close_child_identity
        if seam == "after_stage_directory":
            child = stage_or_path / "close-child"
            child.mkdir()
            close_child_identity = (
                child.stat().st_dev,
                child.stat().st_ino,
            )
            (stage_or_path / "safe-child").mkdir()
            (stage_or_path / "outside-link").symlink_to(outside_sentinel)
        elif seam == "before_publish:0":
            cleanup_active = True
            raise forward_error

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "close", close_after_effect)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    with pytest.raises(
        installer.I154WheelInstallError,
        match="composite rollback failed",
    ) as error:
        installer.apply_install_plan(plan, fail_before_publish)
    assert error.value.__cause__ is forward_error
    assert "stage-child-close:close-child" in str(error.value)
    assert "injected stage child close after effect" in str(error.value)
    assert close_calls == 1
    assert outside_opens == outside_reads == outside_writes == 0
    final_outside = outside_sentinel.stat()
    assert outside_sentinel.read_bytes() == b"child close outside exact\n"
    assert (final_outside.st_dev, final_outside.st_ino) == outside_identity
    assert final_outside.st_nlink == outside_stat.st_nlink
    assert stat.S_IMODE(final_outside.st_mode) == 0o640
    assert list(outside.iterdir()) == [outside_sentinel]
    assert all(not path.exists() for path in destinations)
    assert not target.purelib.exists()
    assert not list(target.environment.glob(".i154-stage-*"))
    assert sentinel.read_bytes() == b"child close sentinel\n"
    for descriptor in captured:
        with pytest.raises(OSError) as descriptor_error:
            installer.os.fstat(descriptor)
        assert descriptor_error.value.errno == errno.EBADF


def test_persistent_stage_child_close_retains_one_exact_fd(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    sentinel = target.environment / "sentinel"
    sentinel.write_bytes(b"persistent child close sentinel\n")
    outside = tmp_path / "persistent-child-outside"
    outside.mkdir(mode=0o711)
    outside_sentinel = outside / "sentinel"
    outside_sentinel.write_bytes(b"persistent child outside exact\n")
    outside_sentinel.chmod(0o640)
    outside_stat = outside_sentinel.stat()
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    destinations = {
        *(item.destination for item in plan.wheels[0].files),
        *(item.destination for item in plan.generated_files),
    }
    original_open = installer.os.open
    original_close = installer.os.close
    original_read = installer.os.read
    original_write = installer.os.write
    original_close_resources = installer._close_resources
    captured = []
    retained = []
    reservations = []
    close_attempts = 0
    final_close_calls = 0
    child_identity = None
    outside_opens = 0
    outside_reads = 0
    outside_writes = 0
    cleanup_active = False
    forward_error = RuntimeError("injected persistent child forward error")

    def identity(descriptor: int) -> tuple[int, int] | None:
        try:
            observed = installer.os.fstat(descriptor)
        except OSError:
            return None
        return observed.st_dev, observed.st_ino

    outside_identity = (outside_stat.st_dev, outside_stat.st_ino)

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal outside_opens
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        try:
            observed_path = Path(installer.os.readlink(
                f"/proc/self/fd/{descriptor}"
            ))
        except OSError:
            observed_path = None
        if (
            observed_path is not None
            and target.environment in (observed_path, *observed_path.parents)
        ):
            captured.append(descriptor)
        if cleanup_active and identity(descriptor) == child_identity:
            retained.append(descriptor)
        if cleanup_active and identity(descriptor) == outside_identity:
            outside_opens += 1
        return descriptor

    def refuse_child_close(descriptor: int) -> None:
        nonlocal close_attempts
        if identity(descriptor) == child_identity:
            close_attempts += 1
            raise RuntimeError("injected persistent stage child close")
        original_close(descriptor)

    def tracked_read(descriptor: int, size: int) -> bytes:
        nonlocal outside_reads
        if cleanup_active and identity(descriptor) == outside_identity:
            outside_reads += 1
        return original_read(descriptor, size)

    def tracked_write(descriptor: int, raw: bytes) -> int:
        nonlocal outside_writes
        if cleanup_active and identity(descriptor) == outside_identity:
            outside_writes += 1
        return original_write(descriptor, raw)

    def track_final_resources(source_files, reservation, environment_fd):
        reservations.append(reservation)
        assert reservation.unreleased_child_fds == retained
        return original_close_resources(
            source_files,
            reservation,
            environment_fd,
        )

    def fail_before_publish(seam: str, stage_or_path: Path) -> None:
        nonlocal child_identity, cleanup_active
        if seam == "after_stage_directory":
            child = stage_or_path / "persistent-child"
            child.mkdir()
            observed = child.stat()
            child_identity = observed.st_dev, observed.st_ino
            (stage_or_path / "safe-child").mkdir()
            (stage_or_path / "outside-link").symlink_to(outside_sentinel)
        elif seam == "before_publish:0":
            cleanup_active = True
            raise forward_error

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "close", refuse_child_close)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    monkeypatch.setattr(installer, "_close_resources", track_final_resources)
    try:
        with pytest.raises(installer.I154WheelInstallError) as error:
            installer.apply_install_plan(plan, fail_before_publish)
        expected = (
            "i154 resource close failed during active failure count=3: "
            "stage-child:RuntimeError:injected persistent stage child close"
            " | stage-child:retry:RuntimeError:injected persistent stage "
            "child close | stage-child:unreleased"
        )
        assert str(error.value) == expected
        assert isinstance(error.value.__cause__, installer.I154WheelInstallError)
        assert error.value.__cause__.__cause__ is forward_error
        assert "stage-child-close:persistent-child" in str(
            error.value.__cause__
        )
        assert "committed install resource close" not in str(error.value)
        assert len(retained) == 1 and len(reservations) == 1
        assert reservations[0].unreleased_child_fds == retained
        assert close_attempts == 3
        observed = installer.os.fstat(retained[0])
        assert (observed.st_dev, observed.st_ino) == child_identity
        retained_path = installer.os.readlink(
            f"/proc/self/fd/{retained[0]}"
        )
        assert retained_path.endswith("/persistent-child (deleted)")
        for descriptor in captured:
            if descriptor == retained[0]:
                continue
            with pytest.raises(OSError) as descriptor_error:
                installer.os.fstat(descriptor)
            assert descriptor_error.value.errno == errno.EBADF
        assert all(not path.exists() for path in destinations)
        assert not target.purelib.exists()
        assert not list(target.environment.glob(".i154-stage-*"))
        assert sentinel.read_bytes() == b"persistent child close sentinel\n"
        assert outside_opens == outside_reads == outside_writes == 0
        final_outside = outside_sentinel.stat()
        assert outside_sentinel.read_bytes() == b"persistent child outside exact\n"
        assert (final_outside.st_dev, final_outside.st_ino) == outside_identity
        assert final_outside.st_nlink == outside_stat.st_nlink
        assert stat.S_IMODE(final_outside.st_mode) == 0o640
        assert list(outside.iterdir()) == [outside_sentinel]
    finally:
        if retained:
            final_close_calls += 1
            original_close(retained[0])
    assert final_close_calls == 1
    with pytest.raises(OSError) as closed_error:
        installer.os.fstat(retained[0])
    assert closed_error.value.errno == errno.EBADF


def test_stage_child_identity_mismatch_preserves_only_uncertain_subtree(
    tmp_path: Path,
    monkeypatch,
) -> None:
    wheel = _wheel(tmp_path / "wheel")
    target = _materialized_target(tmp_path)
    outside = tmp_path / "identity-outside"
    outside.mkdir(mode=0o711)
    outside_sentinel = outside / "sentinel"
    outside_sentinel.write_bytes(b"identity outside exact\n")
    outside_sentinel.chmod(0o640)
    outside_stat = outside_sentinel.stat()
    plan = installer.preflight_install(
        (_expected(wheel),),
        target,
        frozenset({Tag("py3", "none", "any")}),
    )
    original_open = installer.os.open
    original_read = installer.os.read
    original_write = installer.os.write
    original_fstat = installer.os.fstat
    original_rmdir = installer.os.rmdir
    original_fsync = installer.os.fsync
    original_remove_stage_root = installer._remove_stage_root
    captured = []
    stage_root = None
    uncertain = None
    marker = None
    marker_stat = None
    cleanup_active = False
    mismatch_count = 0
    stage_root_rmdir_failures = 0
    environment_fsync_in_remove = 0
    inside_remove_stage_root = False
    outside_opens = 0
    outside_reads = 0
    outside_writes = 0

    def fd_path(descriptor: int) -> Path | None:
        try:
            return Path(installer.os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return None

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal outside_opens
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        observed_stat = original_fstat(descriptor)
        if cleanup_active and (
            observed_stat.st_dev,
            observed_stat.st_ino,
        ) == (outside_stat.st_dev, outside_stat.st_ino):
            outside_opens += 1
        observed = fd_path(descriptor)
        if observed is not None and target.environment in (
            observed,
            *observed.parents,
        ):
            captured.append(descriptor)
        return descriptor

    def tracked_read(descriptor: int, size: int) -> bytes:
        nonlocal outside_reads
        observed = original_fstat(descriptor)
        if cleanup_active and (observed.st_dev, observed.st_ino) == (
            outside_stat.st_dev,
            outside_stat.st_ino,
        ):
            outside_reads += 1
        return original_read(descriptor, size)

    def tracked_write(descriptor: int, payload: bytes) -> int:
        nonlocal outside_writes
        observed = original_fstat(descriptor)
        if cleanup_active and (observed.st_dev, observed.st_ino) == (
            outside_stat.st_dev,
            outside_stat.st_ino,
        ):
            outside_writes += 1
        return original_write(descriptor, payload)

    def mismatched_fstat(descriptor: int):
        nonlocal mismatch_count
        observed = original_fstat(descriptor)
        path = fd_path(descriptor)
        if (
            cleanup_active
            and uncertain is not None
            and path == uncertain
        ):
            values = list(observed)
            values[stat.ST_INO] += 1
            mismatch_count += 1
            return installer.os.stat_result(values)
        return observed

    def tracked_rmdir(path, *, dir_fd=None) -> None:
        nonlocal stage_root_rmdir_failures
        try:
            original_rmdir(path, dir_fd=dir_fd)
        except OSError:
            parent = fd_path(dir_fd) if dir_fd is not None else None
            if (
                stage_root is not None
                and parent == target.environment
                and str(path) == stage_root.name
            ):
                stage_root_rmdir_failures += 1
            raise

    def tracked_fsync(descriptor: int) -> None:
        nonlocal environment_fsync_in_remove
        if inside_remove_stage_root and fd_path(descriptor) == target.environment:
            environment_fsync_in_remove += 1
        original_fsync(descriptor)

    def tracked_remove_stage_root(*args, **kwargs) -> None:
        nonlocal inside_remove_stage_root
        inside_remove_stage_root = True
        try:
            original_remove_stage_root(*args, **kwargs)
        finally:
            inside_remove_stage_root = False

    def install_uncertain_and_fail(seam: str, path: Path) -> None:
        nonlocal stage_root, uncertain, marker, marker_stat, cleanup_active
        if seam == "after_stage_directory":
            stage_root = path
            uncertain = path / "uncertain"
            uncertain.mkdir(mode=0o755)
            marker = uncertain / "marker"
            marker.write_bytes(b"uncertain marker\n")
            marker.chmod(0o640)
            marker_stat = marker.stat()
        elif seam == "before_stage_cleanup":
            cleanup_active = True

    monkeypatch.setattr(installer.os, "open", tracked_open)
    monkeypatch.setattr(installer.os, "read", tracked_read)
    monkeypatch.setattr(installer.os, "write", tracked_write)
    monkeypatch.setattr(installer.os, "fstat", mismatched_fstat)
    monkeypatch.setattr(installer.os, "rmdir", tracked_rmdir)
    monkeypatch.setattr(installer.os, "fsync", tracked_fsync)
    monkeypatch.setattr(installer, "_remove_stage_root", tracked_remove_stage_root)
    try:
        with pytest.raises(
            installer.I154WheelInstallError,
            match="composite rollback failed",
        ) as error:
            installer.apply_install_plan(plan, install_uncertain_and_fail)
        assert isinstance(
            error.value.__cause__,
            installer.I154WheelInstallError,
        )
        assert "stage cleanup durability count=2" in str(error.value.__cause__)
        assert "stage cleanup durability count=2" in str(error.value)
        assert "stage-child-identity:uncertain" in str(error.value)
        assert "stage-root-rmdir:" in str(error.value)
        assert mismatch_count == 2 and stage_root_rmdir_failures == 2
        assert environment_fsync_in_remove == 0
        assert (outside_opens, outside_reads, outside_writes) == (0, 0, 0)
        for descriptor in captured:
            with pytest.raises(OSError) as descriptor_error:
                original_fstat(descriptor)
            assert descriptor_error.value.errno == errno.EBADF
        assert stage_root is not None and uncertain is not None and marker is not None
        assert list(stage_root.iterdir()) == [uncertain]
        assert list(uncertain.iterdir()) == [marker]
        assert marker.read_bytes() == b"uncertain marker\n"
        final_marker = marker.stat()
        assert marker_stat is not None
        assert (final_marker.st_dev, final_marker.st_ino) == (
            marker_stat.st_dev,
            marker_stat.st_ino,
        )
        assert final_marker.st_nlink == marker_stat.st_nlink
        assert stat.S_IMODE(final_marker.st_mode) == 0o640
        final_outside = outside_sentinel.stat()
        assert outside_sentinel.read_bytes() == b"identity outside exact\n"
        assert (final_outside.st_dev, final_outside.st_ino) == (
            outside_stat.st_dev,
            outside_stat.st_ino,
        )
        assert final_outside.st_nlink == outside_stat.st_nlink
        assert stat.S_IMODE(final_outside.st_mode) == 0o640
        assert stat.S_IMODE(outside.stat().st_mode) == 0o711
        assert list(outside.iterdir()) == [outside_sentinel]
        assert not target.purelib.exists()
    finally:
        if marker is not None:
            marker.unlink(missing_ok=True)
        if uncertain is not None and uncertain.exists():
            uncertain.rmdir()
        if stage_root is not None and stage_root.exists():
            stage_root.rmdir()


def test_frozen_i152_exact46_read_only_shape(tmp_path: Path) -> None:
    expected = installer.frozen_i152_expected_wheels(Path.cwd())
    target_root = tmp_path / "exact-target"
    site = target_root / "lib/python3.11/site-packages"
    target = installer.TargetScheme(
        target_root,
        target_root / "bin/python",
        site,
        site,
        target_root / "bin",
        target_root,
        target_root / "include",
    )
    plan = installer.preflight_frozen_i152(Path.cwd(), target)
    assert len(expected) == len(plan.wheels) == 46
    assert sum(item.physical_path.suffix == ".body" for item in expected) == 17
    numpy = next(wheel for wheel in plan.wheels if wheel.project == "numpy")
    assert (numpy.version, numpy.expected.sha256) == (
        "2.4.4",
        installer.I152_NUMPY_WHEEL_SHA256,
    )
    assert sum(wheel.root_scheme == "purelib" for wheel in plan.wheels) == 34
    assert sum(wheel.root_scheme == "platlib" for wheel in plan.wheels) == 12
    data_files = [
        item
        for wheel in plan.wheels
        for item in wheel.files
        if ".data/data/" in item.archive_path
    ]
    observed_data = [
        (item.project, item.archive_path, item.destination) for item in data_files
    ]
    assert observed_data == [
        (
            "sympy",
            "sympy-1.14.0.data/data/share/man/man1/isympy.1",
            target_root / "share/man/man1/isympy.1",
        )
    ]
    assert sum(bool(wheel.entry_point_groups) for wheel in plan.wheels) == 19
    assert len(plan.console_scripts) == 17
    console_counts = {}
    for item in plan.console_scripts:
        console_counts[item.project] = console_counts.get(item.project, 0) + 1
    assert console_counts == {
        "charset-normalizer": 1,
        "filecheck": 1,
        "helion": 1,
        "httpx": 1,
        "huggingface-hub": 3,
        "markdown-it-py": 1,
        "numpy": 2,
        "pygments": 1,
        "sympy": 1,
        "torch": 2,
        "tqdm": 1,
        "transformers": 1,
        "typer": 1,
    }
    wheels = {wheel.project: wheel for wheel in plan.wheels}
    empty_script_groups = ("console_scripts", "gui_scripts")
    assert wheels["annotated-doc"].entry_point_groups == empty_script_groups
    assert wheels["annotated-doc"].console_scripts == ()
    assert wheels["typer-slim"].entry_point_groups == empty_script_groups
    assert wheels["typer-slim"].console_scripts == ()
    non_console_groups = {
        wheel.project: tuple(
            group
            for group in wheel.entry_point_groups
            if group not in {"console_scripts", "gui_scripts"}
        )
        for wheel in plan.wheels
        if any(
            group not in {"console_scripts", "gui_scripts"}
            for group in wheel.entry_point_groups
        )
    }
    assert non_console_groups == {
        "anyio": ("pytest11",),
        "huggingface-hub": ("fsspec.specs",),
        "jinja2": ("babel.extractors",),
        "networkx": ("networkx.backends",),
        "numpy": ("array_api", "pkg_config", "pyinstaller40"),
        "setuptools": (
            "distutils.commands",
            "distutils.setup_keywords",
            "egg_info.writers",
            "setuptools.finalize_distribution_options",
        ),
        "torch": ("torchrun.logs_specs",),
    }
    assert plan.preexisting_pyc_count == 1
    assert plan.generated_pyc_count == 0
    assert not target_root.exists()
