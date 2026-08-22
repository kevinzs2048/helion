"""Board-free I152 exact dependency-wheelhouse validator and receipt."""

from __future__ import annotations

import hashlib
from email.parser import BytesParser
import json
import os
from pathlib import Path
import posixpath
import stat
import tarfile
import tempfile
from typing import Final, NoReturn
from urllib.parse import urlparse
import zipfile

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

from test import qualcomm_e2e_m11_i151_packaging_extra_parent as i151


SCHEMA: Final = "qualcomm-e2e-m11-i152-exact-wheelhouse-code-gate-v1"
STATUS: Final = "I152_EXACT_WHEELHOUSE_CODE_READY_INSTALL_PHYSICAL_BLOCKED"
PURPOSE: Final = "M11-I152-EXACT-DEPENDENCY-WHEELHOUSE"
OUTPUT_ENV: Final = "HELION_I152_EXACT_WHEELHOUSE_OUTPUT"
RECEIPT_BASENAME: Final = "i152_exact_wheelhouse_code_gate_receipt.json"
MANIFEST_BASENAME: Final = (
    "qualcomm_e2e_m11_i152_exact_wheelhouse_contract.json"
)
MANIFEST_RAW_SHA256: Final = (
    "957f9fb7cc182147a3e94efc08a519bf88b1144024db909a70dc60dadc05d23f"
)
EVIDENCE_ROOT: Final = Path(
    "/home/kevin/.helion/i152-exact-wheelhouse-20260811-NxwcfjHf"
)
WHEELHOUSE: Final = EVIDENCE_ROOT / "wheels"
SOURCE_FILES: Final = i151.SOURCE_FILES + (
    f"test/{MANIFEST_BASENAME}",
    "test/qualcomm_e2e_m11_i152_exact_wheelhouse_parent.py",
    "test/test_qualcomm_hexagon_e2e_m11_i152_exact_wheelhouse_contract.py",
    "test/test_qualcomm_hexagon_e2e_m11_i152_exact_wheelhouse_parent.py",
    "test/test_qualcomm_hexagon_e2e_m11_i152_source_seal.py",
)
RECEIPT_FIELDS: Final = {
    "schema",
    "status",
    "purpose",
    "qualification_scope",
    "board_or_adb_executed",
    "package_install_executed",
    "pip_subcommand_executed",
    "network_access_used",
    "manual_wheel_mutation_used",
    "code_ready",
    "physical_pass",
    "dependency_closure_physical_pass",
    "release_blocked",
    "qualification_authorized",
    "historical_i151_binding",
    "manifest_binding",
    "wheelhouse_binding",
    "source_files",
    "source_checkpoint_count",
    "receipt_domain_sha256",
    "receipt_self_sha256",
}


class I152ExactWheelhouseError(RuntimeError):
    pass


def _fail(reason: str) -> NoReturn:
    raise I152ExactWheelhouseError(
        f"i152 exact wheelhouse gate refused: {reason}"
    ) from None


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _is_sha256(value: object) -> bool:
    return bool(
        type(value) is str
        and len(value) == 64
        and set(value) <= set("0123456789abcdef")
    )


def _regular(path: Path) -> bool:
    try:
        return path.is_absolute() and path.is_file() and not path.is_symlink()
    except OSError:
        return False


def _source_hashes(repo: Path) -> dict[str, str]:
    result = {}
    for relative in SOURCE_FILES:
        path = repo / relative
        if not _regular(path):
            _fail(f"source path is not regular: {relative}")
        result[relative] = _sha256(path.read_bytes())
    return result


def load_manifest(repo: Path) -> tuple[bytes, dict[str, object]]:
    path = repo / "test" / MANIFEST_BASENAME
    if not _regular(path):
        _fail("manifest path")
    raw = path.read_bytes()
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        _fail("manifest JSON")
    if (
        _sha256(raw) != MANIFEST_RAW_SHA256
        or type(value) is not dict
        or value.get("schema")
        != "helion.qualcomm.e2e.m11.i152.exact-wheelhouse.contract.v1"
    ):
        _fail("manifest bytes or schema")
    artifacts = value.get("artifacts")
    edges = value.get("active_edges")
    counts = value.get("counts")
    if (
        type(artifacts) is not dict
        or type(edges) is not list
        or type(counts) is not dict
        or len(artifacts) != counts.get("selected_artifacts")
        or len(edges) != counts.get("active_edges")
        or _sha256(_canonical(artifacts)) != value.get("artifact_map_sha256")
        or _sha256(_canonical(edges)) != value.get("active_edge_map_sha256")
        or _sha256(
            _canonical(
                {name: artifact["version"] for name, artifact in artifacts.items()}
            )
        )
        != value.get("selected_versions_sha256")
    ):
        _fail("manifest maps or counts")
    return raw, value


def _metadata_members(
    archive: zipfile.ZipFile,
) -> tuple[list[zipfile.ZipInfo], str, str]:
    infos = archive.infolist()
    names = [item.filename for item in infos if not item.is_dir()]
    metadata = [
        name
        for name in names
        if len(Path(name).parts) == 2
        and Path(name).parts[0].endswith(".dist-info")
        and Path(name).parts[1] == "METADATA"
    ]
    wheel = [
        name
        for name in names
        if len(Path(name).parts) == 2
        and Path(name).parts[0].endswith(".dist-info")
        and Path(name).parts[1] == "WHEEL"
    ]
    if (
        len(names) != len(set(names))
        or len(metadata) != 1
        or len(wheel) != 1
        or any(Path(name).is_absolute() or ".." in Path(name).parts for name in names)
        or any(stat.S_ISLNK(item.external_attr >> 16) for item in infos)
        or archive.testzip() is not None
    ):
        _fail("wheel archive structure")
    return infos, metadata[0], wheel[0]


def _publisher_json_matches(provenance: dict[str, object], digest: str) -> bool:
    path = Path(provenance["metadata_path"])
    if (
        not _regular(path)
        or stat.S_IMODE(path.stat().st_mode) != 0o600
        or urlparse(provenance["metadata_url"]).hostname != "pypi.org"
        or urlparse(provenance["download_url"]).hostname
        != "files.pythonhosted.org"
    ):
        return False
    raw = path.read_bytes()
    if _sha256(raw) != provenance["metadata_raw_sha256"]:
        return False
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False

    def matching_file(item: object) -> bool:
        if isinstance(item, dict):
            if (
                item.get("url") == provenance["download_url"]
                and isinstance(item.get("digests"), dict)
                and item["digests"].get("sha256") == digest
            ):
                return True
            return any(matching_file(child) for child in item.values())
        if isinstance(item, list):
            return any(matching_file(child) for child in item)
        return False

    return provenance["publisher_sha256"] == digest and matching_file(value)


def _pytorch_index_matches(provenance: dict[str, object], digest: str) -> bool:
    path = Path(provenance["index_path"])
    if (
        not _regular(path)
        or stat.S_IMODE(path.stat().st_mode) != 0o600
        or provenance["publisher_sha256"] != digest
        or urlparse(provenance["index_url"]).hostname != "download.pytorch.org"
        or urlparse(provenance["download_url"]).hostname != "download.pytorch.org"
    ):
        return False
    raw = path.read_bytes()
    href = provenance["index_href_observed"]
    return bool(
        _sha256(raw) == provenance["index_raw_sha256"]
        and type(href) is str
        and href.encode("utf-8") in raw
        and f"sha256={digest}" in href
    )


def _validate_artifact(
    name: str,
    value: dict[str, object],
) -> tuple[list[str], list[str]]:
    path = Path(value["path"])
    candidate_paths = value["candidate_paths"]
    if (
        not _regular(path)
        or type(candidate_paths) is not list
        or candidate_paths != sorted(set(candidate_paths))
        or value["candidate_count"] != len(candidate_paths)
        or str(path) != candidate_paths[0]
    ):
        _fail(f"{name} path or candidates")
    expected_raw = path.read_bytes()
    if (
        len(expected_raw) != value["size"]
        or _sha256(expected_raw) != value["sha256"]
        or any(
            not _regular(Path(candidate))
            or _sha256(Path(candidate).read_bytes()) != value["sha256"]
            for candidate in candidate_paths
        )
    ):
        _fail(f"{name} wheel bytes")
    if value["source"] in {"stage", "i151"} and (
        path.stat().st_uid != os.getuid()
        or stat.S_IMODE(path.stat().st_mode) != 0o600
    ):
        _fail(f"{name} protected artifact mode")
    try:
        archive = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile):
        _fail(f"{name} wheel ZIP")
    with archive:
        infos, metadata_name, wheel_name = _metadata_members(archive)
        metadata_raw = archive.read(metadata_name)
        wheel_raw = archive.read(wheel_name)
        metadata = BytesParser().parsebytes(metadata_raw)
        requirements = metadata.get_all("Requires-Dist", [])
        wheel_metadata = BytesParser().parsebytes(wheel_raw)
        tags = sorted(wheel_metadata.get_all("Tag", []))
    if (
        canonicalize_name(metadata.get("Name", "")) != name
        or metadata.get("Name") != value["metadata_name"]
        or metadata.get("Version") != value["version"]
        or sum(not item.is_dir() for item in infos) != value["wheel_member_count"]
        or _sha256(metadata_raw) != value["metadata_sha256"]
        or _sha256(wheel_raw) != value["wheel_metadata_sha256"]
        or len(requirements) != value["requires_dist_count"]
        or _sha256(_canonical(requirements)) != value["requires_dist_sha256"]
        or tags != value["tags"]
    ):
        _fail(f"{name} wheel identity or metadata")
    if value["source"] == "stage" and name != "torchao":
        provenance = value.get("network_provenance")
        if type(provenance) is not dict or not (
            _pytorch_index_matches(provenance, value["sha256"])
            if name == "torch"
            else _publisher_json_matches(provenance, value["sha256"])
        ):
            _fail(f"{name} publisher provenance")
    elif "network_provenance" in value:
        _fail(f"{name} unexpected network provenance")
    return requirements, value["active_extras"]


def _resolve_graph(
    manifest: dict[str, object],
    requirements: dict[str, list[str]],
) -> dict[str, object]:
    artifacts = manifest["artifacts"]
    marker_environment = default_environment()
    marker_environment.update(
        {
            key: str(value)
            for key, value in manifest["target_environment"].items()
            if key in marker_environment
        }
    )
    edges = []
    missing = set()
    conflicts = []
    for parent, artifact in artifacts.items():
        for extra in artifact["active_extras"]:
            environment = dict(marker_environment, extra=extra)
            for requirement_text in requirements[parent]:
                requirement = Requirement(requirement_text)
                if requirement.marker is not None and not requirement.marker.evaluate(
                    environment
                ):
                    continue
                dependency = canonicalize_name(requirement.name)
                edges.append(
                    {
                        "dependency": dependency,
                        "parent": parent,
                        "parent_extra": extra,
                        "requirement": requirement_text,
                    }
                )
                selected = artifacts.get(dependency)
                if selected is None:
                    missing.add(dependency)
                elif requirement.specifier and not requirement.specifier.contains(
                    Version(selected["version"]), prereleases=True
                ):
                    conflicts.append(
                        {
                            "dependency": dependency,
                            "parent": parent,
                            "requirement": requirement_text,
                            "selected_version": selected["version"],
                        }
                    )
    unique = {
        _canonical(edge).decode("utf-8"): edge
        for edge in edges
    }
    ordered = sorted(
        unique.values(),
        key=lambda item: (
            item["parent"],
            item["parent_extra"],
            item["requirement"],
            item["dependency"],
        ),
    )
    if ordered != manifest["active_edges"]:
        _fail("resolved edge graph")
    return {
        "selected_artifacts": len(artifacts),
        "active_edges": len(ordered),
        "missing": sorted(missing),
        "specifier_conflicts": conflicts,
        "active_edge_map_sha256": _sha256(_canonical(ordered)),
        "selected_versions_sha256": _sha256(
            _canonical(
                {name: value["version"] for name, value in artifacts.items()}
            )
        ),
    }


def validate_wheelhouse(
    repo: Path,
    manifest: dict[str, object],
) -> dict[str, object]:
    if (
        not EVIDENCE_ROOT.is_dir()
        or EVIDENCE_ROOT.is_symlink()
        or EVIDENCE_ROOT.stat().st_uid != os.getuid()
        or stat.S_IMODE(EVIDENCE_ROOT.stat().st_mode) != 0o700
        or not WHEELHOUSE.is_dir()
        or WHEELHOUSE.is_symlink()
        or stat.S_IMODE(WHEELHOUSE.stat().st_mode) != 0o700
        or list(WHEELHOUSE.glob("*.part"))
    ):
        _fail("evidence root, wheelhouse, or partial downloads")
    requirements = {}
    sources = {"stage": 0, "cache": 0, "i151": 0}
    total_bytes = 0
    for name, artifact in manifest["artifacts"].items():
        requirements[name], _extras = _validate_artifact(name, artifact)
        sources[artifact["source"]] += 1
        total_bytes += artifact["size"]
    if sources != {"stage": 28, "cache": 17, "i151": 1}:
        _fail("artifact source counts")
    graph = _resolve_graph(manifest, requirements)
    if (
        graph["selected_artifacts"] != 46
        or graph["active_edges"] != 73
        or graph["missing"]
        or graph["specifier_conflicts"]
    ):
        _fail("dependency closure")
    torchao = manifest["torchao_build"]
    archive = Path(torchao["archive_path"])
    if (
        not _regular(archive)
        or archive.stat().st_uid != os.getuid()
        or stat.S_IMODE(archive.stat().st_mode) != 0o600
        or archive.stat().st_size != torchao["archive_size"]
        or _sha256(archive.read_bytes()) != torchao["archive_sha256"]
        or torchao["build_output_sha256"]
        != manifest["artifacts"]["torchao"]["sha256"]
        or torchao["backend"] != "setuptools.build_meta"
        or torchao["use_cpp"] != "0"
    ):
        _fail("torchao build provenance")
    try:
        with tarfile.open(archive) as source_archive:
            members = source_archive.getmembers()
            unsafe_link = any(
                member.islnk()
                or (
                    member.issym()
                    and (
                        posixpath.isabs(member.linkname)
                        or posixpath.normpath(
                            posixpath.join(
                                posixpath.dirname(member.name), member.linkname
                            )
                        ).startswith("../")
                    )
                )
                for member in members
            )
            if not members or unsafe_link or any(
                Path(member.name).is_absolute()
                or ".." in Path(member.name).parts
                for member in members
            ):
                _fail("torchao source archive members")
    except (OSError, tarfile.TarError):
        _fail("torchao source archive")
    fallback = manifest["filecheck_fallback"]
    if fallback != {
        "name": "filecheck",
        "physical_environment_had_distribution": False,
        "reason": (
            "Helion base requirement is unversioned and physical environment "
            "lacked filecheck"
        ),
        "selected_stable_version": "1.0.3",
    }:
        _fail("filecheck fallback")
    return {
        "artifact_map_sha256": manifest["artifact_map_sha256"],
        "artifact_sources": sources,
        "artifact_total_bytes": total_bytes,
        "staging_wheel_count": len(list(WHEELHOUSE.glob("*.whl"))),
        "staging_part_count": 0,
        "resolver": graph,
        "filecheck_fallback": fallback,
        "torch_sha256": manifest["artifacts"]["torch"]["sha256"],
        "torchao_sha256": manifest["artifacts"]["torchao"]["sha256"],
        "torchao_archive_sha256": torchao["archive_sha256"],
    }


def validate_historical_i151(
    manifest: dict[str, object],
) -> dict[str, object]:
    expected = manifest["historical_i151"]
    path = Path(expected["path"])
    if not _regular(path):
        _fail("historical I151 path")
    raw = path.read_bytes()
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        _fail("historical I151 JSON")
    if (
        _sha256(raw) != expected["raw_sha256"]
        or raw != i151._canonical(value)
        or not i151.validate_receipt(value)
        or value["receipt_self_sha256"] != expected["receipt_self_sha256"]
        or len(value["source_files"]) != expected["source_count"]
        or _sha256(i151._canonical(value["source_files"]))
        != expected["source_map_sha256"]
    ):
        _fail("historical I151 receipt binding")
    return {
        **expected,
        "canonical_bytes": True,
        "validator_passed": True,
        "historical_sources_current_claimed": True,
    }


def _preflight_output(directory: str) -> Path:
    path = Path(directory)
    if (
        not path.is_absolute()
        or not path.is_dir()
        or path.is_symlink()
        or path.stat().st_uid != os.getuid()
        or stat.S_IMODE(path.stat().st_mode) != 0o700
        or (path / RECEIPT_BASENAME).exists()
    ):
        _fail("output directory")
    return path


def _publish(directory: Path, payload: bytes) -> None:
    fd, temporary = tempfile.mkstemp(prefix=".i152_wheels_", dir=directory)
    try:
        os.fchmod(fd, 0o600)
        view = memoryview(payload)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                _fail("receipt write")
            view = view[written:]
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(temporary, directory / RECEIPT_BASENAME)
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if fd >= 0:
            os.close(fd)
        Path(temporary).unlink(missing_ok=True)


def _seal_receipt(value: dict[str, object]) -> dict[str, object]:
    if value.get("receipt_domain_sha256") or value.get("receipt_self_sha256"):
        _fail("nonempty receipt seal")
    sealed = dict(value)
    sealed["receipt_domain_sha256"] = _sha256(
        b"helion.qualcomm.e2e.m11.i152.wheelhouse.domain.v1\0"
        + _canonical(value)
    )
    sealed["receipt_self_sha256"] = _sha256(
        b"helion.qualcomm.e2e.m11.i152.wheelhouse.self.v1\0"
        + _canonical(sealed)
    )
    return sealed


def _validate_payload(value: dict[str, object]) -> bool:
    try:
        repo = Path(__file__).resolve().parents[1]
        manifest_raw, manifest = load_manifest(repo)
        return bool(
            set(value) == RECEIPT_FIELDS
            and value["schema"] == SCHEMA
            and value["status"] == STATUS
            and value["purpose"] == PURPOSE
            and value["qualification_scope"] == manifest["qualification_scope"]
            and value["board_or_adb_executed"] is False
            and value["package_install_executed"] is False
            and value["pip_subcommand_executed"] is False
            and value["network_access_used"] is True
            and value["manual_wheel_mutation_used"] is False
            and value["code_ready"] is True
            and value["physical_pass"] is False
            and value["dependency_closure_physical_pass"] is False
            and value["release_blocked"] is True
            and value["qualification_authorized"] is False
            and value["historical_i151_binding"]
            == validate_historical_i151(manifest)
            and value["manifest_binding"]
            == {
                "path": str(repo / "test" / MANIFEST_BASENAME),
                "raw_sha256": _sha256(manifest_raw),
                "schema": manifest["schema"],
                "artifact_map_sha256": manifest["artifact_map_sha256"],
                "active_edge_map_sha256": manifest["active_edge_map_sha256"],
                "selected_versions_sha256": manifest["selected_versions_sha256"],
            }
            and value["wheelhouse_binding"] == validate_wheelhouse(repo, manifest)
            and value["source_files"] == _source_hashes(repo)
            and len(value["source_files"]) == len(SOURCE_FILES) == 149
            and value["source_checkpoint_count"] == 2
        )
    except BaseException:
        return False


def validate_receipt(value: object) -> bool:
    try:
        if type(value) is not dict or not _validate_payload(value):
            return False
        unsigned = dict(value)
        domain = unsigned["receipt_domain_sha256"]
        self_digest = unsigned["receipt_self_sha256"]
        unsigned["receipt_domain_sha256"] = ""
        unsigned["receipt_self_sha256"] = ""
        expected_domain = _sha256(
            b"helion.qualcomm.e2e.m11.i152.wheelhouse.domain.v1\0"
            + _canonical(unsigned)
        )
        with_domain = dict(unsigned)
        with_domain["receipt_domain_sha256"] = expected_domain
        expected_self = _sha256(
            b"helion.qualcomm.e2e.m11.i152.wheelhouse.self.v1\0"
            + _canonical(with_domain)
        )
        return domain == expected_domain and self_digest == expected_self
    except BaseException:
        return False


def execute_code_gate(output_directory: str) -> Path:
    output = _preflight_output(output_directory)
    repo = Path(__file__).resolve().parents[1]
    sources = _source_hashes(repo)
    manifest_raw, manifest = load_manifest(repo)
    historical = validate_historical_i151(manifest)
    wheelhouse = validate_wheelhouse(repo, manifest)
    if _source_hashes(repo) != sources:
        _fail("source checkpoint")
    receipt = _seal_receipt(
        {
            "schema": SCHEMA,
            "status": STATUS,
            "purpose": PURPOSE,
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
            "historical_i151_binding": historical,
            "manifest_binding": {
                "path": str(repo / "test" / MANIFEST_BASENAME),
                "raw_sha256": _sha256(manifest_raw),
                "schema": manifest["schema"],
                "artifact_map_sha256": manifest["artifact_map_sha256"],
                "active_edge_map_sha256": manifest["active_edge_map_sha256"],
                "selected_versions_sha256": manifest["selected_versions_sha256"],
            },
            "wheelhouse_binding": wheelhouse,
            "source_files": sources,
            "source_checkpoint_count": 2,
            "receipt_domain_sha256": "",
            "receipt_self_sha256": "",
        }
    )
    if not validate_receipt(receipt):
        _fail("receipt validation")
    serialized = _canonical(receipt)
    if not validate_receipt(json.loads(serialized)):
        _fail("canonical receipt reload")
    _publish(output, serialized)
    return output / RECEIPT_BASENAME


def main() -> int:
    output = os.environ.get(OUTPUT_ENV)
    if type(output) is not str or not output:
        _fail("required output environment")
    print(execute_code_gate(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
