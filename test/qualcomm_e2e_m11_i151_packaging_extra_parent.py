"""Board-free I151 packaging-extra wheel and receipt code gate."""

from __future__ import annotations

import base64
import csv
from email.parser import BytesParser
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
from typing import Final, NoReturn
import zipfile

from test import qualcomm_e2e_m11_i151_packaging_extra_contract as contract


SCHEMA: Final = "qualcomm-e2e-m11-i151-packaging-extra-code-gate-v1"
STATUS: Final = "I151_PACKAGING_EXTRA_CODE_READY_INSTALL_PASS_BLOCKED"
PURPOSE: Final = "M11-I151-QUALCOMM-GPT2-PACKAGING-EXTRA-CODE-GATE"
OUTPUT_ENV: Final = "HELION_I151_PACKAGING_EXTRA_OUTPUT"
SOURCE_FILES: Final = tuple(
    dict.fromkeys(
        contract.i150.SOURCE_FILES
        + (
            "README.md",
            "test/qualcomm_e2e_m11_i151_packaging_extra_contract.py",
            "test/qualcomm_e2e_m11_i151_packaging_extra_parent.py",
            (
                "test/test_qualcomm_hexagon_e2e_m11_i151_"
                "packaging_extra_contract.py"
            ),
            (
                "test/test_qualcomm_hexagon_e2e_m11_i151_"
                "packaging_extra_parent.py"
            ),
            "test/test_qualcomm_hexagon_e2e_m11_i151_source_seal.py",
        )
    )
)
BUILD_INPUTS: Final = (
    (
        "/home/kevin/.cache/pip/http-v2/7/0/8/2/b/"
        "7082b037b714f1acfb33d87f952b67607546c99382212dff8436e370.body",
        78_435,
        "0e17c9c3b9aa7c625acc8d0f5b622f107d5049af9ecf5ada4de1aada5be7cdbc",
        "hatchling-1.32.0.dist-info/METADATA",
    ),
    (
        "/home/kevin/.cache/pip/http-v2/a/4/a/4/7/"
        "a4a47577da3f472f4afa97334c7bb0533f723af48bafea22e0dc561b.body",
        8_507,
        "b49677dbdc597460cc22d01b27ab3696f5e16a21ecf2700fb01bc28e1f2a04a7",
        "hatch_vcs-0.5.0.dist-info/METADATA",
    ),
    (
        "/home/kevin/.cache/pip/http-v2/d/c/e/9/3/"
        "dce9389ae0236aaf991476df26ed33153dbc809caa77fc5cec62d130.body",
        29_078,
        "b7c82f4102d389ee57dc66ccdb4f9b4bca3c40ba83b43f1f63d68ccd72db2580",
        "setuptools_scm-10.2.1.dist-info/METADATA",
    ),
    (
        "/home/kevin/.cache/pip/http-v2/c/c/3/a/b/"
        "cc3ab7c54db4d3586bc9c21ad3e283fe0b868c7a37dbfd0cca405861.body",
        109_066,
        "48ffea8a6a175c37a718c7ee2e5f508d0e500c2cf3371791f7948bccb2b44628",
        "vcs_versioning-2.2.4.dist-info/METADATA",
    ),
    (
        "/home/kevin/.cache/pip/http-v2/c/d/e/c/3/"
        "cdec3d0140a615c153130a37691576ea1707e32a1ab5e60ae5a540f4.body",
        100_195,
        "5fc45236b9446107ff2415ce77c807cee2862cb6fac22b8a73826d0693b0980e",
        "packaging-26.2.dist-info/METADATA",
    ),
    (
        "/home/kevin/.cache/pip/http-v2/0/e/d/3/3/"
        "0ed336d749e009fe1267c844e36c442e5b3dc645d5eb9865c545b81a.body",
        20_538,
        "e920276dd6813095e9377c0bc5566d94c932c33b27a3e3945d8389c374dd4746",
        "pluggy-1.6.0.dist-info/METADATA",
    ),
    (
        "/home/kevin/.cache/pip/http-v2/1/5/9/c/5/"
        "159c56e4ec3c8e71dacef647c600365ad192876d095dd29b5b5c8ace.body",
        57_328,
        "a00ce642f577bf7f473932318056212bc4f8bfdf53128c78bbd5af0b9b20b189",
        "pathspec-1.1.1.dist-info/METADATA",
    ),
    (
        "/home/kevin/.cache/pip/http-v2/2/4/d/b/9/"
        "24db9366753b8559a96fe294a29ebf32f13c5cff54739e41b20a46e8.body",
        14_211,
        "ab4c4ec93cc4a4e7815fa759906e05e6bb3f2fbd92ea0f897288c6a43efd15b3",
        "trove_classifiers-2026.6.1.19.dist-info/METADATA",
    ),
)
RECEIPT_FIELDS: Final = {
    "schema",
    "status",
    "purpose",
    "contract_id",
    "qualification_scope",
    "board_or_adb_executed",
    "pip_install_executed",
    "network_access_used",
    "manual_wheel_mutation_used",
    "backend_wheel_build_executed",
    "code_ready",
    "isolated_install_physical_pass",
    "dependency_closure_physical_pass",
    "release_blocked",
    "qualification_authorized",
    "historical_i150_binding",
    "build_provenance",
    "wheel_binding",
    "packaging_contract",
    "source_files",
    "source_checkpoint_count",
    "receipt_domain_sha256",
    "receipt_self_sha256",
}


class I151PackagingExtraError(RuntimeError):
    pass


def _fail(reason: str) -> NoReturn:
    raise I151PackagingExtraError(
        f"i151 packaging-extra gate refused: {reason}"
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


def _source_hashes(repo: Path) -> dict[str, str]:
    result = {}
    for relative in SOURCE_FILES:
        path = repo / relative
        if not path.is_file() or path.is_symlink():
            _fail(f"source path is not regular: {relative}")
        result[relative] = _sha256(path.read_bytes())
    return result


def validate_historical_i150_receipt(path: Path) -> dict[str, object]:
    if (
        path != contract.I150_RECEIPT
        or not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
    ):
        _fail("historical I150 receipt path")
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        _fail("historical I150 receipt JSON")
    if type(value) is not dict:
        _fail("historical I150 receipt root")
    source_files = value.get("source_files")
    if (
        _sha256(raw) != contract.I150_RAW_SHA256
        or raw != contract.i150._canonical(value)
        or value.get("schema") != contract.i150.SCHEMA
        or value.get("receipt_self_sha256") != contract.I150_SELF_SHA256
        or type(source_files) is not dict
        or len(source_files) != contract.I150_SOURCE_COUNT
        or _sha256(contract.i150._canonical(source_files))
        != contract.I150_SOURCE_MAP_SHA256
    ):
        _fail("historical I150 raw/canonical/schema/source binding")
    unsigned = dict(value)
    domain = unsigned["receipt_domain_sha256"]
    self_digest = unsigned["receipt_self_sha256"]
    unsigned["receipt_domain_sha256"] = ""
    unsigned["receipt_self_sha256"] = ""
    expected_domain = _sha256(
        b"helion.qualcomm.e2e.m11.i150.installed-utf8.receipt.domain.v1\0"
        + contract.i150._canonical(unsigned)
    )
    with_domain = dict(unsigned)
    with_domain["receipt_domain_sha256"] = expected_domain
    expected_self = _sha256(
        b"helion.qualcomm.e2e.m11.i150.installed-utf8.receipt.self.v1\0"
        + contract.i150._canonical(with_domain)
    )
    if domain != expected_domain or self_digest != expected_self:
        _fail("historical I150 receipt seal")
    return value


def validate_build_inputs() -> list[dict[str, object]]:
    result = []
    for path_string, size, digest, metadata_name in BUILD_INPUTS:
        path = Path(path_string)
        if not path.is_absolute() or not path.is_file() or path.is_symlink():
            _fail("build-input wheel path")
        raw = path.read_bytes()
        if len(raw) != size or _sha256(raw) != digest:
            _fail("build-input wheel bytes")
        try:
            with zipfile.ZipFile(path) as archive:
                metadata = [
                    name
                    for name in archive.namelist()
                    if name.endswith(".dist-info/METADATA")
                ]
        except (OSError, zipfile.BadZipFile):
            _fail("build-input wheel zip")
        if metadata != [metadata_name]:
            _fail("build-input wheel identity")
        result.append(
            {
                "path": path_string,
                "size": size,
                "sha256": digest,
                "metadata_member": metadata_name,
                "regular_zip_wheel": True,
            }
        )
    return result


def _record_digest(value: str) -> str:
    algorithm, encoded = value.split("=", 1)
    if algorithm != "sha256":
        _fail("wheel RECORD digest algorithm")
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding).hex()


def validate_built_wheel(repo: Path) -> dict[str, object]:
    wheel = contract.BUILT_WHEEL
    root = contract.EVIDENCE_ROOT
    if (
        not root.is_absolute()
        or not root.is_dir()
        or root.is_symlink()
        or root.stat().st_uid != os.getuid()
        or stat.S_IMODE(root.stat().st_mode) != 0o700
        or not contract.WHEELHOUSE.is_dir()
        or contract.WHEELHOUSE.is_symlink()
        or stat.S_IMODE(contract.WHEELHOUSE.stat().st_mode) != 0o700
        or not wheel.is_file()
        or wheel.is_symlink()
        or wheel.stat().st_uid != os.getuid()
        or stat.S_IMODE(wheel.stat().st_mode) != 0o600
    ):
        _fail("built wheel path or evidence isolation")
    raw = wheel.read_bytes()
    if (
        len(raw) != contract.BUILT_WHEEL_SIZE
        or _sha256(raw) != contract.BUILT_WHEEL_SHA256
    ):
        _fail("built wheel bytes")
    try:
        archive = zipfile.ZipFile(wheel)
    except (OSError, zipfile.BadZipFile):
        _fail("built wheel zip")
    with archive:
        infos = archive.infolist()
        names = [item.filename for item in infos if not item.is_dir()]
        if (
            len(names) != len(set(names))
            or len(names) != 465
            or any(
                Path(name).is_absolute() or ".." in Path(name).parts
                for name in names
            )
            or any(stat.S_ISLNK(item.external_attr >> 16) for item in infos)
        ):
            _fail("built wheel member paths")
        metadata_names = [
            name for name in names if name.endswith(".dist-info/METADATA")
        ]
        entry_names = [
            name
            for name in names
            if name.endswith(".dist-info/entry_points.txt")
        ]
        wheel_names = [name for name in names if name.endswith(".dist-info/WHEEL")]
        record_names = [name for name in names if name.endswith(".dist-info/RECORD")]
        if not all(
            len(items) == 1
            for items in (metadata_names, entry_names, wheel_names, record_names)
        ):
            _fail("built wheel metadata cardinality")
        member_hashes = {
            name: _sha256(archive.read(name))
            for name in names
        }
        metadata_raw = archive.read(metadata_names[0])
        metadata = BytesParser().parsebytes(metadata_raw)
        entry_point = archive.read(entry_names[0]).decode("utf-8")
        wheel_metadata = archive.read(wheel_names[0]).decode("utf-8")
        rows = list(csv.reader(archive.read(record_names[0]).decode().splitlines()))
        record = {row[0]: row[1:] for row in rows}
        for name in names:
            if name == record_names[0]:
                if record.get(name) != ["", ""]:
                    _fail("built wheel RECORD self row")
                continue
            fields = record.get(name)
            if (
                fields is None
                or len(fields) != 2
                or _record_digest(fields[0]) != member_hashes[name]
                or fields[1] != str(len(archive.read(name)))
            ):
                _fail("built wheel RECORD member")
        helion_members = [name for name in names if name.startswith("helion/")]
        if any(
            archive.read(name) != (repo / name).read_bytes()
            for name in helion_members
        ):
            _fail("built wheel current Helion source bytes")
        built_member_bytes = {name: archive.read(name) for name in names}
    baseline = contract.i150.i149.i148.contract.WHEEL
    baseline_raw = baseline.read_bytes()
    if (
        len(baseline_raw) != contract.i150.i149.i148.contract.WHEEL_SIZE
        or _sha256(baseline_raw)
        != contract.i150.i149.i148.contract.WHEEL_SHA256
    ):
        _fail("frozen I148 comparison wheel")
    with zipfile.ZipFile(baseline) as baseline_archive:
        baseline_names = [
            item.filename
            for item in baseline_archive.infolist()
            if not item.is_dir()
        ]
        if baseline_names != names:
            _fail("built wheel member-name delta")
        changed_members = [
            name
            for name in names
            if baseline_archive.read(name) != built_member_bytes[name]
        ]
    changed_suffixes = sorted(
        "/".join(name.split("/")[-1:]) for name in changed_members
    )
    extra_requirements = sorted(
        requirement
        for requirement in metadata.get_all("Requires-Dist", [])
        if "extra == 'qualcomm-gpt2'" in requirement
    )
    expected_extra_requirements = sorted(
        (
            "safetensors<0.9,>=0.8.0rc0; extra == 'qualcomm-gpt2'",
            "tokenizers<0.24,>=0.23.0rc0; extra == 'qualcomm-gpt2'",
            "torch>=2.9; extra == 'qualcomm-gpt2'",
            "torchao<0.18,>=0.17; extra == 'qualcomm-gpt2'",
            "transformers<6,>=5.0.0rc1; extra == 'qualcomm-gpt2'",
        )
    )
    provides_extra = metadata.get_all("Provides-Extra", [])
    native_counts = {
        suffix: sum(name.endswith(suffix) for name in names)
        for suffix in (".c", ".cpp", ".h", ".idl", ".bin")
    }
    if (
        provides_extra
        != ["cute", "dev", "docs", "pallas-cpu", "pallas-tpu", "qualcomm-gpt2"]
        or extra_requirements != expected_extra_requirements
        or any("triton" in requirement.lower() for requirement in extra_requirements)
        or entry_point
        != "[console_scripts]\nhelion-qualcomm-gpt2 = helion.qualcomm_gpt2_cli:main\n"
        or "Generator: hatchling 1.32.0\n" not in wheel_metadata
        or native_counts
        != {".c": 16, ".cpp": 1, ".h": 14, ".idl": 1, ".bin": 1}
        or len(rows) != len(names)
        or changed_suffixes != ["METADATA", "RECORD"]
        or len(changed_members) != 2
    ):
        _fail("built wheel extra, entry point, assets, or RECORD")
    return {
        "path": str(wheel),
        "size": len(raw),
        "sha256": _sha256(raw),
        "mode": stat.S_IMODE(wheel.stat().st_mode),
        "member_count": len(names),
        "member_map_sha256": _sha256(_canonical(member_hashes)),
        "record_row_count": len(rows),
        "record_all_members_verified": True,
        "metadata_sha256": _sha256(metadata_raw),
        "provides_extra": provides_extra,
        "qualcomm_extra_requirements": extra_requirements,
        "triton_in_qualcomm_extra": False,
        "entry_point": contract.CONSOLE_ENTRY_POINT,
        "wheel_generator": "hatchling 1.32.0",
        "native_asset_counts": native_counts,
        "helion_member_count": len(helion_members),
        "helion_members_equal_current_repo": True,
        "baseline_i148_wheel_sha256": (
            contract.i150.i149.i148.contract.WHEEL_SHA256
        ),
        "member_names_equal_i148": True,
        "changed_members_from_i148": changed_members,
        "changed_member_suffixes": changed_suffixes,
        "unchanged_members_byte_equal_i148": len(names) - len(changed_members),
    }


def _preflight_output(directory: str) -> Path:
    path = Path(directory)
    if (
        not path.is_absolute()
        or not path.is_dir()
        or path.is_symlink()
        or path.stat().st_uid != os.getuid()
        or stat.S_IMODE(path.stat().st_mode) != 0o700
        or (path / contract.RECEIPT_BASENAME).exists()
    ):
        _fail("output directory")
    return path


def _publish(directory: Path, payload: bytes) -> None:
    fd, temporary = tempfile.mkstemp(prefix=".i151_package_", dir=directory)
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
        os.replace(temporary, directory / contract.RECEIPT_BASENAME)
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
        b"helion.qualcomm.e2e.m11.i151.packaging.extra.domain.v1\0"
        + _canonical(value)
    )
    sealed["receipt_self_sha256"] = _sha256(
        b"helion.qualcomm.e2e.m11.i151.packaging.extra.self.v1\0"
        + _canonical(sealed)
    )
    return sealed


def _validate_payload(value: dict[str, object]) -> bool:
    try:
        repo = Path(__file__).resolve().parents[1]
        historical = value["historical_i150_binding"]
        provenance = value["build_provenance"]
        packaging = value["packaging_contract"]
        return bool(
            set(value) == RECEIPT_FIELDS
            and value["schema"] == SCHEMA
            and value["status"] == STATUS
            and value["purpose"] == PURPOSE
            and value["contract_id"] == contract.CONTRACT_ID
            and value["qualification_scope"] == contract.QUALIFICATION_SCOPE
            and value["board_or_adb_executed"] is False
            and value["pip_install_executed"] is False
            and value["network_access_used"] is False
            and value["manual_wheel_mutation_used"] is False
            and value["backend_wheel_build_executed"] is True
            and value["code_ready"] is True
            and value["isolated_install_physical_pass"] is False
            and value["dependency_closure_physical_pass"] is False
            and value["release_blocked"] is True
            and value["qualification_authorized"] is False
            and historical
            == {
                "path": str(contract.I150_RECEIPT),
                "raw_sha256": contract.I150_RAW_SHA256,
                "receipt_self_sha256": contract.I150_SELF_SHA256,
                "canonical_bytes": True,
                "schema": contract.i150.SCHEMA,
                "independent_self_seal_validated": True,
                "historical_source_count": contract.I150_SOURCE_COUNT,
                "historical_source_map_sha256": contract.I150_SOURCE_MAP_SHA256,
                "historical_sources_current_claimed": False,
                "current_validator_passed": False,
                "current_validator_requires_historical_source_bytes": True,
            }
            and provenance["backend"] == "hatchling 1.32.0"
            and provenance["backend_command"]
            == "python -m hatchling build -t wheel -d <wheelhouse>"
            and provenance["pip_no_index"] is True
            and provenance["pip_subcommand_executed"] is False
            and provenance["network_tool_executed"] is False
            and provenance["build_inputs"] == validate_build_inputs()
            and value["wheel_binding"] == validate_built_wheel(repo)
            and packaging
            == {
                "extra_name": contract.EXTRA_NAME,
                "source_requirements": list(contract.EXTRA_REQUIREMENTS),
                "triton_in_extra": False,
                "console_entry_point": contract.CONSOLE_ENTRY_POINT,
                "plain_wheel_generation_closure_promised": False,
                "qualified_install_target": "helion[qualcomm-gpt2]",
            }
            and value["source_files"] == _source_hashes(repo)
            and len(value["source_files"]) == len(SOURCE_FILES) == 144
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
            b"helion.qualcomm.e2e.m11.i151.packaging.extra.domain.v1\0"
            + _canonical(unsigned)
        )
        with_domain = dict(unsigned)
        with_domain["receipt_domain_sha256"] = expected_domain
        expected_self = _sha256(
            b"helion.qualcomm.e2e.m11.i151.packaging.extra.self.v1\0"
            + _canonical(with_domain)
        )
        return domain == expected_domain and self_digest == expected_self
    except BaseException:
        return False


def execute_code_gate(output_directory: str) -> Path:
    output = _preflight_output(output_directory)
    repo = Path(__file__).resolve().parents[1]
    source_files = _source_hashes(repo)
    historical = validate_historical_i150_receipt(contract.I150_RECEIPT)
    build_inputs = validate_build_inputs()
    wheel = validate_built_wheel(repo)
    if _source_hashes(repo) != source_files:
        _fail("source checkpoint")
    receipt = _seal_receipt(
        {
            "schema": SCHEMA,
            "status": STATUS,
            "purpose": PURPOSE,
            "contract_id": contract.CONTRACT_ID,
            "qualification_scope": contract.QUALIFICATION_SCOPE,
            "board_or_adb_executed": False,
            "pip_install_executed": False,
            "network_access_used": False,
            "manual_wheel_mutation_used": False,
            "backend_wheel_build_executed": True,
            "code_ready": True,
            "isolated_install_physical_pass": False,
            "dependency_closure_physical_pass": False,
            "release_blocked": True,
            "qualification_authorized": False,
            "historical_i150_binding": {
                "path": str(contract.I150_RECEIPT),
                "raw_sha256": contract.I150_RAW_SHA256,
                "receipt_self_sha256": contract.I150_SELF_SHA256,
                "canonical_bytes": True,
                "schema": contract.i150.SCHEMA,
                "independent_self_seal_validated": True,
                "historical_source_count": len(historical["source_files"]),
                "historical_source_map_sha256": (
                    contract.I150_SOURCE_MAP_SHA256
                ),
                "historical_sources_current_claimed": False,
                "current_validator_passed": False,
                "current_validator_requires_historical_source_bytes": True,
            },
            "build_provenance": {
                "backend": "hatchling 1.32.0",
                "backend_command": (
                    "python -m hatchling build -t wheel -d <wheelhouse>"
                ),
                "pip_no_index": True,
                "pip_subcommand_executed": False,
                "network_tool_executed": False,
                "build_inputs": build_inputs,
            },
            "wheel_binding": wheel,
            "packaging_contract": {
                "extra_name": contract.EXTRA_NAME,
                "source_requirements": list(contract.EXTRA_REQUIREMENTS),
                "triton_in_extra": False,
                "console_entry_point": contract.CONSOLE_ENTRY_POINT,
                "plain_wheel_generation_closure_promised": False,
                "qualified_install_target": "helion[qualcomm-gpt2]",
            },
            "source_files": source_files,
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
    return output / contract.RECEIPT_BASENAME


def main() -> int:
    output = os.environ.get(OUTPUT_ENV)
    if type(output) is not str or not output:
        _fail("required output environment")
    print(execute_code_gate(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
