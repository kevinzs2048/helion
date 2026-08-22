"""Host evidence for the one-shot I154 install in the fresh I155 venv."""

from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
from typing import NoReturn

from test import qualcomm_e2e_m11_i154_stdlib_wheel_installer as installer


CONTRACT_ID = "helion.qualcomm.e2e.m11.i156.host-install-origin.v1"
I154_PRODUCTION = Path(
    "test/qualcomm_e2e_m11_i154_stdlib_wheel_installer.py"
)
I154_TEST = Path(
    "test/test_qualcomm_hexagon_e2e_m11_i154_stdlib_wheel_installer.py"
)
I154_PRODUCTION_SHA256 = (
    "3f79bf0025ed1a201699857847a7e6cf03b3bc4ef816d3bae96e7cfaf644716c"
)
I154_TEST_SHA256 = (
    "cb0907accf6fe5aae0779604e2345ecb37f33e9291f7e00e6311f1c3ce068f39"
)
I155_PRODUCTION = Path(
    "test/qualcomm_e2e_m11_i155_fresh_venv_origin_contract.py"
)
I155_TEST = Path(
    "test/test_qualcomm_hexagon_e2e_m11_i155_fresh_venv_origin_contract.py"
)
I155_PRODUCTION_SHA256 = (
    "5538423b4bf3869aa23a4c131414b4cc445331f5537fd706c230c21ab61ec8d4"
)
I155_TEST_SHA256 = (
    "8a81f5de5f1efe6c77260f8523ed178653e21de0e374c8fd1469718d29e60b85"
)
I156_PRODUCTION = Path(
    "test/qualcomm_e2e_m11_i156_host_install_origin_contract.py"
)
I156_TEST = Path(
    "test/test_qualcomm_hexagon_e2e_m11_i156_host_install_origin_contract.py"
)
TARGET = Path("/home/kevin/.helion/i155-b2-attempt-1")
SITE = TARGET / "lib/python3.11/site-packages"
EVIDENCE = Path("/home/kevin/.helion/i155-b2-evidence-1")
SNAPSHOT = EVIDENCE / "snapshot.json"
CREATION = EVIDENCE / "creation.json"
B2_ARTIFACT_SHA256 = (
    "f9033b0227976c5df1691847058877879528dc38e5bbea573abd21da14f08076"
)
B2_RECEIPT_SHA256 = (
    "f2ae9e91c28448d7eda1f37ed92c9b2300d0003d5d937b70cc6237c65a55ced8"
)
B2_TARGET_DEVICE = 66306
B2_TARGET_INODE = 59524220
B2_EVIDENCE_DEVICE = 66306
B2_EVIDENCE_INODE = 59524239
INSTALL_PLAN_SHA256 = (
    "b8276b850f4165f0082daedb7211a8ce81bf13348fae2e527f03d0817455f182"
)
INSTALLED_RECORD_MAP_SHA256 = (
    "9f545c033b4164d2b552b3b11ad570ea11c7ba010668232b07fef00db1d5e6f0"
)
RELATIVE_INVENTORY_SHA256 = (
    "15c6795add621c8fd2e29f860e1fb0cd15bd4e01d9d7d026599b74390ae5621a"
)
MANAGED_PROJECTION_SHA256 = (
    "bc2213a04283088b44315c6c0198f22b300e383cc0ae265a1920338cd23721e4"
)
MANAGED_TREE_SHA256 = (
    "2093b2d0980725c761b5d62edc00188cd97f56bf4a8939e1e2c560d89bf1cdde"
)
HOST_EVIDENCE = Path("/home/kevin/.helion/i156-host-evidence-1")
HOST_RECEIPT = HOST_EVIDENCE / "host_receipt.json"
TARGET_PYTHON = TARGET / "bin/python"
MODULES = (
    ("annotated-doc", "annotated_doc"),
    ("anyio", "anyio"),
    ("certifi", "certifi"),
    ("charset-normalizer", "charset_normalizer"),
    ("click", "click"),
    ("filecheck", "filecheck"),
    ("filelock", "filelock"),
    ("fsspec", "fsspec"),
    ("h11", "h11"),
    ("helion", "helion"),
    ("hf-xet", "hf_xet"),
    ("httpcore", "httpcore"),
    ("httpx", "httpx"),
    ("huggingface-hub", "huggingface_hub"),
    ("idna", "idna"),
    ("jinja2", "jinja2"),
    ("joblib", "joblib"),
    ("markdown-it-py", "markdown_it"),
    ("markupsafe", "markupsafe"),
    ("mdurl", "mdurl"),
    ("mpmath", "mpmath"),
    ("networkx", "networkx"),
    ("numpy", "numpy"),
    ("packaging", "packaging"),
    ("psutil", "psutil"),
    ("pygments", "pygments"),
    ("pyyaml", "yaml"),
    ("regex", "regex"),
    ("requests", "requests"),
    ("rich", "rich"),
    ("safetensors", "safetensors"),
    ("scikit-learn", "sklearn"),
    ("scipy", "scipy"),
    ("setuptools", "setuptools"),
    ("shellingham", "shellingham"),
    ("sympy", "sympy"),
    ("threadpoolctl", "threadpoolctl"),
    ("tokenizers", "tokenizers"),
    ("torch", "torch"),
    ("torchao", "torchao"),
    ("tqdm", "tqdm"),
    ("transformers", "transformers"),
    ("typer", "typer"),
    ("typing-extensions", "typing_extensions"),
    ("urllib3", "urllib3"),
)
METADATA_ONLY = ("typer-slim",)
CLI_SUCCESS = frozenset(
    {
        "filecheck",
        "helion-qualcomm-gpt2",
        "hf",
        "httpx",
        "isympy",
        "markdown-it",
        "normalizer",
        "numpy-config",
        "pygmentize",
        "tiny-agents",
        "torchrun",
        "tqdm",
        "typer",
    }
)
CLI_SUCCESS_WITH_STDERR = frozenset({"f2py", "torchfrtrace"})
CLI_EXPECTED_FAILURE = frozenset({"huggingface-cli", "transformers"})
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


class I156ContractError(RuntimeError):
    """A fail-closed refusal in the I156 host evidence contract."""


def _fail(reason: str) -> NoReturn:
    raise I156ContractError(f"i156 host contract refused: {reason}") from None


def _sha256(path: Path) -> str:
    if not path.is_file() or path.is_symlink():
        _fail("source path")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_source_pins(repo: Path) -> bool:
    expected = (
        (I154_PRODUCTION, I154_PRODUCTION_SHA256),
        (I154_TEST, I154_TEST_SHA256),
        (I155_PRODUCTION, I155_PRODUCTION_SHA256),
        (I155_TEST, I155_TEST_SHA256),
    )
    if not repo.is_absolute() or any(
        _sha256(repo / relative) != digest for relative, digest in expected
    ):
        _fail("source pin")
    return True


def _source_files(repo: Path) -> dict[str, str]:
    paths = (
        I154_PRODUCTION,
        I154_TEST,
        I155_PRODUCTION,
        I155_TEST,
        I156_PRODUCTION,
        I156_TEST,
    )
    return {str(path): _sha256(repo / path) for path in paths}


def target_scheme() -> installer.TargetScheme:
    return installer.TargetScheme(
        TARGET,
        TARGET / "bin/python",
        SITE,
        SITE,
        TARGET / "bin",
        TARGET,
        TARGET / "include",
    )


def _validate_destination_geometry(
    files: tuple[installer.PlannedFile, ...],
    generated: tuple[installer.GeneratedFilePlan, ...],
    direct_urls: tuple[Path, ...],
    environment: Path,
) -> None:
    destinations = (
        *(item.destination for item in files),
        *(item.destination for item in generated),
        *direct_urls,
    )
    if len(destinations) != len(set(destinations)):
        _fail("destination collision")
    destination_set = set(destinations)
    for path in destinations:
        try:
            path.relative_to(environment)
        except ValueError:
            _fail("destination containment")
        parent = path.parent
        while parent != environment:
            if parent in destination_set:
                _fail("destination file-directory collision")
            parent = parent.parent


def reconstruct_installed_plan(repo: Path) -> installer.InstallPlan:
    """Rebuild the historical plan without asserting destination absence."""
    validate_source_pins(repo)
    expected = installer.frozen_i152_expected_wheels(repo)
    tags = installer.frozen_i152_target_tags(repo)
    target = target_scheme()
    limits = installer.ArchiveLimits()
    allowances = (installer.I152_NUMPY_PYC_ALLOWANCE,)
    allowance_map = {item.project: item for item in allowances}
    wheels = tuple(
        installer.preflight_wheel(
            item,
            target,
            tags,
            limits,
            allowance_map.get(
                str(installer.parse_wheel_filename(item.logical_filename)[0])
            ),
        )
        for item in expected
    )
    if (
        len(wheels) != 46
        or len({item.project for item in wheels}) != len(wheels)
        or {item.project for item in wheels if item.preexisting_pyc_count}
        != set(allowance_map)
    ):
        _fail("wheel inventory")
    files = tuple(item for wheel in wheels for item in wheel.files)
    consoles = tuple(
        item for wheel in wheels for item in wheel.console_scripts
    )
    generated = installer._generated_file_plans(wheels, target)
    direct_urls = tuple(
        wheel.record_destination.parent / "direct_url.json"
        for wheel in wheels
    )
    _validate_destination_geometry(files, generated, direct_urls, TARGET)
    plan = installer.InstallPlan(
        installer.CONTRACT_ID,
        target,
        wheels,
        tuple(sorted(consoles, key=lambda item: str(item.destination))),
        generated,
        len(files) + len(generated),
        installer.DIRECT_URL_POLICY,
        sum(item.preexisting_pyc_count for item in wheels),
        0,
        tags,
        limits,
        allowances,
        "",
    )
    sealed = replace(plan, plan_sha256=installer._plan_sha256(plan))
    if (
        sealed.plan_sha256 != INSTALL_PLAN_SHA256
        or sealed.destination_count != 22_775
        or len(sealed.console_scripts) != 17
    ):
        _fail("install plan seal")
    return sealed


def _validate_bound_path(
    path: Path,
    expected_sha256: str,
    expected_mode: int,
) -> os.stat_result:
    try:
        observed = os.lstat(path)
    except OSError:
        _fail("bound path")
    if (
        not stat.S_ISREG(observed.st_mode)
        or stat.S_ISLNK(observed.st_mode)
        or observed.st_uid != os.getuid()
        or observed.st_nlink != 1
        or stat.S_IMODE(observed.st_mode) != expected_mode
        or _sha256(path) != expected_sha256
    ):
        _fail("bound file")
    return observed


def validate_b2_evidence() -> bool:
    try:
        target_stat = os.lstat(TARGET)
        evidence_stat = os.lstat(EVIDENCE)
    except OSError:
        _fail("B2 root")
    if (
        not stat.S_ISDIR(target_stat.st_mode)
        or stat.S_IMODE(target_stat.st_mode) != 0o700
        or (target_stat.st_dev, target_stat.st_ino)
        != (B2_TARGET_DEVICE, B2_TARGET_INODE)
        or not stat.S_ISDIR(evidence_stat.st_mode)
        or stat.S_IMODE(evidence_stat.st_mode) != 0o700
        or (evidence_stat.st_dev, evidence_stat.st_ino)
        != (B2_EVIDENCE_DEVICE, B2_EVIDENCE_INODE)
    ):
        _fail("B2 root identity")
    _validate_bound_path(SNAPSHOT, B2_ARTIFACT_SHA256, 0o600)
    _validate_bound_path(CREATION, B2_RECEIPT_SHA256, 0o600)
    return True


def _verify_installed_plan(
    plan: installer.InstallPlan,
) -> installer.InstallResult:
    try:
        environment_fd = os.open(
            TARGET,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
    except OSError:
        _fail("target descriptor")
    try:
        result = installer.verify_installed_environment(plan, environment_fd)
    finally:
        os.close(environment_fd)
    if (
        result.contract_id != installer.CONTRACT_ID
        or result.plan_sha256 != INSTALL_PLAN_SHA256
        or result.environment_device != B2_TARGET_DEVICE
        or result.environment_inode != B2_TARGET_INODE
        or result.environment_uid != os.getuid()
        or result.wheel_count != 46
        or result.console_count != 17
        or result.record_count != 46
        or result.installed_file_count != 22_775
        or result.installed_bytes != 1_051_696_200
        or result.relative_inventory_sha256 != RELATIVE_INVENTORY_SHA256
        or result.installed_record_map_sha256
        != INSTALLED_RECORD_MAP_SHA256
        or result.managed_projection_sha256
        != MANAGED_PROJECTION_SHA256
        or result.managed_tree_sha256 != MANAGED_TREE_SHA256
        or result.managed_entry_count != 24_768
        or result.managed_file_bytes != 1_051_684_401
        or result.preexisting_pyc_count != 1
        or result.generated_pyc_count != 0
        or result.direct_url_created is not False
        or result.rollback_performed is not False
        or result.static_verified is not True
        or result.durability_complete is not False
    ):
        _fail("installed result")
    return result


def verify_installed_target(repo: Path) -> installer.InstallResult:
    validate_b2_evidence()
    return _verify_installed_plan(reconstruct_installed_plan(repo))


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")


def _child_environment(home: Path) -> dict[str, str]:
    return {
        "DO_NOT_TRACK": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_OFFLINE": "1",
        "HOME": str(home),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "OMP_NUM_THREADS": "1",
        "PATH": str(TARGET / "bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONNOUSERSITE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }


def _run_child(
    argv: tuple[str, ...],
    cwd: Path,
    environment: dict[str, str],
    timeout: int,
) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            argv,
            cwd=cwd,
            env=environment,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        _fail("child process")


_METADATA_SOURCE = r'''import importlib.metadata as md,json,os,re,sys
canon=lambda value:re.sub(r"[-_.]+","-",value).lower()
target=os.environ["I156_TARGET"]
expected=json.loads(os.environ["I156_EXPECTED"])
observed={}
rows=0
for dist in md.distributions():
 name=canon(dist.metadata["Name"])
 if name in observed: raise AssertionError("duplicate distribution")
 root=os.path.abspath(str(dist.locate_file("")))
 if os.path.commonpath((target,root))!=target: raise AssertionError("root")
 files=dist.files
 if files is None or not files: raise AssertionError("RECORD")
 for item in files:
  path=os.path.abspath(str(dist.locate_file(item)))
  if os.path.commonpath((target,path))!=target: raise AssertionError("file")
 rows+=len(files)
 observed[name]=dist.version
assert observed==expected
assert sys.prefix==target
assert sys.base_prefix=="/home/kevin/miniconda3/envs/main"
assert sys.executable==target+"/bin/python"
assert sys.flags.isolated==1 and sys.flags.no_user_site==1
assert sys.flags.dont_write_bytecode==1
payload={"file_rows":rows,"versions":observed}
print(json.dumps(payload,sort_keys=True,separators=(",",":")))'''


_MODULE_SOURCE = r'''import importlib,json,logging,os
logging.disable(logging.CRITICAL)
name=os.environ["I156_MODULE"]
target=os.environ["I156_TARGET"]
module=importlib.import_module(name)
paths=[]
value=getattr(module,"__file__",None)
if value is not None: paths.append(os.path.realpath(value))
for item in getattr(module,"__path__",()): paths.append(os.path.realpath(str(item)))
paths=sorted(set(paths))
if not paths: raise AssertionError("origin")
for item in paths:
 if os.path.commonpath((target,item))!=target: raise AssertionError("escape")
origins=[os.path.relpath(item,target) for item in paths]
payload={"module":name,"origins":origins}
print(json.dumps(payload,sort_keys=True,separators=(",",":")))'''


def _canonical_child_json(process: subprocess.CompletedProcess[bytes]) -> dict:
    if process.returncode != 0 or process.stderr != b"":
        _fail("canonical child result")
    try:
        value = json.loads(process.stdout)
    except (UnicodeDecodeError, json.JSONDecodeError):
        _fail("canonical child JSON")
    if type(value) is not dict or process.stdout != _canonical(value) + b"\n":
        _fail("canonical child bytes")
    return value


def _collect_metadata(
    plan: installer.InstallPlan,
    cwd: Path,
    base_environment: dict[str, str],
) -> dict:
    expected = {wheel.project: wheel.version for wheel in plan.wheels}
    environment = dict(base_environment)
    environment["I156_EXPECTED"] = _canonical(expected).decode("ascii")
    environment["I156_TARGET"] = str(TARGET)
    process = _run_child(
        (
            str(TARGET_PYTHON),
            "-I",
            "-s",
            "-B",
            "-X",
            "utf8",
            "-c",
            _METADATA_SOURCE,
        ),
        cwd,
        environment,
        120,
    )
    value = _canonical_child_json(process)
    if value != {"file_rows": 22_775, "versions": expected}:
        _fail("metadata result")
    return value


def _collect_module_origins(
    cwd: Path,
    base_environment: dict[str, str],
) -> dict[str, list[str]]:
    result = {}
    for project, module in MODULES:
        environment = dict(base_environment)
        environment["I156_MODULE"] = module
        environment["I156_TARGET"] = str(TARGET)
        process = _run_child(
            (
                str(TARGET_PYTHON),
                "-I",
                "-s",
                "-B",
                "-X",
                "utf8",
                "-c",
                _MODULE_SOURCE,
            ),
            cwd,
            environment,
            60,
        )
        value = _canonical_child_json(process)
        if value.get("module") != module:
            _fail("module identity")
        origins = value.get("origins")
        if (
            type(origins) is not list
            or not origins
            or any(type(item) is not str or item.startswith("/") for item in origins)
        ):
            _fail("module origins")
        result[project] = origins
    return result


def _classify_cli(
    name: str,
    process: subprocess.CompletedProcess[bytes],
) -> str:
    if name in CLI_SUCCESS:
        if process.returncode != 0 or process.stderr != b"":
            _fail("CLI success")
        return "success"
    if name == "f2py":
        if process.returncode != 0 or process.stderr != b"Unknown option '--help'\n":
            _fail("f2py CLI")
        return "success_with_stderr"
    if name == "torchfrtrace":
        if (
            process.returncode != 0
            or process.stderr
            != b"tabulate is not installed. Proceeding without it.\n"
        ):
            _fail("torchfrtrace CLI")
        return "success_with_stderr"
    if name == "huggingface-cli":
        if process.returncode != 1 or b"deprecated" not in process.stderr:
            _fail("deprecated CLI")
        return "expected_deprecated_failure"
    if name == "transformers":
        if (
            process.returncode != 1
            or b"NameError: name 'TypeAdapter' is not defined"
            not in process.stderr
        ):
            _fail("optional dependency CLI")
        return "known_optional_dependency_failure"
    _fail("CLI inventory")


def _collect_cli_behaviors(
    plan: installer.InstallPlan,
    cwd: Path,
    base_environment: dict[str, str],
) -> list[dict[str, object]]:
    expected = {item.name: item for item in plan.console_scripts}
    if set(expected) != CLI_SUCCESS | CLI_SUCCESS_WITH_STDERR | CLI_EXPECTED_FAILURE:
        _fail("CLI expected inventory")
    result = []
    for name, console in sorted(expected.items()):
        try:
            observed = os.lstat(console.destination)
            raw = console.destination.read_bytes()
        except OSError:
            _fail("CLI wrapper")
        if (
            not stat.S_ISREG(observed.st_mode)
            or stat.S_IMODE(observed.st_mode) != 0o755
            or observed.st_nlink != 1
            or raw != console.payload
        ):
            _fail("CLI wrapper binding")
        process = _run_child(
            (str(console.destination), "--help"),
            cwd,
            base_environment,
            30,
        )
        classification = _classify_cli(name, process)
        result.append(
            {
                "classification": classification,
                "name": name,
                "returncode": process.returncode,
                "stderr_bytes": len(process.stderr),
                "stderr_sha256": hashlib.sha256(process.stderr).hexdigest(),
                "stdout_bytes": len(process.stdout),
                "stdout_sha256": hashlib.sha256(process.stdout).hexdigest(),
                "wrapper_sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    return result


def _receipt_domain(receipt: dict[str, object]) -> dict[str, object]:
    return {**receipt, "receipt_self_sha256": "0" * 64}


def validate_host_receipt(receipt: dict[str, object]) -> bool:
    if type(receipt) is not dict:
        _fail("host receipt type")
    expected_keys = {
        "adb_executed",
        "b2_artifact_sha256",
        "b2_receipt_sha256",
        "cli_results",
        "console_all_rc0",
        "contract_id",
        "distribution_versions",
        "host_process_count",
        "install_apply_durability_complete",
        "install_result",
        "installation_attempt_count",
        "installation_retried",
        "known_limitations",
        "metadata_file_rows",
        "metadata_only_distributions",
        "module_origins",
        "network_access_requested",
        "package_install_executed",
        "physical_board_executed",
        "pip_executed",
        "qualification_state",
        "receipt_self_sha256",
        "release_blocked",
        "required_helion_cli_verified",
        "schema",
        "source_files",
        "status",
    }
    cli = receipt.get("cli_results")
    modules = receipt.get("module_origins")
    versions = receipt.get("distribution_versions")
    if (
        set(receipt) != expected_keys
        or receipt.get("schema") != 1
        or receipt.get("contract_id") != CONTRACT_ID
        or receipt.get("status") != "I156_HOST_PASS_RELEASE_BLOCKED"
        or receipt.get("qualification_state") != "CLI_VERIFIED"
        or receipt.get("b2_artifact_sha256") != B2_ARTIFACT_SHA256
        or receipt.get("b2_receipt_sha256") != B2_RECEIPT_SHA256
        or type(versions) is not dict
        or len(versions) != 46
        or receipt.get("metadata_file_rows") != 22_775
        or receipt.get("metadata_only_distributions") != list(METADATA_ONLY)
        or type(modules) is not dict
        or set(modules) != {project for project, _module in MODULES}
        or type(cli) is not list
        or len(cli) != 17
        or {item.get("name") for item in cli}
        != CLI_SUCCESS | CLI_SUCCESS_WITH_STDERR | CLI_EXPECTED_FAILURE
        or receipt.get("host_process_count") != 63
        or receipt.get("install_apply_durability_complete") is not True
        or receipt.get("installation_attempt_count") != 1
        or receipt.get("installation_retried") is not False
        or receipt.get("package_install_executed") is not True
        or receipt.get("pip_executed") is not False
        or receipt.get("network_access_requested") is not False
        or receipt.get("adb_executed") is not False
        or receipt.get("physical_board_executed") is not False
        or receipt.get("release_blocked") is not True
        or receipt.get("required_helion_cli_verified") is not True
        or type(receipt.get("source_files")) is not dict
        or set(receipt["source_files"])
        != {
            str(I154_PRODUCTION),
            str(I154_TEST),
            str(I155_PRODUCTION),
            str(I155_TEST),
            str(I156_PRODUCTION),
            str(I156_TEST),
        }
        or any(
            type(value) is not str or not _SHA256.fullmatch(value)
            for value in receipt["source_files"].values()
        )
        or receipt.get("console_all_rc0") is not False
        or receipt.get("known_limitations")
        != [
            "huggingface-cli is deprecated and intentionally returns 1",
            "transformers CLI requires an unfrozen optional serving extra",
        ]
        or type(receipt.get("install_result")) is not dict
        or receipt["install_result"].get("plan_sha256")
        != INSTALL_PLAN_SHA256
        or receipt["install_result"].get("static_verified") is not True
        or receipt["install_result"].get("durability_complete") is not False
        or type(receipt.get("receipt_self_sha256")) is not str
        or not _SHA256.fullmatch(receipt["receipt_self_sha256"])
        or receipt["receipt_self_sha256"]
        != hashlib.sha256(_canonical(_receipt_domain(receipt))).hexdigest()
    ):
        _fail("host receipt")
    return True


def validate_host_receipt_current(
    receipt: dict[str, object],
    repo: Path,
) -> bool:
    validate_host_receipt(receipt)
    validate_source_pins(repo)
    if receipt["source_files"] != _source_files(repo):
        _fail("host receipt current sources")
    return True


def build_host_receipt(repo: Path) -> dict[str, object]:
    validate_b2_evidence()
    plan = reconstruct_installed_plan(repo)
    result = _verify_installed_plan(plan)
    with tempfile.TemporaryDirectory(
        prefix="i156-host-",
        dir=TARGET.parent,
    ) as temporary:
        cwd = Path(temporary)
        environment = _child_environment(cwd)
        metadata = _collect_metadata(plan, cwd, environment)
        origins = _collect_module_origins(cwd, environment)
        cli = _collect_cli_behaviors(plan, cwd, environment)
    receipt = {
        "adb_executed": False,
        "b2_artifact_sha256": B2_ARTIFACT_SHA256,
        "b2_receipt_sha256": B2_RECEIPT_SHA256,
        "cli_results": cli,
        "console_all_rc0": False,
        "contract_id": CONTRACT_ID,
        "distribution_versions": metadata["versions"],
        "host_process_count": 63,
        "install_apply_durability_complete": True,
        "install_result": asdict(result),
        "installation_attempt_count": 1,
        "installation_retried": False,
        "known_limitations": [
            "huggingface-cli is deprecated and intentionally returns 1",
            "transformers CLI requires an unfrozen optional serving extra",
        ],
        "metadata_file_rows": metadata["file_rows"],
        "metadata_only_distributions": list(METADATA_ONLY),
        "module_origins": origins,
        "network_access_requested": False,
        "package_install_executed": True,
        "physical_board_executed": False,
        "pip_executed": False,
        "qualification_state": "CLI_VERIFIED",
        "receipt_self_sha256": "0" * 64,
        "release_blocked": True,
        "required_helion_cli_verified": True,
        "schema": 1,
        "source_files": _source_files(repo),
        "status": "I156_HOST_PASS_RELEASE_BLOCKED",
    }
    sealed = {
        **receipt,
        "receipt_self_sha256": hashlib.sha256(_canonical(receipt)).hexdigest(),
    }
    validate_host_receipt(sealed)
    return sealed


def host_receipt_bytes(receipt: dict[str, object]) -> bytes:
    validate_host_receipt(receipt)
    return _canonical(receipt) + b"\n"


def persist_host_receipt(repo: Path) -> dict[str, object]:
    """Collect and durably publish the unique I156 host receipt."""
    receipt = build_host_receipt(repo)
    validate_host_receipt_current(receipt, repo)
    raw = host_receipt_bytes(receipt)
    parent_fd = os.open(
        HOST_EVIDENCE.parent,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    directory_fd = -1
    file_fd = -1
    created = False
    name = HOST_EVIDENCE.name
    basename = HOST_RECEIPT.name
    try:
        parent_stat = os.fstat(parent_fd)
        if (
            not stat.S_ISDIR(parent_stat.st_mode)
            or parent_stat.st_uid != os.getuid()
            or stat.S_IMODE(parent_stat.st_mode) != 0o700
        ):
            _fail("host evidence parent")
        try:
            os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            _fail("host evidence requires absent")
        os.mkdir(name, 0o700, dir_fd=parent_fd)
        created = True
        os.fsync(parent_fd)
        directory_fd = os.open(
            name,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=parent_fd,
        )
        os.fchmod(directory_fd, 0o700)
        directory_stat = os.fstat(directory_fd)
        directory_name_stat = os.stat(
            name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        if (
            not stat.S_ISDIR(directory_stat.st_mode)
            or directory_stat.st_uid != os.getuid()
            or stat.S_IMODE(directory_stat.st_mode) != 0o700
            or (directory_stat.st_dev, directory_stat.st_ino)
            != (directory_name_stat.st_dev, directory_name_stat.st_ino)
        ):
            _fail("host evidence directory")
        file_fd = os.open(
            basename,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | os.O_CLOEXEC
            | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory_fd,
        )
        os.fchmod(file_fd, 0o600)
        view = memoryview(raw)
        while view:
            written = os.write(file_fd, view)
            if written <= 0:
                _fail("host receipt write")
            view = view[written:]
        os.fsync(file_fd)
        file_stat = os.fstat(file_fd)
        os.close(file_fd)
        file_fd = -1
        read_fd = os.open(
            basename,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=directory_fd,
        )
        try:
            observed = b""
            while len(observed) <= len(raw):
                chunk = os.read(read_fd, len(raw) + 1 - len(observed))
                if not chunk:
                    break
                observed += chunk
            read_stat = os.fstat(read_fd)
        finally:
            os.close(read_fd)
        if (
            observed != raw
            or (file_stat.st_dev, file_stat.st_ino)
            != (read_stat.st_dev, read_stat.st_ino)
            or read_stat.st_uid != os.getuid()
            or read_stat.st_nlink != 1
            or stat.S_IMODE(read_stat.st_mode) != 0o600
        ):
            _fail("host receipt readback")
        os.fsync(directory_fd)
        os.fsync(parent_fd)
        return {
            "directory_device": directory_stat.st_dev,
            "directory_inode": directory_stat.st_ino,
            "receipt_inode": read_stat.st_ino,
            "receipt_raw_sha256": hashlib.sha256(raw).hexdigest(),
            "receipt_self_sha256": receipt["receipt_self_sha256"],
            "receipt_size": len(raw),
        }
    except BaseException:
        if file_fd >= 0:
            os.close(file_fd)
        if created:
            if directory_fd >= 0:
                try:
                    os.unlink(basename, dir_fd=directory_fd)
                    os.fsync(directory_fd)
                except FileNotFoundError:
                    pass
            try:
                os.rmdir(name, dir_fd=parent_fd)
                os.fsync(parent_fd)
            except OSError:
                pass
        raise
    finally:
        if directory_fd >= 0:
            os.close(directory_fd)
        os.close(parent_fd)
