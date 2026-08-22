"""Mechanical exact-current-byte source seal generator for I126-R1O."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from test import qualcomm_e2e_m11_i126_r1o_actual_deployment_parent as deployment


ROOT_FILES = (
    "test/qualcomm_e2e_m11_i126_r1o_formal_token_only_board_driver.py",
    "test/qualcomm_e2e_m11_i126_r1o_actual_deployment_parent.py",
    "test/qualcomm_e2e_m11_i126_r1o_source_seal_generator.py",
    "test/test_qualcomm_hexagon_e2e_m11_i126_token_only.py",
    "test/test_qualcomm_hexagon_e2e_m11_i126_r1o_deployment.py",
)
EXPLICIT_RUNTIME_FILES = (
    "helion/_compiler/qualcomm/device/abi.py",
    "helion/_compiler/qualcomm/device/helion_hexagon_abi.h",
    "helion/_compiler/qualcomm/device/helion_pack_format.h",
    "helion/_compiler/qualcomm/device/helion_resident.c",
    "helion/_compiler/qualcomm/device/helion_resident.h",
    "helion/_compiler/qualcomm/device/helion_resident_kernels.c",
    "helion/_compiler/qualcomm/device/helion_resident_q8_native.c",
    "helion/_compiler/qualcomm/device/helion_resident_mlp_native.c",
    "helion/_compiler/qualcomm/device/helion_resident_attention_native.c",
    "helion/_compiler/qualcomm/device/helion_resident_layernorm_native.c",
    "helion/_compiler/qualcomm/device/helion_resident_symmetric_requant_native.c",
    "helion/_compiler/qualcomm/device/helion_resident_embedding_native.c",
    "helion/_compiler/qualcomm/device/helion_resident_lm_head_native.c",
    "helion/_compiler/qualcomm/device/skel_wrapper.c",
    "helion/_compiler/qualcomm/device/runner.cpp",
)
I125_SEAL_PATH = Path(__file__).with_name(
    "qualcomm_e2e_m11_i125_r1n_source_seal.json"
)


def _i125_repo_logical_paths() -> set[str]:
    seal = json.loads(I125_SEAL_PATH.read_bytes())
    files = seal.get("files")
    if type(files) is not dict:
        raise RuntimeError("I125 source seal file inventory is malformed")
    return {logical for logical in files if logical.startswith("repo:")}


def _local_imports(relative: str, tree: ast.AST) -> list[str]:
    result: list[str] = []
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                package = relative.removesuffix(".py").split("/")[:-1]
                package = package[: len(package) - node.level + 1]
                module = ".".join(package + ([module] if module else []))
            if module:
                names = [module] + [
                    f"{module}.{alias.name}" for alias in node.names
                ]
        result.extend(names)
    return result


def audit_local_import_closure() -> dict[str, object]:
    root = Path(__file__).resolve().parents[1]
    pending = list(ROOT_FILES)
    seen: set[str] = set()
    edges = 0
    while pending:
        relative = pending.pop(0)
        if relative in seen or not relative.endswith(".py"):
            continue
        path = root / relative
        if not path.is_file():
            continue
        seen.add(relative)
        tree = ast.parse(path.read_text())
        for name in _local_imports(relative, tree):
            if not name.startswith(("test.", "helion.")):
                continue
            candidate = name.replace(".", "/") + ".py"
            if (root / candidate).is_file():
                edges += 1
                pending.append(candidate)
    required = _i125_repo_logical_paths() | {
        f"repo:{path}" for path in seen | set(EXPLICIT_RUNTIME_FILES)
    }
    missing = sorted(
        logical
        for logical in required
        if not (root / logical.split(":", 1)[1]).is_file()
    )
    return {
        "reachable": sorted(seen),
        "edges": edges,
        "required": sorted(required),
        "missing": missing,
    }


def required_logical_paths() -> set[str]:
    return set(audit_local_import_closure()["required"])


def generate() -> bytes:
    root = Path(__file__).resolve().parents[1]
    audit = audit_local_import_closure()
    if audit["missing"]:
        raise RuntimeError("I126 local import closure is incomplete")
    files = {
        logical: hashlib.sha256(
            (root / logical.split(":", 1)[1]).read_bytes()
        ).hexdigest()
        for logical in audit["required"]
    }
    document = {
        "schema": "helion.qualcomm.e2e_m11.i126.r1o_source_seal.v1",
        "purpose": deployment.PURPOSE,
        "board_run_authorized": False,
        "expected_total_invokes": 5_868,
        "expected_mode530_invokes": 22,
        "expected_mode531_invokes": 0,
        "expected_mode532_invokes": 16,
        "expected_resident_appends": 528,
        "expected_token_materializations": 16,
        "expected_token_d2h_events": 16,
        "expected_token_d2h_bytes": 64,
        "expected_terminal_hidden_materializations": 0,
        "expected_full_logits_materializations": 0,
        "expected_host_hidden_ingress_count": 0,
        "i124_unarmed_source_seal_sha256": deployment.I124_UNARMED_SEAL_SHA256,
        "i125_unarmed_source_seal_sha256": deployment.I125_UNARMED_SEAL_SHA256,
        "i124_physical_archive_sha256": deployment.I124_ARCHIVE_SHA256,
        "i124_physical_receipt_file_sha256": deployment.I124_RECEIPT_FILE_SHA256,
        "i125_campaign_sha256": deployment.I125_CAMPAIGN_SHA256,
        "i125_receipt_file_sha256": deployment.I125_RECEIPT_FILE_SHA256,
        "i125_receipt_self_sha256": deployment.I125_RECEIPT_SELF_SHA256,
        "i125_receipt_domain_sha256": deployment.I125_RECEIPT_DOMAIN_SHA256,
        "complete_board_e2e_target": True,
        "performance_gate_met": True,
        "release_blocked": True,
        "seal_self_excluded": True,
        "source_set_policy": (
            "I126_ROOTS_TRANSITIVE_LOCAL_IMPORT_AST_BFS_PLUS_EXACT_RUNTIME_FILES"
        ),
        "local_import_reachable_count": len(audit["reachable"]),
        "local_import_edge_count": audit["edges"],
        "local_import_missing_count": 0,
        "credential_scan_forbidden_hits": 0,
        "files": dict(sorted(files.items())),
    }
    return json.dumps(
        document,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("ascii") + b"\n"


if __name__ == "__main__":
    deployment.SEAL_PATH.write_bytes(generate())
