"""F-A7.2 board-free audit of production runner residency mechanisms.

Every observation in this file is STRUCTURAL.  It reads checked-in source and
the host protocol construction; it does not create allocation identities,
simulate board reply statistics, or claim runtime residency.
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "helion/_compiler/qualcomm/device/runner.cpp"
REGISTRY = (
    ROOT
    / "helion/_compiler/qualcomm/device/helion_resident_map_registry.h"
)
DEVICE_RUNNER = ROOT / "helion/_compiler/qualcomm/device_runner.py"
DEVICE_TENSOR = (
    ROOT / "helion/_compiler/qualcomm/device/hexagon_device_tensor.py"
)
TORCH_OP = ROOT / "helion/_compiler/qualcomm/torch_op.py"
TORCH_MODULE = ROOT / "helion/_compiler/qualcomm/torch_module.py"
ACTIVATION_BRIDGE = ROOT / "helion/_compiler/qualcomm/activation_bridge.py"
ABI = ROOT / "helion/_compiler/qualcomm/device/abi.py"
RESIDENT_Q8 = (
    ROOT / "helion/_compiler/qualcomm/device/helion_resident_q8_native.c"
)
RESIDENT_MLP = (
    ROOT / "helion/_compiler/qualcomm/device/helion_resident_mlp_native.c"
)

EVIDENCE_LEVEL = "STRUCTURAL"


def _source(path: Path) -> str:
    return path.read_text()


def _line(path: Path, needle: str, *, occurrence: int = 1) -> dict[str, object]:
    matches = [
        number
        for number, text in enumerate(_source(path).splitlines(), start=1)
        if needle in text
    ]
    assert len(matches) >= occurrence, (path, needle, matches)
    return {
        "file": str(path.relative_to(ROOT)),
        "line": matches[occurrence - 1],
        "evidence_level": EVIDENCE_LEVEL,
    }


def _between(source: str, start: str, end: str) -> str:
    begin = source.index(start)
    finish = source.index(end, begin)
    return source[begin:finish]


def _ledger() -> dict[str, object]:
    runner = _source(RUNNER)
    device_runner = _source(DEVICE_RUNNER)
    torch_op = _source(TORCH_OP)
    torch_module = _source(TORCH_MODULE)
    activation_bridge = _source(ACTIVATION_BRIDGE)
    abi = _source(ABI)
    resident_q8 = _source(RESIDENT_Q8)
    resident_mlp = _source(RESIDENT_MLP)

    cache_branch = _between(runner, "if (has_cache) {", "} else if (has_b64) {")
    legacy_invoke = _between(
        runner,
        'if (op != "invoke") protocol_abort',
        "/* EOF without an explicit close",
    )
    resident_invoke = _between(
        runner,
        'if (op == "invoke_resident") {',
        'if (op != "invoke") protocol_abort',
    )
    legacy_host = _between(
        device_runner,
        "        if decision.selected_path is rt.Path.LEGACY:",
        "        return t\n",
    )

    assert runner.count("from_slot[i] = true;") == 1
    assert "cache_find(want_cid)" in cache_branch
    assert "resident weight canary broken" in cache_branch
    assert "in[i].mem = ent.mem;" in cache_branch
    assert "from_slot[i] = true;" in cache_branch
    assert runner.count("g_cache.push_back(e);") == 1
    assert 'if (op == "weight_put")' in runner
    assert "%s-%lld-%d-%d" in runner

    assert "load_input_inline(in[i], b64" in legacy_invoke
    assert "out.mem = rpc_alloc(alloc_size(out.bytes));" in legacy_invoke
    assert "if (!from_slot[i]) rpc_free(in[i].mem);" in legacy_invoke
    assert "rpc_free(out.mem);" in legacy_invoke
    assert "resident_find_by_fd" not in legacy_invoke

    assert "resolve_operand(in_desc[i]" in resident_invoke
    assert "helion_resident_registry_lookup" in resident_invoke
    assert "helion_hexagon_run_resident" in resident_invoke
    assert "rpc_free(outb" not in resident_invoke
    assert "rpc_free(ins" not in resident_invoke

    assert "sess.invoke(" in legacy_host
    assert "invoke_resident" not in legacy_host
    assert "(act.tobytes(), int(act.size))" in legacy_host
    assert "(hr.ResidentWeight(want), len(handle.blob))" in legacy_host
    assert "inline_out=True" in legacy_host
    assert "if resident is not None:" in device_runner
    assert "ctx.invoke_resident(" in device_runner
    assert "out = ab.apply_correction" in torch_op
    assert "out = out + self.bias" in torch_module
    assert "symmetric: bool = True" in torch_module
    assert "if symmetric:" in activation_bridge

    assert '"f_a3_q8_projection_m1": 513' in abi
    assert '"f_a3_bias_add_f32": 514' in abi
    assert '"f_a4_requant_u8": 516' in abi
    assert "partial_i64 -= z * (long long)sumw" in resident_q8
    assert "out[m * N + n] = pre[m * N + n] + bias[n]" in resident_q8
    assert "out0_elements != M * N + M * 8" in resident_mlp
    assert "azp[m] = zp_s8 + 128" in resident_mlp

    return {
        "audit": "F-A7.2 production runner residency delta",
        "board_binding": "UNSET",
        "evidence_level": EVIDENCE_LEVEL,
        "runtime_verdict": "NOT_MEASURED",
        "mechanisms": {
            "legacy_weight_lru": {
                "scope": "packed weight host rpcmem only",
                "storage": _line(RUNNER, "std::vector<WeightEntry> g_cache"),
                "capacity": _line(RUNNER, "g_cache_cap = 128LL"),
                "capacity_override": _line(RUNNER, "g_cache_cap = v;"),
                "key": (
                    "sha256(received bytes)-byte_count-layout-format_version"
                ),
                "key_derivation": _line(
                    RUNNER, 'std::snprintf(keybuf, sizeof(keybuf), "%s-%lld-%d-%d"'
                ),
                "lookup": _line(RUNNER, "int cache_find("),
                "invoke_hit_lookup": _line(RUNNER, "cache_find(want_cid)"),
                "invoke_miss_reject": _line(
                    RUNNER, 'protocol_abort(tag + ": " + want_cid'
                ),
                "eviction": _line(RUNNER, "int cache_evict_to("),
                "put": _line(RUNNER, "g_cache.push_back(e)"),
                "drop": _line(RUNNER, 'if (op == "weight_drop")'),
                "close": _line(
                    RUNNER, "teardown_resident_session(h);", occurrence=1
                ),
                "eof_clear": _line(
                    RUNNER, "teardown_resident_session(h);", occurrence=2
                ),
                "from_slot_condition": (
                    "in{i}_cache names a live validated weight entry; declared "
                    "bytes match and its canary is intact"
                ),
                "from_slot_assignment": _line(
                    RUNNER, "from_slot[i] = true;"
                ),
                "not_activation_residency": True,
            },
            "generic_resident_tensor": {
                "scope": "mutable activation/output/weight/bias storage",
                "storage": _line(
                    RUNNER, "std::vector<ResidentBuffer> g_resident"
                ),
                "allocate_and_prepare": _line(
                    RUNNER, "helion_resident_registry_prepare("
                ),
                "invoke_lookup_only": _line(
                    RUNNER, "helion_resident_registry_lookup("
                ),
                "invoke": _line(RUNNER, "helion_hexagon_run_resident("),
                "explicit_release": _line(
                    RUNNER, "helion_resident_registry_release(", occurrence=2
                ),
                "session_pool": _line(
                    DEVICE_TENSOR, "class HexagonSessionPool:"
                ),
                "wired_to_production_entry": "EXPLICIT_OPT_IN",
            },
        },
        "persistent_mapping_registry": {
            "identity": ["fd", "generation", "storage_bytes"],
            "max_entries": _line(REGISTRY, "HELION_RESIDENT_REGISTRY_MAX 64"),
            "prepare": _line(
                REGISTRY, "int helion_resident_registry_prepare("
            ),
            "lookup_maps_nothing": _line(
                REGISTRY, "Hot-path validation: every operand"
            ),
            "release": _line(
                REGISTRY, "int helion_resident_registry_release("
            ),
            "reset": _line(
                REGISTRY, "void helion_resident_registry_reset("
            ),
            "users": [
                "buffer_alloc",
                "invoke_resident",
                "buffer_release",
                "context_reset",
                "close",
            ],
            "eof_caveat_resolution": {
                "shared_teardown": _line(
                    RUNNER, "void teardown_resident_session(remote_handle64 h)"
                )
            },
        },
        "legacy_production_call_shape": {
            "entry": _line(DEVICE_RUNNER, "def __call__("),
            "activation": "inline bytes",
            "weight": "legacy ResidentWeight cache reference",
            "scale": "inline bytes",
            "output": "inline fp32 bytes",
            "session_call": _line(DEVICE_RUNNER, "res = sess.invoke("),
            "activation_alloc": _line(
                RUNNER, "b.mem = rpc_alloc(alloc_size(b.bytes));", occurrence=2
            ),
            "output_alloc": _line(
                RUNNER, "out.mem = rpc_alloc(alloc_size(out.bytes));"
            ),
            "input_free": _line(
                RUNNER, "if (!from_slot[i]) rpc_free(in[i].mem);"
            ),
            "output_free": _line(RUNNER, "rpc_free(out.mem);"),
            "activation_resident": False,
            "output_resident": False,
        },
        "device_post_ops": {
            "legacy_host_correction": _line(TORCH_OP, "out = ab.apply_correction"),
            "legacy_host_bias": _line(TORCH_MODULE, "out = out + self.bias"),
            "resident_projection_owns_correction": _line(
                RESIDENT_Q8, "partial_i64 -= z * (long long)sumw"
            ),
            "resident_bias_mode": _line(ABI, '"f_a3_bias_add_f32": 514'),
            "resident_requant_mode": _line(ABI, '"f_a4_requant_u8": 516'),
            "requant_envelope": "u8[M,N] + azp int32[M] + ascale fp32[M]",
            "semantic_gap": {
                "production_default": "symmetric per-token",
                "production_default_source": _line(
                    TORCH_MODULE, "symmetric: bool = True", occurrence=1
                ),
                "resident_mode_516": "asymmetric per-token",
                "resident_mode_516_source": _line(
                    RESIDENT_MLP, "Per-token(1,N) asymmetric"
                ),
                "required_resolution": (
                    "add/select a symmetric resident requant contract or make an "
                    "explicit, separately validated production semantic change"
                ),
                "current_resolution": (
                    "F-A8 explicit opt-in selects the frozen asymmetric mode-516 "
                    "path; the public symmetric default remains on legacy"
                ),
            },
        },
        "required_delta": [
            {
                "area": "production host routing",
                "change": (
                    "route device execution through HexagonDeviceContext, "
                    "HexagonSessionPool, HexagonDeviceTensor, and invoke_resident"
                ),
            },
            {
                "area": "storage ownership",
                "change": (
                    "use role-keyed explicit-lifetime resident pool slots; do not "
                    "reuse the immutable content-keyed weight LRU"
                ),
            },
            {
                "area": "numerics",
                "change": (
                    "select the resident Q8 projection that owns zero-point "
                    "correction, then resident bias mode 514; use resident "
                    "requant only after resolving symmetric-vs-asymmetric semantics"
                ),
            },
            {
                "area": "protocol",
                "change": (
                    "carry the prior output descriptor into the next resident "
                    "invoke and defer D2H until the terminal consumer"
                ),
            },
        ],
    }


def test_f_a7_2_structural_runner_residency_delta() -> None:
    ledger = _ledger()

    assert ledger["evidence_level"] == EVIDENCE_LEVEL
    assert ledger["runtime_verdict"] == "NOT_MEASURED"
    assert ledger["mechanisms"]["legacy_weight_lru"][
        "not_activation_residency"
    ]
    assert ledger["mechanisms"]["generic_resident_tensor"][
        "wired_to_production_entry"
    ] == "EXPLICIT_OPT_IN"
    assert not ledger["legacy_production_call_shape"]["activation_resident"]
    assert not ledger["legacy_production_call_shape"]["output_resident"]
    assert len(ledger["required_delta"]) == 4

    encoded = json.dumps(ledger, sort_keys=True)
    for forbidden in (
        "uuid4",
        "tempfile",
        "SIMULATED_IDENTITY",
        "reply_stats",
    ):
        assert forbidden not in encoded
    print("F_A7_2_STRUCTURAL_LEDGER=" + encoded)
