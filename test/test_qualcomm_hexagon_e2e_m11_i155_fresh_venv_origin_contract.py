"""Synthetic tests for the I155 fresh-venv origin contract."""

from __future__ import annotations

import builtins
from dataclasses import FrozenInstanceError, replace
import errno
import hashlib
import json
import os
import stat
import subprocess
import venv
import pytest

from test import qualcomm_e2e_m11_i155_fresh_venv_origin_contract as i155


def test_fresh_venv_plan_valid_roundtrip_is_pure_and_relative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("fresh venv pure plan attempted an external effect")

    with monkeypatch.context() as patcher:
        patcher.setattr(builtins, "open", forbidden)
        for name in ("stat", "lstat", "open", "mkdir"):
            patcher.setattr(os, name, forbidden)
        patcher.setattr(subprocess, "run", forbidden)
        patcher.setattr(subprocess, "Popen", forbidden)
        patcher.setattr(venv, "EnvBuilder", forbidden)
        target = "/home/kevin/.helion/i155-fresh-valid"
        plan = i155.build_fresh_venv_plan(target)
        assert i155.validate_fresh_venv_plan(plan) is True
        projection = i155.fresh_venv_plan_projection(plan)
    assert calls == []
    assert i155.B0_PARENT_PRODUCTION_SHA256 == (
        "21c7946f2e338c0abfc56c8bbf28f60683f1646d5de3ec74ac49bf9636ae8ecd"
    )
    assert i155.B0_PARENT_TEST_SHA256 == (
        "f26ce636c3a66adc4e03fbe1897392770e70ff93e54a5600ea9e6ad9cc26b0d3"
    )
    assert i155.BASE_INTERPRETER == i155.BaseInterpreterFacts(
        "/home/kevin/miniconda3/envs/main/bin/python",
        "/home/kevin/miniconda3/envs/main/bin/python3.11",
        "4e91ed2996061bd2697608978dc3ba3e7f7e94d875d7c9f487fb8382282e5235",
        "CPython",
        "3.11.15",
        "linux",
        "x86_64",
        "linux-x86_64",
    )
    assert plan.target_root == target
    assert plan.python_path == f"{target}/bin/python"
    assert plan.cfg_path == f"{target}/pyvenv.cfg"
    assert plan.requires_absent is True
    assert all(
        getattr(plan, name) is False
        for name in (
            "system_site_packages",
            "clear",
            "symlinks",
            "upgrade",
            "with_pip",
            "upgrade_deps",
        )
    )
    assert plan.prompt is None
    assert projection["target_relative"] == "i155-fresh-valid"
    assert projection["approved_root"] == "/home/kevin/.helion"
    assert projection["i154_production_sha256"] == (
        "3f79bf0025ed1a201699857847a7e6cf03b3bc4ef816d3bae96e7cfaf644716c"
    )
    assert projection["i154_test_sha256"] == (
        "cb0907accf6fe5aae0779604e2345ecb37f33e9291f7e00e6311f1c3ce068f39"
    )
    assert projection["i153_receipt_raw_sha256"] == (
        "f7725fb22dc13b9aac493bc64e41efd0751224c6203f33574701653df80d8677"
    )
    assert projection["base"]["invoke_path"] == (
        "/home/kevin/miniconda3/envs/main/bin/python"
    )
    assert projection["base"]["resolved_path"] == (
        "/home/kevin/miniconda3/envs/main/bin/python3.11"
    )
    raw = json.dumps(
        projection,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    assert plan.plan_sha256 == hashlib.sha256(raw).hexdigest()
    with pytest.raises(FrozenInstanceError):
        plan.clear = True


@pytest.mark.parametrize(
    "field,value",
    (
        ("approved_root", "/home/kevin/.helion-other"),
        ("i154_production_sha256", "1" * 64),
        ("i154_test_sha256", "2" * 64),
        ("i153_receipt_raw_sha256", "3" * 64),
        ("invoke_path", "/other/python"),
        ("resolved_path", "/other/python3.11"),
    ),
)
def test_fresh_venv_projection_semantic_drift_refuses(
    field: str,
    value: str,
) -> None:
    plan = i155.build_fresh_venv_plan(
        "/home/kevin/.helion/i155-fresh-drift"
    )
    if field in ("invoke_path", "resolved_path"):
        base = replace(plan.base_interpreter, **{field: value})
        drifted = replace(plan, base_interpreter=base)
    else:
        drifted = replace(plan, **{field: value})
    drift_hash = i155._fresh_venv_plan_sha256(drifted)
    assert drift_hash != plan.plan_sha256
    with pytest.raises(i155.I155ContractError, match="plan hash"):
        i155.validate_fresh_venv_plan(drifted)
    resealed = replace(drifted, plan_sha256=drift_hash)
    with pytest.raises(i155.I155ContractError, match="fresh venv plan"):
        i155.validate_fresh_venv_plan(resealed)


def test_parent_pins_states_and_minimal_canonical_json() -> None:
    assert i155.PARENT_PINS == i155.ParentPins(
        "test/qualcomm_e2e_m11_i154_stdlib_wheel_installer.py",
        "3f79bf0025ed1a201699857847a7e6cf03b3bc4ef816d3bae96e7cfaf644716c",
        "test/test_qualcomm_hexagon_e2e_m11_i154_stdlib_wheel_installer.py",
        "cb0907accf6fe5aae0779604e2345ecb37f33e9291f7e00e6311f1c3ce068f39",
        "f7725fb22dc13b9aac493bc64e41efd0751224c6203f33574701653df80d8677",
    )
    assert i155.QUALIFICATION_STATES == (
        "CREATED",
        "INSTALLED",
        "STATIC_VERIFIED",
        "ORIGIN_VERIFIED",
        "CLI_VERIFIED",
        "PHYSICAL_BLOCKED",
    )
    raw = b'{"ok":true,"state":"CREATED"}\n'
    assert i155._load_canonical_json(raw) == {
        "ok": True,
        "state": "CREATED",
    }


@pytest.mark.parametrize(
    "raw,match",
    (
        (b'{"ok":true,"ok":true}\n', "duplicate JSON key"),
        (b'{"value":NaN}\n', "JSON constant NaN"),
    ),
)
def test_canonical_json_refuses_duplicate_and_nonfinite(
    raw: bytes,
    match: str,
) -> None:
    with pytest.raises(i155.I155ContractError, match=match):
        i155._load_canonical_json(raw)


def _valid_command_values(
    fact_specs: tuple[i155.FactSpec, ...] = (),
) -> dict[str, object]:
    target = "/fresh/i155-target"
    executable = f"{target}/bin/python"
    source = "origin_probe()"
    return {
        "command_id": "origin.imports",
        "phase": "origin",
        "success_state": i155.QualificationState.ORIGIN_VERIFIED,
        "target_root": target,
        "executable": executable,
        "cwd": target,
        "argv": (executable, "-I", "-s", "-c", source),
        "environment": (
            ("HOME", f"{target}/home"),
            ("PATH", f"{target}/bin"),
            ("PYTHONDONTWRITEBYTECODE", "1"),
            ("PYTHONHASHSEED", "0"),
            ("PYTHONNOUSERSITE", "1"),
        ),
        "probe_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "fact_specs": fact_specs,
        "timeout_seconds": 30,
        "max_stdout_bytes": 4096,
        "require_empty_stderr": True,
    }


def test_valid_origin_child_evidence_roundtrip_is_immutable() -> None:
    facts = (
        i155.FactSpec("count", "nonnegative_int"),
        i155.FactSpec("digest", "sha256"),
        i155.FactSpec("enabled", "bool"),
        i155.FactSpec("label", "string"),
        i155.FactSpec("modules", "string_list", 4),
        i155.FactSpec("origin", "relative_posix"),
    )
    spec = i155.ChildCommandSpec(**_valid_command_values(facts))
    flags = i155.honest_flags_for_state(spec.success_state)
    payload = {
        "schema": 1,
        "contract_id": i155.CONTRACT_ID,
        "command_id": spec.command_id,
        "phase": spec.phase,
        "state": spec.success_state.value,
        "ok": True,
        "flags": {
            name: getattr(flags, name) for name in i155.HonestFlags.__slots__
        },
        "facts": {
            "count": 7,
            "digest": "b" * 64,
            "enabled": True,
            "label": "fresh origin",
            "modules": ["alpha", "beta"],
            "origin": "lib/python/site-packages/alpha.py",
        },
    }
    raw = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii") + b"\n"
    evidence = i155.validate_child_json(raw, spec)
    assert evidence == i155.ChildEvidence(
        1,
        i155.CONTRACT_ID,
        "origin.imports",
        "origin",
        i155.QualificationState.ORIGIN_VERIFIED,
        True,
        flags,
        (
            ("count", 7),
            ("digest", "b" * 64),
            ("enabled", True),
            ("label", "fresh origin"),
            ("modules", ("alpha", "beta")),
            ("origin", "lib/python/site-packages/alpha.py"),
        ),
        hashlib.sha256(raw).hexdigest(),
    )
    assert i155.validate_command_spec(spec) is True
    with pytest.raises(FrozenInstanceError):
        evidence.ok = False


@pytest.mark.parametrize(
    "current,next_state",
    (
        (None, i155.QualificationState.CREATED),
        (i155.QualificationState.CREATED, i155.QualificationState.INSTALLED),
        (
            i155.QualificationState.INSTALLED,
            i155.QualificationState.STATIC_VERIFIED,
        ),
        (
            i155.QualificationState.STATIC_VERIFIED,
            i155.QualificationState.ORIGIN_VERIFIED,
        ),
        (
            i155.QualificationState.ORIGIN_VERIFIED,
            i155.QualificationState.CLI_VERIFIED,
        ),
        (
            i155.QualificationState.CLI_VERIFIED,
            i155.QualificationState.PHYSICAL_BLOCKED,
        ),
    ),
)
def test_linear_qualification_transition_success(
    current: i155.QualificationState | None,
    next_state: i155.QualificationState,
) -> None:
    assert i155.validate_transition(current, next_state) is True


@pytest.mark.parametrize(
    "operation",
    (
        lambda: i155._load_canonical_json("not bytes"),
        lambda: i155.FactSpec("\ud800", "string"),
        lambda: i155.FactSpec("bad\x00name", "string"),
        lambda: i155.FactSpec("bad\x1fname", "string"),
    ),
    ids=("nonstr", "surrogate", "nul", "control"),
)
def test_untrusted_scalar_shapes_are_contract_refusals(operation) -> None:
    with pytest.raises(i155.I155ContractError):
        operation()


_VALID_ENVIRONMENT = _valid_command_values()["environment"]
_VALID_EXECUTABLE = _valid_command_values()["executable"]
_VALID_ARGV = _valid_command_values()["argv"]


@pytest.mark.parametrize(
    "field,value",
    (
        ("target_root", "fresh/target"),
        ("target_root", "/fresh//target"),
        ("target_root", "/fresh/../target"),
        ("executable", "bin/python"),
        ("executable", "/fresh/i155-target//bin/python"),
        ("executable", "/fresh/i155-target/../bin/python"),
        ("executable", "/outside/bin/python"),
        ("executable", "/fresh/i155-target"),
        ("cwd", "fresh/i155-target"),
        ("cwd", "/fresh//i155-target"),
        ("cwd", "/fresh/i155-target/../escape"),
        ("cwd", "/outside"),
        ("argv", _VALID_ARGV[:-1]),
        ("argv", (_VALID_EXECUTABLE, "-s", "-I", "-c", "origin_probe()")),
        ("argv", (*_VALID_ARGV, "extra")),
        ("argv", (_VALID_EXECUTABLE, "-X", "-s", "-c", "origin_probe()")),
        ("argv", (_VALID_EXECUTABLE, "-I", "-s", "-m", "origin_probe()")),
        ("argv", (_VALID_EXECUTABLE, "-I", "-s", "-c", "changed()")),
        ("probe_sha256", "b" * 64),
        ("environment", tuple(reversed(_VALID_ENVIRONMENT))),
        ("environment", (*_VALID_ENVIRONMENT, _VALID_ENVIRONMENT[0])),
        ("environment", (*_VALID_ENVIRONMENT, ("PYTHONPATH", "/outside"))),
        ("environment", (*_VALID_ENVIRONMENT, ("PYTHONHOME", "/outside"))),
        ("environment", (*_VALID_ENVIRONMENT, ("UNKNOWN", "value"))),
        (
            "environment",
            tuple(
                (key, "/outside" if key == "HOME" else value)
                for key, value in _VALID_ENVIRONMENT
            ),
        ),
        (
            "environment",
            tuple(
                (key, "/usr/bin" if key == "PATH" else value)
                for key, value in _VALID_ENVIRONMENT
            ),
        ),
        (
            "environment",
            tuple(
                (key, "0" if key == "PYTHONDONTWRITEBYTECODE" else value)
                for key, value in _VALID_ENVIRONMENT
            ),
        ),
        (
            "environment",
            tuple(
                (key, "random" if key == "PYTHONHASHSEED" else value)
                for key, value in _VALID_ENVIRONMENT
            ),
        ),
        (
            "environment",
            tuple(
                (key, "0" if key == "PYTHONNOUSERSITE" else value)
                for key, value in _VALID_ENVIRONMENT
            ),
        ),
        ("timeout_seconds", 0),
        ("timeout_seconds", 301),
        ("timeout_seconds", True),
        ("timeout_seconds", "30"),
    ),
)
def test_command_path_environment_and_timeout_refuse(
    field: str,
    value: object,
) -> None:
    values = _valid_command_values()
    values[field] = value
    with pytest.raises(i155.I155ContractError):
        i155.ChildCommandSpec(**values)


_STATES = tuple(i155.QualificationState)
_INVALID_TRANSITIONS = [
    (None, next_state)
    for next_state in _STATES
    if next_state is not i155.QualificationState.CREATED
]
for _current_index, _current_state in enumerate(_STATES):
    _allowed = (
        _STATES[_current_index + 1]
        if _current_index + 1 < len(_STATES)
        else None
    )
    _INVALID_TRANSITIONS.extend(
        (_current_state, next_state)
        for next_state in _STATES
        if next_state is not _allowed
    )


@pytest.mark.parametrize("current,next_state", _INVALID_TRANSITIONS)
def test_non_linear_transition_refuses(
    current: i155.QualificationState | None,
    next_state: i155.QualificationState,
) -> None:
    with pytest.raises(i155.I155ContractError):
        i155.validate_transition(current, next_state)


@pytest.mark.parametrize(
    "current,next_state",
    (
        ("CREATED", i155.QualificationState.INSTALLED),
        (True, i155.QualificationState.INSTALLED),
        (object(), i155.QualificationState.INSTALLED),
        (i155.QualificationState.CREATED, "INSTALLED"),
        (i155.QualificationState.CREATED, None),
        (i155.QualificationState.CREATED, False),
        (i155.QualificationState.CREATED, object()),
    ),
)
def test_transition_wrong_types_are_contract_refusals(
    current: object,
    next_state: object,
) -> None:
    with pytest.raises(i155.I155ContractError):
        i155.validate_transition(current, next_state)


@pytest.mark.parametrize(
    "state,expected",
    (
        (
            i155.QualificationState.CREATED,
            i155.HonestFlags(True, False, False, False, False, False, False, False),
        ),
        (
            i155.QualificationState.INSTALLED,
            i155.HonestFlags(True, True, False, False, False, False, False, False),
        ),
        (
            i155.QualificationState.STATIC_VERIFIED,
            i155.HonestFlags(True, True, True, False, False, False, False, False),
        ),
        (
            i155.QualificationState.ORIGIN_VERIFIED,
            i155.HonestFlags(True, True, True, True, True, False, False, False),
        ),
        (
            i155.QualificationState.CLI_VERIFIED,
            i155.HonestFlags(True, True, True, True, True, True, False, False),
        ),
        (
            i155.QualificationState.PHYSICAL_BLOCKED,
            i155.HonestFlags(True, True, True, True, True, True, False, False),
        ),
    ),
)
def test_honest_flags_exact_state_truth_table(
    state: i155.QualificationState,
    expected: i155.HonestFlags,
) -> None:
    assert i155.honest_flags_for_state(state) == expected
    assert i155.validate_honest_flags(state, expected) is True


@pytest.mark.parametrize("state", _STATES)
@pytest.mark.parametrize("field", i155.HonestFlags.__slots__)
def test_honest_flags_refuse_each_flipped_field(
    state: i155.QualificationState,
    field: str,
) -> None:
    honest = i155.honest_flags_for_state(state)
    dishonest = replace(honest, **{field: not getattr(honest, field)})
    with pytest.raises(i155.I155ContractError):
        i155.validate_honest_flags(state, dishonest)


@pytest.mark.parametrize(
    "state,flags",
    (
        ("CREATED", i155.honest_flags_for_state(i155.QualificationState.CREATED)),
        (None, i155.honest_flags_for_state(i155.QualificationState.CREATED)),
        (i155.QualificationState.CREATED, None),
        (i155.QualificationState.CREATED, object()),
    ),
)
def test_honest_flags_wrong_types_are_contract_refusals(
    state: object,
    flags: object,
) -> None:
    with pytest.raises(i155.I155ContractError):
        i155.validate_honest_flags(state, flags)


def _canonical_child(payload: dict[str, object]) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii") + b"\n"


def _binding_case() -> tuple[
    i155.ChildCommandSpec,
    dict[str, object],
    bytes,
    i155.ChildEvidence,
]:
    spec = i155.ChildCommandSpec(
        **_valid_command_values((i155.FactSpec("label", "string"),))
    )
    flags = i155.honest_flags_for_state(spec.success_state)
    payload = {
        "schema": 1,
        "contract_id": i155.CONTRACT_ID,
        "command_id": spec.command_id,
        "phase": spec.phase,
        "state": spec.success_state.value,
        "ok": True,
        "flags": {
            name: getattr(flags, name) for name in i155.HonestFlags.__slots__
        },
        "facts": {"label": "bound"},
    }
    raw = _canonical_child(payload)
    evidence = i155.validate_child_json(raw, spec)
    return spec, payload, raw, evidence


@pytest.mark.parametrize(
    "mutation",
    (
        "missing",
        "extra",
        "schema_bool",
        "schema_drift",
        "contract",
        "command",
        "phase",
        "state",
        "ok_false",
        "ok_int",
        "flags_container",
        "facts_container",
    ),
)
def test_child_top_binding_refuses(mutation: str) -> None:
    spec, original, _raw, _evidence = _binding_case()
    payload = dict(original)
    if mutation == "missing":
        payload.pop("schema")
    elif mutation == "extra":
        payload["extra"] = True
    elif mutation == "schema_bool":
        payload["schema"] = True
    elif mutation == "schema_drift":
        payload["schema"] = 2
    elif mutation == "contract":
        payload["contract_id"] = "wrong.contract"
    elif mutation == "command":
        payload["command_id"] = "origin.other"
    elif mutation == "phase":
        payload["phase"] = "metadata"
    elif mutation == "state":
        payload["state"] = "CLI_VERIFIED"
    elif mutation == "ok_false":
        payload["ok"] = False
    elif mutation == "ok_int":
        payload["ok"] = 1
    elif mutation == "flags_container":
        payload["flags"] = []
    else:
        payload["facts"] = []
    with pytest.raises(i155.I155ContractError):
        i155.validate_child_json(_canonical_child(payload), spec)


@pytest.mark.parametrize(
    "mutation",
    ("missing", "extra", "nonbool", "truth"),
)
def test_child_flags_binding_refuses(mutation: str) -> None:
    spec, original, _raw, _evidence = _binding_case()
    payload = dict(original)
    flags = dict(payload["flags"])
    if mutation == "missing":
        flags.pop("created")
    elif mutation == "extra":
        flags["extra"] = False
    elif mutation == "nonbool":
        flags["created"] = 1
    else:
        flags["cli_verified"] = True
    payload["flags"] = flags
    with pytest.raises(i155.I155ContractError):
        i155.validate_child_json(_canonical_child(payload), spec)


def test_child_stdout_bound_refuses_before_parse() -> None:
    spec, _payload, raw, _evidence = _binding_case()
    bounded = replace(spec, max_stdout_bytes=len(raw) - 1)
    with pytest.raises(i155.I155ContractError, match="stdout bound"):
        i155.validate_child_json(raw, bounded)


@pytest.mark.parametrize(
    "field,value",
    (
        ("schema", 2),
        ("contract_id", "wrong.contract"),
        ("command_id", "origin.other"),
        ("phase", "metadata"),
        ("state", i155.QualificationState.CLI_VERIFIED),
        ("ok", False),
        (
            "flags",
            i155.HonestFlags(True, True, True, True, True, True, False, False),
        ),
        ("facts", (("label", "changed"),)),
        ("raw_sha256", "0" * 64),
    ),
)
def test_child_evidence_each_field_drift_refuses(
    field: str,
    value: object,
) -> None:
    spec, _payload, raw, evidence = _binding_case()
    assert evidence.raw_sha256 == hashlib.sha256(raw).hexdigest()
    drifted = replace(evidence, **{field: value})
    with pytest.raises(i155.I155ContractError):
        i155.validate_child_evidence(drifted, raw, spec)


def test_child_evidence_type_raw_and_spec_drift_refuse() -> None:
    spec, payload, raw, evidence = _binding_case()
    with pytest.raises(i155.I155ContractError):
        i155.validate_child_evidence(object(), raw, spec)
    changed = dict(payload)
    changed["facts"] = {"label": "changed"}
    with pytest.raises(i155.I155ContractError):
        i155.validate_child_evidence(evidence, _canonical_child(changed), spec)
    other_spec = replace(spec, command_id="origin.other")
    with pytest.raises(i155.I155ContractError):
        i155.validate_child_evidence(evidence, raw, other_spec)


def _fact_child_raw(
    spec: i155.ChildCommandSpec,
    facts: dict[str, object],
) -> bytes:
    flags = i155.honest_flags_for_state(spec.success_state)
    return _canonical_child(
        {
            "schema": 1,
            "contract_id": i155.CONTRACT_ID,
            "command_id": spec.command_id,
            "phase": spec.phase,
            "state": spec.success_state.value,
            "ok": True,
            "flags": {
                name: getattr(flags, name)
                for name in i155.HonestFlags.__slots__
            },
            "facts": facts,
        }
    )


@pytest.mark.parametrize(
    "name,kind,max_items",
    (
        (1, "string", 0),
        ("\ud800", "string", 0),
        ("bad\x00name", "string", 0),
        ("bad\x1fname", "string", 0),
        ("value", 1, 0),
        ("value", "unknown", 0),
        ("value", "string_list", True),
        ("value", "string_list", 0),
        ("value", "string_list", i155.MAX_STRING_LIST_ITEMS + 1),
        ("value", "string", 1),
    ),
)
def test_fact_spec_invalid_shapes_refuse(
    name: object,
    kind: object,
    max_items: object,
) -> None:
    with pytest.raises(i155.I155ContractError):
        i155.FactSpec(name, kind, max_items)


@pytest.mark.parametrize("facts", ({}, {"label": "ok", "extra": True}))
def test_child_fact_keys_must_be_exact(facts: dict[str, object]) -> None:
    spec = i155.ChildCommandSpec(
        **_valid_command_values((i155.FactSpec("label", "string"),))
    )
    with pytest.raises(i155.I155ContractError, match="fact keys"):
        i155.validate_child_json(_fact_child_raw(spec, facts), spec)


@pytest.mark.parametrize(
    "kind,max_items,value,expected",
    (
        ("bool", 0, True, True),
        ("nonnegative_int", 0, 0, 0),
        ("sha256", 0, "a" * 64, "a" * 64),
        ("relative_posix", 0, "lib/module.py", "lib/module.py"),
        ("string", 0, "origin", "origin"),
        ("string_list", 3, ["alpha", "beta"], ("alpha", "beta")),
    ),
)
def test_each_fact_kind_valid_roundtrip(
    kind: str,
    max_items: int,
    value: object,
    expected: object,
) -> None:
    spec = i155.ChildCommandSpec(
        **_valid_command_values((i155.FactSpec("value", kind, max_items),))
    )
    evidence = i155.validate_child_json(
        _fact_child_raw(spec, {"value": value}),
        spec,
    )
    assert evidence.facts == (("value", expected),)


@pytest.mark.parametrize(
    "kind,max_items,value",
    (
        ("bool", 0, 1),
        ("bool", 0, "true"),
        ("nonnegative_int", 0, True),
        ("nonnegative_int", 0, -1),
        ("nonnegative_int", 0, "1"),
        ("nonnegative_int", 0, 1.0),
        ("sha256", 0, "A" * 64),
        ("sha256", 0, "a" * 63),
        ("sha256", 0, 1),
        ("relative_posix", 0, "/absolute"),
        ("relative_posix", 0, "."),
        ("relative_posix", 0, "../escape"),
        ("relative_posix", 0, "a/../escape"),
        ("relative_posix", 0, "a\\b"),
        ("relative_posix", 0, ""),
        ("relative_posix", 0, "a\x1fb"),
        ("relative_posix", 0, "\ud800"),
        ("relative_posix", 0, "a//b"),
        ("string", 0, 1),
        ("string", 0, "bad\x1fvalue"),
        ("string", 0, "\ud800"),
        ("string", 0, "x" * (i155.MAX_STRING_BYTES + 1)),
        ("string_list", 2, "alpha"),
        ("string_list", 2, ["a", "b", "c"]),
        ("string_list", 2, [1]),
        ("string_list", 2, ["bad\x1fvalue"]),
        ("string_list", 2, ["\ud800"]),
        ("string_list", 2, ["beta", "alpha"]),
        ("string_list", 2, ["alpha", "alpha"]),
    ),
)
def test_fact_value_invalid_shapes_refuse(
    kind: str,
    max_items: int,
    value: object,
) -> None:
    spec = i155.ChildCommandSpec(
        **_valid_command_values((i155.FactSpec("value", kind, max_items),))
    )
    with pytest.raises(i155.I155ContractError):
        i155.validate_child_json(_fact_child_raw(spec, {"value": value}), spec)


@pytest.mark.parametrize(
    "raw",
    (
        b"",
        b"x" * (i155.MAX_CHILD_JSON_BYTES + 1),
        b"\xef\xbb\xbf{}\n",
        b'{"value":"\x00"}\n',
        b"{}\r\n",
        b"{}",
        b"{}\n{}\n",
        b"{}\ntrailing",
        b'{"value":"\xff"}\n',
        b'{"value":}\n',
        b"{}{}\n",
        b" {}\n",
        b"{} \n",
        b'{\n  "value": 1\n}\n',
        b'{"value": 1}\n',
        b'{"b":1,"a":2}\n',
        b'{"value":"\xc3\xa9"}\n',
        b'{"value":Infinity}\n',
        b'{"value":-Infinity}\n',
        b'{"outer":{"value":1,"value":2}}\n',
        b"[" * 2000 + b"0" + b"]" * 2000 + b"\n",
    ),
)
def test_canonical_json_envelope_and_bytes_refuse(raw: bytes) -> None:
    with pytest.raises(i155.I155ContractError):
        i155._load_canonical_json(raw)


@pytest.mark.parametrize(
    "raw,expected",
    (
        (b'{"label":"\\u00e9"}\n', {"label": "é"}),
        (b"true\n", True),
        (b"[1,2]\n", [1, 2]),
    ),
)
def test_canonical_json_unicode_scalar_and_list_are_valid_loader_values(
    raw: bytes,
    expected: object,
) -> None:
    assert i155._load_canonical_json(raw) == expected


@pytest.mark.parametrize("raw", (b"true\n", b"[1,2]\n"))
def test_child_json_refuses_canonical_scalar_and_list_roots(raw: bytes) -> None:
    spec = i155.ChildCommandSpec(**_valid_command_values())
    with pytest.raises(i155.I155ContractError, match="top keys"):
        i155.validate_child_json(raw, spec)


@pytest.mark.parametrize(
    "field,value",
    (
        ("command_id", 1),
        ("command_id", ""),
        ("command_id", "Origin.imports"),
        ("command_id", "origin\x1fimports"),
        ("command_id", "\ud800"),
        ("command_id", "a" + "b" * 128),
        ("phase", 1),
        ("phase", "unknown"),
        ("phase", "origin\x1f"),
        ("phase", "\ud800"),
        ("success_state", "ORIGIN_VERIFIED"),
        ("success_state", i155.QualificationState.CLI_VERIFIED),
        ("max_stdout_bytes", 0),
        ("max_stdout_bytes", i155.MAX_CHILD_JSON_BYTES + 1),
        ("max_stdout_bytes", True),
        ("max_stdout_bytes", "4096"),
        ("require_empty_stderr", False),
        ("require_empty_stderr", 1),
        ("fact_specs", []),
        ("fact_specs", (object(),)),
        (
            "fact_specs",
            (i155.FactSpec("same", "bool"), i155.FactSpec("same", "bool")),
        ),
        (
            "fact_specs",
            (i155.FactSpec("beta", "bool"), i155.FactSpec("alpha", "bool")),
        ),
        ("environment", (["HOME", "/fresh/i155-target/home"],)),
        ("environment", (("HOME",),)),
        ("environment", ((1, "/fresh/i155-target/home"),)),
        ("environment", (("HOME", 1),)),
        ("environment", (("HOME\x1f", "/fresh/i155-target/home"),)),
        ("environment", (("\ud800", "/fresh/i155-target/home"),)),
        ("environment", (("HOME", "bad\x1fvalue"),)),
        ("environment", (("HOME", "\ud800"),)),
        (
            "argv",
            (_VALID_EXECUTABLE, "-I", "-s", "-c", 1),
        ),
        (
            "argv",
            (_VALID_EXECUTABLE, "-I", "-s", "-c", "bad\x1fsource"),
        ),
        (
            "argv",
            (_VALID_EXECUTABLE, "-I", "-s", "-c", "\ud800"),
        ),
    ),
)
def test_remaining_command_spec_field_shapes_refuse(
    field: str,
    value: object,
) -> None:
    values = _valid_command_values()
    values[field] = value
    with pytest.raises(i155.I155ContractError):
        i155.ChildCommandSpec(**values)


_PHASE_SUCCESS = {
    "origin": i155.QualificationState.ORIGIN_VERIFIED,
    "metadata": i155.QualificationState.ORIGIN_VERIFIED,
    "cli": i155.QualificationState.CLI_VERIFIED,
}


@pytest.mark.parametrize(
    "phase,state",
    tuple(
        (phase, state)
        for phase, expected in _PHASE_SUCCESS.items()
        for state in i155.QualificationState
        if state is not expected
    ),
)
def test_command_phase_success_state_mismatch_refuses(
    phase: str,
    state: i155.QualificationState,
) -> None:
    values = _valid_command_values()
    values["phase"] = phase
    values["success_state"] = state
    with pytest.raises(i155.I155ContractError):
        i155.ChildCommandSpec(**values)


@pytest.mark.parametrize(
    "phase,state",
    (
        ("origin", i155.QualificationState.ORIGIN_VERIFIED),
        ("metadata", i155.QualificationState.ORIGIN_VERIFIED),
        ("cli", i155.QualificationState.CLI_VERIFIED),
    ),
)
def test_command_phase_success_state_bindings_are_valid(
    phase: str,
    state: i155.QualificationState,
) -> None:
    values = _valid_command_values()
    values["phase"] = phase
    values["success_state"] = state
    spec = i155.ChildCommandSpec(**values)
    assert i155.validate_command_spec(spec) is True


_FRESH_FLAG_FIELDS = (
    "system_site_packages",
    "clear",
    "symlinks",
    "upgrade",
    "with_pip",
    "upgrade_deps",
)
_FRESH_SEMANTIC_DRIFTS = (
    ("contract_id", "wrong.contract"),
    ("b0_production_sha256", "1" * 64),
    ("b0_test_sha256", "2" * 64),
    ("approved_root", "/home/kevin/.helion-other"),
    ("i154_production_sha256", "3" * 64),
    ("i154_test_sha256", "4" * 64),
    ("i153_receipt_raw_sha256", "5" * 64),
    ("target_root", "/home/kevin/.helion/i155-other-target"),
    ("python_path", "/home/kevin/.helion/i155-final/other-python"),
    ("cfg_path", "/home/kevin/.helion/i155-final/other.cfg"),
    ("requires_absent", False),
    ("requires_absent", 1),
    *((field, value) for field in _FRESH_FLAG_FIELDS for value in (True, 1)),
    ("prompt", "i155"),
    ("prompt", True),
)
_BASE_SEMANTIC_DRIFTS = (
    ("invoke_path", "/other/python"),
    ("resolved_path", "/other/python3.11"),
    ("sha256", "a" * 64),
    ("implementation", "PyPy"),
    ("version", "3.11.14"),
    ("system", "darwin"),
    ("machine", "aarch64"),
    ("platform_tag", "manylinux-x86_64"),
)


@pytest.mark.parametrize("field,value", _FRESH_SEMANTIC_DRIFTS)
def test_fresh_venv_each_plan_semantic_drift_refuses_reseal(
    field: str,
    value: object,
) -> None:
    plan = i155.build_fresh_venv_plan("/home/kevin/.helion/i155-final")
    drifted = replace(plan, **{field: value})
    if field == "target_root":
        with pytest.raises(i155.I155ContractError, match="projection path"):
            i155._fresh_venv_plan_sha256(drifted)
        with pytest.raises(i155.I155ContractError):
            i155.validate_fresh_venv_plan(drifted)
        return
    drift_hash = i155._fresh_venv_plan_sha256(drifted)
    assert drift_hash != plan.plan_sha256
    with pytest.raises(i155.I155ContractError, match="plan hash"):
        i155.validate_fresh_venv_plan(drifted)
    resealed = replace(drifted, plan_sha256=drift_hash)
    with pytest.raises(i155.I155ContractError):
        i155.validate_fresh_venv_plan(resealed)


@pytest.mark.parametrize("field,value", _BASE_SEMANTIC_DRIFTS)
def test_fresh_venv_each_base_fact_drift_refuses_reseal(
    field: str,
    value: str,
) -> None:
    plan = i155.build_fresh_venv_plan("/home/kevin/.helion/i155-final")
    base = replace(plan.base_interpreter, **{field: value})
    drifted = replace(plan, base_interpreter=base)
    drift_hash = i155._fresh_venv_plan_sha256(drifted)
    assert drift_hash != plan.plan_sha256
    with pytest.raises(i155.I155ContractError, match="plan hash"):
        i155.validate_fresh_venv_plan(drifted)
    resealed = replace(drifted, plan_sha256=drift_hash)
    with pytest.raises(i155.I155ContractError):
        i155.validate_fresh_venv_plan(resealed)


@pytest.mark.parametrize(
    "target",
    (
        1,
        "relative/target",
        "/home/kevin/.helion",
        "/home/kevin/.helion-sibling/target",
        "/home/kevin/.helion//double",
        "/home/kevin/.helion/a/../escape",
        "/home/kevin/.helion/bad\x1ftarget",
        "/home/kevin/.helion/\ud800",
    ),
)
def test_fresh_venv_invalid_target_validator_and_builder_refuse(
    target: object,
) -> None:
    plan = i155.build_fresh_venv_plan("/home/kevin/.helion/i155-final")
    with pytest.raises(i155.I155ContractError):
        i155.validate_fresh_venv_plan(replace(plan, target_root=target))
    with pytest.raises(i155.I155ContractError):
        i155.build_fresh_venv_plan(target)


@pytest.mark.parametrize("value", (1, "bad", "A" * 64, "0" * 64))
def test_fresh_venv_plan_hash_type_syntax_and_mismatch_refuse(
    value: object,
) -> None:
    plan = i155.build_fresh_venv_plan("/home/kevin/.helion/i155-final")
    with pytest.raises(i155.I155ContractError):
        i155.validate_fresh_venv_plan(replace(plan, plan_sha256=value))


def test_fresh_venv_wrong_plan_and_base_types_refuse() -> None:
    with pytest.raises(i155.I155ContractError):
        i155.validate_fresh_venv_plan(object())
    plan = i155.build_fresh_venv_plan("/home/kevin/.helion/i155-final")
    with pytest.raises(i155.I155ContractError):
        i155.validate_fresh_venv_plan(replace(plan, base_interpreter=object()))


def test_fresh_venv_nested_target_projection_roundtrip() -> None:
    plan = i155.build_fresh_venv_plan(
        "/home/kevin/.helion/team/i155/nested"
    )
    projection = i155.fresh_venv_plan_projection(plan)
    assert projection["target_relative"] == "team/i155/nested"
    assert projection["python_relative"] == "bin/python"
    assert projection["cfg_relative"] == "pyvenv.cfg"
    assert i155.validate_fresh_venv_plan(plan) is True


def test_b2_attempt_plan_roundtrip_is_pure_sealed_and_immutable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("B2 pure attempt plan attempted an effect")

    with monkeypatch.context() as patcher:
        patcher.setattr(builtins, "open", forbidden)
        for name in ("stat", "lstat", "open", "mkdir"):
            patcher.setattr(os, name, forbidden)
        patcher.setattr(subprocess, "run", forbidden)
        patcher.setattr(subprocess, "Popen", forbidden)
        patcher.setattr(venv, "EnvBuilder", forbidden)
        plan = i155.build_attempt_plan()
        assert i155.validate_attempt_plan(plan) is True
    assert calls == []
    assert plan.b1_production_sha256 == (
        "0592a459399c5bcf379a2c9234eba7154c4b44f3ca0a3bcbf59bb089c790b77b"
    )
    assert plan.b1_test_sha256 == (
        "1858eed885813f126b34abff4da600d929d4b0b579d96a0d22cbd46982f73c24"
    )
    assert plan.target_root == i155.B2_TARGET_ROOT
    assert plan.evidence_root == i155.B2_EVIDENCE_ROOT
    assert plan.receipt_path == i155.B2_RECEIPT_PATH
    assert plan.snapshot_path == i155.B2_SNAPSHOT_PATH
    assert plan.fresh_plan_sha256 == plan.fresh_plan.plan_sha256
    assert plan.plan_sha256 == i155._attempt_sha256(plan)
    assert plan.attempt_id == 1
    assert plan.owner_uid == 1000
    assert plan.target_mode == 0o700
    assert plan.evidence_dir_mode == 0o700
    assert plan.receipt_mode == 0o600
    assert plan.snapshot_mode == 0o600
    assert all(
        (
            plan.target_requires_absent,
            plan.evidence_requires_absent,
            plan.no_retry,
            plan.cleanup_exact_target,
        )
    )
    with pytest.raises(FrozenInstanceError):
        plan.attempt_id = 2


def test_b2_venv_authority_manifest_and_attempt_binding_are_pure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("authority manifest attempted an effect")

    with monkeypatch.context() as patcher:
        patcher.setattr(builtins, "open", forbidden)
        for name in ("stat", "lstat", "open", "mkdir"):
            patcher.setattr(os, name, forbidden)
        patcher.setattr(subprocess, "run", forbidden)
        patcher.setattr(subprocess, "Popen", forbidden)
        patcher.setattr(venv, "EnvBuilder", forbidden)
        manifest = i155.build_venv_authority_manifest()
        plan = i155.build_attempt_plan()
        assert i155.validate_venv_authority_manifest(manifest)
        assert i155.validate_attempt_plan(plan)
    assert calls == []
    assert manifest.root == i155.VENV_AUTHORITY_ROOT
    assert manifest.directory_uid == i155.VENV_AUTHORITY_DIRECTORY_UID
    assert manifest.directory_mode == i155.VENV_AUTHORITY_DIRECTORY_MODE
    assert manifest.files == i155.VENV_AUTHORITY_FILES
    assert tuple(item.relative_path for item in manifest.files) == (
        "__init__.py",
        "scripts/common/Activate.ps1",
        "scripts/common/activate",
        "scripts/posix/activate.csh",
        "scripts/posix/activate.fish",
    )
    assert all(not item.relative_path.startswith("/") for item in manifest.files)
    assert manifest.base_interpreter == i155.VENV_AUTHORITY_BASE_INTERPRETER
    assert manifest.base_interpreter_size == i155.BASE_INTERPRETER_SIZE
    assert manifest.b1_production_sha256 == i155.B1_PARENT_PRODUCTION_SHA256
    assert manifest.b1_test_sha256 == i155.B1_PARENT_TEST_SHA256
    assert manifest.i154_production_sha256 == i155.I154_PRODUCTION_SHA256
    assert manifest.i154_test_sha256 == i155.I154_TEST_SHA256
    assert manifest.i153_receipt_raw_sha256 == i155.I153_RECEIPT_RAW_SHA256
    assert manifest.manifest_sha256 == i155._venv_authority_sha256(manifest)
    assert plan.venv_authority_manifest_sha256 == manifest.manifest_sha256
    assert plan.plan_sha256 == i155._attempt_sha256(plan)
    with pytest.raises(FrozenInstanceError):
        manifest.root = "/other"


@pytest.mark.parametrize("case", ("file-sha", "pin", "base", "root"))
def test_b2_venv_authority_stale_and_resealed_semantic_drift_refuses(
    case: str,
) -> None:
    manifest = i155.build_venv_authority_manifest()
    if case == "file-sha":
        first = replace(manifest.files[0], sha256="0" * 64)
        drifted = replace(manifest, files=(first, *manifest.files[1:]))
    elif case == "pin":
        drifted = replace(manifest, i154_test_sha256="0" * 64)
    elif case == "base":
        drifted = replace(
            manifest,
            base_interpreter=replace(
                manifest.base_interpreter,
                version="3.11.14",
            ),
        )
    else:
        drifted = replace(manifest, root=f"{manifest.root}.other")
    with pytest.raises(i155.I155ContractError):
        i155.validate_venv_authority_manifest(drifted)
    resealed = replace(
        drifted,
        manifest_sha256=i155._venv_authority_sha256(drifted),
    )
    with pytest.raises(i155.I155ContractError):
        i155.validate_venv_authority_manifest(resealed)
    plan = i155.build_attempt_plan()
    plan_drift = replace(plan, venv_authority_manifest_sha256="0" * 64)
    with pytest.raises(i155.I155ContractError):
        i155.validate_attempt_plan(plan_drift)
    plan_resealed = replace(
        plan_drift,
        plan_sha256=i155._attempt_sha256(plan_drift),
    )
    with pytest.raises(i155.I155ContractError):
        i155.validate_attempt_plan(plan_resealed)


def _synthetic_venv_authority_tree(tmp_path):
    root = tmp_path / "venv-authority"
    payloads = {
        "__init__.py": b"sealed venv source\n",
        "scripts/common/Activate.ps1": b"sealed powershell template\n",
        "scripts/common/activate": b"sealed shell template\n",
        "scripts/posix/activate.csh": b"sealed csh template\n",
        "scripts/posix/activate.fish": b"sealed fish template\n",
    }
    authority_files = []
    for relative_path, payload in payloads.items():
        destination = root.joinpath(*relative_path.split("/"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        destination.chmod(0o664)
        value = destination.stat()
        authority_files.append(
            i155.AuthorityFile(
                relative_path,
                hashlib.sha256(payload).hexdigest(),
                len(payload),
                0o664,
                value.st_uid,
                value.st_nlink,
            )
        )
    directories = (
        root,
        root / "scripts",
        root / "scripts/common",
        root / "scripts/posix",
    )
    for directory in directories:
        directory.chmod(i155.VENV_AUTHORITY_DIRECTORY_MODE)
    return root, payloads, tuple(authority_files)


def test_b2_venv_authority_fd_verifier_binds_synthetic_tree(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root, payloads, authority_files = _synthetic_venv_authority_tree(
        tmp_path
    )
    real_open = os.open
    real_stat = os.stat
    real_dup = os.dup
    opened = []
    coordinates = []
    effects = []
    caller_fd = real_open(
        root,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        coordinates.append(("open", path, dir_fd))
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        opened.append(fd)
        return fd

    def tracked_stat(path, *, dir_fd=None, follow_symlinks=True):
        coordinates.append(("stat", path, dir_fd, follow_symlinks))
        return real_stat(
            path,
            dir_fd=dir_fd,
            follow_symlinks=follow_symlinks,
        )

    def tracked_dup(fd):
        duplicate = real_dup(fd)
        opened.append(duplicate)
        return duplicate

    def forbidden(*args, **kwargs):
        effects.append((args, kwargs))
        raise AssertionError("authority fd verifier attempted an effect")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155, "VENV_AUTHORITY_ROOT", root.as_posix())
            patcher.setattr(i155, "VENV_AUTHORITY_FILES", authority_files)
            manifest = i155.build_venv_authority_manifest()
            patcher.setattr(os, "open", tracked_open)
            patcher.setattr(os, "stat", tracked_stat)
            patcher.setattr(os, "dup", tracked_dup)
            patcher.setattr(builtins, "open", forbidden)
            patcher.setattr(subprocess, "run", forbidden)
            patcher.setattr(subprocess, "Popen", forbidden)
            patcher.setattr(venv, "EnvBuilder", forbidden)
            capture = i155.capture_venv_authority_fd(manifest, caller_fd)
            evidence = capture.evidence
            assert i155.validate_venv_authority_capture(capture, manifest)
            assert i155.validate_venv_authority_runtime_evidence(
                evidence,
                manifest,
            )
        assert os.fstat(caller_fd).st_ino == root.stat().st_ino
        assert effects == []
        assert tuple(item.relative_path for item in evidence.files) == tuple(
            payloads
        )
        assert tuple(item.sha256 for item in evidence.files) == tuple(
            item.sha256 for item in authority_files
        )
        assert tuple(item.relative_path for item in capture.contents) == tuple(
            payloads
        )
        assert tuple(item.raw for item in capture.contents) == tuple(
            payloads.values()
        )
        assert len({(item.device, item.inode) for item in evidence.files}) == 5
        assert evidence.manifest_sha256 == manifest.manifest_sha256
        assert evidence.evidence_sha256 == (
            i155._venv_authority_runtime_sha256(evidence)
        )
        raw = json.dumps(
            i155._venv_authority_runtime_projection(evidence),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        assert tmp_path.as_posix() not in raw
        assert '"fd":' not in raw
        assert all(
            isinstance(path, str) and not path.startswith("/") and dir_fd >= 0
            for operation, path, dir_fd, *rest in coordinates
            if operation in ("open", "stat")
        )
        for fd in opened:
            with pytest.raises(OSError) as closed:
                os.fstat(fd)
            assert closed.value.errno == errno.EBADF
    finally:
        os.close(caller_fd)


def test_b2_venv_authority_fd_refuses_extra_template_before_leaf_io(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root, _, authority_files = _synthetic_venv_authority_tree(tmp_path)
    extra = root / "scripts/common/evil-template"
    extra.write_bytes(b"must remain untouched\n")
    extra.chmod(0o644)
    extra_before = extra.stat()
    real_open = os.open
    real_read = os.read
    real_dup = os.dup
    internal_fds = []
    leaf_opens = []
    reads = []
    caller_fd = real_open(
        root,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        internal_fds.append(fd)
        if not flags & os.O_DIRECTORY:
            leaf_opens.append((path, dir_fd))
        return fd

    def tracked_read(fd, size):
        reads.append((fd, size))
        return real_read(fd, size)

    def tracked_dup(fd):
        duplicate = real_dup(fd)
        internal_fds.append(duplicate)
        return duplicate

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155, "VENV_AUTHORITY_ROOT", root.as_posix())
            patcher.setattr(i155, "VENV_AUTHORITY_FILES", authority_files)
            manifest = i155.build_venv_authority_manifest()
            patcher.setattr(os, "open", tracked_open)
            patcher.setattr(os, "read", tracked_read)
            patcher.setattr(os, "dup", tracked_dup)
            with pytest.raises(
                i155.I155ContractError,
                match="template exact set",
            ):
                i155.verify_venv_authority_fd(manifest, caller_fd)
        assert leaf_opens == []
        assert reads == []
        assert extra.read_bytes() == b"must remain untouched\n"
        extra_after = extra.stat()
        assert (
            extra_after.st_dev,
            extra_after.st_ino,
            stat.S_IMODE(extra_after.st_mode),
            extra_after.st_nlink,
        ) == (
            extra_before.st_dev,
            extra_before.st_ino,
            stat.S_IMODE(extra_before.st_mode),
            extra_before.st_nlink,
        )
        assert os.fstat(caller_fd).st_ino == root.stat().st_ino
        for fd in internal_fds:
            with pytest.raises(OSError) as closed:
                os.fstat(fd)
            assert closed.value.errno == errno.EBADF
    finally:
        os.close(caller_fd)


def test_b2_venv_authority_fd_refuses_same_size_content_drift(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root, payloads, authority_files = _synthetic_venv_authority_tree(
        tmp_path
    )
    victim = root / "scripts/common/activate"
    original = payloads["scripts/common/activate"]
    drifted = b"x" * len(original)
    caller_fd = os.open(
        root,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155, "VENV_AUTHORITY_ROOT", root.as_posix())
            patcher.setattr(i155, "VENV_AUTHORITY_FILES", authority_files)
            manifest = i155.build_venv_authority_manifest()
            victim.write_bytes(drifted)
            with pytest.raises(
                i155.I155ContractError,
                match="leaf stability",
            ):
                i155.verify_venv_authority_fd(manifest, caller_fd)
        assert victim.read_bytes() == drifted
        assert stat.S_IMODE(victim.stat().st_mode) == 0o664
        assert os.fstat(caller_fd).st_ino == root.stat().st_ino
    finally:
        os.close(caller_fd)


def test_b2_venv_authority_fd_refuses_leaf_symlink_without_following(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root, _, authority_files = _synthetic_venv_authority_tree(tmp_path)
    victim = root / "__init__.py"
    backup = root / "__init__.py.backup"
    outside = tmp_path / "outside-authority"
    outside.write_bytes(b"outside must not be read\n")
    outside.chmod(0o640)
    outside_before = outside.stat()
    caller_fd = os.open(
        root,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    reads = []
    real_read = os.read

    def tracked_read(fd, size):
        reads.append((fd, size))
        return real_read(fd, size)

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155, "VENV_AUTHORITY_ROOT", root.as_posix())
            patcher.setattr(i155, "VENV_AUTHORITY_FILES", authority_files)
            manifest = i155.build_venv_authority_manifest()
            victim.rename(backup)
            victim.symlink_to(outside)
            patcher.setattr(os, "read", tracked_read)
            with pytest.raises(
                i155.I155ContractError,
                match="leaf preflight",
            ):
                i155.verify_venv_authority_fd(manifest, caller_fd)
        assert reads == []
        assert victim.is_symlink()
        assert os.readlink(victim) == outside.as_posix()
        assert outside.read_bytes() == b"outside must not be read\n"
        outside_after = outside.stat()
        assert (
            outside_after.st_dev,
            outside_after.st_ino,
            stat.S_IMODE(outside_after.st_mode),
            outside_after.st_nlink,
        ) == (
            outside_before.st_dev,
            outside_before.st_ino,
            stat.S_IMODE(outside_before.st_mode),
            outside_before.st_nlink,
        )
        assert os.fstat(caller_fd).st_ino == root.stat().st_ino
    finally:
        if victim.is_symlink():
            victim.unlink()
        if backup.exists():
            backup.rename(victim)
        os.close(caller_fd)


def test_b2_venv_authority_leaf_close_after_effect_is_reported(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root, _, authority_files = _synthetic_venv_authority_tree(tmp_path)
    real_open = os.open
    real_close = os.close
    real_dup = os.dup
    caller_fd = real_open(
        root,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    opened = []
    leaf_fd = []
    injected = []

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        opened.append(fd)
        if path == "__init__.py":
            leaf_fd.append(fd)
        return fd

    def tracked_dup(fd):
        duplicate = real_dup(fd)
        opened.append(duplicate)
        return duplicate

    def close_after_effect(fd):
        if leaf_fd and fd == leaf_fd[0] and not injected:
            real_close(fd)
            injected.append(fd)
            raise RuntimeError("attacker close detail")
        return real_close(fd)

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155, "VENV_AUTHORITY_ROOT", root.as_posix())
            patcher.setattr(i155, "VENV_AUTHORITY_FILES", authority_files)
            manifest = i155.build_venv_authority_manifest()
            patcher.setattr(os, "open", tracked_open)
            patcher.setattr(os, "dup", tracked_dup)
            patcher.setattr(os, "close", close_after_effect)
            with pytest.raises(
                i155.I155ContractError,
                match="venv authority close failure; count=1/authority-leaf",
            ) as refused:
                i155.verify_venv_authority_fd(manifest, caller_fd)
        assert injected == leaf_fd
        assert "attacker close detail" not in str(refused.value)
        assert isinstance(refused.value.__cause__, i155.I155ContractError)
        assert os.fstat(caller_fd).st_ino == root.stat().st_ino
        for fd in opened:
            with pytest.raises(OSError) as closed:
                os.fstat(fd)
            assert closed.value.errno == errno.EBADF
    finally:
        real_close(caller_fd)


def test_b2_expected_fresh_venv_tree_is_pure_exact_and_sealed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root, _, authority_files = _synthetic_venv_authority_tree(tmp_path)
    caller_fd = os.open(
        root,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    effects = []

    def forbidden(*args, **kwargs):
        effects.append((args, kwargs))
        raise AssertionError("expected fresh tree attempted an effect")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155, "VENV_AUTHORITY_ROOT", root.as_posix())
            patcher.setattr(i155, "VENV_AUTHORITY_FILES", authority_files)
            manifest = i155.build_venv_authority_manifest()
            capture = i155.capture_venv_authority_fd(manifest, caller_fd)
            patcher.setattr(builtins, "open", forbidden)
            for name in ("stat", "lstat", "open", "mkdir"):
                patcher.setattr(os, name, forbidden)
            patcher.setattr(subprocess, "run", forbidden)
            patcher.setattr(subprocess, "Popen", forbidden)
            patcher.setattr(venv, "EnvBuilder", forbidden)
            plan = i155.build_attempt_plan()
            tree = i155.build_expected_fresh_venv_tree(plan, capture)
            assert i155.validate_expected_fresh_venv_tree(
                tree,
                plan,
                capture,
            )
        assert effects == []
        assert tree.attempt_plan_sha256 == plan.plan_sha256
        assert tree.authority_evidence_sha256 == (
            capture.evidence.evidence_sha256
        )
        assert tuple(item.path for item in tree.entries) == (
            "bin",
            "bin/Activate.ps1",
            "bin/activate",
            "bin/activate.csh",
            "bin/activate.fish",
            "bin/python",
            "bin/python3",
            "bin/python3.11",
            "include",
            "include/python3.11",
            "lib",
            "lib/python3.11",
            "lib/python3.11/site-packages",
            "lib64",
            "pyvenv.cfg",
        )
        by_path = {item.path: item for item in tree.entries}
        assert by_path["lib64"].target == "lib"
        assert by_path["lib64"].mode == 0o777
        assert all(
            by_path[f"bin/{name}"].sha256 == i155.BASE_INTERPRETER.sha256
            and by_path[f"bin/{name}"].size == i155.BASE_INTERPRETER_SIZE
            for name in ("python", "python3", "python3.11")
        )
        cfg_raw = i155._expected_pyvenv_cfg_bytes(plan)
        assert by_path["pyvenv.cfg"].sha256 == hashlib.sha256(
            cfg_raw
        ).hexdigest()
        assert by_path["pyvenv.cfg"].size == len(cfg_raw)
        assert tree.tree_sha256 == i155._expected_fresh_venv_tree_sha256(
            tree
        )
        snapshot = i155.build_directory_snapshot(
            tuple(
                i155.SnapshotEntry(
                    item.path,
                    item.kind,
                    item.uid,
                    item.mode,
                    item.nlink,
                    4096 if item.size is None else item.size,
                    item.sha256,
                    item.target,
                )
                for item in tree.entries
            )
        )
        with monkeypatch.context() as patcher:
            patcher.setattr(i155, "VENV_AUTHORITY_ROOT", root.as_posix())
            patcher.setattr(i155, "VENV_AUTHORITY_FILES", authority_files)
            assert i155.validate_fresh_venv_snapshot(
                snapshot,
                tree,
                plan,
                capture,
            )
            drifted = replace(tree.entries[-1], sha256="0" * 64)
            attack = replace(tree, entries=(*tree.entries[:-1], drifted))
            attack = replace(
                attack,
                tree_sha256=i155._expected_fresh_venv_tree_sha256(attack),
            )
            with pytest.raises(i155.I155ContractError):
                i155.validate_expected_fresh_venv_tree(
                    attack,
                    plan,
                    capture,
                )
    finally:
        os.close(caller_fd)


def test_b2_creation_umask_restores_success_failure_and_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = {"value": 0o002}
    calls = []

    def fake_umask(value):
        old = state["value"]
        state["value"] = value
        calls.append((old, value))
        return old

    with monkeypatch.context() as patcher:
        patcher.setattr(os, "umask", fake_umask)
        assert i155._run_with_creation_umask(lambda: "created") == "created"
        assert state["value"] == 0o002
        failure = RuntimeError("creation failed")

        def fail():
            raise failure

        with pytest.raises(RuntimeError) as raised:
            i155._run_with_creation_umask(fail)
        assert raised.value is failure
        assert state["value"] == 0o002

        def drift():
            os.umask(0o077)

        with pytest.raises(
            i155.I155ContractError,
            match="creation umask drift",
        ):
            i155._run_with_creation_umask(drift)
        assert state["value"] == 0o002
    assert calls == [
        (0o002, 0o022),
        (0o022, 0o002),
        (0o002, 0o022),
        (0o022, 0o002),
        (0o002, 0o022),
        (0o022, 0o077),
        (0o077, 0o002),
    ]


def test_b2_creation_cleanup_removes_exact_owned_tree_without_following(
    tmp_path,
) -> None:
    parent = tmp_path / "creation-parent"
    target = parent / "owned-target"
    nested = target / "lib/python3.11/site-packages"
    nested.mkdir(parents=True)
    (target / "pyvenv.cfg").write_bytes(b"partial cfg\n")
    (nested / "partial.py").write_bytes(b"partial package\n")
    outside = tmp_path / "outside-cleanup"
    outside.write_bytes(b"outside remains\n")
    outside.chmod(0o640)
    outside_before = outside.stat()
    (target / "outside-link").symlink_to(outside)
    parent_fd = os.open(
        parent,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    target_fd = os.open(
        "owned-target",
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
        dir_fd=parent_fd,
    )
    target_before = os.fstat(target_fd)
    try:
        assert i155.remove_exact_owned_creation_target(
            parent_fd,
            "owned-target",
            target_fd,
            target_before.st_dev,
            target_before.st_ino,
            target_before.st_uid,
        )
        assert not target.exists()
        with pytest.raises(OSError) as closed:
            os.fstat(target_fd)
        assert closed.value.errno == errno.EBADF
        assert outside.read_bytes() == b"outside remains\n"
        outside_after = outside.stat()
        assert (
            outside_after.st_dev,
            outside_after.st_ino,
            stat.S_IMODE(outside_after.st_mode),
            outside_after.st_nlink,
        ) == (
            outside_before.st_dev,
            outside_before.st_ino,
            stat.S_IMODE(outside_before.st_mode),
            outside_before.st_nlink,
        )
        assert os.fstat(parent_fd).st_ino == parent.stat().st_ino
    finally:
        try:
            os.close(target_fd)
        except OSError as error:
            assert error.errno == errno.EBADF
        os.close(parent_fd)


def test_b2_creation_evidence_persists_absence_first_and_durable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    plan, bundle = _build_synthetic_creation_bundle(tmp_path, monkeypatch)
    parent = tmp_path / "evidence-parent"
    parent.mkdir(mode=0o700)
    parent.chmod(0o700)
    parent_fd = os.open(
        parent,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    try:
        persisted = i155.persist_creation_evidence(plan, parent_fd, bundle)
        evidence_dir = parent / i155.PurePosixPath(plan.evidence_root).name
        snapshot = evidence_dir / i155.PurePosixPath(plan.snapshot_path).name
        receipt = evidence_dir / i155.PurePosixPath(plan.receipt_path).name
        assert evidence_dir.is_dir()
        assert snapshot.read_bytes() == bundle.artifact_raw
        assert receipt.read_bytes() == bundle.receipt_raw
        assert stat.S_IMODE(evidence_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(snapshot.stat().st_mode) == 0o600
        assert stat.S_IMODE(receipt.stat().st_mode) == 0o600
        assert persisted.directory_inode == evidence_dir.stat().st_ino
        assert persisted.directory_uid == os.getuid()
        assert persisted.directory_mode == 0o700
        assert persisted.snapshot.sha256 == hashlib.sha256(
            bundle.artifact_raw
        ).hexdigest()
        assert persisted.receipt.sha256 == hashlib.sha256(
            bundle.receipt_raw
        ).hexdigest()
        assert os.fstat(parent_fd).st_ino == parent.stat().st_ino
        with pytest.raises(
            i155.I155ContractError,
            match="requires absent",
        ):
            i155.persist_creation_evidence(plan, parent_fd, bundle)
    finally:
        os.close(parent_fd)


def test_b2_failure_evidence_persists_consumed_clean_attempt(
    tmp_path,
) -> None:
    plan = i155.build_attempt_plan()
    failure = _failure_evidence(
        plan,
        created=True,
        removed=True,
        absent=True,
        complete=True,
    )
    parent = tmp_path / "failure-parent"
    parent.mkdir(mode=0o700)
    parent.chmod(0o700)
    parent_fd = os.open(
        parent,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    try:
        persisted = i155.persist_failure_evidence(
            plan,
            parent_fd,
            failure,
        )
        evidence_dir = parent / i155.PurePosixPath(plan.evidence_root).name
        receipt = evidence_dir / i155.PurePosixPath(plan.receipt_path).name
        assert tuple(path.name for path in evidence_dir.iterdir()) == (
            "creation.json",
        )
        assert receipt.read_bytes() == i155.failure_receipt_bytes(
            failure,
            plan,
        )
        assert stat.S_IMODE(evidence_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(receipt.stat().st_mode) == 0o600
        assert persisted.directory_inode == evidence_dir.stat().st_ino
        assert persisted.receipt.sha256 == hashlib.sha256(
            receipt.read_bytes()
        ).hexdigest()
        assert os.fstat(parent_fd).st_ino == parent.stat().st_ino
    finally:
        os.close(parent_fd)


def test_b2_public_creation_failure_persists_receipt_before_reraising(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    parent = tmp_path / "approved"
    parent.mkdir(mode=0o700)
    parent.chmod(0o700)
    authority_root, _, authority_files = _synthetic_venv_authority_tree(
        tmp_path
    )
    target = parent / "i155-b2-attempt-1"
    evidence = parent / "i155-b2-evidence-1"
    original = RuntimeError("before create")

    def fail(plan, parent_fd, authority_fd, base_fd):
        failure = _failure_evidence(
            plan,
            created=False,
            removed=False,
            absent=True,
            complete=True,
        )
        raise i155._CreationAttemptError(failure) from original

    with monkeypatch.context() as patcher:
        patcher.setattr(
            i155,
            "APPROVED_FRESH_VENV_ROOT",
            parent.as_posix(),
        )
        patcher.setattr(i155, "B2_TARGET_ROOT", target.as_posix())
        patcher.setattr(i155, "B2_EVIDENCE_ROOT", evidence.as_posix())
        patcher.setattr(
            i155,
            "B2_RECEIPT_PATH",
            f"{evidence}/creation.json",
        )
        patcher.setattr(
            i155,
            "B2_SNAPSHOT_PATH",
            f"{evidence}/snapshot.json",
        )
        patcher.setattr(
            i155,
            "VENV_AUTHORITY_ROOT",
            authority_root.as_posix(),
        )
        patcher.setattr(i155, "VENV_AUTHORITY_FILES", authority_files)
        patcher.setattr(i155, "_execute_fresh_venv_creation", fail)
        with pytest.raises(i155._CreationAttemptError) as raised:
            i155.execute_b2_fresh_venv_creation()
        plan = i155.build_attempt_plan()
        assert raised.value.__cause__ is original
        assert any(
            "failure receipt persisted" in note
            for note in raised.value.__notes__
        )
        receipt = evidence / "creation.json"
        assert receipt.exists()
        assert stat.S_IMODE(receipt.stat().st_mode) == 0o600
        assert i155.validate_failure_receipt(
            receipt.read_bytes(),
            raised.value.evidence,
            plan,
        )
    assert not target.exists()


def test_b2_creation_executor_rolls_back_partial_builder_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    parent = tmp_path / "approved"
    parent.mkdir(mode=0o700)
    parent.chmod(0o700)
    authority_root, _, authority_files = _synthetic_venv_authority_tree(
        tmp_path
    )
    target = parent / "i155-b2-attempt-1"
    evidence = parent / "i155-b2-evidence-1"
    failure = RuntimeError("injected partial builder failure")

    class PartialBuilder:
        def create(self, env_dir):
            assert env_dir == target.as_posix()
            partial = target / "lib/python3.11/site-packages"
            partial.mkdir(parents=True)
            (target / "pyvenv.cfg").write_bytes(b"partial\n")
            (partial / "partial.py").write_bytes(b"partial\n")
            raise failure

    parent_fd = os.open(
        parent,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    authority_fd = os.open(
        authority_root,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    old_umask = os.umask(0o022)
    os.umask(old_umask)
    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(
                i155,
                "APPROVED_FRESH_VENV_ROOT",
                parent.as_posix(),
            )
            patcher.setattr(i155, "B2_TARGET_ROOT", target.as_posix())
            patcher.setattr(i155, "B2_EVIDENCE_ROOT", evidence.as_posix())
            patcher.setattr(
                i155,
                "B2_RECEIPT_PATH",
                f"{evidence}/creation.json",
            )
            patcher.setattr(
                i155,
                "B2_SNAPSHOT_PATH",
                f"{evidence}/snapshot.json",
            )
            patcher.setattr(
                i155,
                "VENV_AUTHORITY_ROOT",
                authority_root.as_posix(),
            )
            patcher.setattr(i155, "VENV_AUTHORITY_FILES", authority_files)
            patcher.setattr(
                i155,
                "verify_base_interpreter_fd",
                lambda fd: "sealed-base",
            )
            patcher.setattr(
                i155,
                "build_sealed_venv_builder",
                lambda capture: PartialBuilder(),
            )
            plan = i155.build_attempt_plan()
            with pytest.raises(i155._CreationAttemptError) as raised:
                i155._execute_fresh_venv_creation(
                    plan,
                    parent_fd,
                    authority_fd,
                    parent_fd,
                )
        assert raised.value.__cause__ is failure
        assert raised.value.evidence.target_created is True
        assert raised.value.evidence.target_removed is True
        assert raised.value.evidence.target_absent is True
        assert raised.value.evidence.cleanup_complete is True
        assert not target.exists()
        assert not evidence.exists()
        assert list(parent.iterdir()) == []
        assert os.fstat(parent_fd).st_ino == parent.stat().st_ino
        observed = os.umask(0o022)
        os.umask(observed)
        assert observed == old_umask
    finally:
        os.close(authority_fd)
        os.close(parent_fd)


def test_b2_creation_executor_completes_synthetic_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    parent = tmp_path / "approved"
    parent.mkdir(mode=0o700)
    parent.chmod(0o700)
    authority_root, payloads, authority_files = (
        _synthetic_venv_authority_tree(tmp_path)
    )
    target = parent / "i155-b2-attempt-1"
    evidence = parent / "i155-b2-evidence-1"
    python_raw = b"synthetic sealed python\n"
    fake_base = type(
        "FakeBaseEvidence",
        (),
        {"evidence_sha256": "1" * 64},
    )()
    holder = {}

    class CompleteBuilder:
        def create(self, env_dir):
            plan = holder["plan"]
            assert env_dir == target.as_posix()
            bin_dir = target / "bin"
            include = target / "include/python3.11"
            site = target / "lib/python3.11/site-packages"
            bin_dir.mkdir()
            include.mkdir(parents=True)
            site.mkdir(parents=True)
            (target / "lib64").symlink_to("lib")
            for name in ("python", "python3", "python3.11"):
                path = bin_dir / name
                path.write_bytes(python_raw)
                path.chmod(0o755)
            scripts = {
                "Activate.ps1": payloads["scripts/common/Activate.ps1"],
                "activate": payloads["scripts/common/activate"],
                "activate.csh": payloads["scripts/posix/activate.csh"],
                "activate.fish": payloads["scripts/posix/activate.fish"],
            }
            for name, raw in scripts.items():
                path = bin_dir / name
                path.write_bytes(raw)
                path.chmod(0o664)
            (target / "pyvenv.cfg").write_bytes(
                i155._expected_pyvenv_cfg_bytes(plan)
            )

    parent_fd = os.open(
        parent,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    authority_fd = os.open(
        authority_root,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(
                i155,
                "APPROVED_FRESH_VENV_ROOT",
                parent.as_posix(),
            )
            patcher.setattr(i155, "B2_TARGET_ROOT", target.as_posix())
            patcher.setattr(i155, "B2_EVIDENCE_ROOT", evidence.as_posix())
            patcher.setattr(
                i155,
                "B2_RECEIPT_PATH",
                f"{evidence}/creation.json",
            )
            patcher.setattr(
                i155,
                "B2_SNAPSHOT_PATH",
                f"{evidence}/snapshot.json",
            )
            patcher.setattr(
                i155,
                "VENV_AUTHORITY_ROOT",
                authority_root.as_posix(),
            )
            patcher.setattr(i155, "VENV_AUTHORITY_FILES", authority_files)
            patcher.setattr(
                i155,
                "BASE_INTERPRETER",
                replace(
                    i155.BASE_INTERPRETER,
                    sha256=hashlib.sha256(python_raw).hexdigest(),
                ),
            )
            patcher.setattr(i155, "BASE_INTERPRETER_SIZE", len(python_raw))
            patcher.setattr(
                i155,
                "verify_base_interpreter_fd",
                lambda fd: fake_base,
            )
            patcher.setattr(
                i155,
                "build_sealed_venv_builder",
                lambda capture: CompleteBuilder(),
            )
            plan = i155.build_attempt_plan()
            holder["plan"] = plan
            result = i155._execute_fresh_venv_creation(
                plan,
                parent_fd,
                authority_fd,
                parent_fd,
            )
            assert i155.validate_creation_evidence_bundle(
                result.bundle,
                plan,
            )
        assert target.is_dir()
        assert evidence.is_dir()
        assert stat.S_IMODE(target.stat().st_mode) == 0o700
        assert all(
            stat.S_IMODE((target / "bin" / name).stat().st_mode) == 0o644
            for name in (
                "Activate.ps1",
                "activate",
                "activate.csh",
                "activate.fish",
            )
        )
        assert not any((target / "bin").glob("pip*"))
        assert list((target / "lib/python3.11/site-packages").iterdir()) == []
        assert (evidence / "snapshot.json").read_bytes() == (
            result.bundle.artifact_raw
        )
        assert (evidence / "creation.json").read_bytes() == (
            result.bundle.receipt_raw
        )
        assert result.base_interpreter_evidence_sha256 == "1" * 64
        assert os.fstat(parent_fd).st_ino == parent.stat().st_ino
    finally:
        os.close(authority_fd)
        os.close(parent_fd)


def test_b2_sealed_venv_builder_uses_captured_source_and_forbids_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = i155.build_venv_authority_manifest()
    root_fd = os.open(
        manifest.root,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    try:
        capture = i155.capture_venv_authority_fd(manifest, root_fd)
    finally:
        os.close(root_fd)
    effects = []

    def forbidden(*args, **kwargs):
        effects.append((args, kwargs))
        raise AssertionError("sealed builder attempted an external effect")

    with monkeypatch.context() as patcher:
        patcher.setattr(builtins, "open", forbidden)
        patcher.setattr(subprocess, "run", forbidden)
        patcher.setattr(subprocess, "Popen", forbidden)
        patcher.setattr(subprocess, "check_output", forbidden)
        patcher.setattr(venv, "EnvBuilder", forbidden)
        builder = i155.build_sealed_venv_builder(capture)
    assert effects == []
    assert builder.system_site_packages is False
    assert builder.clear is False
    assert builder.symlinks is False
    assert builder.upgrade is False
    assert builder.with_pip is False
    assert builder.upgrade_deps is False
    assert builder.orig_prompt is None
    assert type(builder).__module__ == i155.__name__
    with pytest.raises(
        i155.I155ContractError,
        match="sealed venv child process",
    ):
        builder._call_new_python(None)


def test_b2_base_interpreter_fd_verifier_binds_invoke_and_resolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bin_root = i155.BASE_INTERPRETER.resolved_path.rsplit("/", 1)[0]
    bin_fd = os.open(
        bin_root,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    effects = []

    def forbidden(*args, **kwargs):
        effects.append((args, kwargs))
        raise AssertionError("base verifier attempted an effect")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(builtins, "open", forbidden)
            patcher.setattr(subprocess, "run", forbidden)
            patcher.setattr(subprocess, "Popen", forbidden)
            evidence = i155.verify_base_interpreter_fd(bin_fd)
            assert i155.validate_base_interpreter_runtime_evidence(evidence)
        assert effects == []
        assert evidence.invoke_target == "python3.11"
        assert evidence.invoke_mode == 0o777
        assert evidence.invoke_nlink == 1
        assert evidence.resolved.path == i155.BASE_INTERPRETER.resolved_path
        assert evidence.resolved.mode == 0o775
        assert evidence.resolved.nlink == 1
        assert evidence.resolved.size == i155.BASE_INTERPRETER_SIZE
        assert evidence.resolved.sha256 == i155.BASE_INTERPRETER.sha256
        assert evidence.evidence_sha256 == (
            i155._base_interpreter_runtime_sha256(evidence)
        )
        assert os.fstat(bin_fd).st_ino == os.stat(bin_root).st_ino
    finally:
        os.close(bin_fd)


def _valid_creation_evidence(
    plan: i155.AttemptPlan,
) -> i155.CreationEvidence:
    def node(
        path: str,
        kind: str,
        inode: int,
        mode: int,
        nlink: int,
        size: int,
        sha256: str | None = None,
    ) -> i155.CreatedNodeEvidence:
        return i155.CreatedNodeEvidence(
            path,
            kind,
            41,
            inode,
            1000,
            mode,
            nlink,
            size,
            sha256 or hashlib.sha256(path.encode("utf-8")).hexdigest(),
        )

    target = plan.target_root
    python_sha = hashlib.sha256(plan.fresh_plan.python_path.encode()).hexdigest()
    cfg_sha = hashlib.sha256(plan.fresh_plan.cfg_path.encode()).hexdigest()
    target_snapshot = i155.build_directory_snapshot(
        (
            i155.SnapshotEntry("bin", "dir", 1000, 0o755, 2, 4096, "", ""),
            i155.SnapshotEntry(
                "bin/python", "regular", 1000, 0o755, 1, 32, python_sha, ""
            ),
            i155.SnapshotEntry("lib", "dir", 1000, 0o755, 3, 4096, "", ""),
            i155.SnapshotEntry(
                "lib/python3.11", "dir", 1000, 0o755, 3, 4096, "", ""
            ),
            i155.SnapshotEntry(
                "lib/python3.11/site-packages",
                "dir",
                1000,
                0o755,
                2,
                4096,
                "",
                "",
            ),
            i155.SnapshotEntry(
                "pyvenv.cfg", "regular", 1000, 0o644, 1, 128, cfg_sha, ""
            ),
        )
    )
    site_snapshot = i155.build_directory_snapshot(())
    target_node = node(
        target,
        "directory",
        100,
        0o700,
        3,
        4096,
        target_snapshot.snapshot_sha256,
    )
    site_node = node(
        f"{target}/lib/python3.11/site-packages",
        "directory",
        103,
        0o755,
        2,
        4096,
        site_snapshot.snapshot_sha256,
    )
    artifact = i155.CreationSnapshotArtifact(
        1,
        i155.CONTRACT_ID,
        plan.plan_sha256,
        plan.snapshot_path,
        plan.snapshot_mode,
        target_node,
        site_node,
        target_snapshot,
        site_snapshot,
    )
    return i155.CreationEvidence(
        1,
        i155.CONTRACT_ID,
        plan.plan_sha256,
        plan.fresh_plan_sha256,
        i155.B1_PARENT_PRODUCTION_SHA256,
        i155.B1_PARENT_TEST_SHA256,
        i155.BASE_INTERPRETER,
        1,
        i155.QualificationState.CREATED,
        i155.honest_flags_for_state(i155.QualificationState.CREATED),
        target_node,
        node(
            plan.fresh_plan.python_path,
            "regular",
            101,
            0o755,
            1,
            32,
            python_sha,
        ),
        node(
            plan.fresh_plan.cfg_path,
            "regular",
            102,
            0o644,
            1,
            128,
            cfg_sha,
        ),
        site_node,
        target_snapshot,
        site_snapshot,
        i155.creation_snapshot_artifact_sha256(artifact, plan),
        i155.PyVenvFacts(
            "/home/kevin/miniconda3/envs/main/bin",
            "CPython",
            "3.11.15",
            "/home/kevin/miniconda3/envs/main/bin/python3.11",
            False,
        ),
        False,
        False,
        False,
        False,
        False,
        False,
    )


def _valid_nonempty_snapshot_artifact(
    plan: i155.AttemptPlan,
) -> i155.CreationSnapshotArtifact:
    evidence = _valid_creation_evidence(plan)
    payload_sha = hashlib.sha256(b"package payload").hexdigest()
    target_entry = i155.SnapshotEntry(
        "lib/python3.11/site-packages/package.py",
        "regular",
        plan.owner_uid,
        0o644,
        1,
        15,
        payload_sha,
        "",
    )
    site_entry = replace(target_entry, path="package.py")
    target_snapshot = i155.build_directory_snapshot(
        tuple(
            sorted(
                (*evidence.target_snapshot.entries, target_entry),
                key=lambda entry: entry.path,
            )
        )
    )
    site_snapshot = i155.build_directory_snapshot((site_entry,))
    return i155.CreationSnapshotArtifact(
        1,
        i155.CONTRACT_ID,
        plan.plan_sha256,
        plan.snapshot_path,
        plan.snapshot_mode,
        replace(evidence.target, sha256=target_snapshot.snapshot_sha256),
        replace(evidence.site, sha256=site_snapshot.snapshot_sha256),
        target_snapshot,
        site_snapshot,
    )


def test_b2_creation_evidence_canonical_roundtrip_is_pure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("B2 creation evidence attempted an effect")

    with monkeypatch.context() as patcher:
        patcher.setattr(builtins, "open", forbidden)
        for name in ("stat", "lstat", "open", "mkdir"):
            patcher.setattr(os, name, forbidden)
        patcher.setattr(subprocess, "run", forbidden)
        patcher.setattr(subprocess, "Popen", forbidden)
        patcher.setattr(venv, "EnvBuilder", forbidden)
        plan = i155.build_attempt_plan()
        evidence = _valid_creation_evidence(plan)
        raw = i155.creation_receipt_bytes(evidence, plan)
        assert i155.validate_creation_evidence(evidence, plan) is True
        assert i155.validate_creation_receipt(raw, evidence, plan) is True
    assert calls == []
    assert raw.endswith(b"\n") and b"\n" not in raw[:-1]
    assert i155._load_canonical_json(raw) == i155._creation_projection(evidence)
    assert evidence.pyvenv.home == "/home/kevin/miniconda3/envs/main/bin"
    assert evidence.target.nlink >= 2
    assert evidence.site.nlink >= 2
    assert evidence.interpreter.nlink == 1
    assert evidence.cfg.nlink == 1
    assert evidence.target.sha256 == evidence.target_snapshot.snapshot_sha256
    assert evidence.target_snapshot.entry_count == 6
    assert evidence.target_snapshot.regular_bytes == 160
    assert evidence.site.sha256 == evidence.site_snapshot.snapshot_sha256
    assert evidence.site_snapshot.entry_count == 0
    assert evidence.site_snapshot.regular_bytes == 0
    assert evidence.site_snapshot.snapshot_sha256 == i155._snapshot_sha256(
        evidence.site_snapshot
    )
    with pytest.raises(FrozenInstanceError):
        evidence.attempt_id = 2


def test_b2_creation_snapshot_artifact_is_canonical_and_receipt_bound() -> None:
    plan = i155.build_attempt_plan()
    evidence = _valid_creation_evidence(plan)
    artifact = i155.CreationSnapshotArtifact(
        1,
        i155.CONTRACT_ID,
        plan.plan_sha256,
        plan.snapshot_path,
        plan.snapshot_mode,
        evidence.target,
        evidence.site,
        evidence.target_snapshot,
        evidence.site_snapshot,
    )
    assert i155.validate_creation_snapshot_artifact(artifact, plan) is True
    raw = i155.creation_snapshot_artifact_bytes(artifact, plan)
    raw_sha256 = hashlib.sha256(raw).hexdigest()
    assert raw.endswith(b"\n") and b"\n" not in raw[:-1]
    assert i155._load_canonical_json(raw) == (
        i155._creation_snapshot_artifact_projection(artifact)
    )
    assert artifact.snapshot_path == plan.snapshot_path
    assert artifact.snapshot_mode == plan.snapshot_mode == 0o600
    assert artifact.attempt_plan_sha256 == plan.plan_sha256
    assert raw_sha256 == i155.creation_snapshot_artifact_sha256(artifact, plan)
    assert evidence.snapshot_artifact_sha256 == raw_sha256
    receipt = i155.creation_receipt_bytes(evidence, plan)
    receipt_value = i155._load_canonical_json(receipt)
    assert receipt_value["snapshot_artifact_sha256"] == raw_sha256
    assert b"/tmp/" not in raw
    assert b'"fd"' not in raw
    with pytest.raises(FrozenInstanceError):
        artifact.snapshot_mode = 0o644


@pytest.mark.parametrize(
    "case",
    ("valid", "target-sha", "target-mode", "site-sha", "site-mode"),
)
def test_b2_creation_site_subtree_projection_is_exact_and_pure(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("site subtree projection attempted an effect")

    with monkeypatch.context() as patcher:
        patcher.setattr(builtins, "open", forbidden)
        for name in (
            "stat",
            "lstat",
            "open",
            "mkdir",
            "write",
            "unlink",
            "rmdir",
        ):
            patcher.setattr(os, name, forbidden)
        patcher.setattr(subprocess, "run", forbidden)
        patcher.setattr(subprocess, "Popen", forbidden)
        patcher.setattr(venv, "EnvBuilder", forbidden)
        plan = i155.build_attempt_plan()
        artifact = _valid_nonempty_snapshot_artifact(plan)
        projected = i155.project_site_snapshot_from_target(
            artifact.target_snapshot,
            plan.owner_uid,
        )
        assert projected == artifact.site_snapshot
        if case == "valid":
            assert i155.validate_creation_snapshot_artifact(artifact, plan)
        else:
            target_side = case.startswith("target-")
            snapshot = (
                artifact.target_snapshot
                if target_side
                else artifact.site_snapshot
            )
            entries = list(snapshot.entries)
            index = next(
                index
                for index, entry in enumerate(entries)
                if entry.kind == "regular"
                and entry.path.endswith("package.py")
            )
            if case.endswith("sha"):
                entries[index] = replace(
                    entries[index],
                    sha256=hashlib.sha256(b"drifted package").hexdigest(),
                )
            else:
                entries[index] = replace(entries[index], mode=0o600)
            resealed = i155.build_directory_snapshot(tuple(entries))
            if target_side:
                artifact = replace(
                    artifact,
                    target=replace(
                        artifact.target,
                        sha256=resealed.snapshot_sha256,
                    ),
                    target_snapshot=resealed,
                )
                assert artifact.target.sha256 == (
                    artifact.target_snapshot.snapshot_sha256
                )
            else:
                artifact = replace(
                    artifact,
                    site=replace(
                        artifact.site,
                        sha256=resealed.snapshot_sha256,
                    ),
                    site_snapshot=resealed,
                )
                assert artifact.site.sha256 == (
                    artifact.site_snapshot.snapshot_sha256
                )
            with pytest.raises(i155.I155ContractError):
                i155.validate_creation_snapshot_artifact(artifact, plan)
    assert calls == []


def test_b2_creation_snapshot_artifact_raw_validation_is_pure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("artifact raw validation attempted an effect")

    with monkeypatch.context() as patcher:
        patcher.setattr(builtins, "open", forbidden)
        for name in ("stat", "lstat", "open", "mkdir"):
            patcher.setattr(os, name, forbidden)
        patcher.setattr(subprocess, "run", forbidden)
        patcher.setattr(subprocess, "Popen", forbidden)
        patcher.setattr(venv, "EnvBuilder", forbidden)
        plan = i155.build_attempt_plan()
        evidence = _valid_creation_evidence(plan)
        artifact = i155.CreationSnapshotArtifact(
            1,
            i155.CONTRACT_ID,
            plan.plan_sha256,
            plan.snapshot_path,
            plan.snapshot_mode,
            evidence.target,
            evidence.site,
            evidence.target_snapshot,
            evidence.site_snapshot,
        )
        raw = i155.creation_snapshot_artifact_bytes(artifact, plan)
        assert (
            i155.validate_creation_snapshot_artifact_raw(raw, artifact, plan)
            is True
        )
        assert i155.creation_snapshot_artifact_sha256(artifact, plan) == (
            hashlib.sha256(raw).hexdigest()
        )
    assert calls == []


@pytest.mark.parametrize(
    "case",
    (
        "raw-byte",
        "snapshot-mode",
        "snapshot-path",
        "bound-node",
        "bound-snapshot",
        "artifact-raw-pairing",
        "evidence-hash",
    ),
)
def test_b2_creation_snapshot_artifact_raw_binding_rejects_drift(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("artifact raw drift attempted an effect")

    with monkeypatch.context() as patcher:
        patcher.setattr(builtins, "open", forbidden)
        for name in ("stat", "lstat", "open", "mkdir"):
            patcher.setattr(os, name, forbidden)
        patcher.setattr(subprocess, "run", forbidden)
        patcher.setattr(subprocess, "Popen", forbidden)
        patcher.setattr(venv, "EnvBuilder", forbidden)
        plan = i155.build_attempt_plan()
        evidence = _valid_creation_evidence(plan)
        artifact = i155.CreationSnapshotArtifact(
            1,
            i155.CONTRACT_ID,
            plan.plan_sha256,
            plan.snapshot_path,
            plan.snapshot_mode,
            evidence.target,
            evidence.site,
            evidence.target_snapshot,
            evidence.site_snapshot,
        )
        raw = i155.creation_snapshot_artifact_bytes(artifact, plan)
        candidate = artifact
        candidate_raw = raw
        if case == "raw-byte":
            value = i155._load_canonical_json(raw)
            value["snapshot_mode"] += 1
            candidate_raw = json.dumps(
                value,
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("ascii") + b"\n"
            assert len(candidate_raw) == len(raw)
        elif case == "snapshot-mode":
            candidate = replace(artifact, snapshot_mode=0o644)
        elif case == "snapshot-path":
            candidate = replace(
                artifact,
                snapshot_path=f"{artifact.snapshot_path}.other",
            )
        elif case == "bound-node":
            candidate = replace(
                artifact,
                target=replace(artifact.target, inode=artifact.target.inode + 1),
            )
        elif case == "bound-snapshot":
            entries = list(artifact.target_snapshot.entries)
            entries[0] = replace(entries[0], size=entries[0].size + 1)
            snapshot = i155.build_directory_snapshot(tuple(entries))
            candidate = replace(
                artifact,
                target=replace(
                    artifact.target,
                    sha256=snapshot.snapshot_sha256,
                ),
                target_snapshot=snapshot,
            )
        elif case == "artifact-raw-pairing":
            other = replace(
                artifact,
                target=replace(artifact.target, inode=artifact.target.inode + 1),
            )
            candidate_raw = i155.creation_snapshot_artifact_bytes(other, plan)
        else:
            first = "0" if evidence.snapshot_artifact_sha256[0] != "0" else "1"
            drifted = replace(
                evidence,
                snapshot_artifact_sha256=(
                    first + evidence.snapshot_artifact_sha256[1:]
                ),
            )
            with pytest.raises(i155.I155ContractError):
                i155.validate_creation_evidence(drifted, plan)
            candidate = None
        if candidate is not None:
            with pytest.raises(i155.I155ContractError):
                i155.validate_creation_snapshot_artifact_raw(
                    candidate_raw,
                    candidate,
                    plan,
                )
    assert calls == []


def test_b2_capture_creation_snapshot_artifact_fd_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    plan = i155.build_attempt_plan()
    target = tmp_path / "target"
    target.mkdir(mode=0o700)
    target.chmod(0o700)
    library = target / "lib"
    library.mkdir(mode=0o755)
    library.chmod(0o755)
    version = library / "python3.11"
    version.mkdir(mode=0o755)
    version.chmod(0o755)
    site = version / "site-packages"
    site.mkdir(mode=0o755)
    site.chmod(0o755)
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_write = os.write
    target_fd = saved_open(
        target,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC,
    )
    site_fd = saved_open(
        site,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC,
    )
    target_before = saved_fstat(target_fd)
    site_before = saved_fstat(site_fd)
    internal_fds = []
    open_attempts = []
    write_calls = 0
    process_calls = []

    def tracked_dup(fd):
        value = saved_dup(fd)
        internal_fds.append(value)
        return value

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        open_attempts.append((path, flags, dir_fd))
        value = saved_open(path, flags, mode, dir_fd=dir_fd)
        internal_fds.append(value)
        return value

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("artifact capture attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            artifact = i155.capture_creation_snapshot_artifact(
                plan,
                target_fd,
                site_fd,
            )
        def directory_entry(path, relative):
            value = path.stat()
            return i155.SnapshotEntry(
                relative,
                "dir",
                value.st_uid,
                stat.S_IMODE(value.st_mode),
                value.st_nlink,
                value.st_size,
                "",
                "",
            )

        expected_target = i155.build_directory_snapshot(
            (
                directory_entry(library, "lib"),
                directory_entry(version, "lib/python3.11"),
                directory_entry(
                    site,
                    "lib/python3.11/site-packages",
                ),
            )
        )
        expected_site = i155.build_directory_snapshot(())
        assert artifact.target_snapshot == expected_target
        assert artifact.site_snapshot == expected_site
        assert artifact.target.path == plan.target_root
        assert artifact.site.path == (
            f"{plan.target_root}/lib/python3.11/site-packages"
        )
        assert (artifact.target.device, artifact.target.inode) == (
            target_before.st_dev,
            target_before.st_ino,
        )
        assert (artifact.site.device, artifact.site.inode) == (
            site_before.st_dev,
            site_before.st_ino,
        )
        raw = i155.creation_snapshot_artifact_bytes(artifact, plan)
        assert hashlib.sha256(raw).hexdigest() == (
            i155.creation_snapshot_artifact_sha256(artifact, plan)
        )
        assert str(tmp_path).encode("utf-8") not in raw
        assert b'"fd"' not in raw
        directory_flags = (
            os.O_RDONLY
            | os.O_DIRECTORY
            | os.O_CLOEXEC
            | os.O_NOFOLLOW
        )
        assert [name for name, _, _ in open_attempts[:3]] == [
            "lib",
            "python3.11",
            "site-packages",
        ]
        assert all(flags == directory_flags for _, flags, _ in open_attempts)
        assert all(
            isinstance(name, str) and "/" not in name and dir_fd is not None
            for name, _, dir_fd in open_attempts
        )
        assert write_calls == 0
        assert process_calls == []
        for fd in internal_fds:
            with pytest.raises(OSError):
                saved_fstat(fd)
        assert i155._scanner_node_state(saved_fstat(target_fd)) == (
            i155._scanner_node_state(target_before)
        )
        assert i155._scanner_node_state(saved_fstat(site_fd)) == (
            i155._scanner_node_state(site_before)
        )
    finally:
        saved_close(site_fd)
        saved_close(target_fd)
    with pytest.raises(OSError):
        saved_fstat(site_fd)
    with pytest.raises(OSError):
        saved_fstat(target_fd)


def test_b2_capture_creation_snapshot_rejects_unrelated_site_fd(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    plan = i155.build_attempt_plan()
    target = tmp_path / "target"
    target.mkdir(mode=0o700)
    target.chmod(0o700)
    library = target / "lib"
    library.mkdir(mode=0o755)
    library.chmod(0o755)
    version = library / "python3.11"
    version.mkdir(mode=0o755)
    version.chmod(0o755)
    real_site = version / "site-packages"
    real_site.mkdir(mode=0o755)
    real_site.chmod(0o755)
    marker_bytes = b"same-shape unrelated site marker"
    real_marker = real_site / "marker"
    real_marker.write_bytes(marker_bytes)
    real_marker.chmod(0o640)
    unrelated = tmp_path / "unrelated-site"
    unrelated.mkdir(mode=0o755)
    unrelated.chmod(0o755)
    unrelated_marker = unrelated / "marker"
    unrelated_marker.write_bytes(marker_bytes)
    unrelated_marker.chmod(0o640)
    locked_paths = (
        target,
        library,
        version,
        real_site,
        real_marker,
        unrelated,
        unrelated_marker,
    )
    locked_states = {
        path: i155._scanner_node_state(path.stat()) for path in locked_paths
    }
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_read = os.read
    saved_write = os.write
    target_fd = saved_open(
        target,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC,
    )
    unrelated_fd = saved_open(
        unrelated,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC,
    )
    target_before = saved_fstat(target_fd)
    unrelated_before = saved_fstat(unrelated_fd)
    component_fds = []
    open_attempts = []
    scan_calls = []
    read_calls = 0
    write_calls = 0
    process_calls = []

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        open_attempts.append((path, flags, dir_fd))
        value = saved_open(path, flags, mode, dir_fd=dir_fd)
        component_fds.append(value)
        return value

    def forbidden_scan(*args, **kwargs):
        scan_calls.append((args, kwargs))
        raise AssertionError("unrelated site reached snapshot scan")

    def tracked_read(fd, count):
        nonlocal read_calls
        read_calls += 1
        return saved_read(fd, count)

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("unrelated site attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(i155, "scan_directory_snapshot", forbidden_scan)
            patcher.setattr(i155.os, "read", tracked_read)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(i155.I155ContractError) as caught:
                i155.capture_creation_snapshot_artifact(
                    plan,
                    target_fd,
                    unrelated_fd,
                )
        assert "site relation" in str(caught.value)
        directory_flags = (
            os.O_RDONLY
            | os.O_DIRECTORY
            | os.O_CLOEXEC
            | os.O_NOFOLLOW
        )
        assert [name for name, _, _ in open_attempts] == [
            "lib",
            "python3.11",
            "site-packages",
        ]
        assert all(flags == directory_flags for _, flags, _ in open_attempts)
        assert all(
            isinstance(name, str) and "/" not in name and dir_fd is not None
            for name, _, dir_fd in open_attempts
        )
        assert scan_calls == []
        assert read_calls == 0
        assert write_calls == 0
        assert process_calls == []
        for fd in component_fds:
            with pytest.raises(OSError):
                saved_fstat(fd)
        assert i155._scanner_node_state(saved_fstat(target_fd)) == (
            i155._scanner_node_state(target_before)
        )
        assert i155._scanner_node_state(saved_fstat(unrelated_fd)) == (
            i155._scanner_node_state(unrelated_before)
        )
        assert {
            path: i155._scanner_node_state(path.stat()) for path in locked_paths
        } == locked_states
        assert tuple(sorted(item.name for item in real_site.iterdir())) == (
            "marker",
        )
        assert tuple(sorted(item.name for item in unrelated.iterdir())) == (
            "marker",
        )
        assert real_marker.read_bytes() == marker_bytes
        assert unrelated_marker.read_bytes() == marker_bytes
    finally:
        saved_close(unrelated_fd)
        saved_close(target_fd)
    with pytest.raises(OSError):
        saved_fstat(unrelated_fd)
    with pytest.raises(OSError):
        saved_fstat(target_fd)


def test_b2_capture_interpreter_and_config_fd_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    plan = i155.build_attempt_plan()
    target = tmp_path / "target"
    target.mkdir(mode=0o700)
    target.chmod(0o700)
    binary_dir = target / "bin"
    binary_dir.mkdir(mode=0o755)
    binary_dir.chmod(0o755)
    interpreter = binary_dir / "python"
    interpreter_bytes = b"synthetic interpreter bytes\n"
    interpreter.write_bytes(interpreter_bytes)
    interpreter.chmod(0o755)
    expected_home = i155.BASE_INTERPRETER.resolved_path.rsplit("/", 1)[0]
    expected_command = (
        f"{i155.BASE_INTERPRETER.invoke_path} -m venv --copies --without-pip "
        f"{plan.target_root}"
    )
    cfg_raw = (
        f"home = {expected_home}\n"
        "include-system-site-packages = false\n"
        f"version = {i155.BASE_INTERPRETER.version}\n"
        f"executable = {i155.BASE_INTERPRETER.resolved_path}\n"
        f"command = {expected_command}\n"
    ).encode("utf-8")
    cfg = target / "pyvenv.cfg"
    cfg.write_bytes(cfg_raw)
    cfg.chmod(0o644)
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_read = os.read
    saved_write = os.write
    saved_unlink = os.unlink
    saved_rmdir = os.rmdir
    target_fd = saved_open(
        target,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC,
    )
    target_before = saved_fstat(target_fd)
    internal_fds = []
    opened_by_name = {}
    active_name_by_fd = {}
    open_attempts = []
    read_log = []
    write_calls = 0
    unlink_calls = 0
    rmdir_calls = 0
    process_calls = []

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        open_attempts.append((path, flags, dir_fd))
        value = saved_open(path, flags, mode, dir_fd=dir_fd)
        internal_fds.append(value)
        opened_by_name[path] = value
        active_name_by_fd[value] = path
        return value

    def tracked_read(fd, count):
        value = saved_read(fd, count)
        read_log.append((active_name_by_fd[fd], fd, count, value))
        return value

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal unlink_calls
        unlink_calls += 1
        return saved_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal rmdir_calls
        rmdir_calls += 1
        return saved_rmdir(path, dir_fd=dir_fd)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("interpreter capture attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(i155.os, "read", tracked_read)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(i155.os, "unlink", tracked_unlink)
            patcher.setattr(i155.os, "rmdir", tracked_rmdir)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            capture = i155.capture_interpreter_config(plan, target_fd)
        directory_flags = (
            os.O_RDONLY
            | os.O_DIRECTORY
            | os.O_CLOEXEC
            | os.O_NOFOLLOW
        )
        regular_flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
        assert open_attempts == [
            ("bin", directory_flags, target_fd),
            ("python", regular_flags, opened_by_name["bin"]),
            ("pyvenv.cfg", regular_flags, target_fd),
        ]
        assert all("/" not in name for name, _, _ in open_attempts)
        for name, expected in (
            ("python", interpreter_bytes),
            ("pyvenv.cfg", cfg_raw),
        ):
            fd = opened_by_name[name]
            reads = [
                (count, value)
                for read_name, item_fd, count, value in read_log
                if read_name == name and item_fd == fd
            ]
            assert b"".join(value for _, value in reads) == expected
            assert [len(value) for _, value in reads] == [len(expected), 0]
            assert [count for count, _ in reads] == [len(expected) + 1, 1]
        assert capture.interpreter.path == plan.fresh_plan.python_path
        assert capture.interpreter.kind == "regular"
        assert capture.interpreter.uid == os.getuid()
        assert capture.interpreter.mode == 0o755
        assert capture.interpreter.nlink == 1
        assert capture.interpreter.size == len(interpreter_bytes)
        assert capture.interpreter.sha256 == hashlib.sha256(
            interpreter_bytes
        ).hexdigest()
        assert capture.cfg.path == plan.fresh_plan.cfg_path
        assert capture.cfg.kind == "regular"
        assert capture.cfg.uid == os.getuid()
        assert capture.cfg.mode == 0o644
        assert capture.cfg.nlink == 1
        assert capture.cfg.size == len(cfg_raw)
        assert capture.cfg.sha256 == hashlib.sha256(cfg_raw).hexdigest()
        assert cfg.read_bytes() == cfg_raw
        assert b"prompt" not in cfg_raw
        assert capture.pyvenv == i155.CapturedPyVenvConfigFacts(
            expected_home,
            False,
            i155.BASE_INTERPRETER.version,
            i155.BASE_INTERPRETER.resolved_path,
            expected_command,
        )
        assert write_calls == 0
        assert unlink_calls == 0
        assert rmdir_calls == 0
        assert process_calls == []
        for fd in internal_fds:
            with pytest.raises(OSError):
                saved_fstat(fd)
        assert i155._scanner_node_state(saved_fstat(target_fd)) == (
            i155._scanner_node_state(target_before)
        )
    finally:
        saved_close(target_fd)
    with pytest.raises(OSError):
        saved_fstat(target_fd)


@pytest.mark.parametrize(
    "case",
    (
        "order",
        "duplicate",
        "missing",
        "prompt",
        "home",
        "include",
        "version",
        "executable",
        "command",
        "command-symlinks",
        "command-no-copies",
        "command-with-pip",
        "command-target",
        "bom",
        "nul",
        "cr",
        "non-utf8",
        "empty",
        "double-lf",
        "oversize",
        "raw-type",
    ),
)
def test_b2_parse_captured_pyvenv_cfg_rejects_exact_invalid_matrix(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    plan = i155.build_attempt_plan()
    home = i155.BASE_INTERPRETER.resolved_path.rsplit("/", 1)[0]
    command = (
        f"{i155.BASE_INTERPRETER.invoke_path} -m venv --copies --without-pip "
        f"{plan.target_root}"
    )
    lines = [
        f"home = {home}",
        "include-system-site-packages = false",
        f"version = {i155.BASE_INTERPRETER.version}",
        f"executable = {i155.BASE_INTERPRETER.resolved_path}",
        f"command = {command}",
    ]
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    if case == "order":
        lines[0], lines[1] = lines[1], lines[0]
        raw = ("\n".join(lines) + "\n").encode("utf-8")
    elif case == "duplicate":
        lines[2] = lines[0]
        raw = ("\n".join(lines) + "\n").encode("utf-8")
    elif case == "missing":
        raw = ("\n".join(lines[:-1]) + "\n").encode("utf-8")
    elif case == "prompt":
        lines.append("prompt = forbidden")
        raw = ("\n".join(lines) + "\n").encode("utf-8")
    elif case == "home":
        lines[0] = "home = /wrong/bin"
        raw = ("\n".join(lines) + "\n").encode("utf-8")
    elif case == "include":
        lines[1] = "include-system-site-packages = true"
        raw = ("\n".join(lines) + "\n").encode("utf-8")
    elif case == "version":
        lines[2] = "version = 3.11.14"
        raw = ("\n".join(lines) + "\n").encode("utf-8")
    elif case == "executable":
        lines[3] = f"executable = {i155.BASE_INTERPRETER.invoke_path}"
        raw = ("\n".join(lines) + "\n").encode("utf-8")
    elif case == "command":
        lines[4] = f"command = {command} --clear"
        raw = ("\n".join(lines) + "\n").encode("utf-8")
    elif case == "command-symlinks":
        lines[4] = f"command = {command.replace('--copies', '--symlinks')}"
        raw = ("\n".join(lines) + "\n").encode("utf-8")
    elif case == "command-no-copies":
        lines[4] = f"command = {command.replace(' --copies', '')}"
        raw = ("\n".join(lines) + "\n").encode("utf-8")
    elif case == "command-with-pip":
        lines[4] = f"command = {command.replace(' --without-pip', '')}"
        raw = ("\n".join(lines) + "\n").encode("utf-8")
    elif case == "command-target":
        lines[4] = f"command = {command}.other"
        raw = ("\n".join(lines) + "\n").encode("utf-8")
    elif case == "bom":
        raw = b"\xef\xbb\xbf" + raw
    elif case == "nul":
        raw = raw.replace(b"home = ", b"home = \x00", 1)
    elif case == "cr":
        raw = raw.replace(b"\n", b"\r\n", 1)
    elif case == "non-utf8":
        raw = b"\xff\n"
    elif case == "empty":
        raw = b""
    elif case == "double-lf":
        raw += b"\n"
    elif case == "oversize":
        raw = b"x" * (i155.MAX_PYVENV_CFG_BYTES + 1)
    elif case == "raw-type":
        raw = "not bytes"
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("pyvenv parser attempted an effect")

    with monkeypatch.context() as patcher:
        patcher.setattr(builtins, "open", forbidden)
        for name in (
            "stat",
            "lstat",
            "open",
            "mkdir",
            "write",
            "unlink",
            "rmdir",
        ):
            patcher.setattr(os, name, forbidden)
        patcher.setattr(subprocess, "run", forbidden)
        patcher.setattr(subprocess, "Popen", forbidden)
        patcher.setattr(venv, "EnvBuilder", forbidden)
        with pytest.raises(i155.I155ContractError):
            i155.parse_captured_pyvenv_cfg(raw, plan)
    assert calls == []


def test_b2_build_creation_evidence_bundle_fd_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    interpreter_bytes = b"bundle synthetic interpreter\n"
    monkeypatch.setattr(
        i155,
        "BASE_INTERPRETER",
        replace(
            i155.BASE_INTERPRETER,
            sha256=hashlib.sha256(interpreter_bytes).hexdigest(),
        ),
    )
    plan = i155.build_attempt_plan()
    target = tmp_path / "target"
    target.mkdir(mode=0o700)
    target.chmod(0o700)
    binary_dir = target / "bin"
    binary_dir.mkdir(mode=0o755)
    binary_dir.chmod(0o755)
    interpreter = binary_dir / "python"
    interpreter.write_bytes(interpreter_bytes)
    interpreter.chmod(0o755)
    library = target / "lib"
    library.mkdir(mode=0o755)
    library.chmod(0o755)
    version_dir = library / "python3.11"
    version_dir.mkdir(mode=0o755)
    version_dir.chmod(0o755)
    site = version_dir / "site-packages"
    site.mkdir(mode=0o755)
    site.chmod(0o755)
    home = i155.BASE_INTERPRETER.resolved_path.rsplit("/", 1)[0]
    command = (
        f"{i155.BASE_INTERPRETER.invoke_path} -m venv --copies --without-pip "
        f"{plan.target_root}"
    )
    cfg_raw = (
        f"home = {home}\n"
        "include-system-site-packages = false\n"
        f"version = {i155.BASE_INTERPRETER.version}\n"
        f"executable = {i155.BASE_INTERPRETER.resolved_path}\n"
        f"command = {command}\n"
    ).encode("utf-8")
    cfg = target / "pyvenv.cfg"
    cfg.write_bytes(cfg_raw)
    cfg.chmod(0o644)
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_write = os.write
    saved_unlink = os.unlink
    saved_rmdir = os.rmdir
    saved_artifact_capture = i155.capture_creation_snapshot_artifact
    saved_core_capture = i155.capture_interpreter_config
    target_fd = saved_open(
        target,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC,
    )
    site_fd = saved_open(
        site,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC,
    )
    target_before = saved_fstat(target_fd)
    site_before = saved_fstat(site_fd)
    internal_fds = []
    artifact_calls = []
    core_calls = []
    write_calls = 0
    unlink_calls = 0
    rmdir_calls = 0
    process_calls = []

    def tracked_dup(fd):
        value = saved_dup(fd)
        internal_fds.append(value)
        return value

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        value = saved_open(path, flags, mode, dir_fd=dir_fd)
        internal_fds.append(value)
        return value

    def tracked_artifact_capture(call_plan, call_target_fd, call_site_fd):
        value = saved_artifact_capture(
            call_plan,
            call_target_fd,
            call_site_fd,
        )
        artifact_calls.append(
            (value, i155.creation_snapshot_artifact_bytes(value, call_plan))
        )
        return value

    def tracked_core_capture(call_plan, call_target_fd):
        value = saved_core_capture(call_plan, call_target_fd)
        core_calls.append(value)
        return value

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal unlink_calls
        unlink_calls += 1
        return saved_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal rmdir_calls
        rmdir_calls += 1
        return saved_rmdir(path, dir_fd=dir_fd)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("bundle builder attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(i155.os, "unlink", tracked_unlink)
            patcher.setattr(i155.os, "rmdir", tracked_rmdir)
            patcher.setattr(
                i155,
                "capture_creation_snapshot_artifact",
                tracked_artifact_capture,
            )
            patcher.setattr(
                i155,
                "capture_interpreter_config",
                tracked_core_capture,
            )
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            bundle = i155.build_creation_evidence_bundle(
                plan,
                target_fd,
                site_fd,
            )
        assert len(artifact_calls) == 2
        assert artifact_calls[0] == artifact_calls[1]
        assert artifact_calls[1] == (bundle.artifact, bundle.artifact_raw)
        assert len(core_calls) == 1
        core = core_calls[0]
        assert bundle.evidence.interpreter == core.interpreter
        assert bundle.evidence.cfg == core.cfg
        for node, relative in (
            (core.interpreter, "bin/python"),
            (core.cfg, "pyvenv.cfg"),
        ):
            entry = next(
                item
                for item in bundle.artifact.target_snapshot.entries
                if item.path == relative
            )
            assert entry.kind == node.kind == "regular"
            assert entry.target == ""
            assert (
                entry.uid,
                entry.mode,
                entry.nlink,
                entry.size,
                entry.sha256,
            ) == (
                node.uid,
                node.mode,
                node.nlink,
                node.size,
                node.sha256,
            )
        assert bundle.evidence.pyvenv.home == core.pyvenv.home
        assert bundle.evidence.pyvenv.version == core.pyvenv.version
        assert bundle.evidence.pyvenv.executable == core.pyvenv.executable
        assert bundle.evidence.pyvenv.include_system_site_packages is False
        assert bundle.evidence.pyvenv.implementation == (
            i155.BASE_INTERPRETER.implementation
        )
        assert bundle.evidence.site_snapshot == i155.build_directory_snapshot(())
        assert bundle.evidence.pip_present is False
        assert bundle.evidence.system_site_packages is False
        assert hashlib.sha256(bundle.artifact_raw).hexdigest() == (
            bundle.evidence.snapshot_artifact_sha256
        )
        assert i155.validate_creation_snapshot_artifact_raw(
            bundle.artifact_raw,
            bundle.artifact,
            plan,
        )
        assert i155.validate_creation_evidence_bundle(bundle, plan)
        assert bundle.receipt_raw == i155.creation_receipt_bytes(
            bundle.evidence,
            plan,
        )
        assert i155.validate_creation_receipt(
            bundle.receipt_raw,
            bundle.evidence,
            plan,
        )
        assert write_calls == 0
        assert unlink_calls == 0
        assert rmdir_calls == 0
        assert process_calls == []
        for fd in internal_fds:
            with pytest.raises(OSError):
                saved_fstat(fd)
        assert i155._scanner_node_state(saved_fstat(target_fd)) == (
            i155._scanner_node_state(target_before)
        )
        assert i155._scanner_node_state(saved_fstat(site_fd)) == (
            i155._scanner_node_state(site_before)
        )
    finally:
        saved_close(site_fd)
        saved_close(target_fd)
    with pytest.raises(OSError):
        saved_fstat(site_fd)
    with pytest.raises(OSError):
        saved_fstat(target_fd)


def _build_synthetic_creation_bundle(tmp_path, monkeypatch):
    interpreter_bytes = b"bundle binding interpreter\n"
    monkeypatch.setattr(
        i155,
        "BASE_INTERPRETER",
        replace(
            i155.BASE_INTERPRETER,
            sha256=hashlib.sha256(interpreter_bytes).hexdigest(),
        ),
    )
    plan = i155.build_attempt_plan()
    target = tmp_path / "bundle-target"
    target.mkdir(mode=0o700)
    target.chmod(0o700)
    binary_dir = target / "bin"
    binary_dir.mkdir(mode=0o755)
    binary_dir.chmod(0o755)
    interpreter = binary_dir / "python"
    interpreter.write_bytes(interpreter_bytes)
    interpreter.chmod(0o755)
    library = target / "lib"
    library.mkdir(mode=0o755)
    library.chmod(0o755)
    version_dir = library / "python3.11"
    version_dir.mkdir(mode=0o755)
    version_dir.chmod(0o755)
    site = version_dir / "site-packages"
    site.mkdir(mode=0o755)
    site.chmod(0o755)
    home = i155.BASE_INTERPRETER.resolved_path.rsplit("/", 1)[0]
    command = (
        f"{i155.BASE_INTERPRETER.invoke_path} -m venv --copies --without-pip "
        f"{plan.target_root}"
    )
    cfg = target / "pyvenv.cfg"
    cfg.write_bytes(
        (
            f"home = {home}\n"
            "include-system-site-packages = false\n"
            f"version = {i155.BASE_INTERPRETER.version}\n"
            f"executable = {i155.BASE_INTERPRETER.resolved_path}\n"
            f"command = {command}\n"
        ).encode("utf-8")
    )
    cfg.chmod(0o644)
    target_fd = os.open(
        target,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC,
    )
    site_fd = os.open(
        site,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC,
    )
    try:
        bundle = i155.build_creation_evidence_bundle(
            plan,
            target_fd,
            site_fd,
        )
    finally:
        os.close(site_fd)
        os.close(target_fd)
    return plan, bundle


@pytest.mark.parametrize("field", ("interpreter", "cfg"))
def test_b2_bundle_validator_rejects_recanonicalized_core_hash_drift(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    field: str,
) -> None:
    plan, bundle = _build_synthetic_creation_bundle(tmp_path, monkeypatch)
    original = getattr(bundle.evidence, field)
    replacement_sha = hashlib.sha256(f"drift-{field}".encode()).hexdigest()
    drifted_evidence = replace(
        bundle.evidence,
        **{field: replace(original, sha256=replacement_sha)},
    )
    drifted_bundle = replace(
        bundle,
        evidence=drifted_evidence,
        receipt_raw=i155.creation_receipt_bytes(drifted_evidence, plan),
    )
    with pytest.raises(i155.I155ContractError):
        i155.validate_creation_evidence_bundle(drifted_bundle, plan)


@pytest.mark.parametrize(
    "case",
    ("nonempty-site", "pip", "cfg", "interpreter"),
)
def test_b2_bundle_claims_reject_fully_resealed_false_claims(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    case: str,
) -> None:
    plan, bundle = _build_synthetic_creation_bundle(tmp_path, monkeypatch)
    artifact = bundle.artifact
    evidence = bundle.evidence
    target_entries = list(artifact.target_snapshot.entries)
    site_entries = list(artifact.site_snapshot.entries)
    if case == "nonempty-site":
        digest = hashlib.sha256(b"site payload").hexdigest()
        target_entries.append(
            i155.SnapshotEntry(
                "lib/python3.11/site-packages/extra.py",
                "regular",
                plan.owner_uid,
                0o644,
                1,
                12,
                digest,
                "",
            )
        )
        site_entries.append(
            replace(target_entries[-1], path="extra.py")
        )
    elif case == "pip":
        target_entries.append(
            i155.SnapshotEntry(
                "bin/pip",
                "regular",
                plan.owner_uid,
                0o755,
                1,
                3,
                hashlib.sha256(b"pip").hexdigest(),
                "",
            )
        )
    else:
        relative = "pyvenv.cfg" if case == "cfg" else "bin/python"
        index = next(
            index
            for index, entry in enumerate(target_entries)
            if entry.path == relative
        )
        if case == "cfg":
            replacement = b"wrong cfg"
            target_entries[index] = replace(
                target_entries[index],
                size=len(replacement),
                sha256=hashlib.sha256(replacement).hexdigest(),
            )
            evidence = replace(
                evidence,
                cfg=replace(
                    evidence.cfg,
                    size=len(replacement),
                    sha256=hashlib.sha256(replacement).hexdigest(),
                ),
            )
        else:
            replacement_sha = hashlib.sha256(b"wrong interpreter").hexdigest()
            target_entries[index] = replace(
                target_entries[index],
                sha256=replacement_sha,
            )
            evidence = replace(
                evidence,
                interpreter=replace(
                    evidence.interpreter,
                    sha256=replacement_sha,
                ),
            )
    target_snapshot = i155.build_directory_snapshot(
        tuple(sorted(target_entries, key=lambda entry: entry.path))
    )
    site_snapshot = i155.build_directory_snapshot(
        tuple(sorted(site_entries, key=lambda entry: entry.path))
    )
    artifact = replace(
        artifact,
        target=replace(
            artifact.target,
            sha256=target_snapshot.snapshot_sha256,
        ),
        site=replace(
            artifact.site,
            sha256=site_snapshot.snapshot_sha256,
        ),
        target_snapshot=target_snapshot,
        site_snapshot=site_snapshot,
    )
    artifact_raw = i155.creation_snapshot_artifact_bytes(artifact, plan)
    evidence = replace(
        evidence,
        target=artifact.target,
        site=artifact.site,
        target_snapshot=target_snapshot,
        site_snapshot=site_snapshot,
        snapshot_artifact_sha256=hashlib.sha256(artifact_raw).hexdigest(),
    )
    receipt_raw = i155.creation_receipt_bytes(evidence, plan)
    drifted = i155.CreationEvidenceBundle(
        artifact,
        artifact_raw,
        evidence,
        receipt_raw,
    )
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("bundle claims validation attempted an effect")

    with monkeypatch.context() as patcher:
        patcher.setattr(builtins, "open", forbidden)
        for name in (
            "stat",
            "lstat",
            "open",
            "mkdir",
            "write",
            "unlink",
            "rmdir",
        ):
            patcher.setattr(os, name, forbidden)
        patcher.setattr(subprocess, "run", forbidden)
        patcher.setattr(subprocess, "Popen", forbidden)
        patcher.setattr(venv, "EnvBuilder", forbidden)
        assert i155.validate_creation_snapshot_artifact_raw(
            artifact_raw,
            artifact,
            plan,
        )
        assert i155.validate_creation_evidence(evidence, plan)
        assert i155.validate_creation_receipt(receipt_raw, evidence, plan)
        with pytest.raises(i155.I155ContractError):
            i155.validate_creation_evidence_bundle(drifted, plan)
    assert calls == []


def test_b2_attempt_bool_id_stale_and_resealed_refuse() -> None:
    plan = i155.build_attempt_plan()
    drifted = replace(plan, attempt_id=True)
    with pytest.raises(i155.I155ContractError):
        i155.validate_attempt_plan(drifted)
    resealed = replace(drifted, plan_sha256=i155._attempt_sha256(drifted))
    with pytest.raises(i155.I155ContractError):
        i155.validate_attempt_plan(resealed)


def _creation_drift(
    evidence: i155.CreationEvidence,
    field: str,
) -> i155.CreationEvidence:
    if field == "schema_bool":
        return replace(evidence, schema=True)
    if field == "attempt_bool":
        return replace(evidence, attempt_id=True)
    if field == "pyvenv_home":
        return replace(
            evidence,
            pyvenv=replace(
                evidence.pyvenv,
                home="/home/kevin/miniconda3/envs/main",
            ),
        )
    node_name, node_field, value = {
        "directory_nlink": ("target", "nlink", 1),
        "regular_nlink": ("interpreter", "nlink", 2),
        "node_kind": ("target", "kind", "regular"),
        "node_path": ("cfg", "path", f"{evidence.target.path}/other.cfg"),
        "node_type": ("site", None, object()),
        "node_mode": ("target", "mode", 0o755),
        "node_uid": ("target", "uid", evidence.target.uid + 1),
        "node_hash": ("cfg", "sha256", "A" * 64),
    }[field]
    if node_field is None:
        return replace(evidence, **{node_name: value})
    node = replace(getattr(evidence, node_name), **{node_field: value})
    return replace(evidence, **{node_name: node})


@pytest.mark.parametrize(
    "field",
    (
        "schema_bool",
        "attempt_bool",
        "pyvenv_home",
        "directory_nlink",
        "regular_nlink",
        "node_kind",
        "node_path",
        "node_type",
        "node_mode",
        "node_uid",
        "node_hash",
    ),
)
def test_b2_creation_evidence_tamper_refuses_without_effects(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
) -> None:
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("B2 tamper validation attempted an effect")

    plan = i155.build_attempt_plan()
    drifted = _creation_drift(_valid_creation_evidence(plan), field)
    with monkeypatch.context() as patcher:
        patcher.setattr(builtins, "open", forbidden)
        for name in ("stat", "lstat", "open", "mkdir"):
            patcher.setattr(os, name, forbidden)
        patcher.setattr(subprocess, "run", forbidden)
        patcher.setattr(subprocess, "Popen", forbidden)
        patcher.setattr(venv, "EnvBuilder", forbidden)
        with pytest.raises(i155.I155ContractError):
            i155.validate_creation_evidence(drifted, plan)
    assert calls == []


def test_b2_creation_receipt_byte_and_binding_drift_refuse() -> None:
    plan = i155.build_attempt_plan()
    evidence = _valid_creation_evidence(plan)
    raw = i155.creation_receipt_bytes(evidence, plan)
    byte_drift = raw.replace(b'"schema":1', b'"schema":2', 1)
    with pytest.raises(i155.I155ContractError):
        i155.validate_creation_receipt(byte_drift, evidence, plan)
    other = replace(evidence, cfg=replace(evidence.cfg, size=129))
    with pytest.raises(i155.I155ContractError, match="receipt binding"):
        i155.validate_creation_receipt(raw, other, plan)


def _failure_evidence(
    plan: i155.AttemptPlan,
    *,
    created: bool,
    removed: bool,
    absent: bool,
    complete: bool,
) -> i155.FailureEvidence:
    return i155.FailureEvidence(
        1,
        i155.CONTRACT_ID,
        plan.plan_sha256,
        plan.fresh_plan_sha256,
        1,
        "FAILED",
        True,
        True,
        created,
        removed,
        absent,
        complete,
        "venv.creation.failed",
        hashlib.sha256(b"RuntimeError").hexdigest(),
        False,
        False,
        False,
        False,
    )


@pytest.mark.parametrize(
    "created,removed",
    ((False, False), (True, True)),
)
def test_b2_failure_receipt_clean_roundtrip_is_pure_and_accepted(
    monkeypatch: pytest.MonkeyPatch,
    created: bool,
    removed: bool,
) -> None:
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("B2 failure receipt attempted an effect")

    plan = i155.build_attempt_plan()
    evidence = _failure_evidence(
        plan,
        created=created,
        removed=removed,
        absent=True,
        complete=True,
    )
    with monkeypatch.context() as patcher:
        patcher.setattr(builtins, "open", forbidden)
        for name in ("stat", "lstat", "open", "mkdir"):
            patcher.setattr(os, name, forbidden)
        patcher.setattr(subprocess, "run", forbidden)
        patcher.setattr(subprocess, "Popen", forbidden)
        patcher.setattr(venv, "EnvBuilder", forbidden)
        raw = i155.failure_receipt_bytes(evidence, plan)
        assert i155.validate_failure_receipt(raw, evidence, plan) is True
        assert i155.validate_failure_acceptance(evidence, plan) is True
    assert calls == []
    assert i155._load_canonical_json(raw) == i155._failure_projection(evidence)
    assert evidence.state == "FAILED"
    assert not hasattr(evidence, "flags")
    with pytest.raises(FrozenInstanceError):
        evidence.state = "CREATED"


def test_b2_dirty_failure_receipt_is_honest_but_not_accepted() -> None:
    plan = i155.build_attempt_plan()
    evidence = _failure_evidence(
        plan,
        created=True,
        removed=False,
        absent=False,
        complete=False,
    )
    raw = i155.failure_receipt_bytes(evidence, plan)
    assert i155.validate_failure_receipt(raw, evidence, plan) is True
    with pytest.raises(i155.I155ContractError, match="cleanup incomplete"):
        i155.validate_failure_acceptance(evidence, plan)


@pytest.mark.parametrize(
    "changes",
    (
        {"schema": True},
        {"attempt_id": True},
        {"state": "CREATED"},
        {"attempt_consumed": False},
        {"no_retry": False},
        {"target_created": False, "target_removed": True},
        {"target_created": True, "target_removed": False, "target_absent": True},
        {"target_absent": False, "cleanup_complete": True},
        {"reason_code": "Unsafe Reason"},
        {"error_class_sha256": "A" * 64},
        {"package_install_executed": True},
        {"network_access_used": True},
        {"process_executed": True},
        {"adb_executed": True},
    ),
)
def test_b2_failure_evidence_tamper_refuses(changes: dict[str, object]) -> None:
    plan = i155.build_attempt_plan()
    evidence = _failure_evidence(
        plan,
        created=False,
        removed=False,
        absent=True,
        complete=True,
    )
    with pytest.raises(i155.I155ContractError):
        i155.validate_failure_evidence(replace(evidence, **changes), plan)


def test_b2_failure_receipt_raw_drift_refuses() -> None:
    plan = i155.build_attempt_plan()
    evidence = _failure_evidence(
        plan,
        created=False,
        removed=False,
        absent=True,
        complete=True,
    )
    raw = i155.failure_receipt_bytes(evidence, plan)
    drifted = raw.replace(b'"state":"FAILED"', b'"state":"FAILEE"', 1)
    with pytest.raises(i155.I155ContractError):
        i155.validate_failure_receipt(drifted, evidence, plan)


def _snapshot_entry(
    path: str,
    kind: str = "dir",
    *,
    mode: int | None = None,
    sha256: str | None = None,
    target: str = "",
) -> i155.SnapshotEntry:
    expected_mode = 0o755 if kind == "dir" else 0o644
    if kind == "symlink":
        expected_mode = 0o777
    return i155.SnapshotEntry(
        path,
        kind,
        1000,
        expected_mode if mode is None else mode,
        2 if kind == "dir" else 1,
        0 if kind != "regular" else 1,
        (
            hashlib.sha256(path.encode("utf-8")).hexdigest()
            if kind == "regular" and sha256 is None
            else sha256 or ""
        ),
        target,
    )


def _reseal_snapshot(
    entries: tuple[i155.SnapshotEntry, ...],
) -> i155.DirectorySnapshot:
    regular_bytes = sum(item.size for item in entries if item.kind == "regular")
    value = i155.DirectorySnapshot(entries, len(entries), regular_bytes, "0" * 64)
    return replace(value, snapshot_sha256=i155._snapshot_sha256(value))


def test_b2_snapshot_topology_and_relative_directory_symlink_are_pure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("snapshot validation attempted an effect")

    snapshot = i155.build_directory_snapshot(
        (
            _snapshot_entry("lib"),
            _snapshot_entry("lib/pkg"),
            _snapshot_entry("lib64", "symlink", target="lib"),
        )
    )
    with monkeypatch.context() as patcher:
        patcher.setattr(builtins, "open", forbidden)
        for name in ("stat", "lstat", "open", "mkdir"):
            patcher.setattr(os, name, forbidden)
        patcher.setattr(subprocess, "run", forbidden)
        patcher.setattr(subprocess, "Popen", forbidden)
        patcher.setattr(venv, "EnvBuilder", forbidden)
        assert i155.validate_directory_snapshot(snapshot) is True
    assert calls == []
    assert tuple(item.path for item in snapshot.entries) == (
        "lib",
        "lib/pkg",
        "lib64",
    )


@pytest.mark.parametrize(
    "entries",
    (
        (_snapshot_entry("missing/leaf", "regular"),),
        (
            _snapshot_entry("parent", "regular"),
            _snapshot_entry("parent/leaf", "regular"),
        ),
        (
            _snapshot_entry("lib"),
            _snapshot_entry("parent", "symlink", target="lib"),
            _snapshot_entry("parent/leaf", "regular"),
        ),
        (_snapshot_entry("/absolute"),),
        (_snapshot_entry("a/../escape"),),
        (_snapshot_entry("bad\x1fpath"),),
        (_snapshot_entry("\ud800"),),
        (_snapshot_entry("dir", mode=0o777),),
        (_snapshot_entry("file", "regular", mode=0o666),),
        (_snapshot_entry("link", "symlink", mode=0o755, target="lib"),),
        (_snapshot_entry("dir", sha256="1" * 64),),
        (_snapshot_entry("file", "regular", target="dir"),),
        (_snapshot_entry("link", "symlink", sha256="1" * 64, target="lib"),),
        (_snapshot_entry("link", "symlink", target="missing"),),
        (
            _snapshot_entry("file", "regular"),
            _snapshot_entry("link", "symlink", target="file"),
        ),
        (_snapshot_entry("link", "symlink", target="/absolute"),),
        (_snapshot_entry("link", "symlink", target="../escape"),),
        (_snapshot_entry("z"), _snapshot_entry("a")),
        (_snapshot_entry("same"), _snapshot_entry("same")),
    ),
)
def test_b2_snapshot_topology_and_payload_tamper_refuses(
    entries: tuple[i155.SnapshotEntry, ...],
) -> None:
    snapshot = _reseal_snapshot(entries)
    with pytest.raises(i155.I155ContractError):
        i155.validate_directory_snapshot(snapshot)


@pytest.mark.parametrize(
    "entries",
    (
        (
            _snapshot_entry("a"),
            _snapshot_entry("a/b"),
            _snapshot_entry("a/b/link", "symlink", target=".."),
        ),
        (
            _snapshot_entry("a"),
            _snapshot_entry("a/link", "symlink", target="../b"),
            _snapshot_entry("b"),
            _snapshot_entry("b/link", "symlink", target="../a"),
        ),
    ),
)
def test_b2_snapshot_directory_link_cycle_refuses(
    entries: tuple[i155.SnapshotEntry, ...],
) -> None:
    snapshot = _reseal_snapshot(entries)
    with pytest.raises(i155.I155ContractError, match="directory cycle"):
        i155.validate_directory_snapshot(snapshot)


def _long_snapshot_link_chain(*, close_cycle: bool) -> tuple[i155.SnapshotEntry, ...]:
    entries = []
    for index in range(1200):
        name = f"d{index:04d}"
        entries.append(_snapshot_entry(name))
        if index < 1199:
            entries.append(
                _snapshot_entry(
                    f"{name}/link",
                    "symlink",
                    target=f"../d{index + 1:04d}",
                )
            )
    if close_cycle:
        entries.append(
            _snapshot_entry("d1199/link", "symlink", target="../d0000")
        )
    return tuple(entries)


def test_b2_snapshot_long_acyclic_graph_avoids_python_recursion() -> None:
    entries = _long_snapshot_link_chain(close_cycle=False)
    assert len(entries) == 2399
    snapshot = i155.build_directory_snapshot(entries)
    assert i155.validate_directory_snapshot(snapshot) is True


def test_b2_snapshot_long_graph_cycle_refuses_iteratively() -> None:
    entries = _long_snapshot_link_chain(close_cycle=True)
    assert len(entries) == 2400
    snapshot = _reseal_snapshot(entries)
    with pytest.raises(i155.I155ContractError, match="directory cycle"):
        i155.validate_directory_snapshot(snapshot)


def test_b2_snapshot_caps_exact_and_combined_boundary_is_pure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert i155.MAX_SNAPSHOT_ENTRIES == 4096
    assert i155.MAX_SNAPSHOT_DEPTH == 16
    assert i155.MAX_SNAPSHOT_PATH_BYTES == 1024 * 1024
    assert i155.MAX_SNAPSHOT_REGULAR_BYTES == 128 * 1024 * 1024
    assert i155.MAX_STRING_BYTES == 4096
    entries = tuple(
        _snapshot_entry(f"d{index:04d}") for index in range(4095)
    ) + (
        replace(
            _snapshot_entry("zfile", "regular"),
            size=i155.MAX_SNAPSHOT_REGULAR_BYTES,
        ),
    )
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("snapshot cap validation attempted an effect")

    with monkeypatch.context() as patcher:
        patcher.setattr(builtins, "open", forbidden)
        for name in ("stat", "lstat", "open", "mkdir"):
            patcher.setattr(os, name, forbidden)
        patcher.setattr(subprocess, "run", forbidden)
        patcher.setattr(subprocess, "Popen", forbidden)
        patcher.setattr(venv, "EnvBuilder", forbidden)
        snapshot = i155.build_directory_snapshot(entries)
        assert i155.validate_directory_snapshot(snapshot) is True
    assert calls == []
    assert snapshot.entry_count == i155.MAX_SNAPSHOT_ENTRIES
    assert snapshot.regular_bytes == i155.MAX_SNAPSHOT_REGULAR_BYTES


def test_b2_snapshot_entry_count_cap_plus_one_refuses() -> None:
    entries = tuple(
        _snapshot_entry(f"d{index:04d}") for index in range(4097)
    )
    with pytest.raises(i155.I155ContractError):
        i155.validate_directory_snapshot(_reseal_snapshot(entries))


def test_b2_snapshot_regular_bytes_cap_plus_one_refuses() -> None:
    entry = replace(
        _snapshot_entry("file", "regular"),
        size=i155.MAX_SNAPSHOT_REGULAR_BYTES + 1,
    )
    with pytest.raises(i155.I155ContractError):
        i155.validate_directory_snapshot(_reseal_snapshot((entry,)))


def test_b2_snapshot_depth_exact_and_plus_one() -> None:
    entries = tuple(
        _snapshot_entry("/".join(("a",) * depth))
        for depth in range(1, 17)
    )
    snapshot = i155.build_directory_snapshot(entries)
    assert i155.validate_directory_snapshot(snapshot) is True
    too_deep = entries + (_snapshot_entry("/".join(("a",) * 17)),)
    with pytest.raises(i155.I155ContractError, match="snapshot depth"):
        i155.validate_directory_snapshot(_reseal_snapshot(too_deep))


def test_b2_snapshot_aggregate_entry_path_bytes_exact_and_plus_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("snapshot path cap attempted an effect")

    exact_names = tuple(
        f"d{index:03d}" + "x" * 4092 for index in range(256)
    )
    assert max(len(name.encode()) for name in exact_names) == 4096
    assert sum(len(name.encode()) for name in exact_names) == 1024 * 1024
    with monkeypatch.context() as patcher:
        patcher.setattr(builtins, "open", forbidden)
        for name in ("stat", "lstat", "open", "mkdir"):
            patcher.setattr(os, name, forbidden)
        patcher.setattr(subprocess, "run", forbidden)
        patcher.setattr(subprocess, "Popen", forbidden)
        patcher.setattr(venv, "EnvBuilder", forbidden)
        exact = i155.build_directory_snapshot(
            tuple(_snapshot_entry(name) for name in exact_names)
        )
        assert i155.validate_directory_snapshot(exact) is True
    assert calls == []
    plus_names = exact_names + ("z",)
    with pytest.raises(i155.I155ContractError, match="snapshot path bytes"):
        i155.validate_directory_snapshot(
            _reseal_snapshot(tuple(_snapshot_entry(name) for name in plus_names))
        )


def test_b2_snapshot_symlink_target_counts_in_path_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    production_cap = i155.MAX_SNAPSHOT_PATH_BYTES
    assert production_cap == 1024 * 1024
    entries = (
        _snapshot_entry("lib"),
        _snapshot_entry("lib64", "symlink", target="lib"),
    )
    with monkeypatch.context() as patcher:
        patcher.setattr(i155, "MAX_SNAPSHOT_PATH_BYTES", 11)
        exact = i155.build_directory_snapshot(entries)
        assert i155.validate_directory_snapshot(exact) is True
        patcher.setattr(i155, "MAX_SNAPSHOT_PATH_BYTES", 10)
        with pytest.raises(i155.I155ContractError, match="snapshot path bytes"):
            i155.validate_directory_snapshot(exact)
    assert i155.MAX_SNAPSHOT_PATH_BYTES == production_cap


@pytest.mark.parametrize(
    "field,value",
    (
        ("entries", [_snapshot_entry("file", "regular")]),
        ("entry_count", True),
        ("entry_count", -1),
        ("entry_count", 2),
        ("regular_bytes", True),
        ("regular_bytes", -1),
        ("regular_bytes", 2),
        ("snapshot_sha256", 1),
        ("snapshot_sha256", "bad"),
        ("snapshot_sha256", "1" * 64),
    ),
)
def test_b2_snapshot_envelope_shapes_refuse_without_effects(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
) -> None:
    snapshot = i155.build_directory_snapshot(
        (_snapshot_entry("file", "regular"),)
    )
    drifted = replace(snapshot, **{field: value})
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("snapshot envelope validation attempted an effect")

    with monkeypatch.context() as patcher:
        patcher.setattr(builtins, "open", forbidden)
        for name in ("stat", "lstat", "open", "mkdir"):
            patcher.setattr(os, name, forbidden)
        patcher.setattr(subprocess, "run", forbidden)
        patcher.setattr(subprocess, "Popen", forbidden)
        patcher.setattr(venv, "EnvBuilder", forbidden)
        with pytest.raises(i155.I155ContractError):
            i155.validate_directory_snapshot(drifted)
    assert calls == []


@pytest.mark.parametrize(
    "field,value",
    (
        ("path", 1),
        ("kind", 1),
        ("kind", "socket"),
        ("uid", True),
        ("uid", -1),
        ("mode", True),
        ("mode", -1),
        ("mode", 0o1000),
        ("nlink", True),
        ("nlink", -1),
        ("size", True),
        ("size", -1),
        ("sha256", 1),
        ("target", 1),
    ),
)
def test_b2_snapshot_entry_metadata_shapes_refuse(
    field: str,
    value: object,
) -> None:
    entry = replace(_snapshot_entry("dir"), **{field: value})
    snapshot = _reseal_snapshot((entry,))
    with pytest.raises(i155.I155ContractError):
        i155.validate_directory_snapshot(snapshot)


def test_b2_snapshot_entry_object_and_builder_non_tuple_refuse() -> None:
    with pytest.raises(i155.I155ContractError):
        i155.validate_directory_snapshot(object())
    snapshot = i155.DirectorySnapshot((object(),), 1, 0, "0" * 64)
    with pytest.raises(i155.I155ContractError):
        i155.validate_directory_snapshot(snapshot)
    with pytest.raises(i155.I155ContractError):
        i155.build_directory_snapshot([])


def test_b2_creation_snapshot_owner_drift_refuses_after_reseal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = i155.build_attempt_plan()
    evidence = _valid_creation_evidence(plan)
    entries = list(evidence.target_snapshot.entries)
    entries[0] = replace(entries[0], uid=1001)
    drifted_snapshot = i155.build_directory_snapshot(tuple(entries))
    drifted = replace(
        evidence,
        target_snapshot=drifted_snapshot,
        target=replace(
            evidence.target,
            sha256=drifted_snapshot.snapshot_sha256,
        ),
    )
    assert drifted.target.sha256 == drifted.target_snapshot.snapshot_sha256
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("snapshot owner validation attempted an effect")

    with monkeypatch.context() as patcher:
        patcher.setattr(builtins, "open", forbidden)
        for name in ("stat", "lstat", "open", "mkdir"):
            patcher.setattr(os, name, forbidden)
        patcher.setattr(subprocess, "run", forbidden)
        patcher.setattr(subprocess, "Popen", forbidden)
        patcher.setattr(venv, "EnvBuilder", forbidden)
        with pytest.raises(i155.I155ContractError, match="snapshot owner"):
            i155.validate_creation_evidence(drifted, plan)
    assert calls == []


@pytest.mark.parametrize("payload", (None, b"bounded scanner payload"))
def test_b2_fd_snapshot_scanner_empty_or_regular_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    payload: bytes | None,
) -> None:
    root = tmp_path / ("empty" if payload is None else "regular")
    root.mkdir(mode=0o700)
    expected_entries = ()
    if payload is not None:
        leaf = root / "payload.bin"
        leaf.write_bytes(payload)
        leaf.chmod(0o644)
        leaf_stat = leaf.stat()
        expected_entries = (
            i155.SnapshotEntry(
                "payload.bin",
                "regular",
                leaf_stat.st_uid,
                0o644,
                leaf_stat.st_nlink,
                len(payload),
                hashlib.sha256(payload).hexdigest(),
                "",
            ),
        )
    saved_dup = os.dup
    saved_open = os.open
    saved_read = os.read
    saved_write = os.write
    saved_fstat = os.fstat
    saved_close = os.close
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_state = i155._scanner_node_state(saved_fstat(caller_fd))
    captured = []
    open_coordinates = []
    read_bytes = 0
    write_calls = 0
    process_calls = []

    def tracked_dup(fd):
        value = saved_dup(fd)
        captured.append(value)
        return value

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        assert dir_fd is not None
        assert not os.path.isabs(path)
        value = saved_open(path, flags, mode, dir_fd=dir_fd)
        captured.append(value)
        open_coordinates.append((path, flags, dir_fd))
        return value

    def tracked_read(fd, count):
        nonlocal read_bytes
        value = saved_read(fd, count)
        read_bytes += len(value)
        return value

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("snapshot scanner attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(i155.os, "read", tracked_read)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            actual = i155.scan_directory_snapshot(caller_fd, os.getuid())
        expected = i155.build_directory_snapshot(expected_entries)
        assert actual == expected
        assert i155._scanner_node_state(saved_fstat(caller_fd)) == caller_state
        assert write_calls == 0
        assert process_calls == []
        assert read_bytes == (0 if payload is None else len(payload))
        if payload is None:
            assert open_coordinates == []
        else:
            assert len(open_coordinates) == 1
            path, flags, parent_fd = open_coordinates[0]
            assert path == "payload.bin"
            assert flags & os.O_NOFOLLOW
            assert parent_fd in captured
        for fd in captured:
            with pytest.raises(OSError):
                saved_fstat(fd)
    finally:
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


def test_b2_fd_snapshot_scanner_empty_child_directory_sequence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    child = root / "empty"
    child.mkdir(mode=0o755)
    child_stat = child.stat()
    expected = i155.build_directory_snapshot(
        (
            i155.SnapshotEntry(
                "empty",
                "dir",
                child_stat.st_uid,
                0o755,
                child_stat.st_nlink,
                child_stat.st_size,
                "",
                "",
            ),
        )
    )
    saved_dup = os.dup
    saved_open = os.open
    saved_stat = os.stat
    saved_fstat = os.fstat
    saved_scandir = os.scandir
    saved_close = os.close
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_state = i155._scanner_node_state(saved_fstat(caller_fd))
    captured = []
    events = []
    fd_names = {}
    process_calls = []

    def tracked_dup(fd):
        value = saved_dup(fd)
        captured.append(value)
        fd_names[value] = "root-copy"
        return value

    def tracked_stat(path, *, dir_fd=None, follow_symlinks=True):
        events.append(("lstat", path, dir_fd, follow_symlinks))
        return saved_stat(
            path,
            dir_fd=dir_fd,
            follow_symlinks=follow_symlinks,
        )

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        assert path == "empty"
        assert dir_fd in captured
        value = saved_open(path, flags, mode, dir_fd=dir_fd)
        captured.append(value)
        fd_names[value] = path
        events.append(("open", path, dir_fd, flags))
        return value

    def tracked_fstat(fd):
        if fd in fd_names:
            events.append(("fstat", fd_names[fd], fd, None))
        return saved_fstat(fd)

    def tracked_scandir(fd):
        events.append(("scandir", fd_names[fd], fd, None))
        return saved_scandir(fd)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("directory scanner attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(i155.os, "stat", tracked_stat)
            patcher.setattr(i155.os, "fstat", tracked_fstat)
            patcher.setattr(i155.os, "scandir", tracked_scandir)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            actual = i155.scan_directory_snapshot(caller_fd, os.getuid())
        assert actual == expected
        assert i155._scanner_node_state(saved_fstat(caller_fd)) == caller_state
        assert process_calls == []
        child_events = [event for event in events if event[1] == "empty"]
        assert tuple(event[0] for event in child_events) == (
            "lstat",
            "open",
            "fstat",
            "scandir",
            "fstat",
            "lstat",
        )
        open_event = child_events[1]
        assert open_event[3] & os.O_DIRECTORY
        assert open_event[3] & os.O_NOFOLLOW
        assert child_events[0][3] is False
        assert child_events[-1][3] is False
        for fd in captured:
            with pytest.raises(OSError):
                saved_fstat(fd)
    finally:
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


def test_b2_fd_snapshot_scanner_nested_regular_coordinates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    directory_a = root / "a"
    directory_a.mkdir(mode=0o755)
    directory_b = directory_a / "b"
    directory_b.mkdir(mode=0o755)
    empty = root / "empty"
    empty.mkdir(mode=0o755)
    payloads = {
        "a/b/two.bin": b"nested-two",
        "a/one.bin": b"nested-one",
    }
    for relative, payload in payloads.items():
        leaf = root / relative
        leaf.write_bytes(payload)
        leaf.chmod(0o644)

    def expected_entry(relative: str) -> i155.SnapshotEntry:
        path = root / relative
        value = path.lstat()
        if path.is_dir():
            return i155.SnapshotEntry(
                relative,
                "dir",
                value.st_uid,
                0o755,
                value.st_nlink,
                value.st_size,
                "",
                "",
            )
        payload = payloads[relative]
        return i155.SnapshotEntry(
            relative,
            "regular",
            value.st_uid,
            0o644,
            value.st_nlink,
            len(payload),
            hashlib.sha256(payload).hexdigest(),
            "",
        )

    expected = i155.build_directory_snapshot(
        tuple(
            expected_entry(relative)
            for relative in (
                "a",
                "a/b",
                "a/b/two.bin",
                "a/one.bin",
                "empty",
            )
        )
    )
    saved_dup = os.dup
    saved_open = os.open
    saved_fstat = os.fstat
    saved_close = os.close
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_state = i155._scanner_node_state(saved_fstat(caller_fd))
    captured = []
    fd_relative = {}
    open_log = []
    process_calls = []

    def tracked_dup(fd):
        value = saved_dup(fd)
        captured.append(value)
        fd_relative[value] = ""
        return value

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        assert dir_fd in fd_relative
        assert not os.path.isabs(path)
        value = saved_open(path, flags, mode, dir_fd=dir_fd)
        captured.append(value)
        parent = fd_relative[dir_fd]
        relative = path if not parent else f"{parent}/{path}"
        fd_relative[value] = relative
        open_log.append((path, parent, dir_fd, flags, value))
        return value

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("nested scanner attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            actual = i155.scan_directory_snapshot(caller_fd, os.getuid())
        assert actual == expected
        assert actual.entry_count == 5
        assert actual.regular_bytes == sum(map(len, payloads.values()))
        assert tuple(item.path for item in actual.entries) == (
            "a",
            "a/b",
            "a/b/two.bin",
            "a/one.bin",
            "empty",
        )
        assert i155._snapshot_sha256(actual) == actual.snapshot_sha256
        leaf_opens = {
            relative: (name, parent, parent_fd)
            for name, parent, parent_fd, flags, fd in open_log
            if not flags & os.O_DIRECTORY
            for relative in (name if not parent else f"{parent}/{name}",)
        }
        directory_fds = {
            relative: fd
            for name, parent, parent_fd, flags, fd in open_log
            if flags & os.O_DIRECTORY
            for relative in (name if not parent else f"{parent}/{name}",)
        }
        assert leaf_opens == {
            "a/b/two.bin": ("two.bin", "a/b", directory_fds["a/b"]),
            "a/one.bin": ("one.bin", "a", directory_fds["a"]),
        }
        assert all("/" not in value[0] for value in leaf_opens.values())
        assert i155._scanner_node_state(saved_fstat(caller_fd)) == caller_state
        assert process_calls == []
        for fd in captured:
            with pytest.raises(OSError):
                saved_fstat(fd)
    finally:
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


def test_b2_fd_snapshot_scanner_symlink_success_without_follow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    library = root / "lib"
    library.mkdir(mode=0o755)
    link = root / "lib64"
    link.symlink_to("lib", target_is_directory=True)
    library_before = library.stat()
    link_before = link.lstat()
    list_before = tuple(sorted(item.name for item in root.iterdir()))
    expected = i155.build_directory_snapshot(
        (
            i155.SnapshotEntry(
                "lib",
                "dir",
                library_before.st_uid,
                0o755,
                library_before.st_nlink,
                library_before.st_size,
                "",
                "",
            ),
            i155.SnapshotEntry(
                "lib64",
                "symlink",
                link_before.st_uid,
                0o777,
                link_before.st_nlink,
                link_before.st_size,
                "",
                "lib",
            ),
        )
    )
    saved_dup = os.dup
    saved_open = os.open
    saved_stat = os.stat
    saved_fstat = os.fstat
    saved_read = os.read
    saved_write = os.write
    saved_readlink = os.readlink
    saved_close = os.close
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_state = i155._scanner_node_state(saved_fstat(caller_fd))
    captured = []
    open_log = []
    stat_log = []
    readlink_log = []
    read_calls = 0
    write_calls = 0
    process_calls = []

    def tracked_dup(fd):
        value = saved_dup(fd)
        captured.append(value)
        return value

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        value = saved_open(path, flags, mode, dir_fd=dir_fd)
        captured.append(value)
        open_log.append((path, flags, dir_fd))
        return value

    def tracked_stat(path, *, dir_fd=None, follow_symlinks=True):
        stat_log.append((path, dir_fd, follow_symlinks))
        return saved_stat(
            path,
            dir_fd=dir_fd,
            follow_symlinks=follow_symlinks,
        )

    def tracked_readlink(path, *, dir_fd=None):
        readlink_log.append((path, dir_fd))
        return saved_readlink(path, dir_fd=dir_fd)

    def tracked_read(fd, count):
        nonlocal read_calls
        read_calls += 1
        return saved_read(fd, count)

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("symlink scanner attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(i155.os, "stat", tracked_stat)
            patcher.setattr(i155.os, "readlink", tracked_readlink)
            patcher.setattr(i155.os, "read", tracked_read)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            actual = i155.scan_directory_snapshot(caller_fd, os.getuid())
        assert actual == expected
        assert i155.validate_directory_snapshot(actual) is True
        assert [item[0] for item in open_log].count("lib") == 1
        assert [item[0] for item in open_log].count("lib64") == 0
        assert readlink_log == [("lib64", captured[0])]
        assert stat_log.count(("lib64", captured[0], False)) == 2
        assert read_calls == 0
        assert write_calls == 0
        assert process_calls == []
        assert tuple(sorted(item.name for item in root.iterdir())) == list_before
        assert i155._scanner_node_state(library.stat()) == (
            i155._scanner_node_state(library_before)
        )
        assert i155._scanner_node_state(link.lstat()) == (
            i155._scanner_node_state(link_before)
        )
        assert i155._scanner_node_state(saved_fstat(caller_fd)) == caller_state
        for fd in captured:
            with pytest.raises(OSError):
                saved_fstat(fd)
    finally:
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


@pytest.mark.parametrize("effect", ("after", "before"))
def test_b2_scanner_root_copy_close_failure_is_proven_and_reported(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    effect: str,
) -> None:
    root = tmp_path / effect
    root.mkdir(mode=0o700)
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_write = os.write
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_state = i155._scanner_node_state(saved_fstat(caller_fd))
    internal_fd = -1
    close_calls = 0
    write_calls = 0
    process_calls = []
    close_error = RuntimeError(f"injected root-copy close {effect}")

    def tracked_dup(fd):
        nonlocal internal_fd
        internal_fd = saved_dup(fd)
        return internal_fd

    def fault_close(fd):
        nonlocal close_calls
        if fd != internal_fd:
            return saved_close(fd)
        close_calls += 1
        if effect == "after":
            saved_close(fd)
            raise close_error
        if close_calls == 1:
            raise close_error
        return saved_close(fd)

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("close proof attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "close", fault_close)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(
                i155.I155ContractError,
                match="scanner close root-copy",
            ) as caught:
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        assert caught.value.__cause__ is close_error
        assert close_calls == (1 if effect == "after" else 2)
        with pytest.raises(OSError):
            saved_fstat(internal_fd)
        assert i155._scanner_node_state(saved_fstat(caller_fd)) == caller_state
        assert tuple(root.iterdir()) == ()
        assert write_calls == 0
        assert process_calls == []
    finally:
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


def test_b2_scanner_root_copy_persistent_close_reports_unreleased(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root = tmp_path / "persistent"
    root.mkdir(mode=0o700)
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_write = os.write
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_state = i155._scanner_node_state(saved_fstat(caller_fd))
    internal_fd = -1
    internal_identity = None
    close_calls = 0
    write_calls = 0
    process_calls = []
    first_error = RuntimeError("injected first root-copy close")
    second_error = RuntimeError("injected second root-copy close")

    def tracked_dup(fd):
        nonlocal internal_fd, internal_identity
        internal_fd = saved_dup(fd)
        value = saved_fstat(internal_fd)
        internal_identity = (value.st_dev, value.st_ino)
        return internal_fd

    def fault_close(fd):
        nonlocal close_calls
        if fd != internal_fd:
            return saved_close(fd)
        close_calls += 1
        raise first_error if close_calls == 1 else second_error

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("persistent close attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "close", fault_close)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(
                i155.I155ContractError,
                match="scanner close root-copy unreleased",
            ) as caught:
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        assert caught.value.__cause__ is first_error
        assert close_calls == 2
        value = saved_fstat(internal_fd)
        assert (value.st_dev, value.st_ino) == internal_identity
        assert i155._scanner_node_state(saved_fstat(caller_fd)) == caller_state
        assert tuple(root.iterdir()) == ()
        assert write_calls == 0
        assert process_calls == []
    finally:
        if internal_fd >= 0:
            saved_close(internal_fd)
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(internal_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


def test_b2_scanner_root_copy_retry_after_effect_is_proven_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root = tmp_path / "retry-after-effect"
    root.mkdir(mode=0o700)
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_write = os.write
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_state = i155._scanner_node_state(saved_fstat(caller_fd))
    internal_fd = -1
    close_calls = 0
    write_calls = 0
    process_calls = []
    first_error = RuntimeError("injected first pre-effect close")
    second_error = RuntimeError("injected retry after-effect close")

    def tracked_dup(fd):
        nonlocal internal_fd
        internal_fd = saved_dup(fd)
        return internal_fd

    def fault_close(fd):
        nonlocal close_calls
        if fd != internal_fd:
            return saved_close(fd)
        close_calls += 1
        if close_calls == 1:
            raise first_error
        saved_close(fd)
        raise second_error

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("retry close proof attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "close", fault_close)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(i155.I155ContractError) as caught:
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        assert str(caught.value).endswith("scanner close root-copy")
        assert "unreleased" not in str(caught.value)
        assert "retry" not in str(caught.value)
        assert caught.value.__cause__ is first_error
        assert close_calls == 2
        with pytest.raises(OSError):
            saved_fstat(internal_fd)
        assert i155._scanner_node_state(saved_fstat(caller_fd)) == caller_state
        assert tuple(root.iterdir()) == ()
        assert write_calls == 0
        assert process_calls == []
    finally:
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


def test_b2_scanner_active_and_root_close_failure_composite_is_safe(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root = tmp_path / "active-composite"
    root.mkdir(mode=0o700)
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_write = os.write
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_state = i155._scanner_node_state(saved_fstat(caller_fd))
    internal_fd = -1
    close_calls = 0
    write_calls = 0
    process_calls = []
    scan_error = RuntimeError("attacker scan message /secret/path")
    close_error = RuntimeError("attacker close message fd=123 /secret/path")

    def tracked_dup(fd):
        nonlocal internal_fd
        internal_fd = saved_dup(fd)
        return internal_fd

    def failing_scandir(fd):
        assert fd == internal_fd
        raise scan_error

    def close_after_effect(fd):
        nonlocal close_calls
        if fd != internal_fd:
            return saved_close(fd)
        close_calls += 1
        saved_close(fd)
        raise close_error

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("active composite attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "scandir", failing_scandir)
            patcher.setattr(i155.os, "close", close_after_effect)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(i155.I155ContractError) as caught:
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        expected_hash = hashlib.sha256(b"builtins.RuntimeError").hexdigest()
        assert str(caught.value) == (
            "i155 origin contract refused: scanner active failure; "
            "close count=1/root-copy"
        )
        assert caught.value.__cause__ is scan_error
        assert caught.value.__notes__ == [
            f"root-copy close class_sha256={expected_hash}"
        ]
        safe_text = str(caught.value) + "\n" + "\n".join(
            caught.value.__notes__
        )
        assert "attacker" not in safe_text
        assert "/secret/path" not in safe_text
        assert "fd=123" not in safe_text
        assert close_calls == 1
        with pytest.raises(OSError):
            saved_fstat(internal_fd)
        assert i155._scanner_node_state(saved_fstat(caller_fd)) == caller_state
        assert tuple(root.iterdir()) == ()
        assert write_calls == 0
        assert process_calls == []
    finally:
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


def test_b2_scanner_active_and_persistent_root_close_is_structured(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root = tmp_path / "active-persistent"
    root.mkdir(mode=0o700)
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_write = os.write
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_state = i155._scanner_node_state(saved_fstat(caller_fd))
    internal_fd = -1
    internal_identity = None
    close_calls = 0
    write_calls = 0
    process_calls = []
    scan_error = RuntimeError("attacker active /private/path")
    first_error = RuntimeError("attacker first close fd=55")
    second_error = ValueError("attacker second close /private/path")

    def tracked_dup(fd):
        nonlocal internal_fd, internal_identity
        internal_fd = saved_dup(fd)
        value = saved_fstat(internal_fd)
        internal_identity = (value.st_dev, value.st_ino)
        return internal_fd

    def failing_scandir(fd):
        assert fd == internal_fd
        raise scan_error

    def persistent_close(fd):
        nonlocal close_calls
        if fd != internal_fd:
            return saved_close(fd)
        close_calls += 1
        raise first_error if close_calls == 1 else second_error

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("active persistent attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "scandir", failing_scandir)
            patcher.setattr(i155.os, "close", persistent_close)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(i155.I155ContractError) as caught:
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        expected_hash = hashlib.sha256(b"builtins.RuntimeError").hexdigest()
        assert str(caught.value) == (
            "i155 origin contract refused: scanner active failure; "
            "close count=1/root-copy"
        )
        assert caught.value.__cause__ is scan_error
        assert caught.value.__notes__ == [
            f"root-copy close class_sha256={expected_hash}",
            "root-copy close outcome=unreleased",
        ]
        safe_text = str(caught.value) + "\n" + "\n".join(
            caught.value.__notes__
        )
        assert "attacker" not in safe_text
        assert "/private/path" not in safe_text
        assert "fd=55" not in safe_text
        assert close_calls == 2
        value = saved_fstat(internal_fd)
        assert (value.st_dev, value.st_ino) == internal_identity
        assert i155._scanner_node_state(saved_fstat(caller_fd)) == caller_state
        assert tuple(root.iterdir()) == ()
        assert write_calls == 0
        assert process_calls == []
    finally:
        if internal_fd >= 0:
            saved_close(internal_fd)
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(internal_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


def test_b2_scanner_child_directory_close_after_effect_is_structured(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root = tmp_path / "child-close"
    root.mkdir(mode=0o700)
    child = root / "empty"
    child.mkdir(mode=0o755)
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_write = os.write
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_state = i155._scanner_node_state(saved_fstat(caller_fd))
    internal_fd = -1
    child_fd = -1
    close_calls = 0
    write_calls = 0
    process_calls = []
    close_error = RuntimeError("injected child close after effect")

    def tracked_dup(fd):
        nonlocal internal_fd
        internal_fd = saved_dup(fd)
        return internal_fd

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal child_fd
        child_fd = saved_open(path, flags, mode, dir_fd=dir_fd)
        return child_fd

    def close_after_effect(fd):
        nonlocal close_calls
        if fd != child_fd:
            return saved_close(fd)
        close_calls += 1
        saved_close(fd)
        raise close_error

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("child close proof attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(i155.os, "close", close_after_effect)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(
                i155.I155ContractError,
                match="scanner close child-dir$",
            ) as caught:
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        assert caught.value.__cause__ is close_error
        assert isinstance(caught.value, i155._ScannerCloseError)
        assert caught.value.resource == "child-dir"
        assert caught.value.outcome == "closed"
        expected_hash = hashlib.sha256(b"builtins.RuntimeError").hexdigest()
        assert caught.value.class_sha256 == expected_hash
        assert close_calls == 1
        with pytest.raises(OSError):
            saved_fstat(child_fd)
        with pytest.raises(OSError):
            saved_fstat(internal_fd)
        assert i155._scanner_node_state(saved_fstat(caller_fd)) == caller_state
        assert tuple(item.name for item in root.iterdir()) == ("empty",)
        assert write_calls == 0
        assert process_calls == []
    finally:
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


def test_b2_scanner_regular_leaf_close_after_effect_is_structured(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root = tmp_path / "leaf-close"
    root.mkdir(mode=0o700)
    leaf = root / "payload.bin"
    payload = b"verified before close failure"
    leaf.write_bytes(payload)
    leaf.chmod(0o644)
    leaf_before = leaf.stat()
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_read = os.read
    saved_write = os.write
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_state = i155._scanner_node_state(saved_fstat(caller_fd))
    internal_fd = -1
    leaf_fd = -1
    close_calls = 0
    read_lengths = []
    write_calls = 0
    process_calls = []
    close_error = RuntimeError("injected regular close after effect")

    def tracked_dup(fd):
        nonlocal internal_fd
        internal_fd = saved_dup(fd)
        return internal_fd

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal leaf_fd
        leaf_fd = saved_open(path, flags, mode, dir_fd=dir_fd)
        return leaf_fd

    def tracked_read(fd, count):
        value = saved_read(fd, count)
        if fd == leaf_fd:
            read_lengths.append(len(value))
        return value

    def close_after_effect(fd):
        nonlocal close_calls
        if fd != leaf_fd:
            return saved_close(fd)
        close_calls += 1
        saved_close(fd)
        raise close_error

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("regular close proof attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(i155.os, "read", tracked_read)
            patcher.setattr(i155.os, "close", close_after_effect)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(
                i155.I155ContractError,
                match="scanner close regular-leaf$",
            ) as caught:
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        assert isinstance(caught.value, i155._ScannerCloseError)
        assert caught.value.resource == "regular-leaf"
        assert caught.value.outcome == "closed"
        expected_hash = hashlib.sha256(b"builtins.RuntimeError").hexdigest()
        assert caught.value.class_sha256 == expected_hash
        assert caught.value.__cause__ is close_error
        assert close_calls == 1
        assert read_lengths == [len(payload), 0]
        with pytest.raises(OSError):
            saved_fstat(leaf_fd)
        with pytest.raises(OSError):
            saved_fstat(internal_fd)
        assert i155._scanner_node_state(saved_fstat(caller_fd)) == caller_state
        assert leaf.read_bytes() == payload
        assert i155._scanner_node_state(leaf.stat()) == (
            i155._scanner_node_state(leaf_before)
        )
        assert write_calls == 0
        assert process_calls == []
    finally:
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


@pytest.mark.parametrize("resource", ("child-dir", "regular-leaf"))
def test_b2_scanner_owned_close_pre_effect_retry_success_is_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    resource: str,
) -> None:
    root = tmp_path / resource
    root.mkdir(mode=0o700)
    if resource == "child-dir":
        owned_path = root / "empty"
        owned_path.mkdir(mode=0o755)
        payload = None
    else:
        owned_path = root / "payload.bin"
        payload = b"retry closes only after verified EOF"
        owned_path.write_bytes(payload)
        owned_path.chmod(0o644)
    owned_before = owned_path.lstat()
    list_before = tuple(sorted(item.name for item in root.iterdir()))
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_write = os.write
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_state = i155._scanner_node_state(saved_fstat(caller_fd))
    internal_fd = -1
    owned_fd = -1
    close_calls = 0
    write_calls = 0
    process_calls = []
    first_error = RuntimeError(f"injected {resource} first close")

    def tracked_dup(fd):
        nonlocal internal_fd
        internal_fd = saved_dup(fd)
        return internal_fd

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal owned_fd
        owned_fd = saved_open(path, flags, mode, dir_fd=dir_fd)
        return owned_fd

    def close_pre_effect_once(fd):
        nonlocal close_calls
        if fd != owned_fd:
            return saved_close(fd)
        close_calls += 1
        if close_calls == 1:
            raise first_error
        return saved_close(fd)

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("owned retry close attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(i155.os, "close", close_pre_effect_once)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(i155.I155ContractError) as caught:
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        assert isinstance(caught.value, i155._ScannerCloseError)
        assert caught.value.resource == resource
        assert caught.value.outcome == "closed"
        expected_hash = hashlib.sha256(b"builtins.RuntimeError").hexdigest()
        assert caught.value.class_sha256 == expected_hash
        assert caught.value.__cause__ is first_error
        assert close_calls == 2
        with pytest.raises(OSError):
            saved_fstat(owned_fd)
        with pytest.raises(OSError):
            saved_fstat(internal_fd)
        assert i155._scanner_node_state(saved_fstat(caller_fd)) == caller_state
        assert tuple(sorted(item.name for item in root.iterdir())) == list_before
        assert i155._scanner_node_state(owned_path.lstat()) == (
            i155._scanner_node_state(owned_before)
        )
        if payload is not None:
            assert owned_path.read_bytes() == payload
        assert write_calls == 0
        assert process_calls == []
    finally:
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


@pytest.mark.parametrize("resource", ("child-dir", "regular-leaf"))
def test_b2_scanner_owned_close_persistent_reports_exact_unreleased(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    resource: str,
) -> None:
    root = tmp_path / f"persistent-{resource}"
    root.mkdir(mode=0o700)
    if resource == "child-dir":
        owned_path = root / "empty"
        owned_path.mkdir(mode=0o755)
        payload = None
    else:
        owned_path = root / "payload.bin"
        payload = b"persistent regular leaf bytes"
        owned_path.write_bytes(payload)
        owned_path.chmod(0o644)
    owned_before = owned_path.lstat()
    list_before = tuple(sorted(item.name for item in root.iterdir()))
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_write = os.write
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_state = i155._scanner_node_state(saved_fstat(caller_fd))
    internal_fd = -1
    owned_fd = -1
    owned_identity = None
    close_calls = 0
    write_calls = 0
    process_calls = []
    first_error = RuntimeError("attacker first /private/path fd=61")
    second_error = ValueError("attacker second /private/path fd=62")

    def tracked_dup(fd):
        nonlocal internal_fd
        internal_fd = saved_dup(fd)
        return internal_fd

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal owned_fd, owned_identity
        owned_fd = saved_open(path, flags, mode, dir_fd=dir_fd)
        value = saved_fstat(owned_fd)
        owned_identity = (value.st_dev, value.st_ino)
        return owned_fd

    def persistent_close(fd):
        nonlocal close_calls
        if fd != owned_fd:
            return saved_close(fd)
        close_calls += 1
        raise first_error if close_calls == 1 else second_error

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("owned persistent close attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(i155.os, "close", persistent_close)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(i155.I155ContractError) as caught:
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        assert isinstance(caught.value, i155._ScannerCloseError)
        assert str(caught.value).endswith(
            f"scanner close {resource} unreleased"
        )
        assert caught.value.resource == resource
        assert caught.value.outcome == "unreleased"
        expected_hash = hashlib.sha256(b"builtins.RuntimeError").hexdigest()
        assert caught.value.class_sha256 == expected_hash
        assert caught.value.__cause__ is first_error
        safe_text = "|".join(
            (
                str(caught.value),
                caught.value.resource,
                caught.value.outcome,
                caught.value.class_sha256,
            )
        )
        assert "attacker" not in safe_text
        assert "/private/path" not in safe_text
        assert "fd=61" not in safe_text
        assert "fd=62" not in safe_text
        assert close_calls == 2
        value = saved_fstat(owned_fd)
        assert (value.st_dev, value.st_ino) == owned_identity
        with pytest.raises(OSError):
            saved_fstat(internal_fd)
        assert i155._scanner_node_state(saved_fstat(caller_fd)) == caller_state
        assert tuple(sorted(item.name for item in root.iterdir())) == list_before
        assert i155._scanner_node_state(owned_path.lstat()) == (
            i155._scanner_node_state(owned_before)
        )
        if payload is not None:
            assert owned_path.read_bytes() == payload
        assert write_calls == 0
        assert process_calls == []
    finally:
        if owned_fd >= 0:
            saved_close(owned_fd)
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(owned_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


@pytest.mark.parametrize("resource", ("child-dir", "regular-leaf"))
def test_b2_scanner_local_active_and_close_after_effect_is_safe(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    resource: str,
) -> None:
    root = tmp_path / f"active-{resource}"
    root.mkdir(mode=0o700)
    if resource == "child-dir":
        owned_path = root / "empty"
        owned_path.mkdir(mode=0o755)
        payload = None
    else:
        owned_path = root / "payload.bin"
        payload = b"local active regular bytes"
        owned_path.write_bytes(payload)
        owned_path.chmod(0o644)
    owned_before = owned_path.lstat()
    list_before = tuple(sorted(item.name for item in root.iterdir()))
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_scandir = os.scandir
    saved_read = os.read
    saved_write = os.write
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_state = i155._scanner_node_state(saved_fstat(caller_fd))
    internal_fd = -1
    owned_fd = -1
    close_calls = 0
    write_calls = 0
    process_calls = []
    body_error = RuntimeError("attacker body /private/path fd=71")
    close_error = RuntimeError("attacker close /private/path fd=72")

    def tracked_dup(fd):
        nonlocal internal_fd
        internal_fd = saved_dup(fd)
        return internal_fd

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal owned_fd
        owned_fd = saved_open(path, flags, mode, dir_fd=dir_fd)
        return owned_fd

    def failing_scandir(fd):
        if resource == "child-dir" and fd == owned_fd:
            raise body_error
        return saved_scandir(fd)

    def failing_read(fd, count):
        if resource == "regular-leaf" and fd == owned_fd:
            raise body_error
        return saved_read(fd, count)

    def close_after_effect(fd):
        nonlocal close_calls
        if fd != owned_fd:
            return saved_close(fd)
        close_calls += 1
        saved_close(fd)
        raise close_error

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("local active composite attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(i155.os, "scandir", failing_scandir)
            patcher.setattr(i155.os, "read", failing_read)
            patcher.setattr(i155.os, "close", close_after_effect)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(i155.I155ContractError) as caught:
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        expected_hash = hashlib.sha256(b"builtins.RuntimeError").hexdigest()
        assert str(caught.value) == (
            "i155 origin contract refused: scanner active failure; "
            f"close count=1/{resource}"
        )
        assert caught.value.__cause__ is body_error
        assert caught.value.__notes__ == [
            f"{resource} close class_sha256={expected_hash}"
        ]
        safe_text = str(caught.value) + "\n" + "\n".join(
            caught.value.__notes__
        )
        assert "attacker" not in safe_text
        assert "/private/path" not in safe_text
        assert "fd=71" not in safe_text
        assert "fd=72" not in safe_text
        assert close_calls == 1
        with pytest.raises(OSError):
            saved_fstat(owned_fd)
        with pytest.raises(OSError):
            saved_fstat(internal_fd)
        assert i155._scanner_node_state(saved_fstat(caller_fd)) == caller_state
        assert tuple(sorted(item.name for item in root.iterdir())) == list_before
        assert i155._scanner_node_state(owned_path.lstat()) == (
            i155._scanner_node_state(owned_before)
        )
        if payload is not None:
            assert owned_path.read_bytes() == payload
        assert write_calls == 0
        assert process_calls == []
    finally:
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


@pytest.mark.parametrize("resource", ("child-dir", "regular-leaf"))
def test_b2_scanner_local_active_and_persistent_close_is_safe(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    resource: str,
) -> None:
    root = tmp_path / f"active-persistent-{resource}"
    root.mkdir(mode=0o700)
    if resource == "child-dir":
        owned_path = root / "empty"
        owned_path.mkdir(mode=0o755)
        payload = None
    else:
        owned_path = root / "payload.bin"
        payload = b"local active persistent bytes"
        owned_path.write_bytes(payload)
        owned_path.chmod(0o644)
    owned_before = owned_path.lstat()
    list_before = tuple(sorted(item.name for item in root.iterdir()))
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_scandir = os.scandir
    saved_read = os.read
    saved_write = os.write
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_state = i155._scanner_node_state(saved_fstat(caller_fd))
    internal_fd = -1
    owned_fd = -1
    owned_identity = None
    close_calls = 0
    write_calls = 0
    process_calls = []
    body_error = RuntimeError("attacker body /private/path fd=81")
    first_error = RuntimeError("attacker first close /private/path fd=82")
    second_error = ValueError("attacker second close /private/path fd=83")

    def tracked_dup(fd):
        nonlocal internal_fd
        internal_fd = saved_dup(fd)
        return internal_fd

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal owned_fd, owned_identity
        owned_fd = saved_open(path, flags, mode, dir_fd=dir_fd)
        value = saved_fstat(owned_fd)
        owned_identity = (value.st_dev, value.st_ino)
        return owned_fd

    def failing_scandir(fd):
        if resource == "child-dir" and fd == owned_fd:
            raise body_error
        return saved_scandir(fd)

    def failing_read(fd, count):
        if resource == "regular-leaf" and fd == owned_fd:
            raise body_error
        return saved_read(fd, count)

    def persistent_close(fd):
        nonlocal close_calls
        if fd != owned_fd:
            return saved_close(fd)
        close_calls += 1
        raise first_error if close_calls == 1 else second_error

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("local persistent composite attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(i155.os, "scandir", failing_scandir)
            patcher.setattr(i155.os, "read", failing_read)
            patcher.setattr(i155.os, "close", persistent_close)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(i155.I155ContractError) as caught:
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        expected_hash = hashlib.sha256(b"builtins.RuntimeError").hexdigest()
        assert str(caught.value) == (
            "i155 origin contract refused: scanner active failure; "
            f"close count=1/{resource}"
        )
        assert caught.value.__cause__ is body_error
        assert caught.value.__notes__ == [
            f"{resource} close class_sha256={expected_hash}",
            f"{resource} close outcome=unreleased",
        ]
        safe_text = str(caught.value) + "\n" + "\n".join(
            caught.value.__notes__
        )
        assert "attacker" not in safe_text
        assert "/private/path" not in safe_text
        assert all(f"fd={value}" not in safe_text for value in (81, 82, 83))
        assert close_calls == 2
        value = saved_fstat(owned_fd)
        assert (value.st_dev, value.st_ino) == owned_identity
        with pytest.raises(OSError):
            saved_fstat(internal_fd)
        assert i155._scanner_node_state(saved_fstat(caller_fd)) == caller_state
        assert tuple(sorted(item.name for item in root.iterdir())) == list_before
        assert i155._scanner_node_state(owned_path.lstat()) == (
            i155._scanner_node_state(owned_before)
        )
        if payload is not None:
            assert owned_path.read_bytes() == payload
        assert write_calls == 0
        assert process_calls == []
    finally:
        if owned_fd >= 0:
            saved_close(owned_fd)
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(owned_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


@pytest.mark.parametrize("attack", ("fifo", "escaping-symlink"))
def test_b2_scanner_special_or_escaping_link_refuses_without_follow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    attack: str,
) -> None:
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o700)
    secret = outside / "secret"
    marker = b"outside sentinel bytes"
    secret.write_bytes(marker)
    secret.chmod(0o640)
    if attack == "fifo":
        attacked = root / "owned.pipe"
        os.mkfifo(attacked, 0o600)
        attacked.chmod(0o600)
    else:
        attacked = root / "escape"
        attacked.symlink_to("../outside/secret")
    attacked_before = attacked.lstat()
    secret_before = secret.stat()
    root_list = tuple(sorted(item.name for item in root.iterdir()))
    outside_list = tuple(sorted(item.name for item in outside.iterdir()))
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_stat = os.stat
    saved_readlink = os.readlink
    saved_read = os.read
    saved_write = os.write
    saved_unlink = os.unlink
    saved_rmdir = os.rmdir
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_state = i155._scanner_node_state(saved_fstat(caller_fd))
    internal_fd = -1
    open_calls = []
    read_calls = 0
    write_calls = 0
    unlink_calls = 0
    rmdir_calls = 0
    stat_log = []
    readlink_log = []
    process_calls = []

    def tracked_dup(fd):
        nonlocal internal_fd
        internal_fd = saved_dup(fd)
        return internal_fd

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        open_calls.append((path, flags, dir_fd))
        return saved_open(path, flags, mode, dir_fd=dir_fd)

    def tracked_stat(path, *, dir_fd=None, follow_symlinks=True):
        stat_log.append((path, dir_fd, follow_symlinks))
        return saved_stat(
            path,
            dir_fd=dir_fd,
            follow_symlinks=follow_symlinks,
        )

    def tracked_readlink(path, *, dir_fd=None):
        readlink_log.append((path, dir_fd))
        return saved_readlink(path, dir_fd=dir_fd)

    def tracked_read(fd, count):
        nonlocal read_calls
        read_calls += 1
        return saved_read(fd, count)

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal unlink_calls
        unlink_calls += 1
        return saved_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal rmdir_calls
        rmdir_calls += 1
        return saved_rmdir(path, dir_fd=dir_fd)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("content refusal attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(i155.os, "stat", tracked_stat)
            patcher.setattr(i155.os, "readlink", tracked_readlink)
            patcher.setattr(i155.os, "read", tracked_read)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(i155.os, "unlink", tracked_unlink)
            patcher.setattr(i155.os, "rmdir", tracked_rmdir)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(i155.I155ContractError) as caught:
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        if attack == "fifo":
            assert "unsupported entry" in str(caught.value)
            assert readlink_log == []
            assert stat_log == [("owned.pipe", internal_fd, False)]
        else:
            assert "symlink escape" in str(caught.value)
            assert readlink_log == [("escape", internal_fd)]
            assert stat_log.count(("escape", internal_fd, False)) == 2
        assert open_calls == []
        assert read_calls == 0
        assert write_calls == 0
        assert unlink_calls == 0
        assert rmdir_calls == 0
        assert process_calls == []
        with pytest.raises(OSError):
            saved_fstat(internal_fd)
        assert i155._scanner_node_state(saved_fstat(caller_fd)) == caller_state
        assert tuple(sorted(item.name for item in root.iterdir())) == root_list
        assert tuple(sorted(item.name for item in outside.iterdir())) == outside_list
        assert i155._scanner_node_state(attacked.lstat()) == (
            i155._scanner_node_state(attacked_before)
        )
        assert i155._scanner_node_state(secret.stat()) == (
            i155._scanner_node_state(secret_before)
        )
        assert secret.read_bytes() == marker
    finally:
        saved_close(caller_fd)
        if attacked.exists() or attacked.is_symlink():
            saved_unlink(attacked)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


def test_b2_scanner_regular_open_race_to_symlink_refuses_without_follow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    victim = root / "victim.bin"
    original = b"original victim bytes"
    victim.write_bytes(original)
    victim.chmod(0o640)
    victim_before = victim.stat()
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o700)
    secret = outside / "secret"
    marker = b"outside race sentinel"
    secret.write_bytes(marker)
    secret.chmod(0o600)
    secret_before = secret.stat()
    outside_list = tuple(sorted(item.name for item in outside.iterdir()))
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_rename = os.rename
    saved_symlink = os.symlink
    saved_unlink = os.unlink
    saved_read = os.read
    saved_write = os.write
    saved_rmdir = os.rmdir
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_before = saved_fstat(caller_fd)
    caller_identity = (caller_before.st_dev, caller_before.st_ino)
    internal_fd = -1
    open_attempts = []
    leaf_fds = []
    read_calls = 0
    write_calls = 0
    unlink_calls = 0
    rmdir_calls = 0
    process_calls = []

    def tracked_dup(fd):
        nonlocal internal_fd
        internal_fd = saved_dup(fd)
        return internal_fd

    def racing_open(path, flags, mode=0o777, *, dir_fd=None):
        open_attempts.append((path, flags, dir_fd))
        if path == "victim.bin":
            saved_rename(
                "victim.bin",
                "backup.bin",
                src_dir_fd=dir_fd,
                dst_dir_fd=dir_fd,
            )
            saved_symlink("../outside/secret", "victim.bin", dir_fd=dir_fd)
        value = saved_open(path, flags, mode, dir_fd=dir_fd)
        leaf_fds.append(value)
        return value

    def tracked_read(fd, count):
        nonlocal read_calls
        read_calls += 1
        return saved_read(fd, count)

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal unlink_calls
        unlink_calls += 1
        return saved_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal rmdir_calls
        rmdir_calls += 1
        return saved_rmdir(path, dir_fd=dir_fd)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("regular race attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "open", racing_open)
            patcher.setattr(i155.os, "read", tracked_read)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(i155.os, "unlink", tracked_unlink)
            patcher.setattr(i155.os, "rmdir", tracked_rmdir)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(i155.I155ContractError):
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        assert open_attempts == [
            (
                "victim.bin",
                os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
                internal_fd,
            )
        ]
        assert leaf_fds == []
        assert read_calls == 0
        assert write_calls == 0
        assert unlink_calls == 0
        assert rmdir_calls == 0
        assert process_calls == []
        with pytest.raises(OSError):
            saved_fstat(internal_fd)
        caller_after = saved_fstat(caller_fd)
        assert (caller_after.st_dev, caller_after.st_ino) == caller_identity
        replacement = victim.lstat()
        assert victim.is_symlink()
        assert os.readlink(victim) == "../outside/secret"
        backup = root / "backup.bin"
        backup_stat = backup.stat()
        assert (backup_stat.st_dev, backup_stat.st_ino) == (
            victim_before.st_dev,
            victim_before.st_ino,
        )
        assert backup_stat.st_nlink == victim_before.st_nlink
        assert stat.S_IMODE(backup_stat.st_mode) == 0o640
        assert backup.read_bytes() == original
        assert replacement.st_nlink == 1
        assert tuple(sorted(item.name for item in outside.iterdir())) == outside_list
        assert i155._scanner_node_state(secret.stat()) == (
            i155._scanner_node_state(secret_before)
        )
        assert secret.read_bytes() == marker
    finally:
        saved_unlink("victim.bin", dir_fd=caller_fd)
        saved_rename(
            "backup.bin",
            "victim.bin",
            src_dir_fd=caller_fd,
            dst_dir_fd=caller_fd,
        )
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


def test_b2_scanner_directory_open_race_to_symlink_refuses_without_follow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    victim = root / "victim"
    victim.mkdir(mode=0o750)
    victim_marker = victim / "marker"
    victim_bytes = b"victim directory marker"
    victim_marker.write_bytes(victim_bytes)
    victim_marker.chmod(0o640)
    victim_before = victim.stat()
    victim_marker_before = victim_marker.stat()
    victim_list = tuple(sorted(item.name for item in victim.iterdir()))
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o710)
    outside_marker = outside / "sentinel"
    outside_bytes = b"outside directory sentinel"
    outside_marker.write_bytes(outside_bytes)
    outside_marker.chmod(0o600)
    outside_before = outside.stat()
    outside_marker_before = outside_marker.stat()
    outside_list = tuple(sorted(item.name for item in outside.iterdir()))
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_stat = os.stat
    saved_scandir = os.scandir
    saved_rename = os.rename
    saved_symlink = os.symlink
    saved_readlink = os.readlink
    saved_unlink = os.unlink
    saved_read = os.read
    saved_write = os.write
    saved_rmdir = os.rmdir
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_before = saved_fstat(caller_fd)
    caller_identity = (caller_before.st_dev, caller_before.st_ino)
    internal_fd = -1
    open_attempts = []
    child_fds = []
    scandir_calls = []
    replacement_created = None
    replacement_target = None
    read_calls = 0
    write_calls = 0
    unlink_calls = 0
    rmdir_calls = 0
    process_calls = []

    def tracked_dup(fd):
        nonlocal internal_fd
        internal_fd = saved_dup(fd)
        return internal_fd

    def racing_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal replacement_created, replacement_target
        open_attempts.append((path, flags, dir_fd))
        if path == "victim":
            saved_rename(
                "victim",
                "backup",
                src_dir_fd=dir_fd,
                dst_dir_fd=dir_fd,
            )
            saved_symlink("../outside", "victim", dir_fd=dir_fd)
            replacement_created = saved_stat(
                "victim",
                dir_fd=dir_fd,
                follow_symlinks=False,
            )
            replacement_target = saved_readlink("victim", dir_fd=dir_fd)
        value = saved_open(path, flags, mode, dir_fd=dir_fd)
        child_fds.append(value)
        return value

    def tracked_scandir(fd):
        scandir_calls.append(fd)
        return saved_scandir(fd)

    def tracked_read(fd, count):
        nonlocal read_calls
        read_calls += 1
        return saved_read(fd, count)

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal unlink_calls
        unlink_calls += 1
        return saved_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal rmdir_calls
        rmdir_calls += 1
        return saved_rmdir(path, dir_fd=dir_fd)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("directory race attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "open", racing_open)
            patcher.setattr(i155.os, "scandir", tracked_scandir)
            patcher.setattr(i155.os, "read", tracked_read)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(i155.os, "unlink", tracked_unlink)
            patcher.setattr(i155.os, "rmdir", tracked_rmdir)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(i155.I155ContractError):
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        assert open_attempts == [
            (
                "victim",
                os.O_RDONLY
                | os.O_DIRECTORY
                | os.O_CLOEXEC
                | os.O_NOFOLLOW,
                internal_fd,
            )
        ]
        assert child_fds == []
        assert scandir_calls == [internal_fd]
        assert read_calls == 0
        assert write_calls == 0
        assert unlink_calls == 0
        assert rmdir_calls == 0
        assert process_calls == []
        with pytest.raises(OSError):
            saved_fstat(internal_fd)
        caller_after = saved_fstat(caller_fd)
        assert (caller_after.st_dev, caller_after.st_ino) == caller_identity
        replacement_after = victim.lstat()
        assert stat.S_ISLNK(replacement_after.st_mode)
        assert i155._scanner_node_state(replacement_after) == (
            i155._scanner_node_state(replacement_created)
        )
        assert os.readlink(victim) == replacement_target == "../outside"
        backup = root / "backup"
        backup_after = backup.stat()
        assert (backup_after.st_dev, backup_after.st_ino) == (
            victim_before.st_dev,
            victim_before.st_ino,
        )
        assert backup_after.st_nlink == victim_before.st_nlink
        assert stat.S_IMODE(backup_after.st_mode) == 0o750
        assert tuple(sorted(item.name for item in backup.iterdir())) == victim_list
        backup_marker = backup / "marker"
        assert i155._scanner_node_state(backup_marker.stat()) == (
            i155._scanner_node_state(victim_marker_before)
        )
        assert backup_marker.read_bytes() == victim_bytes
        assert tuple(sorted(item.name for item in outside.iterdir())) == outside_list
        outside_after = outside.stat()
        assert (outside_after.st_dev, outside_after.st_ino) == (
            outside_before.st_dev,
            outside_before.st_ino,
        )
        assert outside_after.st_nlink == outside_before.st_nlink
        assert stat.S_IMODE(outside_after.st_mode) == 0o710
        assert i155._scanner_node_state(outside_marker.stat()) == (
            i155._scanner_node_state(outside_marker_before)
        )
        assert outside_marker.read_bytes() == outside_bytes
    finally:
        saved_unlink("victim", dir_fd=caller_fd)
        saved_rename(
            "backup",
            "victim",
            src_dir_fd=caller_fd,
            dst_dir_fd=caller_fd,
        )
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


def test_b2_scanner_regular_post_open_metadata_drift_refuses(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    victim = root / "victim.bin"
    payload = b"post-open metadata drift"
    victim.write_bytes(payload)
    victim.chmod(0o644)
    victim_before = victim.stat()
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_read = os.read
    saved_write = os.write
    saved_unlink = os.unlink
    saved_rmdir = os.rmdir
    saved_chmod = os.chmod
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_before = saved_fstat(caller_fd)
    caller_identity = (caller_before.st_dev, caller_before.st_ino)
    internal_fd = -1
    leaf_fd = -1
    open_attempts = []
    read_log = []
    drift_applied = False
    write_calls = 0
    unlink_calls = 0
    rmdir_calls = 0
    process_calls = []

    def tracked_dup(fd):
        nonlocal internal_fd
        internal_fd = saved_dup(fd)
        return internal_fd

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal leaf_fd
        open_attempts.append((path, flags, dir_fd))
        leaf_fd = saved_open(path, flags, mode, dir_fd=dir_fd)
        return leaf_fd

    def drifting_read(fd, count):
        nonlocal drift_applied
        value = saved_read(fd, count)
        read_log.append((fd, count, value))
        if value and not drift_applied:
            saved_chmod("victim.bin", 0o600, dir_fd=internal_fd)
            drift_applied = True
        return value

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal unlink_calls
        unlink_calls += 1
        return saved_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal rmdir_calls
        rmdir_calls += 1
        return saved_rmdir(path, dir_fd=dir_fd)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("regular drift attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(i155.os, "read", drifting_read)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(i155.os, "unlink", tracked_unlink)
            patcher.setattr(i155.os, "rmdir", tracked_rmdir)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(i155.I155ContractError) as caught:
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        assert "regular stability" in str(caught.value)
        assert open_attempts == [
            (
                "victim.bin",
                os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
                internal_fd,
            )
        ]
        assert [(fd, count) for fd, count, _ in read_log] == [
            (leaf_fd, len(payload) + 1),
            (leaf_fd, 1),
        ]
        assert b"".join(value for _, _, value in read_log) == payload
        assert [len(value) for _, _, value in read_log] == [len(payload), 0]
        assert drift_applied is True
        assert write_calls == 0
        assert unlink_calls == 0
        assert rmdir_calls == 0
        assert process_calls == []
        with pytest.raises(OSError):
            saved_fstat(leaf_fd)
        with pytest.raises(OSError):
            saved_fstat(internal_fd)
        caller_after = saved_fstat(caller_fd)
        assert (caller_after.st_dev, caller_after.st_ino) == caller_identity
        victim_after = victim.stat()
        assert (victim_after.st_dev, victim_after.st_ino) == (
            victim_before.st_dev,
            victim_before.st_ino,
        )
        assert victim_after.st_nlink == victim_before.st_nlink
        assert stat.S_IMODE(victim_after.st_mode) == 0o600
        assert victim.read_bytes() == payload
    finally:
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


def test_b2_scanner_directory_post_open_metadata_drift_refuses(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    child = root / "child"
    child.mkdir(mode=0o755)
    child_before = child.stat()
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_scandir = os.scandir
    saved_fchmod = os.fchmod
    saved_read = os.read
    saved_write = os.write
    saved_unlink = os.unlink
    saved_rmdir = os.rmdir
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_before = saved_fstat(caller_fd)
    internal_fd = -1
    child_fd = -1
    open_attempts = []
    scandir_calls = []
    read_calls = 0
    write_calls = 0
    unlink_calls = 0
    rmdir_calls = 0
    process_calls = []

    def tracked_dup(fd):
        nonlocal internal_fd
        internal_fd = saved_dup(fd)
        return internal_fd

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal child_fd
        open_attempts.append((path, flags, dir_fd))
        child_fd = saved_open(path, flags, mode, dir_fd=dir_fd)
        return child_fd

    class DriftingScandir:
        def __init__(self, fd):
            self.fd = fd
            self.iterator = saved_scandir(fd)

        def __enter__(self):
            return self.iterator.__enter__()

        def __exit__(self, exc_type, exc_value, traceback):
            result = self.iterator.__exit__(exc_type, exc_value, traceback)
            if self.fd == child_fd:
                saved_fchmod(child_fd, 0o700)
            return result

    def tracked_scandir(fd):
        scandir_calls.append(fd)
        return DriftingScandir(fd)

    def tracked_read(fd, count):
        nonlocal read_calls
        read_calls += 1
        return saved_read(fd, count)

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal unlink_calls
        unlink_calls += 1
        return saved_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal rmdir_calls
        rmdir_calls += 1
        return saved_rmdir(path, dir_fd=dir_fd)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("directory drift attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(i155.os, "scandir", tracked_scandir)
            patcher.setattr(i155.os, "read", tracked_read)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(i155.os, "unlink", tracked_unlink)
            patcher.setattr(i155.os, "rmdir", tracked_rmdir)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(i155.I155ContractError) as caught:
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        assert "directory stability" in str(caught.value)
        assert open_attempts == [
            (
                "child",
                os.O_RDONLY
                | os.O_DIRECTORY
                | os.O_CLOEXEC
                | os.O_NOFOLLOW,
                internal_fd,
            )
        ]
        assert scandir_calls == [internal_fd, child_fd]
        assert read_calls == 0
        assert write_calls == 0
        assert unlink_calls == 0
        assert rmdir_calls == 0
        assert process_calls == []
        with pytest.raises(OSError):
            saved_fstat(child_fd)
        with pytest.raises(OSError):
            saved_fstat(internal_fd)
        assert i155._scanner_node_state(saved_fstat(caller_fd)) == (
            i155._scanner_node_state(caller_before)
        )
        child_after = child.stat()
        assert (child_after.st_dev, child_after.st_ino) == (
            child_before.st_dev,
            child_before.st_ino,
        )
        assert child_after.st_nlink == child_before.st_nlink
        assert stat.S_IMODE(child_after.st_mode) == 0o700
        assert tuple(child.iterdir()) == ()
    finally:
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


def test_b2_scanner_symlink_post_readlink_replacement_refuses_without_follow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    library = root / "lib"
    library.mkdir(mode=0o755)
    link = root / "lib64"
    link.symlink_to("lib")
    link_before = link.lstat()
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o710)
    outside_marker = outside / "sentinel"
    outside_bytes = b"outside link replacement sentinel"
    outside_marker.write_bytes(outside_bytes)
    outside_marker.chmod(0o600)
    outside_before = outside.stat()
    outside_marker_before = outside_marker.stat()
    outside_list = tuple(sorted(item.name for item in outside.iterdir()))
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_stat = os.stat
    saved_scandir = os.scandir
    saved_readlink = os.readlink
    saved_rename = os.rename
    saved_symlink = os.symlink
    saved_unlink = os.unlink
    saved_read = os.read
    saved_write = os.write
    saved_rmdir = os.rmdir
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_before = saved_fstat(caller_fd)
    caller_identity = (caller_before.st_dev, caller_before.st_ino)
    internal_fd = -1
    library_fd = -1
    open_attempts = []
    scandir_calls = []
    readlink_calls = []
    replacement_created = None
    read_calls = 0
    write_calls = 0
    unlink_calls = 0
    rmdir_calls = 0
    process_calls = []

    def tracked_dup(fd):
        nonlocal internal_fd
        internal_fd = saved_dup(fd)
        return internal_fd

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal library_fd
        open_attempts.append((path, flags, dir_fd))
        library_fd = saved_open(path, flags, mode, dir_fd=dir_fd)
        return library_fd

    def tracked_scandir(fd):
        scandir_calls.append(fd)
        return saved_scandir(fd)

    def replacing_readlink(path, *, dir_fd=None):
        nonlocal replacement_created
        readlink_calls.append((path, dir_fd))
        target = saved_readlink(path, dir_fd=dir_fd)
        if path == "lib64":
            saved_rename(
                "lib64",
                "lib64.backup",
                src_dir_fd=dir_fd,
                dst_dir_fd=dir_fd,
            )
            saved_symlink("../outside", "lib64", dir_fd=dir_fd)
            replacement_created = saved_stat(
                "lib64",
                dir_fd=dir_fd,
                follow_symlinks=False,
            )
        return target

    def tracked_read(fd, count):
        nonlocal read_calls
        read_calls += 1
        return saved_read(fd, count)

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal unlink_calls
        unlink_calls += 1
        return saved_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal rmdir_calls
        rmdir_calls += 1
        return saved_rmdir(path, dir_fd=dir_fd)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("symlink replacement attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(i155.os, "scandir", tracked_scandir)
            patcher.setattr(i155.os, "readlink", replacing_readlink)
            patcher.setattr(i155.os, "read", tracked_read)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(i155.os, "unlink", tracked_unlink)
            patcher.setattr(i155.os, "rmdir", tracked_rmdir)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(i155.I155ContractError) as caught:
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        assert "symlink stability" in str(caught.value)
        assert open_attempts == [
            (
                "lib",
                os.O_RDONLY
                | os.O_DIRECTORY
                | os.O_CLOEXEC
                | os.O_NOFOLLOW,
                internal_fd,
            )
        ]
        assert scandir_calls == [internal_fd, library_fd]
        assert readlink_calls == [("lib64", internal_fd)]
        assert read_calls == 0
        assert write_calls == 0
        assert unlink_calls == 0
        assert rmdir_calls == 0
        assert process_calls == []
        with pytest.raises(OSError):
            saved_fstat(library_fd)
        with pytest.raises(OSError):
            saved_fstat(internal_fd)
        caller_after = saved_fstat(caller_fd)
        assert (caller_after.st_dev, caller_after.st_ino) == caller_identity
        replacement_after = link.lstat()
        assert i155._scanner_node_state(replacement_after) == (
            i155._scanner_node_state(replacement_created)
        )
        assert os.readlink(link) == "../outside"
        backup = root / "lib64.backup"
        backup_after = backup.lstat()
        assert (backup_after.st_dev, backup_after.st_ino) == (
            link_before.st_dev,
            link_before.st_ino,
        )
        assert stat.S_IMODE(backup_after.st_mode) == (
            stat.S_IMODE(link_before.st_mode)
        )
        assert backup_after.st_nlink == link_before.st_nlink
        assert os.readlink(backup) == "lib"
        assert tuple(sorted(item.name for item in outside.iterdir())) == outside_list
        outside_after = outside.stat()
        assert (outside_after.st_dev, outside_after.st_ino) == (
            outside_before.st_dev,
            outside_before.st_ino,
        )
        assert outside_after.st_nlink == outside_before.st_nlink
        assert stat.S_IMODE(outside_after.st_mode) == 0o710
        assert i155._scanner_node_state(outside_marker.stat()) == (
            i155._scanner_node_state(outside_marker_before)
        )
        assert outside_marker.read_bytes() == outside_bytes
    finally:
        saved_unlink("lib64", dir_fd=caller_fd)
        saved_rename(
            "lib64.backup",
            "lib64",
            src_dir_fd=caller_fd,
            dst_dir_fd=caller_fd,
        )
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


def test_b2_scanner_root_post_scan_metadata_drift_refuses(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_scandir = os.scandir
    saved_fchmod = os.fchmod
    saved_read = os.read
    saved_write = os.write
    saved_unlink = os.unlink
    saved_rmdir = os.rmdir
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_before = saved_fstat(caller_fd)
    caller_identity = (caller_before.st_dev, caller_before.st_ino)
    internal_fd = -1
    scandir_calls = []
    read_calls = 0
    write_calls = 0
    unlink_calls = 0
    rmdir_calls = 0
    process_calls = []

    def tracked_dup(fd):
        nonlocal internal_fd
        internal_fd = saved_dup(fd)
        return internal_fd

    class DriftingRootScandir:
        def __init__(self, fd):
            self.fd = fd
            self.iterator = saved_scandir(fd)

        def __enter__(self):
            return self.iterator.__enter__()

        def __exit__(self, exc_type, exc_value, traceback):
            result = self.iterator.__exit__(exc_type, exc_value, traceback)
            saved_fchmod(self.fd, 0o755)
            return result

    def tracked_scandir(fd):
        scandir_calls.append(fd)
        return DriftingRootScandir(fd)

    def tracked_read(fd, count):
        nonlocal read_calls
        read_calls += 1
        return saved_read(fd, count)

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal unlink_calls
        unlink_calls += 1
        return saved_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal rmdir_calls
        rmdir_calls += 1
        return saved_rmdir(path, dir_fd=dir_fd)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("root drift attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "scandir", tracked_scandir)
            patcher.setattr(i155.os, "read", tracked_read)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(i155.os, "unlink", tracked_unlink)
            patcher.setattr(i155.os, "rmdir", tracked_rmdir)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(i155.I155ContractError) as caught:
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        assert "root stability" in str(caught.value)
        assert scandir_calls == [internal_fd]
        assert read_calls == 0
        assert write_calls == 0
        assert unlink_calls == 0
        assert rmdir_calls == 0
        assert process_calls == []
        with pytest.raises(OSError):
            saved_fstat(internal_fd)
        caller_after = saved_fstat(caller_fd)
        assert (caller_after.st_dev, caller_after.st_ino) == caller_identity
        assert caller_after.st_nlink == caller_before.st_nlink
        assert stat.S_IMODE(caller_after.st_mode) == 0o755
        assert tuple(root.iterdir()) == ()
    finally:
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)


@pytest.mark.parametrize(
    "case",
    ("entries", "path-bytes", "depth", "regular-bytes"),
)
def test_b2_scanner_enforces_actual_caps_before_unsafe_next_effect(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    case: str,
) -> None:
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    cap_name = ""
    cap_value = 0
    if case == "entries":
        (root / "a").write_bytes(b"a")
        (root / "b").write_bytes(b"b")
        cap_name = "MAX_SNAPSHOT_ENTRIES"
        cap_value = 1
    elif case == "path-bytes":
        (root / "long").write_bytes(b"x")
        cap_name = "MAX_SNAPSHOT_PATH_BYTES"
        cap_value = 3
    elif case == "depth":
        (root / "a").mkdir(mode=0o755)
        (root / "a" / "b").write_bytes(b"x")
        cap_name = "MAX_SNAPSHOT_DEPTH"
        cap_value = 1
    else:
        (root / "a").write_bytes(b"one")
        (root / "b").write_bytes(b"two")
        cap_name = "MAX_SNAPSHOT_REGULAR_BYTES"
        cap_value = 5
    for path in root.rglob("*"):
        if path.is_file():
            path.chmod(0o640)
    locked_paths = (root, *tuple(sorted(root.rglob("*"))))
    locked_states = {
        path.relative_to(tmp_path).as_posix(): i155._scanner_node_state(
            path.lstat()
        )
        for path in locked_paths
    }
    locked_bytes = {
        path.relative_to(tmp_path).as_posix(): path.read_bytes()
        for path in locked_paths
        if path.is_file()
    }
    saved_dup = os.dup
    saved_open = os.open
    saved_close = os.close
    saved_fstat = os.fstat
    saved_stat = os.stat
    saved_read = os.read
    saved_write = os.write
    saved_unlink = os.unlink
    saved_rmdir = os.rmdir
    caller_fd = saved_open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    caller_before = saved_fstat(caller_fd)
    scanner_fds = []
    stat_calls = []
    open_attempts = []
    read_log = []
    write_calls = 0
    unlink_calls = 0
    rmdir_calls = 0
    process_calls = []

    def tracked_dup(fd):
        value = saved_dup(fd)
        scanner_fds.append(value)
        return value

    def tracked_stat(path, *, dir_fd=None, follow_symlinks=True):
        stat_calls.append((path, dir_fd, follow_symlinks))
        return saved_stat(
            path,
            dir_fd=dir_fd,
            follow_symlinks=follow_symlinks,
        )

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        open_attempts.append((path, flags, dir_fd))
        value = saved_open(path, flags, mode, dir_fd=dir_fd)
        scanner_fds.append(value)
        return value

    def tracked_read(fd, count):
        value = saved_read(fd, count)
        read_log.append((fd, count, value))
        return value

    def tracked_write(fd, value):
        nonlocal write_calls
        write_calls += 1
        return saved_write(fd, value)

    def tracked_unlink(path, *, dir_fd=None):
        nonlocal unlink_calls
        unlink_calls += 1
        return saved_unlink(path, dir_fd=dir_fd)

    def tracked_rmdir(path, *, dir_fd=None):
        nonlocal rmdir_calls
        rmdir_calls += 1
        return saved_rmdir(path, dir_fd=dir_fd)

    def forbidden_process(*args, **kwargs):
        process_calls.append((args, kwargs))
        raise AssertionError("scanner cap test attempted a process")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(i155, cap_name, cap_value)
            patcher.setattr(i155.os, "dup", tracked_dup)
            patcher.setattr(i155.os, "stat", tracked_stat)
            patcher.setattr(i155.os, "open", tracked_open)
            patcher.setattr(i155.os, "read", tracked_read)
            patcher.setattr(i155.os, "write", tracked_write)
            patcher.setattr(i155.os, "unlink", tracked_unlink)
            patcher.setattr(i155.os, "rmdir", tracked_rmdir)
            patcher.setattr(subprocess, "run", forbidden_process)
            patcher.setattr(subprocess, "Popen", forbidden_process)
            patcher.setattr(venv, "EnvBuilder", forbidden_process)
            with pytest.raises(i155.I155ContractError):
                i155.scan_directory_snapshot(caller_fd, os.getuid())
        if case in ("entries", "path-bytes"):
            assert stat_calls == []
            assert open_attempts == []
            assert read_log == []
        elif case == "depth":
            assert [attempt[0] for attempt in open_attempts] == ["a"]
            assert all(call[0] != "b" for call in stat_calls)
            assert read_log == []
        else:
            assert [attempt[0] for attempt in open_attempts] == ["a"]
            assert [len(value) for _, _, value in read_log] == [3, 0]
            assert b"".join(value for _, _, value in read_log) == b"one"
        assert write_calls == 0
        assert unlink_calls == 0
        assert rmdir_calls == 0
        assert process_calls == []
        for fd in scanner_fds:
            with pytest.raises(OSError):
                saved_fstat(fd)
        assert i155._scanner_node_state(saved_fstat(caller_fd)) == (
            i155._scanner_node_state(caller_before)
        )
        assert {
            path.relative_to(tmp_path).as_posix(): i155._scanner_node_state(
                path.lstat()
            )
            for path in locked_paths
        } == locked_states
        assert {
            path.relative_to(tmp_path).as_posix(): path.read_bytes()
            for path in locked_paths
            if path.is_file()
        } == locked_bytes
        assert i155.MAX_SNAPSHOT_ENTRIES == 4096
        assert i155.MAX_SNAPSHOT_PATH_BYTES == 1024 * 1024
        assert i155.MAX_SNAPSHOT_DEPTH == 16
        assert i155.MAX_SNAPSHOT_REGULAR_BYTES == 128 * 1024 * 1024
    finally:
        saved_close(caller_fd)
    with pytest.raises(OSError):
        saved_fstat(caller_fd)
