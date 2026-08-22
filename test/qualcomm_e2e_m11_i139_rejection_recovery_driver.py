"""Measured I139 success-rejection-rejection-success session driver."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Final, NoReturn

from helion._compiler.qualcomm import resident_gpt2_generation as generation
from helion._compiler.qualcomm import resident_gpt2_text as text
from helion._compiler.qualcomm.device.hexagon_bridge import ChainWindowGuard
from test import qualcomm_e2e_m11_i129_r1r_session_residency_driver as i129
from test import qualcomm_e2e_m11_i136_variable_text_driver as i136
from test import qualcomm_e2e_m11_i139_rejection_recovery_contract as contract


REJECTION_OPS: Final = (
    "buffer_alloc",
    "buffer_copy_h2d",
    "buffer_copy_d2h",
    "invoke_resident",
    "buffer_release",
)


class I139RejectionRecoveryError(RuntimeError):
    pass


def _fail() -> NoReturn:
    raise I139RejectionRecoveryError(
        "i139 rejection-recovery session refused"
    ) from None


@dataclass(frozen=True, slots=True)
class I139AdmissionSnapshot:
    event_mark: int
    transport_sequence: int
    measured_invoke_count: int
    live_allocation_count: int
    live_allocation_set_sha256: str
    persistent_identity_sha256: str
    operation_counts: tuple[tuple[str, int], ...]
    session_active: bool
    session_poisoned: bool
    owner_active: bool
    owner_poisoned: bool
    callback_count: int


@dataclass(frozen=True, slots=True)
class I139RejectionEvidence:
    name: str
    error_type: str
    error_message: str
    before: I139AdmissionSnapshot
    after: I139AdmissionSnapshot
    zero_transport_delta: bool


@dataclass(frozen=True, slots=True)
class I139RejectionRecoveryCampaign:
    cold_stage: i129.I129ColdStage
    request_1: i136.I136VariableRawRequest
    empty_rejection: I139RejectionEvidence
    capacity_rejection: I139RejectionEvidence
    request_4: i136.I136VariableRawRequest
    expected_total_invokes: int
    observed_total_invokes: int
    derived_valid_request_allocations: tuple[int, int]
    expected_total_rpcmem_allocations: int
    derived_total_rpcmem_allocations: int
    persistent_identity_sha256: str
    distinct_request_state_count: int
    live_allocations_after_close: int
    text_session_closed: bool
    topology_verified: bool
    physical_execution_required: bool = True

    @property
    def valid_requests(self) -> tuple[object, object]:
        return (self.request_1, self.request_4)


class I139RejectionRecoveryTimedRunner(i136.I136VariableTextTimedRunner):
    pass


def _live_set_sha256(context: object) -> str:
    values = context.live_allocation_ids()
    if type(values) is not tuple or any(
        type(value) is not str or not value for value in values
    ):
        _fail()
    payload = "\0".join(sorted(values)).encode("utf-8")
    return hashlib.sha256(b"i139-live-allocation-set\0" + payload).hexdigest()


def _snapshot(
    session: text.ResidentGPT2TextSession,
    runner: I139RejectionRecoveryTimedRunner,
    callback_count: int,
) -> I139AdmissionSnapshot:
    context = runner.context
    transport = context.session
    invocations = context.measured_invocations()
    if not invocations:
        _fail()
    identity = i129._persistent_identity_sha256(invocations)
    owner = session._i129_session_model
    sequence = transport._request_id
    if type(sequence) is not int:
        _fail()
    return I139AdmissionSnapshot(
        context.request_event_mark(),
        sequence,
        len(invocations),
        len(context.live_allocation_ids()),
        _live_set_sha256(context),
        identity,
        tuple(
            (name, transport.event_log.count(name)) for name in REJECTION_OPS
        ),
        session.active_request,
        session.poisoned,
        owner.active_request,
        owner.poisoned,
        callback_count,
    )


def _reject_exact(
    name: str,
    session: text.ResidentGPT2TextSession,
    runner: I139RejectionRecoveryTimedRunner,
    *,
    prompt: str,
    max_new_tokens: int,
    expected_error: str,
) -> I139RejectionEvidence:
    callbacks: list[object] = []
    before = _snapshot(session, runner, len(callbacks))
    try:
        session.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            text_sink=callbacks.append,
            eos_token_id=None,
        )
    except text.ResidentGPT2GenerationError as error:
        if str(error) != expected_error:
            _fail()
        error_type = type(error).__name__
        error_message = str(error)
    else:
        _fail()
    after = _snapshot(session, runner, len(callbacks))
    exact = before == after
    evidence = I139RejectionEvidence(
        name,
        error_type,
        error_message,
        before,
        after,
        exact,
    )
    if not validate_rejection_evidence(evidence, expected_error):
        _fail()
    return evidence


def validate_rejection_evidence(
    value: object,
    expected_error: str,
) -> bool:
    try:
        return bool(
            type(value) is I139RejectionEvidence
            and value.error_type == "ResidentGPT2GenerationError"
            and value.error_message == expected_error
            and value.before == value.after
            and value.zero_transport_delta is True
            and value.before.measured_invoke_count == 60
            and value.before.live_allocation_count == 4
            and len(value.before.live_allocation_set_sha256) == 64
            and len(value.before.persistent_identity_sha256) == 64
            and value.before.session_active is False
            and value.before.session_poisoned is False
            and value.before.owner_active is False
            and value.before.owner_poisoned is False
            and value.before.callback_count == 0
            and tuple(name for name, _count in value.before.operation_counts)
            == REJECTION_OPS
        )
    except BaseException:
        return False


def _run_valid(
    session: text.ResidentGPT2TextSession,
    runner: I139RejectionRecoveryTimedRunner,
    case: object,
) -> i136.I136VariableRawRequest:
    guard = ChainWindowGuard()
    guard.open(at_request_id=runner.context.request_event_mark())
    runner.begin_timed_request()
    try:
        result = session.generate(
            case.prompt,
            max_new_tokens=case.max_new_tokens,
            text_sink=runner.delivery_sink,
            eos_token_id=case.eos_token_id,
        )
        timing, events = runner.finish_variable_text_request(result, case)
    except BaseException:
        runner.abort_timed_request()
        raise
    finally:
        guard.close(at_request_id=runner.context.request_event_mark())
    return i136.I136VariableRawRequest(
        case,
        result,
        events,
        timing,
        runner.request_execution(guard),
    )


def _derived_request_allocation_count(raw: object) -> int:
    return len(raw.execution.invocations) + raw.execution.state_allocation_count


def validate_i139_campaign(value: object) -> bool:
    try:
        if type(value) is not I139RejectionRecoveryCampaign:
            return False
        raw_1, raw_4 = value.valid_requests
        requests = (raw_1, raw_4)
        signatures = tuple(
            i129._persistent_identity_sha256(raw.execution.invocations)
            for raw in requests
        )
        state_labels = {
            raw.execution.state_allocation_label for raw in requests
        }
        session_labels = {
            raw.execution.session_label for raw in requests
        }
        allocations = tuple(
            _derived_request_allocation_count(raw) for raw in requests
        )
        return bool(
            i136.validate_variable_topology(raw_1, expected_first_invoke=1)
            and i136.validate_variable_topology(
                raw_4,
                expected_first_invoke=61,
            )
            and validate_rejection_evidence(
                value.empty_rejection,
                contract.EMPTY_ERROR,
            )
            and validate_rejection_evidence(
                value.capacity_rejection,
                contract.OVER_CAPACITY_ERROR,
            )
            and value.empty_rejection.after
            == value.capacity_rejection.before
            and value.empty_rejection.before.persistent_identity_sha256
            == signatures[0]
            and value.capacity_rejection.after.persistent_identity_sha256
            == signatures[1]
            and signatures[0] == signatures[1]
            and signatures[0] == value.persistent_identity_sha256
            and len(state_labels) == 2
            and len(session_labels) == 1
            and bool(next(iter(session_labels), ""))
            and raw_1.execution.final_committed_lengths == (4,) * 12
            and raw_4.execution.final_committed_lengths == (5,) * 12
            and all(raw.execution.state_released for raw in requests)
            and all(raw.execution.persistent_resources_live for raw in requests)
            and all(
                raw.execution.persistent_live_allocations_after_request == 4
                for raw in requests
            )
            and value.expected_total_invokes == 134
            and value.observed_total_invokes == 134
            and allocations == (61, 75)
            and value.derived_valid_request_allocations == allocations
            and value.expected_total_rpcmem_allocations == 140
            and value.derived_total_rpcmem_allocations
            == contract.PERSISTENT_ALLOCATION_COUNT + sum(allocations)
            == 140
            and value.distinct_request_state_count == 2
            and value.live_allocations_after_close == 0
            and value.text_session_closed is True
            and value.topology_verified is True
        )
    except BaseException:
        return False


def run_i139_rejection_recovery_campaign(
    model: generation.ResidentGPT2Q8GenerationModel,
    runner: I139RejectionRecoveryTimedRunner,
    tokenizer: text.PinnedLocalGPT2Tokenizer,
) -> I139RejectionRecoveryCampaign:
    if (
        type(runner) is not I139RejectionRecoveryTimedRunner
        or runner.context.is_board is not True
    ):
        _fail()
    cold_start = runner._clock_ns()
    session: text.ResidentGPT2TextSession | None = None
    try:
        session = text.ResidentGPT2TextSession(model, runner, tokenizer)
        cold_end = runner._clock_ns()
        cold = i129.I129ColdStage(
            cold_end - cold_start,
            runner.cold_embedding_allocations,
            runner.cold_embedding_h2d,
            runner.cold_immutable_allocations,
            runner.cold_immutable_h2d,
            runner.cold_final_ln_allocations,
            runner.cold_final_ln_h2d,
            len(runner.context.live_allocation_ids()),
        )
        raw_1 = _run_valid(session, runner, contract.REQUEST_1_CASE)
        empty = _reject_exact(
            "empty_prompt",
            session,
            runner,
            prompt=contract.EMPTY_PROMPT,
            max_new_tokens=contract.EMPTY_MAX_NEW_TOKENS,
            expected_error=contract.EMPTY_ERROR,
        )
        capacity = _reject_exact(
            "over_capacity_129",
            session,
            runner,
            prompt=contract.OVER_CAPACITY_PROMPT,
            max_new_tokens=contract.OVER_CAPACITY_MAX_NEW_TOKENS,
            expected_error=contract.OVER_CAPACITY_ERROR,
        )
        raw_4 = _run_valid(session, runner, contract.REQUEST_4_CASE)
    finally:
        if session is not None:
            session.close()
    requests = (raw_1, raw_4)
    allocations = tuple(
        _derived_request_allocation_count(raw) for raw in requests
    )
    signatures = tuple(
        i129._persistent_identity_sha256(raw.execution.invocations)
        for raw in requests
    )
    state_labels = {
        raw.execution.state_allocation_label for raw in requests
    }
    campaign = I139RejectionRecoveryCampaign(
        cold,
        raw_1,
        empty,
        capacity,
        raw_4,
        contract.EXPECTED_SESSION_INVOKES,
        sum(len(raw.execution.invocations) for raw in requests),
        allocations,
        contract.EXPECTED_TOTAL_RPCMEM_ALLOCATIONS,
        contract.PERSISTENT_ALLOCATION_COUNT + sum(allocations),
        signatures[0],
        len(state_labels),
        len(runner.context.live_allocation_ids()),
        session.closed,
        True,
    )
    if (
        cold.wall_ns <= 0
        or cold != i129.I129ColdStage(cold.wall_ns, 2, 38, 1, 24, 1, 1, 4)
        or not validate_i139_campaign(campaign)
    ):
        _fail()
    return campaign
