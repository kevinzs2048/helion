"""One-owner, one-session, exact two-request driver for I138."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, NoReturn

from helion._compiler.qualcomm import resident_gpt2_generation as generation
from helion._compiler.qualcomm import resident_gpt2_text as text
from helion._compiler.qualcomm.device.hexagon_bridge import ChainWindowGuard
from test import qualcomm_e2e_m11_i129_r1r_session_residency_driver as i129
from test import qualcomm_e2e_m11_i136_variable_text_driver as i136
from test import qualcomm_e2e_m11_i137_capacity64_text_driver as i137
from test import qualcomm_e2e_m11_i138_dual_request_contract as contract


REQUEST_COUNT: Final = 2


class I138DualRequestError(RuntimeError):
    pass


def _fail() -> NoReturn:
    raise I138DualRequestError("i138 dual-request session refused") from None


@dataclass(frozen=True, slots=True)
class I138DualRequestCampaign:
    cold_stage: i129.I129ColdStage
    request_1: i137.I137Capacity64RawRequest
    request_2: i136.I136VariableRawRequest
    expected_total_invokes: int
    observed_total_invokes: int
    derived_request_rpcmem_allocation_counts: tuple[int, int]
    expected_total_rpcmem_allocations: int
    derived_total_rpcmem_allocations: int
    persistent_identity_sha256: str
    distinct_request_state_count: int
    live_allocations_after_close: int
    text_session_closed: bool
    topology_verified: bool
    physical_execution_required: bool = True

    @property
    def requests(self) -> tuple[object, object]:
        return (self.request_1, self.request_2)


class I138DualRequestTimedRunner(i137.I137Capacity64TimedRunner):
    """Use I137 timing for request 1 and variable timing for short request 2."""

    def finish_short4_request(
        self,
        result: text.ResidentGPT2TextGenerationResult,
        case: object,
    ) -> tuple[
        i136.I136VariableTextTiming,
        tuple[text.ResidentGPT2TextStreamEvent, ...],
    ]:
        if case is not contract.REQUEST_2_CASE:
            _fail()
        return i136.I136VariableTextTimedRunner.finish_variable_text_request(
            self,
            result,
            contract.REQUEST_2_CASE,
        )


def _derived_request_allocation_count(raw: object) -> int:
    """Derive expected request RPCMEM from invokes plus its state owner."""
    try:
        execution = raw.execution
        invokes = len(execution.invocations)
        states = execution.state_allocation_count
        if type(invokes) is not int or type(states) is not int:
            _fail()
        return invokes + states
    except I138DualRequestError:
        raise
    except BaseException:
        _fail()


def validate_i138_dual_request_campaign(value: object) -> bool:
    try:
        if type(value) is not I138DualRequestCampaign:
            return False
        raw_1 = value.request_1
        raw_2 = value.request_2
        execution_1 = raw_1.execution
        execution_2 = raw_2.execution
        requests = (raw_1, raw_2)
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
        observed_invokes = tuple(
            len(raw.execution.invocations) for raw in requests
        )
        derived_allocations = tuple(
            _derived_request_allocation_count(raw) for raw in requests
        )
        return bool(
            i137.validate_i137_topology(raw_1)
            and i136.validate_variable_topology(
                raw_2,
                expected_first_invoke=(
                    contract.REQUEST_LEDGERS[1].first_resident_invoke
                ),
            )
            and observed_invokes
            == tuple(item.invoke_count for item in contract.REQUEST_LEDGERS)
            and derived_allocations
            == contract.EXPECTED_REQUEST_RPCMEM_ALLOCATIONS
            and execution_1.final_committed_lengths == (64,) * 12
            and execution_2.final_committed_lengths == (4,) * 12
            and execution_1.state_released is True
            and execution_2.state_released is True
            and execution_1.persistent_resources_live is True
            and execution_2.persistent_resources_live is True
            and execution_1.persistent_live_allocations_after_request == 4
            and execution_2.persistent_live_allocations_after_request == 4
            and signatures[0] == signatures[1]
            and signatures[0] == value.persistent_identity_sha256
            and len(signatures[0]) == 64
            and len(state_labels) == REQUEST_COUNT
            and all(len(label) == 64 for label in state_labels)
            and len(session_labels) == 1
            and bool(next(iter(session_labels), ""))
            and value.expected_total_invokes
            == contract.EXPECTED_SESSION_INVOKES
            and value.observed_total_invokes
            == sum(observed_invokes)
            == contract.EXPECTED_SESSION_INVOKES
            and value.derived_request_rpcmem_allocation_counts
            == derived_allocations
            and value.expected_total_rpcmem_allocations
            == contract.EXPECTED_TOTAL_RPCMEM_ALLOCATIONS
            and value.derived_total_rpcmem_allocations
            == contract.PERSISTENT_ALLOCATION_COUNT
            + sum(derived_allocations)
            == contract.EXPECTED_TOTAL_RPCMEM_ALLOCATIONS
            and value.distinct_request_state_count == REQUEST_COUNT
            and value.live_allocations_after_close == 0
            and value.text_session_closed is True
            and value.topology_verified is True
        )
    except BaseException:
        return False


def _cold_stage(
    runner: I138DualRequestTimedRunner,
    start_ns: int,
    end_ns: int,
) -> i129.I129ColdStage:
    return i129.I129ColdStage(
        end_ns - start_ns,
        runner.cold_embedding_allocations,
        runner.cold_embedding_h2d,
        runner.cold_immutable_allocations,
        runner.cold_immutable_h2d,
        runner.cold_final_ln_allocations,
        runner.cold_final_ln_h2d,
        len(runner.context.live_allocation_ids()),
    )


def _run_capacity64(
    session: text.ResidentGPT2TextSession,
    runner: I138DualRequestTimedRunner,
) -> i137.I137Capacity64RawRequest:
    case = contract.REQUEST_1_CASE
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
        timing, events = runner.finish_capacity64_request(result, case)
    except BaseException:
        runner.abort_timed_request()
        raise
    finally:
        guard.close(at_request_id=runner.context.request_event_mark())
    return i137.I137Capacity64RawRequest(
        case,
        result,
        events,
        timing,
        runner.request_execution(guard),
    )


def _run_short4(
    session: text.ResidentGPT2TextSession,
    runner: I138DualRequestTimedRunner,
) -> i136.I136VariableRawRequest:
    case = contract.REQUEST_2_CASE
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
        timing, events = runner.finish_short4_request(result, case)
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


def run_i138_dual_request_campaign(
    model: generation.ResidentGPT2Q8GenerationModel,
    runner: I138DualRequestTimedRunner,
    tokenizer: text.PinnedLocalGPT2Tokenizer,
) -> I138DualRequestCampaign:
    """Run capacity64 then short4 in one exact persistent text owner."""
    if (
        type(runner) is not I138DualRequestTimedRunner
        or runner.context.is_board is not True
    ):
        _fail()
    cold_start = runner._clock_ns()
    session: text.ResidentGPT2TextSession | None = None
    try:
        session = text.ResidentGPT2TextSession(model, runner, tokenizer)
        cold_end = runner._clock_ns()
        if cold_end <= cold_start:
            _fail()
        cold = _cold_stage(runner, cold_start, cold_end)
    except BaseException:
        if session is not None:
            session.close()
        raise

    try:
        raw_1 = _run_capacity64(session, runner)
        raw_2 = _run_short4(session, runner)
    finally:
        session.close()

    requests = (raw_1, raw_2)
    observed_invokes = sum(
        len(raw.execution.invocations) for raw in requests
    )
    derived_allocations = tuple(
        _derived_request_allocation_count(raw) for raw in requests
    )
    signatures = tuple(
        i129._persistent_identity_sha256(raw.execution.invocations)
        for raw in requests
    )
    state_labels = {
        raw.execution.state_allocation_label for raw in requests
    }
    live_after_close = len(runner.context.live_allocation_ids())
    campaign = I138DualRequestCampaign(
        cold,
        raw_1,
        raw_2,
        contract.EXPECTED_SESSION_INVOKES,
        observed_invokes,
        derived_allocations,
        contract.EXPECTED_TOTAL_RPCMEM_ALLOCATIONS,
        contract.PERSISTENT_ALLOCATION_COUNT + sum(derived_allocations),
        signatures[0],
        len(state_labels),
        live_after_close,
        session.closed,
        True,
    )
    if (
        cold.embedding_allocations != 2
        or cold.embedding_h2d_events != 38
        or cold.immutable_allocations != 1
        or cold.immutable_h2d_events != 24
        or cold.final_ln_allocations != 1
        or cold.final_ln_h2d_events != 1
        or cold.live_allocations != contract.PERSISTENT_ALLOCATION_COUNT
        or not validate_i138_dual_request_campaign(campaign)
    ):
        _fail()
    return campaign
