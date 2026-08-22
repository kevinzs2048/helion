"""Physical capacity-128 campaign routed through the production text facade."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, NoReturn

from helion._compiler.qualcomm import resident_gpt2_api as public_api
from helion._compiler.qualcomm import resident_gpt2_generation as generation
from helion._compiler.qualcomm import resident_gpt2_text as text
from helion._compiler.qualcomm.device.hexagon_bridge import ChainWindowGuard
from test import qualcomm_e2e_m11_i129_r1r_session_residency_driver as i129
from test import qualcomm_e2e_m11_i140_capacity128_text_driver as i140
from test import qualcomm_e2e_m11_i141_public_text_contract as contract


PUBLIC_ENTRY_MODULE: Final = contract.PUBLIC_ENTRY_MODULE
PUBLIC_ENTRY_SYMBOL: Final = contract.PUBLIC_ENTRY_SYMBOL


class I141PublicTextError(RuntimeError):
    pass


def _fail() -> NoReturn:
    raise I141PublicTextError("i141 public text facade driver refused") from None


@dataclass(frozen=True, slots=True)
class I141PublicTextCampaign:
    cold_stage: i129.I129ColdStage
    request: i140.I140Capacity128RawRequest
    expected_total_invokes: int
    observed_total_invokes: int
    expected_total_rpcmem_allocations: int
    persistent_identity_sha256: str
    distinct_request_state_count: int
    live_allocations_after_engine_close: int
    engine_closed: bool
    engine_runner_ownership: str
    transport_runner_remained_borrowed: bool
    topology_verified: bool
    public_facade_used: bool
    physical_execution_required: bool = True


def run_i141_public_text_campaign(
    model: generation.ResidentGPT2Q8GenerationModel,
    runner: i140.I140Capacity128TimedRunner,
    tokenizer: text.PinnedLocalGPT2Tokenizer,
) -> I141PublicTextCampaign:
    """Run the exact physical request through ``ResidentGPT2TextEngine``."""

    if (
        type(runner) is not i140.I140Capacity128TimedRunner
        or runner.context.is_board is not True
    ):
        _fail()
    cold_start = runner._clock_ns()
    engine: public_api.ResidentGPT2TextEngine | None = None
    try:
        engine = public_api.ResidentGPT2TextEngine(
            model,
            tokenizer,
            runner=runner,
        )
        cold_end = runner._clock_ns()
        if (
            cold_end <= cold_start
            or engine.runner is not runner
            or engine.runner_ownership != "borrowed"
            or engine.capacity != 128
            or engine.contract_id != contract.PUBLIC_CONTRACT_ID
        ):
            _fail()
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
    except BaseException:
        if engine is not None:
            engine.close()
        raise

    case = contract.CASE
    try:
        guard = ChainWindowGuard()
        guard.open(at_request_id=runner.context.request_event_mark())
        runner.begin_timed_request()
        try:
            result = engine.generate(
                case.prompt,
                max_new_tokens=case.max_new_tokens,
                text_sink=runner.delivery_sink,
                eos_token_id=case.eos_token_id,
            )
            timing, events = runner.finish_capacity128_request(result, case)
        except BaseException:
            runner.abort_timed_request()
            raise
        finally:
            guard.close(at_request_id=runner.context.request_event_mark())
        raw = i140.I140Capacity128RawRequest(
            case,
            result,
            events,
            timing,
            runner.request_execution(guard),
        )
    finally:
        engine.close()

    live_after_close = len(runner.context.live_allocation_ids())
    signature = i129._persistent_identity_sha256(raw.execution.invocations)
    valid = bool(
        i140.validate_i140_topology(raw)
        and len(signature) == 64
        and len(raw.execution.state_allocation_label) == 64
        and bool(raw.execution.session_label)
        and len(raw.execution.invocations) == 1_914
        and engine.closed is True
        and engine.runner is runner
        and engine.runner_ownership == "borrowed"
        and live_after_close == 0
        and cold.embedding_allocations == 2
        and cold.embedding_h2d_events == 38
        and cold.immutable_allocations == 1
        and cold.immutable_h2d_events == 24
        and cold.final_ln_allocations == 1
        and cold.final_ln_h2d_events == 1
        and cold.live_allocations == 4
    )
    if not valid:
        _fail()
    return I141PublicTextCampaign(
        cold,
        raw,
        1_914,
        len(raw.execution.invocations),
        1_919,
        signature,
        1,
        live_after_close,
        True,
        "borrowed",
        True,
        True,
        True,
    )
