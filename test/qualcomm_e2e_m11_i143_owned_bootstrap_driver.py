"""Exact no-injection production driver for the I143 board campaign."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import NoReturn

from helion._compiler.qualcomm import resident_gpt2_api as public_api
from helion._compiler.qualcomm import resident_gpt2_bootstrap as bootstrap
from helion._compiler.qualcomm.device import hexagon_runner as hr
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    HexagonDeviceContext,
)
from helion._compiler.qualcomm.device_runner import DeviceRunnerCloseReceipt
from helion._compiler.qualcomm.device_runner import DeviceRunnerError
from helion._compiler.qualcomm.device_runner import HexagonDeviceRunner
from helion._compiler.qualcomm.resident_gpt2_text import (
    ResidentGPT2TextGenerationResult,
)
from test import qualcomm_e2e_m11_i143_owned_bootstrap_contract as contract


class I143OwnedBootstrapError(RuntimeError):
    pass


def _fail(reason: str) -> NoReturn:
    raise I143OwnedBootstrapError(
        f"i143 owned bootstrap driver refused: {reason}"
    ) from None


@dataclass(frozen=True, slots=True)
class I143OwnedBootstrapCampaign:
    result: ResidentGPT2TextGenerationResult
    request_event_counts: tuple[tuple[str, int], ...]
    close_receipt: DeviceRunnerCloseReceipt
    ready_fd_baseline: int
    resident_build_id: str
    resident_so_sha256: str
    runner_bin_sha256: str
    runner_root: str
    exact_default_runner_type: bool
    counters_disabled: bool
    runner_owned_by_engine: bool
    board_resident_session: bool
    engine_closed: bool
    repeated_close_same_receipt: bool
    post_close_rejected: bool


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_i143_owned_bootstrap_campaign(
    snapshot_directory: str | Path,
) -> I143OwnedBootstrapCampaign:
    """Call the stable bootstrap exactly with runner omitted, then own close."""

    engine: public_api.ResidentGPT2TextEngine | None = None
    runner: HexagonDeviceRunner | None = None
    result: ResidentGPT2TextGenerationResult | None = None
    event_counts: tuple[tuple[str, int], ...] = ()
    ready_fd_baseline = -1
    resident_build_id = ""
    resident_so_sha256 = ""
    runner_bin_sha256 = ""
    runner_root = ""
    try:
        # This exact call is the I143 subject. Adding `runner=` would turn it
        # back into I142's borrowed transport and invalidate the campaign.
        engine = bootstrap.create_resident_gpt2_text_engine_from_local_snapshot(
            snapshot_directory
        )
        if (
            type(engine) is not public_api.ResidentGPT2TextEngine
            or engine.runner_ownership != "owned"
            or type(engine.runner) is not HexagonDeviceRunner
        ):
            _fail("default runner identity")
        runner = engine.runner
        session = runner._resident_session
        context = runner._resident_context
        if (
            runner.counters is not False
            or runner.workdir_owned is not True
            or type(session) is not hr.ResidentSession
            or type(context) is not HexagonDeviceContext
            or context.is_board is not True
            or session.state is not hr.SessionState.OPEN
        ):
            _fail("production resident transport")
        runner_root = str(runner.root)
        if not runner.root.is_dir() or runner.root.is_symlink():
            _fail("fresh owned root")
        resident_build_id = session.build_id
        resident_so_sha256 = _sha256_file(session.skel_so)
        runner_bin_sha256 = _sha256_file(session.runner_bin)
        ready_fd_baseline = int(session.ready["fd_count"])
        start = session.event_log.mark()
        case = contract.CASE
        result = engine.generate(
            case.prompt,
            max_new_tokens=case.max_new_tokens,
            eos_token_id=case.eos_token_id,
        )
        end = session.event_log.mark()
        event_counts = tuple(
            (name, session.event_log.count(name, start, end))
            for name in session.event_log.distinct_ops()
        )
    finally:
        if engine is not None:
            engine.close()

    if runner is None or result is None:
        _fail("campaign did not construct")
    receipt = runner.close_receipt
    if receipt is None:
        _fail("owned close receipt absent")
    repeated_same = runner.close() is receipt
    try:
        runner._resident_context_for_call()
    except DeviceRunnerError:
        post_close_rejected = True
    else:
        post_close_rejected = False
    close = receipt.as_dict()
    stats = close["resident_session_close_stats"]
    counts = dict(event_counts)
    case = contract.CASE
    valid = bool(
        result.prompt_token_ids == case.prompt_token_ids
        and result.token_result.generated_token_ids
        == case.expected_generated_token_ids
        and tuple(event.raw_bytes.hex() for event in result.events)
        == case.expected_raw_byte_hex
        and tuple(event.text_delta for event in result.events)
        == case.expected_text_deltas
        and result.generated_text == case.expected_generated_text
        and counts.get("invoke_resident") == case.expected_invoke_count
        and counts.get("buffer_alloc") == case.expected_request_allocation_count
        and stats.get("invoke_ok") == case.expected_invoke_count
        and stats.get("invoke_fail") == 0
        and stats.get("rpcmem_alloc") == case.expected_total_allocation_count
        and stats.get("rpcmem_free") == case.expected_total_allocation_count
        and stats.get("domain_open") == stats.get("domain_close") == 1
        and stats.get("fd_count") == ready_fd_baseline
        and close["cleanup_succeeded"] is True
        and close["closed"] is True
        and close["workdir_owned"] is True
        and close["workdir_removed"] is True
        and close["workdir_exists_after_close"] is False
        and close["live_allocations_after_reset"] == []
        and close["resident_session_state"] == "closed"
        and close["resident_process_absent"] is True
        and close["resident_ready_pid"] == 0
        and close["remote_cleanup_claimed"] is False
        and not Path(runner_root).exists()
        and repeated_same
        and post_close_rejected
        and engine.closed is True
    )
    if not valid:
        _fail("result, topology, or owned cleanup evidence")
    return I143OwnedBootstrapCampaign(
        result=result,
        request_event_counts=event_counts,
        close_receipt=receipt,
        ready_fd_baseline=ready_fd_baseline,
        resident_build_id=resident_build_id,
        resident_so_sha256=resident_so_sha256,
        runner_bin_sha256=runner_bin_sha256,
        runner_root=runner_root,
        exact_default_runner_type=True,
        counters_disabled=True,
        runner_owned_by_engine=True,
        board_resident_session=True,
        engine_closed=True,
        repeated_close_same_receipt=repeated_same,
        post_close_rejected=post_close_rejected,
    )
