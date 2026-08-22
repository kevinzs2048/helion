"""Physical one-token driver through the packaged I145 public facade."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import NoReturn

from helion import qualcomm_gpt2 as application
from helion._compiler.qualcomm import resident_gpt2_api as public_api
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
from test import qualcomm_e2e_m11_i145_application_entry_contract as contract


class I145ApplicationEntryError(RuntimeError):
    pass


def _fail(reason: str) -> NoReturn:
    raise I145ApplicationEntryError(
        f"i145 application entry driver refused: {reason}"
    ) from None


@dataclass(frozen=True, slots=True)
class I145ApplicationEntryCampaign:
    result: ResidentGPT2TextGenerationResult
    request_event_counts: tuple[tuple[str, int], ...]
    close_receipt: DeviceRunnerCloseReceipt
    ready_fd_baseline: int
    resident_build_id: str
    resident_so_sha256: str
    runner_bin_sha256: str
    public_module: str
    public_factory: str
    application_contract_id: str
    exact_default_runner_type: bool
    counters_disabled: bool
    runner_owned_by_engine: bool
    board_resident_session: bool
    engine_closed: bool
    repeated_close_same_receipt: bool
    post_close_rejected: bool


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_i145_application_entry_campaign(
    snapshot_directory: str | Path,
) -> I145ApplicationEntryCampaign:
    """Run the NEW public facade on board with no runner injection."""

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
        engine = application.create_resident_gpt2_text_engine_from_local_snapshot(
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
        and counts == {
            "buffer_alloc": 100,
            "buffer_copy_d2h": 1,
            "buffer_copy_h2d": 12,
            "buffer_release": 100,
            "invoke_resident": 99,
        }
        and stats.get("invoke_ok") == 99
        and stats.get("invoke_fail") == 0
        and stats.get("rpcmem_alloc") == stats.get("rpcmem_free") == 104
        and stats.get("domain_open") == stats.get("domain_close") == 1
        and stats.get("fd_count") == ready_fd_baseline == 7
        and close["cleanup_succeeded"] is True
        and close["closed"] is True
        and close["workdir_owned"] is True
        and close["workdir_removed"] is True
        and close["workdir_exists_after_close"] is False
        and close["live_allocations_before_reset"] == []
        and close["live_allocations_after_reset"] == []
        and close["resident_session_present"] is True
        and close["resident_session_state"] == "closed"
        and close["resident_process_absent"] is True
        and close["resident_ready_pid"] == 0
        and close["remote_cleanup_claimed"] is False
        and close["failures"] == []
        and not Path(runner_root).exists()
        and repeated_same
        and post_close_rejected
        and engine.closed is True
    )
    if not valid:
        _fail("public facade result, topology, or cleanup evidence")
    return I145ApplicationEntryCampaign(
        result=result,
        request_event_counts=event_counts,
        close_receipt=receipt,
        ready_fd_baseline=ready_fd_baseline,
        resident_build_id=resident_build_id,
        resident_so_sha256=resident_so_sha256,
        runner_bin_sha256=runner_bin_sha256,
        public_module=contract.PUBLIC_MODULE,
        public_factory=contract.PUBLIC_FACTORY,
        application_contract_id=(
            application.QUALCOMM_GPT2_APPLICATION_API_CONTRACT_ID
        ),
        exact_default_runner_type=True,
        counters_disabled=True,
        runner_owned_by_engine=True,
        board_resident_session=True,
        engine_closed=True,
        repeated_close_same_receipt=repeated_same,
        post_close_rejected=post_close_rejected,
    )

