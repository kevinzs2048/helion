"""Phase F-A6.5.1 (RED): raw-request-event D2H audit of the two-token full-block
decode loop.

Worker-B's F-B7.6 review found that the F-A6.5 production loop issues TWO D2H
per token -- the final ``block_out`` download AND a second ``attn_out`` download
that existed only to produce attn_out numpy evidence in the arm's return -- while
the frozen contract permits exactly ONE final ``block_out`` D2H per token. A's
returned summary further hard-coded ``d2h_count``/``host_intermediate_bytes`` as
CONSTANTS, so the summary did not reflect the raw request events.

These tests are the RED contract for the minimal fix. They drive the ACTUAL
``run_full_block_two_token_loop`` over the same off-board runner model and read
the ground-truth ``buffer_copy_d2h`` events straight off the session's
``RequestEventLog`` -- the SAME auditable event stream production and fakes share
(``ObservableSessionMixin``). They assert the TARGET (post-fix) state, so against
the current driver (which still downloads attn_out and hard-codes constants) they
FAIL, and go GREEN only once:

* the ``attn_out`` intermediate D2H is DELETED (each per-token request window
  issues exactly one ``buffer_copy_d2h``, whose allocation is the block_out
  storage), so two-token total raw D2H == 2;
* ``attn_out`` never leaves the device (no D2H over its allocation), and the
  per-token host-intermediate byte count is 0;
* the returned summary's transfer counts EQUAL the event-derived counts (no
  fabricated constant survives the diff);
* ``attn_out`` is still consumed TWICE on device (ln_2 input + final MLP
  residual addend), i.e. the deletion removed only the host download, not the
  device dataflow.

The window boundary is an event index (``event_log.mark()``); an in-window count
is a slice count of real events, never an attribute-scraped number. No board, no
perf. The runner model + fixture loader are reused verbatim from the F-A6.3
driver test.
"""

from __future__ import annotations

import unittest

from test.test_qualcomm_hexagon_f_a6_3_driver import (
    _FullBlockResidentRunnerModel,
    _load_fixture,
)

_OP_D2H = "buffer_copy_d2h"
_OP_H2D = "buffer_copy_h2d"

_N_TOKENS = 2
_PER_TOKEN_RAW_D2H = 1          # block_out only
_TOTAL_RAW_D2H = _N_TOKENS * _PER_TOKEN_RAW_D2H   # == 2
_PER_TOKEN_RAW_H2D = 1          # x0 only (weights/KV load out of window)
_BLOCK_IO_BYTES = 3072          # one 1x768 fp32 row


def _run_loop_capturing_windows():
    """Drive the real loop, capturing per-token request-event windows.

    Wraps ``_run_full_block_token_arm`` to ``mark()`` the session event log at
    arm entry and after the arm returns, so each token's ``[arm, disarm)`` span
    is a pair of real event indices. Returns ``(session, summary, windows)``
    where ``windows`` is a list of ``(arm, disarm)`` per token, in order.

    The wrap is a TEST-SIDE observer only -- it records marks, it does not alter
    the arm's behavior or issue any request. The counts it derives come entirely
    from the session's own ``RequestEventLog``.
    """
    import helion._compiler.qualcomm.device.resident_full_block_driver as drv

    orig_arm = drv._run_full_block_token_arm
    windows: list[tuple[int, int]] = []

    def _observed_arm(module, pool, fixture, x0_bytes, s_k_slab, s_v_slab, w,
                      k_slab_dt, v_slab_dt, append_pos, logical_len):
        session = module.context.session
        arm = session.event_log.mark()
        result = orig_arm(module, pool, fixture, x0_bytes, s_k_slab, s_v_slab,
                          w, k_slab_dt, v_slab_dt, append_pos, logical_len)
        disarm = session.event_log.mark()
        windows.append((arm, disarm))
        return result

    session = _FullBlockResidentRunnerModel()
    # Snapshot every buffer_copy_d2h's (allocation_id, fd) LIVE at request time --
    # before the driver releases the allocation -- so the test can prove which
    # storage each real egress drained even after the pooled buffer is recycled.
    # A pure observer: it records, then delegates to the real _request.
    orig_request = session._request
    d2h_fd_at_issue: dict[str, int] = {}

    def _observing_request(payload, timeout=None):
        if payload.get("op") == _OP_D2H:
            aid = payload["allocation_id"]
            d2h_fd_at_issue[aid] = session._by_id[aid]["fd"]
        return orig_request(payload, timeout)

    session._request = _observing_request
    drv._run_full_block_token_arm = _observed_arm
    try:
        summary = drv.run_full_block_two_token_loop(session, _load_fixture())
    finally:
        drv._run_full_block_token_arm = orig_arm
        session._request = orig_request
    return session, summary, windows, d2h_fd_at_issue


def _d2h_allocation_ids(session, start, end):
    """The allocation ids of every ``buffer_copy_d2h`` request in ``[start,end)``.

    Reads the runner model's recorded payloads (the same list the runner appends
    on its real ``_request`` path) sliced to the request-event window, so the
    id list is derived from actual issued requests, not from the driver's return.
    """
    ids = []
    for op, payload in zip(session.ops[start:end], session.payloads[start:end]):
        if op == _OP_D2H:
            ids.append(payload.get("allocation_id") or payload.get("storage"))
    return ids


class RawTransferEventTest(unittest.TestCase):
    """The per-token raw ``buffer_copy_d2h`` events must equal the frozen
    single-final-D2H discipline, and the returned summary must equal what the
    events say -- no hard-coded constant permitted to disagree with the log."""

    def setUp(self):
        (self.session, self.summary, self.windows,
         self.d2h_fd_at_issue) = _run_loop_capturing_windows()
        self.log = self.session.event_log

    def test_two_token_total_raw_d2h_is_two(self):
        """The whole session issues exactly two ``buffer_copy_d2h`` requests --
        one per token. A second per-token D2H (the deleted attn_out download)
        would make this 4."""
        self.assertEqual(self.log.count(_OP_D2H), _TOTAL_RAW_D2H)

    def test_each_token_window_has_exactly_one_raw_d2h(self):
        """Each per-token request-event window issues exactly ONE
        ``buffer_copy_d2h`` (the final block_out egress)."""
        self.assertEqual(len(self.windows), _N_TOKENS)
        for i, (arm, disarm) in enumerate(self.windows):
            with self.subTest(token=i):
                self.assertEqual(
                    self.log.count(_OP_D2H, arm, disarm), _PER_TOKEN_RAW_D2H)

    def test_each_token_window_has_exactly_one_raw_h2d(self):
        """Each token still opens its window with exactly one block-input H2D --
        the fix must not perturb the ingress side."""
        for i, (arm, disarm) in enumerate(self.windows):
            with self.subTest(token=i):
                self.assertEqual(
                    self.log.count(_OP_H2D, arm, disarm), _PER_TOKEN_RAW_H2D)

    def test_the_single_per_token_d2h_is_block_out_not_attn_out(self):
        """The one D2H per token drains the block_out storage. attn_out's
        allocation must NOT appear among the window's D2H allocations."""
        for i, (arm, disarm) in enumerate(self.windows):
            ids = _d2h_allocation_ids(self.session, arm, disarm)
            with self.subTest(token=i):
                self.assertEqual(len(ids), _PER_TOKEN_RAW_D2H)
                # block_out is the final residual output; attn_out is the
                # first residual output. They are distinct allocations, and only
                # block_out may be drained.
                desc = self.summary["runtime"]["per_token_runtime"][i][
                    "b74_lifecycle"]["descriptors"]
                attn_fd = desc["attn_out"]["fd"]
                block_fd = desc["block_out"]["fd"]
                self.assertNotEqual(attn_fd, block_fd)
                # The drained allocation's fd (snapshotted live at egress time)
                # is block_out's, never attn_out's.
                drained_fd = self.d2h_fd_at_issue[ids[0]]
                self.assertEqual(drained_fd, block_fd)
                self.assertNotEqual(drained_fd, attn_fd)

    def test_summary_per_token_d2h_equals_event_derived(self):
        """The summary's per-token ``d2h_count`` must EQUAL the event-derived
        window count -- not a constant that happens to read 1. Mutating the log
        would move both together; a hard-coded field would not."""
        per_token = self.summary["transfer"]["per_token_transfer"]
        self.assertEqual(len(per_token), _N_TOKENS)
        for i, (arm, disarm) in enumerate(self.windows):
            evt_d2h = self.log.count(_OP_D2H, arm, disarm)
            evt_h2d = self.log.count(_OP_H2D, arm, disarm)
            with self.subTest(token=i):
                self.assertEqual(per_token[i]["d2h_count"], evt_d2h)
                self.assertEqual(per_token[i]["h2d_count"], evt_h2d)

    def test_summary_loop_d2h_equals_total_event_d2h(self):
        """The loop-total ``d2h_count`` in the summary equals the raw event
        total (2), reconciling the returned number with the request stream."""
        self.assertEqual(
            self.summary["transfer"]["loop_d2h_count"], self.log.count(_OP_D2H))
        self.assertEqual(
            self.summary["transfer"]["loop_h2d_count"],
            sum(self.log.count(_OP_H2D, a, d) for a, d in self.windows))

    def test_per_token_host_intermediate_is_zero(self):
        """No host intermediate is materialized inside a token window: the only
        egress is the final block_out. attn_out staying resident means its bytes
        are never counted as a host intermediate."""
        for i, t in enumerate(self.summary["transfer"]["per_token_transfer"]):
            with self.subTest(token=i):
                self.assertEqual(t["host_intermediate_bytes"], 0)
                self.assertEqual(t["b74_transfer"]["host_intermediate_bytes"], 0)

    def test_attn_out_still_has_two_device_consumers(self):
        """The deletion removes only attn_out's HOST download, not its device
        dataflow: attn_out is still the ln_2 input and the final MLP residual
        addend (first_consumer ln_2 / last_consumer mlp_residual_add), and it is
        NOT recycled before its last consumer."""
        for i, rt in enumerate(self.summary["runtime"]["per_token_runtime"]):
            life = rt["b74_lifecycle"]["lifetimes"]["attn_out"]
            with self.subTest(token=i):
                self.assertEqual(life["first_consumer"], "ln_2(528)")
                self.assertEqual(life["last_consumer"], "mlp_residual_add(519)")
                self.assertFalse(life["recycled_before_last_consumer"])

    def test_block_out_numeric_evidence_survives_without_attn_download(self):
        """Deleting the attn_out download must not cost the numeric anchors: both
        tokens' block_out and attn_out SHAs are still reported (attn_out sourced
        from device-storage observation, not a counted D2H)."""
        num = self.summary["numeric"]
        for key in ("token0_block_out_sha", "token0_attn_out_sha",
                    "token1_block_out_sha", "token1_attn_out_sha"):
            with self.subTest(anchor=key):
                self.assertIsInstance(num[key], str)
                self.assertEqual(len(num[key]), 64)


if __name__ == "__main__":
    unittest.main()
