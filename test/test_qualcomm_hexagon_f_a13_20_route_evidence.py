"""Phase F-A13.20 (route evidence collection): the production resident chain
COLLECTS the four evidence families FROM the run, instead of stamping them the
four ``"NOT_MEASURED"`` constants ``torch_op.ResidentModelExecution.linear``
used to hardcode.

The requirement-② blocker was a two-layer code-absence, not a board-absence:

* Layer-2 (root cause): ``device_runner._call_resident`` discarded all three
  ``invoke_resident`` replies and returned an evidence-less
  ``ResidentActivation``, so the emitter had no measured source to read.
* Layer-1 (symptom): ``linear`` therefore wrote ``identity``/``residency``/
  ``adb``/``reply_stats`` as literal ``"NOT_MEASURED"``.

The two additive diffs make one production run's on-disk products carry real
values. This suite pins the collector ``HexagonDeviceRunner._resident_call_evidence``
directly (board-free), against a faithful DSP-authored reply set, without
touching a board:

* ON A BOARD SESSION (``is_board = True``, replies carry the DSP-authored
  evidence record): identity is read straight off each operand's
  ``resident_evidence_identity`` tuple; residency PAIRS each producer's ``out``
  against the next consumer's ``in0`` and marks ``by_reference`` when the DSP's
  own tuples are equal; ``adb`` is the guard's in-window spawn COUNT only (never
  a process listing); ``reply_stats`` is the session's request-event window plus
  each reply's ``rpc_rc``/``abi_path`` and the session id; ``evidence_level`` is
  ``"MEASURED"``.
* OFF BOARD (``is_board = False``): EVERY family degrades to ``"NOT_MEASURED"``
  and the record is a ``"STRUCTURAL"`` descriptor with ``reason="off_board"`` --
  an in-process model manufactures no family verdict.

This does NOT measure a board. The board session here is a stand-in that writes
the DSP-authored evidence shape; no fd/count it returns is a real residency
verdict. The on-board proof is deferred to a real-board run under the gate.
"""

from __future__ import annotations

import unittest

from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device.hexagon_bridge import ChainWindowGuard
from helion._compiler.qualcomm.device_runner import HexagonDeviceRunner


class _FakeEventLog:
    """Minimal request-event log: only ``total()`` is read by the collector."""

    def __init__(self, total: int) -> None:
        self._total = total

    def total(self) -> int:
        return self._total


class _FakeSession:
    def __init__(self, is_board: bool, session_id: str | None,
                 event_total: int) -> None:
        self.is_board = is_board
        self.session_id = session_id
        self.event_log = _FakeEventLog(event_total)


class _FakeCtx:
    """Only ``is_board`` and ``session`` are read by the collector."""

    def __init__(self, session: _FakeSession) -> None:
        self._session = session

    @property
    def is_board(self) -> bool:
        return bool(getattr(self._session, "is_board", False))

    @property
    def session(self):
        return self._session


def _operand(fd, gen, off, span, addr):
    return {"fd": fd, "generation": gen, "byte_offset": off,
            "span": span, "dsp_addr": addr}


def _evidence(mode, in0, out, mapping_status=abi.HEX_OK):
    return {
        "magic": abi.RESIDENT_EVIDENCE_ABI_TAG,
        "abi_version": abi.RESIDENT_ENTRY_ABI_VERSION,
        "rc": abi.HEX_OK,
        "mapping_status": mapping_status,
        "mode": mode,
        "in0": in0,
        "out": out,
    }


def _reply(kernel_id, evidence, rpc_rc=0, abi_path="fd_offset_dsp_map"):
    return {"kernel_id": kernel_id,
            "resp": {"rpc_rc": rpc_rc, "abi_path": abi_path,
                     "evidence": evidence}}


class TestOffBoardDegradesEveryFamily(unittest.TestCase):
    """Off board, no family is a verdict: all four are NOT_MEASURED."""

    def test_off_board_is_uniform_structural_not_measured(self):
        ctx = _FakeCtx(_FakeSession(is_board=False, session_id=None,
                                    event_total=0))
        guard = ChainWindowGuard()
        # Even if replies were somehow present, an off-board ctx stamps nothing.
        ev = HexagonDeviceRunner._resident_call_evidence(
            ctx, guard, replies=[], ev_start=0)
        self.assertEqual(ev, {
            "evidence_level": "STRUCTURAL",
            "reason": "off_board",
            "identity": "NOT_MEASURED",
            "residency": "NOT_MEASURED",
            "adb": "NOT_MEASURED",
            "reply_stats": "NOT_MEASURED",
        })


class TestBoardCollectsFourFamilies(unittest.TestCase):
    """On a board session the collector reads the DSP-authored evidence."""

    def _chain_replies(self):
        # K1 (513) out is the pre-bias buffer; K2 (514) consumes it BY REFERENCE
        # (identical fd/generation/byte_offset/span), then produces final; K3
        # (516) consumes final by reference and produces the requant envelope.
        pre = _operand(700, 1, 0, 12288, 0x60000000)
        final = _operand(701, 1, 0, 12288, 0x60001000)
        env = _operand(702, 1, 0, 12296, 0x60002000)
        act = _operand(690, 1, 0, 768, 0x6000f000)
        k1 = _reply("f_a3_q8_projection_m1",
                    _evidence(513, in0=act, out=pre))
        # K2.in0 SAME identity tuple as K1.out (dsp_addr differs: remapped).
        k2_in0 = _operand(700, 1, 0, 12288, 0x6ABCDEFF)
        k2 = _reply("f_a3_bias_add_f32",
                    _evidence(514, in0=k2_in0, out=final))
        # K3.in0 SAME identity tuple as K2.out.
        k3_in0 = _operand(701, 1, 0, 12288, 0x6FEEDBAD)
        k3 = _reply("f_a4_requant_u8",
                    _evidence(516, in0=k3_in0, out=env))
        return [k1, k2, k3]

    def test_measured_identity_residency_adb_reply_stats(self):
        session = _FakeSession(is_board=True, session_id="s_abc123",
                               event_total=5)
        ctx = _FakeCtx(session)
        guard = ChainWindowGuard()
        # Simulate a clean window: opened/closed at request ids, zero adb spawns.
        guard.opened_at = 2
        guard.closed_at = 5
        guard.adb_in_window = 0
        replies = self._chain_replies()
        ev = HexagonDeviceRunner._resident_call_evidence(
            ctx, guard, replies, ev_start=2)

        self.assertEqual(ev["evidence_level"], "MEASURED")

        # identity: one entry per invoke, tuples dropped dsp_addr.
        self.assertEqual([e["kernel_id"] for e in ev["identity"]],
                         ["f_a3_q8_projection_m1", "f_a3_bias_add_f32",
                          "f_a4_requant_u8"])
        self.assertEqual([e["mode"] for e in ev["identity"]], [513, 514, 516])
        self.assertEqual(ev["identity"][0]["out"], (700, 1, 0, 12288))
        # dsp_addr excluded: K2.in0 tuple equals K1.out tuple despite addr diff.
        self.assertEqual(ev["identity"][1]["in0"], (700, 1, 0, 12288))

        # residency: two producer/consumer boundaries, both BY REFERENCE.
        self.assertEqual(len(ev["residency"]), 2)
        self.assertTrue(all(b["by_reference"] for b in ev["residency"]))
        self.assertEqual(ev["residency"][0]["producer"],
                         "f_a3_q8_projection_m1")
        self.assertEqual(ev["residency"][0]["consumer"], "f_a3_bias_add_f32")
        self.assertEqual(ev["residency"][0]["producer_out"],
                         ev["residency"][0]["consumer_in0"])

        # adb: COUNT + window ids only -- never a process listing.
        self.assertEqual(ev["adb"],
                         {"opened_at": 2, "closed_at": 5, "adb_in_window": 0})
        self.assertNotIn("adb_procs", repr(ev["adb"]))

        # reply_stats: session id, per-reply rc/abi_path, event window.
        self.assertEqual(ev["reply_stats"]["session_id"], "s_abc123")
        self.assertEqual(ev["reply_stats"]["invokes_collected"], 3)
        self.assertEqual(ev["reply_stats"]["rpc_rc"], [0, 0, 0])
        self.assertEqual(ev["reply_stats"]["abi_path"],
                         ["fd_offset_dsp_map"] * 3)
        # event_total 5 - ev_start 2 = 3 events in window.
        self.assertEqual(ev["reply_stats"]["session_events_in_window"], 3)

    def test_broken_residency_is_reported_not_hidden(self):
        # A consumer that does NOT consume the producer's buffer by reference
        # (a different fd) is reported by_reference=False, not silently dropped.
        session = _FakeSession(is_board=True, session_id="s_x",
                               event_total=3)
        ctx = _FakeCtx(session)
        guard = ChainWindowGuard()
        guard.opened_at = 0
        guard.closed_at = 3
        guard.adb_in_window = 0
        pre = _operand(700, 1, 0, 12288, 0x60000000)
        act = _operand(690, 1, 0, 768, 0x6000f000)
        final = _operand(701, 1, 0, 12288, 0x60001000)
        wrong_in0 = _operand(999, 1, 0, 12288, 0x6ABCDEFF)  # not K1.out fd
        k1 = _reply("f_a3_q8_projection_m1", _evidence(513, in0=act, out=pre))
        k2 = _reply("f_a3_bias_add_f32",
                    _evidence(514, in0=wrong_in0, out=final))
        ev = HexagonDeviceRunner._resident_call_evidence(
            ctx, guard, [k1, k2], ev_start=0)
        self.assertFalse(ev["residency"][0]["by_reference"])

    def test_two_kernel_chain_no_bias_still_one_boundary(self):
        # Bias-less path: K1 -> K3 only (2 invokes, 1 residency boundary).
        session = _FakeSession(is_board=True, session_id="s_y",
                               event_total=2)
        ctx = _FakeCtx(session)
        guard = ChainWindowGuard()
        guard.opened_at = 0
        guard.closed_at = 2
        guard.adb_in_window = 0
        pre = _operand(700, 1, 0, 12288, 0x60000000)
        act = _operand(690, 1, 0, 768, 0x6000f000)
        env = _operand(702, 1, 0, 12296, 0x60002000)
        k3_in0 = _operand(700, 1, 0, 12288, 0x6FEEDBAD)
        k1 = _reply("f_a3_q8_projection_m1", _evidence(513, in0=act, out=pre))
        k3 = _reply("f_a4_requant_u8", _evidence(516, in0=k3_in0, out=env))
        ev = HexagonDeviceRunner._resident_call_evidence(
            ctx, guard, [k1, k3], ev_start=0)
        self.assertEqual(len(ev["identity"]), 2)
        self.assertEqual(len(ev["residency"]), 1)
        self.assertTrue(ev["residency"][0]["by_reference"])


if __name__ == "__main__":
    unittest.main()
