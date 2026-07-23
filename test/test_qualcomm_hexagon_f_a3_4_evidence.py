"""Phase F-A3.4 (evidence ABI): the resident residency-evidence record grows
from a fixed 2-operand (in0, out) shape to an INDEXED multi-operand array, so a
K1 invoke that maps three inputs + one output returns per-operand
fd/generation/byte_offset/span for ALL FOUR operands -- not just in0 + out.

The F-A2/F-A3.1 record was 112B = 32B header + 2 * 40B operands. K1
(f_a3_q8_projection_m1) resolves in0 (activation) + in1 (packed weight blob) +
in2 (qparam) + out (pre-bias) = 4 operands * 40B = 160B > the two 40B slots.
This segment widens the record to 32B header + RESIDENT_EVIDENCE_MAX_OPERANDS *
40B, adds an ``n_inputs`` header field, and keeps the ``in0``/``out`` accessors
the residency pairing reads (out is always the last operand). It pins:

* the widened layout constants + byte size in :mod:`abi`;
* ``parse_resident_evidence`` decodes an operand array of length ``n_operands``,
  exposes ``inputs`` (the first ``n_inputs``) and preserves ``in0``/``out``;
* the checked-in C header still matches the Python source after regeneration;
* the native C packer (built with the host cc, same source the DSP builds)
  round-trips a 4-operand K1 record AND a 2-operand scalar record bit-for-bit
  against the Python decoder -- so host and DSP agree on the wire.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from helion._compiler.qualcomm.device import abi

sys.path.insert(0, str(Path(__file__).parent))

_DEVICE_DIR = Path(__file__).resolve().parents[1] / \
    "helion/_compiler/qualcomm/device"


class TestWidenedEvidenceLayout(unittest.TestCase):
    """The evidence record carries an indexed operand array big enough for K1."""

    def test_max_operands_covers_k1_three_in_plus_out(self):
        # K1 maps in0 (act) + in1 (blob) + in2 (qparam) + out (pre-bias).
        self.assertGreaterEqual(abi.RESIDENT_EVIDENCE_MAX_OPERANDS, 4)

    def test_bytes_is_header_plus_max_operands(self):
        header = abi.RESIDENT_EVIDENCE_OFF["operands"]
        self.assertEqual(
            abi.RESIDENT_EVIDENCE_BYTES,
            header + abi.RESIDENT_EVIDENCE_MAX_OPERANDS
            * abi.RESIDENT_EVIDENCE_OPERAND_BYTES)

    def test_record_is_big_enough_for_four_operands(self):
        self.assertGreaterEqual(abi.RESIDENT_EVIDENCE_BYTES, 32 + 4 * 40)

    def test_header_has_n_inputs_field(self):
        self.assertIn("n_inputs", abi.RESIDENT_EVIDENCE_OFF)
        # n_inputs and n_operands are distinct 4-byte header slots.
        self.assertNotEqual(abi.RESIDENT_EVIDENCE_OFF["n_inputs"],
                            abi.RESIDENT_EVIDENCE_OFF["n_operands"])

    def test_operands_base_is_eight_aligned(self):
        self.assertEqual(abi.RESIDENT_EVIDENCE_OFF["operands"] % 8, 0)


class TestParseWidenedEvidence(unittest.TestCase):
    """parse_resident_evidence decodes an N-operand record with in0/out intact."""

    def _pack_py(self, n_inputs, operands, *, mode, rc=abi.HEX_OK,
                 mapping_status=abi.HEX_OK):
        import struct
        buf = bytearray(abi.RESIDENT_EVIDENCE_BYTES)
        o = abi.RESIDENT_EVIDENCE_OFF
        struct.pack_into("<i", buf, o["magic"], abi.RESIDENT_EVIDENCE_ABI_TAG)
        struct.pack_into("<i", buf, o["abi_version"],
                         abi.RESIDENT_ENTRY_ABI_VERSION)
        struct.pack_into("<i", buf, o["rc"], rc)
        struct.pack_into("<i", buf, o["mapping_status"], mapping_status)
        struct.pack_into("<q", buf, o["mode"], mode)
        struct.pack_into("<i", buf, o["n_operands"], len(operands))
        struct.pack_into("<i", buf, o["n_inputs"], n_inputs)
        oo = abi.RESIDENT_EVIDENCE_OPERAND_OFF
        for i, op in enumerate(operands):
            base = o["operands"] + i * abi.RESIDENT_EVIDENCE_OPERAND_BYTES
            for k in ("fd", "generation", "byte_offset", "span", "dsp_addr"):
                struct.pack_into("<q", buf, base + oo[k], op[k])
        return bytes(buf)

    def _op(self, fd, gen, off, span, addr):
        return {"fd": fd, "generation": gen, "byte_offset": off,
                "span": span, "dsp_addr": addr}

    def test_four_operand_k1_record_round_trips(self):
        ops = [
            self._op(10, 1, 0, 768, 0x40001000),
            self._op(11, 1, 0, 2432, 0x40002000),
            self._op(12, 1, 0, 16, 0x40003000),
            self._op(13, 1, 0, 12288, 0x40004000),
        ]
        buf = self._pack_py(3, ops, mode=513)
        ev = abi.parse_resident_evidence(buf)
        self.assertEqual(ev["n_operands"], 4)
        self.assertEqual(ev["n_inputs"], 3)
        self.assertEqual(ev["mode"], 513)
        self.assertEqual(len(ev["operands"]), 4)
        self.assertEqual(len(ev["inputs"]), 3)
        # in0 is the first input, out is the LAST operand (the output).
        self.assertEqual(ev["in0"]["fd"], 10)
        self.assertEqual(ev["out"]["fd"], 13)
        self.assertEqual(ev["out"]["span"], 12288)
        self.assertEqual(ev["inputs"][1]["fd"], 11)
        self.assertEqual(ev["inputs"][2]["span"], 16)

    def test_scalar_two_operand_record_still_parses(self):
        ops = [self._op(700, 1, 0, 16, 0x40000000),
               self._op(700, 1, 0, 16, 0x40000000)]
        buf = self._pack_py(1, ops, mode=1)
        ev = abi.parse_resident_evidence(buf)
        self.assertEqual(ev["n_operands"], 2)
        self.assertEqual(ev["n_inputs"], 1)
        self.assertEqual(ev["in0"]["fd"], 700)
        self.assertEqual(ev["out"]["fd"], 700)
        # the residency identity tuple is unchanged.
        self.assertEqual(abi.resident_evidence_identity(ev["out"]),
                         (700, 1, 0, 16))


class TestCheckedInHeaderMatches(unittest.TestCase):
    def test_header_matches_python_source(self):
        checked_in = (_DEVICE_DIR / "helion_hexagon_abi.h").read_text()
        self.assertEqual(checked_in, abi.render_c_header())

    def test_header_defines_max_operands_and_size(self):
        h = abi.render_c_header()
        self.assertIn("#define HELION_RESIDENT_EVIDENCE_MAX_OPERANDS", h)
        self.assertIn(
            f"#define HELION_RESIDENT_EVIDENCE_BYTES     "
            f"{abi.RESIDENT_EVIDENCE_BYTES}", h)
        self.assertIn("#define HELION_RESIDENT_EVI_OFF_N_INPUTS", h)
        self.assertIn("#define HELION_RESIDENT_EVI_OFF_OPERANDS", h)


def _build_resident_native():
    """Compile the REAL helion_resident.c with the host cc so the widened
    evidence packer is proven on the same source the DSP builds."""
    td = Path(tempfile.mkdtemp(prefix="helion_evi_native_"))
    so = td / "libhelion_resident.so"
    src = _DEVICE_DIR / "helion_resident.c"
    r = subprocess.run(
        ["cc", "-fPIC", "-shared", "-I", str(_DEVICE_DIR), str(src),
         "-o", str(so)],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"native build failed:\n{r.stderr}")
    return ctypes.CDLL(str(so))


class TestNativePackerRoundTrips(unittest.TestCase):
    """The native C packer emits a record the Python decoder reads exactly."""

    def setUp(self):
        self.lib = _build_resident_native()
        self.lib.helion_resident_pack_evidence.restype = None

    def _pack_native(self, n_inputs, operands, mode, rc=abi.HEX_OK,
                     mapping_status=abi.HEX_OK):
        n_ops = len(operands)
        buf = (ctypes.c_ubyte * abi.RESIDENT_EVIDENCE_BYTES)()
        Arr = ctypes.c_longlong * n_ops
        fds = Arr(*[op["fd"] for op in operands])
        gens = Arr(*[op["generation"] for op in operands])
        offs = Arr(*[op["byte_offset"] for op in operands])
        spans = Arr(*[op["span"] for op in operands])
        addrs = Arr(*[op["dsp_addr"] for op in operands])
        self.lib.helion_resident_pack_evidence(
            buf, ctypes.c_int(abi.RESIDENT_ENTRY_ABI_VERSION),
            ctypes.c_int(rc), ctypes.c_int(mapping_status),
            ctypes.c_longlong(mode), ctypes.c_int(n_inputs),
            ctypes.c_int(n_ops), fds, gens, offs, spans, addrs)
        return bytes(buf)

    def _op(self, fd, gen, off, span, addr):
        return {"fd": fd, "generation": gen, "byte_offset": off,
                "span": span, "dsp_addr": addr}

    def test_native_k1_four_operand_record(self):
        ops = [
            self._op(10, 2, 0, 768, 0x40001000),
            self._op(11, 2, 0, 2432, 0x40002000),
            self._op(12, 2, 768, 16, 0x40003000),
            self._op(13, 2, 0, 12288, 0x40004000),
        ]
        buf = self._pack_native(3, ops, mode=513)
        ev = abi.parse_resident_evidence(buf)
        self.assertEqual(ev["magic"], abi.RESIDENT_EVIDENCE_ABI_TAG)
        self.assertEqual(ev["abi_version"], abi.RESIDENT_ENTRY_ABI_VERSION)
        self.assertEqual(ev["mode"], 513)
        self.assertEqual(ev["n_operands"], 4)
        self.assertEqual(ev["n_inputs"], 3)
        for i, op in enumerate(ops):
            got = ev["operands"][i]
            for k in ("fd", "generation", "byte_offset", "span", "dsp_addr"):
                self.assertEqual(got[k], op[k], f"operand {i} field {k}")
        # producer/consumer identity is the last operand (the output).
        self.assertEqual(abi.resident_evidence_identity(ev["out"]),
                         (13, 2, 0, 12288))

    def test_native_scalar_two_operand_record(self):
        ops = [self._op(700, 1, 0, 16, 0x40000000),
               self._op(700, 1, 0, 16, 0x40000000)]
        buf = self._pack_native(1, ops, mode=1)
        ev = abi.parse_resident_evidence(buf)
        self.assertEqual(ev["n_operands"], 2)
        self.assertEqual(ev["n_inputs"], 1)
        self.assertEqual(ev["in0"]["fd"], 700)
        self.assertEqual(ev["out"]["fd"], 700)


if __name__ == "__main__":
    unittest.main()
