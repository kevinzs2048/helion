"""Phase F-A3.4e: the NATIVE-ARTIFACT GATE -- a resident-only DSP ELF must
exhibit the native Q8 K1/K2 kernels, the mode 513/514 call graph and the DSP6
machine, and a pure-Python scaffold (or a host-compiled object) must NOT be able
to pass that gate. Board-free.

``dd94f1da`` was adjudicated ``NOT_BOARD_READY / native_resident_q8_path_missing``
precisely because 513/514 lived only as header defines + a host oracle: a
pure-Python scaffold that reproduced the golden numerically but shipped NO native
DSP kernel. F-A3.4b/F-A3.4c landed the real native path (the Q8 projection +
bias-add rendered from the frozen cores, linked into every resident skel, reached
through the widened three-input resident entry). This suite is the GATE that
keeps the scaffold state from ever passing again:

* ``assert_native_resident_artifact`` is the gate criterion in one place: the
  object must be a Hexagon DSP6 ELF whose DEFINED symbols include the native Q8
  projection/bias-add, the renamed resident blob validator, the frozen projection
  core, the widened dispatcher, the resident entry and the evidence packer;
* the SDK-gated cross build proves the real resident-only skel PASSES the gate --
  the native symbols are defined (not undefined), the dispatcher's call graph
  resolves to the native kernels in-object, and the fingerprint pins the native
  source SHA;
* the scaffold-rejection tests prove the gate is not vacuous: the host oracle
  ``resident_q8_ref.py``, the rendered C SOURCE (having the source is not having
  a built DSP object), and even a HOST-compiled ``.so`` that carries every native
  symbol but targets the host machine are each REJECTED -- a host result must
  never masquerade as a board artifact;
* the entry exception paths item 5 names -- mode unset/unknown, a missing input,
  a wrong-layout descriptor, an illegal section range and a short/mismatched
  descriptor -- each fail in-band through the REAL resident entry, never faulting.

The DSP ELF closure checks are gated on the cross toolchain; everything else
(scaffold rejection, host-machine rejection, the entry exception paths) runs
anywhere.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device import hexagon_cross as hx
from helion._compiler.qualcomm.device import resident_q8_native as rqn

# reuse the proven host-compiled resident-entry driver + operand packer so the
# exception paths exercise the SAME entry the board links, not a re-implementation.
from test.test_qualcomm_hexagon_f_a3_4_multiinput_entry import (
    _EntryDriver,
    _qparam,
    _synth_q8,
)

_DEVICE_DIR = Path(__file__).resolve().parents[1] / (
    "helion/_compiler/qualcomm/device")
_SDK = os.environ.get("HEXAGON_SDK_ROOT")

# The native Q8 path the gate demands. Absent any one of these, an object is the
# dd94f1da scaffold, not a board-ready resident skel.
_REQUIRED_NATIVE_SYMBOLS = (
    "helion_hexagon_run_resident",       # resident FD+offset entry
    "helion_resident_kernel_entry",      # widened multi-input dispatcher
    "helion_resident_q8_projection",     # mode 513 native K1
    "helion_resident_bias_add",          # mode 514 native K2
    "helion_resident_hpk_check",         # renamed resident blob validator
    "helion_resident_q8_core",           # frozen Phase-D/E projection core
    "helion_resident_pack_evidence",     # DSP-authored residency record
)

# Frozen resident-operand descriptor field offsets (abi.py _render binding).
# Stated here so a corrupt-descriptor test can tamper ONE field by hand.
_DESC_OFF_STORAGE_BYTES = 16
_DESC_OFF_LOGICAL_BYTES = 32
_DESC_OFF_DTYPE_CODE = 40
_DESC_OFF_STRIDES = 80


def _defined_symbols(so_path: Path) -> set[str]:
    """Names DEFINED in an ELF (nm: any non-'U' type). Unions the regular and
    dynamic symbol tables so a symbol counts whether or not it is exported."""
    names: set[str] = set()
    for extra in ([], ["-D"]):
        out = subprocess.run(["nm", *extra, str(so_path)],
                             capture_output=True, text=True).stdout
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[1] != "U":
                names.add(parts[2])
    return names


def _undefined_symbols(so_path: Path) -> set[str]:
    """Names left UNDEFINED in an ELF (nm marks them 'U')."""
    undef: set[str] = set()
    for extra in ([], ["-D"]):
        out = subprocess.run(["nm", *extra, str(so_path)],
                             capture_output=True, text=True).stdout
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[-2] == "U":
                undef.add(parts[-1])
            elif len(parts) == 2 and parts[0] == "U":
                undef.add(parts[1])
    return undef


def _text_symbols(so_path: Path) -> set[str]:
    """Names defined as TEXT (code) in an ELF: nm type 'T' (external) or 't'
    (local). A native kernel that genuinely lives in the object is a real code
    routine here, not an undefined stub or a mere data define."""
    text: set[str] = set()
    out = subprocess.run(["nm", str(so_path)],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] in ("T", "t"):
            text.add(parts[2])
    return text


def assert_native_resident_artifact(so_path: Path) -> str:
    """The GATE, in one place. Fail loud unless ``so_path`` is a Hexagon DSP6 ELF
    that DEFINES the whole native Q8 resident path. Returns the ELF machine.

    This is deliberately strict on BOTH axes a scaffold fails: the machine (a
    host object, or a non-ELF Python file, is not a board artifact) and the
    symbol set (header defines + a host oracle define none of these native
    symbols). Passing it requires an actually-cross-compiled resident skel.
    """
    machine = hx.assert_hexagon_elf(so_path)  # raises unless DSP6
    defined = _defined_symbols(so_path)
    missing = [s for s in _REQUIRED_NATIVE_SYMBOLS if s not in defined]
    if missing:
        raise AssertionError(
            f"{so_path.name} is a Hexagon ELF but is missing native resident "
            f"symbols {missing}; header defines + a host oracle are not a native "
            "DSP kernel (the dd94f1da scaffold state)")
    return machine


def _build_host_native_so() -> Path:
    """Compile the REAL resident dispatcher + native Q8 source with the HOST cc.
    The object carries every native symbol but targets the host machine -- a
    perfect stand-in for 'the symbols are there, but it is not a board build'."""
    td = Path(tempfile.mkdtemp(prefix="helion_f_a3_4e_host_"))
    so = td / "libhost_native.so"
    srcs = [_DEVICE_DIR / "helion_resident_kernels.c",
            _DEVICE_DIR / "helion_resident_q8_native.c",
            # F-A4.2: the dispatcher references the four native MLP kernels; link
            # their TU or the .so has undefined symbols. -lm for the GELU tanh.
            _DEVICE_DIR / "helion_resident_mlp_native.c",
            # F-A5.2: the dispatcher now also routes 520-526 into the attention
            # native TU; link it or the shared dispatcher .so has undefined symbols.
            _DEVICE_DIR / "helion_resident_attention_native.c",
            # F-A6.2: the dispatcher also routes 528/527 into the LayerNorm native
            # TU; link it or the shared dispatcher .so has undefined symbols.
            _DEVICE_DIR / "helion_resident_layernorm_native.c",
            _DEVICE_DIR / "helion_resident_symmetric_requant_native.c"]
    r = subprocess.run(
        ["cc", "-std=c11", "-fPIC", "-shared", "-ffp-contract=off",
         "-I", str(_DEVICE_DIR), *[str(s) for s in srcs], "-o", str(so), "-lm"],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"host native build failed:\n{r.stderr}")
    return so


# --------------------------------------------------------------------------
# the gate rejects every scaffold -- board-free, needs no cross toolchain
# --------------------------------------------------------------------------
class TestGateRejectsScaffold(unittest.TestCase):
    """A pure-Python scaffold, a bare C source, and a host-compiled object each
    FAIL the native-artifact gate. This is the dd94f1da state, pinned shut."""

    def test_python_oracle_is_rejected(self):
        # resident_q8_ref.py IS the board-free host oracle dd94f1da leaned on.
        # It reproduces the numerics but is not a DSP object -> gate rejects it.
        py = _DEVICE_DIR / "resident_q8_ref.py"
        self.assertTrue(py.is_file())
        with self.assertRaises(Exception):
            assert_native_resident_artifact(py)

    def test_rendered_c_source_is_rejected(self):
        # having the native C SOURCE is not having a built DSP artifact: the .c
        # is not an ELF, so the machine check fails before symbols are read.
        c = _DEVICE_DIR / "helion_resident_q8_native.c"
        self.assertTrue(c.is_file())
        with self.assertRaises(Exception):
            assert_native_resident_artifact(c)

    def test_host_compiled_object_is_rejected_on_machine(self):
        # the STRONGEST scaffold: a real .so with EVERY native symbol defined,
        # but built for the host, not DSP6. The gate must reject it on machine --
        # a host result must never pass as a board artifact.
        so = _build_host_native_so()
        defined = _defined_symbols(so)
        # sanity: the object really does carry the native symbols ...
        for sym in ("helion_resident_q8_projection", "helion_resident_bias_add",
                    "helion_resident_kernel_entry"):
            self.assertIn(sym, defined)
        # ... yet the gate still rejects it, because it is not a DSP6 ELF.
        with self.assertRaises(Exception):
            assert_native_resident_artifact(so)


# --------------------------------------------------------------------------
# the real resident-only DSP ELF PASSES the gate -- cross toolchain required
# --------------------------------------------------------------------------
@unittest.skipUnless(_SDK, "needs HEXAGON_SDK_ROOT (cross toolchain)")
class TestResidentOnlyElfExhibitsNativeQ8(unittest.TestCase):
    """The resident-only skel really is board-ready: a DSP6 ELF that defines the
    native Q8 path and whose dispatcher call graph resolves to it in-object."""

    KERNEL = "/* resident kernels are fixed skel sources; kernel.c is empty */\n"

    def _build_resident_only(self):
        w = Path(tempfile.mkdtemp(prefix="helion_f_a3_4e_ronly_"))
        return hx.cross_compile_skel(self.KERNEL, "", w, omit_adapter_c=True,
                                     resident_only=True)

    def test_elf_passes_the_native_artifact_gate(self):
        res = self._build_resident_only()
        self.assertIn("DSP6", assert_native_resident_artifact(res.so_path))

    def test_native_symbols_are_defined_not_undefined(self):
        res = self._build_resident_only()
        undef = _undefined_symbols(res.so_path)
        for sym in ("helion_resident_q8_projection", "helion_resident_bias_add",
                    "helion_resident_q8_core", "helion_resident_hpk_check"):
            self.assertNotIn(sym, undef,
                             f"{sym} is undefined -> not natively present")

    def test_dispatcher_callgraph_resolves_to_native_kernels(self):
        # the mode 513/514 call graph is CLOSED in the object: the dispatcher's
        # calls to the native Q8 kernels have no undefined targets, so 513/514
        # genuinely land on native code, not on an unresolved stub.
        res = self._build_resident_only()
        undef = _undefined_symbols(res.so_path)
        self.assertNotIn("helion_resident_q8_projection", undef)
        self.assertNotIn("helion_resident_bias_add", undef)
        # the dispatcher AND both native kernels are real TEXT (code) routines in
        # the same object -- the dispatcher can only reach 513/514 in-object.
        text = _text_symbols(res.so_path)
        for sym in ("helion_resident_kernel_entry",
                    "helion_resident_q8_projection", "helion_resident_bias_add"):
            self.assertIn(sym, text, f"{sym} is not a defined code routine")

    def test_fingerprint_pins_native_q8_source(self):
        res = self._build_resident_only()
        want = hx._sha256_file(_DEVICE_DIR / "helion_resident_q8_native.c")
        self.assertEqual(res.fingerprint.get("resident_q8_native_sha256"), want)
        self.assertIs(res.fingerprint.get("resident_only"), True)

    def test_dsp6_elf_without_native_symbols_is_rejected_on_symbols(self):
        # The symbol axis of the gate is LIVE, not just the machine axis: a
        # genuine DSP6 ELF that happens to carry NONE of the native resident
        # symbols is still rejected -- a bare board object is not a resident skel.
        tc = hx.CrossToolchain.from_env()
        td = Path(tempfile.mkdtemp(prefix="helion_f_a3_4e_bare_"))
        src = td / "bare.c"
        src.write_text("int helion_unrelated_stub(int x) { return x + 1; }\n")
        so = td / "libbare.so"
        r = subprocess.run(
            [str(tc.clang), f"-m{tc.dsp_arch}", *hx.CODEGEN_FLAGS, "-fPIC",
             "-shared", str(src), "-o", str(so)],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        # sanity: it really is a DSP6 ELF ...
        self.assertIn("DSP6", hx.assert_hexagon_elf(so))
        # ... yet the gate rejects it, naming the missing native symbols.
        with self.assertRaises(AssertionError) as cm:
            assert_native_resident_artifact(so)
        self.assertIn("helion_resident_q8_projection", str(cm.exception))


# --------------------------------------------------------------------------
# item-5 exception paths through the REAL resident entry -- board-free
# --------------------------------------------------------------------------
class TestEntryExceptionPaths(unittest.TestCase):
    """Every corrupt call fails in-band through helion_hexagon_run_resident; the
    entry never faults and never reaches the kernel on a bad operand set."""

    def setUp(self):
        self.drv = _EntryDriver()
        self.c = _synth_q8(11, M=1, K=768, N=64)
        self.qp = _qparam(self.c["azp"], self.c["ascale"])

    def _k1_ops(self):
        M, N, K = self.c["M"], self.c["N"], self.c["K"]
        act = self.drv.op(10, np.ascontiguousarray(self.c["act_u8"]).tobytes(),
                          dtype="uint8", shape=(M, K))
        blob = self.drv.op(11, self.c["blob"], dtype="int8",
                           shape=(len(self.c["blob"]),))
        qparam = self.drv.op(12, self.qp, dtype="uint8", shape=(len(self.qp),))
        out = self.drv.op(13, b"", dtype="fp32", shape=(M, N), nbytes=M * N * 4)
        return act, blob, qparam, out

    def test_mode_unset_is_bad_mode(self):
        # mode 0 (HELION_RESIDENT_MODE_UNSET) is not a branch: it falls through
        # to HEX_ERR_BAD_MODE exactly like any unknown selector.
        act, blob, qparam, out = self._k1_ops()
        rc, _ = self.drv.run(0, self.c["M"], self.c["N"], self.c["K"],
                             [act, blob, qparam], out)
        self.assertEqual(rc, abi.HEX_ERR_BAD_MODE)

    def test_unknown_mode_is_bad_mode(self):
        act, blob, qparam, out = self._k1_ops()
        rc, _ = self.drv.run(999, self.c["M"], self.c["N"], self.c["K"],
                             [act, blob, qparam], out)
        self.assertEqual(rc, abi.HEX_ERR_BAD_MODE)

    def test_missing_qparam_input_is_rejected_in_band(self):
        # K1 (513) with only [activation, blob] -- the qparam is absent, so the
        # native projection sees in2_elements=0 and refuses in-band.
        act, blob, _qparam_op, out = self._k1_ops()
        rc, _ = self.drv.run(513, self.c["M"], self.c["N"], self.c["K"],
                             [act, blob], out)
        self.assertEqual(rc, rqn._HEX_KSTAT_ZP_ASCALE_LEN)

    def test_wrong_dtype_descriptor_is_rejected(self):
        # tamper the activation dtype_code to an out-of-scope value -> the entry's
        # validate_layout rejects it before any address is formed.
        act, blob, qparam, out = self._k1_ops()
        act.desc[_DESC_OFF_DTYPE_CODE] = 99  # no whole-byte itemsize
        rc, _ = self.drv.run(513, self.c["M"], self.c["N"], self.c["K"],
                             [act, blob, qparam], out)
        self.assertEqual(rc, abi.HEX_ERR_RES_BAD_DTYPE)

    def test_non_contiguous_strides_descriptor_is_rejected(self):
        # break the activation's leading stride: the entry refuses a layout it
        # cannot address as mapped_base + byte_offset over contiguous strides.
        act, blob, qparam, out = self._k1_ops()
        # strides[0] is a little-endian i64 at DESC_OFF_STRIDES; set it wrong.
        for i in range(8):
            act.desc[_DESC_OFF_STRIDES + i] = (0xEF if i == 0 else 0)
        rc, _ = self.drv.run(513, self.c["M"], self.c["N"], self.c["K"],
                             [act, blob, qparam], out)
        self.assertEqual(rc, abi.HEX_ERR_RES_BAD_STRIDES)

    def test_illegal_section_range_is_rejected(self):
        # claim a storage smaller than the operand's own [offset, +bytes) window:
        # validate_layout still passes (it does not see storage), then resolve
        # catches the illegal section range as OOB.
        M, N, K = self.c["M"], self.c["N"], self.c["K"]
        act = self.drv.op(10, np.ascontiguousarray(self.c["act_u8"]).tobytes(),
                          dtype="uint8", shape=(M, K), storage_bytes=M * K - 4)
        blob = self.drv.op(11, self.c["blob"], dtype="int8",
                           shape=(len(self.c["blob"]),))
        qparam = self.drv.op(12, self.qp, dtype="uint8", shape=(len(self.qp),))
        out = self.drv.op(13, b"", dtype="fp32", shape=(M, N), nbytes=M * N * 4)
        rc, _ = self.drv.run(513, M, N, K, [act, blob, qparam], out)
        self.assertEqual(rc, abi.HEX_ERR_RES_OOB)

    def test_shape_byte_disagreement_is_rejected(self):
        # tamper logical_bytes so it no longer equals numel*itemsize -> the entry
        # reports the shape/byte disagreement, never trusting the wire length.
        act, blob, qparam, out = self._k1_ops()
        # write logical_bytes = original + 8 (still 8-aligned, but != numel).
        real = self.c["M"] * self.c["K"]  # uint8 -> numel == bytes
        bad = real + 8
        for i in range(8):
            act.desc[_DESC_OFF_LOGICAL_BYTES + i] = (bad >> (8 * i)) & 0xFF
        rc, _ = self.drv.run(513, self.c["M"], self.c["N"], self.c["K"],
                             [act, blob, qparam], out)
        self.assertEqual(rc, abi.HEX_ERR_RES_BAD_SHAPE)

    def test_short_output_descriptor_is_rejected(self):
        # a descriptor shorter than RESIDENT_OPERAND_DESC_BYTES cannot be parsed;
        # the entry fails loud with IN_TOO_SHORT rather than reading past it.
        import ctypes as C
        act, blob, qparam, out = self._k1_ops()
        DB = abi.RESIDENT_OPERAND_DESC_BYTES
        P = C.POINTER(C.c_ubyte)
        evi = (C.c_ubyte * abi.RESIDENT_EVIDENCE_BYTES)()
        rc = self.drv.fn(
            C.c_ulonglong(0),
            C.c_int(abi.RESIDENT_ENTRY_ABI_VERSION), C.c_int(513),
            C.c_int(self.c["M"]), C.c_int(self.c["N"]), C.c_int(self.c["K"]),
            C.c_float(0.0),
            C.c_int(act.fd), act.desc_ptr(), C.c_int(DB),
            C.c_int(blob.fd), blob.desc_ptr(), C.c_int(DB),
            C.c_int(qparam.fd), qparam.desc_ptr(), C.c_int(DB),
            C.c_int(out.fd), out.desc_ptr(), C.c_int(DB - 1),  # short descOut
            C.cast(evi, P), C.c_int(abi.RESIDENT_EVIDENCE_BYTES))
        self.assertEqual(rc, abi.HEX_ERR_IN_TOO_SHORT)

    def test_abi_skew_is_rejected_before_operands(self):
        # a resident-entry ABI skew is caught ahead of any mapping -- a stale skel
        # is never mistaken for a numeric fault.
        act, blob, qparam, out = self._k1_ops()
        import ctypes as C
        DB = abi.RESIDENT_OPERAND_DESC_BYTES
        P = C.POINTER(C.c_ubyte)
        evi = (C.c_ubyte * abi.RESIDENT_EVIDENCE_BYTES)()
        rc = self.drv.fn(
            C.c_ulonglong(0),
            C.c_int(abi.RESIDENT_ENTRY_ABI_VERSION + 99), C.c_int(513),
            C.c_int(self.c["M"]), C.c_int(self.c["N"]), C.c_int(self.c["K"]),
            C.c_float(0.0),
            C.c_int(act.fd), act.desc_ptr(), C.c_int(DB),
            C.c_int(blob.fd), blob.desc_ptr(), C.c_int(DB),
            C.c_int(qparam.fd), qparam.desc_ptr(), C.c_int(DB),
            C.c_int(out.fd), out.desc_ptr(), C.c_int(DB),
            C.cast(evi, P), C.c_int(abi.RESIDENT_EVIDENCE_BYTES))
        self.assertEqual(rc, abi.HEX_ERR_ABI_VERSION)


if __name__ == "__main__":
    unittest.main()
