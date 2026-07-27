"""Phase F-A6.2 (RED): the NATIVE resident LayerNorm glue kernels of the GPT-2
layer-0 full-block decode -- mode 528 (``f_a6_layernorm_f32``, shape-generic
STRICT-fp32 LayerNorm reused for ln_1 and ln_2) and mode 527
(``f_a6_ln_requant_u8``, the LN->consumer requant that FORWARDS to the frozen 516
requant numeric core), reachable in the DSP skel through the fixed
``helion_resident_kernel_entry``.

F-A6.1 bound modes 528/527 in the ABI (``abi.py`` + ``helion_hexagon_abi.h``) and
shipped board-free host oracles (``resident_layernorm_ref``) with NO native DSP
kernel behind them. This segment lands the real native DSP kernels, board-free,
mirroring the F-A4.2 / F-A5.2 discipline:

* a single-source native C renderer (``resident_layernorm_native``) emitting the
  two kernels in their OWN translation unit, leaving the FROZEN 513/514
  (``helion_resident_q8_native.c``), 515/516/517/519
  (``helion_resident_mlp_native.c``) and 520-526
  (``helion_resident_attention_native.c``) sources byte-for-byte untouched; a
  drift-pin test binds the checked-in ``helion_resident_layernorm_native.c`` to
  the renderer;
* a SINGLE structured ``layernorm_cache_range_ledger()`` is the sole source of
  every per-mode operand's storage role, read/write direction, byte offset/span
  and pre/post cache action -- the renderer CONSUMES it to emit the generated C
  (the frozen HIDDEN/envelope spans appear in the .c derived from the ledger,
  never hand-typed), and this test checks BOTH the ledger against the F-B7 frozen
  numbers AND that the generated C actually carries the ledger-derived spans;
* the dispatcher ``helion_resident_kernels.c`` routes 528/527 to the new kernels
  while 1/2/513/514/515/516/517/519/520-526 keep their exact behaviour and 518
  stays a bad mode;
* mode 528 is ONE shape-generic kernel reused for BOTH ln_1 and ln_2 -- gamma and
  beta are ORDINARY [N] operands (in1/in2), the kernel binds no ln_1/ln_2
  constant; strict-fp32 mean, BIASED variance (÷N), ``rsqrt(var+eps)``, normalize,
  ``*gamma+beta`` order, judged by the F-B7 fp32 tolerance;
* mode 527 carries its OWN symbol (``helion_resident_ln_requant_u8``) but FORWARDS
  to the frozen ``helion_resident_requant_u8`` core (NOT a second arithmetic
  copy); its 776B envelope is judged RELATIONALLY -- recompute the frozen 516
  requant on the candidate's OWN native LN output and compare byte-for-byte (the
  F-B7.2 relational envelope discipline);
* ABI v3, and the 512-526 identity keys + the three existing native source SHAs
  are zero-drift.

RED expectation: ``resident_layernorm_native`` does not exist yet, so the
renderer/ledger/drift/native-driver tests fail (ImportError / bad-mode). GREEN is
gated on B's F-B7.3 native-artifact freeze and is landed as a separate code-only
segment.

Native kernels compile with host ``cc`` as C -- the exact language the
resident-only cross build uses. The DSP6 ELF symbol / call-graph / undefined
closure + the new fingerprint key are gated on the real cross toolchain.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device import hexagon_cross as hx
from helion._compiler.qualcomm.device import resident_layernorm_ref as lnref
from helion._compiler.qualcomm.device import resident_mlp_ref as mlpref

_DEVICE_DIR = Path(__file__).resolve().parents[1] / (
    "helion/_compiler/qualcomm/device")

# F-B7 single-value LayerNorm geometry (frozen commit
# 470fc8c95b58afc63abbc05e428ae62791627224). Last dim = 768; fp32 itemsize = 4;
# x/gamma/beta/out each span HIDDEN*4 = 3072B for the M=1 decode row; the 527
# envelope is HIDDEN + 8 = 776B (u8[1,768] ++ azp int32 ++ ascale fp32).
_HIDDEN = 768
_ITEMSIZE = 4
_EPS = lnref.LN_EPS          # 1e-5
_ATOL = 3e-5                 # F-B7 fp32 tolerance
_RTOL = 1e-5
_ROW_BYTES = _HIDDEN * _ITEMSIZE       # 3072
_ENVELOPE_BYTES = _HIDDEN + 8          # 776

# the two native LayerNorm symbols the cross build must define in-object.
_NEW_LN_SYMBOLS = (
    "helion_resident_layernorm_f32",
    "helion_resident_ln_requant_u8",
)


def _rng_row(seed: int) -> np.ndarray:
    g = np.random.default_rng(seed)
    return (g.standard_normal((1, _HIDDEN)).astype(np.float32) * 3.0
            + 0.5).astype(np.float32)


# --------------------------------------------------------------------------
# single-source drift pin: the checked-in native .c must equal the renderer,
# and the frozen 513/514 + 515/516/517/519 + 520-526 sources must be untouched.
# --------------------------------------------------------------------------
class TestNativeSourceIsSingleSourced(unittest.TestCase):
    """The two native LayerNorm kernels are RENDERED, not hand-typed; the
    checked-in .c is byte-identical to the renderer -- same drift discipline as
    the ABI/pack-format headers and the F-A4.2/F-A5.2 native sources."""

    def test_renderer_module_exists(self):
        from helion._compiler.qualcomm.device import (  # noqa: F401
            resident_layernorm_native)

    def test_checked_in_native_c_matches_renderer(self):
        from helion._compiler.qualcomm.device import (
            resident_layernorm_native as rn)
        checked_in = (
            _DEVICE_DIR / "helion_resident_layernorm_native.c").read_text()
        self.assertEqual(checked_in, rn.render_resident_layernorm_native_c())

    def test_frozen_q8_native_c_is_untouched(self):
        from helion._compiler.qualcomm.device import resident_q8_native as rq
        checked_in = (_DEVICE_DIR / "helion_resident_q8_native.c").read_text()
        self.assertEqual(checked_in, rq.render_resident_q8_native_c())

    def test_frozen_mlp_native_c_is_untouched(self):
        from helion._compiler.qualcomm.device import resident_mlp_native as rm
        checked_in = (_DEVICE_DIR / "helion_resident_mlp_native.c").read_text()
        self.assertEqual(checked_in, rm.render_resident_mlp_native_c())

    def test_frozen_attention_native_c_is_untouched(self):
        from helion._compiler.qualcomm.device import (
            resident_attention_native as ra)
        checked_in = (
            _DEVICE_DIR / "helion_resident_attention_native.c").read_text()
        self.assertEqual(checked_in,
                         ra.render_resident_attention_native_c())


# --------------------------------------------------------------------------
# the SINGLE structured ledger is the sole source of every per-mode operand's
# storage role, direction, offset/span and cache action. This class checks the
# ledger against the F-B7 FROZEN numbers; a later class checks the generated
# C actually CARRIES the ledger-derived spans (so the ledger cannot merely
# validate itself).
# --------------------------------------------------------------------------
_LEDGER_FIELDS = {"mode", "operand", "storage_role", "direction", "offset",
                  "span", "pre_action", "post_action"}


class TestLayerNormCacheRangeLedgerMatchesFreeze(unittest.TestCase):
    """layernorm_cache_range_ledger() -- one record per (mode, operand) with the
    frozen HIDDEN/envelope geometry, the sole source both the generated C and
    this test derive spans from. 528 has three reads (x/gamma/beta) + one write;
    527 has one read + one envelope write; no intermediate host read-back."""

    def setUp(self):
        from helion._compiler.qualcomm.device import (
            resident_layernorm_native as rn)
        self.ledger = rn.layernorm_cache_range_ledger()

    def _records_for(self, mode: int) -> list[dict]:
        return [r for r in self.ledger if r["mode"] == mode]

    def test_every_record_has_all_fields(self):
        for r in self.ledger:
            self.assertEqual(set(r).issuperset(_LEDGER_FIELDS), True, r)
            self.assertIn(r["direction"], ("read", "write"))
            self.assertIn(r["pre_action"], ("invalidate", "none"))
            self.assertIn(r["post_action"], ("flush", "none"))

    def test_ledger_covers_exactly_modes_528_527(self):
        modes = sorted({r["mode"] for r in self.ledger})
        self.assertEqual(modes, [527, 528])

    def test_518_absent_from_ledger(self):
        self.assertEqual(self._records_for(518), [])

    def test_528_reads_x_gamma_beta_writes_out(self):
        recs = self._records_for(528)
        reads = sorted(r["storage_role"] for r in recs
                       if r["direction"] == "read")
        writes = [r for r in recs if r["direction"] == "write"]
        # three ordinary operand reads: activation x + affine gamma/beta
        self.assertEqual(reads, ["beta", "gamma", "x"])
        for r in recs:
            if r["direction"] == "read":
                self.assertEqual(r["span"], _ROW_BYTES)     # 3072
                self.assertEqual(r["pre_action"], "invalidate")
        self.assertEqual(len(writes), 1)
        self.assertEqual(writes[0]["storage_role"], "ln_out")
        self.assertEqual(writes[0]["span"], _ROW_BYTES)     # 3072
        self.assertEqual(writes[0]["post_action"], "flush")

    def test_527_reads_ln_out_writes_envelope(self):
        recs = self._records_for(527)
        reads = [r for r in recs if r["direction"] == "read"]
        writes = [r for r in recs if r["direction"] == "write"]
        self.assertEqual(len(reads), 1)
        self.assertEqual(reads[0]["span"], _ROW_BYTES)      # 3072
        self.assertEqual(reads[0]["pre_action"], "invalidate")
        self.assertEqual(len(writes), 1)
        self.assertEqual(writes[0]["storage_role"], "ln_envelope")
        self.assertEqual(writes[0]["span"], _ENVELOPE_BYTES)   # 776
        self.assertEqual(writes[0]["post_action"], "flush")

    def test_no_intermediate_host_readback(self):
        # the ONLY writes are the 528 ln_out and the 527 envelope: LayerNorm
        # output flows device-resident into 527 with no host round-trip.
        write_roles = {(r["mode"], r["storage_role"]) for r in self.ledger
                       if r["direction"] == "write"}
        self.assertEqual(write_roles,
                         {(528, "ln_out"), (527, "ln_envelope")})


class TestGeneratedCConsumesLedger(unittest.TestCase):
    """The generated .c carries the ledger-derived spans, proving the renderer
    consumes the ledger rather than the ledger being test-only."""

    def setUp(self):
        from helion._compiler.qualcomm.device import (
            resident_layernorm_native as rn)
        self.rn = rn
        self.c_text = rn.render_resident_layernorm_native_c()
        self.ledger = rn.layernorm_cache_range_ledger()

    def test_frozen_spans_present_in_generated_c(self):
        # the 776B envelope span is the frozen number the ledger derives; it must
        # be visible in the generated .c.
        self.assertIn(str(_ENVELOPE_BYTES), self.c_text)   # 776

    def test_generated_c_ledger_spans_present(self):
        for r in self.ledger:
            self.assertIn(str(r["span"]), self.c_text, r)


# --------------------------------------------------------------------------
# native compile + ctypes drive (host cc, as C -- the resident build language)
# --------------------------------------------------------------------------
def _build_native_kernels():
    """Compile the REAL dispatcher + all four native sources (frozen Q8 + frozen
    MLP + frozen attention + new LayerNorm) with the host compiler AS C -- the
    same language the resident-only cross build uses."""
    td = Path(tempfile.mkdtemp(prefix="helion_f_a6_2_native_"))
    so = td / "libhelion_resident_kernels.so"
    srcs = [_DEVICE_DIR / "helion_resident_kernels.c",
            _DEVICE_DIR / "helion_resident_q8_native.c",
            _DEVICE_DIR / "helion_resident_mlp_native.c",
            _DEVICE_DIR / "helion_resident_attention_native.c",
            _DEVICE_DIR / "helion_resident_layernorm_native.c",
            _DEVICE_DIR / "helion_resident_symmetric_requant_native.c"]
    r = subprocess.run(
        ["cc", "-std=c11", "-fPIC", "-shared", "-ffp-contract=off",
         "-I", str(_DEVICE_DIR), *[str(s) for s in srcs], "-o", str(so), "-lm"],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"native build failed:\n{r.stderr}")
    return ctypes.CDLL(str(so))


class _NativeEntry:
    """ctypes binding of the multi-input helion_resident_kernel_entry, plus one
    driver per LayerNorm mode. 528 passes gamma/beta as ordinary in1/in2 operands
    and eps in the entry signature; 527 reads in0 (LN out fp32) and writes the
    776B envelope out0."""

    def __init__(self, lib):
        self.fn = lib.helion_resident_kernel_entry
        self.fn.restype = ctypes.c_int
        self.fn.argtypes = [
            ctypes.c_int,  # mode
            ctypes.c_int, ctypes.c_int, ctypes.c_int,  # M, N, K
            ctypes.c_float,  # eps
            ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int,  # in0
            ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int,  # in1
            ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int,  # in2
            ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int,  # out0
        ]

    @staticmethod
    def _buf(b: bytes):
        arr = (ctypes.c_ubyte * len(b)).from_buffer_copy(b)
        return arr, ctypes.cast(arr, ctypes.POINTER(ctypes.c_ubyte))

    _NULL = ctypes.POINTER(ctypes.c_ubyte)()

    # ---- 528: shape-generic fp32 LayerNorm --------------------------------
    def layernorm(self, x, gamma, beta, *, eps=_EPS):
        """528: in0 = x fp32 [M,N], in1 = gamma fp32 [N], in2 = beta fp32 [N];
        out0 = y fp32 [M,N]. eps rides the entry signature. Same kernel for both
        ln_1 and ln_2, only gamma/beta differ."""
        xf = np.ascontiguousarray(x, dtype=np.float32)
        M, N = xf.shape
        gf = np.ascontiguousarray(gamma, dtype=np.float32).reshape(-1)
        bf = np.ascontiguousarray(beta, dtype=np.float32).reshape(-1)
        _a, pa = self._buf(xf.tobytes())
        _g, pg = self._buf(gf.tobytes())
        _b, pb = self._buf(bf.tobytes())
        out = (ctypes.c_ubyte * (M * N * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.fn(528, M, N, 0, float(eps),
                     pa, M * N, pg, N, pb, N, pout, M * N)
        got = np.frombuffer(bytes(out), dtype=np.float32).reshape(M, N)
        return rc, got

    # ---- 527: LN out -> u8 envelope (forwards to frozen 516 core) ---------
    def ln_requant_envelope(self, x, M, N):
        """527: in0 = LN out fp32 [M,N] -> out0 = M*N + M*8 byte envelope
        (u8[M,N] ++ azp int32[M] ++ ascale fp32[M]) with the u8-domain zp,
        byte-identical to the frozen 516 core on the same input."""
        xf = np.ascontiguousarray(x, dtype=np.float32)
        _a, pa = self._buf(xf.tobytes())
        env_bytes = M * N + M * 8
        out = (ctypes.c_ubyte * env_bytes)()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.fn(527, M, N, 0, 0.0, pa, M * N,
                     self._NULL, 0, self._NULL, 0, pout, env_bytes)
        return rc, bytes(out)


# --------------------------------------------------------------------------
# mode 528: native fp32 LayerNorm reproduces the host oracle within F-B7 tol
# --------------------------------------------------------------------------
class TestNativeLayerNorm528(unittest.TestCase):
    """The native 528 kernel matches the strict-fp32 host oracle within the
    F-B7 fp32 tolerance, uses BIASED variance, and is ONE shape-generic kernel
    reused for ln_1/ln_2 with gamma/beta as ordinary affine operands."""

    def setUp(self):
        self.e = _NativeEntry(_build_native_kernels())

    def test_matches_host_oracle_within_fb7_tolerance(self):
        x = _rng_row(1)
        gamma = _rng_row(2).reshape(_HIDDEN)
        beta = _rng_row(3).reshape(_HIDDEN)
        rc, got = self.e.layernorm(x, gamma, beta)
        self.assertEqual(rc, abi.HEX_OK)
        golden = lnref.resident_layernorm(x, gamma, beta, eps=_EPS)
        self.assertEqual(got.shape, (1, _HIDDEN))
        np.testing.assert_allclose(got, golden, atol=_ATOL, rtol=_RTOL)

    def test_matches_torch_layer_norm(self):
        x = _rng_row(11)
        gamma = _rng_row(12).reshape(_HIDDEN)
        beta = _rng_row(13).reshape(_HIDDEN)
        rc, got = self.e.layernorm(x, gamma, beta)
        self.assertEqual(rc, abi.HEX_OK)
        ref = F.layer_norm(
            torch.from_numpy(x), (_HIDDEN,),
            weight=torch.from_numpy(gamma), bias=torch.from_numpy(beta),
            eps=_EPS).numpy()
        np.testing.assert_allclose(got, ref, atol=_ATOL, rtol=_RTOL)

    def test_uses_biased_variance_not_unbiased(self):
        # biased-var and (N-1)-unbiased-var LN differ measurably for N=768; the
        # native kernel must be the biased one.
        x = _rng_row(7)
        gamma = np.ones(_HIDDEN, dtype=np.float32)
        beta = np.zeros(_HIDDEN, dtype=np.float32)
        rc, got = self.e.layernorm(x, gamma, beta)
        self.assertEqual(rc, abi.HEX_OK)
        x64 = x.astype(np.float64)
        unbiased = ((x64 - x64.mean()) / np.sqrt(x64.var(ddof=1) + _EPS)
                    ).astype(np.float32)
        self.assertFalse(np.allclose(got, unbiased, atol=_ATOL, rtol=_RTOL))

    def test_same_kernel_serves_ln1_and_ln2(self):
        # one shape-generic kernel: two DIFFERENT gamma/beta produce the two
        # oracle results, so gamma/beta are ordinary operands (no bound constant).
        x = _rng_row(21)
        rc1, got1 = self.e.layernorm(x, _rng_row(22).reshape(_HIDDEN),
                                     _rng_row(23).reshape(_HIDDEN))
        rc2, got2 = self.e.layernorm(x, _rng_row(24).reshape(_HIDDEN),
                                     _rng_row(25).reshape(_HIDDEN))
        self.assertEqual((rc1, rc2), (abi.HEX_OK, abi.HEX_OK))
        np.testing.assert_allclose(
            got1, lnref.resident_layernorm(
                x, _rng_row(22).reshape(_HIDDEN), _rng_row(23).reshape(_HIDDEN),
                eps=_EPS), atol=_ATOL, rtol=_RTOL)
        np.testing.assert_allclose(
            got2, lnref.resident_layernorm(
                x, _rng_row(24).reshape(_HIDDEN), _rng_row(25).reshape(_HIDDEN),
                eps=_EPS), atol=_ATOL, rtol=_RTOL)
        self.assertFalse(np.array_equal(got1, got2))

    def test_gamma_beta_are_affine(self):
        # gamma=1,beta=0 -> pure normalize; gamma=2,beta=5 -> 2*normalize+5.
        x = _rng_row(31)
        _rc0, base = self.e.layernorm(
            x, np.ones(_HIDDEN, np.float32), np.zeros(_HIDDEN, np.float32))
        rc, aff = self.e.layernorm(
            x, np.full(_HIDDEN, 2.0, np.float32),
            np.full(_HIDDEN, 5.0, np.float32))
        self.assertEqual(rc, abi.HEX_OK)
        np.testing.assert_allclose(aff, base * 2.0 + 5.0,
                                   atol=_ATOL, rtol=_RTOL)


# --------------------------------------------------------------------------
# mode 527: forwards to the frozen 516 core; envelope judged RELATIONALLY
# --------------------------------------------------------------------------
class TestNativeLnRequant527(unittest.TestCase):
    """The native 527 kernel FORWARDS to the frozen 516 requant core (not a
    second arithmetic copy): its 776B envelope is byte-identical to what the 516
    core produces on the candidate's OWN LN output -- the F-B7.2 relational
    envelope discipline."""

    def setUp(self):
        self.e = _NativeEntry(_build_native_kernels())

    def _relational_envelope(self, ln_out: np.ndarray) -> bytes:
        """Recompute the frozen 516 requant on the candidate's OWN LN output and
        pack the 776B envelope (u8[1,N] ++ azp int32 u8-domain ++ ascale fp32)."""
        u8, azp_s8, ascale = mlpref.resident_requant_u8(ln_out, M=1, N=_HIDDEN)
        azp_u8 = int(azp_s8) + 128
        return (np.ascontiguousarray(u8, dtype=np.uint8).tobytes()
                + np.array([azp_u8], dtype=np.int32).tobytes()
                + np.array([ascale], dtype=np.float32).tobytes())

    def test_envelope_is_776_bytes(self):
        ln_out = lnref.resident_layernorm(
            _rng_row(41), _rng_row(42).reshape(_HIDDEN),
            _rng_row(43).reshape(_HIDDEN), eps=_EPS)
        rc, env = self.e.ln_requant_envelope(ln_out, 1, _HIDDEN)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(len(env), _ENVELOPE_BYTES)

    def test_envelope_byte_exact_relational(self):
        # drive 527 on a native-528 LN output, then judge the envelope by
        # recomputing the frozen 516 core on that SAME LN output (relational).
        x = _rng_row(51)
        _rc, ln_out = self.e.layernorm(
            x, _rng_row(52).reshape(_HIDDEN), _rng_row(53).reshape(_HIDDEN))
        rc, env = self.e.ln_requant_envelope(ln_out, 1, _HIDDEN)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(env, self._relational_envelope(ln_out))

    def test_527_byte_identical_to_516_core(self):
        # on the SAME input, 527 and the frozen 516 core (mode 516) produce the
        # identical envelope -- 527 forwards, it does not re-derive.
        e516 = _NativeEntry(_build_native_kernels())
        ln_out = lnref.resident_layernorm(
            _rng_row(61), _rng_row(62).reshape(_HIDDEN),
            _rng_row(63).reshape(_HIDDEN), eps=_EPS)
        _rc7, env527 = self.e.ln_requant_envelope(ln_out, 1, _HIDDEN)
        # mode 516 through the same dispatcher on the same input
        xb = np.ascontiguousarray(ln_out, dtype=np.float32).tobytes()
        _a, pa = _NativeEntry._buf(xb)
        env_bytes = _HIDDEN + 8
        out = (ctypes.c_ubyte * env_bytes)()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc516 = e516.fn(516, 1, _HIDDEN, 0, 0.0, pa, _HIDDEN,
                        _NativeEntry._NULL, 0, _NativeEntry._NULL, 0,
                        pout, env_bytes)
        self.assertEqual(rc516, abi.HEX_OK)
        self.assertEqual(env527, bytes(out))


# --------------------------------------------------------------------------
# legacy 513/519/526 unchanged; 518 + unknown still bad mode
# --------------------------------------------------------------------------
class TestLegacyModesUnchanged(unittest.TestCase):
    """Adding 528/527 must not disturb the frozen modes, and 518 + unknown
    selectors still fail loud."""

    def setUp(self):
        self.e = _NativeEntry(_build_native_kernels())

    def test_519_residual_still_adds(self):
        rng = np.random.default_rng(519)
        x = rng.standard_normal((1, 768)).astype(np.float32)
        proj = rng.standard_normal((1, 768)).astype(np.float32)
        _a, pa = _NativeEntry._buf(x.tobytes())
        _p, pp = _NativeEntry._buf(proj.tobytes())
        out = (ctypes.c_ubyte * (768 * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.e.fn(519, 1, 768, 0, 0.0, pa, 768, pp, 768,
                       _NativeEntry._NULL, 0, pout, 768)
        got = np.frombuffer(bytes(out), dtype=np.float32).reshape(1, 768)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertTrue(np.array_equal(got, mlpref.resident_residual_add(x, proj)))

    def test_518_is_bad_mode(self):
        x = (ctypes.c_float * 3)(1.0, 2.0, 3.0)
        rc = self.e.fn(518, 0, 0, 0, 0.0,
                       ctypes.cast(x, ctypes.POINTER(ctypes.c_ubyte)), 3,
                       _NativeEntry._NULL, 0, _NativeEntry._NULL, 0,
                       ctypes.cast(x, ctypes.POINTER(ctypes.c_ubyte)), 3)
        self.assertEqual(rc, abi.HEX_ERR_BAD_MODE)

    def test_unknown_mode_is_bad_mode(self):
        x = (ctypes.c_float * 3)(1.0, 2.0, 3.0)
        rc = self.e.fn(9999, 0, 0, 0, 0.0,
                       ctypes.cast(x, ctypes.POINTER(ctypes.c_ubyte)), 3,
                       _NativeEntry._NULL, 0, _NativeEntry._NULL, 0,
                       ctypes.cast(x, ctypes.POINTER(ctypes.c_ubyte)), 3)
        self.assertEqual(rc, abi.HEX_ERR_BAD_MODE)


# --------------------------------------------------------------------------
# zero-drift: ABI v3, 528/527 bound, 518 never bound; existing native sources
# --------------------------------------------------------------------------
class TestZeroDrift(unittest.TestCase):
    """ABI/resident-ABI versions, the 528/527 bindings, 518-absent and the three
    existing native source SHAs are unchanged by this segment."""

    def test_resident_abi_version_is_3(self):
        self.assertEqual(abi.RESIDENT_ENTRY_ABI_VERSION, 3)

    def test_528_527_bound_518_absent(self):
        self.assertEqual(abi.RESIDENT_KERNEL_MODES["f_a6_layernorm_f32"], 528)
        self.assertEqual(abi.RESIDENT_KERNEL_MODES["f_a6_ln_requant_u8"], 527)
        self.assertNotIn(518, abi.RESIDENT_VALID_MODES)

    def test_modes_512_526_still_bound(self):
        # the attention/MLP/Q8 modes keep their exact selectors.
        for name, sel in (("f_a3_q8_projection_m1", 513),
                          ("f_a4_requant_u8", 516),
                          ("f_a5_ctx_requant_u8", 526)):
            self.assertEqual(abi.RESIDENT_KERNEL_MODES[name], sel)


# --------------------------------------------------------------------------
# SDK-gated: the real resident-only DSP6 ELF exhibits the two LayerNorm kernels
# + the new fingerprint key + 512-526 zero-drift.
# --------------------------------------------------------------------------
_SDK = os.environ.get("HEXAGON_SDK_ROOT")


def _defined_symbols(so_path: Path) -> set[str]:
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
    undef: set[str] = set()
    for extra in ([], ["-D"]):
        out = subprocess.run(["nm", *extra, str(so_path)],
                             capture_output=True, text=True).stdout
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[-2] == "U":
                undef.add(parts[-1])
    return undef


def _text_symbols(so_path: Path) -> set[str]:
    text: set[str] = set()
    out = subprocess.run(["nm", str(so_path)],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] in ("T", "t"):
            text.add(parts[2])
    return text


@unittest.skipUnless(_SDK, "needs HEXAGON_SDK_ROOT (cross toolchain)")
class TestLayerNormKernelsInDsp6Elf(unittest.TestCase):
    """The real resident-only DSP6 ELF exhibits the two native LayerNorm kernels:
    each defined TEXT (not an undefined stub); 527 forwards to the frozen 516
    core in the same object; the fingerprint pins the new source SHA; 518 defines
    no symbol; and the frozen 512-526 identity keys are unchanged."""

    KERNEL = "/* resident kernels are fixed skel sources; kernel.c is empty */\n"

    def _build(self):
        w = Path(tempfile.mkdtemp(prefix="helion_f_a6_2_ronly_"))
        return hx.cross_compile_skel(self.KERNEL, "", w, omit_adapter_c=True,
                                     resident_only=True)

    def test_elf_is_dsp6(self):
        self.assertIn("DSP6", hx.assert_hexagon_elf(self._build().so_path))

    def test_new_ln_symbols_defined_text_not_undefined(self):
        so = self._build().so_path
        defined, undef, text = (_defined_symbols(so), _undefined_symbols(so),
                                _text_symbols(so))
        for sym in _NEW_LN_SYMBOLS:
            self.assertIn(sym, defined, f"{sym} not defined -> not native")
            self.assertIn(sym, text, f"{sym} is not a defined code routine")
            self.assertNotIn(sym, undef, f"{sym} is undefined -> unresolved stub")

    def test_527_forward_resolves_to_frozen_516_core_in_object(self):
        so = self._build().so_path
        text, undef = _text_symbols(so), _undefined_symbols(so)
        for sym in ("helion_resident_ln_requant_u8",
                    "helion_resident_requant_u8"):
            self.assertIn(sym, text)
            self.assertNotIn(sym, undef)

    def test_fingerprint_pins_layernorm_native_source(self):
        res = self._build()
        want = hx._sha256_file(
            _DEVICE_DIR / "helion_resident_layernorm_native.c")
        self.assertEqual(
            res.fingerprint.get("resident_layernorm_native_sha256"), want)
        self.assertIs(res.fingerprint.get("resident_only"), True)

    def test_frozen_512_526_source_shas_unchanged(self):
        # the LayerNorm TU is ADDED; the frozen Q8/MLP/attention source SHAs in
        # the fingerprint must be byte-identical to their on-disk content.
        res = self._build()
        for key, fname in (
                ("resident_q8_native_sha256", "helion_resident_q8_native.c"),
                ("resident_mlp_native_sha256", "helion_resident_mlp_native.c"),
                ("resident_attention_native_sha256",
                 "helion_resident_attention_native.c")):
            self.assertEqual(res.fingerprint.get(key),
                             hx._sha256_file(_DEVICE_DIR / fname))

    def test_mode_518_defines_no_symbol(self):
        so = self._build().so_path
        self.assertEqual([s for s in _defined_symbols(so) if "518" in s], [])


if __name__ == "__main__":
    unittest.main()
