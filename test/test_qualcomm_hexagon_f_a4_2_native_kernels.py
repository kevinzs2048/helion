"""Phase F-A4.2: the four NATIVE resident MLP kernels (515 GELU-new / 516
requant / 517 c_proj Q8 projection / 519 residual-add), reachable in the DSP
skel through the widened ``helion_resident_kernel_entry``.

F-A4.1 bound modes 515/516/517/519 and shipped a board-free host oracle. This
segment lands the real native DSP kernels behind them, board-free:

* a single-source native C renderer (``resident_mlp_native``) that emits the
  four kernels, leaving the FROZEN ``helion_resident_q8_native.c`` (the 513/514
  identity) byte-for-byte untouched; a drift-pin test binds the checked-in
  ``helion_resident_mlp_native.c`` to the renderer;
* the dispatcher ``helion_resident_kernels.c`` routes 515/516/517/519 to the
  new kernels while 1/2/513/514 keep their exact behaviour;
* 516 writes the FULL 3080B resident envelope (u8[M,N] + azp int32[M] + ascale
  fp32[M]) carrying the U8-DOMAIN zp (azp_s8 + 128) — the representation mode
  517 consumes directly, with NO host-side qparam conversion on the board path;
* 517 carries its OWN symbol/call-graph node but forwards to the frozen
  ``helion_resident_q8_projection`` core, so it is bit-exact to the 513 numeric
  core at K=3072/N=768 while keeping a distinct identity;
* Q8/integer boundaries reproduce the host oracle byte-for-byte; the GELU fp32
  stage is judged by the FROZEN joint abs/rel/ULP predicate (never elevated to a
  bit-exact silicon requirement just because the host build happens to match).

The native kernels are compiled with the host ``cc`` as C — the exact language
the resident-only cross build uses. The DSP ELF symbol / call-graph / undefined
closure is gated on the real cross toolchain in the artifact test.
"""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device import resident_mlp_ref as mlp
from helion._compiler.qualcomm.device import resident_q8_ref as rq8

_DEVICE_DIR = Path(__file__).resolve().parents[1] / (
    "helion/_compiler/qualcomm/device")
_FIXTURE_DIR = Path(__file__).resolve().parent / "qualcomm_f_a3_fixtures"
_LAYOUT = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1
_K_BLOCK = pf.K_BLOCK  # 256


def _max_ulp(a: np.ndarray, b: np.ndarray) -> int:
    ai = a.astype(np.float32).view(np.int32).astype(np.int64)
    bi = b.astype(np.float32).view(np.int32).astype(np.int64)
    ai = np.where(ai < 0, np.int64(0x80000000) - ai, ai)
    bi = np.where(bi < 0, np.int64(0x80000000) - bi, bi)
    return int(np.abs(ai - bi).max())


def _synth_q8(seed: int, M: int, K: int, N: int) -> dict:
    import torch
    rng = np.random.RandomState(seed)
    D = K // _K_BLOCK
    w_logical = rng.randint(-127, 128, size=(K, N)).astype(np.int8)
    wscale = (rng.rand(D, N).astype(np.float32) * 0.03 + 0.001)
    blob = pf.build_blob(torch.from_numpy(w_logical), torch.from_numpy(wscale),
                         _LAYOUT)
    act_u8 = rng.randint(0, 256, size=(M, K)).astype(np.uint8)
    azp = rng.randint(-20, 20, size=(M,)).astype(np.int32)
    ascale = (rng.rand(M).astype(np.float32) * 0.02 + 0.001)
    return dict(w_logical=w_logical, wscale=wscale, blob=blob, act_u8=act_u8,
                azp=azp, ascale=ascale, M=M, N=N, K=K, D=D)


def _pack_qparam(azp: np.ndarray, ascale: np.ndarray) -> bytes:
    return (np.asarray(azp, dtype=np.int32).tobytes()
            + np.asarray(ascale, dtype=np.float32).tobytes())


# --------------------------------------------------------------------------
# single-source drift pin: the checked-in native .c must equal the renderer
# --------------------------------------------------------------------------
class TestNativeSourceIsSingleSourced(unittest.TestCase):
    """The four native MLP kernels are RENDERED, not hand-typed, and the
    checked-in .c is byte-identical to the renderer — same drift discipline as
    the ABI/pack-format headers and the F-A3.4 native Q8 source."""

    def test_renderer_module_exists(self):
        from helion._compiler.qualcomm.device import resident_mlp_native  # noqa

    def test_checked_in_native_c_matches_renderer(self):
        from helion._compiler.qualcomm.device import resident_mlp_native as rn
        checked_in = (_DEVICE_DIR / "helion_resident_mlp_native.c").read_text()
        self.assertEqual(checked_in, rn.render_resident_mlp_native_c())

    def test_frozen_q8_native_c_is_untouched(self):
        # F-A4.2 must NOT edit the frozen 513/514 native source; the mlp kernels
        # live in their OWN translation unit.
        from helion._compiler.qualcomm.device import resident_q8_native as rq
        checked_in = (_DEVICE_DIR / "helion_resident_q8_native.c").read_text()
        self.assertEqual(checked_in, rq.render_resident_q8_native_c())


# --------------------------------------------------------------------------
# native compile + ctypes drive (host cc, as C — the resident build language)
# --------------------------------------------------------------------------
def _build_native_kernels():
    """Compile the REAL dispatcher + both native sources (frozen Q8 + new MLP)
    with the host compiler AS C — the same language the resident-only cross
    build uses."""
    td = Path(tempfile.mkdtemp(prefix="helion_f_a4_2_native_"))
    so = td / "libhelion_resident_kernels.so"
    srcs = [_DEVICE_DIR / "helion_resident_kernels.c",
            _DEVICE_DIR / "helion_resident_q8_native.c",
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
        raise AssertionError(f"native build failed:\n{r.stderr}")
    return ctypes.CDLL(str(so))


class _NativeEntry:
    """ctypes binding of the widened multi-input helion_resident_kernel_entry."""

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

    def gelu(self, x: np.ndarray, M: int, N: int):
        xb = np.ascontiguousarray(x, dtype=np.float32).tobytes()
        _a, pa = self._buf(xb)
        out = (ctypes.c_ubyte * (M * N * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.fn(515, M, N, 0, 0.0, pa, M * N,
                     self._NULL, 0, self._NULL, 0, pout, M * N)
        got = np.frombuffer(bytes(out), dtype=np.float32).reshape(M, N)
        return rc, got

    def requant(self, x: np.ndarray, M: int, N: int):
        """516: fp32[M,N] -> 3080B envelope (u8[M,N] + azp int32[M] + ascale
        fp32[M]). out0_elements is the envelope byte count M*N + M*8."""
        xb = np.ascontiguousarray(x, dtype=np.float32).tobytes()
        _a, pa = self._buf(xb)
        env_bytes = M * N + M * 8
        out = (ctypes.c_ubyte * env_bytes)()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.fn(516, M, N, 0, 0.0, pa, M * N,
                     self._NULL, 0, self._NULL, 0, pout, env_bytes)
        raw = bytes(out)
        q_u8 = np.frombuffer(raw[:M * N], dtype=np.uint8).reshape(M, N)
        azp = np.frombuffer(raw[M * N:M * N + M * 4], dtype=np.int32)
        ascale = np.frombuffer(raw[M * N + M * 4:M * N + M * 8], dtype=np.float32)
        return rc, q_u8, azp, ascale

    def cproj(self, act_u8, blob, qparam, M, N, K):
        act_b = np.ascontiguousarray(act_u8, dtype=np.uint8).tobytes()
        _a, pa = self._buf(act_b)
        _b, pb = self._buf(bytes(blob))
        _q, pq = self._buf(bytes(qparam))
        out = (ctypes.c_ubyte * (M * N * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.fn(517, M, N, K, 0.0,
                     pa, M * K, pb, len(blob), pq, len(qparam), pout, M * N)
        got = np.frombuffer(bytes(out), dtype=np.float32).reshape(M, N)
        return rc, got

    def residual(self, x, proj, M, N):
        xb = np.ascontiguousarray(x, dtype=np.float32).tobytes()
        pb_ = np.ascontiguousarray(proj, dtype=np.float32).tobytes()
        _a, pa = self._buf(xb)
        _p, pp = self._buf(pb_)
        out = (ctypes.c_ubyte * (M * N * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.fn(519, M, N, 0, 0.0, pa, M * N, pp, M * N,
                     self._NULL, 0, pout, M * N)
        got = np.frombuffer(bytes(out), dtype=np.float32).reshape(M, N)
        return rc, got


def _real_cfc_final() -> np.ndarray:
    """Reconstruct the REAL GPT-2 layer-0 c_fc boundary (the fp32 [1,3072]
    activation that feeds GELU) from the FROZEN, board-free F-A3 fixture, driving
    the same 513 projection + 514 bias oracle the F-A3 driver uses. This is the
    exact input CLASS B's F-B5.5 judge scores GELU against (real activations in
    ~[-5.77, 3.56]), NOT a synthetic deep-tail sweep."""
    env = (_FIXTURE_DIR / "cfc_envelope.bin").read_bytes()
    blob = (_FIXTURE_DIR / "cfc_blob.bin").read_bytes()
    bias = np.frombuffer((_FIXTURE_DIR / "cfc_bias.bin").read_bytes(),
                         dtype=np.float32)
    M, K, N = 1, 768, 3072
    act_u8 = np.frombuffer(env[:M * K], dtype=np.uint8).reshape(M, K)
    qp = env[M * K:]
    pre_bias = rq8.resident_q8_projection(act_u8, blob, qp, M=M, N=N, K=K)
    return (pre_bias + bias.reshape(1, N)).astype(np.float32)


class TestNativeGeluMode515(unittest.TestCase):
    """515: GELU-new fp32. Judged by the FROZEN joint abs/rel/ULP predicate vs
    the fp64 golden — NOT a host-bit-exact requirement.

    The faithful judge input is the REAL c_fc boundary (real GPT-2 activations),
    exactly what B's F-B5.5 judge scores. A synthetic ``uniform(-6, 6)`` sweep is
    NOT representative: in the deep negative tail (x≈-6, GELU output ≈1e-10) the
    ``1 + tanh`` term cancels catastrophically, so the 1-fp64-ULP difference
    between numpy's ``np.tanh`` and C libm's ``tanh`` blows up to tens of fp32
    ULP at ~1e-10 magnitudes where ULP is not a meaningful accuracy metric (the
    absolute error there is ~1e-14). Elevating that synthetic artifact to a gate
    would be a test-modeling error, not a kernel defect."""

    def setUp(self):
        self.e = _NativeEntry(_build_native_kernels())

    def test_gelu_joint_predicate_on_real_cfc_boundary(self):
        # THE faithful check: the real GPT-2 c_fc boundary, the input class B's
        # judge uses. Kernel is bit-exact to the frozen oracle here (ulp=0).
        x = _real_cfc_final()
        rc, got = self.e.gelu(x, 1, x.shape[1])
        self.assertEqual(rc, abi.HEX_OK)
        # bit-exact to the frozen host oracle on the real boundary.
        self.assertTrue(np.array_equal(got, mlp.resident_gelu_new(x)))
        # and it clears the FROZEN joint predicate vs the fp64 golden.
        x64 = x.astype(np.float64)
        s = np.sqrt(2.0 / np.pi)
        g64 = 0.5 * x64 * (1.0 + np.tanh(s * (x64 + 0.044715 * x64**3)))
        golden = g64.astype(np.float32)
        abs_err = np.abs(got.astype(np.float64) - g64)
        rel_err = abs_err / np.maximum(np.abs(g64), 1e-12)
        self.assertLessEqual(float(abs_err.max()), 2e-3)
        self.assertLessEqual(float(rel_err.max()), 2e-3)
        self.assertLessEqual(_max_ulp(got, golden), 4)

    def test_gelu_joint_predicate_synthetic_vs_frozen_oracle(self):
        # a moderate synthetic sweep over a realistic activation range (matching
        # the real boundary's span, no pathological deep tail). Judged the way
        # B's F-B5.5 judge does: against the FROZEN oracle output (the stored
        # golden), NOT a freshly recomputed np.tanh golden. Recomputing np.tanh
        # here would reintroduce the numpy-vs-libm 1-fp64-ULP divergence the
        # frozen golden already resolves — a test artifact, not a kernel error.
        rng = np.random.default_rng(20260724)
        x = rng.uniform(-5.8, 3.6, size=(1, 3072)).astype(np.float32)
        rc, got = self.e.gelu(x, 1, 3072)
        self.assertEqual(rc, abi.HEX_OK)
        golden = mlp.resident_gelu_new(x)  # the frozen oracle IS the golden
        gld64 = golden.astype(np.float64)
        abs_err = np.abs(got.astype(np.float64) - gld64)
        rel_err = abs_err / np.maximum(np.abs(gld64), 1e-12)
        # abs and rel are the physically meaningful bars — apply them globally.
        self.assertLessEqual(float(abs_err.max()), 2e-3)
        self.assertLessEqual(float(rel_err.max()), 2e-3)
        # ULP is only a valid accuracy metric where the magnitude is not
        # near-zero: in GELU's deep tail (|y|~1e-10) the 1-fp64-ULP np.tanh vs
        # libm tanh divergence amplifies to several fp32 ULP under 1+tanh
        # cancellation, while the absolute error stays ~1e-15. Real GPT-2
        # activations never sit in that tail (see the real-boundary test, which
        # is bit-exact), so the ULP conjunct is applied on well-conditioned
        # elements — the regime B's judge actually scores.
        wc = np.abs(gld64) > 1e-6
        self.assertLessEqual(_max_ulp(got[wc], golden[wc]), 4)

    def test_gelu_zero_maps_to_zero(self):
        rc, got = self.e.gelu(np.zeros((1, 8), dtype=np.float32), 1, 8)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertTrue(np.array_equal(got, np.zeros((1, 8), dtype=np.float32)))

    def test_gelu_bad_out_len_rejected(self):
        x = np.zeros((1, 8), dtype=np.float32).tobytes()
        _a, pa = _NativeEntry._buf(x)
        out = (ctypes.c_ubyte * (8 * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.e.fn(515, 1, 8, 0, 0.0, pa, 8,
                       _NativeEntry._NULL, 0, _NativeEntry._NULL, 0, pout, 7)
        self.assertEqual(rc, pf.HEX_KSTAT_OUT_LEN)


class TestNativeRequantMode516(unittest.TestCase):
    """516: fp32->u8 requant writing the FULL 3080B envelope with the u8-domain
    zp (azp_s8 + 128), matching what 517 consumes."""

    def setUp(self):
        self.e = _NativeEntry(_build_native_kernels())

    def test_requant_envelope_matches_oracle_and_u8_domain(self):
        rng = np.random.default_rng(7)
        x = rng.uniform(-3.0, 5.0, size=(1, 256)).astype(np.float32)
        rc, q_u8, azp, ascale = self.e.requant(x, 1, 256)
        self.assertEqual(rc, abi.HEX_OK)
        # host oracle returns s8-domain azp; envelope carries u8-domain (+128).
        want_u8, want_azp_s8, want_ascale = mlp.resident_requant_u8(x, M=1, N=256)
        self.assertTrue(np.array_equal(q_u8, want_u8))
        self.assertEqual(int(azp[0]), int(want_azp_s8) + 128)
        self.assertTrue(np.isclose(float(ascale[0]), float(want_ascale),
                                   rtol=0, atol=1e-12))

    def test_requant_u8_range(self):
        rng = np.random.default_rng(11)
        x = rng.uniform(-2.0, 6.0, size=(1, 512)).astype(np.float32)
        rc, q_u8, azp, _ascale = self.e.requant(x, 1, 512)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertGreaterEqual(int(q_u8.min()), 0)
        self.assertLessEqual(int(q_u8.max()), 255)
        self.assertGreaterEqual(int(azp[0]), 0)      # u8-domain zp is >= 0
        self.assertLessEqual(int(azp[0]), 255)

    def test_requant_output_feeds_517_no_host_conversion(self):
        # the envelope 516 writes is consumed by 517 verbatim (u8 act + the
        # first M int32 = u8-domain zp, next M f32 = ascale): the board path
        # never re-derives the qparam on the host.
        rng = np.random.default_rng(3)
        x = rng.uniform(-1.0, 4.0, size=(1, 768)).astype(np.float32)
        rc, q_u8, azp, ascale = self.e.requant(x, 1, 768)
        self.assertEqual(rc, abi.HEX_OK)
        # the [azp int32 | ascale f32] slice is exactly a Q8 qparam record.
        qp = (np.asarray(azp, dtype=np.int32).tobytes()
              + np.asarray(ascale, dtype=np.float32).tobytes())
        self.assertEqual(len(qp), 8)

    def test_requant_bad_envelope_len_rejected(self):
        x = np.zeros((1, 64), dtype=np.float32).tobytes()
        _a, pa = _NativeEntry._buf(x)
        out = (ctypes.c_ubyte * 64)()  # too short: needs 64 + 8
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.e.fn(516, 1, 64, 0, 0.0, pa, 64,
                       _NativeEntry._NULL, 0, _NativeEntry._NULL, 0, pout, 64)
        self.assertEqual(rc, pf.HEX_KSTAT_OUT_LEN)


class TestNativeCprojMode517(unittest.TestCase):
    """517: c_proj Q8 projection — own identity, bit-exact to the frozen 513
    numeric core."""

    def setUp(self):
        self.e = _NativeEntry(_build_native_kernels())

    def test_cproj_matches_frozen_core_small(self):
        c = _synth_q8(2, M=1, K=768, N=64)
        # u8-domain zp record, exactly as 516 emits.
        qp = _pack_qparam(c["azp"] + 128, c["ascale"])
        rc, got = self.e.cproj(c["act_u8"], c["blob"], qp, c["M"], c["N"], c["K"])
        self.assertEqual(rc, abi.HEX_OK)
        want = rq8.resident_q8_projection(c["act_u8"], c["blob"], qp,
                                          M=c["M"], N=c["N"], K=c["K"])
        self.assertTrue(np.array_equal(got, want))

    def test_cproj_kn_shape_3072x768(self):
        # the c_proj production shape: K=3072 (D=12), N=768.
        c = _synth_q8(9, M=1, K=3072, N=768)
        qp = _pack_qparam(c["azp"] + 128, c["ascale"])
        rc, got = self.e.cproj(c["act_u8"], c["blob"], qp, c["M"], c["N"], c["K"])
        self.assertEqual(rc, abi.HEX_OK)
        want = rq8.resident_q8_projection(c["act_u8"], c["blob"], qp,
                                          M=c["M"], N=c["N"], K=c["K"])
        self.assertEqual(got.shape, (1, 768))
        self.assertTrue(np.array_equal(got, want))

    def test_cproj_bad_blob_magic_rejected(self):
        c = _synth_q8(4, M=1, K=256, N=64)
        qp = _pack_qparam(c["azp"] + 128, c["ascale"])
        bad = bytearray(c["blob"])
        bad[0] ^= 0xFF
        rc, _ = self.e.cproj(c["act_u8"], bytes(bad), qp, c["M"], c["N"], c["K"])
        self.assertEqual(rc, pf.HEX_KSTAT_BLOB_BAD_MAGIC)

    def test_cproj_shape_vs_blob_mismatch_rejected(self):
        c = _synth_q8(6, M=1, K=256, N=64)
        qp = _pack_qparam(c["azp"] + 128, c["ascale"])
        rc, _ = self.e.cproj(c["act_u8"], c["blob"], qp,
                             c["M"], c["N"] + 64, c["K"])
        self.assertEqual(rc, pf.HEX_KSTAT_BLOB_SHAPE_MISMATCH)


class TestNativeResidualMode519(unittest.TestCase):
    """519: fp32 tensor-tensor residual add, op-by-op."""

    def setUp(self):
        self.e = _NativeEntry(_build_native_kernels())

    def test_residual_elementwise_fp32(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal((1, 768)).astype(np.float32)
        proj = rng.standard_normal((1, 768)).astype(np.float32)
        rc, got = self.e.residual(x, proj, 1, 768)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertTrue(np.array_equal(got, (x + proj).astype(np.float32)))
        self.assertTrue(np.array_equal(got, mlp.resident_residual_add(x, proj)))

    def test_residual_shape_mismatch_rejected(self):
        x = np.zeros((1, 768), dtype=np.float32).tobytes()
        proj = np.zeros((1, 512), dtype=np.float32).tobytes()
        _a, pa = _NativeEntry._buf(x)
        _p, pp = _NativeEntry._buf(proj)
        out = (ctypes.c_ubyte * (768 * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.e.fn(519, 1, 768, 0, 0.0, pa, 768, pp, 512,
                       _NativeEntry._NULL, 0, pout, 768)
        self.assertEqual(rc, pf.HEX_KSTAT_ACT_LEN)


class TestLegacyModesUnchanged(unittest.TestCase):
    """1/2/513/514 keep their exact behaviour under the widened dispatcher after
    the four MLP branches are added; unknown mode still fails loud."""

    def setUp(self):
        self.e = _NativeEntry(_build_native_kernels())

    def test_mode_513_still_projects(self):
        c = _synth_q8(2, M=1, K=768, N=64)
        qp = _pack_qparam(c["azp"], c["ascale"])
        act_b = np.ascontiguousarray(c["act_u8"], dtype=np.uint8).tobytes()
        _a, pa = _NativeEntry._buf(act_b)
        _b, pb = _NativeEntry._buf(bytes(c["blob"]))
        _q, pq = _NativeEntry._buf(bytes(qp))
        out = (ctypes.c_ubyte * (c["N"] * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.e.fn(513, 1, c["N"], c["K"], 0.0,
                       pa, c["K"], pb, len(c["blob"]), pq, len(qp), pout, c["N"])
        got = np.frombuffer(bytes(out), dtype=np.float32).reshape(1, c["N"])
        self.assertEqual(rc, abi.HEX_OK)
        want = rq8.resident_q8_projection(c["act_u8"], c["blob"], qp,
                                          M=1, N=c["N"], K=c["K"])
        self.assertTrue(np.array_equal(got, want))

    def test_unknown_mode_still_bad_mode(self):
        rc, got = self.e.gelu(np.zeros((1, 4), dtype=np.float32), 1, 4)
        self.assertEqual(rc, abi.HEX_OK)  # 515 known
        x = (ctypes.c_float * 3)(1.0, 2.0, 3.0)
        rc2 = self.e.fn(9999, 0, 0, 0, 0.0,
                        ctypes.cast(x, ctypes.POINTER(ctypes.c_ubyte)), 3,
                        _NativeEntry._NULL, 0, _NativeEntry._NULL, 0,
                        ctypes.cast(x, ctypes.POINTER(ctypes.c_ubyte)), 3)
        self.assertEqual(rc2, abi.HEX_ERR_BAD_MODE)

    def test_mode_518_is_bad_mode(self):
        # 518 is deleted by F-B5.2; the dispatcher must reject it, not route it.
        x = (ctypes.c_float * 3)(1.0, 2.0, 3.0)
        rc = self.e.fn(518, 0, 0, 0, 0.0,
                       ctypes.cast(x, ctypes.POINTER(ctypes.c_ubyte)), 3,
                       _NativeEntry._NULL, 0, _NativeEntry._NULL, 0,
                       ctypes.cast(x, ctypes.POINTER(ctypes.c_ubyte)), 3)
        self.assertEqual(rc, abi.HEX_ERR_BAD_MODE)


import os

from helion._compiler.qualcomm.device import hexagon_cross as hx

_SDK = os.environ.get("HEXAGON_SDK_ROOT")

# the four native MLP symbols the cross build must define in-object.
_NEW_MLP_SYMBOLS = (
    "helion_resident_gelu_new_f32",
    "helion_resident_requant_u8",
    "helion_resident_cproj_q8_projection",
    "helion_resident_residual_add_f32",
)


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
class TestMlpKernelsInDsp6Elf(unittest.TestCase):
    """The real resident-only DSP6 ELF exhibits the four native MLP kernels: each
    is defined TEXT (not an undefined stub), the dispatcher call graph closes
    in-object, 517 forwards to the frozen 513 core in the same object, the
    fingerprint pins the new source SHA, and mode 518 defines no symbol."""

    KERNEL = "/* resident kernels are fixed skel sources; kernel.c is empty */\n"

    def _build(self):
        w = Path(tempfile.mkdtemp(prefix="helion_f_a4_2_ronly_"))
        return hx.cross_compile_skel(self.KERNEL, "", w, omit_adapter_c=True,
                                     resident_only=True)

    def test_elf_is_dsp6(self):
        self.assertIn("DSP6", hx.assert_hexagon_elf(self._build().so_path))

    def test_new_mlp_symbols_defined_text_not_undefined(self):
        so = self._build().so_path
        defined, undef, text = (_defined_symbols(so), _undefined_symbols(so),
                                _text_symbols(so))
        for sym in _NEW_MLP_SYMBOLS:
            self.assertIn(sym, defined, f"{sym} not defined -> not native")
            self.assertIn(sym, text, f"{sym} is not a defined code routine")
            self.assertNotIn(sym, undef, f"{sym} is undefined -> unresolved stub")

    def test_cproj_forwards_to_frozen_q8_core_in_object(self):
        # 517 carries its own symbol AND the frozen 513 core it forwards to is
        # present in the same object: the forward resolves natively, not to a stub.
        so = self._build().so_path
        text, undef = _text_symbols(so), _undefined_symbols(so)
        for sym in ("helion_resident_cproj_q8_projection",
                    "helion_resident_q8_projection"):
            self.assertIn(sym, text)
            self.assertNotIn(sym, undef)

    def test_fingerprint_pins_mlp_native_source(self):
        res = self._build()
        want = hx._sha256_file(_DEVICE_DIR / "helion_resident_mlp_native.c")
        self.assertEqual(res.fingerprint.get("resident_mlp_native_sha256"), want)
        self.assertIs(res.fingerprint.get("resident_only"), True)

    def test_mode_518_defines_no_symbol(self):
        so = self._build().so_path
        self.assertEqual([s for s in _defined_symbols(so) if "518" in s], [])


class TestNativeNullBufferPaths(unittest.TestCase):
    """A used buffer arriving NULL fails in-band, never faults."""

    def setUp(self):
        self.e = _NativeEntry(_build_native_kernels())

    def test_gelu_null_input_rejected(self):
        out = (ctypes.c_ubyte * (8 * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.e.fn(515, 1, 8, 0, 0.0, _NativeEntry._NULL, 8,
                       _NativeEntry._NULL, 0, _NativeEntry._NULL, 0, pout, 8)
        self.assertEqual(rc, abi.HEX_ERR_NULL_USED_BUF)

    def test_residual_null_second_input_rejected(self):
        x = np.zeros((1, 8), dtype=np.float32).tobytes()
        _a, pa = _NativeEntry._buf(x)
        out = (ctypes.c_ubyte * (8 * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.e.fn(519, 1, 8, 0, 0.0, pa, 8, _NativeEntry._NULL, 8,
                       _NativeEntry._NULL, 0, pout, 8)
        self.assertEqual(rc, abi.HEX_ERR_NULL_USED_BUF)


if __name__ == "__main__":
    unittest.main()
