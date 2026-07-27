"""Phase F-A3.4b: the NATIVE resident Q8 projection (mode 513) + bias-add (mode
514), reachable in the DSP skel through a multi-input ``helion_resident_kernel_
entry``.

``dd94f1da`` was adjudicated ``NOT_BOARD_READY / native_resident_q8_path_missing``
because 513/514 existed only as header defines + a host oracle -- there was no
native DSP kernel behind them, and the resident dispatcher's C entry could carry
one input, not K1's three. This segment lands the real thing, board-free:

* a single-source native C renderer (``resident_q8_native``) that emits the Q8
  projection core (reusing the FROZEN Phase-D/E op ordering byte-for-byte from
  ``q8_fused_projection_emit``) and a renamed resident blob validator (reusing
  ``pack_format.BLOB_CHECK_C`` so the section/geometry/layout gate is ONE
  definition), with a drift-pin test binding the checked-in .c to the renderer;
* a widened ``helion_resident_kernel_entry`` that routes mode 513 to the native
  Q8 projection (activation + packed blob + qparam -> resident pre_bias) and
  mode 514 to the native bias-add (resident pre_bias + resident bias -> resident
  final), while modes 1/2 keep their exact scalar behaviour;
* full K x N bit-exact reproduction of the native projection against the host
  oracle ``resident_q8_ref`` on Worker-B's FROZEN real GPT-2 layer-0 blob (all
  3072 x (768/256) elements, no sampling), and the exception paths a corrupt
  descriptor / blob / length must fail on.

The native kernels are compiled with the HOST ``cc`` as C -- the exact language
the resident-only cross build uses (the C driver, not clang++). The DSP ELF
symbol/call-graph closure is gated on the cross toolchain in the artifact test.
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
from helion._compiler.qualcomm.device import resident_q8_ref as rq8

_DEVICE_DIR = Path(__file__).resolve().parents[1] / (
    "helion/_compiler/qualcomm/device")
_FIXTURE_DIR = Path(__file__).resolve().parent / "qualcomm_f_a3_fixtures"
_LAYOUT = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1
_K_BLOCK = pf.K_BLOCK  # 256


def _synth_q8(seed: int, M: int, K: int, N: int) -> dict:
    """Deterministic small Q8 case (same recipe as F-A3.2's resident_q8 test)."""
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
    bias = (rng.rand(N).astype(np.float32) * 2.0 - 1.0).astype(np.float32)
    return dict(w_logical=w_logical, wscale=wscale, blob=blob, act_u8=act_u8,
                azp=azp, ascale=ascale, bias=bias, M=M, N=N, K=K, D=D)


def _pack_qparam(azp: np.ndarray, ascale: np.ndarray) -> bytes:
    return (np.asarray(azp, dtype=np.int32).tobytes()
            + np.asarray(ascale, dtype=np.float32).tobytes())


# --------------------------------------------------------------------------
# single-source drift pin: the checked-in native .c must equal the renderer
# --------------------------------------------------------------------------
class TestNativeSourceIsSingleSourced(unittest.TestCase):
    """The native Q8 kernels are RENDERED from the proven cores, not hand-typed,
    and the checked-in .c is byte-identical to the renderer output. This is the
    same drift discipline as the ABI/pack-format headers."""

    def test_renderer_module_exists(self):
        from helion._compiler.qualcomm.device import resident_q8_native  # noqa

    def test_checked_in_native_c_matches_renderer(self):
        from helion._compiler.qualcomm.device import resident_q8_native as rn
        checked_in = (_DEVICE_DIR / "helion_resident_q8_native.c").read_text()
        self.assertEqual(checked_in, rn.render_resident_q8_native_c())

    def test_native_reuses_frozen_projection_op_order(self):
        # the projection core must be the FROZEN emitter core verbatim (D
        # ascending, separate fp32 mul/add, ascale once) -- not a re-derivation.
        from helion._compiler.qualcomm import q8_fused_projection_emit as fe
        from helion._compiler.qualcomm.device import resident_q8_native as rn
        core = fe.emit_q8_fused_projection_slow_c("_probe").replace(
            'extern "C" ', "")
        # the distinctive frozen lines survive into the rendered native source.
        rendered = rn.render_resident_q8_native_c()
        for line in ("float acc = 0.0f;", "acc = acc + term;",
                     "out[m * N + n] = acc * ascale[m];"):
            self.assertIn(line, core)
            self.assertIn(line, rendered)

    def test_native_reuses_pack_format_blob_check(self):
        # the blob validator is pack_format.BLOB_CHECK_C, RENAMED so it cannot
        # collide with the legacy JIT hpk_check that links into the same skel.
        from helion._compiler.qualcomm.device import resident_q8_native as rn
        rendered = rn.render_resident_q8_native_c()
        self.assertIn("helion_resident_hpk_check", rendered)
        self.assertNotIn("int hpk_check(", rendered)  # no colliding symbol


# --------------------------------------------------------------------------
# native compile + ctypes drive (host cc, as C -- the resident build language)
# --------------------------------------------------------------------------
def _build_native_kernels():
    """Compile the REAL helion_resident_kernels.c (+ the native Q8 source it
    links) with the host compiler AS C -- the same language the resident-only
    cross build uses. Proves the native modes on the source the DSP builds."""
    td = Path(tempfile.mkdtemp(prefix="helion_f_a3_4_native_"))
    so = td / "libhelion_resident_kernels.so"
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
            ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int,  # in0, in0_elements
            ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int,  # in1, in1_elements
            ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int,  # in2, in2_elements
            ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int,  # out0, out0_elements
        ]

    @staticmethod
    def _buf(b: bytes):
        arr = (ctypes.c_ubyte * len(b)).from_buffer_copy(b)
        return arr, ctypes.cast(arr, ctypes.POINTER(ctypes.c_ubyte))

    def projection(self, act_u8, blob, qparam, M, N, K):
        act_b = np.ascontiguousarray(act_u8, dtype=np.uint8).tobytes()
        _a, pa = self._buf(act_b)
        _b, pb = self._buf(bytes(blob))
        _q, pq = self._buf(bytes(qparam))
        out = (ctypes.c_ubyte * (M * N * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.fn(513, M, N, K, 0.0,
                     pa, M * K, pb, len(blob), pq, len(qparam), pout, M * N)
        got = np.frombuffer(bytes(out), dtype=np.float32).reshape(M, N)
        return rc, got

    def bias_add(self, pre, bias, M, N):
        pre_b = np.ascontiguousarray(pre, dtype=np.float32).tobytes()
        bias_b = np.ascontiguousarray(bias, dtype=np.float32).tobytes()
        _p, pp = self._buf(pre_b)
        _bi, pbi = self._buf(bias_b)
        out = (ctypes.c_ubyte * (M * N * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.fn(514, M, N, 0, 0.0,
                     pp, M * N, pbi, N, ctypes.POINTER(ctypes.c_ubyte)(), 0,
                     pout, M * N)
        got = np.frombuffer(bytes(out), dtype=np.float32).reshape(M, N)
        return rc, got

    def scalar(self, mode, vals, eps):
        n = len(vals)
        in_buf = (ctypes.c_float * n)(*vals)
        out_buf = (ctypes.c_float * n)(*([0.0] * n))
        rc = self.fn(mode, 0, 0, 0, ctypes.c_float(eps),
                     ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_ubyte)), n,
                     ctypes.POINTER(ctypes.c_ubyte)(), 0,
                     ctypes.POINTER(ctypes.c_ubyte)(), 0,
                     ctypes.cast(out_buf, ctypes.POINTER(ctypes.c_ubyte)), n)
        return rc, list(out_buf)


class TestNativeProjectionMode513(unittest.TestCase):
    def setUp(self):
        self.e = _NativeEntry(_build_native_kernels())

    def test_projection_matches_host_oracle_small(self):
        c = _synth_q8(2, M=1, K=768, N=64)
        qp = _pack_qparam(c["azp"], c["ascale"])
        rc, got = self.e.projection(c["act_u8"], c["blob"], qp,
                                    c["M"], c["N"], c["K"])
        self.assertEqual(rc, abi.HEX_OK)
        want = rq8.resident_q8_projection(c["act_u8"], c["blob"], qp,
                                          M=c["M"], N=c["N"], K=c["K"])
        self.assertTrue(np.array_equal(got, want))

    def test_projection_multi_token(self):
        c = _synth_q8(5, M=3, K=512, N=128)
        qp = _pack_qparam(c["azp"], c["ascale"])
        rc, got = self.e.projection(c["act_u8"], c["blob"], qp,
                                    c["M"], c["N"], c["K"])
        self.assertEqual(rc, abi.HEX_OK)
        want = rq8.resident_q8_projection(c["act_u8"], c["blob"], qp,
                                          M=c["M"], N=c["N"], K=c["K"])
        self.assertTrue(np.array_equal(got, want))

    def test_projection_full_kxn_on_frozen_real_blob(self):
        # FULL reproduction over Worker-B's frozen real GPT-2 layer-0 mlp.c_fc
        # blob -- every one of the N=3072 columns x D groups, no sampling.
        blob = (_FIXTURE_DIR / "cfc_blob.bin").read_bytes()
        env = (_FIXTURE_DIR / "cfc_envelope.bin").read_bytes()
        M, K, N = 1, 768, 3072
        act_u8 = np.frombuffer(env[:M * K], dtype=np.uint8)
        qp = env[M * K:]
        rc, got = self.e.projection(act_u8, blob, qp, M, N, K)
        self.assertEqual(rc, abi.HEX_OK)
        want = rq8.resident_q8_projection(act_u8, blob, qp, M=M, N=N, K=K)
        self.assertEqual(got.shape, (M, N))
        self.assertTrue(np.array_equal(got, want),
                        "native mode 513 must reproduce the host oracle on the "
                        "frozen real blob bit-for-bit over all K x N")


class TestNativeBiasAddMode514(unittest.TestCase):
    def setUp(self):
        self.e = _NativeEntry(_build_native_kernels())

    def test_bias_add_matches_oracle(self):
        c = _synth_q8(1, M=1, K=256, N=64)
        qp = _pack_qparam(c["azp"], c["ascale"])
        pre = rq8.resident_q8_projection(c["act_u8"], c["blob"], qp,
                                         M=c["M"], N=c["N"], K=c["K"])
        rc, got = self.e.bias_add(pre, c["bias"], c["M"], c["N"])
        self.assertEqual(rc, abi.HEX_OK)
        want = rq8.resident_bias_add(pre, c["bias"])
        self.assertTrue(np.array_equal(got, want))

    def test_bias_add_full_on_frozen_final(self):
        blob = (_FIXTURE_DIR / "cfc_blob.bin").read_bytes()
        env = (_FIXTURE_DIR / "cfc_envelope.bin").read_bytes()
        bias = np.frombuffer((_FIXTURE_DIR / "cfc_bias.bin").read_bytes(),
                             dtype=np.float32)
        M, K, N = 1, 768, 3072
        act_u8 = np.frombuffer(env[:M * K], dtype=np.uint8)
        qp = env[M * K:]
        pre = rq8.resident_q8_projection(act_u8, blob, qp, M=M, N=N, K=K)
        rc, got = self.e.bias_add(pre, bias, M, N)
        self.assertEqual(rc, abi.HEX_OK)
        want = rq8.resident_bias_add(pre, bias)
        self.assertTrue(np.array_equal(got, want))


class TestNativeScalarModesUnchanged(unittest.TestCase):
    """Modes 1/2 keep their exact F-A1 scalar behaviour under the widened
    entry -- the legacy resident kernels are not disturbed."""

    def setUp(self):
        self.e = _NativeEntry(_build_native_kernels())

    def test_mode_1_adds(self):
        rc, out = self.e.scalar(1, [1.0, 2.0, 3.0], 10.0)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(out, [11.0, 12.0, 13.0])

    def test_mode_2_multiplies(self):
        rc, out = self.e.scalar(2, [1.0, 2.0, 3.0], 3.0)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(out, [3.0, 6.0, 9.0])

    def test_mode_0_bad_mode(self):
        rc, out = self.e.scalar(0, [1.0, 2.0, 3.0], 10.0)
        self.assertEqual(rc, abi.HEX_ERR_BAD_MODE)
        self.assertEqual(out, [0.0, 0.0, 0.0])


class TestNativeExceptionPaths(unittest.TestCase):
    """A corrupt blob / mismatched length must fail in-band; the native kernel
    never reads past a validated section."""

    def setUp(self):
        self.e = _NativeEntry(_build_native_kernels())
        self.c = _synth_q8(7, M=1, K=256, N=64)
        self.qp = _pack_qparam(self.c["azp"], self.c["ascale"])

    def test_bad_blob_magic_rejected(self):
        bad = bytearray(self.c["blob"])
        bad[0] ^= 0xFF  # corrupt HPK1 magic
        rc, _ = self.e.projection(self.c["act_u8"], bytes(bad), self.qp,
                                  self.c["M"], self.c["N"], self.c["K"])
        self.assertEqual(rc, pf.HEX_KSTAT_BLOB_BAD_MAGIC)

    def test_truncated_blob_rejected(self):
        rc, _ = self.e.projection(self.c["act_u8"], self.c["blob"][:64],
                                  self.qp, self.c["M"], self.c["N"],
                                  self.c["K"])
        self.assertEqual(rc, pf.HEX_KSTAT_BLOB_TRUNCATED)

    def test_wrong_shape_vs_blob_rejected(self):
        # ask for N that disagrees with the blob header -> shape mismatch.
        rc, _ = self.e.projection(self.c["act_u8"], self.c["blob"], self.qp,
                                  self.c["M"], self.c["N"] + 64, self.c["K"])
        self.assertEqual(rc, pf.HEX_KSTAT_BLOB_SHAPE_MISMATCH)

    def test_bad_activation_length_rejected(self):
        # in0_elements != M*K -> the activation-length gate fires before compute.
        act_b = np.ascontiguousarray(self.c["act_u8"], dtype=np.uint8).tobytes()
        _a, pa = _NativeEntry._buf(act_b)
        _b, pb = _NativeEntry._buf(bytes(self.c["blob"]))
        _q, pq = _NativeEntry._buf(bytes(self.qp))
        out = (ctypes.c_ubyte * (self.c["N"] * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.e.fn(513, self.c["M"], self.c["N"], self.c["K"], 0.0,
                       pa, self.c["M"] * self.c["K"] + 1,  # wrong count
                       pb, len(self.c["blob"]), pq, len(self.qp),
                       pout, self.c["M"] * self.c["N"])
        self.assertEqual(rc, pf.HEX_KSTAT_ACT_LEN)


if __name__ == "__main__":
    unittest.main()
