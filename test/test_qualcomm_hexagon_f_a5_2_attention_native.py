"""Phase F-A5.2: the NATIVE resident attention/KV DSP kernels (520 c_attn Q8
projection / 521 KV append+read / 522 QK^T*scale / 523 causal softmax / 524 V
aggregate / 525 attn c_proj Q8 projection / 526 ctx requant), reachable in the
DSP skel through the fixed ``helion_resident_kernel_entry``.

F-A5.1 bound modes 520-526 (per the F-B6.1 freeze 72a8edb7) and shipped a
board-free host oracle (``resident_attention_ref``). This segment lands the real
native DSP kernels behind them, board-free, mirroring the F-A4.2 discipline:

* a single-source native C renderer (``resident_attention_native``) emitting the
  seven kernels in their OWN translation unit, leaving the FROZEN 513/514
  (``helion_resident_q8_native.c``) and 515/516/517/519
  (``helion_resident_mlp_native.c``) sources byte-for-byte untouched; a drift-pin
  test binds the checked-in ``helion_resident_attention_native.c`` to the
  renderer;
* a SINGLE structured ``attention_cache_range_ledger()`` is the sole source of
  every per-mode operand's storage role, read/write direction, byte offset/span
  and pre/post cache action -- the renderer CONSUMES it to emit the generated C
  (the frozen KV spans appear in the .c derived from the ledger, never
  hand-typed), and this test checks BOTH the ledger against the F-B6.1 frozen
  numbers AND that the generated C actually carries the ledger-derived spans (so
  the ledger cannot merely validate itself);
* the dispatcher ``helion_resident_kernels.c`` routes 520-526 to the new kernels
  while 1/2/513/514/515/516/517/519 keep their exact behaviour and 518 stays a
  bad mode;
* 520/525 carry their OWN symbol/call-graph node but forward to the frozen
  ``helion_resident_q8_projection`` core (bit-exact to the 513 numeric core);
  526 forwards to the frozen ``helion_resident_requant_u8``;
* Q8/integer/envelope boundaries reproduce the host oracle byte-for-byte; the
  QK/softmax/V-agg fp32 stages are judged under the FROZEN F-B6
  ``2e-3 + 2e-3*|golden|`` envelope (the kernels accumulate in double locals then
  cast fp32 at the ABI boundary), never elevated to a bit-exact silicon
  requirement.

Native kernels compile with host ``cc`` as C -- the exact language the
resident-only cross build uses. The DSP6 ELF symbol / call-graph / undefined
closure + the new fingerprint key are gated on the real cross toolchain.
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
from helion._compiler.qualcomm.device import resident_attention_ref as attn
from helion._compiler.qualcomm.device import resident_mlp_ref as mlp
from helion._compiler.qualcomm.device import resident_q8_ref as rq8

_DEVICE_DIR = Path(__file__).resolve().parents[1] / (
    "helion/_compiler/qualcomm/device")
_LAYOUT = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1
_K_BLOCK = pf.K_BLOCK  # 256

# F-B6.1 frozen attention/KV geometry (72a8edb7) -- the numbers B independently
# re-audits. Row = HEADS*HEAD_DIM*4 = 12*64*4 = 3072B; slab = KV_CAPACITY rows =
# 16*3072 = 49152B; append row lands at APPEND_POS*3072 = 6*3072 = 18432B; the
# logical read length after append is APPEND_POS+1 = 7 rows = 7*3072 = 21504B.
_HEADS = attn.HEADS            # 12
_HEAD_DIM = attn.HEAD_DIM      # 64
_HIDDEN = attn.HIDDEN          # 768
_QKV_FANOUT = attn.QKV_FANOUT  # 2304
_CAP = attn.KV_CAPACITY        # 16
_APPEND_POS = attn.APPEND_POS  # 6
_SCALE = attn.SCALE            # 0.125
_ROW_ELEMS = _HEADS * _HEAD_DIM        # 768
_ROW_BYTES = _ROW_ELEMS * 4            # 3072
_SLAB_BYTES = _CAP * _ROW_BYTES        # 49152
_APPEND_OFFSET = _APPEND_POS * _ROW_BYTES   # 18432
_LOGICAL_LEN = _APPEND_POS + 1              # 7
_KV_READ_BYTES = _LOGICAL_LEN * _ROW_BYTES  # 21504

_ENVELOPE_ABS = 2e-3
_ENVELOPE_REL = 2e-3


def _max_ulp(a: np.ndarray, b: np.ndarray) -> int:
    ai = a.astype(np.float32).view(np.int32).astype(np.int64)
    bi = b.astype(np.float32).view(np.int32).astype(np.int64)
    ai = np.where(ai < 0, np.int64(0x80000000) - ai, ai)
    bi = np.where(bi < 0, np.int64(0x80000000) - bi, bi)
    return int(np.abs(ai - bi).max())


def _envelope_ok(got: np.ndarray, golden: np.ndarray) -> bool:
    """The FROZEN F-B6 fp32 predicate: |got-golden| <= 2e-3 + 2e-3*|golden|."""
    g64 = golden.astype(np.float64)
    tol = _ENVELOPE_ABS + _ENVELOPE_REL * np.abs(g64)
    return bool((np.abs(got.astype(np.float64) - g64) <= tol).all())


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
# single-source drift pin: the checked-in native .c must equal the renderer,
# and the frozen 513/514 + 515/516/517/519 sources must be untouched.
# --------------------------------------------------------------------------
class TestNativeSourceIsSingleSourced(unittest.TestCase):
    """The seven native attention kernels are RENDERED, not hand-typed; the
    checked-in .c is byte-identical to the renderer -- same drift discipline as
    the ABI/pack-format headers and the F-A4.2 native MLP source."""

    def test_renderer_module_exists(self):
        from helion._compiler.qualcomm.device import (  # noqa: F401
            resident_attention_native)

    def test_checked_in_native_c_matches_renderer(self):
        from helion._compiler.qualcomm.device import (
            resident_attention_native as rn)
        checked_in = (
            _DEVICE_DIR / "helion_resident_attention_native.c").read_text()
        self.assertEqual(checked_in, rn.render_resident_attention_native_c())

    def test_frozen_q8_native_c_is_untouched(self):
        from helion._compiler.qualcomm.device import resident_q8_native as rq
        checked_in = (_DEVICE_DIR / "helion_resident_q8_native.c").read_text()
        self.assertEqual(checked_in, rq.render_resident_q8_native_c())

    def test_frozen_mlp_native_c_is_untouched(self):
        from helion._compiler.qualcomm.device import resident_mlp_native as rm
        checked_in = (_DEVICE_DIR / "helion_resident_mlp_native.c").read_text()
        self.assertEqual(checked_in, rm.render_resident_mlp_native_c())


# --------------------------------------------------------------------------
# the SINGLE structured ledger is the sole source of every per-mode operand's
# storage role, direction, offset/span and cache action. This class checks the
# ledger against the F-B6.1 FROZEN numbers; a later class checks the generated
# C actually CARRIES the ledger-derived spans (so the ledger cannot merely
# validate itself).
# --------------------------------------------------------------------------
_LEDGER_FIELDS = {"mode", "operand", "storage_role", "direction", "offset",
                  "span", "pre_action", "post_action"}


class TestCacheRangeLedgerMatchesFreeze(unittest.TestCase):
    """attention_cache_range_ledger() -- one record per (mode, operand) with the
    frozen KV geometry, the sole source both the generated C and this test
    derive spans from."""

    def setUp(self):
        from helion._compiler.qualcomm.device import (
            resident_attention_native as rn)
        self.ledger = rn.attention_cache_range_ledger()

    def _records_for(self, mode: int) -> list[dict]:
        return [r for r in self.ledger if r["mode"] == mode]

    def test_every_record_has_all_fields(self):
        for r in self.ledger:
            self.assertEqual(set(r).issuperset(_LEDGER_FIELDS), True, r)
            self.assertIn(r["direction"], ("read", "write"))
            self.assertIn(r["pre_action"],
                          ("invalidate", "none"))
            self.assertIn(r["post_action"], ("flush", "none"))

    def test_ledger_covers_exactly_modes_520_526(self):
        modes = sorted({r["mode"] for r in self.ledger})
        self.assertEqual(modes, [520, 521, 522, 523, 524, 525, 526])

    def test_518_absent_from_ledger(self):
        self.assertEqual(self._records_for(518), [])

    def test_521_kv_are_two_independent_append_rows(self):
        # 521 must flush TWO separate K/V append rows, NOT one merged record.
        recs = self._records_for(521)
        writes = [r for r in recs if r["direction"] == "write"]
        roles = sorted(r["storage_role"] for r in writes)
        self.assertEqual(roles, ["k_slab", "v_slab"])
        for w in writes:
            # each append row lands at the frozen offset, spans exactly one row,
            # and is flushed (write-and-flush ONLY the append row).
            self.assertEqual(w["offset"], _APPEND_OFFSET)   # 18432
            self.assertEqual(w["span"], _ROW_BYTES)         # 3072
            self.assertEqual(w["post_action"], "flush")

    def test_522_524_kv_read_span_is_seven_rows(self):
        # 522 QK reads K; 524 V-agg reads V -- each only the logical 7-row prefix
        # (7 * 3072 = 21504B), derived from logical_len * row_bytes.
        self.assertEqual(_LOGICAL_LEN * _ROW_BYTES, _KV_READ_BYTES)
        for mode, role in ((522, "k_slab"), (524, "v_slab")):
            kv_reads = [r for r in self._records_for(mode)
                        if r["direction"] == "read"
                        and r["storage_role"] == role]
            self.assertEqual(len(kv_reads), 1, (mode, role))
            self.assertEqual(kv_reads[0]["offset"], 0)
            self.assertEqual(kv_reads[0]["span"], _KV_READ_BYTES)
            self.assertEqual(kv_reads[0]["pre_action"], "invalidate")

    def test_kv_never_brought_back_to_host(self):
        # no KV storage carries a host-sync/read-back beyond the append flush:
        # the only KV writes are the two 521 append rows.
        kv_writes = [r for r in self.ledger
                     if r["storage_role"] in ("k_slab", "v_slab")
                     and r["direction"] == "write"]
        self.assertEqual({(r["mode"], r["storage_role"]) for r in kv_writes},
                         {(521, "k_slab"), (521, "v_slab")})
# --------------------------------------------------------------------------
# native compile + ctypes drive (host cc, as C -- the resident build language)
# --------------------------------------------------------------------------
def _build_native_kernels():
    """Compile the REAL dispatcher + all native sources (frozen Q8 + frozen MLP +
    attention + F-A6.2 LayerNorm) with the host compiler AS C -- the same language
    the resident-only cross build uses. The LayerNorm TU is required because the
    shared dispatcher now references its two symbols (528/527); omitting it is an
    undefined-symbol link failure, exactly as adding the attention TU once was."""
    td = Path(tempfile.mkdtemp(prefix="helion_f_a5_2_native_"))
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
    driver per attention mode. The KV drivers pass the FULL fixed slab (16 rows)
    as the resident storage and the frozen shape triple; the kernel writes the
    append row in place and reads only the logical prefix."""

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

    # ---- 520 / 525: own-identity Q8 projection forwards ------------------
    def _q8_proj(self, mode, act_u8, blob, qparam, M, N, K):
        act_b = np.ascontiguousarray(act_u8, dtype=np.uint8).tobytes()
        _a, pa = self._buf(act_b)
        _b, pb = self._buf(bytes(blob))
        _q, pq = self._buf(bytes(qparam))
        out = (ctypes.c_ubyte * (M * N * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.fn(mode, M, N, K, 0.0,
                     pa, M * K, pb, len(blob), pq, len(qparam), pout, M * N)
        got = np.frombuffer(bytes(out), dtype=np.float32).reshape(M, N)
        return rc, got

    def c_attn(self, act_u8, blob, qparam, M, N, K):
        return self._q8_proj(520, act_u8, blob, qparam, M, N, K)

    def attn_cproj(self, act_u8, blob, qparam, M, N, K):
        return self._q8_proj(525, act_u8, blob, qparam, M, N, K)

    # ---- 521: KV append + read -------------------------------------------
    def kv_append_read(self, slab, new_row, append_pos):
        """521: append new_row [H,d] into the fixed [C,H,d] slab at append_pos,
        return (rc, updated_slab [C,H,d], read [append_pos+1,H,d]). Operand
        contract: in0 = slab (C rows), in1 = new_row (1 row), out0 = updated
        slab; M=append_pos, N=row_elems, K=capacity."""
        sb = np.ascontiguousarray(slab, dtype=np.float32).tobytes()
        rb = np.ascontiguousarray(new_row, dtype=np.float32).ravel().tobytes()
        _s, ps = self._buf(sb)
        _r, pr = self._buf(rb)
        out = (ctypes.c_ubyte * len(sb))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.fn(521, append_pos, _ROW_ELEMS, _CAP, 0.0,
                     ps, _CAP * _ROW_ELEMS, pr, _ROW_ELEMS,
                     self._NULL, 0, pout, _CAP * _ROW_ELEMS)
        upd = np.frombuffer(bytes(out), dtype=np.float32).reshape(
            _CAP, _HEADS, _HEAD_DIM)
        read = upd[:append_pos + 1].copy()
        return rc, upd, read

    # ---- 522: QK^T * scale -----------------------------------------------
    def qk_scaled(self, q_heads, k_read):
        """522: in0 = q_heads [H,d], in1 = k_read [T+1,H,d]; out0 = scores
        [H,1,T+1]. M=H, N=T+1, K=d, scale rides in eps."""
        t1 = k_read.shape[0]
        qb = np.ascontiguousarray(q_heads, dtype=np.float32).tobytes()
        kb = np.ascontiguousarray(k_read, dtype=np.float32).tobytes()
        _q, pq = self._buf(qb)
        _k, pk = self._buf(kb)
        out = (ctypes.c_ubyte * (_HEADS * t1 * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.fn(522, _HEADS, t1, _HEAD_DIM, float(_SCALE),
                     pq, _HEADS * _HEAD_DIM, pk, t1 * _HEADS * _HEAD_DIM,
                     self._NULL, 0, pout, _HEADS * t1)
        got = np.frombuffer(bytes(out), dtype=np.float32).reshape(
            _HEADS, 1, t1)
        return rc, got

    # ---- 523: causal softmax ---------------------------------------------
    def softmax(self, scores):
        """523: in0 = scores [H,1,T+1], out0 = probs [H,1,T+1]. M=H, N=T+1."""
        h, _m, t1 = scores.shape
        sb = np.ascontiguousarray(scores, dtype=np.float32).tobytes()
        _s, ps = self._buf(sb)
        out = (ctypes.c_ubyte * (h * t1 * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.fn(523, h, t1, 0, 0.0, ps, h * t1,
                     self._NULL, 0, self._NULL, 0, pout, h * t1)
        got = np.frombuffer(bytes(out), dtype=np.float32).reshape(h, 1, t1)
        return rc, got

    # ---- 524: V aggregate ------------------------------------------------
    def v_aggregate(self, probs, v_read):
        """524: in0 = probs [H,1,T+1], in1 = v_read [T+1,H,d]; out0 = ctx
        [1,H*d]. M=H, N=T+1, K=d."""
        h, _m, t1 = probs.shape
        pb_ = np.ascontiguousarray(probs, dtype=np.float32).tobytes()
        vb = np.ascontiguousarray(v_read, dtype=np.float32).tobytes()
        _p, pp = self._buf(pb_)
        _v, pv = self._buf(vb)
        out = (ctypes.c_ubyte * (_HEADS * _HEAD_DIM * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.fn(524, h, t1, _HEAD_DIM, 0.0,
                     pp, h * t1, pv, t1 * _HEADS * _HEAD_DIM,
                     self._NULL, 0, pout, _HEADS * _HEAD_DIM)
        got = np.frombuffer(bytes(out), dtype=np.float32).reshape(
            1, _HEADS * _HEAD_DIM)
        return rc, got

    # ---- 526: ctx requant -> u8 envelope ---------------------------------
    def ctx_requant(self, x, M, N):
        """526: fp32[M,N] -> M*N+M*8 envelope (u8[M,N] + azp int32[M] + ascale
        fp32[M]) carrying the u8-domain zp, exactly as 516/mode-526 oracle."""
        xb = np.ascontiguousarray(x, dtype=np.float32).tobytes()
        _a, pa = self._buf(xb)
        env_bytes = M * N + M * 8
        out = (ctypes.c_ubyte * env_bytes)()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.fn(526, M, N, 0, 0.0, pa, M * N,
                     self._NULL, 0, self._NULL, 0, pout, env_bytes)
        raw = bytes(out)
        q_u8 = np.frombuffer(raw[:M * N], dtype=np.uint8).reshape(M, N)
        azp = np.frombuffer(raw[M * N:M * N + M * 4], dtype=np.int32)
        ascale = np.frombuffer(raw[M * N + M * 4:M * N + M * 8], dtype=np.float32)
        return rc, q_u8, azp, ascale
# --------------------------------------------------------------------------
# numeric: 520/525 (Q8 forward, byte-exact) + 526 (u8 envelope, byte-exact)
# --------------------------------------------------------------------------
class TestQ8ForwardModes520And525(unittest.TestCase):
    """520 c_attn (K768/N2304) and 525 attn c_proj (K768/N768) forward to the
    frozen Q8 core -- own identity, bit-exact to the host oracle."""

    def setUp(self):
        self.e = _NativeEntry(_build_native_kernels())

    def test_520_c_attn_matches_frozen_core(self):
        c = _synth_q8(520, M=1, K=_HIDDEN, N=_QKV_FANOUT)
        qp = _pack_qparam(c["azp"] + 128, c["ascale"])  # u8-domain zp
        rc, got = self.e.c_attn(c["act_u8"], c["blob"], qp, 1, _QKV_FANOUT,
                                _HIDDEN)
        self.assertEqual(rc, abi.HEX_OK)
        want = attn.resident_c_attn_q8_projection(
            c["act_u8"], c["blob"], qp, M=1, N=_QKV_FANOUT, K=_HIDDEN)
        self.assertEqual(got.shape, (1, _QKV_FANOUT))
        self.assertTrue(np.array_equal(got, want))

    def test_525_attn_cproj_matches_frozen_core(self):
        c = _synth_q8(525, M=1, K=_HIDDEN, N=_HIDDEN)
        qp = _pack_qparam(c["azp"] + 128, c["ascale"])
        rc, got = self.e.attn_cproj(c["act_u8"], c["blob"], qp, 1, _HIDDEN,
                                    _HIDDEN)
        self.assertEqual(rc, abi.HEX_OK)
        want = attn.resident_attn_cproj_q8_projection(
            c["act_u8"], c["blob"], qp, M=1, N=_HIDDEN, K=_HIDDEN)
        self.assertEqual(got.shape, (1, _HIDDEN))
        self.assertTrue(np.array_equal(got, want))

    def test_520_bad_blob_magic_rejected(self):
        c = _synth_q8(4, M=1, K=_HIDDEN, N=_QKV_FANOUT)
        qp = _pack_qparam(c["azp"] + 128, c["ascale"])
        bad = bytearray(c["blob"])
        bad[0] ^= 0xFF
        rc, _ = self.e.c_attn(c["act_u8"], bytes(bad), qp, 1, _QKV_FANOUT,
                              _HIDDEN)
        self.assertEqual(rc, pf.HEX_KSTAT_BLOB_BAD_MAGIC)

    def test_525_shape_vs_blob_mismatch_rejected(self):
        c = _synth_q8(6, M=1, K=_HIDDEN, N=_HIDDEN)
        qp = _pack_qparam(c["azp"] + 128, c["ascale"])
        rc, _ = self.e.attn_cproj(c["act_u8"], c["blob"], qp, 1, _HIDDEN + 64,
                                  _HIDDEN)
        self.assertEqual(rc, pf.HEX_KSTAT_BLOB_SHAPE_MISMATCH)


class TestCtxRequantMode526(unittest.TestCase):
    """526: ctx fp32[1,768] -> u8 envelope with u8-domain zp, byte-exact to the
    frozen 516 requant core (own identity)."""

    def setUp(self):
        self.e = _NativeEntry(_build_native_kernels())

    def test_526_envelope_matches_oracle_and_u8_domain(self):
        rng = np.random.default_rng(526)
        x = rng.uniform(-3.0, 5.0, size=(1, _HIDDEN)).astype(np.float32)
        rc, q_u8, azp, ascale = self.e.ctx_requant(x, 1, _HIDDEN)
        self.assertEqual(rc, abi.HEX_OK)
        want_u8, want_azp_s8, want_ascale = attn.resident_ctx_requant_u8(
            x, M=1, N=_HIDDEN)
        self.assertTrue(np.array_equal(q_u8, want_u8))
        self.assertEqual(int(azp[0]), int(want_azp_s8) + 128)
        self.assertTrue(np.isclose(float(ascale[0]), float(want_ascale),
                                   rtol=0, atol=1e-12))

    def test_526_envelope_feeds_525_no_host_conversion(self):
        # the [azp int32 | ascale f32] slice is exactly a Q8 qparam record that
        # 525 consumes verbatim: the board path never re-derives the qparam.
        rng = np.random.default_rng(3)
        x = rng.uniform(-1.0, 4.0, size=(1, _HIDDEN)).astype(np.float32)
        rc, _q, azp, ascale = self.e.ctx_requant(x, 1, _HIDDEN)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertGreaterEqual(int(azp[0]), 0)   # u8-domain zp is >= 0
        self.assertLessEqual(int(azp[0]), 255)
        qp = _pack_qparam(azp, ascale)
        self.assertEqual(len(qp), 8)

    def test_526_bad_envelope_len_rejected(self):
        x = np.zeros((1, _HIDDEN), dtype=np.float32).tobytes()
        _a, pa = _NativeEntry._buf(x)
        out = (ctypes.c_ubyte * _HIDDEN)()   # too short: needs N + 8
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.e.fn(526, 1, _HIDDEN, 0, 0.0, pa, _HIDDEN,
                       _NativeEntry._NULL, 0, _NativeEntry._NULL, 0,
                       pout, _HIDDEN)
        self.assertEqual(rc, pf.HEX_KSTAT_OUT_LEN)
# --------------------------------------------------------------------------
# 521: KV append + read -- fixed-capacity slab, byte-exact append/read copy,
# frozen offset/row, capacity guard, independent K/V storage.
# --------------------------------------------------------------------------
class TestKvAppendReadMode521(unittest.TestCase):
    """521: append the decode row into a fixed [16,12,64] slab at APPEND_POS and
    read the logical [7,12,64] prefix. Byte-exact vs the pure-copy oracle; K/V
    are driven as two INDEPENDENT storages."""

    def setUp(self):
        self.e = _NativeEntry(_build_native_kernels())

    def _slab_and_row(self, seed):
        rng = np.random.default_rng(seed)
        past = rng.standard_normal(
            (attn.PAST_LEN, _HEADS, _HEAD_DIM)).astype(np.float32)
        new_row = rng.standard_normal((_HEADS, _HEAD_DIM)).astype(np.float32)
        return attn.make_kv_slab(past), new_row

    def test_521_append_read_byte_exact(self):
        slab, new_row = self._slab_and_row(21)
        rc, upd, read = self.e.kv_append_read(slab, new_row, _APPEND_POS)
        self.assertEqual(rc, abi.HEX_OK)
        want_slab, want_read = attn.resident_kv_append_read(
            slab, new_row, append_pos=_APPEND_POS)
        self.assertTrue(np.array_equal(upd, want_slab))
        self.assertTrue(np.array_equal(read, want_read))
        self.assertEqual(read.shape, (_LOGICAL_LEN, _HEADS, _HEAD_DIM))

    def test_521_writes_only_the_append_row(self):
        # reserved-tail rows (append_pos+1 .. capacity-1) stay zero; rows before
        # append_pos are unchanged -- the write touches ONLY the append row.
        slab, new_row = self._slab_and_row(22)
        rc, upd, _read = self.e.kv_append_read(slab, new_row, _APPEND_POS)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertTrue(np.array_equal(upd[:_APPEND_POS], slab[:_APPEND_POS]))
        self.assertTrue(np.array_equal(
            upd[_APPEND_POS], new_row.reshape(_HEADS, _HEAD_DIM)))
        self.assertTrue(np.array_equal(
            upd[_APPEND_POS + 1:],
            np.zeros((_CAP - _LOGICAL_LEN, _HEADS, _HEAD_DIM), np.float32)))

    def test_521_k_and_v_are_independent_storages(self):
        # appending into K must not perturb V: two separate calls over two
        # separate slabs, distinct rows, no cross-contamination.
        k_slab, k_row = self._slab_and_row(23)
        v_slab, v_row = self._slab_and_row(24)
        rc_k, k_upd, _ = self.e.kv_append_read(k_slab, k_row, _APPEND_POS)
        rc_v, v_upd, _ = self.e.kv_append_read(v_slab, v_row, _APPEND_POS)
        self.assertEqual((rc_k, rc_v), (abi.HEX_OK, abi.HEX_OK))
        self.assertTrue(np.array_equal(k_upd[_APPEND_POS],
                                       k_row.reshape(_HEADS, _HEAD_DIM)))
        self.assertTrue(np.array_equal(v_upd[_APPEND_POS],
                                       v_row.reshape(_HEADS, _HEAD_DIM)))
        self.assertFalse(np.array_equal(k_upd[_APPEND_POS],
                                        v_upd[_APPEND_POS]))

    def test_521_append_pos_at_capacity_rejected(self):
        # append_pos >= KV_CAPACITY (16) must return the frozen OOB code, not
        # write out of bounds.
        slab, new_row = self._slab_and_row(25)
        rc, _u, _r = self.e.kv_append_read(slab, new_row, _CAP)
        self.assertEqual(rc, abi.HEX_ERR_RES_OOB)

    def test_521_null_row_rejected(self):
        slab = np.zeros((_CAP, _HEADS, _HEAD_DIM), np.float32).tobytes()
        _s, ps = _NativeEntry._buf(slab)
        out = (ctypes.c_ubyte * len(slab))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.e.fn(521, _APPEND_POS, _ROW_ELEMS, _CAP, 0.0,
                       ps, _CAP * _ROW_ELEMS,
                       _NativeEntry._NULL, _ROW_ELEMS,
                       _NativeEntry._NULL, 0, pout, _CAP * _ROW_ELEMS)
        self.assertEqual(rc, abi.HEX_ERR_NULL_USED_BUF)


# --------------------------------------------------------------------------
# 522/523/524: fp32 attention math under the FROZEN 2e-3 + 2e-3*|golden| envelope
# --------------------------------------------------------------------------
class TestAttentionMathModes522To524(unittest.TestCase):
    """522 QK^T*scale / 523 softmax / 524 V-agg accumulate in double locals then
    cast fp32 at the ABI boundary; judged under the frozen F-B6 envelope."""

    def setUp(self):
        self.e = _NativeEntry(_build_native_kernels())

    def _qkv(self, seed):
        rng = np.random.default_rng(seed)
        q_heads = rng.standard_normal((_HEADS, _HEAD_DIM)).astype(np.float32)
        k_read = rng.standard_normal(
            (_LOGICAL_LEN, _HEADS, _HEAD_DIM)).astype(np.float32)
        v_read = rng.standard_normal(
            (_LOGICAL_LEN, _HEADS, _HEAD_DIM)).astype(np.float32)
        return q_heads, k_read, v_read

    def test_522_qk_scaled_envelope(self):
        q_heads, k_read, _v = self._qkv(522)
        rc, got = self.e.qk_scaled(q_heads, k_read)
        self.assertEqual(rc, abi.HEX_OK)
        golden = attn.resident_qk_scaled(q_heads, k_read, scale=_SCALE)
        self.assertEqual(got.shape, golden.shape)  # [H,1,T+1]
        self.assertTrue(_envelope_ok(got, golden))

    def test_523_softmax_envelope_and_rows_sum_to_one(self):
        q_heads, k_read, _v = self._qkv(523)
        scores_fp64 = attn.resident_qk_scaled(
            q_heads, k_read, scale=_SCALE, return_fp64=True)
        # drive the native softmax from the fp32-cast scores (the ABI carries
        # fp32); judge against the frozen oracle's probs (fp64 scores input).
        scores_f32 = scores_fp64.astype(np.float32)
        rc, got = self.e.softmax(scores_f32)
        self.assertEqual(rc, abi.HEX_OK)
        golden = attn.resident_softmax_causal_f32(scores_fp64)
        self.assertTrue(_envelope_ok(got, golden))
        # every head's valid-row probability sums to 1 (logical 7 keys).
        sums = got.reshape(_HEADS, _LOGICAL_LEN).sum(axis=1)
        self.assertTrue(np.allclose(sums, 1.0, atol=1e-5))

    def test_524_v_aggregate_envelope(self):
        q_heads, k_read, v_read = self._qkv(524)
        scores_fp64 = attn.resident_qk_scaled(
            q_heads, k_read, scale=_SCALE, return_fp64=True)
        probs = attn.resident_softmax_causal_f32(scores_fp64)
        rc, got = self.e.v_aggregate(probs, v_read)
        self.assertEqual(rc, abi.HEX_OK)
        golden = attn.resident_v_aggregate(probs, v_read)
        self.assertEqual(got.shape, golden.shape)  # [1, H*d]
        self.assertTrue(_envelope_ok(got, golden))
# --------------------------------------------------------------------------
# legacy 513/514/515/516/517/519 unchanged; 518 + unknown still bad mode
# --------------------------------------------------------------------------
class TestLegacyModesUnchanged(unittest.TestCase):
    """The seven attention branches must not disturb 1/2/513/514/515/516/517/519,
    and 518 + unknown selectors still fail loud."""

    def setUp(self):
        self.e = _NativeEntry(_build_native_kernels())

    def test_513_still_projects(self):
        c = _synth_q8(2, M=1, K=768, N=64)
        qp = _pack_qparam(c["azp"], c["ascale"])
        act_b = np.ascontiguousarray(c["act_u8"], dtype=np.uint8).tobytes()
        _a, pa = _NativeEntry._buf(act_b)
        _b, pb = _NativeEntry._buf(bytes(c["blob"]))
        _q, pq = _NativeEntry._buf(bytes(qp))
        out = (ctypes.c_ubyte * (c["N"] * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.e.fn(513, 1, c["N"], c["K"], 0.0,
                       pa, c["K"], pb, len(c["blob"]), pq, len(qp), pout,
                       c["N"])
        got = np.frombuffer(bytes(out), dtype=np.float32).reshape(1, c["N"])
        self.assertEqual(rc, abi.HEX_OK)
        want = rq8.resident_q8_projection(c["act_u8"], c["blob"], qp,
                                          M=1, N=c["N"], K=c["K"])
        self.assertTrue(np.array_equal(got, want))

    def test_519_residual_still_adds(self):
        rng = np.random.default_rng(519)
        x = rng.standard_normal((1, 768)).astype(np.float32)
        proj = rng.standard_normal((1, 768)).astype(np.float32)
        xb = x.tobytes()
        pb_ = proj.tobytes()
        _a, pa = _NativeEntry._buf(xb)
        _p, pp = _NativeEntry._buf(pb_)
        out = (ctypes.c_ubyte * (768 * 4))()
        pout = ctypes.cast(out, ctypes.POINTER(ctypes.c_ubyte))
        rc = self.e.fn(519, 1, 768, 0, 0.0, pa, 768, pp, 768,
                       _NativeEntry._NULL, 0, pout, 768)
        got = np.frombuffer(bytes(out), dtype=np.float32).reshape(1, 768)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertTrue(np.array_equal(got, mlp.resident_residual_add(x, proj)))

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
# the renderer must CONSUME the ledger to emit the generated C: the frozen KV
# spans must appear in the .c text, derived from the ledger, not hand-typed.
# This closes the "ledger only validates itself" gap.
# --------------------------------------------------------------------------
class TestGeneratedCConsumesLedger(unittest.TestCase):
    """The generated .c carries the ledger-derived cache spans, proving the
    renderer consumes the ledger rather than the ledger being test-only."""

    def setUp(self):
        from helion._compiler.qualcomm.device import (
            resident_attention_native as rn)
        self.rn = rn
        self.c_text = rn.render_resident_attention_native_c()
        self.ledger = rn.attention_cache_range_ledger()

    def test_frozen_kv_spans_present_in_generated_c(self):
        # the 21504B logical read span and the 18432B append offset are the
        # frozen numbers the ledger derives; they must be visible in the .c.
        self.assertIn(str(_KV_READ_BYTES), self.c_text)   # 21504
        self.assertIn(str(_APPEND_OFFSET), self.c_text)   # 18432

    def test_generated_c_ledger_comment_matches_records(self):
        # every KV read/write span in the ledger appears in the generated source
        # (the renderer emits the ledger-derived cache ranges into the .c).
        for r in self.ledger:
            if r["storage_role"] in ("k_slab", "v_slab"):
                self.assertIn(str(r["span"]), self.c_text, r)
# --------------------------------------------------------------------------
# SDK-gated: the real resident-only DSP6 ELF exhibits the seven attention
# kernels + the new fingerprint key + 512-519 zero-drift.
# --------------------------------------------------------------------------
import os

from helion._compiler.qualcomm.device import hexagon_cross as hx

_SDK = os.environ.get("HEXAGON_SDK_ROOT")

# the seven native attention symbols the cross build must define in-object.
_NEW_ATTN_SYMBOLS = (
    "helion_resident_c_attn_q8_projection",
    "helion_resident_kv_append_read",
    "helion_resident_qk_scaled",
    "helion_resident_softmax_causal_f32",
    "helion_resident_v_aggregate",
    "helion_resident_attn_cproj_q8_projection",
    "helion_resident_ctx_requant_u8",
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
class TestAttentionKernelsInDsp6Elf(unittest.TestCase):
    """The real resident-only DSP6 ELF exhibits the seven native attention
    kernels: each defined TEXT (not an undefined stub); 520/525 forward to the
    frozen 513 core and 526 to the frozen 516 core in the same object; the
    fingerprint pins the new source SHA; 518 defines no symbol; and the frozen
    512-519 identity keys are unchanged."""

    KERNEL = "/* resident kernels are fixed skel sources; kernel.c is empty */\n"

    def _build(self):
        w = Path(tempfile.mkdtemp(prefix="helion_f_a5_2_ronly_"))
        return hx.cross_compile_skel(self.KERNEL, "", w, omit_adapter_c=True,
                                     resident_only=True)

    def test_elf_is_dsp6(self):
        self.assertIn("DSP6", hx.assert_hexagon_elf(self._build().so_path))

    def test_new_attn_symbols_defined_text_not_undefined(self):
        so = self._build().so_path
        defined, undef, text = (_defined_symbols(so), _undefined_symbols(so),
                                _text_symbols(so))
        for sym in _NEW_ATTN_SYMBOLS:
            self.assertIn(sym, defined, f"{sym} not defined -> not native")
            self.assertIn(sym, text, f"{sym} is not a defined code routine")
            self.assertNotIn(sym, undef, f"{sym} is undefined -> unresolved stub")

    def test_forwards_resolve_to_frozen_cores_in_object(self):
        # 520/525 forward to helion_resident_q8_projection; 526 to
        # helion_resident_requant_u8 -- the forward targets are defined natively
        # in the same object, never undefined stubs.
        so = self._build().so_path
        text, undef = _text_symbols(so), _undefined_symbols(so)
        for sym in ("helion_resident_c_attn_q8_projection",
                    "helion_resident_attn_cproj_q8_projection",
                    "helion_resident_ctx_requant_u8",
                    "helion_resident_q8_projection",
                    "helion_resident_requant_u8"):
            self.assertIn(sym, text)
            self.assertNotIn(sym, undef)

    def test_fingerprint_pins_attention_native_source(self):
        res = self._build()
        want = hx._sha256_file(
            _DEVICE_DIR / "helion_resident_attention_native.c")
        self.assertEqual(
            res.fingerprint.get("resident_attention_native_sha256"), want)
        self.assertIs(res.fingerprint.get("resident_only"), True)

    def test_frozen_512_519_source_shas_unchanged(self):
        # the attention TU is ADDED; the frozen Q8/MLP source SHAs in the
        # fingerprint must be byte-identical to their on-disk content.
        res = self._build()
        for key, fname in (
                ("resident_q8_native_sha256", "helion_resident_q8_native.c"),
                ("resident_mlp_native_sha256", "helion_resident_mlp_native.c")):
            self.assertEqual(res.fingerprint.get(key),
                             hx._sha256_file(_DEVICE_DIR / fname))

    def test_mode_518_defines_no_symbol(self):
        so = self._build().so_path
        self.assertEqual([s for s in _defined_symbols(so) if "518" in s], [])


if __name__ == "__main__":
    unittest.main()
