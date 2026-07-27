"""Phase F-A3.4c: K1's THREE inputs / K2's TWO inputs threaded through the
resident FD+offset entry -- board-free.

``dd94f1da``/F-A3.4b landed the native Q8 projection (513) + bias-add (514) and a
widened ``helion_resident_kernel_entry`` that can carry three inputs. But the
resident ENTRY on both sides still stubbed the extra operands:

* ``skel_wrapper.c`` ``helion_hexagon_run_resident`` ``(void)``-ed fd1/desc1 and
  fd2/desc2, mapped only fd0/fdOut, and called the kernel with in1/in2 = NULL/0;
* ``runner.cpp`` ``invoke_resident`` mapped only ins[0]+outb and passed
  ``-1, nullptr, 0`` twice for fd1/desc1 and fd2/desc2.

So a real K1 (activation + packed blob + qparam) could never reach the native
projection through the entry -- the blob and qparam were dropped. This suite pins
the closure: the entry maps/validates/resolves EVERY present input, passes real
in1/in2 pointers + descriptor numel into the kernel, and authors per-operand
evidence with the true ``n_inputs``/``n_operands`` (K1: 3 inputs / 4 operands;
K2: 2 inputs / 3 operands).

The entry is host-compiled AS C (the resident build language) against the SAME
``helion_resident.c`` / ``helion_resident_kernels.c`` / ``helion_resident_q8_
native.c`` the DSP links; ``HAP_mmap_get`` is shimmed to a host fd->address
registry so the resolver runs on real mapped bases. Proving the arithmetic +
evidence here proves them for the board.
"""

from __future__ import annotations

import ctypes
import struct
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
_DT = abi.RESIDENT_DTYPE_CODES


def _synth_q8(seed: int, M: int, K: int, N: int) -> dict:
    """Deterministic small Q8 case (same recipe as F-A3.4b's native test)."""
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
    return dict(blob=bytes(blob), act_u8=act_u8, azp=azp, ascale=ascale,
                bias=bias, M=M, N=N, K=K, D=D)


def _qparam(azp: np.ndarray, ascale: np.ndarray) -> bytes:
    return (np.asarray(azp, dtype=np.int32).tobytes()
            + np.asarray(ascale, dtype=np.float32).tobytes())


def _contig_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= shape[i]
    return tuple(strides)


# --------------------------------------------------------------------------
# host build of the REAL resident entry + real resident sources + a HAP shim
# --------------------------------------------------------------------------
_SHIM_C = """
#include <string.h>
typedef unsigned long long uint64;
#define SHIM_MAX 32
static int   g_fd[SHIM_MAX];
static void* g_addr[SHIM_MAX];
static int   g_n = 0;
void shim_reset(void) { g_n = 0; }
void shim_register(int fd, void* addr) {
    if (g_n < SHIM_MAX) { g_fd[g_n] = fd; g_addr[g_n] = addr; ++g_n; }
}
int HAP_mmap_get(int fd, void** va, uint64* pa) {
    for (int i = 0; i < g_n; ++i) {
        if (g_fd[i] == fd) {
            *va = g_addr[i];
            if (pa) *pa = (uint64)(unsigned long)g_addr[i];
            return 0;
        }
    }
    return -1;
}
int HAP_mmap_put(int fd) { (void)fd; return 0; }
"""

_ENTRY_HEADER = (
    '#include "helion_hexagon_abi.h"\n'
    '#include "helion_resident.h"\n'
    "typedef unsigned long long remote_handle64;\n"
    "typedef unsigned long long uint64;\n"
    "int HAP_mmap_get(int fd, void** va, uint64* pa);\n"
    "int HAP_mmap_put(int fd);\n"
    "int helion_resident_kernel_entry(int mode, int M, int N, int K, float eps,\n"
    "  const unsigned char *in0, int in0_elements,\n"
    "  const unsigned char *in1, int in1_elements,\n"
    "  const unsigned char *in2, int in2_elements,\n"
    "  unsigned char *out0, int out0_elements);\n"
)


def _build_entry_native() -> ctypes.CDLL:
    """Compile skel_wrapper's ``helion_hexagon_run_resident`` (+ the _desc_*
    helpers above it) against the real resident sources and a HAP fd->address
    shim, so the entry can be driven through ctypes with real mapped bases."""
    td = Path(tempfile.mkdtemp(prefix="helion_f_a3_4c_entry_"))
    full = (_DEVICE_DIR / "skel_wrapper.c").read_text()
    # keep the descriptor helpers + the resident entry; the remote.h/HAP_mem.h
    # includes and the legacy run() are dropped (shimmed / not needed here).
    start = full.index("static long long _desc_i64(")
    entry_c = td / "entry.c"
    entry_c.write_text(_ENTRY_HEADER + full[start:])
    shim_c = td / "shim.c"
    shim_c.write_text(_SHIM_C)
    so = td / "libentry.so"
    srcs = [entry_c, shim_c,
            _DEVICE_DIR / "helion_resident.c",
            _DEVICE_DIR / "helion_resident_kernels.c",
            _DEVICE_DIR / "helion_resident_q8_native.c",
            # F-A4.2: the dispatcher now references the four native MLP kernels;
            # their translation unit must be linked in or the .so has undefined
            # symbols. -lm for the fp64 tanh in the GELU kernel.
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
        raise AssertionError(f"native entry build failed:\n{r.stderr}")
    return ctypes.CDLL(str(so))


class _Operand:
    """A host buffer registered with the HAP shim + its packed descriptor."""

    def __init__(self, lib, fd: int, data: bytes, *, dtype: str,
                 shape: tuple[int, ...], generation: int = 1,
                 byte_offset: int = 0, storage_bytes: int | None = None,
                 nbytes: int | None = None):
        self.fd = fd
        n = len(data) if nbytes is None else nbytes
        self.buf = (ctypes.c_ubyte * max(n, 1)).from_buffer_copy(
            data.ljust(max(n, 1), b"\0"))
        lib.shim_register(ctypes.c_int(fd),
                          ctypes.cast(self.buf, ctypes.c_void_p))
        rank = len(shape)
        strides = _contig_strides(shape)
        arr = ctypes.c_longlong * abi.RESIDENT_MAX_RANK
        sh = arr(*(list(shape) + [0] * (abi.RESIDENT_MAX_RANK - rank)))
        st = arr(*(list(strides) + [0] * (abi.RESIDENT_MAX_RANK - rank)))
        logical = int(np.prod(shape)) * _ITEMSIZE[dtype]
        storage = logical if storage_bytes is None else storage_bytes
        self.desc = (ctypes.c_ubyte * abi.RESIDENT_OPERAND_DESC_BYTES)()
        lib.helion_resident_pack_desc(
            self.desc, ctypes.c_longlong(fd), ctypes.c_longlong(generation),
            ctypes.c_longlong(storage), ctypes.c_longlong(byte_offset),
            ctypes.c_longlong(logical), ctypes.c_int(_DT[dtype]),
            ctypes.c_int(rank), sh, st)

    def desc_ptr(self):
        return ctypes.cast(self.desc, ctypes.POINTER(ctypes.c_ubyte))

    def out_bytes(self) -> bytes:
        return bytes(self.buf)


_ITEMSIZE = {"fp32": 4, "fp16": 2, "int32": 4, "int8": 1, "uint8": 1}


def _bind_entry(lib):
    fn = lib.helion_hexagon_run_resident
    fn.restype = ctypes.c_int
    P = ctypes.POINTER(ctypes.c_ubyte)
    fn.argtypes = [
        ctypes.c_ulonglong,                       # _h
        ctypes.c_int, ctypes.c_int,               # abi_version, mode
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # M, N, K
        ctypes.c_float,                           # eps
        ctypes.c_int, P, ctypes.c_int,            # fd0, desc0, desc0Len
        ctypes.c_int, P, ctypes.c_int,            # fd1, desc1, desc1Len
        ctypes.c_int, P, ctypes.c_int,            # fd2, desc2, desc2Len
        ctypes.c_int, P, ctypes.c_int,            # fdOut, descOut, descOutLen
        P, ctypes.c_int,                          # evidence, evidenceLen
    ]
    return fn


class _EntryDriver:
    """Drive helion_hexagon_run_resident with up to three inputs + output."""

    def __init__(self):
        self.lib = _build_entry_native()
        self.lib.shim_reset()
        self.fn = _bind_entry(self.lib)

    def op(self, fd, data, **kw):
        return _Operand(self.lib, fd, data, **kw)

    def run(self, mode, M, N, K, inputs, out):
        DB = abi.RESIDENT_OPERAND_DESC_BYTES
        pad = [None, None, None]
        for i, o in enumerate(inputs):
            pad[i] = o
        args = [ctypes.c_ulonglong(0),
                ctypes.c_int(abi.RESIDENT_ENTRY_ABI_VERSION), ctypes.c_int(mode),
                ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K),
                ctypes.c_float(0.0)]
        for o in pad:
            if o is None:
                args += [ctypes.c_int(-1), None, ctypes.c_int(0)]
            else:
                args += [ctypes.c_int(o.fd), o.desc_ptr(), ctypes.c_int(DB)]
        args += [ctypes.c_int(out.fd), out.desc_ptr(), ctypes.c_int(DB)]
        evi = (ctypes.c_ubyte * abi.RESIDENT_EVIDENCE_BYTES)()
        args += [ctypes.cast(evi, ctypes.POINTER(ctypes.c_ubyte)),
                 ctypes.c_int(abi.RESIDENT_EVIDENCE_BYTES)]
        rc = self.fn(*args)
        return rc, bytes(evi)


class TestK1ThreeInputsThroughEntry(unittest.TestCase):
    """Mode 513 K1: activation + packed blob + qparam all reach the native
    projection THROUGH the resident entry, bit-exact vs the host oracle."""

    def _run_case(self, c):
        drv = _EntryDriver()
        M, N, K = c["M"], c["N"], c["K"]
        qp = _qparam(c["azp"], c["ascale"])
        act = self.io_act(drv, c, M, K)
        blob = drv.op(11, c["blob"], dtype="int8", shape=(len(c["blob"]),))
        qparam = drv.op(12, qp, dtype="uint8", shape=(len(qp),))
        out = drv.op(13, b"", dtype="fp32", shape=(M, N), nbytes=M * N * 4)
        rc, evi = drv.run(513, M, N, K, [act, blob, qparam], out)
        return rc, evi, out, (M, N, K)

    @staticmethod
    def io_act(drv, c, M, K):
        return drv.op(10, np.ascontiguousarray(c["act_u8"]).tobytes(),
                      dtype="uint8", shape=(M, K))

    def test_k1_output_is_bitexact_vs_oracle(self):
        c = _synth_q8(3, M=1, K=768, N=64)
        rc, _evi, out, (M, N, K) = self._run_case(c)
        self.assertEqual(rc, abi.HEX_OK)
        got = np.frombuffer(out.out_bytes()[:M * N * 4],
                            dtype=np.float32).reshape(M, N)
        want = rq8.resident_q8_projection(
            c["act_u8"], c["blob"], _qparam(c["azp"], c["ascale"]),
            M=M, N=N, K=K)
        np.testing.assert_array_equal(got, want)

    def test_k1_evidence_has_three_inputs_four_operands(self):
        c = _synth_q8(4, M=1, K=512, N=128)
        rc, evi, _out, _ = self._run_case(c)
        self.assertEqual(rc, abi.HEX_OK)
        rec = abi.parse_resident_evidence(evi)
        self.assertEqual(rec["magic"], abi.RESIDENT_EVIDENCE_ABI_TAG)
        self.assertEqual(rec["mode"], 513)
        self.assertEqual(rec["n_inputs"], 3)
        self.assertEqual(rec["n_operands"], 4)
        # each input operand carries the fd the host actually addressed.
        self.assertEqual([o["fd"] for o in rec["inputs"]], [10, 11, 12])
        # the output is the last operand.
        self.assertEqual(rec["out"]["fd"], 13)

    def test_k1_frozen_fixture_bitexact_through_entry(self):
        # Worker-B's FROZEN real GPT-2 layer-0 blob, driven through the entry.
        blob = (_FIXTURE_DIR / "cfc_blob.bin").read_bytes()
        env = (_FIXTURE_DIR / "cfc_envelope.bin").read_bytes()
        M, K, N = 1, 768, 3072
        act_u8 = np.frombuffer(env[:M * K], dtype=np.uint8)
        qp = env[M * K:]
        drv = _EntryDriver()
        act = drv.op(10, bytes(env[:M * K]), dtype="uint8", shape=(M, K))
        b = drv.op(11, blob, dtype="int8", shape=(len(blob),))
        q = drv.op(12, qp, dtype="uint8", shape=(len(qp),))
        out = drv.op(13, b"", dtype="fp32", shape=(M, N), nbytes=M * N * 4)
        rc, _evi = drv.run(513, M, N, K, [act, b, q], out)
        self.assertEqual(rc, abi.HEX_OK)
        got = np.frombuffer(out.out_bytes()[:M * N * 4],
                            dtype=np.float32).reshape(M, N)
        want = rq8.resident_q8_projection(act_u8, blob, qp, M=M, N=N, K=K)
        np.testing.assert_array_equal(got, want)


class TestK2TwoInputsThroughEntry(unittest.TestCase):
    """Mode 514 K2: resident pre_bias + resident bias reach the native bias-add
    THROUGH the resident entry, bit-exact vs the oracle."""

    def test_k2_output_bitexact_and_two_input_evidence(self):
        rng = np.random.RandomState(9)
        M, N = 1, 3072
        pre = (rng.rand(M, N).astype(np.float32) * 4 - 2).astype(np.float32)
        bias = (rng.rand(N).astype(np.float32) * 2 - 1).astype(np.float32)
        drv = _EntryDriver()
        i_pre = drv.op(20, np.ascontiguousarray(pre).tobytes(),
                       dtype="fp32", shape=(M, N))
        i_bias = drv.op(21, np.ascontiguousarray(bias).tobytes(),
                        dtype="fp32", shape=(N,))
        out = drv.op(22, b"", dtype="fp32", shape=(M, N), nbytes=M * N * 4)
        rc, evi = drv.run(514, M, N, 0, [i_pre, i_bias], out)
        self.assertEqual(rc, abi.HEX_OK)
        got = np.frombuffer(out.out_bytes()[:M * N * 4],
                            dtype=np.float32).reshape(M, N)
        want = rq8.resident_bias_add(pre, bias)
        np.testing.assert_array_equal(got, want)
        rec = abi.parse_resident_evidence(evi)
        self.assertEqual(rec["mode"], 514)
        self.assertEqual(rec["n_inputs"], 2)
        self.assertEqual(rec["n_operands"], 3)
        self.assertEqual([o["fd"] for o in rec["inputs"]], [20, 21])
        self.assertEqual(rec["out"]["fd"], 22)


class TestScalarSingleInputStillWorks(unittest.TestCase):
    """Mode 1 (scalar add) still runs with a single input through the entry --
    the multi-input widening must not regress the F-A1 path."""

    def test_scalar_add_one_input(self):
        M, N, K = 1, 4, 4
        x = np.array([1, 2, 3, 4], dtype=np.float32)
        drv = _EntryDriver()
        i0 = drv.op(30, x.tobytes(), dtype="fp32", shape=(4,))
        out = drv.op(31, b"", dtype="fp32", shape=(4,), nbytes=16)
        # eps carries the scalar constant on the F-A1 scalar modes.
        DB = abi.RESIDENT_OPERAND_DESC_BYTES
        fn = drv.fn
        evi = (ctypes.c_ubyte * abi.RESIDENT_EVIDENCE_BYTES)()
        rc = fn(ctypes.c_ulonglong(0),
                ctypes.c_int(abi.RESIDENT_ENTRY_ABI_VERSION), ctypes.c_int(1),
                ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K),
                ctypes.c_float(10.0),
                ctypes.c_int(30), i0.desc_ptr(), ctypes.c_int(DB),
                ctypes.c_int(-1), None, ctypes.c_int(0),
                ctypes.c_int(-1), None, ctypes.c_int(0),
                ctypes.c_int(31), out.desc_ptr(), ctypes.c_int(DB),
                ctypes.cast(evi, ctypes.POINTER(ctypes.c_ubyte)),
                ctypes.c_int(abi.RESIDENT_EVIDENCE_BYTES))
        self.assertEqual(rc, abi.HEX_OK)
        got = np.frombuffer(out.out_bytes()[:16], dtype=np.float32)
        np.testing.assert_array_equal(got, x + 10.0)
        rec = abi.parse_resident_evidence(bytes(evi))
        self.assertEqual(rec["n_inputs"], 1)
        self.assertEqual(rec["n_operands"], 2)


class TestEntrySourceThreadsAllOperands(unittest.TestCase):
    """Structural guard: neither side may stub in1/in2 any more."""

    def test_skel_wrapper_no_longer_voids_fd1_fd2(self):
        body = self._entry_body()
        self.assertNotIn("(void)fd1;", body)
        self.assertNotIn("(void)fd2;", body)

    def test_skel_wrapper_no_longer_passes_null_in1_in2_to_kernel(self):
        body = self._entry_body()
        # the old call hard-coded two NULL/0 input pairs into kernel_entry.
        self.assertNotIn("(const unsigned char *)0, 0, (const unsigned char *)0, 0",
                         body)

    def test_runner_no_longer_passes_placeholder_inputs(self):
        block = self._runner_resident_block()
        # the old runner passed fd = -1 + empty desc twice for in1/in2.
        self.assertNotIn("-1, nullptr, 0", block)
        # and it must map every parsed input, not just ins[0].
        self.assertIn("n_inputs", block)

    def _entry_body(self) -> str:
        src = (_DEVICE_DIR / "skel_wrapper.c").read_text()
        s = src.index("int helion_hexagon_run_resident(")
        return src[s:]

    def _runner_resident_block(self) -> str:
        src = (_DEVICE_DIR / "runner.cpp").read_text()
        s = src.index('if (op == "invoke_resident")')
        e = src.index('if (op != "invoke")', s)
        return src[s:e]


if __name__ == "__main__":
    unittest.main()
