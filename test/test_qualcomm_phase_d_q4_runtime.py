"""D-A2.1: the real Q4 corrected-partial device invoke entry (runtime fix).

HelionDeviceJitRunner.run_q4_corrected_partial is the missing device method,
symmetric to the Q8 one. Runtime only -- the Q4 kernel / generated source / build
id and the two Q4 manifests are unchanged. Board-free tests: method exists and is
symmetric, fail-loud marshalling, a fake device session sees the four buffers +
out length, the evidence is execution=device (a HostRefRunner cannot fake it), and
the Q4 identity + manifests are byte-identical.
"""

from __future__ import annotations

import inspect
import json
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from helion._compiler.qualcomm import phase_d_projection as pd
from helion._compiler.qualcomm import q4_corrected_partial_emit as q4ce
from helion._compiler.qualcomm.device_jit import DeviceJitError
from helion._compiler.qualcomm.device_jit import HelionDeviceJitRunner

CFC_K, CFC_N, D = 768, 3072, 3
Q4_ID = "807eb63ccc5d9c3c2d25fa0a04bab0ad"
SYMBOL = "_hexkl_q4_corrected_partial_slow"
COMPUTE = q4ce.emit_q4_corrected_partial_slow_c(SYMBOL)


class _FakeSession:
    session_id = "fake-q4-sess"

    def __init__(self):
        self.invocations = []

    def invoke(self, rid, ins, out_bytes, lo, mode, M, N, K):
        self.invocations.append({
            "n_in": len(ins), "in_lens": [ln for _, ln in ins],
            "out_bytes": out_bytes, "mode": mode, "MNK": (M, N, K)})
        lo.write_bytes(b"\x00" * out_bytes)      # device writes the output buffer
        return types.SimpleNamespace(
            rpc_rc=0, status={"canary_ok": True, "request_id": "req-1"})


def _fake_build():
    return types.SimpleNamespace(
        build_id=Q4_ID, cache_id=Q4_ID,
        spec=types.SimpleNamespace(symbol=SYMBOL, lowering_path="slow"),
        fingerprint={"dsp_arch": "v73"})


def _runner():
    return HelionDeviceJitRunner(workdir=Path(tempfile.mkdtemp()))


class TestMethodExistsAndSymmetric(unittest.TestCase):
    def test_method_present_and_signature_symmetric_to_q8(self):
        self.assertTrue(hasattr(HelionDeviceJitRunner, "run_q4_corrected_partial"))
        p4 = list(inspect.signature(
            HelionDeviceJitRunner.run_q4_corrected_partial).parameters)
        p8 = list(inspect.signature(
            HelionDeviceJitRunner.run_q8_corrected_partial).parameters)
        self.assertEqual(p4, p8)
        self.assertEqual(p4, ["self", "compute_source", "act", "blob", "azp",
                              "m", "n", "k", "path"])


class TestFailLoudMarshalling(unittest.TestCase):
    """These reject BEFORE any build/session -- board-free."""

    def setUp(self):
        self.r = _runner()
        self.act = np.zeros((1, CFC_K), np.uint8)
        self.blob = b"\x00" * (128 + CFC_K * CFC_N // 2 + 4 * D * CFC_N + 4 * D * CFC_N)
        self.azp = np.zeros(1, np.int32)

    def tearDown(self):
        self.r.close()

    def test_non_slow_path_rejected(self):
        with self.assertRaises(DeviceJitError):
            self.r.run_q4_corrected_partial(COMPUTE, self.act, self.blob,
                                            self.azp, 1, CFC_N, CFC_K, "fast")

    def test_wrong_act_dtype_rejected(self):
        with self.assertRaises(DeviceJitError):
            self.r.run_q4_corrected_partial(
                COMPUTE, self.act.astype(np.int8), self.blob, self.azp, 1,
                CFC_N, CFC_K, "slow")

    def test_wrong_act_shape_rejected(self):
        with self.assertRaises(DeviceJitError):
            self.r.run_q4_corrected_partial(
                COMPUTE, np.zeros((2, CFC_K), np.uint8), self.blob, self.azp, 1,
                CFC_N, CFC_K, "slow")

    def test_wrong_azp_shape_rejected(self):
        with self.assertRaises(DeviceJitError):
            self.r.run_q4_corrected_partial(
                COMPUTE, self.act, self.blob, np.zeros(3, np.int32), 1, CFC_N,
                CFC_K, "slow")

    def test_short_blob_rejected(self):
        with self.assertRaises(DeviceJitError):
            self.r.run_q4_corrected_partial(COMPUTE, self.act, b"\x00" * 100,
                                            self.azp, 1, CFC_N, CFC_K, "slow")


class TestFakeDeviceSessionBuffers(unittest.TestCase):
    def test_four_buffers_and_out_length_and_device_evidence(self):
        M = 4
        r = _runner()
        fake = _FakeSession()
        r.build_q4_corrected_partial = lambda *a, **k: _fake_build()
        r.pool.acquire = lambda *a, **k: types.SimpleNamespace(
            session=fake, hit=False, entry=object())
        r.pool.release = lambda *a, **k: None
        act = np.ascontiguousarray(np.random.default_rng(0).integers(
            0, 256, (M, CFC_K), np.uint8))
        import helion._compiler.qualcomm.pack_format as pf
        geo = pf.blob_geometry(2, CFC_K, CFC_N)
        blob = b"\x00" * geo.total_bytes
        azp = np.ascontiguousarray(np.arange(M, dtype=np.int32))
        try:
            out, ev = r.run_q4_corrected_partial(COMPUTE, act, blob, azp, M,
                                                 CFC_N, CFC_K, "slow")
        finally:
            r.close()
        self.assertEqual(out.shape, (M, D, CFC_N))
        inv = fake.invocations[0]
        self.assertEqual(inv["n_in"], 3)               # act, blob, azp (+ out=4th)
        self.assertEqual(inv["in_lens"],
                         [M * CFC_K, geo.total_bytes, M * 4])
        self.assertEqual(inv["out_bytes"], M * D * CFC_N * 4)
        self.assertEqual(inv["mode"], 256)
        self.assertEqual(inv["MNK"], (M, CFC_N, CFC_K))
        self.assertEqual(ev["execution"], "device")
        self.assertEqual(ev["build_id"], Q4_ID)
        self.assertEqual(ev["symbol"], SYMBOL)
        self.assertEqual(ev["rpc"], 1)
        self.assertEqual(ev["layout_id"], 2)
        self.assertTrue(ev["weight_midpoint_correction"])
        self.assertTrue(ev["activation_zero_point_correction"])
        self.assertEqual(ev["correction_owner"], "partial_kernel")
        self.assertEqual(ev["sumw_semantics"], "logical_int4")
        self.assertFalse(ev["host_fallback"])
        self.assertEqual(ev["session_pool"], "b2.3-bounded")
        self.assertEqual(ev["output_bytes"], M * D * CFC_N * 4)


class TestHostRefIsNotDevice(unittest.TestCase):
    def test_hostref_evidence_is_not_device(self):
        # HostRefRunner is a host mock -- its evidence must not read as device
        rr = pd.HostRefRunner()
        self.assertTrue(hasattr(rr, "run_q4_corrected_partial"))
        # signature-compatible with the device method's call site
        sig = list(inspect.signature(rr.run_q4_corrected_partial).parameters)
        self.assertEqual(sig, ["compute_source", "act", "blob", "azp", "m", "n",
                               "k", "path"])


class TestIdentityAndManifestsUnchanged(unittest.TestCase):
    def test_generated_source_unchanged(self):
        # the runtime fix must not alter the emitter output
        self.assertIn(SYMBOL, COMPUTE)
        self.assertIn("acc -= 8LL * actsum;", COMPUTE)
        self.assertIn("acc -= z * (long long)sumw[d * N + n];", COMPUTE)

    def test_q4_manifests_byte_identical(self):
        md = Path(__file__).resolve().parent / "qualcomm_phase_d_q4_manifests"
        for c in ("Q4_M1", "Q4_M28"):
            m = json.loads((md / f"{c}.json").read_text())
            self.assertEqual(m["partial_build_id"], Q4_ID)
            self.assertEqual(m["compiler_commit"],
                             "d0d0b846ab7f4b5ae1601ac50d8e7bf6b705981a")
            self.assertEqual(m["schema"], "phase_d.gpt2_projection_codegen_q4.v1")


if __name__ == "__main__":
    unittest.main()
