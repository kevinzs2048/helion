"""Phase F-A2.6: the resident kernel-id/mode binding is closed end to end.

The resident DSP dispatcher (``helion_resident_kernel_entry``) selects a kernel
by an integer ``mode``, never by the kernel-id string -- the string does not
cross to the DSP. F-A2.2/F-A2.3 left the host dispatcher calling
``invoke_resident`` with no mode, so it defaulted to 0; on silicon the first K1
invoke returned ``HEX_ERR_BAD_MODE`` (1003), and the board-free model masked it
by computing on the kernel-id string alone.

F-A2.6 binds each resident kernel-id to a unique mode in the shared ABI
(``f_a1_k1_add_scalar`` -> 1, ``f_a1_k2_mul_scalar`` -> 2), threads that mode
through every layer, and closes every place the binding could be skipped:

* the binding lives in :mod:`abi` and is rendered into the C header, pinned by a
  Python<->C consistency check (the DSP dispatcher switches on the rendered
  defines, not literals);
* the PyTorch dispatcher passes the bound mode explicitly (never the default);
* :meth:`HexagonDeviceContext.invoke_resident` rejects the reserved unset 0 and
  any unknown selector BEFORE the RPC -- no silent success, no CPU path;
* the off-board model dispatches by mode and rejects unset/swapped/mismatched
  pairs exactly as the board returns ``HEX_ERR_BAD_MODE``;
* the host re-verifies the DSP-authored evidence ``mode`` equals the binding;
* the native resident kernel entry runs mode 1 and mode 2 correctly and rejects
  mode 0 -- proven by compiling the real ``helion_resident_kernels.c``.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device import hexagon_torch as ht
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    DeviceTensorABIError,
)

sys.path.insert(0, str(Path(__file__).parent))

import test_qualcomm_hexagon_f_a2 as f_a2  # noqa: E402

_DEVICE_DIR = Path(__file__).resolve().parents[1] / \
    "helion/_compiler/qualcomm/device"


class TestModeBindingIsShared(unittest.TestCase):
    """The kernel-id -> mode table is unique, explicit, and Python<->C locked."""

    def test_binding_is_unique_and_explicit(self):
        modes = abi.RESIDENT_KERNEL_MODES
        self.assertEqual(modes["f_a1_k1_add_scalar"], 1)
        self.assertEqual(modes["f_a1_k2_mul_scalar"], 2)
        # a real 1:1 mapping -- no two kernels share a selector
        self.assertEqual(len(set(modes.values())), len(modes))

    def test_unset_is_zero_and_not_a_valid_selector(self):
        self.assertEqual(abi.RESIDENT_MODE_UNSET, 0)
        self.assertNotIn(0, abi.RESIDENT_VALID_MODES)
        self.assertEqual(abi.RESIDENT_VALID_MODES,
                         frozenset(abi.RESIDENT_KERNEL_MODES.values()))

    def test_resident_mode_for_maps_each_kernel_id(self):
        self.assertEqual(abi.resident_mode_for("f_a1_k1_add_scalar"), 1)
        self.assertEqual(abi.resident_mode_for("f_a1_k2_mul_scalar"), 2)

    def test_resident_mode_for_has_no_default_for_unknown_id(self):
        # there is no mode-0 path: an unbound id raises, never returns a default.
        with self.assertRaises(KeyError):
            abi.resident_mode_for("f_a1_k99_unknown")

    def test_header_renders_mode_defines_from_the_table(self):
        h = abi.render_c_header()
        self.assertIn("#define HELION_RESIDENT_MODE_UNSET 0", h)
        self.assertIn("HELION_RESIDENT_MODE_F_A1_K1_ADD_SCALAR", h)
        self.assertIn("HELION_RESIDENT_MODE_F_A1_K2_MUL_SCALAR", h)

    def test_checked_in_header_matches_python_source(self):
        # the C dispatcher switches on these defines; the drift test in
        # test_qualcomm_hexagon_device pins the whole file, and this asserts the
        # mode block specifically did not drift from RESIDENT_KERNEL_MODES.
        checked_in = (_DEVICE_DIR / "helion_hexagon_abi.h").read_text()
        for kid, mode in abi.RESIDENT_KERNEL_MODES.items():
            token = f"HELION_RESIDENT_MODE_{kid.upper()}"
            line = next(ln for ln in checked_in.splitlines() if token in ln)
            self.assertEqual(int(line.split()[-1]), mode)

    def test_dsp_dispatcher_switches_on_rendered_defines_not_literals(self):
        # the .c must select kernels by the shared defines so it cannot drift
        # from the host binding.
        src = (_DEVICE_DIR / "helion_resident_kernels.c").read_text()
        self.assertIn("mode == HELION_RESIDENT_MODE_F_A1_K1_ADD_SCALAR", src)
        self.assertIn("mode == HELION_RESIDENT_MODE_F_A1_K2_MUL_SCALAR", src)
        # no bare integer-literal mode comparisons remain
        self.assertNotIn("mode == 1", src)
        self.assertNotIn("mode == 2", src)


def _module():
    session = f_a2._ResidentRunnerModel()
    from helion._compiler.qualcomm.device.hexagon_device_tensor import (
        HexagonDeviceContext,
    )
    ctx = HexagonDeviceContext(session)
    return ht.HexagonDeviceModule(ctx), session


class TestDispatcherPassesExplicitMode(unittest.TestCase):
    """The PyTorch dispatcher emits mode 1 for K1 and mode 2 for K2."""

    def test_add_request_carries_mode_1_and_mul_carries_mode_2(self):
        module, session = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0, 3.0, 4.0]))
        Y = X + 1.0
        Z = Y * 2.0
        invokes = [p for p in session.payloads if p["op"] == "invoke_resident"]
        self.assertEqual(len(invokes), 2)
        k1, k2 = invokes
        self.assertEqual(k1["kernel_id"], ht.K1_KERNEL_ID)
        self.assertEqual(k1["mode"], 1)
        self.assertEqual(k2["kernel_id"], ht.K2_KERNEL_ID)
        self.assertEqual(k2["mode"], 2)
        # the numeric result is still exact end-to-end
        z = ht.copy_to_cpu(Z)
        self.assertTrue(torch.equal(z, (torch.tensor([1.0, 2.0, 3.0, 4.0]) + 1.0)
                                    * 2.0))

    def test_no_invoke_ever_carries_the_unset_mode(self):
        module, session = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([2.0, 4.0]))
        _ = (X + 1.0) * 2.0
        invokes = [p for p in session.payloads if p["op"] == "invoke_resident"]
        self.assertTrue(invokes)
        for p in invokes:
            self.assertIn(p["mode"], abi.RESIDENT_VALID_MODES)
            self.assertNotEqual(p["mode"], abi.RESIDENT_MODE_UNSET)

    def test_request_mode_survives_json_serialization(self):
        # the mode is a plain int field, so it round-trips through the JSON the
        # runner transport serializes without loss.
        import json
        module, session = _module()
        X = ht.copy_to_hexagon(module, torch.tensor([1.0, 2.0]))
        _ = X + 1.0
        k1 = [p for p in session.payloads if p["op"] == "invoke_resident"][0]
        again = json.loads(json.dumps(k1))
        self.assertEqual(again["mode"], 1)
        self.assertEqual(again["kernel_id"], ht.K1_KERNEL_ID)


class TestInvokeRejectsBadModeBeforeRpc(unittest.TestCase):
    """invoke_resident refuses unset/unknown mode before any RPC is sent."""

    def _one_desc(self, ctx):
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            DeviceTensorDesc,
        )
        storage = ctx.buffer_alloc(16)
        storage.incref()
        d = DeviceTensorDesc(
            fd=storage.fd, byte_offset=0, storage_bytes=storage.nbytes,
            logical_bytes=16, dtype="fp32", rank=1, shape=(4,), strides=(1,),
            mapping_generation=ctx.mapping_generation)
        return d

    def _ctx_and_desc(self):
        module, session = _module()
        ctx = module.context
        # clear the alloc bookkeeping the module made so we count only invokes
        session.payloads.clear()
        session.ops.clear()
        return ctx, session, self._one_desc(ctx)

    def test_unset_mode_zero_is_refused_before_wire(self):
        ctx, session, d = self._ctx_and_desc()
        with self.assertRaises(DeviceTensorABIError):
            ctx.invoke_resident("f_a1_k1_add_scalar", [d], d, mode=0)
        self.assertNotIn("invoke_resident", session.ops)

    def test_default_mode_is_refused_before_wire(self):
        # omitting mode entirely must not silently default to a success path.
        ctx, session, d = self._ctx_and_desc()
        with self.assertRaises(DeviceTensorABIError):
            ctx.invoke_resident("f_a1_k1_add_scalar", [d], d)
        self.assertNotIn("invoke_resident", session.ops)

    def test_unknown_mode_is_refused_before_wire(self):
        ctx, session, d = self._ctx_and_desc()
        with self.assertRaises(DeviceTensorABIError):
            ctx.invoke_resident("f_a1_k1_add_scalar", [d], d, mode=7)
        self.assertNotIn("invoke_resident", session.ops)

    def test_mode_not_matching_kernel_id_is_refused_before_wire(self):
        # kernel-id says K1 but mode says K2: the pairing is inconsistent and is
        # rejected before the RPC, not sent for the DSP to compute the wrong op.
        ctx, session, d = self._ctx_and_desc()
        with self.assertRaises(DeviceTensorABIError):
            ctx.invoke_resident("f_a1_k1_add_scalar", [d], d, mode=2)
        self.assertNotIn("invoke_resident", session.ops)

    def test_valid_matching_mode_reaches_the_wire(self):
        ctx, session, d = self._ctx_and_desc()
        ctx.invoke_resident("f_a1_k1_add_scalar", [d], d, mode=1)
        self.assertIn("invoke_resident", session.ops)


class TestHostReverifiesEvidenceMode(unittest.TestCase):
    """The host re-checks the DSP-authored evidence mode against the binding."""

    def _board_ctx(self, evidence_mode: int):
        # a minimal board session that mints one storage and replies to
        # invoke_resident with a well-formed board reply whose evidence mode is
        # exactly ``evidence_mode`` -- so we can drive the host's re-check.
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            DeviceTensorDesc,
            HexagonDeviceContext,
            RESIDENT_TENSOR_ABI_VERSION,
        )

        class _BoardEvi:
            is_board = True

            def __init__(self):
                self.ready = {"resident_tensor_abi": RESIDENT_TENSOR_ABI_VERSION}
                self._fd = 700
                self.invalidated = None

            def _invalidate(self, why):
                from helion._compiler.qualcomm.hexagon_device import (
                    SessionInvalidatedError,
                )
                self.invalidated = why
                return SessionInvalidatedError("session", 0, why)

            def _request(self, payload, timeout=None):
                op = payload["op"]
                if op == "buffer_alloc":
                    fd = self._fd
                    self._fd += 1
                    return {"allocation_id": "b0", "fd": fd,
                            "nbytes": payload["nbytes"]}
                if op == "invoke_resident":
                    def _op():
                        return {"fd": 700, "generation": 1, "byte_offset": 0,
                                "span": 16, "dsp_addr": 0x40000000}
                    return {
                        "rpc_rc": abi.HEX_OK,
                        "abi_path": "fd_offset_dsp_map",
                        "evidence": {
                            "magic": abi.RESIDENT_EVIDENCE_ABI_TAG,
                            "abi_version": abi.RESIDENT_ENTRY_ABI_VERSION,
                            "rc": abi.HEX_OK,
                            "mapping_status": abi.HEX_OK,
                            "mode": evidence_mode,
                            "n_operands": 2,
                            "in0": _op(), "out": _op(),
                        },
                    }
                raise AssertionError(op)

        ctx = HexagonDeviceContext(_BoardEvi())
        storage = ctx.buffer_alloc(16)
        storage.incref()
        d = DeviceTensorDesc(
            fd=storage.fd, byte_offset=0, storage_bytes=storage.nbytes,
            logical_bytes=16, dtype="fp32", rank=1, shape=(4,), strides=(1,),
            mapping_generation=ctx.mapping_generation)
        return ctx, d

    def test_matching_evidence_mode_is_accepted(self):
        ctx, d = self._board_ctx(evidence_mode=1)
        resp = ctx.invoke_resident("f_a1_k1_add_scalar", [d], d, mode=1)
        self.assertEqual(resp["rpc_rc"], abi.HEX_OK)

    def test_evidence_mode_zero_against_a_real_selector_invalidates(self):
        from helion._compiler.qualcomm.hexagon_device import (
            SessionInvalidatedError,
        )
        ctx, d = self._board_ctx(evidence_mode=0)
        with self.assertRaises(SessionInvalidatedError):
            ctx.invoke_resident("f_a1_k1_add_scalar", [d], d, mode=1)

    def test_evidence_mode_reporting_the_other_kernel_invalidates(self):
        # host asked for K1 (mode 1); the DSP evidence claims it ran K2 (mode 2).
        from helion._compiler.qualcomm.hexagon_device import (
            SessionInvalidatedError,
        )
        ctx, d = self._board_ctx(evidence_mode=2)
        with self.assertRaises(SessionInvalidatedError):
            ctx.invoke_resident("f_a1_k1_add_scalar", [d], d, mode=1)


def _build_kernels_native():
    """Compile the REAL helion_resident_kernels.c (mode dispatcher + K1/K2) with
    the host compiler so the mode->kernel selection is proven on the same source
    the DSP builds. The header supplies the mode defines it switches on. Since
    F-A3.4 the dispatcher routes modes 513/514 into helion_resident_q8_native.c,
    so that source is linked in too -- the same pair the resident skel builds."""
    td = Path(tempfile.mkdtemp(prefix="helion_kentry_native_"))
    so = td / "libhelion_kernels.so"
    srcs = [_DEVICE_DIR / "helion_resident_kernels.c",
            _DEVICE_DIR / "helion_resident_q8_native.c",
            # F-A4.2: the dispatcher references the four native MLP kernels; link
            # their TU or the .so has undefined symbols. -lm for the GELU tanh.
            _DEVICE_DIR / "helion_resident_mlp_native.c",
            # F-A5.2: the dispatcher now also routes 520-526 into the attention
            # native TU (521/522/523/524 own kernels; 520/525/526 forwards); link
            # it or the shared dispatcher .so has undefined symbols.
            _DEVICE_DIR / "helion_resident_attention_native.c",
            # F-A6.2: the dispatcher also routes 528/527 into the LayerNorm native
            # TU; link it or the shared dispatcher .so has undefined symbols.
            _DEVICE_DIR / "helion_resident_layernorm_native.c",
            _DEVICE_DIR / "helion_resident_symmetric_requant_native.c"]
    r = subprocess.run(
        ["cc", "-fPIC", "-shared", "-ffp-contract=off",
         "-I", str(_DEVICE_DIR), *[str(s) for s in srcs], "-o", str(so), "-lm"],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"native build failed:\n{r.stderr}")
    return ctypes.CDLL(str(so))


class TestNativeKernelEntryDispatchesByMode(unittest.TestCase):
    """The real C dispatcher runs K1 for mode 1, K2 for mode 2, rejects 0."""

    def setUp(self):
        self.lib = _build_kernels_native()
        self.lib.helion_resident_kernel_entry.restype = ctypes.c_int

    def _invoke(self, mode, vals, eps):
        n = len(vals)
        in_buf = (ctypes.c_float * n)(*vals)
        out_buf = (ctypes.c_float * n)(*([0.0] * n))
        null = ctypes.POINTER(ctypes.c_ubyte)()
        rc = self.lib.helion_resident_kernel_entry(
            ctypes.c_int(mode),
            ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0),  # M, N, K
            ctypes.c_float(eps),
            ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_ubyte)), ctypes.c_int(n),
            null, ctypes.c_int(0), null, ctypes.c_int(0),  # in1, in2 unused
            ctypes.cast(out_buf, ctypes.POINTER(ctypes.c_ubyte)), ctypes.c_int(n))
        return rc, list(out_buf)

    def test_mode_1_adds_the_scalar(self):
        rc, out = self._invoke(1, [1.0, 2.0, 3.0], 10.0)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(out, [11.0, 12.0, 13.0])

    def test_mode_2_multiplies_the_scalar(self):
        rc, out = self._invoke(2, [1.0, 2.0, 3.0], 3.0)
        self.assertEqual(rc, abi.HEX_OK)
        self.assertEqual(out, [3.0, 6.0, 9.0])

    def test_mode_0_is_rejected_bad_mode(self):
        rc, out = self._invoke(0, [1.0, 2.0, 3.0], 10.0)
        self.assertEqual(rc, abi.HEX_ERR_BAD_MODE)
        # nothing was computed: the output stays untouched.
        self.assertEqual(out, [0.0, 0.0, 0.0])

    def test_unknown_mode_is_rejected_bad_mode(self):
        rc, _ = self._invoke(9, [1.0, 2.0, 3.0], 10.0)
        self.assertEqual(rc, abi.HEX_ERR_BAD_MODE)

    def test_native_defines_equal_the_python_binding(self):
        # the .so switches on the header defines; assert those defines equal the
        # Python source of truth so a native run can be trusted board-free.
        h = (_DEVICE_DIR / "helion_hexagon_abi.h").read_text()
        for kid, mode in abi.RESIDENT_KERNEL_MODES.items():
            token = f"HELION_RESIDENT_MODE_{kid.upper()}"
            line = next(ln for ln in h.splitlines() if token in ln)
            self.assertEqual(int(line.split()[-1]), mode)


class TestOffboardModelNoLongerMasksMode(unittest.TestCase):
    """The board-free model dispatches by mode and rejects a bad pairing, so a
    missing/wrong mode fails board-free instead of only on silicon."""

    def _ctx_desc(self):
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            DeviceTensorDesc,
            HexagonDeviceContext,
        )
        session = f_a2._ResidentRunnerModel()
        ctx = HexagonDeviceContext(session)
        storage = ctx.buffer_alloc(16)
        storage.incref()
        d = DeviceTensorDesc(
            fd=storage.fd, byte_offset=0, storage_bytes=storage.nbytes,
            logical_bytes=16, dtype="fp32", rank=1, shape=(4,), strides=(1,),
            mapping_generation=ctx.mapping_generation)
        return ctx, session, d

    def test_model_apply_kernel_rejects_mode_zero(self):
        # the model's kernel executor no longer computes by kernel-id alone: a 0
        # mode raises the same bad-mode signal the DSP returns.
        session = f_a2._ResidentRunnerModel()
        with self.assertRaises(AssertionError) as cm:
            session._apply_kernel("f_a1_k1_add_scalar", 0, 1.0,
                                  {"fd": 1, "logical_bytes": 4, "byte_offset": 0},
                                  {"fd": 1, "logical_bytes": 4, "byte_offset": 0})
        self.assertEqual(str(cm.exception), "bad-mode")

    def test_model_apply_kernel_rejects_swapped_mode(self):
        session = f_a2._ResidentRunnerModel()
        with self.assertRaises(AssertionError) as cm:
            # K1's id with K2's selector: swapped pairing, the model refuses.
            session._apply_kernel("f_a1_k1_add_scalar", 2, 1.0,
                                  {"fd": 1, "logical_bytes": 4, "byte_offset": 0},
                                  {"fd": 1, "logical_bytes": 4, "byte_offset": 0})
        self.assertEqual(str(cm.exception), "bad-mode")

    def test_model_invoke_with_bad_mode_returns_abi_band(self):
        # driven through the real host contract: a mode-0 invoke surfaces as an
        # abi-band reject (HEX_ERR_BAD_MODE), not a masked success.
        ctx, session, d = self._ctx_desc()
        # bypass the host pre-RPC guard is impossible via invoke_resident; assert
        # the MODEL itself would reply bad-mode if a 0 reached it.
        reply = session._request(
            {"op": "invoke_resident", "kernel_id": "f_a1_k1_add_scalar",
             "mode": 0, "eps": 1.0,
             "inputs": [{"fd": d.fd, "mapping_generation": d.mapping_generation,
                         "storage_bytes": d.storage_bytes, "byte_offset": 0,
                         "logical_bytes": 16}],
             "output": {"fd": d.fd, "mapping_generation": d.mapping_generation,
                        "storage_bytes": d.storage_bytes, "byte_offset": 0,
                        "logical_bytes": 16}},
            timeout=1.0)
        self.assertEqual(reply["rpc_rc"], abi.HEX_ERR_BAD_MODE)


class TestExistingNumericPathsUnaffected(unittest.TestCase):
    """K1->K2 residency and nonzero-offset views still pass with mode bound."""

    def test_k1_then_k2_still_exact(self):
        module, _ = _module()
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        X = ht.copy_to_hexagon(module, x)
        z = ht.copy_to_cpu((X + 1.0) * 2.0)
        self.assertTrue(torch.equal(z, (x + 1.0) * 2.0))

    def test_nonzero_offset_view_still_consumed(self):
        module, session = _module()
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        X = ht.copy_to_hexagon(module, x)
        Y = X + 1.0
        tail = torch.as_strided(Y, (2,), (1,), 2)
        z = ht.copy_to_cpu(tail * 2.0)
        self.assertTrue(torch.equal(z, torch.tensor([8.0, 10.0])))
        invokes = [p for p in session.payloads if p["op"] == "invoke_resident"]
        self.assertEqual(invokes[0]["mode"], 1)
        self.assertEqual(invokes[1]["mode"], 2)


if __name__ == "__main__":
    unittest.main()
