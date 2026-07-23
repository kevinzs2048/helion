"""Phase F-A3.1: resident ABI v3 -- mode 513/514 + in0/in1/in2/out mapping.

F-A2 closed a scalar K1->K2 residency chain (mode 1/2, single input, resident
ABI v2). F-A3 lifts the same fd+offset residency contract to a real GPT-2
layer-0 ``mlp.c_fc`` chain:

* K1 (mode 513, ``f_a3_q8_projection_m1``): a resident Q8 fused projection that
  reads an activation (in0), a packed weight blob (in1), and a qparam record
  (in2), and leaves the pre-bias fp32 result resident on the DSP;
* K2 (mode 514, ``f_a3_bias_add_f32``): a resident elementwise fp32 bias-add
  that reads K1's resident output (in0) and a per-column bias (in1) and leaves
  the final fp32 result resident.

This first segment closes the *binding and wire shape* only -- the numeric
kernels land in F-A3.2. It proves:

* ``RESIDENT_KERNEL_MODES`` binds the two new kernel-ids to 513/514 and stays a
  1:1 table; the F-A1 selectors 1/2 are untouched;
* ``RESIDENT_ENTRY_ABI_VERSION`` is 3, and mode 512 (legacy fused) is NOT a
  resident selector;
* ``render_c_header`` emits the new mode defines and the checked-in header
  matches (Python<->C drift stays pinned);
* the multi-input resident descriptor path accepts in0/in1/in2 and threads M/N/K
  through ``invoke_resident`` without narrowing to in0.
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

from helion._compiler.qualcomm.device import abi

sys.path.insert(0, str(Path(__file__).parent))

_DEVICE_DIR = Path(__file__).resolve().parents[1] / \
    "helion/_compiler/qualcomm/device"


class TestModeBindingV3(unittest.TestCase):
    """The F-A3 kernel-ids bind to 513/514 in the shared source of truth."""

    def test_q8_projection_binds_to_mode_513(self):
        self.assertEqual(
            abi.RESIDENT_KERNEL_MODES["f_a3_q8_projection_m1"], 513)

    def test_bias_add_binds_to_mode_514(self):
        self.assertEqual(
            abi.RESIDENT_KERNEL_MODES["f_a3_bias_add_f32"], 514)

    def test_resident_mode_for_maps_the_new_ids(self):
        self.assertEqual(abi.resident_mode_for("f_a3_q8_projection_m1"), 513)
        self.assertEqual(abi.resident_mode_for("f_a3_bias_add_f32"), 514)

    def test_f_a1_selectors_are_untouched(self):
        # adding F-A3 must not perturb the scalar chain's binding.
        self.assertEqual(abi.RESIDENT_KERNEL_MODES["f_a1_k1_add_scalar"], 1)
        self.assertEqual(abi.RESIDENT_KERNEL_MODES["f_a1_k2_mul_scalar"], 2)

    def test_binding_is_still_one_to_one(self):
        modes = abi.RESIDENT_KERNEL_MODES
        self.assertEqual(len(set(modes.values())), len(modes))

    def test_valid_modes_include_513_and_514_not_zero(self):
        self.assertIn(513, abi.RESIDENT_VALID_MODES)
        self.assertIn(514, abi.RESIDENT_VALID_MODES)
        self.assertNotIn(0, abi.RESIDENT_VALID_MODES)

    def test_legacy_fused_mode_512_is_not_a_resident_selector(self):
        # mode 512 is the legacy single-RPC fused projection (Phase E), a
        # separate path; it must never be a resident-entry selector.
        self.assertNotIn(512, abi.RESIDENT_VALID_MODES)
        self.assertNotIn(512, abi.RESIDENT_KERNEL_MODES.values())


class TestResidentEntryAbiV3(unittest.TestCase):
    """The resident entrypoint ABI version bumps to 3 for the F-A3 chain."""

    def test_resident_entry_abi_version_is_3(self):
        self.assertEqual(abi.RESIDENT_ENTRY_ABI_VERSION, 3)

    def test_header_renders_the_new_mode_defines(self):
        h = abi.render_c_header()
        self.assertIn(
            "#define HELION_RESIDENT_MODE_F_A3_Q8_PROJECTION_M1", h)
        self.assertIn(
            "#define HELION_RESIDENT_MODE_F_A3_BIAS_ADD_F32", h)
        self.assertIn("#define HELION_RESIDENT_ENTRY_ABI_VERSION 3", h)

    def test_checked_in_header_matches_python_source(self):
        checked_in = (_DEVICE_DIR / "helion_hexagon_abi.h").read_text()
        self.assertEqual(checked_in, abi.render_c_header())

    def test_checked_in_header_binds_each_resident_mode(self):
        checked_in = (_DEVICE_DIR / "helion_hexagon_abi.h").read_text()
        for kid, mode in abi.RESIDENT_KERNEL_MODES.items():
            token = f"HELION_RESIDENT_MODE_{kid.upper()}"
            line = next(ln for ln in checked_in.splitlines() if token in ln)
            self.assertEqual(int(line.split()[-1]), mode)


class _RecordingSession:
    """A minimal off-board session that records every invoke payload and replies
    with a well-formed non-board success, so the host wire shape (in0/in1/in2 +
    M/N/K) can be pinned without the numeric kernel (that lands in F-A3.2)."""

    is_board = False

    def __init__(self):
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            RESIDENT_TENSOR_ABI_VERSION,
        )
        self.ready = {"resident_tensor_abi": RESIDENT_TENSOR_ABI_VERSION}
        self._fd = 900
        self.payloads = []

    def _invalidate(self, why):
        from helion._compiler.qualcomm.hexagon_device import (
            SessionInvalidatedError,
        )
        return SessionInvalidatedError("session", 0, why)

    def _request(self, payload, timeout=None):
        self.payloads.append(payload)
        op = payload["op"]
        if op == "buffer_alloc":
            fd = self._fd
            self._fd += 1
            return {"allocation_id": f"b{fd}", "fd": fd,
                    "nbytes": payload["nbytes"]}
        if op == "invoke_resident":
            # off-board success: rc 0 WITHOUT the board FD+offset marker.
            return {"rpc_rc": abi.HEX_OK, "abi_path": "in_process_model"}
        raise AssertionError(op)


class TestMultiInputDescriptorWireShape(unittest.TestCase):
    """A resident invoke threads in0/in1/in2 + M/N/K to the wire, no narrowing."""

    def _ctx(self):
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            HexagonDeviceContext,
        )
        return HexagonDeviceContext(_RecordingSession())

    def _desc(self, ctx, nbytes, dtype, shape, strides):
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            DeviceTensorDesc,
        )
        storage = ctx.buffer_alloc(nbytes)
        storage.incref()
        return DeviceTensorDesc(
            fd=storage.fd, byte_offset=0, storage_bytes=storage.nbytes,
            logical_bytes=nbytes, dtype=dtype, rank=len(shape), shape=shape,
            strides=strides, mapping_generation=ctx.mapping_generation)

    def _q8_operands(self, ctx):
        # in0 activation uint8[K]=768, in1 weight blob int8[body]=2304, in2
        # qparam record uint8[16]; out pre-bias fp32[N]=3072*4. Byte lengths are
        # illustrative for the wire-shape proof only; F-A3.2 pins real geometry.
        in0 = self._desc(ctx, 768, "uint8", (768,), (1,))
        in1 = self._desc(ctx, 2304, "int8", (2304,), (1,))
        in2 = self._desc(ctx, 16, "uint8", (16,), (1,))
        out = self._desc(ctx, 3072 * 4, "fp32", (3072,), (1,))
        return in0, in1, in2, out

    def test_three_inputs_all_reach_the_wire(self):
        ctx = self._ctx()
        in0, in1, in2, out = self._q8_operands(ctx)
        ctx.invoke_resident("f_a3_q8_projection_m1", [in0, in1, in2], out,
                            mode=513, M=1, N=3072, K=768)
        inv = [p for p in ctx._session.payloads
               if p["op"] == "invoke_resident"][0]
        self.assertEqual(len(inv["inputs"]), 3)
        self.assertEqual(inv["inputs"][0]["fd"], in0.fd)
        self.assertEqual(inv["inputs"][1]["fd"], in1.fd)
        self.assertEqual(inv["inputs"][2]["fd"], in2.fd)
        self.assertEqual(inv["output"]["fd"], out.fd)

    def test_projection_extents_thread_to_the_wire(self):
        ctx = self._ctx()
        in0, in1, in2, out = self._q8_operands(ctx)
        ctx.invoke_resident("f_a3_q8_projection_m1", [in0, in1, in2], out,
                            mode=513, M=1, N=3072, K=768)
        inv = [p for p in ctx._session.payloads
               if p["op"] == "invoke_resident"][0]
        self.assertEqual((inv["M"], inv["N"], inv["K"]), (1, 3072, 768))
        self.assertEqual(inv["mode"], 513)

    def test_mode_513_matching_binding_reaches_the_wire(self):
        ctx = self._ctx()
        in0, in1, in2, out = self._q8_operands(ctx)
        # a valid, binding-matching mode is not rejected by the host pre-gate.
        resp = ctx.invoke_resident("f_a3_q8_projection_m1", [in0, in1, in2],
                                   out, mode=513, M=1, N=3072, K=768)
        self.assertEqual(resp["rpc_rc"], abi.HEX_OK)

    def test_bias_add_two_inputs_reach_the_wire(self):
        ctx = self._ctx()
        # K2 bias-add consumes in0 (K1 resident output) + in1 (per-column bias).
        pre = self._desc(ctx, 3072 * 4, "fp32", (3072,), (1,))
        bias = self._desc(ctx, 3072 * 4, "fp32", (3072,), (1,))
        out = self._desc(ctx, 3072 * 4, "fp32", (3072,), (1,))
        ctx.invoke_resident("f_a3_bias_add_f32", [pre, bias], out,
                            mode=514, M=1, N=3072, K=0)
        inv = [p for p in ctx._session.payloads
               if p["op"] == "invoke_resident"][0]
        self.assertEqual(len(inv["inputs"]), 2)
        self.assertEqual(inv["mode"], 514)

    def test_q8_mode_wrong_binding_is_refused_before_wire(self):
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            DeviceTensorABIError,
        )
        ctx = self._ctx()
        in0, in1, in2, out = self._q8_operands(ctx)
        # K1's id with K2's selector: inconsistent pairing, refused pre-wire.
        with self.assertRaises(DeviceTensorABIError):
            ctx.invoke_resident("f_a3_q8_projection_m1", [in0, in1, in2], out,
                                mode=514, M=1, N=3072, K=768)
        self.assertFalse([p for p in ctx._session.payloads
                          if p["op"] == "invoke_resident"])


if __name__ == "__main__":
    unittest.main()
