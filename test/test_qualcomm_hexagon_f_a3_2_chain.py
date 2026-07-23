"""Phase F-A3.2 (chain): the real GPT-2 layer-0 ``mlp.c_fc`` residency chain
executes end to end over a FAITHFUL multi-input runner model.

F-A3.1 pinned the wire shape (in0/in1/in2 + M/N/K reach the wire) against a
recording stub that computed nothing. This segment runs the numbers: a board-
provenance runner model that resolves every fd, computes mode 513 via the host
source of truth (``resident_q8_ref``) leaving the pre-bias RESIDENT, then computes
mode 514 reading that same resident buffer by fd -- proving:

* the multi-input protocol carries in0 (activation), in1 (weight blob), in2
  (qparam) for K1 and in0 (resident pre-bias), in1 (bias) for K2;
* K1's resident output IS K2's input, by fd + byte_offset + generation, with no
  transfer and no release between the two invokes (zero intermediate host bytes);
* the final result is bit-exact vs the independent oracle.

The runner model is the board-free stand-in Worker-B validates on silicon; the
descriptor arithmetic, the multi-input threading, and the residency identity are
all proven here.
"""

from __future__ import annotations

import base64
import unittest

import numpy as np
import torch

from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device import resident_q8_ref as rq8
from helion._compiler.qualcomm.device.hexagon_device_tensor import (
    DeviceTensorDesc,
    HexagonDeviceContext,
    RESIDENT_TENSOR_ABI_VERSION,
)

_LAYOUT = pf.LAYOUT_HELION_Q8X4X2_KBLOCK_V1
_K_BLOCK = pf.K_BLOCK  # 256


def _synth_q8(seed: int, M: int, K: int, N: int):
    rng = np.random.RandomState(seed)
    D = K // _K_BLOCK
    w_logical = rng.randint(-127, 128, size=(K, N)).astype(np.int8)
    wscale = (rng.rand(D, N).astype(np.float32) * 0.03 + 0.001)
    blob = pf.build_blob(torch.from_numpy(w_logical), torch.from_numpy(wscale),
                         _LAYOUT)
    act_u8 = rng.randint(0, 256, size=(M, K)).astype(np.uint8)
    azp = rng.randint(-20, 20, size=(M,)).astype(np.int32)
    ascale = (rng.rand(M).astype(np.float32) * 0.02 + 0.001)
    bias = (rng.rand(N).astype(np.float32) * 2.0 - 1.0)
    return dict(w_logical=w_logical, wscale=wscale, blob=blob, act_u8=act_u8,
                azp=azp, ascale=ascale, bias=bias, M=M, N=N, K=K, D=D)


def _oracle_pre_bias(c) -> np.ndarray:
    M, N, K, D = c["M"], c["N"], c["K"], c["D"]
    a = c["act_u8"].astype(np.int64)
    w = c["w_logical"].astype(np.int64)
    azp, ascale, wscale = c["azp"], c["ascale"], c["wscale"]
    out = np.zeros((M, N), dtype=np.float32)
    for mi in range(M):
        for ni in range(N):
            acc = np.float32(0.0)
            for di in range(D):
                sl = slice(di * _K_BLOCK, (di + 1) * _K_BLOCK)
                raw = int(a[mi, sl] @ w[sl, ni])
                sumw = int(w[sl, ni].sum())
                corr = raw - int(azp[mi]) * sumw
                acc = np.float32(acc + np.float32(float(corr) * wscale[di, ni]))
            out[mi, ni] = np.float32(acc * ascale[mi])
    return out


class _Q8ResidentRunnerModel:
    """A faithful board-provenance runner model for the F-A3 Q8 chain.

    It maps every operand by fd + byte_offset, dispatches by mode through the
    host source of truth (mode 513 -> resident_q8_projection, mode 514 ->
    resident_bias_add), leaves the output resident, and stamps the DSP-authored
    evidence record the host re-checks. Multi-input: it consumes in0/in1/in2 for
    K1 and in0/in1 for K2 -- no narrowing to inputs[0].
    """

    is_board = True

    def __init__(self) -> None:
        self.ready = {"resident_tensor_abi": RESIDENT_TENSOR_ABI_VERSION}
        self.ops: list[str] = []
        self.payloads: list[dict] = []
        self._by_id: dict[str, dict] = {}
        self._by_fd: dict[int, str] = {}
        self._next_id = 0
        self._next_fd = 300
        self._generation = 1

    def _resolve(self, desc: dict) -> dict:
        aid = self._by_fd.get(desc["fd"])
        if aid is None:
            raise AssertionError("unknown-fd")
        rb = self._by_id[aid]
        if desc["mapping_generation"] != rb["generation"]:
            raise AssertionError("stale-gen")
        if desc["storage_bytes"] != rb["nbytes"]:
            raise AssertionError("storage-skew")
        end = desc["byte_offset"] + desc["logical_bytes"]
        if desc["byte_offset"] < 0 or desc["logical_bytes"] < 0 or end > rb["nbytes"]:
            raise AssertionError("oob")
        return rb

    def _view(self, desc: dict) -> memoryview:
        rb = self._resolve(desc)
        off = desc["byte_offset"]
        return memoryview(rb["mem"])[off:off + desc["logical_bytes"]]

    def _apply(self, payload: dict) -> None:
        mode = payload.get("mode", 0)
        M, N, K = payload["M"], payload["N"], payload["K"]
        ins = payload["inputs"]
        out = payload["output"]
        if mode == abi.RESIDENT_KERNEL_MODES["f_a3_q8_projection_m1"]:
            act = np.frombuffer(bytes(self._view(ins[0])), dtype=np.uint8)
            blob = bytes(self._view(ins[1]))
            in2 = bytes(self._view(ins[2]))
            pre = rq8.resident_q8_projection(act, blob, in2, M=M, N=N, K=K)
            payload_bytes = pre.astype(np.float32).tobytes()
        elif mode == abi.RESIDENT_KERNEL_MODES["f_a3_bias_add_f32"]:
            pre = np.frombuffer(bytes(self._view(ins[0])),
                                dtype=np.float32).reshape(M, N)
            bias = np.frombuffer(bytes(self._view(ins[1])), dtype=np.float32)
            final = rq8.resident_bias_add(pre, bias)
            payload_bytes = final.astype(np.float32).tobytes()
        else:
            raise AssertionError("bad-mode")
        rb = self._resolve(out)
        off = out["byte_offset"]
        rb["mem"][off:off + len(payload_bytes)] = payload_bytes

    def _operand(self, desc: dict) -> dict:
        rb = self._by_id[self._by_fd[desc["fd"]]]
        return {
            "fd": desc["fd"], "generation": rb["generation"],
            "byte_offset": desc["byte_offset"], "span": desc["logical_bytes"],
            "dsp_addr": 0x50000000 + desc["fd"] * 0x1000 + desc["byte_offset"],
        }

    def _request(self, payload: dict, timeout: float | None = None) -> dict:
        op = payload["op"]
        self.ops.append(op)
        self.payloads.append(payload)
        if op == "buffer_alloc":
            aid = f"q{self._next_id}"
            fd = self._next_fd
            self._next_id += 1
            self._next_fd += 1
            nbytes = payload["nbytes"]
            self._by_id[aid] = {"fd": fd, "mem": bytearray(nbytes),
                                "nbytes": nbytes, "generation": self._generation}
            self._by_fd[fd] = aid
            return {"allocation_id": aid, "fd": fd, "nbytes": nbytes}
        if op == "buffer_copy_h2d":
            rb = self._by_id[payload["allocation_id"]]
            data = base64.b64decode(payload["data_b64"])
            off = payload["byte_offset"]
            rb["mem"][off:off + len(data)] = data
            return {"copied": len(data)}
        if op == "buffer_copy_d2h":
            rb = self._by_id[payload["allocation_id"]]
            off = payload["byte_offset"]
            n = payload["nbytes"]
            data = bytes(rb["mem"][off:off + n])
            return {"data_b64": base64.b64encode(data).decode("ascii")}
        if op == "buffer_release":
            rb = self._by_id.pop(payload["allocation_id"], None)
            if rb is not None:
                self._by_fd.pop(rb["fd"], None)
            return {"released": 1}
        if op == "invoke_resident":
            try:
                self._apply(payload)
            except AssertionError as e:
                if str(e) == "bad-mode":
                    return {"rpc_rc": abi.HEX_ERR_BAD_MODE,
                            "abi_path": "fd_offset_dsp_map"}
                raise
            evidence = {
                "magic": abi.RESIDENT_EVIDENCE_ABI_TAG,
                "abi_version": abi.RESIDENT_ENTRY_ABI_VERSION,
                "rc": abi.HEX_OK, "mapping_status": abi.HEX_OK,
                "mode": payload.get("mode", 0),
                "n_operands": len(payload["inputs"]) + 1,
                "in0": self._operand(payload["inputs"][0]),
                "out": self._operand(payload["output"]),
            }
            return {"rpc_rc": 0, "abi_path": "fd_offset_dsp_map",
                    "evidence": evidence}
        raise AssertionError(f"unknown op {op!r}")


def _pack_qparam(azp, ascale) -> bytes:
    return (np.asarray(azp, dtype=np.int32).tobytes()
            + np.asarray(ascale, dtype=np.float32).tobytes())


class TestQ8ResidencyChain(unittest.TestCase):
    """Mode 513 -> resident pre_bias -> mode 514 -> final, over the real
    protocol, computed via the host source of truth."""

    def _run_chain(self, c):
        session = _Q8ResidentRunnerModel()
        ctx = HexagonDeviceContext(session)

        def desc(storage, nbytes, dtype, shape):
            return DeviceTensorDesc(
                fd=storage.fd, byte_offset=0, storage_bytes=storage.nbytes,
                logical_bytes=nbytes, dtype=dtype, rank=len(shape),
                shape=shape, strides=(1,) * len(shape),
                mapping_generation=ctx.mapping_generation)

        M, N, K = c["M"], c["N"], c["K"]
        act_bytes = np.ascontiguousarray(c["act_u8"]).tobytes()
        blob_bytes = bytes(c["blob"])
        in2_bytes = _pack_qparam(c["azp"], c["ascale"])
        bias_bytes = np.ascontiguousarray(c["bias"], dtype=np.float32).tobytes()

        def alloc(nbytes):
            storage = ctx.buffer_alloc(nbytes)
            storage.incref()
            return storage

        s_act = alloc(len(act_bytes))
        s_blob = alloc(len(blob_bytes))
        s_in2 = alloc(len(in2_bytes))
        s_bias = alloc(len(bias_bytes))
        s_pre = alloc(M * N * 4)
        s_final = alloc(M * N * 4)

        ctx.buffer_copy_h2d(s_act, act_bytes, 0)
        ctx.buffer_copy_h2d(s_blob, blob_bytes, 0)
        ctx.buffer_copy_h2d(s_in2, in2_bytes, 0)
        ctx.buffer_copy_h2d(s_bias, bias_bytes, 0)

        d_act = desc(s_act, len(act_bytes), "uint8", (M, K))
        d_blob = desc(s_blob, len(blob_bytes), "int8", (len(blob_bytes),))
        d_in2 = desc(s_in2, len(in2_bytes), "uint8", (len(in2_bytes),))
        d_bias = desc(s_bias, len(bias_bytes), "fp32", (N,))
        d_pre = desc(s_pre, M * N * 4, "fp32", (M, N))
        d_final = desc(s_final, M * N * 4, "fp32", (M, N))

        ctx.invoke_resident("f_a3_q8_projection_m1", [d_act, d_blob, d_in2],
                            d_pre, mode=513, M=M, N=N, K=K)
        ctx.invoke_resident("f_a3_bias_add_f32", [d_pre, d_bias], d_final,
                            mode=514, M=M, N=N, K=0)

        raw = ctx.buffer_copy_d2h(s_final, M * N * 4, 0)
        final = np.frombuffer(raw, dtype=np.float32).reshape(M, N)
        return session, final

    def test_chain_final_matches_oracle(self):
        c = _synth_q8(7, M=1, K=768, N=64)
        _session, final = self._run_chain(c)
        want = (_oracle_pre_bias(c) + c["bias"][None, :]).astype(np.float32)
        self.assertTrue(np.array_equal(final, want))

    def test_three_inputs_for_k1_two_for_k2(self):
        c = _synth_q8(8, M=1, K=512, N=64)
        session, _final = self._run_chain(c)
        invokes = [p for p in session.payloads if p["op"] == "invoke_resident"]
        self.assertEqual(len(invokes), 2)
        self.assertEqual(len(invokes[0]["inputs"]), 3)  # act, blob, qparam
        self.assertEqual(len(invokes[1]["inputs"]), 2)  # pre_bias, bias
        self.assertEqual(invokes[0]["mode"], 513)
        self.assertEqual(invokes[1]["mode"], 514)

    def test_k1_output_is_k2_input_by_fd_offset_generation(self):
        c = _synth_q8(9, M=1, K=256, N=64)
        session, _final = self._run_chain(c)
        k1, k2 = [p for p in session.payloads if p["op"] == "invoke_resident"]
        self.assertEqual(k1["output"]["fd"], k2["inputs"][0]["fd"])
        self.assertEqual(k1["output"]["byte_offset"],
                         k2["inputs"][0]["byte_offset"])
        self.assertEqual(k1["output"]["mapping_generation"],
                         k2["inputs"][0]["mapping_generation"])

    def test_no_transfer_between_the_two_invokes(self):
        c = _synth_q8(10, M=1, K=256, N=64)
        session, _final = self._run_chain(c)
        ops = session.ops
        first = ops.index("invoke_resident")
        second = ops.index("invoke_resident", first + 1)
        between = ops[first:second]
        self.assertNotIn("buffer_copy_h2d", between)
        self.assertNotIn("buffer_copy_d2h", between)
        self.assertNotIn("buffer_release", between)


class TestQ8ChainExceptionPaths(unittest.TestCase):
    """Exception-path coverage for the multi-input resident Q8 chain."""

    def _ctx(self):
        session = _Q8ResidentRunnerModel()
        return session, HexagonDeviceContext(session)

    def _desc(self, ctx, storage, nbytes, dtype, shape):
        return DeviceTensorDesc(
            fd=storage.fd, byte_offset=0, storage_bytes=storage.nbytes,
            logical_bytes=nbytes, dtype=dtype, rank=len(shape), shape=shape,
            strides=(1,) * len(shape),
            mapping_generation=ctx.mapping_generation)

    def test_unbound_mode_refused_before_wire(self):
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            DeviceTensorABIError,
        )
        session, ctx = self._ctx()
        s = ctx.buffer_alloc(64)
        s.incref()
        d = self._desc(ctx, s, 64, "fp32", (16,))
        # a selector the ABI does not bind: refused by the host pre-gate.
        with self.assertRaises(DeviceTensorABIError):
            ctx.invoke_resident("f_a3_q8_projection_m1", [d, d, d], d,
                                mode=999, M=1, N=16, K=0)
        self.assertNotIn("invoke_resident", session.ops)

    def test_k1_id_with_k2_mode_refused_before_wire(self):
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            DeviceTensorABIError,
        )
        session, ctx = self._ctx()
        s = ctx.buffer_alloc(64)
        s.incref()
        d = self._desc(ctx, s, 64, "fp32", (16,))
        # K1's kernel-id paired with K2's selector: inconsistent, refused.
        with self.assertRaises(DeviceTensorABIError):
            ctx.invoke_resident("f_a3_q8_projection_m1", [d, d, d], d,
                                mode=514, M=1, N=16, K=0)
        self.assertNotIn("invoke_resident", session.ops)

    def test_stale_generation_operand_fails_loud(self):
        from helion._compiler.qualcomm.device.hexagon_device_tensor import (
            StaleDeviceTensorError,
        )
        session, ctx = self._ctx()
        s = ctx.buffer_alloc(64)
        s.incref()
        # a descriptor minted in a generation the domain has moved past.
        stale = DeviceTensorDesc(
            fd=s.fd, byte_offset=0, storage_bytes=s.nbytes, logical_bytes=64,
            dtype="fp32", rank=1, shape=(16,), strides=(1,),
            mapping_generation=ctx.mapping_generation - 1)
        with self.assertRaises(StaleDeviceTensorError):
            ctx.invoke_resident("f_a3_bias_add_f32", [stale, stale], stale,
                                mode=514, M=1, N=16, K=0)
        self.assertNotIn("invoke_resident", session.ops)


if __name__ == "__main__":
    unittest.main()
