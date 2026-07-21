"""D2.2: the public interface reaching mode 18, on Hexagon v73.

Run:  python test/qualcomm_d22_board.py [--out /tmp/d22_report.json]

A minimum real carrier, deliberately not D4: ONE GPT-2 Q4 projection (``c_fc``,
K=768 N=3072), one M=28 prefill-shaped input and one M=1 decode-shaped input.
The point is not the arithmetic -- D2.1 settled that -- but the PATH: every call
here goes through ``HexagonQuantizedLinear`` and the registered custom op, with
``epilogue="scalar_ieee"`` and ``experimental_numerics=True``, and nothing calls
a device helper directly.

What that adds over D2.1:

* the public op really reaches mode 18, and the route evidence says so in the
  caller's own terms (requested/selected epilogue, the authorisation, the
  pending status, production_ready False);
* the same module with the DEFAULT epilogue still runs mode 17, in the same
  process, so the switch is per-call configuration rather than a global mood;
* the weight is preloaded for the epilogue about to run, so a mode-18 call is a
  resident hit with zero upload -- the thing that would otherwise show up in D4
  as a mysterious per-step cost.

Bit equality is checked against BOTH the host bridge (same module,
``execution="host"``) and the device's own scalar path, because those are two
different claims: one says the device agrees with the documented semantics, the
other says the fidelity kernel agrees with IEEE scalar arithmetic.

Performance is recorded for the log only. No new gate is set here.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helion._compiler.qualcomm import device_runner as dr
from helion._compiler.qualcomm import fused
from helion._compiler.qualcomm import numerics_status as ns
from helion._compiler.qualcomm import quantized_api as api
from helion._compiler.qualcomm import routing as rt
from helion._compiler.qualcomm import torch_module as tm
from helion._compiler.qualcomm import torch_op

K, N = 768, 3072                      # GPT-2 c_fc
M_PREFILL, M_DECODE = 28, 1
M17 = fused.MODE_Q4_FUSED_U8_F32_V1
M18 = fused.MODE_Q4_FUSED_U8_F32_SCALAR_EPILOGUE_V1
PENDING = ns.Q4_FUSED_SCALAR_IEEE_VTCM_V73_PENDING_MODEL


def gpt2_c_fc_weight() -> torch.Tensor:
    """The real c_fc weight if the S3 assets are present; else a fixture.

    Which one was used is RECORDED, because "a real projection" and "a plausible
    one" are different claims and the report must not blur them.
    """
    try:
        import qualcomm_s3b_host as s3b

        base, _tok = s3b.load()
        w = base.transformer.h[0].mlp.c_fc.weight.detach()
        return (w if w.shape == (K, N) else w.t()).contiguous(), "gpt2 layer0 c_fc"
    except Exception as e:                                # pragma: no cover
        g = torch.Generator().manual_seed(11)
        return (torch.randn(K, N, generator=g) * 0.02).contiguous(), \
            f"synthetic fixture ({type(e).__name__})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/d22_report.json")
    args = ap.parse_args()

    rep: dict = {
        "stage": "D2.2: the public interface reaching mode 18",
        "target": "QCS8550 Hexagon v73 DSP/HVX",
        "carrier": f"one GPT-2 Q4 projection c_fc K={K} N={N}, "
                   f"M={M_PREFILL} prefill and M={M_DECODE} decode",
        "path": "HexagonQuantizedLinear -> helion_hexagon::quantized_linear; "
                "no device helper is called directly",
        "not_d4": "one projection, two inputs; no generation, no KV cache",
        "checks": [], "evidence": {}, "perf_us": {},
    }
    try:
        rep["head"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parent.parent)).stdout.strip()
    except Exception:                                     # pragma: no cover
        pass

    ok = True

    def check(label, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        rep["checks"].append({"case": label, "ok": bool(cond), "detail": str(detail)})
        print(f"   {label:64s} {'OK ' if cond else 'FAIL'} {detail}", flush=True)
        return bool(cond)

    w_f32, w_source = gpt2_c_fc_weight()
    rep["weight_source"] = w_source
    print(f"== D2.2 carrier: {w_source} ==", flush=True)

    q, scale = tm.quantize_weight_groupwise(w_f32, layout_id=api.LAYOUT_Q4)
    runner = dr.HexagonDeviceRunner()
    torch_op.set_device_runner(runner)

    def module(epilogue, experimental):
        return tm.HexagonQuantizedLinear(
            q, scale, None, layout_id=api.LAYOUT_Q4, execution="device",
            path="fast", epilogue=epilogue, experimental_numerics=experimental)

    try:
        g = torch.Generator().manual_seed(7)
        xs = {M_PREFILL: torch.randn(M_PREFILL, K, generator=g),
              M_DECODE: torch.randn(M_DECODE, K, generator=g)}

        # ---- the host bridge reference, through the same module ----------
        host_mod = module("scalar_ieee", True)
        host_mod.execution = "host"
        host = {m: host_mod(x).detach().clone() for m, x in xs.items()}

        # ---- preload for the epilogue we are about to run -----------------
        fid = module("scalar_ieee", True)
        handle = torch_op.REGISTRY.entry(fid.ensure_registered()).handle
        pre = torch_op.preload_hexagon_weights([handle], epilogue="scalar_ieee")
        rep["preload"] = pre
        check("weight preloaded into the mode-18 session",
              pre["misses"] == 1 and pre["hits"] == 0,
              f"uploaded {pre['uploaded_bytes']} B")

        for m, x in xs.items():
            before = runner.stats["invocations"]
            t0 = time.perf_counter()
            got = fid(x)
            dt = (time.perf_counter() - t0) * 1e6
            rpc = runner.stats["invocations"] - before
            ev = dict(fid.last_route_evidence)
            rep["evidence"][f"M{m}"] = ev
            rep["perf_us"][f"mode18_M{m}"] = {"wall": dt,
                                              "invoke_us": ev.get("invoke_us")}

            check(f"[M={m}] the public op ran mode 18",
                  ev.get("mode") == M18 and ev.get("executed_mode") == M18,
                  f"mode={ev.get('mode')} executed={ev.get('executed_mode')}")
            check(f"[M={m}] evidence names the epilogue the caller asked for",
                  ev.get("requested_epilogue") == "scalar_ieee"
                  and ev.get("selected_epilogue") == "scalar_ieee"
                  and ev.get("experimental_numerics") is True,
                  f"{ev.get('requested_epilogue')}/{ev.get('selected_epilogue')}")
            check(f"[M={m}] evidence carries the pending status and "
                  f"production_ready False",
                  ev.get("numerics_status") == PENDING
                  and ev.get("production_ready") is False,
                  f"{ev.get('numerics_status')} ready={ev.get('production_ready')}")
            check(f"[M={m}] one RPC, resident weight hit, zero upload",
                  rpc == 1 and ev.get("rpc_count") == 1
                  and bool(ev.get("device_weight_resident_hit"))
                  and ev.get("device_weight_upload_bytes") == 0,
                  f"rpc={rpc} hit={ev.get('device_weight_resident_hit')} "
                  f"upload={ev.get('device_weight_upload_bytes')}")
            cnt = ev.get("counters") or {}
            check(f"[M={m}] VTCM acquire/release 1/1, canaries checked, "
                  f"partial_ddr_bytes 0",
                  cnt.get("vtcm_acquires") == 1 and cnt.get("vtcm_releases") == 1
                  and cnt.get("canary_checks") == m * (N // 64)
                  and cnt.get("partial_ddr_bytes") == 0,
                  f"acq={cnt.get('vtcm_acquires')} rel={cnt.get('vtcm_releases')} "
                  f"canary={cnt.get('canary_checks')} "
                  f"ddr={cnt.get('partial_ddr_bytes')}")
            check(f"[M={m}] three VTCM sizes reported separately",
                  cnt.get("partial_vtcm_peak_bytes") == (K // 256) * 64 * 4
                  and cnt.get("vtcm_granted_bytes") == 262144,
                  f"peak={cnt.get('partial_vtcm_peak_bytes')} "
                  f"requested={cnt.get('vtcm_requested_bytes')} "
                  f"granted={cnt.get('vtcm_granted_bytes')}")
            check(f"[M={m}] mode 18 is bit-identical to the host bridge",
                  torch.equal(got, host[m]),
                  f"max|d|={float((got - host[m]).abs().max()):.3e}")

            # the device's own scalar path, same module, same weight
            fid.path = "slow"
            slow = fid(x)
            fid.path = "fast"
            check(f"[M={m}] mode 18 is bit-identical to the DEVICE scalar path",
                  torch.equal(got, slow),
                  f"max|d|={float((got - slow).abs().max()):.3e}")

        # ---- the default epilogue still runs mode 17, same process --------
        print("== default-epilogue regression ==", flush=True)
        dflt = module("default", False)
        torch_op.preload_hexagon_weights(
            [torch_op.REGISTRY.entry(dflt.ensure_registered()).handle],
            epilogue="default")
        for m, x in xs.items():
            out17 = dflt(x)
            ev17 = dict(dflt.last_route_evidence)
            rep["evidence"][f"default_M{m}"] = ev17
            rep["perf_us"][f"mode17_M{m}"] = {"invoke_us": ev17.get("invoke_us")}
            check(f"[default M={m}] still mode 17, default epilogue, "
                  f"production-ready",
                  ev17.get("mode") == M17 and ev17.get("executed_mode") == M17
                  and ev17.get("requested_epilogue") == "default"
                  and ev17.get("production_ready") is True,
                  f"mode={ev17.get('mode')} ready={ev17.get('production_ready')}")
            check(f"[default M={m}] produced a finite result of the right shape",
                  tuple(out17.shape) == (m, N) and bool(
                      torch.isfinite(out17).all()))

        # ---- negative controls, through the PUBLIC surface -----------------
        print("== negative controls (public surface) ==", flush=True)
        noauth = module("scalar_ieee", False)
        try:
            noauth(xs[M_DECODE])
            rc = "no exception"
        except rt.RoutingUnsupported as e:
            rc = f"RoutingUnsupported: {str(e)[:60]}"
        except Exception as e:                            # pragma: no cover
            rc = f"{type(e).__name__}: {e}"
        check("scalar_ieee without experimental_numerics is refused",
              rc.startswith("RoutingUnsupported"), rc)

        copied = __import__("copy").deepcopy(fid)
        try:
            copied(xs[M_DECODE])
            rc2 = "no exception"
        except rt.RoutingUnsupported as e:
            rc2 = f"RoutingUnsupported: {str(e)[:60]}"
        except Exception as e:                            # pragma: no cover
            rc2 = f"{type(e).__name__}: {e}"
        check("a deepcopy keeps the epilogue but loses the authorisation",
              copied.epilogue == "scalar_ieee"
              and copied.experimental_numerics is False
              and rc2.startswith("RoutingUnsupported"), rc2)

        check("mode 18's status is still not production-ready",
              not ns.is_production_ready(PENDING)
              and PENDING not in ns.PRODUCTION_READY_STATUSES)
    finally:
        torch_op.close_device_runner()

    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={rep['all_green']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
