"""D4.1: the promoted mode 18, through the public API, with no authorisation.

Run:  python test/qualcomm_d41_board.py [--out /tmp/d41_report.json]

Promotion changes the numerics contract, the contract is part of the build key,
so mode 18 gets a NEW build id for byte-identical generated C. That means the
remote artifact from D4 is stale by construction and this run must not touch it:
the old remote directory is removed and the kernel is built fresh.

Three things are checked, and nothing else -- the six-group D4 acceptance is not
re-run, because what changed is the status and the routing, not the arithmetic:

1. one real projection (GPT-2 c_fc) at M=28 and M=1, called with
   ``epilogue="scalar_ieee"`` and NO ``experimental_numerics``, which before
   D4.1 would have been refused;
2. the Q4 short prompt's full 16-token generation, entirely on mode 18, whose
   tokens must equal the ones D4 recorded as well as both CPU references;
3. the default Q4 path, which must still be mode 17.

``production_ready`` must now read True everywhere mode 18 appears.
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
from helion._compiler.qualcomm.hexagon_device import DeviceConfig

import qualcomm_s3b_board as b1
import qualcomm_s3b_host as s3b

K, N = 768, 3072                        # GPT-2 c_fc
M17 = fused.MODE_Q4_FUSED_U8_F32_V1
M18 = fused.MODE_Q4_FUSED_U8_F32_SCALAR_EPILOGUE_V1
PROMOTED = ns.Q4_FUSED_SCALAR_IEEE_VTCM_V73
GENERATED_TOKENS = 16
PROJECTIONS = 48
D4_RESULTS = Path(__file__).resolve().parent / "qualcomm_d4_results.json"
D4_MODE18_CACHE_ID = "cd1319dd5e51c3afb650054ad921bc62"   # while pending


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/d41_report.json")
    args = ap.parse_args()

    cfg = DeviceConfig.from_env()
    rep: dict = {
        "stage": "D4.1: promoted mode 18 through the public API",
        "target": "QCS8550 Hexagon v73 DSP/HVX",
        "promotion": {"status": PROMOTED,
                      "production_ready": ns.is_production_ready(PROMOTED),
                      "previous_status_still_defined":
                          ns.Q4_FUSED_SCALAR_IEEE_VTCM_V73_PENDING_MODEL},
        "experimental_numerics_used": False,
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
        print(f"   {label:66s} {'OK ' if cond else 'FAIL'} {detail}", flush=True)
        return bool(cond)

    # ---- the build identity moved, the kernel text did not ---------------
    key18 = api.kernel_build_key(M18)
    rep["build_key"] = {"mode": M18, "cache_id": key18.cache_id,
                        "numerics_contract": key18.numerics_contract,
                        "d4_cache_id_while_pending": D4_MODE18_CACHE_ID}
    check("mode 18's build key changed with the numerics contract",
          key18.cache_id != D4_MODE18_CACHE_ID
          and key18.numerics_contract == PROMOTED,
          f"{D4_MODE18_CACHE_ID} -> {key18.cache_id}")

    # remove the stale remote directory from the D4 build before anything runs
    old_dir = f"{cfg.remote_dir}/qapi_{D4_MODE18_CACHE_ID[:12]}"
    subprocess.run([cfg.adb, "-s", cfg.device, "shell", f"rm -rf {old_dir}"],
                   capture_output=True)
    rep["removed_stale_remote_dir"] = old_dir
    print(f"== removed stale remote artifact {old_dir} ==", flush=True)

    base, _tok = s3b.load()
    runner = dr.HexagonDeviceRunner()
    torch_op.set_device_runner(runner)

    try:
        # ---- 1. one real projection, no authorisation ------------------
        w = base.transformer.h[0].mlp.c_fc.weight.detach()
        w_kn = (w if w.shape == (K, N) else w.t()).contiguous()
        q, scale = tm.quantize_weight_groupwise(w_kn, layout_id=api.LAYOUT_Q4)

        def module(epilogue):
            return tm.HexagonQuantizedLinear(
                q, scale, None, layout_id=api.LAYOUT_Q4, execution="device",
                path="fast", epilogue=epilogue)   # NO experimental_numerics

        fid = module("scalar_ieee")
        check("the module needs no experimental authorisation",
              fid.experimental_numerics is False)
        host_mod = module("scalar_ieee")
        host_mod.execution = "host"
        g = torch.Generator().manual_seed(7)
        xs = {28: torch.randn(28, K, generator=g), 1: torch.randn(1, K, generator=g)}
        host = {m: host_mod(x).detach().clone() for m, x in xs.items()}

        pre = torch_op.preload_hexagon_weights(
            [torch_op.REGISTRY.entry(fid.ensure_registered()).handle],
            epilogue="scalar_ieee")
        rep["preload"] = pre
        b = runner.build_for(M18, hvx=True)
        rep["fresh_build"] = {"build_id": b.build_id, "cache_id": b.cache_id}
        print(f"== fresh build {b.build_id} (cache {b.cache_id}) ==", flush=True)

        for m, x in xs.items():
            before = runner.stats["invocations"]
            got = fid(x)
            rpc = runner.stats["invocations"] - before
            ev = dict(fid.last_route_evidence)
            rep["evidence"][f"c_fc_M{m}"] = ev
            cnt = ev.get("counters") or {}
            check(f"[c_fc M={m}] mode 18, production_ready True, no "
                  f"authorisation",
                  ev.get("mode") == M18 and ev.get("executed_mode") == M18
                  and ev.get("numerics_status") == PROMOTED
                  and ev.get("production_ready") is True
                  and ev.get("experimental_numerics") is False,
                  f"mode={ev.get('mode')} status={ev.get('numerics_status')} "
                  f"ready={ev.get('production_ready')}")
            check(f"[c_fc M={m}] bit-identical to the host bridge",
                  torch.equal(got, host[m]),
                  f"max|d|={float((got - host[m]).abs().max()):.3e}")
            fid.path = "slow"
            slow = fid(x)
            fid.path = "fast"
            check(f"[c_fc M={m}] bit-identical to the device scalar path",
                  torch.equal(got, slow),
                  f"max|d|={float((got - slow).abs().max()):.3e}")
            check(f"[c_fc M={m}] 1 RPC, resident hit, 0 B uploaded",
                  rpc == 1 and bool(ev.get("device_weight_resident_hit"))
                  and ev.get("device_weight_upload_bytes") == 0,
                  f"rpc={rpc}")
            check(f"[c_fc M={m}] VTCM 1/1, canaries checked, "
                  f"partial_ddr_bytes 0",
                  cnt.get("vtcm_acquires") == 1 and cnt.get("vtcm_releases") == 1
                  and cnt.get("canary_checks") == m * (N // 64)
                  and cnt.get("partial_ddr_bytes") == 0,
                  f"acq={cnt.get('vtcm_acquires')} rel={cnt.get('vtcm_releases')} "
                  f"canary={cnt.get('canary_checks')}")

        # ---- 2. the Q4 short prompt, all 16 tokens, all mode 18 ---------
        print("== Q4 short prompt, 16 tokens, whole trajectory ==", flush=True)
        assets = s3b.check_assets(base, _tok)
        ids = torch.tensor([assets["prompts"]["short"]["token_ids"]],
                           dtype=torch.long)
        ao, _ = s3b.torchao_cpu_model(base, torch.int4)
        ao_run = s3b.greedy_generate(ao, ids, GENERATED_TOKENS,
                                     prompt_key="short")
        model, mods = s3b.bridge_model(base, api.LAYOUT_Q4, torch.int4,
                                       symmetric=s3b.PRIMARY_ACT_SYMMETRIC)
        for _n, mod in mods:
            mod.execution, mod.path = "host", "auto"
            mod.epilogue = "scalar_ieee"          # no authorisation anywhere
        host_run = b1.run_capturing(model, ids, GENERATED_TOKENS, mods,
                                    prompt_key="short")
        for _n, mod in mods:
            mod.execution, mod.path = "device", "fast"
        check("no projection carries an experimental authorisation",
              all(m.experimental_numerics is False for _n, m in mods))
        torch_op.preload_hexagon_weights(
            [torch_op.REGISTRY.entry(m.ensure_registered()).handle
             for _n, m in mods], epilogue="scalar_ieee")
        t0 = time.perf_counter()
        dev = b1.run_capturing(model, ids, GENERATED_TOKENS, mods,
                               runner=runner, prompt_key="short")
        rep["perf_us"]["generation_total"] = (time.perf_counter() - t0) * 1e6

        dev16 = dev["res"].tokens[:GENERATED_TOKENS]
        rep["tokens"] = {"device": dev16,
                         "host_bridge": host_run["res"].tokens[:GENERATED_TOKENS],
                         "torchao": ao_run.tokens[:GENERATED_TOKENS]}
        check("16 tokens == host bridge",
              dev16 == host_run["res"].tokens[:GENERATED_TOKENS])
        check("16 tokens == torchao", dev16 == ao_run.tokens[:GENERATED_TOKENS])
        if D4_RESULTS.is_file():
            d4 = json.loads(D4_RESULTS.read_text())
            d4_short = d4["groups"]["Q4/short"]["tokens_device"]
            rep["tokens"]["d4_committed"] = d4_short
            check("16 tokens == the sequence D4 recorded", dev16 == d4_short,
                  f"d4={d4_short[:4]}... now={dev16[:4]}...")

        bad = []
        for i in range(GENERATED_TOKENS):
            rv = b1.route_verdict(dev["evidence"][i], M18)
            ev_any = next(iter(dev["evidence"][i].values()))
            if not (rv["n"] == PROJECTIONS and rv["all_hit"] and rv["mode_ok"]
                    and rv["zero_upload"] and rv["zero_evict"] and rv["all_fast"]):
                bad.append(f"step{i}:route")
            if dev["rpc"][i] != PROJECTIONS:
                bad.append(f"step{i}:rpc={dev['rpc'][i]}")
            if not np.array_equal(dev["res"].logits_last[i],
                                  host_run["res"].logits_last[i]):
                bad.append(f"step{i}:logits")
            if not torch.equal(dev["final_hidden"][i],
                               host_run["final_hidden"][i]):
                bad.append(f"step{i}:final_hidden")
            if not b1.kv_equal(dev["kv"][i], host_run["kv"][i]):
                bad.append(f"step{i}:kv")
            if not (ev_any.get("production_ready") is True
                    and ev_any.get("numerics_status") == PROMOTED
                    and ev_any.get("experimental_numerics") is False):
                bad.append(f"step{i}:status")
        check(f"every step: mode 18, {PROJECTIONS} RPC, resident, 0 B, "
              f"0 evictions, logits/hidden/KV bit-identical, production_ready",
              not bad, str(bad[:4]))
        total_rpc = sum(dev["rpc"][:GENERATED_TOKENS])
        check(f"{GENERATED_TOKENS}x{PROJECTIONS} = "
              f"{GENERATED_TOKENS * PROJECTIONS} generation RPC",
              total_rpc == GENERATED_TOKENS * PROJECTIONS, str(total_rpc))
        rep["evidence"]["generation_step0"] = next(
            iter(dev["evidence"][0].values()))

        # ---- 3. the default path is still mode 17 -----------------------
        print("== default Q4 smoke ==", flush=True)
        for _n, mod in mods:
            mod.epilogue = "default"
        torch_op.preload_hexagon_weights(
            [torch_op.REGISTRY.entry(m.ensure_registered()).handle
             for _n, m in mods], epilogue="default")
        with torch.no_grad():
            out = model(ids, use_cache=True)
        ev17 = dict(mods[0][1].last_route_evidence)
        rep["evidence"]["default_q4"] = ev17
        check("the default Q4 path is still mode 17",
              ev17.get("mode") == M17 and ev17.get("executed_mode") == M17
              and ev17.get("requested_epilogue") == "default",
              f"mode={ev17.get('mode')}")
        check("the default path produced a finite result",
              bool(torch.isfinite(out.logits).all()))
    finally:
        torch_op.close_device_runner()

    rep["all_green"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nreport -> {args.out}   all_green={rep['all_green']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
