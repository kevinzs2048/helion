"""Device execution for the explicit quantized API.

This is the seam ``hexagon_quantized_matmul(execution="device")`` calls. It owns
the three things that make a real dispatch different from a board experiment:

* **the kernel build is cached on what changes the source** -- ABI, mode, layout,
  arch, codegen text, flags, numerics contract. Never on M/N/K: the generated C
  is a runtime loop and does not mention them, so a shape in the key would only
  force rebuilds that produce a byte-identical artifact;
* **the resident session is reused** per build. Opening a FastRPC domain is the
  expensive part, and a caller that pays it per call is measuring the wrong
  thing;
* **evidence is collected from the run**, not asserted about it. The counters
  build reports fallback lanes and partial DDR bytes from the device itself, and
  the route decision, build id, packed-weight cache id and session id all travel
  back with the result.

There is deliberately no fallback to host anywhere in here. If the device path
cannot run, the caller gets an exception: silently returning host numbers under
``execution="device"`` would make every measurement and every judge meaningless.
"""

from __future__ import annotations

import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import fused
from . import quantized_api as api
from . import routing as rt
from .device import hexagon_cross as hx
from .device import hexagon_runner as hr
from .hexagon_device import DeviceConfig


@dataclass
class _Build:
    so_path: Path
    build_id: str
    cache_id: str
    compile_s: float
    skel_bytes: int
    generated_c_bytes: int


class DeviceRunnerError(RuntimeError):
    """The device path could not run. Never downgraded to a host result."""


class HexagonDeviceRunner:
    """Compiles once per kernel, opens one session per build, invokes many times.

    ``counters=True`` (the default) builds the diagnostic variant, whose out0
    carries a 24-byte counter tail beyond the ``[M, N]`` result. The tensor
    handed back is still exactly ``[M, N]`` float32 -- the tail is evidence, not
    output -- and ``counters=False`` gives the strict production buffer contract.
    """

    def __init__(self, cfg: DeviceConfig | None = None, *,
                 workdir: Path | None = None, counters: bool = True) -> None:
        self.cfg = cfg or DeviceConfig.from_env()
        self.root = Path(workdir or tempfile.mkdtemp(prefix="helion_qapi_"))
        self.io = self.root / "io"
        self.io.mkdir(parents=True, exist_ok=True)
        self.counters = counters
        self._builds: dict[str, _Build] = {}
        self._sessions: dict[str, hr.ResidentSession] = {}
        self._runner_bin: Path | None = None
        self.stats = {"kernel_builds": 0, "kernel_cache_hits": 0,
                      "sessions_opened": 0, "session_reuses": 0, "invocations": 0,
                      "weight_uploads": 0}
        # Packed weights are owned by the CALLER, so this process does not own
        # their bytes -- but it records which ones it has already seen, which is
        # what makes "host packed hit" a checkable claim rather than an inference
        # from the handle being the same object. Whether a weight is RESIDENT on
        # the device is a separate question answered by the session.
        self._seen_blobs: set[str] = set()
        # handle cache id -> the id the DEVICE derived for those bytes
        self._device_ids: dict[str, str] = {}
        # "host_packed" and "device_weight" are two DIFFERENT caches and are
        # never merged into one flag: host_packed says this process has seen the
        # handle, device_weight says the live session still holds its bytes.
        self._last = {"kernel": None, "session": None,
                      "host_packed": None, "device_weight": None}

    # -- artifacts ------------------------------------------------------------
    def _runner(self) -> Path:
        if self._runner_bin is None:
            self._runner_bin = hr.build_runner(self.root / "runner").path
        return self._runner_bin

    def build_for(self, mode: int, *, hvx: bool = True,
                  fast_fake: bool = False) -> _Build:
        """Cross-compile, or reuse an artifact whose key is unchanged."""
        import time

        key = api.kernel_build_key(mode, hvx=hvx, fast_fake=fast_fake,
                                   arch=rt.SUPPORTED_ARCH)
        cid = key.cache_id
        if cid in self._builds:
            self.stats["kernel_cache_hits"] += 1
            self._last["kernel"] = "hit"
            return self._builds[cid]
        self._last["kernel"] = "miss"
        src = fused.kernel_c(mode)
        dev = hx.device_dir()
        t0 = time.time()
        res = hx.cross_compile_skel(
            src, fused.adapter_c(mode, hvx=hvx, with_counters=self.counters),
            self.root / f"build_{cid[:12]}",
            # Declared per mode: the fused kernels read helion_f32_epilogue.h
            # for the scale contract, and mode 18 also compiles the shared VTCM
            # helper. Both were outside the fingerprint, so editing either left
            # every previously built .so loadable and silently wrong.
            dependencies=[dev / n for n in fused.dependency_headers(mode)],
            support_sources=[dev / n for n in fused.support_sources(mode)])
        b = _Build(so_path=res.so_path, build_id=res.build_id, cache_id=cid,
                   compile_s=time.time() - t0,
                   skel_bytes=res.so_path.stat().st_size,
                   generated_c_bytes=len(src))
        self._builds[cid] = b
        self.stats["kernel_builds"] += 1
        return b

    def _session(self, b: _Build) -> hr.ResidentSession:
        s = self._sessions.get(b.cache_id)
        if s is not None and s.state is hr.SessionState.OPEN:
            self.stats["session_reuses"] += 1
            self._last["session"] = "hit"
            return s
        self._last["session"] = "miss"
        if s is not None:
            # A dead session must not be silently replaced under the same
            # identity -- it is dropped and a new one is opened explicitly.
            self._sessions.pop(b.cache_id, None)
        s = hr.ResidentSession(self.cfg, b.so_path, self._runner(),
                               f"qapi_{b.cache_id[:12]}")
        s.open()
        self._sessions[b.cache_id] = s
        self.stats["sessions_opened"] += 1
        return s

    # -- the call the API makes ----------------------------------------------
    def __call__(self, act: np.ndarray, handle: api.PackedWeightHandle,
                 ascale: np.ndarray, decision: rt.RouteDecision) -> torch.Tensor:
        if decision.selected_path is rt.Path.LEGACY:
            raise DeviceRunnerError(
                f"routing did not select a device path: {decision.reason} "
                f"{list(decision.unsupported_reasons)}")
        # One build per board path: SLOW is the coordinate-addressed scalar,
        # FAST_FAKE the HVX nest with a scalar body, FAST the real thing.
        fast_fake = decision.selected_path is rt.Path.FAST_FAKE
        hvx = decision.selected_path is rt.Path.FAST
        mode = decision.mode
        if mode is None:
            raise DeviceRunnerError("route decision carries no device mode")
        m, k = act.shape
        n = handle.n
        # TWO different questions, deliberately two different names:
        #   host_packed_cache_hit    -- has THIS PROCESS seen this handle
        #   device_weight_resident_hit -- is it resident in THIS SESSION's rpcmem
        # A killed runner makes the first true and the second false. One name for
        # both would report a hit while a megabyte goes back over the wire.
        host_hit = handle.cache_id in self._seen_blobs
        self._seen_blobs.add(handle.cache_id)
        b = self.build_for(mode, hvx=hvx, fast_fake=fast_fake)
        sess = self._session(b)
        rid = "q" + uuid.uuid4().hex[:10]
        extra = fused.counter_slots(mode) * 4 if self.counters else 0
        out_file = self.io / f"{rid}_out.bin"
        out_file.unlink(missing_ok=True)
        # v3 transport: activation and scale travel inline in the request line,
        # the output comes back the same way, and the packed blob is uploaded
        # ONCE per handle and stays resident in the runner's rpcmem. A warm call
        # spawns no adb process and re-sends no weight bytes.
        #
        # The device is asked about the SESSION, not this process: the resident
        # id is what the DEVICE derived from the bytes it received, so a handle
        # whose id the host got wrong misses here instead of running.
        # The SESSION is the authority on what is resident, not this process:
        # as of protocol v4 it holds a bounded LRU, so "resident" is a set
        # membership question and an entry can be evicted by later puts.
        want = sess.resident_device_id(handle.cache_id)
        device_hit = want is not None
        if device_hit:
            upload_bytes = 0
        else:
            want = sess.put_weight(handle.cache_id, handle.blob,
                                   handle.layout_id, k, n)
            self._device_ids[handle.cache_id] = want
            upload_bytes = len(handle.blob)
            self.stats["weight_uploads"] += 1
        self._last["host_packed"] = "hit" if host_hit else "miss"
        self._last["device_weight"] = "hit" if device_hit else "miss"
        a_bytes = ascale.astype(np.float32).tobytes()
        inputs = [
            (act.tobytes(), int(act.size)),
            (hr.ResidentWeight(want), len(handle.blob)),
            (a_bytes, len(a_bytes)),
        ]
        res = sess.invoke(rid, inputs, m * n * 4 + extra, out_file,
                          mode=mode, M=m, N=n, K=k, timeout=300.0,
                          inline_out=True)
        self.stats["invocations"] += 1
        if res.rpc_rc != 0:
            raise DeviceRunnerError(
                f"device returned kernel status {res.rpc_rc} "
                f"(mode={mode}, layout={handle.layout_name}, shape M{m} K{k} N{n})")
        raw = res.inline_output if res.inline_output is not None \
            else out_file.read_bytes()
        # The kernel the DEVICE says it ran must be the one this build was
        # compiled for. Recording a disagreement as evidence is not enough: a
        # result labelled mode 18 that was produced by mode 17 is the exact
        # failure the fidelity work exists to rule out, so it fails the call.
        executed = res.status.get("mode")
        if executed is not None and int(executed) != int(mode):
            raise DeviceRunnerError(
                f"the device executed mode {executed} but this build is mode "
                f"{mode} (build {b.build_id}); refusing to label the result")
        # copy: frombuffer is read-only and torch warns about undefined
        # behaviour on non-writable tensors
        vals = np.frombuffer(raw[: m * n * 4], dtype=np.float32).reshape(
            m, n).copy()
        cnt = (np.frombuffer(raw[m * n * 4:], dtype=np.int32).tolist()
               if extra else None)
        t = torch.from_numpy(vals)
        t.helion_route_evidence = {
            **decision.as_evidence(),
            "execution": "device",
            "kernel_build_id": b.build_id,
            "kernel_cache_id": b.cache_id,
            "packed_cache_id": handle.cache_id,
            "host_packed_cache_hit": host_hit,
            "device_weight_resident_hit": device_hit,
            "device_weight_id": want,
            "device_weight_upload_bytes": upload_bytes,
            "device_weight_evictions": int(res.status.get("cache_evictions") or 0),
            "device_cache_entries": res.status.get("cache_entries"),
            "device_cache_bytes": res.status.get("cache_bytes"),
            "device_cache_capacity": res.status.get("cache_capacity"),
            "session_id": sess.session_id,
            "rpc_count": 1,
            "rpc_rc": res.rpc_rc,
            "cache": dict(self._last),
            "host_packed_cache": self._last["host_packed"],
            "device_weight_cache": self._last["device_weight"],
            "device_weight_cache_hit": bool(
                res.status.get("device_weight_cache_hit")),
            "weight_upload_bytes": (
                0 if self._last["device_weight"] == "hit" else len(handle.blob)),
            "compiled_mode": mode,
            "executed_mode": res.status.get("mode", mode),
            "request_id": res.status.get("request_id"),
            "counters": (dict(zip(fused.counter_names(mode), cnt))
                         if cnt else None),
            "fallback_lanes": (cnt[fused.CN_FB] if cnt else None),
            "partial_ddr_bytes": (cnt[fused.CN_PARTIAL_BYTES] if cnt else None),
            "invoke_us": hr.invoke_us(res.status),
            "canary_ok": hr.canary_ok(res.status),
            "fd_count": res.status.get("fd_count"),
            "packed": handle.as_evidence(),
        }
        return t

    def close(self) -> None:
        for s in self._sessions.values():
            try:
                s.close()
            except Exception:  # a session already dead is not a new failure
                pass
        self._sessions.clear()

    def __enter__(self) -> "HexagonDeviceRunner":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# No `_w` file-staging helper any more: as of v3 nothing this module sends
# reaches the device as a file. Activation and scale go inline, the weight goes
# resident, the output comes back inline.
