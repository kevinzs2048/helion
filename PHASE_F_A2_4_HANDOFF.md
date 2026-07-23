# Phase F-A2.4 HANDOFF — runner control-protocol alignment (Worker-A → Worker-B)

Board-free freeze of F-A2.4. This closes one item: the runner's JSON control
protocol was still **4** while the host requires **5**, the exact skew a v4
runner hits at a v5 host's READY gate. F-A2.4 aligns the runner to 5, pins a
permanent consistency check, and repairs a pre-existing red test that F-A2.2
left behind.

Phase F is **not** complete: no silicon bit-exact, no real residency, no
transport ledger. This is the protocol-alignment + test freeze only. A stays
off the board and does not push.

## Scope (exactly what changed, and what did not)

Changed: the runner control-protocol version constant + its tests + this
HANDOFF. **Not** changed: resident descriptor ABI, DSP ABI, kernel IDs, or any
numeric/execution logic. The host constant `RUNNER_PROTOCOL_VERSION` stays 5
(no downgrade). The v4 preflight artifacts Worker-B froze are untouched.

## Commit chain (full 40-hex, linear; no amend/rebase)

| step | SHA | responsibility |
|------|-----|----------------|
| parent | `856ef4d2ebf920c0cf7c9bbb678b833f8f5315f2` | F-A2.3 HANDOFF freeze (prior HEAD) |
| code-only | `d9bc4df65b3ebb66d68f00a4c2345a8f86800c83` | runner 4→5 + resident-session consistency check + q8 dual-handler timing fix |
| HANDOFF | _(this commit; parent = code-only)_ | this document |

- **code-only HEAD:** `d9bc4df65b3ebb66d68f00a4c2345a8f86800c83`
- **code-only parent:** `856ef4d2ebf920c0cf7c9bbb678b833f8f5315f2`
- branch `phase-f-device-tensor`; ancestry strictly linear parent → code-only → HANDOFF.

## code-only diffstat (3 files, +169 / −8)

```
 helion/_compiler/qualcomm/device/runner.cpp |   8 +-
 test/test_qualcomm_q8_partial.py            |  55 ++++++++++++--
 test/test_qualcomm_resident_session.py      | 114 ++++++++++++++++++++++++++++
 3 files changed, 169 insertions(+), 8 deletions(-)
```

## Per-file SHA256 (working-tree content at code-only HEAD)

```
ff6300d45d2302fba5ee5cba99187d46c213eb2735065d4a45eb058a77e1b0a5  runner.cpp
392aa25f9f5c0d4bff7c0893c1c1314d78efbff6b19a19e9abf683bef529ad0e  test_qualcomm_q8_partial.py
9a896132519ae2d35d4aa5b8c5f874f9615acf3443f35d6ae259449f662ead7f  test_qualcomm_resident_session.py
```

## The protocol change

`runner.cpp`: `#define HELION_RUNNER_PROTOCOL_VERSION 4` → `5`, with a v5
comment block. v5 is the resident FD+descriptor invoke path (`invoke_resident`,
F-A2.2/F-A2.3): a reply carries the DSP-authored residency evidence and the
fd/offset/generation/span the host pairs K1.out against K2.in on — facts a v4
runner never emits. Exact-match handshake, **no downgrade**: the host
(`RUNNER_PROTOCOL_VERSION` 5) rejects any runner not reporting 5.

## Test responsibility split (per work-order)

| file | what it pins |
|------|--------------|
| `test_qualcomm_resident_session.py` (`TestControlProtocolV5`, 6 tests) | protocol-5 READY **handshake** consistency |
| `test_qualcomm_q8_partial.py` (`test_invoke_us_uses_a_monotonic_clock`) | **legacy + resident** handler monotonic-timing coverage |

### Handshake consistency (`TestControlProtocolV5`)

Drives the REAL `ResidentSession.open()` gate board-free (stubbed `_sh`,
`Popen`, `subprocess.run`, `select.select`; a scripted READY line):

- `test_host_constant_is_5` — `RUNNER_PROTOCOL_VERSION == 5`.
- `test_runner_source_defines_the_same_version` — runner.cpp contains
  `#define HELION_RUNNER_PROTOCOL_VERSION 5` and **not** `... 4`.
- `test_offboard_ready_model_reports_5` / `test_host_accepts_5` — the off-board
  READY advertises 5; `open()` reaches `SessionState.OPEN`.
- `test_host_refuses_4` — the exact preflight skew: a v4 READY against a v5 host
  raises `DeviceDispatchError` ("control-protocol") and does not open.
- `test_host_refuses_other_versions` — rejects `{0, 3, 6, "5", None}`.

### Dual-handler timing (`test_invoke_us_uses_a_monotonic_clock`)

`_invoke_timing_intervals()` enumerates **every** `t0_us … invoke_us` window in
runner.cpp and returns one string per window. The test asserts:

- exactly **one** interval wraps the legacy `helion_hexagon_run(`;
- exactly **one** interval wraps the resident `helion_hexagon_run_resident(`;
- the two are **distinct** intervals (not one window matched twice);
- neither interval contains `adb`/`rpcmem_alloc`/`fopen`/`helion_hexagon_open`
  (each measures the FastRPC call only).

No loose "either string present" condition; no rename of the old symbol.
Fixing the resident coverage cannot silently drop the legacy regression.

## The pre-existing red (root cause + repair scope)

`test_qualcomm_q8_partial.py::TestRunnerControlProtocol::test_invoke_us_uses_a_monotonic_clock`
was **RED at parent `856ef4d2`** — verified by `git stash` isolation before any
F-A2.4 edit. Root cause: F-A2.2 introduced the resident handler
(`helion_hexagon_run_resident`) and the resident invoke block's timing interval
therefore no longer contains the legacy `helion_hexagon_run(` the old
single-interval assertion looked for. The test recognized only the legacy call
name. **F-A2.4 changed only the test semantics** (now verifies each handler in
its own interval); no runtime, ABI, kernel, or numeric logic was touched. The
runner.cpp diff is the `#define` + comment only.

## Runner cross-build (SDK/NDK)

Cross-build **ran** (not skipped) via `hexagon_runner.build_runner`:

- toolchain: NDK r27c; SDK 6.5.0.0 (`HEXAGON_SDK_ROOT` stub headers).
- `file`: **ELF 64-bit LSB pie, ARM aarch64**, dynamically linked, not stripped.
- **runner sha256 (this build):** `328f71d5c80c53ec6653e8727f6d4980ca93151b740990b75a0cc1bf8c8e89cf`
- fingerprint carries `resident_c_sha256 = b5490fc6…` and
  `resident_h_sha256 = 76d8f775…` (unchanged from F-A2.3 — resident source is
  untouched).

Note: the new runner sha256 supersedes the F-A2.3 `1d68765b…` — the protocol
`#define` changed the compiled binary. Worker-B rebuilds the v5 runner (F-B2d.2)
and re-pins identity; the DSP skel ELF is unchanged.

## READY example (protocol_version 5)

The off-board READY the host parses and accepts:

```json
{"event": "ready", "session_id": "sess0", "protocol_version": 5, "pid": 4321}
```

→ `open()` accepts, `state == OPEN`. The same gate given
`{"protocol_version": 4, …}` raises `DeviceDispatchError` ("control-protocol")
and kills the runner. No downgrade path exists.

## Verification gates (run on committed code-only HEAD `d9bc4df6`)

- **Original failing node:** `test_invoke_us_uses_a_monotonic_clock` — **1 passed** (was RED at parent).
- **`test_qualcomm_q8_partial.py` full file:** **34 passed**.
- **`test_qualcomm_resident_session.py`:** **18 passed**.
- **Full F-A0~F-A2.4 regression: 152 passed, 0 failed** across
  `test_qualcomm_device_tensor.py`, `test_qualcomm_hexagon_f_a2.py`,
  `test_qualcomm_hexagon_f_a2_1_faultloud.py`,
  `test_qualcomm_hexagon_f_a2_2_resident_entry.py`,
  `test_qualcomm_hexagon_f_a2_3_descriptor_semantics.py`,
  `test_qualcomm_hexagon_torch.py`, `test_qualcomm_resident_session.py`,
  `test_qualcomm_t1_transport.py`.
- **Runner cross-build:** ran; sha256 above.
- **`compileall`** on the two changed `.py` files: **OK**.
- **`git diff --check`:** **clean**.
- **`./lint.sh` (ruff/pyrefly):** NOT executed — no ruff/pyrefly module in the
  local `main` env and dependency installation is prohibited. Known gap;
  `compileall` + `git diff --check` stand in locally. Lint enforced at push/CI.

## Hand-off to Worker-B (F-B2d.2 trigger)

This document + the code-only commit `d9bc4df6…` are the sole trigger. B
verifies the two commit objects, confirms the code commit contains all three
files (runner protocol version + resident-session handshake test + q8 dual-
handler timing test), independently rebuilds the **v5** runner, re-pins
identity, and verifies board READY reports 5 before resuming the real-board
trial. The DSP skel ELF is unchanged; only the runner is rebuilt. A stays off
the board and does not push; the working tree is clean after the HANDOFF commit.
