# Qualcomm GPT-2 E2E-M1.3 current-status backup

Snapshot date: 2026-08-22 (Asia/Shanghai)

This document is a recovery-oriented snapshot of the completed I159-I168
work. The Git commit containing this file is the authoritative source commit;
use `git log --follow -- <this-file>` to recover that commit identity.

## Repository and Git state

- Repository: `/home/kevin/helion-torch-e2e-m1`
- Intended branch: `phase-f-device-tensor`
- Base commit before the scoped I159-I168 commit:
  `f7c2027801dbcb3d7e74ca6df32de58fc8cabe50`
- The implementation was prepared in a detached worktree at the same base.
  The branch worktree is `/home/kevin/helion-torch`.
- The shared repository contains unrelated tracked modifications and untracked
  files. They are not part of this delivery and must not be cleaned, reset, or
  included by broad staging commands.

The scoped delivery consists of this status backup, the main handoff, the
I168 verifier script, and the I159-I168 source/test files. All were untracked
before the requested scoped commit.

## Commit and recovery checkpoint

- Initial scoped commit:
  `0365a7ae756d55f6715dab9380b15029655389a5`
- Commit subject:
  `[qualcomm] E2E-M1.3: archive physical pass and offboard verifier`
- The target branch `phase-f-device-tensor` was fast-forwarded to that commit
  without overwriting its pre-existing unrelated working-tree changes.
- A clean-target smoke test then correctly exposed that the initial commit was
  not standalone: I159-I168 import historical I150-I158 contracts whose source
  dependency closure had remained untracked in the shared development tree.
- Corrective dependency-closure commit:
  `07065e40aba99f867877b1d7b667d7233b683f60`
- Recoverable backup branch:
  `qualcomm-e2e-m1-3-backup-20260822`
- The corrective tree passed the I168 CLI and all 231 I159-I168 tests from an
  isolated archive generated only from its Git index.
- The target branch could not be fast-forwarded to the corrective commit:
  `/home/kevin/helion-torch` contains a different uncommitted
  `helion/_compiler/qualcomm/device_runner.py`. Git refused the update before
  changing any file. That work must be reviewed and merged; it must not be
  overwritten, stashed, or discarded implicitly.

Recovery rule: use `qualcomm-e2e-m1-3-backup-20260822` as the standalone
checkpoint. Do not treat the target branch at `0365a7ae` as a complete clean
checkout, and do not reset either worktree. After the `device_runner.py`
variants are reconciled, the target branch can incorporate the corrective
commit normally.

## Technical result

- Physical state: `PHYSICAL_PASS`
- Qualification authorization: `false`
- Release blocked: `true`
- Physical device used by the completed run: `192.168.31.249:5555`
- Board identity: `RhinoPi-X1`, `kalama`, `aarch64`
- Lease: acquired once at ledger line 271 and released at line 272
- No live ADB server, GPT-2 CLI, Hexagon runner, lease, or test process remains

The accepted physical run generated and exact-byte validated three cases:

| Case | Prompt | Output | Output SHA-256 |
| --- | --- | --- | --- |
| ASCII | `Hello` | `, I'm sorry` | `e5840c3f1b107a51516657cfe2bcf9bf16119b28d05ac8a593bfea94a80d6066` |
| CJK | `你好` | `谭(` | `87c1b5c32c4d01c5d575a044eeff963ef91e494426dbb35d4e890781bbdec4e1` |
| Emoji | `🙂` | `間: I` | `6a6e34b98f3a3b6055fa5731aa58d8067c2c38bd8b035cb3d2c2ec0c683d6c55` |

No later I163-I168 development contacted the board or executed the physical
GPT-2 command. Those revisions are host-only validation, replay, persistence,
and read-only verification layers.

## Accepted regression baseline

The selected I159-I168 regression completed on 2026-08-17:

```text
231 passed in 230.68s (0:03:50)
```

The corrective Git-index tree was independently archived into a temporary
clean directory and rerun on 2026-08-22:

```text
231 passed in 225.30s (0:03:45)
```

The same isolated tree also passed the I168 CLI with rc 0 and the focused
I163-I168 suite with `191 passed in 22.55s`.

Component counts:

- I159: 14/14
- I160: 3/3
- I161: 5/5
- I162: 18/18
- I163: 35/35
- I164: 25/25
- I165: 23/23
- I166: 18/18
- I167: 74/74
- I168: 16/16

The production/test files passed `py_compile`, the local 88-column scan, and
the relevant credential scan. The only credential-pattern hit was a synthetic
attacker string in a failure-sanitization unit test, not a credential.

## Evidence and immutable hashes

Fresh exact-46 environment:

- Path: `/home/kevin/.helion/i159-fresh-venv-1`
- 46 wheels, 17 console scripts
- 22,775 installed files, 1,051,696,200 bytes
- Install plan SHA-256:
  `277af6ad2c79a7f993d40803e032da45912b5707875c855786d8a81492f76143`

Physical and completion evidence:

- I159 host receipt raw SHA-256:
  `843eb66d60e84957a0970b11e75dbb898dac83687f1a717a535cb26dcef5007d`
- I160 physical receipt raw SHA-256:
  `c0a95ba831a9d3a1ce6506a3fe1edbd615d5672a287ee85e4618cd06da7e1c97`
- I160 physical receipt self SHA-256:
  `694c790201064a098f9bbf03dc66bb155c69c1d5f6ebcf42c03af610a0b0049a`
- I161 completion seal raw SHA-256:
  `083d8c0f61f52dbb1db9664fa7fdf524f1dab59eaeeedad66e3ded1d37b0e8c9`
- I161 completion seal self SHA-256:
  `c509871dc10a786cb569bc84dd971ef699ec741f8253c2bab135e24606447afd`
- Physical output inventory SHA-256:
  `509d976c7d40eef10e2573df01383d296026f2fd253e3fd58710cb7a5ffa7cb2`

Persisted off-board replay evidence:

- Directory: `/home/kevin/.helion/i167-offboard-replay-bundle-1`
- Directory mode/owner: `0700`, uid/gid 1000
- Bundle and receipt mode/link count: `0600`, nlink 1
- I167 plan SHA-256:
  `120523d6fd8473f8fc0b13a60746e9c1b58625dd8639f2d821f9f6bc74ae6b76`
- I166 bundle self SHA-256:
  `e2d3f7a9e3cd2a086bdcbe25d309f663ebc722fa20a602383abded76f23addb7`
- Persisted bundle raw SHA-256:
  `ac1acb1492501b341e22312659edb85fa9d9059512c1b09c6164a77092c5f17a`
- Persistence receipt raw SHA-256:
  `7ad2fca4c70a44aa5551cc910931f88b9b01ac123f42bc1201f8ee3e4eaeaf6a`
- Persistence receipt self SHA-256:
  `83615aeeba75c476ad516cfa807c7efcfa1591c680e6c0b142de234f2a352adf`

I168 read-only verifier:

- Summary SHA-256:
  `9b46fe7d2bb5b953a8a275e645b58d85edfd87a2a6bff9eea0159a3b3f60a8c1`
- Successful output is one canonical JSON line with empty stderr and rc 0.
- It fixes `board_contacted=false`,
  `physical_subprocess_executed=false`,
  `qualification_authorized=false`, and `release_blocked=true`.

## Recovery and verification commands

Fast current-state verification:

```bash
cd /home/kevin/helion-torch-e2e-m1
PYTHONDONTWRITEBYTECODE=1 \
  /home/kevin/miniconda3/envs/main/bin/python -I -B \
  scripts/verify_qualcomm_e2e_m1_3.py
```

Focused I163-I168 regression:

```bash
cd /home/kevin/helion-torch-e2e-m1
PYTHONDONTWRITEBYTECODE=1 \
  /home/kevin/miniconda3/envs/main/bin/python -m pytest -q \
  test/test_qualcomm_hexagon_e2e_m11_i163_generation_orchestration.py \
  test/test_qualcomm_hexagon_e2e_m11_i164_bounded_subprocess_runner.py \
  test/test_qualcomm_hexagon_e2e_m11_i165_launch_authority.py \
  test/test_qualcomm_hexagon_e2e_m11_i166_offboard_replay_bundle.py \
  test/test_qualcomm_hexagon_e2e_m11_i167_offboard_bundle_persistence.py \
  test/test_qualcomm_hexagon_e2e_m11_i168_offboard_verifier_cli.py
```

The last focused result was 191/191. Full I159-I168 verification is documented
in `docs/qualcomm_e2e_m1_3_handoff.md`.

## Safety and retention boundary

- Do not delete or rewrite the I159, I160, I161, or I167 evidence directories.
- Do not rerun the physical board command unless its command, model, device,
  runtime, or environment changes and a new explicit GO is issued.
- Do not claim release qualification: the evidence intentionally retains the
  release block.
- Do not use `git add .`, `git clean`, reset, or broad checkout operations in
  this shared dirty repository.
- A commit must contain only the explicitly scoped delivery paths.

The detailed implementation narrative and per-file source hashes are in
`docs/qualcomm_e2e_m1_3_handoff.md`.
