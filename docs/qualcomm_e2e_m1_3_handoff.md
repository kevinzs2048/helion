# Qualcomm GPT-2 E2E-M1.3 handoff

Date: 2026-08-17 (Asia/Shanghai)

## Outcome

The fresh exact-46 host environment and the connected physical GPT-2 path
completed successfully on the single preflighted device
`192.168.31.249:5555`.

- Board identity: `RhinoPi-X1`, `kalama`, `aarch64`.
- Fresh install: 46 wheels, 17 console scripts, 22,775 installed files,
  1,051,696,200 installed bytes.
- Install plan SHA-256:
  `277af6ad2c79a7f993d40803e032da45912b5707875c855786d8a81492f76143`.
- The single lease was acquired at ledger line 271 and released at line 272.
- The live lock is absent and no ADB server, GPT-2 CLI, or Hexagon runner is
  retained.

The three frozen UTF-8 cases passed exact-byte validation:

| Case | Prompt | Output | Output SHA-256 |
| --- | --- | --- | --- |
| ASCII | `Hello` | `, I'm sorry` | `e5840c3f1b107a51516657cfe2bcf9bf16119b28d05ac8a593bfea94a80d6066` |
| CJK | `你好` | `谭(` | `87c1b5c32c4d01c5d575a044eeff963ef91e494426dbb35d4e890781bbdec4e1` |
| Emoji | `🙂` | `間: I` | `6a6e34b98f3a3b6055fa5731aa58d8067c2c38bd8b035cb3d2c2ec0c683d6c55` |

## Authoritative evidence

- Fresh host receipt:
  `/home/kevin/.helion/i159-host-evidence-1/host_receipt.json`
  - raw SHA-256:
    `843eb66d60e84957a0970b11e75dbb898dac83687f1a717a535cb26dcef5007d`
- Physical success receipt:
  `/home/kevin/.helion/i159-physical-evidence-1/`
  `i160_i159_physical_success_receipt.json`
  - raw SHA-256:
    `c0a95ba831a9d3a1ce6506a3fe1edbd615d5672a287ee85e4618cd06da7e1c97`
  - self SHA-256:
    `694c790201064a098f9bbf03dc66bb155c69c1d5f6ebcf42c03af610a0b0049a`
- Completion seal:
  `/home/kevin/.helion/i161-offboard-completion-seal-1/`
  `i161_e2e_m1_3_completion_seal.json`
  - raw SHA-256:
    `083d8c0f61f52dbb1db9664fa7fdf524f1dab59eaeeedad66e3ded1d37b0e8c9`
  - self SHA-256:
    `c509871dc10a786cb569bc84dd971ef699ec741f8253c2bab135e24606447afd`
  - physical output inventory SHA-256:
    `509d976c7d40eef10e2573df01383d296026f2fd253e3fd58710cb7a5ffa7cb2`
- Active NDK AArch64 compiler SHA-256:
  `cf2d40be93fb6051d3a66f5d6bdd24ccbe6595913040460f3607a241d562af76`.
- Persisted off-board replay bundle:
  `/home/kevin/.helion/i167-offboard-replay-bundle-1/`
  - persistence plan SHA-256:
    `120523d6fd8473f8fc0b13a60746e9c1b58625dd8639f2d821f9f6bc74ae6b76`
  - bundle self SHA-256:
    `e2d3f7a9e3cd2a086bdcbe25d309f663ebc722fa20a602383abded76f23addb7`
  - bundle raw SHA-256:
    `ac1acb1492501b341e22312659edb85fa9d9059512c1b09c6164a77092c5f17a`
  - persistence receipt raw SHA-256:
    `7ad2fca4c70a44aa5551cc910931f88b9b01ac123f42bc1201f8ee3e4eaeaf6a`
  - persistence receipt self SHA-256:
    `83615aeeba75c476ad516cfa807c7efcfa1591c680e6c0b142de234f2a352adf`

All evidence directories are mode `0700`; receipt and command log files are
mode `0600`, owned by uid 1000, with link count one.

## Source handoff

| File | SHA-256 |
| --- | --- |
| `test/qualcomm_e2e_m11_i159_fresh_exact46_connected_physical_board_once.py` | `99bdcc4758e3789ca3ec27069fccd90cf6e957c3d9ea904d7d36ed8128fcf782` |
| `test/test_qualcomm_hexagon_e2e_m11_i159_fresh_exact46_connected_physical_board_once.py` | `ac30118193b9e0bcb3621c9d84de1375cec8d331f8fb481a50b78416dc72fcba` |
| `test/qualcomm_e2e_m11_i160_i159_physical_success_audit.py` | `d27fd2f09ec5165fd46b68fa992654fafb819c9827bf7219bddbcaa526ecd26f` |
| `test/test_qualcomm_hexagon_e2e_m11_i160_i159_physical_success_audit.py` | `7de206cc226573a7d1975ac02b20e8a3364e7ca3565debfd29417c79592aef4e` |
| `test/qualcomm_e2e_m11_i161_e2e_m1_3_completion_seal.py` | `55766713b2f1df2a9981faf3bf4d4f9e788e1941dcd6381c09873088f257e7fb` |
| `test/test_qualcomm_hexagon_e2e_m11_i161_e2e_m1_3_completion_seal.py` | `6bfdb3eace7dbf96de9976683a61564d666f7e6432acb9e0c3b46dcdcccaaa05` |
| `test/qualcomm_e2e_m11_i162_physical_case_validator.py` | `060c01c20a99add125e1ca2ae29e5446d345db4ffa992cd303ac64a302687bd7` |
| `test/test_qualcomm_hexagon_e2e_m11_i162_physical_case_validator.py` | `9b87084f99a7b3e119ad90d41979d5dc6fd232d13dcc9d60f89ef7d269e7c015` |
| `test/qualcomm_e2e_m11_i163_generation_orchestration.py` | `63fd6369d4941243a4ffaf1381d2196d898d9519283ffa62c83a30c11e1448ea` |
| `test/test_qualcomm_hexagon_e2e_m11_i163_generation_orchestration.py` | `5333674c65c03ae71d797ebe83099beeaffbe10a5c8b89736861840ca7ce6497` |
| `test/qualcomm_e2e_m11_i164_bounded_subprocess_runner.py` | `529a2f0dcf7b2adf51b5f9852f16c550d4a811879b08d40ee1963f2208802367` |
| `test/test_qualcomm_hexagon_e2e_m11_i164_bounded_subprocess_runner.py` | `e66047418c0f8dabf05de15d05042d04d91d7d4f93eff352f0231430ac7998be` |
| `test/qualcomm_e2e_m11_i165_launch_authority.py` | `0f3cd521811a928e405fb1e496809f32f50d2129639384be7522137992b1fd12` |
| `test/test_qualcomm_hexagon_e2e_m11_i165_launch_authority.py` | `d07f4143132acef20bbdc81dced6e6ebceff5f63b208f0ca8a932399538f4b70` |
| `test/qualcomm_e2e_m11_i166_offboard_replay_bundle.py` | `003b3a249579051f3d69c63a7c0f01fd2f5c0e36e9869041b37334b8c1b68efe` |
| `test/test_qualcomm_hexagon_e2e_m11_i166_offboard_replay_bundle.py` | `24ecfcac939068501e9497cdd2135277dc8e7ee842e13609a3de368e2238b27f` |
| `test/qualcomm_e2e_m11_i167_offboard_bundle_persistence.py` | `6681fbeac3d998da6687d2aa32bb5a73ee17fb66f0d0ef852cabdc56aad34ef9` |
| `test/test_qualcomm_hexagon_e2e_m11_i167_offboard_bundle_persistence.py` | `4c6ead840d198898009a0edb55e2d11d1de7c0ceed6b4299d1ede0c80fb74e73` |
| `scripts/verify_qualcomm_e2e_m1_3.py` | `a12158b76be2d3dbe6676ea1e386ebe0950fc42c06f203f02dd81b9794aaedeb` |
| `test/test_qualcomm_hexagon_e2e_m11_i168_offboard_verifier_cli.py` | `d2d95cbddcd2015007ec89f57890f5c1116dd7ead2c49ed6865cec6a159d0b8c` |

I162 is the reusable successor validator. It accepts empty or nonempty stderr
when the exact bytes are bound and no fatal marker is present. It rejects
tracebacks, `qualcomm-gpt2:` application errors, line-leading Python exception
records, oversized stderr, child failure, output drift, cleanup drift, and
receipt hash/hex/type tampering.

I163 composes the three-case plan, sealed expected-root set, explicit runner,
pre/post resource probes, I162 case evidence, failure evidence, state trace,
and strict canonical receipt bytes. Its current tests replay the authoritative
I159 stdout/stderr files through an injected runner; the module itself does
not start a subprocess or contact the board. Plan-shape errors, preflight
drift, each child failure position, independent cleanup-probe failures, final
resource drift, boolean-as-integer substitutions, noncanonical JSON, and
semantically modified/resealed receipts fail closed.

I164 supplies a bounded subprocess runner for future host-boundary generation.
It launches only test-scoped local Python children in the accepted suite. It
uses a new process group, bounded stdout/stderr drains, a hard deadline, exact
pipe/fd ownership, and fail-closed descendant cleanup. It does not invoke the
GPT-2 console, ADB, or the board.

I165 binds a launch-authority manifest to the current I163/I164 sources, I160
and I161 receipts, fresh-venv console, empty working directory, and all seven
GPT-2 snapshot assets. Verification is fd-relative and no-follow, streams the
large model without loading it whole, and closes all owned descriptors. It is
read-only and does not execute generation.

I166 performs an `OFFBOARD_REPLAY` only. It verifies I165 authority, I161
completion state, and the I165 source identities before and after replaying the
three authoritative I159 log pairs through I163. Its canonical success bundle
states `physical_subprocess_executed=false`, `board_contacted=false`,
`acceptance_authorized=false`, and `release_blocked=true`. Failures after
replay starts carry a self-sealed canonical failure receipt proving that all
three post-replay probes were attempted, recording which verified, and fixing
`no_retry=true`; injected attacker error text is not exposed.

I167 persists the I166 canonical bundle once under an absence-first plan. The
real output directory is mode 0700 and contains only the 0600/nlink-one bundle
and persistence receipt. The transaction fd-verifies both I166 source files
before, during, and after persistence; performs bounded no-follow readback;
fsyncs file and directory mutations; and preserves replacements rather than
guessing ownership. Its failure gates distinguish complete rollback, uncertain
mkdir-after-effect ownership, and explicitly unreleased descriptors. The
persisted receipt keeps physical execution and board contact false and retains
the release block.

I168 is the single-entry read-only verifier. It reconstructs and validates the
I166 bundle, performs I167 fd-safe readback, and emits one canonical JSON line.
It accepts no arguments, emits generic stderr on failure, and does not reopen
the persisted receipt by absolute pathname after readback. The isolated CLI
acceptance process runs from outside the repository with `-I -B`; its current
summary SHA-256 is
`9b46fe7d2bb5b953a8a275e645b58d85edfd87a2a6bff9eea0159a3b3f60a8c1`.

## Verification commands

Use the existing main environment and suppress bytecode generation:

```bash
PYTHONDONTWRITEBYTECODE=1 \
  /home/kevin/miniconda3/envs/main/bin/python -m pytest -q \
  test/test_qualcomm_hexagon_e2e_m11_i159_fresh_exact46_connected_physical_board_once.py

PYTHONDONTWRITEBYTECODE=1 \
  /home/kevin/miniconda3/envs/main/bin/python -m pytest -q \
  test/test_qualcomm_hexagon_e2e_m11_i160_i159_physical_success_audit.py

PYTHONDONTWRITEBYTECODE=1 \
  /home/kevin/miniconda3/envs/main/bin/python -m pytest -q \
  test/test_qualcomm_hexagon_e2e_m11_i161_e2e_m1_3_completion_seal.py

PYTHONDONTWRITEBYTECODE=1 \
  /home/kevin/miniconda3/envs/main/bin/python -m pytest -q \
  test/test_qualcomm_hexagon_e2e_m11_i162_physical_case_validator.py

PYTHONDONTWRITEBYTECODE=1 \
  /home/kevin/miniconda3/envs/main/bin/python -m pytest -q \
  test/test_qualcomm_hexagon_e2e_m11_i163_generation_orchestration.py

PYTHONDONTWRITEBYTECODE=1 \
  /home/kevin/miniconda3/envs/main/bin/python -m pytest -q \
  test/test_qualcomm_hexagon_e2e_m11_i164_bounded_subprocess_runner.py \
  test/test_qualcomm_hexagon_e2e_m11_i165_launch_authority.py \
  test/test_qualcomm_hexagon_e2e_m11_i166_offboard_replay_bundle.py \
  test/test_qualcomm_hexagon_e2e_m11_i167_offboard_bundle_persistence.py

PYTHONDONTWRITEBYTECODE=1 \
  /home/kevin/miniconda3/envs/main/bin/python -I -B \
  scripts/verify_qualcomm_e2e_m1_3.py
```

Last accepted results were I159 14/14, I160 3/3, I161 5/5, I162 18/18,
I163 35/35, I164 25/25, I165 23/23, I166 18/18, I167 74/74, and I168 16/16.
The selected I159-I168 regression was 231/231 in 230.68 seconds. The completion
seal, persisted off-board replay bundle, and isolated verifier CLI were all
validated successfully.

## Known boundary and repository state

- I159 inherited a receipt-only bug that required stderr to be empty. The
  three physical children had nonempty, nonfatal compiler logs, so execution
  passed but the I159 parent receipt was not written. I160 audited the consumed
  attempt from raw evidence, and I161/I162 contain the corrected rule.
- This is a technical physical pass. The authoritative seal deliberately keeps
  `qualification_authorized=false` and `release_blocked=true`.
- The I159-I168 source and test files, plus this handoff, are currently
  untracked. The shared worktree also contains many unrelated modifications and
  untracked files. Any commit must select only the intended handoff paths.
- No additional physical run is required unless the model, command, runtime,
  board identity, or frozen environment changes.

## Retention and optional cleanup

Keep these authoritative paths until the work is committed and archived:

- `/home/kevin/.helion/i159-fresh-venv-1` (about 1.2 GiB)
- `/home/kevin/.helion/i159-host-evidence-1`
- `/home/kevin/.helion/i159-physical-evidence-1`
- `/home/kevin/.helion/i161-offboard-completion-seal-1`
- `/home/kevin/.helion/i167-offboard-replay-bundle-1`

Optional cleanup requires explicit destructive-action approval:

- `/home/kevin/.helion/i155-b2-attempt-1` (about 1.2 GiB; no longer
  authoritative after its directory metadata drift)
- `/home/kevin/.helion/i160-draft-receipt-pre-validator-fix.json` (8 KiB)
- `/home/kevin/.helion/i157-ndk-r27c-incomplete-backup-20260816` (2.7 MiB)
