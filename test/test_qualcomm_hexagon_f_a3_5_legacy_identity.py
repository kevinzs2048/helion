"""F-A3.5 Gate 2 fix: the legacy mode-512 runtime identity must not drift when
the RESIDENT region of ``helion_hexagon_abi.h`` is edited.

B's Gate 2 finding (``legacy_mode512_runtime_identity_drift``) proved that
``device_jit._q8_fused_build_key`` / ``_q8_partial_build_key`` fold the ENTIRE
``helion_hexagon_abi.h`` into ``deps_sha256`` -> ``cache_id`` (== ``build_id``,
the ``_builds`` cache key AND the ``pool.acquire`` session-pool key for
``MODE_Q8_FUSED_PROJECTION_SLOW == 512``). F-A3.4's additive resident-evidence
``#define``s therefore drifted the mode-512 fused/partial build-cache + pool
identity even though the legacy kernel references none of those defines.

B's endorsed fix (verbatim): "Scope the fused/partial build-id deps_sha to only
the headers/regions the legacy mode-512 TU actually depends on ... the fix is
dependency-hashing scope, not kernel/ABI/native change." And the acceptance bar
B stated is IMMUNITY, not a restored historical value:
``no_consumer_persists_recomputed_cid: true`` + hazard = "every future
resident-side abi.h edit will silently re-drift the legacy mode-512 runtime
cache/pool identity".

This suite pins that bar, board-free, WITHOUT depending on any frozen cid
literal (the historical value already drifted and B does not ask to restore it):

* mutating ONLY the resident region of abi.h (everything at/after the
  ``resident FD+offset entrypoint (F-A2.2)`` marker) leaves the legacy
  fused/partial ``deps_sha256`` / ``cache_id`` / derived pool key BYTE-IDENTICAL;
* mutating the BASE region (version / in-out counts / HEX_ERR_* codes -- what
  the legacy TU actually compiles against) DOES change them, proving the scope
  still covers the legacy TU's real dependency rather than hashing a constant;
* the resident skel fingerprint (hexagon_cross.build_fingerprint) DOES change
  under a resident-region edit, so resident-Q8 keeps an INDEPENDENT identity
  that still includes the new ABI/evidence content;
* the frozen canonical ``15483e9e`` build id and the mode 1/2/513/514 bindings
  do not move.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from helion._compiler.qualcomm import q8_fused_projection_device as qfd
from helion._compiler.qualcomm import q8_fused_projection_emit as qfe
from helion._compiler.qualcomm import q8_partial_device as qpd
from helion._compiler.qualcomm import q8_partial_emit as qpe
from helion._compiler.qualcomm import phase_e_projection as pep
from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device import hexagon_cross as hx
from helion._compiler.qualcomm.device_jit import HelionDeviceJitRunner

# reuse Phase D canonical shape so the spec is a real accepted case
from test.test_qualcomm_phase_d_projection import CFC_K, CFC_N

_ABI_H = "helion_hexagon_abi.h"
_RESIDENT_MARKER = "/* resident FD+offset entrypoint (F-A2.2) */"


def _real_device_dir() -> Path:
    return hx.device_dir()


def _clone_device_dir(dst: Path) -> None:
    """Copy every device source into a scratch dir so we can mutate abi.h in
    isolation without touching the checked-in tree."""
    src = _real_device_dir()
    for p in src.iterdir():
        if p.is_file():
            shutil.copy2(p, dst / p.name)


def _mutate_abi(dev: Path, *, region: str) -> None:
    """Rewrite abi.h in ``dev`` to append a harmless comment inside either the
    RESIDENT region or the BASE region -- simulating a future edit to that side."""
    abi_path = dev / _ABI_H
    text = abi_path.read_text()
    idx = text.index(_RESIDENT_MARKER)
    injected = "/* F-A3.5 gate2 regression: simulated future edit */\n"
    if region == "resident":
        # insert just after the resident marker line
        line_end = text.index("\n", idx) + 1
        text = text[:line_end] + injected + text[line_end:]
    elif region == "base":
        # insert into the base region (before the resident marker)
        text = text[:idx] + injected + text[idx:]
    else:  # pragma: no cover - guard
        raise ValueError(region)
    abi_path.write_text(text)


class _KeyProbe:
    """Drives the REAL build-key methods against a chosen device dir by
    temporarily pointing ``hexagon_cross.device_dir`` at it."""

    def __init__(self, runner: HelionDeviceJitRunner):
        self.runner = runner
        self.tc = hx.CrossToolchain.from_env()

    def _with_dev(self, dev: Path, fn):
        orig = hx.device_dir
        hx.device_dir = lambda: dev
        try:
            return fn()
        finally:
            hx.device_dir = orig

    def fused_key(self, dev: Path):
        compute = qfe.emit_q8_fused_projection_slow_c(
            "_hexkl_q8_fused_projection_slow")
        spec = qfd.q8_fused_projection_spec(
            "_hexkl_q8_fused_projection_slow", 1, CFC_N, CFC_K, "slow")
        kernel_src = qfd.kernel_cpp(compute)
        adapter_src = qfd.adapter_cpp(spec)
        return self._with_dev(
            dev, lambda: self.runner._q8_fused_build_key(
                kernel_src, adapter_src, spec, self.tc))

    def partial_key(self, dev: Path):
        compute = qpe.partial_slow_compute_c("_hexkl_q8_partial_slow")
        spec = qpd.q8_partial_spec(
            "_hexkl_q8_partial_slow", 1, CFC_N, CFC_K, "slow")
        kernel_src = qpd.kernel_cpp(compute)
        adapter_src = qpd.adapter_cpp(spec)
        return self._with_dev(
            dev, lambda: self.runner._q8_partial_build_key(
                kernel_src, adapter_src, spec, self.tc))

    def resident_fingerprint(self, dev: Path):
        # the resident skel folds the WHOLE abi.h + resident sources
        return self._with_dev(
            dev, lambda: hx.build_fingerprint("", "", self.tc,
                                              resident_only=True))


def _pool_key_of(build_id: str) -> str:
    from helion._compiler.qualcomm import session_pool as sp
    # every non-build_id field is static config; build_id is the only variable
    return sp.pool_key("dev0", "/data/local/tmp/x", abi.ABI_VERSION,
                       build_id, "slow", "v73")


class TestLegacyIdentityImmuneToResidentEdit(unittest.TestCase):
    """Editing the resident region of abi.h must NOT move the mode-512 fused /
    partial runtime identity (deps_sha / cid / pool key)."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="helion_f_a3_5_g2_")
        self.root = Path(self._td.name)
        self.runner = HelionDeviceJitRunner(workdir=self.root / "jit",
                                            session_capacity=1)
        self.probe = _KeyProbe(self.runner)
        # baseline = the real, checked-in device dir
        self.base_dev = _real_device_dir()
        # a clone whose RESIDENT region is edited
        self.res_dev = self.root / "res_dev"
        self.res_dev.mkdir()
        _clone_device_dir(self.res_dev)
        _mutate_abi(self.res_dev, region="resident")
        # a clone whose BASE region is edited
        self.base_edit_dev = self.root / "base_dev"
        self.base_edit_dev.mkdir()
        _clone_device_dir(self.base_edit_dev)
        _mutate_abi(self.base_edit_dev, region="base")

    def tearDown(self):
        self.runner.close()
        self._td.cleanup()

    def test_fused_cid_stable_across_resident_edit(self):
        base = self.probe.fused_key(self.base_dev)
        res = self.probe.fused_key(self.res_dev)
        self.assertEqual(base.deps_sha256, res.deps_sha256,
                         "fused deps_sha256 drifted on a resident-only abi.h edit")
        self.assertEqual(base.cache_id, res.cache_id,
                         "fused cid (build_id / pool key) drifted on a "
                         "resident-only abi.h edit")
        self.assertEqual(_pool_key_of(base.cache_id),
                         _pool_key_of(res.cache_id))

    def test_partial_cid_stable_across_resident_edit(self):
        base = self.probe.partial_key(self.base_dev)
        res = self.probe.partial_key(self.res_dev)
        self.assertEqual(base.deps_sha256, res.deps_sha256,
                         "partial deps_sha256 drifted on a resident-only edit")
        self.assertEqual(base.cache_id, res.cache_id,
                         "partial cid drifted on a resident-only abi.h edit")

    def test_base_region_edit_still_moves_the_legacy_identity(self):
        # the scope must still COVER the legacy TU's real dependency: a base-ABI
        # edit (version / error codes) MUST change the identity, else we'd be
        # hashing a constant and would miss a real ABI break.
        base = self.probe.fused_key(self.base_dev)
        edited = self.probe.fused_key(self.base_edit_dev)
        self.assertNotEqual(base.deps_sha256, edited.deps_sha256,
                            "a base-ABI edit must still move the legacy identity")
        self.assertNotEqual(base.cache_id, edited.cache_id)

    def test_resident_identity_still_includes_new_abi_content(self):
        # the resident skel fingerprint folds the WHOLE abi.h, so a resident
        # edit MUST change the resident build identity -- resident-Q8 keeps an
        # independent identity that still includes the new evidence content.
        base_fp = self.probe.resident_fingerprint(self.base_dev)
        res_fp = self.probe.resident_fingerprint(self.res_dev)
        self.assertNotEqual(base_fp.get("abi_header_sha256"),
                            res_fp.get("abi_header_sha256"),
                            "resident fingerprint must fold the whole abi.h")


class TestFrozenAnchorsUnmoved(unittest.TestCase):
    """The fix touches dependency-hash scope only: canonical id and mode
    bindings do not move."""

    def test_canonical_fused_build_id_is_frozen_literal(self):
        self.assertEqual(pep.FUSED_BUILD_ID,
                         "15483e9e6ba495ded1125eb5f95721fb")
        self.assertEqual(pep.FUSED_MODE, 512)

    def test_mode_bindings_are_frozen(self):
        self.assertEqual(abi.RESIDENT_ENTRY_ABI_VERSION, 3)
        self.assertEqual(abi.ABI_VERSION, 2)
        self.assertEqual(abi.RESIDENT_KERNEL_MODES["f_a3_q8_projection_m1"], 513)
        self.assertEqual(abi.RESIDENT_KERNEL_MODES["f_a3_bias_add_f32"], 514)
        self.assertEqual(abi.RESIDENT_KERNEL_MODES["f_a1_k1_add_scalar"], 1)
        self.assertEqual(abi.RESIDENT_KERNEL_MODES["f_a1_k2_mul_scalar"], 2)


if __name__ == "__main__":
    unittest.main()
