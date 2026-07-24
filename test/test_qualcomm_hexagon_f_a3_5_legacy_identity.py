"""F-A3.5 Gate 2 fix (route (b), compatibility identity projection): the legacy
mode-512 fused / mode-256 partial runtime identity must equal its pre-F-A3
``cf57b575`` value EXACTLY, and stay immune to resident-side ``abi.h`` edits.

Background
----------
B's Gate 2 finding (``legacy_mode512_runtime_identity_drift``) proved that
``device_jit._q8_fused_build_key`` / ``_q8_partial_build_key`` fold the ENTIRE
``helion_hexagon_abi.h`` into ``deps_sha256`` -> ``cache_id`` (== ``build_id``,
the ``_builds`` cache key AND the ``pool.acquire`` session-pool key for
``MODE_Q8_FUSED_PROJECTION_SLOW == 512`` / ``MODE_Q8_PARTIAL_DEVICE``). F-A3's
additive resident-evidence ``#define``s therefore drifted the legacy build-cache
+ pool identity even though the legacy kernel references none of those defines.

The Tech Lead chose route (b): PRESERVE the full pre-F-A3 legacy runtime
identity WITHOUT rebaselining, via a *compatibility identity projection*. The
legacy dependency digest for ``abi.h`` is computed over

    current_base_region + FROZEN_CF57_RESIDENT_SUFFIX

The base region is byte-identical at ``cf57b575`` and today, so the projection
reconstructs the pre-F-A3 header byte-for-byte, restoring the full legacy
``deps_sha`` AND the final ``cid`` to their exact pre-F-A3 values.

This suite pins the acceptance bar (verbatim from the work order):

* fused/partial FULL ``deps_sha256``, ``cid``/``build_id``, ``_builds`` key and
  session-pool key equal the ``cf57b575`` values EXACTLY;
* editing the BASE region of abi.h DOES move the legacy identity (real ABI break
  still caught -- not a frozen constant);
* editing the current RESIDENT region does NOT move the legacy identity;
* the resident skel fingerprint (hexagon_cross.build_fingerprint) still folds
  the WHOLE current abi.h, so resident-Q8 keeps an independent identity that
  includes the new ABI/evidence content and changes with it;
* the frozen compatibility material is intact (length/sha256/marker), and the
  structural guards (marker exactly once, suffix resident-only) hold;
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
from helion._compiler.qualcomm import legacy_identity as li
from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device import hexagon_cross as hx
from helion._compiler.qualcomm.device_jit import HelionDeviceJitRunner

# reuse Phase D canonical shape so the spec is a real accepted case
from test.test_qualcomm_phase_d_projection import CFC_K, CFC_N

_ABI_H = "helion_hexagon_abi.h"
_RESIDENT_MARKER = "/* resident FD+offset entrypoint (F-A2.2) */"

# The pre-F-A3 ``cf57b575`` legacy runtime identity that route (b) preserves.
# Computed under the canonical spec (M=1, N=CFC_N, K=CFC_K, "slow"), symbols,
# and v73 toolchain at detached commit cf57b575 -- the values the compatibility
# projection MUST reconstruct exactly.
CF57_FUSED_DEPS = (
    "64c5f4a8e2f9bafc19c24f8d57ada8a16cbdf739ed5953a06660030af7679e44")
CF57_FUSED_CID = "33897e46a1dc2ef1ab0823ed46f6c3ed"
CF57_PARTIAL_DEPS = (
    "5b080e76b4caa7271500e12f072d538552846633b74ddf08ba6a6045c9b614c8")
CF57_PARTIAL_CID = "df07e63cbe2e3223eaec05e84fc3f385"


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


class TestLegacyIdentityEqualsPreFA3Baseline(unittest.TestCase):
    """Route (b): the full legacy runtime identity (deps_sha, cid == build_id ==
    ``_builds`` key, session-pool key) must EQUAL the pre-F-A3 ``cf57b575``
    value -- reconstructed by the compatibility projection, not rebaselined."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="helion_f_a3_5_g2eq_")
        self.root = Path(self._td.name)
        self.runner = HelionDeviceJitRunner(workdir=self.root / "jit",
                                            session_capacity=1)
        self.probe = _KeyProbe(self.runner)
        self.dev = _real_device_dir()

    def tearDown(self):
        self.runner.close()
        self._td.cleanup()

    def test_fused_full_identity_equals_cf57(self):
        k = self.probe.fused_key(self.dev)
        self.assertEqual(k.deps_sha256, CF57_FUSED_DEPS,
                         "fused deps_sha256 must equal the pre-F-A3 cf57 value")
        # cid == build_id == _builds key (all three are cache_id in device_jit)
        self.assertEqual(k.cache_id, CF57_FUSED_CID,
                         "fused cid/build_id/_builds key must equal cf57")
        self.assertEqual(_pool_key_of(k.cache_id),
                         _pool_key_of(CF57_FUSED_CID),
                         "fused session-pool key must equal cf57")

    def test_partial_full_identity_equals_cf57(self):
        k = self.probe.partial_key(self.dev)
        self.assertEqual(k.deps_sha256, CF57_PARTIAL_DEPS,
                         "partial deps_sha256 must equal the pre-F-A3 cf57 value")
        self.assertEqual(k.cache_id, CF57_PARTIAL_CID,
                         "partial cid/build_id/_builds key must equal cf57")
        self.assertEqual(_pool_key_of(k.cache_id),
                         _pool_key_of(CF57_PARTIAL_CID),
                         "partial session-pool key must equal cf57")


class TestLegacyIdentityImmuneToResidentEdit(unittest.TestCase):
    """Editing the resident region of abi.h must NOT move the mode-512 fused /
    partial runtime identity; editing the base region MUST."""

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


class TestFrozenCompatibilityMaterial(unittest.TestCase):
    """The versioned compatibility material and the structural guards that make
    the projection sound must hold."""

    def test_frozen_suffix_material_is_intact(self):
        data = li.frozen_cf57_resident_suffix()
        self.assertEqual(len(data), li.FROZEN_SUFFIX_BYTES)
        import hashlib
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         li.FROZEN_SUFFIX_SHA256)
        self.assertTrue(data.startswith(li.ABI_RESIDENT_MARKER))

    def test_projection_reconstructs_pre_fa3_abi_byte_for_byte(self):
        # current base + frozen suffix must equal the pre-F-A3 whole header,
        # which is WHY the full deps_sha/cid come back to their cf57 values.
        import hashlib
        abi_bytes = (_real_device_dir() / _ABI_H).read_bytes()
        base, _res = li.split_current_abi(abi_bytes)
        recon = base + li.frozen_cf57_resident_suffix()
        # d2ab0aeb… is the cf57b575 whole-abi.h sha256
        self.assertEqual(
            hashlib.sha256(recon).hexdigest(),
            "d2ab0aebb5dd9d8c3ecdaab62ee4082618be79abc951fec8d0fbea458ee58d9c")

    def test_marker_must_appear_exactly_once(self):
        abi_bytes = (_real_device_dir() / _ABI_H).read_bytes()
        # sane header: exactly one marker, split succeeds
        base, res = li.split_current_abi(abi_bytes)
        self.assertTrue(res.startswith(li.ABI_RESIDENT_MARKER))
        # duplicate marker must fail loud (a mislayered header)
        with self.assertRaises(li.LegacyIdentityMaterialError):
            li.split_current_abi(abi_bytes + li.ABI_RESIDENT_MARKER)
        # missing marker must fail loud
        with self.assertRaises(li.LegacyIdentityMaterialError):
            li.split_current_abi(b"no marker here")

    def test_current_resident_suffix_is_all_resident_only_namespace(self):
        # every #define after the marker must be in the resident-only namespace;
        # a legacy identifier there would be a real legacy dep in the frozen
        # region and must be caught (guard #3).
        import re
        abi_bytes = (_real_device_dir() / _ABI_H).read_bytes()
        _base, res = li.split_current_abi(abi_bytes)
        names = re.findall(rb"^\s*#\s*define\s+(\w+)", res, re.MULTILINE)
        self.assertTrue(names, "expected #defines in the resident suffix")
        for n in names:
            name = n.decode()
            self.assertTrue(
                name.startswith(li.RESIDENT_ONLY_PREFIXES),
                f"{name!r} in the resident suffix is not resident-only "
                "namespaced; a legacy dep must be moved into the base region")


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
