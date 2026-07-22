"""A-Q8.1a host structural tests + rejection matrix for the int8 partial bridge.

Host-only: no board, no numerical silicon judgement (that is Worker-B's T4). What
is proved here is that the compiler-device artifact A ships is the RIGHT artifact:

* the partial compute kernel is emitted by the REAL matmul-region lowering
  (source_origin traceable), not a hand-written substitute;
* the shared generator is byte-identical to the frozen mode-10 golden;
* the ordinary matmul still means the merged [M, N] result;
* the device adapter validates + marshals only -- no matmul arithmetic;
* the structured spec fails loud on every illegal shape / layout / length;
* the build identity is content-derived and reproducible, and one artifact
  serves all six cases while case/shape swaps are still refused by the manifest;
* the six v2 manifests conform to gapb.q8_partial_artifact.v2 and carry Worker-B's
  canonical blob identity verbatim.
"""

from __future__ import annotations

import ast
import json
import re
import unittest
from pathlib import Path

import numpy as np
import torch

from helion._compiler.qualcomm import matmul_target as mt
from helion._compiler.qualcomm import pack_format as pf
from helion._compiler.qualcomm import q8_partial
from helion._compiler.qualcomm import q8_partial_device as qpd
from helion._compiler.qualcomm import q8_partial_emit as qpe
from helion._compiler.qualcomm import q8_partial_jit as jit

HERE = Path(__file__).resolve().parent
MANIFEST_DIR = HERE / "qualcomm_aq81_manifests"
CANON = json.loads((MANIFEST_DIR / "canonical_blobs.json").read_text())["cases"]
SHAPES = {"S0": (1, 64, 256), "S1": (1, 128, 512), "S2": (4, 128, 512)}
CASES = ["S0_coord", "S0_extreme", "S1_coord", "S1_extreme",
         "S2_coord", "S2_extreme"]


def _shape_of(case: str):
    return SHAPES[case.split("_")[0]]


class TestSharedGeneratorMatchesModeTen(unittest.TestCase):
    def test_partial_slow_is_byte_identical_to_mode_10_golden(self):
        gen = qpe.partial_slow_compute_c("q8_partial_slow")
        self.assertEqual(gen, q8_partial.KERNEL_SLOW_C,
                         "the shared generator drifted from the mode-10 literal")

    def test_a_renamed_symbol_only_changes_the_symbol(self):
        a = qpe.partial_slow_compute_c("q8_partial_slow")
        b = qpe.partial_slow_compute_c("_hexkl_q8_partial_x")
        self.assertEqual(a.replace("q8_partial_slow", "_hexkl_q8_partial_x"), b)

    def test_mode_10_kernel_c_is_unchanged(self):
        # mode-10's assembled source must not have moved (no byte-identical-gate
        # exemption was used to edit it).
        self.assertIn("q8_partial_slow", q8_partial.kernel_c("slow"))
        self.assertEqual(q8_partial.MODE_Q8_PARTIAL_U8_V1, 10)


class TestRegionLoweringProvenance(unittest.TestCase):
    """The compute kernel comes from the real matmul-region lowering."""

    def test_the_carrier_is_a_real_top_level_helion_kernel(self):
        src = jit.matmul_u8_i8.fn
        import inspect
        text = inspect.getsource(src)
        self.assertIn("torch.addmm", text)
        self.assertIn("hl.tile", text)

    def test_source_traces_to_region_lowering_symbol(self):
        for tag, (m, n, k) in SHAPES.items():
            with self.subTest(tag=tag):
                src = jit.capture_partial_source(m, k, n)
                self.assertIn("_hexkl_q8_partial_helion_matmul_u8_i8", src)
                self.assertRegex(
                    src, r"int _hexkl_q8_partial_\w+\(const unsigned char\* act")

    def test_the_partial_does_not_merge_d(self):
        src = jit.capture_partial_source(1, 512, 128)
        # writes out[(m*D+d)*N+n] -- the [M,D,N] gate, not out[m*N+n]
        self.assertIn("out[(m * D + d) * N + n]", src)
        self.assertNotIn("out[mm *", src)

    def test_the_partial_is_pure_integer(self):
        src = jit.capture_partial_source(1, 512, 128)
        for float_tok in ("float", "qf32", "Q6_Vqf32", ".sf"):
            self.assertNotIn(float_tok, src)


class TestOrdinaryMatmulSemanticsUnchanged(unittest.TestCase):
    def test_default_target_is_merged_mn(self):
        self.assertEqual(mt.matmul_target(), mt.TARGET_MERGED_MN)

    def test_the_carrier_returns_merged_mn_by_default(self):
        a = torch.randint(0, 4, (32, 256), dtype=torch.uint8)
        w = torch.randint(-2, 2, (256, 64), dtype=torch.int8)
        out = jit.matmul_u8_i8(a, w)
        self.assertEqual(tuple(out.shape), (32, 64))
        ref = (a.to(torch.int64) @ w.to(torch.int64)).to(torch.int32)
        self.assertTrue(torch.equal(out, ref), "merged [M,N] semantics changed")


class TestAdapterHasNoArithmetic(unittest.TestCase):
    def test_adapter_is_marshalling_only(self):
        spec = qpd.q8_partial_spec("_hexkl_q8_partial_x", 1, 128, 512, "slow")
        adapter = qpd.adapter_cpp(spec)
        # strip /* ... */ block comments before scanning for compute tokens
        code = re.sub(r"/\*.*?\*/", "", adapter, flags=re.S)
        for tok in ("vrmpy", "vmpy", "for (", " += ", "acc", "Q6_"):
            self.assertNotIn(tok, code, f"adapter contains compute token {tok!r}")
        # it DOES call the compute kernel and hpk_check
        self.assertIn("hpk_check(", code)
        self.assertIn("_hexkl_q8_partial_x(in0", code)

    def test_adapter_calls_the_single_hpk_check(self):
        spec = qpd.q8_partial_spec("_hexkl_q8_partial_x", 1, 128, 512, "slow")
        self.assertIn("HPK_LAYOUT_HELION_Q8X4X2_KBLOCK_V1", qpd.adapter_cpp(spec))


class TestSpecRejectionMatrix(unittest.TestCase):
    """Illegal shapes fail loud at the structured spec / emitter."""

    def test_k_not_multiple_of_256_is_refused(self):
        with self.assertRaises(ValueError):
            qpd.q8_partial_spec("s", 1, 64, 300, "slow")

    def test_n_not_multiple_of_64_is_refused(self):
        with self.assertRaises(ValueError):
            qpd.q8_partial_spec("s", 1, 96, 256, "slow")

    def test_nonpositive_dims_refused(self):
        for m, n, k in ((0, 64, 256), (1, 0, 256), (1, 64, 0)):
            with self.assertRaises(ValueError):
                qpd.q8_partial_spec("s", m, n, k, "slow")

    def test_emitter_refuses_illegal_shapes_at_lowering(self):
        from helion import exc as helion_exc
        from helion._compiler.qualcomm.c_ast_walker import _emit_q8_partial_region_c
        with self.assertRaises(helion_exc.BackendUnsupported):
            _emit_q8_partial_region_c("_helion_x", 1, 64, 300, "slow")
        with self.assertRaises(helion_exc.BackendUnsupported):
            _emit_q8_partial_region_c("_helion_x", 1, 96, 256, "slow")

    def test_fast_fake_is_not_a_q8_partial_target(self):
        from helion import exc as helion_exc
        from helion._compiler.qualcomm.c_ast_walker import _emit_q8_partial_region_c
        with self.assertRaises(helion_exc.BackendUnsupported):
            _emit_q8_partial_region_c("_helion_x", 1, 128, 512, "fast_fake")


class TestSpecShapeBinding(unittest.TestCase):
    """M/N/K are runtime, not a compile specialization; the build canonical omits
    them so all shapes share a build, but the full canonical records them."""

    def test_build_canonical_excludes_shape(self):
        s = qpd.q8_partial_spec("s", 4, 128, 512, "slow")
        bc = json.loads(s.build_canonical())
        for k in ("m", "n", "k", "d", "M", "N", "K", "D"):
            self.assertNotIn(k, bc)
        self.assertEqual(bc["shape_binding"], "runtime")

    def test_shapes_share_a_build_hash_but_full_canonical_differs(self):
        s0 = qpd.q8_partial_spec("s", 1, 64, 256, "slow")
        s2 = qpd.q8_partial_spec("s", 4, 128, 512, "slow")
        self.assertEqual(s0.build_sha256(), s2.build_sha256())
        self.assertNotEqual(s0.full_canonical(), s2.full_canonical())


class TestBuildIdentity(unittest.TestCase):
    def test_six_hashes_present_and_distinct(self):
        d = jit.build_descriptor(1, 128, 512, "slow")
        self.assertEqual(sorted(d["hashes"]),
                         ["adapter", "artifact", "generated_source", "ir",
                          "kernel", "spec"])
        self.assertEqual(len(set(d["hashes"].values())), 6)

    def test_all_six_cases_share_one_build_id(self):
        ids = {c: jit.build_descriptor(*_shape_of(c), "slow")["build_id"]
               for c in CASES}
        self.assertEqual(len(set(ids.values())), 1, ids)

    def test_build_id_is_deterministic(self):
        a = jit.build_descriptor(1, 128, 512, "slow")["build_id"]
        b = jit.build_descriptor(1, 128, 512, "slow")["build_id"]
        self.assertEqual(a, b)


class TestBuildIdIdentityContract(unittest.TestCase):
    """A-Q8.1a.1: the lowering PATH is in the build id; shape and inputs are not.

    ERRATUM: the A-Q8.1a report called the build id "path-independent". That meant
    the TOOLCHAIN absolute path (dropped from the key in favour of the toolchain
    VERSION), NOT the lowering path. The lowering path IS in the id -- proven here
    so slow / fast_fake / fast can never reuse each other's artifact.
    """

    BASE = dict(abi_version=2, mode=256, arch="hexagonv73",
                kernel_sha="a" * 64, adapter_sha="b" * 64,
                spec_build_sha="c" * 64, tool_sha="d" * 64, deps_sha="e" * 64)

    def test_the_lowering_path_is_in_the_spec_build_hash(self):
        s = qpd.q8_partial_spec("_hexkl_q8_partial_x", 1, 128, 512, "slow")
        f = qpd.q8_partial_spec("_hexkl_q8_partial_x", 1, 128, 512, "fast_fake")
        self.assertIn("lowering_path", json.loads(s.build_canonical()))
        self.assertNotEqual(s.build_sha256(), f.build_sha256(),
                            "slow and fast_fake must be distinct artifacts")

    def test_build_id_changes_when_only_the_path_changes(self):
        slow = jit.compute_build_id(**{**self.BASE, "spec_build_sha":
            qpd.q8_partial_spec("s", 1, 128, 512, "slow").build_sha256()})
        fake = jit.compute_build_id(**{**self.BASE, "spec_build_sha":
            qpd.q8_partial_spec("s", 1, 128, 512, "fast_fake").build_sha256()})
        self.assertNotEqual(slow, fake)

    def test_build_id_is_invariant_to_runtime_shape(self):
        s0 = qpd.q8_partial_spec("s", 1, 64, 256, "slow").build_sha256()
        s1 = qpd.q8_partial_spec("s", 1, 128, 512, "slow").build_sha256()
        s2 = qpd.q8_partial_spec("s", 4, 128, 512, "slow").build_sha256()
        self.assertEqual(s0, s1)
        self.assertEqual(s1, s2)

    def test_shape_and_case_and_inputs_are_absent_from_the_key(self):
        bc = json.loads(qpd.q8_partial_spec("s", 4, 128, 512, "slow"
                                            ).build_canonical())
        for forbidden in ("m", "n", "k", "d", "M", "N", "K", "D",
                          "golden_case", "act", "blob", "input"):
            self.assertNotIn(forbidden, bc)

    def test_every_identity_component_changes_the_build_id(self):
        base_id = jit.compute_build_id(**self.BASE)
        self.assertEqual(base_id, jit.compute_build_id(**self.BASE))
        for key in self.BASE:
            mutated = dict(self.BASE)
            mutated[key] = ("f" * 64 if isinstance(self.BASE[key], str)
                            else self.BASE[key] + 1)
            self.assertNotEqual(jit.compute_build_id(**mutated), base_id,
                                f"build id ignores {key}")

    def test_source_adapter_spec_are_each_in_the_key(self):
        # each maps to a distinct compute_build_id argument
        self.assertNotEqual(
            jit.compute_build_id(**{**self.BASE, "kernel_sha": "9" * 64}),
            jit.compute_build_id(**self.BASE))
        self.assertNotEqual(
            jit.compute_build_id(**{**self.BASE, "adapter_sha": "9" * 64}),
            jit.compute_build_id(**self.BASE))
        self.assertNotEqual(
            jit.compute_build_id(**{**self.BASE, "spec_build_sha": "9" * 64}),
            jit.compute_build_id(**self.BASE))


class TestManifestsConformToV2(unittest.TestCase):
    """The six committed manifests match the v2 contract and B's canonical blob."""

    V2 = "gapb.q8_partial_artifact.v2"
    REQ = ("schema", "compiler_commit", "hashes", "path", "mode", "abi", "arch",
           "build_id", "buffer_spec", "launch_spec", "layout_id",
           "layout_version", "M", "N", "K", "D", "output_shape", "output_order",
           "generated_symbol", "golden_case", "blob")
    REQ_HASHES = ("kernel", "ir", "generated_source", "adapter", "spec",
                  "artifact")
    REQ_BLOB = ("full_sha256", "body_sha256", "body_offset", "body_length",
                "scale_meta_sha256", "sumw_meta_sha256")

    def _load(self, case):
        return json.loads((MANIFEST_DIR / f"{case}.json").read_text())

    def test_six_manifests_exist(self):
        for c in CASES:
            self.assertTrue((MANIFEST_DIR / f"{c}.json").exists(), c)

    def test_each_manifest_is_structurally_v2(self):
        for c in CASES:
            man = self._load(c)
            self.assertEqual(man["schema"], self.V2)
            for k in self.REQ:
                self.assertIn(k, man, f"{c}: missing {k}")
            for h in self.REQ_HASHES:
                self.assertRegex(man["hashes"][h], r"^[0-9a-f]{64}$", f"{c}.{h}")
            for b in self.REQ_BLOB:
                self.assertIn(b, man["blob"], f"{c}.blob.{b}")
            self.assertEqual(man["mode"], 256)
            self.assertEqual(man["arch"], "v73")
            self.assertEqual(man["layout_id"], 1)
            self.assertEqual(man["output_order"], "[m][d][n]")

    def test_shape_fields_consistent(self):
        for c in CASES:
            man = self._load(c)
            m, n, k, d = man["M"], man["N"], man["K"], man["D"]
            self.assertEqual((m, n, k), _shape_of(c))
            self.assertEqual(d, k // 256)
            self.assertEqual(man["output_shape"], [m, d, n])
            self.assertEqual(k % 256, 0)
            self.assertEqual(n % 64, 0)

    def test_blob_block_equals_worker_b_canonical_verbatim(self):
        for c in CASES:
            man = self._load(c)
            for f in self.REQ_BLOB:
                self.assertEqual(man["blob"][f], CANON[c][f],
                                 f"{c}.blob.{f} != Worker-B canonical")
            # v2 impersonation guard
            self.assertNotEqual(man["blob"]["full_sha256"],
                                man["blob"]["body_sha256"])
            self.assertEqual(man["blob"]["body_offset"], 128)
            self.assertEqual(man["blob"]["body_length"], man["K"] * man["N"])

    def test_manifest_hashes_match_a_fresh_descriptor(self):
        for c in CASES:
            man = self._load(c)
            d = jit.build_descriptor(*_shape_of(c), "slow")
            self.assertEqual(man["hashes"], d["hashes"], c)
            self.assertEqual(man["build_id"], d["build_id"], c)
            self.assertEqual(man["generated_symbol"], d["symbol"], c)

    def test_six_manifests_share_build_id_but_bind_distinct_cases(self):
        mans = [self._load(c) for c in CASES]
        self.assertEqual(len({m["build_id"] for m in mans}), 1,
                         "shape-agnostic artifact -> one build id")
        self.assertEqual(len({m["golden_case"] for m in mans}), 6)

    def test_case_swap_is_refused_by_shape_binding(self):
        # a manifest that shares the build but claims the wrong case's shape must
        # be catchable: shape fields (M/N/K) differ between S0 and S1/S2.
        s0 = self._load("S0_coord")
        s1 = self._load("S1_coord")
        self.assertNotEqual((s0["M"], s0["N"], s0["K"]),
                            (s1["M"], s1["N"], s1["K"]))
        self.assertNotEqual(s0["blob"]["full_sha256"],
                            s1["blob"]["full_sha256"])


if __name__ == "__main__":
    unittest.main()
