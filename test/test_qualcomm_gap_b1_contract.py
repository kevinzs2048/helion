"""Gap-B1.0: what the Helion compiler actually emits for a fp32 elementwise add.

This is an AUDIT, not an implementation. It builds nothing for the device, calls
no cross-compiler and touches no board. Its job is to freeze -- from the real
compilation chain, never from an expectation written first -- the contract that
a device adapter would have to satisfy:

* the kernel is defined at MODULE TOP LEVEL, in a real file, because Helion
  reads the kernel's source with ``inspect.getsource``. A kernel defined in a
  heredoc, an ``exec`` or a lambda cannot be compiled at all; the previous
  attempt at this audit died there, and a guard below makes that failure mode
  impossible to reintroduce silently;
* the generated C is captured by spying on the JIT, so what is recorded is what
  the compiler produced, not what an adapter author hoped for;
* the host path is run first, so "the kernel works" is established before any
  claim about its signature.

Nothing here is Hexagon-specific beyond reading the qualcomm backend's own
emitter. PATH_FAST and PATH_FAST_FAKE are out of scope for B1 and a guard
asserts the audit never touched them.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import re
import unittest

import torch

import helion
import helion.language as hl
from helion._compiler.qualcomm import hexagon_jit as hj
from helion._compiler.qualcomm.c_ast_walker import PATH_SLOW

# The audit sizes: below, at, and above one block, plus odd tails.
SIZES = (1, 31, 32, 33, 127, 128, 129)
BLOCK = 32

# n=1 does NOT compile on this backend today. Helion specialises the tile away
# entirely (the launcher becomes `tl.load(x + 0)` with grid (1,) and no
# `_BLOCK_SIZE_*` global), and the qualcomm C walker requires exactly one block
# size, so it refuses. Recorded here as a fact of the current contract rather
# than dropped from the size list.
SIZES_THAT_COMPILE = (31, 32, 33, 127, 128, 129)
SIZE_1_REFUSAL = "expected exactly one block size"


@helion.kernel(backend="qualcomm", configs=[helion.Config(block_sizes=[BLOCK])])
def gap_b1_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The B1 carrier: fp32 elementwise add, nothing else.

    Top level and in a real file on purpose -- see the module docstring.
    """
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + y[tile]
    return out


def deterministic_inputs(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Finite, normal, deterministic fp32. No NaN/Inf/subnormal in B1."""
    g = torch.Generator().manual_seed(1234 + n)
    x = torch.randn(n, generator=g, dtype=torch.float32)
    y = torch.randn(n, generator=g, dtype=torch.float32)
    return x.contiguous(), y.contiguous()


def capture(n: int) -> dict:
    """Run the kernel on the HOST path and record what the JIT compiled.

    Returns the generated C, the JIT path, the emitted signature and the host
    result. The spy is installed around ``_HexagonKernel.__call__`` so the
    recorded source is the compiler's own output.
    """
    seen: dict = {}
    original = hj._HexagonKernel.__call__

    def spy(self, *args):
        result = original(self, *args)
        seen.setdefault("kernels", []).append(
            {"name": self.name, "path": self.path, "c_source": self.c_source})
        return result

    hj._HexagonKernel.__call__ = spy
    try:
        x, y = deterministic_inputs(n)
        out = gap_b1_add(x, y)
    finally:
        hj._HexagonKernel.__call__ = original
    seen["out"] = out
    seen["x"] = x
    seen["y"] = y
    return seen


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def emitted_signature(c_source: str) -> dict:
    """Parse the generated function's signature out of the emitted C.

    Deliberately a parse of the REAL text rather than a restatement: if the
    emitter changes shape, this reports the change instead of hiding it.
    """
    m = re.search(r'extern "C" void (\w+)\(([^)]*)\)', c_source)
    if m is None:
        raise AssertionError(
            f"no extern \"C\" entry point found in the generated source:\n"
            f"{c_source[:400]}")
    name, raw = m.group(1), m.group(2)
    params = [p.strip() for p in raw.split(",") if p.strip()]
    parsed = []
    for p in params:
        pm = re.match(r"^(.*?)([A-Za-z_]\w*)$", p.replace("*", "* "))
        ctype = pm.group(1).strip().replace("* ", "*") if pm else p
        parsed.append({"c_type": ctype, "name": pm.group(2) if pm else "?"})
    return {"function": name, "params": parsed, "raw": raw}


class TestCarrierIsCompilable(unittest.TestCase):
    """The failure that killed the first attempt, made impossible to repeat."""

    def test_the_kernel_source_is_readable(self):
        src = inspect.getsource(gap_b1_add.fn)
        self.assertIn("def gap_b1_add", src)
        self.assertIn("hl.tile", src)

    def test_the_kernel_is_defined_at_module_top_level_in_a_file(self):
        mod = inspect.getmodule(gap_b1_add.fn)
        self.assertIsNotNone(mod)
        path = inspect.getsourcefile(gap_b1_add.fn)
        self.assertTrue(path and path.endswith("qualcomm_gap_b1_contract.py"),
                        f"kernel source file is {path!r}")
        tree = ast.parse(inspect.getsource(mod))
        top = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertIn("gap_b1_add", top,
                      "the kernel must be a top-level def; a nested/exec/lambda "
                      "definition cannot be compiled by Helion at all")

    def test_the_audit_defines_no_kernel_dynamically(self):
        """No exec/eval/lambda anywhere in this module -- checked on the AST.

        Deliberately not a substring search: a guard that greps its own source
        for "exec(" finds the guard, which is how a check ends up passing or
        failing for a reason that has nothing to do with the thing it guards.
        """
        tree = ast.parse(inspect.getsource(inspect.getmodule(gap_b1_add.fn)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Lambda):
                self.fail("a lambda is defined in the audit module")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, ("exec", "eval", "compile"))


class TestHostPathWorks(unittest.TestCase):
    """Establish the kernel runs before saying anything about its signature."""

    def test_every_compilable_size_matches_torch_bitwise(self):
        for n in SIZES_THAT_COMPILE:
            with self.subTest(n=n):
                x, y = deterministic_inputs(n)
                got = gap_b1_add(x, y)
                self.assertTrue(torch.equal(got, x + y),
                                f"n={n}: host PATH_SLOW != torch")
                self.assertEqual(got.dtype, torch.float32)
                self.assertTrue(got.is_contiguous())

    def test_n_equals_1_is_refused_by_the_walker_today(self):
        """A limitation of the current emitter, pinned so it cannot drift.

        If a later change makes n=1 compile, this test fails and the contract
        document has to be updated -- which is the point.
        """
        from helion import exc as helion_exc

        x, y = deterministic_inputs(1)
        with self.assertRaises(helion_exc.BackendUnsupported) as cm:
            gap_b1_add(x, y)
        self.assertIn(SIZE_1_REFUSAL, str(cm.exception))


class TestEmittedContract(unittest.TestCase):
    """Freeze what the compiler emits. Captured, not assumed."""

    @classmethod
    def setUpClass(cls):
        cls.cap = {n: capture(n) for n in SIZES_THAT_COMPILE}

    def _sources(self, n):
        return [k for k in self.cap[n]["kernels"] if k["c_source"]]

    def test_the_path_audited_is_slow_only(self):
        for n in SIZES_THAT_COMPILE:
            for k in self.cap[n]["kernels"]:
                self.assertEqual(k["path"], PATH_SLOW,
                                 "B1 audits PATH_SLOW only")

    def test_a_generated_source_was_captured(self):
        first = self._sources(SIZES_THAT_COMPILE[0])
        self.assertTrue(first, "no generated C was captured at all")
        self.assertIn("extern \"C\"", first[0]["c_source"])

    def test_the_generated_source_is_not_a_hand_written_body(self):
        """Guard: the audit must never substitute its own C for the emitter's.

        Checked structurally -- no string constant in this module may contain a
        C function definition -- rather than by grepping for a snippet, which
        would match the guard itself.
        """
        tree = ast.parse(inspect.getsource(inspect.getmodule(gap_b1_add.fn)))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Constant)
                    and isinstance(node.value, str)):
                continue
            text = node.value
            # only literals that could BE code: a statement and a block. The
            # guard's own short names ("KERNEL_C") are not code and are skipped,
            # which is what stops this check matching itself.
            if ";" not in text or "{" not in text:
                continue
            self.assertFalse(
                re.search(r"\bvoid\s+\w+\s*\([^)]*\)\s*\{", text),
                f"a C function body is embedded in the audit: {text[:80]!r}")
        for k in self._sources(SIZES_THAT_COMPILE[0]):
            self.assertNotIn("KERNEL_C", k["c_source"])
            self.assertIn("_helion_", k["c_source"])   # the emitter named it

    def test_the_signature_is_stable_across_sizes(self):
        sigs = {}
        for n in SIZES_THAT_COMPILE:
            for k in self._sources(n):
                s = emitted_signature(k["c_source"])
                sigs.setdefault(n, []).append(
                    (s["function"], tuple(p["c_type"] for p in s["params"])))
        shapes = {tuple(v) for v in sigs.values()}
        self.assertEqual(len(shapes), 1,
                         f"the emitted signature varies with size: {sigs}")

    def test_every_parameter_is_a_pointer_or_scalar_we_can_marshal(self):
        s = emitted_signature(
            self._sources(SIZES_THAT_COMPILE[0])[0]["c_source"])
        for p in s["params"]:
            self.assertIn(p["c_type"].replace(" ", ""),
                          ("float*", "int", "float", "int*", "constint*"),
                          f"unmarshalable parameter: {p}")


if __name__ == "__main__":
    unittest.main()


class TestSpecialisationMatrix(unittest.TestCase):
    """WHAT the emitted source depends on -- measured, not assumed.

    The important finding: the numel is COMPILE-TIME SPECIALISED into the mask
    constant, so a tail size bakes its own number into the C. Sizes that are an
    exact multiple of the block emit the SAME source as each other, because the
    mask is elided entirely; what distinguishes them at run time is the grid,
    which the launcher computes and the C never sees.

    B1's cache key therefore cannot be "one build per kernel". It has to be
    keyed on the generated source, and the grid has to come from a runtime
    value. Both facts are pinned here so a later design cannot assume otherwise.
    """

    @classmethod
    def setUpClass(cls):
        cls.by_size = {}
        for n in SIZES_THAT_COMPILE:
            cap = capture(n)
            srcs = [k for k in cap["kernels"] if k["c_source"]]
            cls.by_size[n] = srcs[0]["c_source"] if srcs else None

    def test_a_tail_size_bakes_its_numel_into_the_source(self):
        for n in (31, 33, 127, 129):
            src = self.by_size[n]
            self.assertIsNotNone(src, f"n={n} produced no source")
            self.assertIn(f"indices_0 < {n}", src,
                          f"n={n}: the numel is not in the mask as expected")

    def test_exact_multiples_elide_the_mask_and_share_one_source(self):
        s32, s128 = self.by_size[32], self.by_size[128]
        self.assertNotIn("indices_0 <", s32)
        self.assertNotIn("indices_0 <", s128)
        self.assertEqual(sha(s32), sha(s128),
                         "32 and 128 differ only by grid, so their C must match")

    def test_different_tails_give_different_sources(self):
        hashes = {n: sha(self.by_size[n]) for n in (31, 33, 127, 129)}
        self.assertEqual(len(set(hashes.values())), 4, hashes)

    def test_the_block_size_is_baked_in_too(self):
        for n, src in self.by_size.items():
            self.assertIn(f"_BLOCK_SIZE_0 = {BLOCK};", src, f"n={n}")


class TestAbiMappingIsFeasible(unittest.TestCase):
    """Can a metadata-driven adapter marshal this, without doing the add?

    The answer this audit reaches is yes, with ONE caveat that is reported
    rather than designed around: the generated function computes a SINGLE tile
    and takes the program id by pointer, so whatever calls it must run the grid
    loop. That loop is launch bookkeeping derived from (numel, block) -- it is
    not the add, and it is not kernel-specific.
    """

    @classmethod
    def setUpClass(cls):
        cap = capture(33)
        cls.src = [k for k in cap["kernels"] if k["c_source"]][0]["c_source"]
        cls.sig = emitted_signature(cls.src)

    def test_the_three_tensor_parameters_are_fp32_pointers(self):
        ptrs = [p for p in self.sig["params"] if p["c_type"] == "float*"]
        self.assertEqual(len(ptrs), 3, self.sig["raw"])
        self.assertEqual([p["name"] for p in ptrs], ["x", "y", "out"],
                         "parameter ORDER is part of the contract")

    def test_the_last_parameter_is_the_program_id_by_pointer(self):
        last = self.sig["params"][-1]
        self.assertEqual(last["name"], "pid")
        self.assertEqual(last["c_type"].replace(" ", ""), "constint*")

    def test_the_source_language_is_cpp_not_c(self):
        """`auto` and <cmath> mean this must be compiled as C++."""
        self.assertIn("auto ", self.src)
        self.assertIn("#include <cmath>", self.src)
        self.assertIn('extern "C"', self.src)   # linkage only, not language

    def test_the_kernel_computes_one_tile_per_call(self):
        """The grid loop belongs to the caller; the C has no outer loop."""
        self.assertIn("pid[0]", self.src)
        self.assertEqual(self.src.count("for ("), 1,
                         "exactly one loop -- over lanes of ONE tile")

    def test_no_workspace_or_hidden_context_parameter(self):
        names = [p["name"] for p in self.sig["params"]]
        self.assertEqual(names, ["x", "y", "out", "pid"],
                         "any extra parameter would be new marshalling work")

    def test_the_adapter_draft_would_carry_no_arithmetic(self):
        """The audit's own draft mapping must stay free of the computation."""
        draft = ABI_MAPPING_DRAFT
        joined = " ".join(str(v) for v in draft.values())
        for arithmetic in ("+", "load", "store", "v_0"):
            self.assertNotIn(f" {arithmetic} ", f" {joined} ")


# The mapping this audit proposes. Data only: no code, no arithmetic. Every
# entry is derived from the captured signature above, and the "who checks it"
# column is what B1.1 would have to implement.
ABI_MAPPING_DRAFT = {
    "in0": "x     : float*, numel*4 bytes, fp32, contiguous, caller-owned",
    "in1": "y     : float*, numel*4 bytes, fp32, contiguous, caller-owned",
    "in2": "UNUSED: length MUST be 0 (the kernel has no third input)",
    "out0": "out  : float*, numel*4 bytes, fp32, caller-allocated",
    "M": "numel -- runtime; drives byte-length checks AND the grid",
    "N": "unused by this kernel; pin to a declared constant",
    "K": "unused by this kernel; pin to a declared constant",
    "mode": "a new mode id for compiler-generated kernels; NOT 16/17/18",
    "pid": "NOT an ABI buffer -- synthesised per grid step by the adapter",
}
