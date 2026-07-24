"""Phase F-A2.5: resident-only skel dynamic-link closure.

F-A2.2/F-A2.3 build the resident skel WITHOUT a JIT adapter, so nothing defines
the legacy ``helion_kernel_entry``. The fixed wrapper still declared and called
it, leaving that symbol UNDEFINED in the DSP ELF's dynamic symbol table -- a
FastRPC DSO-open of such an object fails to resolve it and the module never
loads (the preflight DSO-open failure Worker-B hit before any chain window).

The fix is an EXPLICIT resident-only compile mode (``resident_only=True`` ->
``-DHELION_RESIDENT_ONLY=1``), never inferred from an empty adapter. In that
mode the wrapper neither declares nor references ``helion_kernel_entry`` (no
undefined dynsym), and the legacy pointer entry returns a defined
``HEX_ERR_LEGACY_UNSUPPORTED`` status -- never success. A normal adapter build
keeps the original behaviour and still calls the real ``helion_kernel_entry``.

Board-free: the source guards and the native ctypes exception path run
anywhere; the DSP ELF symbol-closure checks are gated on the cross toolchain.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from helion._compiler.qualcomm.device import abi
from helion._compiler.qualcomm.device import hexagon_cross as hx

_DEVICE_DIR = Path(__file__).resolve().parents[1] / (
    "helion/_compiler/qualcomm/device"
)
_SDK = os.environ.get("HEXAGON_SDK_ROOT")


class TestResidentOnlyModeIsExplicit(unittest.TestCase):
    """The mode is a declared argument + a stated macro, not a guess from empty
    adapter content."""

    def test_cross_compile_skel_takes_resident_only(self):
        import inspect

        self.assertIn("resident_only",
                      inspect.signature(hx.cross_compile_skel).parameters)

    def test_fingerprint_records_resident_only_only_when_set(self):
        # legacy build: the key is ABSENT, so existing build ids do not move.
        tc = _FakeToolchain()
        legacy = hx.build_fingerprint("", "adapter", tc)
        self.assertNotIn("resident_only", legacy)
        # resident-only build: the key is present and truthy, so a resident-only
        # object can never share a build id with a legacy one.
        res = hx.build_fingerprint("", "", tc, resident_only=True)
        self.assertIs(res["resident_only"], True)

    def test_legacy_unsupported_code_is_in_the_abi_band(self):
        self.assertEqual(abi.rc_band(abi.HEX_ERR_LEGACY_UNSUPPORTED), "abi_error")
        self.assertIn(abi.HEX_ERR_LEGACY_UNSUPPORTED, abi.ERROR_NAMES)


class _FakeToolchain:
    """Minimal stand-in so build_fingerprint can be exercised without resolving
    the cross toolchain -- it reads only these string attributes."""

    clang = Path("/nonexistent/hexagon-clang")
    version = "fake-clang 0.0"
    dsp_arch = "v73"


class TestWrapperSourceGuard(unittest.TestCase):
    """skel_wrapper.c must gate the legacy dependency behind HELION_RESIDENT_ONLY
    -- read structurally, so the guard cannot be removed without failing here."""

    def _src(self) -> str:
        return (_DEVICE_DIR / "skel_wrapper.c").read_text()

    def test_legacy_extern_is_guarded(self):
        # the extern declaration of helion_kernel_entry lives inside an
        # #ifndef HELION_RESIDENT_ONLY block.
        src = self._src()
        decl = src.index("int helion_kernel_entry(")
        guard_open = src.rindex("#ifndef HELION_RESIDENT_ONLY", 0, decl)
        guard_close = src.index("#endif", decl)
        self.assertLess(guard_open, decl)
        self.assertLess(decl, guard_close)

    def test_run_returns_legacy_unsupported_in_resident_only(self):
        src = self._src()
        # inside helion_hexagon_run, the resident-only branch returns the code.
        run = src[src.index("int helion_hexagon_run("):]
        branch = run[run.index("#ifdef HELION_RESIDENT_ONLY"):
                     run.index("#else")]
        self.assertIn("return HEX_ERR_LEGACY_UNSUPPORTED;", branch)
        # and it must NOT call the legacy entry in that branch.
        self.assertNotIn("helion_kernel_entry(", branch)

    def test_resident_entry_is_not_conditional_on_the_mode(self):
        # run_resident is the supported path in BOTH modes -- it must not sit
        # inside a HELION_RESIDENT_ONLY guard. Walk the preprocessor directive
        # stack up to the entry and assert no RESIDENT_ONLY guard is still open;
        # unrelated conditionals (e.g. the K3 `#ifdef __hexagon__` cache-op
        # seam) are tracked on the stack but do not trip this check.
        src = self._src()
        entry = src.index("int helion_hexagon_run_resident(")
        stack: list[bool] = []  # one entry per open #if*, True iff RESIDENT_ONLY
        for line in src[:entry].splitlines():
            s = line.strip()
            if s.startswith("#ifdef") or s.startswith("#ifndef") or s.startswith("#if"):
                stack.append("HELION_RESIDENT_ONLY" in s)
            elif s.startswith("#endif"):
                if stack:
                    stack.pop()
        self.assertFalse(
            any(stack),
            "run_resident must not be inside a resident-only guard")


def _build_wrapper_native(resident_only: bool) -> ctypes.CDLL:
    """Compile skel_wrapper.c with the host cc (+HAP/remote shims stubbed) so the
    legacy entry can be called through ctypes -- board-free proof of the
    resident-only status, the same file the DSP compiles."""
    td = Path(tempfile.mkdtemp(prefix="helion_fa25_native_"))
    shim = td / "shim.c"
    # The wrapper needs helion_kernel_entry only in the NON-resident build; the
    # resident path needs the resident support sources. For this native probe we
    # exercise ONLY helion_hexagon_run, so we provide a trivial kernel entry for
    # the legacy build and the real resident sources are not linked (run() does
    # not reach them). HAP/remote headers are shimmed to compile off-device.
    shim.write_text(
        "typedef unsigned long long remote_handle64;\n"
        "int helion_kernel_entry(int mode,int M,int N,int K,float eps,\n"
        "  const unsigned char* i0,int l0,const unsigned char* i1,int l1,\n"
        "  const unsigned char* i2,int l2,unsigned char* o,int lo){\n"
        "  (void)mode;(void)M;(void)N;(void)K;(void)eps;(void)i0;(void)l0;\n"
        "  (void)i1;(void)l1;(void)i2;(void)l2;(void)o;(void)lo; return 0; }\n"
    )
    # a shrunk skel_wrapper that keeps ONLY helion_hexagon_run + its guard, so
    # the native probe does not drag in HAP_mem / the resident sources.
    full = (_DEVICE_DIR / "skel_wrapper.c").read_text()
    start = full.index("#ifndef HELION_RESIDENT_ONLY")
    end = full.index("static long long _desc_i64(")
    trimmed = td / "wrapper_run_only.c"
    header = (
        '#include "helion_hexagon_abi.h"\n'
        "typedef unsigned long long remote_handle64;\n"
    )
    trimmed.write_text(header + full[start:end])
    so = td / "libwrap.so"
    cmd = ["cc", "-fPIC", "-shared", "-I", str(_DEVICE_DIR)]
    if resident_only:
        cmd.append("-DHELION_RESIDENT_ONLY=1")
    cmd += [str(trimmed), str(shim), "-o", str(so)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"native wrapper build failed:\n{r.stderr}")
    return ctypes.CDLL(str(so))


class TestLegacyEntryFailsLoudInResidentOnly(unittest.TestCase):
    """F-A2.5 point 7: misusing the legacy entry in a resident-only skel returns
    a defined unsupported status, never success -- proven by calling the real
    wrapper source through ctypes."""

    def _call_run(self, lib) -> int:
        buf = (ctypes.c_ubyte * 16)()
        return lib.helion_hexagon_run(
            ctypes.c_ulonglong(0), ctypes.c_int(abi.ABI_VERSION), ctypes.c_int(1),
            ctypes.c_int(4), ctypes.c_int(1), ctypes.c_int(1), ctypes.c_float(0.0),
            buf, ctypes.c_int(16), None, ctypes.c_int(0), None, ctypes.c_int(0),
            buf, ctypes.c_int(16))

    def test_resident_only_returns_legacy_unsupported(self):
        lib = _build_wrapper_native(resident_only=True)
        self.assertEqual(self._call_run(lib), abi.HEX_ERR_LEGACY_UNSUPPORTED)

    def test_legacy_build_still_delegates_and_succeeds(self):
        # the same source, WITHOUT the macro, reaches the (stub) kernel entry and
        # returns its success -- the legacy path is untouched.
        lib = _build_wrapper_native(resident_only=False)
        self.assertEqual(self._call_run(lib), abi.HEX_OK)

    def test_abi_skew_still_checked_before_the_mode_branch(self):
        # version handshake fires in both modes, ahead of the resident-only
        # branch -- a skew is still HEX_ERR_ABI_VERSION, not "unsupported".
        lib = _build_wrapper_native(resident_only=True)
        buf = (ctypes.c_ubyte * 16)()
        rc = lib.helion_hexagon_run(
            ctypes.c_ulonglong(0), ctypes.c_int(abi.ABI_VERSION + 99),
            ctypes.c_int(1), ctypes.c_int(4), ctypes.c_int(1), ctypes.c_int(1),
            ctypes.c_float(0.0), buf, ctypes.c_int(16), None, ctypes.c_int(0),
            None, ctypes.c_int(0), buf, ctypes.c_int(16))
        self.assertEqual(rc, abi.HEX_ERR_ABI_VERSION)


def _undefined_dynsyms(so_path: Path) -> set[str]:
    """The set of UNDEFINED dynamic symbols in an ELF (nm -D marks them 'U')."""
    out = subprocess.run(["nm", "-D", str(so_path)], capture_output=True,
                         text=True).stdout
    undef = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[-2] == "U":
            undef.add(parts[-1])
        elif len(parts) == 2 and parts[0] == "U":
            undef.add(parts[1])
    return undef


@unittest.skipUnless(_SDK, "needs HEXAGON_SDK_ROOT (cross toolchain)")
class TestResidentOnlyElfClosure(unittest.TestCase):
    """The resident-only DSP ELF resolves without the JIT adapter: no undefined
    helion_kernel_entry, resident symbols still closed."""

    KERNEL = "/* resident kernels are fixed skel sources; kernel.c is empty */\n"

    def _build_resident_only(self):
        w = Path(tempfile.mkdtemp(prefix="helion_fa25_ronly_"))
        return hx.cross_compile_skel(self.KERNEL, "", w, omit_adapter_c=True,
                                     resident_only=True)

    def test_no_undefined_kernel_entry(self):
        res = self._build_resident_only()
        self.assertIn("DSP6", hx.assert_hexagon_elf(res.so_path))
        self.assertNotIn("helion_kernel_entry", _undefined_dynsyms(res.so_path))

    def test_resident_symbols_still_closed(self):
        res = self._build_resident_only()
        nm = subprocess.run(["nm", str(res.so_path)], capture_output=True,
                            text=True).stdout
        nm += subprocess.run(["nm", "-D", str(res.so_path)], capture_output=True,
                             text=True).stdout
        for sym in ("helion_hexagon_run_resident", "f_a1_k1_add_scalar",
                    "f_a1_k2_mul_scalar", "helion_resident_resolve",
                    "helion_resident_pack_evidence"):
            self.assertIn(sym, nm, f"missing resident symbol {sym}")

    def test_resident_legacy_entry_has_no_kernel_entry_call(self):
        # helion_hexagon_run is still exported, but in the resident-only object
        # its body must not reference the legacy adapter at all.
        res = self._build_resident_only()
        dis = subprocess.run(["objdump", "-d", str(res.so_path)],
                             capture_output=True, text=True).stdout
        self.assertNotIn("helion_kernel_entry", dis)

    def test_fingerprint_marks_resident_only(self):
        res = self._build_resident_only()
        self.assertIs(res.fingerprint.get("resident_only"), True)


@unittest.skipUnless(_SDK, "needs HEXAGON_SDK_ROOT (cross toolchain)")
class TestLegacyAdapterBuildStillCovered(unittest.TestCase):
    """A normal adapter build keeps the legacy path: the object defines its own
    helion_kernel_entry and the run path reaches it."""

    KERNEL = "/* empty; the adapter defines helion_kernel_entry */\n"
    ADAPTER = (
        '#include "helion_hexagon_abi.h"\n'
        "int helion_kernel_entry(int mode,int M,int N,int K,float eps,\n"
        "  const unsigned char* i0,int l0,const unsigned char* i1,int l1,\n"
        "  const unsigned char* i2,int l2,unsigned char* o,int lo){\n"
        "  (void)mode;(void)M;(void)N;(void)K;(void)eps;(void)i0;(void)l0;\n"
        "  (void)i1;(void)l1;(void)i2;(void)l2;(void)o;(void)lo; return 0; }\n"
    )

    def test_legacy_build_defines_kernel_entry(self):
        w = Path(tempfile.mkdtemp(prefix="helion_fa25_legacy_"))
        # NO resident_only flag: the adapter is compiled and defines the symbol.
        res = hx.cross_compile_skel(self.KERNEL, self.ADAPTER, w)
        self.assertIn("DSP6", hx.assert_hexagon_elf(res.so_path))
        # defined, therefore NOT in the undefined set.
        self.assertNotIn("helion_kernel_entry", _undefined_dynsyms(res.so_path))
        nm = subprocess.run(["nm", str(res.so_path)], capture_output=True,
                            text=True).stdout
        self.assertIn("helion_kernel_entry", nm)
        self.assertNotIn("resident_only", res.fingerprint)


if __name__ == "__main__":
    unittest.main()
