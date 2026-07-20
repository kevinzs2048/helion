"""M4: device-dispatch orchestration -- rc fail-loud + env-path resolution,
unit-testable without a device (the mechanism itself was board-validated)."""

from __future__ import annotations

import os
import unittest

from helion import exc
from helion._compiler.qualcomm.hexagon_device import DeviceConfig
from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError
from helion._compiler.qualcomm.hexagon_device import run_checked


class TestDeviceDispatch(unittest.TestCase):
    def test_nonzero_rc_fails_loud_with_code(self):
        # a deployment-layer failure surfaces AT the deployment layer, with rc --
        # never leaks downstream to be (mis)caught by the numerical anchor.
        with self.assertRaises(DeviceDispatchError) as cm:
            run_checked("exit 42", "build")
        self.assertEqual(cm.exception.returncode, 42)
        self.assertEqual(cm.exception.step, "build")

    def test_zero_rc_returns_stdout(self):
        self.assertIn("ok", run_checked("echo ok", "probe"))

    def test_source_uses_bash_not_dash(self):
        # the rc=127 pit (`source` absent in dash): run_checked uses bash.
        out = run_checked("source /dev/null && echo bash_ok", "probe")
        self.assertIn("bash_ok", out)

    def test_missing_env_vars_fail_loud(self):
        import os

        saved = {
            k: os.environ.pop(k, None)
            for k in ("HEXAGON_SDK_ROOT", "HELION_HEXAGON_ADB", "HELION_HEXAGON_DEVICE")
        }
        try:
            with self.assertRaises(exc.BackendUnsupported):
                DeviceConfig.from_env()
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()


class TestMarshalAssert(unittest.TestCase):
    """ABI marshaling assert: wire unit is BYTES for every dtype.

    The old float-unit pseudo-byte convention is gone; what these cover is the
    pit family that outlived it -- element counts passed where bytes belong,
    int4 forgetting two nibbles share a byte, and a 0-length output that is
    never copied back (silent zeros).
    """

    def _spec(self, name, dtype, numel, wire_bytes, writes=False):
        from helion._compiler.qualcomm.device.abi import MarshalSpec

        return MarshalSpec(
            name=name, dtype=dtype, numel=numel, wire_bytes=wire_bytes, writes=writes
        )

    def test_all_dtypes_correct_lengths_pass(self):
        from helion._compiler.qualcomm.hexagon_device import assert_marshaling

        assert_marshaling(
            [
                self._spec("x_fp32", "fp32", 64, 256),
                self._spec("x_fp16", "fp16", 64, 128),
                self._spec("x_int8", "int8", 256, 256),
                self._spec("w_int4_even", "int4", 64, 32),
                self._spec("w_int4_odd", "int4", 63, 32),  # ceil(63/2)
                self._spec("out", "int32", 64, 256, writes=True),
            ]
        )

    def test_unused_input_zero_length_is_legal(self):
        from helion._compiler.qualcomm.hexagon_device import assert_marshaling

        # in2 unused -> logical length 0 on both sides is the declared contract
        assert_marshaling([self._spec("in2", "fp32", 0, 0)])

    def test_zero_output_length_fails_loud(self):
        from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError
        from helion._compiler.qualcomm.hexagon_device import assert_marshaling

        with self.assertRaises(DeviceDispatchError) as cm:
            assert_marshaling([self._spec("out", "fp32", 64, 0, writes=True)])
        self.assertIn("silent zeros", str(cm.exception))

    def test_element_count_passed_as_bytes_fails_loud(self):
        from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError
        from helion._compiler.qualcomm.hexagon_device import assert_marshaling

        # 64 fp32 elements is 256 bytes; passing 64 is the element/byte confusion
        with self.assertRaises(DeviceDispatchError) as cm:
            assert_marshaling([self._spec("w", "fp32", 64, 64)])
        self.assertIn("ELEMENT count", str(cm.exception))

    def test_fp32_requires_multiple_of_4(self):
        from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError
        from helion._compiler.qualcomm.hexagon_device import assert_marshaling

        with self.assertRaises(DeviceDispatchError) as cm:
            assert_marshaling([self._spec("x", "fp32", 64, 254)])
        self.assertIn("multiple of 4", str(cm.exception))

    def test_fp16_requires_multiple_of_2(self):
        from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError
        from helion._compiler.qualcomm.hexagon_device import assert_marshaling

        with self.assertRaises(DeviceDispatchError) as cm:
            assert_marshaling([self._spec("x", "fp16", 64, 127)])
        self.assertIn("multiple of 2", str(cm.exception))

    def test_int8_allows_any_byte_count(self):
        from helion._compiler.qualcomm.hexagon_device import assert_marshaling

        assert_marshaling([self._spec("x", "int8", 33, 33)])

    def test_int4_wrong_nibble_packing_fails_loud(self):
        from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError
        from helion._compiler.qualcomm.hexagon_device import assert_marshaling

        # 64 int4 elements pack into 32 bytes, not 64
        with self.assertRaises(DeviceDispatchError):
            assert_marshaling([self._spec("w", "int4", 64, 64)])

    def test_unknown_dtype_fails_loud(self):
        from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError
        from helion._compiler.qualcomm.hexagon_device import assert_marshaling

        with self.assertRaises(DeviceDispatchError):
            assert_marshaling([self._spec("x", "bf16", 8, 16)])


class TestAbiVersion(unittest.TestCase):
    def test_matching_version_passes(self):
        from helion._compiler.qualcomm.device import abi
        from helion._compiler.qualcomm.hexagon_device import assert_abi_version

        assert_abi_version(abi.ABI_VERSION, abi.ABI_VERSION)

    def test_skew_fails_loud_before_dispatch(self):
        from helion._compiler.qualcomm.device import abi
        from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError
        from helion._compiler.qualcomm.hexagon_device import assert_abi_version

        with self.assertRaises(DeviceDispatchError) as cm:
            assert_abi_version(abi.ABI_VERSION, abi.ABI_VERSION + 1)
        self.assertEqual(cm.exception.returncode, abi.HEX_ERR_ABI_VERSION)

    def test_error_codes_are_positive(self):
        """FastRPC remaps a NEGATIVE method return value, so ABI codes must be
        positive. Measured on v73: -1 came back as 78 and -1001 as 512, i.e.
        every distinct error arrived as the same opaque number and the host
        could not tell them apart. Small positive values pass through unchanged
        (7 -> 7). This guards the fix from being undone."""
        from helion._compiler.qualcomm.device import abi

        for code, name in abi.ERROR_NAMES.items():
            self.assertGreater(code, 0, f"{name}: negative codes do not survive FastRPC")
            self.assertGreaterEqual(code, 1000, f"{name}: reserve <1000 for kernel status")

    def test_int4_ceil_rule(self):
        from helion._compiler.qualcomm.device import abi

        self.assertEqual(abi.wire_bytes_for("int4", 0), 0)
        self.assertEqual(abi.wire_bytes_for("int4", 1), 1)
        self.assertEqual(abi.wire_bytes_for("int4", 7), 4)
        self.assertEqual(abi.wire_bytes_for("int4", 8), 4)


class TestAbiArtifacts(unittest.TestCase):
    """The device-side artifacts must not drift from the Python ABI source."""

    def _device_dir(self):
        from pathlib import Path

        import helion._compiler.qualcomm.device as d

        return Path(d.__file__).parent

    def test_c_header_matches_python_source(self):
        # host and skel read their constants from one source; a hand-edit of the
        # header (or a bumped version left unrendered) fails here, not on board.
        from helion._compiler.qualcomm.device import abi

        checked_in = (self._device_dir() / "helion_hexagon_abi.h").read_text()
        self.assertEqual(checked_in, abi.render_c_header())

    def test_qaic_products_present(self):
        # qaic runs once per ABI version; its products are part of the build.
        for f in (
            "helion_hexagon.idl",
            "helion_hexagon.h",
            "helion_hexagon_skel.c",
            "helion_hexagon_stub.c",
            "skel_wrapper.c",
        ):
            self.assertTrue((self._device_dir() / f).is_file(), f)

    def test_idl_declares_octet_buffers_and_explicit_scalars(self):
        # ABI v1 rejects the prototype's float pseudo-byte convention and its
        # eps-carries-mode overload; both must stay gone.
        import re

        raw = (self._device_dir() / "helion_hexagon.idl").read_text()
        # assert on the declaration, not the prose: the file's header comment
        # legitimately *mentions* the rejected float convention.
        idl = re.sub(r"/\*.*?\*/", "", raw, flags=re.S)
        for buf in (
            "in sequence<octet> in0",
            "in sequence<octet> in1",
            "in sequence<octet> in2",
            "rout sequence<octet> out0",
        ):
            self.assertIn(buf, idl)
        self.assertNotIn("sequence<float>", idl)
        for scalar in ("abi_version", "mode", "in long M", "in float eps"):
            self.assertIn(scalar, idl)

    def test_cross_backend_never_falls_back_to_host(self):
        # a silent host g++ fallback would let a host-only result masquerade as
        # a board result; absent toolchain must fail loud instead.
        import os

        from helion._compiler.qualcomm.device.hexagon_cross import CrossCompileError
        from helion._compiler.qualcomm.device.hexagon_cross import CrossToolchain

        saved = os.environ.pop("HEXAGON_SDK_ROOT", None)
        try:
            with self.assertRaises(CrossCompileError):
                CrossToolchain.from_env()
        finally:
            if saved is not None:
                os.environ["HEXAGON_SDK_ROOT"] = saved

    def test_wrapper_checks_version_before_delegating(self):
        wrapper = (self._device_dir() / "skel_wrapper.c").read_text()
        self.assertIn("HELION_HEXAGON_ABI_VERSION", wrapper)
        self.assertIn("HEX_ERR_ABI_VERSION", wrapper)
        # the version gate must precede the kernel call, not follow it
        self.assertLess(
            wrapper.index("HEX_ERR_ABI_VERSION"),
            wrapper.index("return helion_kernel_entry"),
        )


@unittest.skipUnless(
    os.environ.get("HEXAGON_SDK_ROOT"), "needs HEXAGON_SDK_ROOT (cross toolchain)"
)
class TestCrossCompile(unittest.TestCase):
    """M4.1: the cross backend really cross-compiles, and refuses stale objects."""

    KERNEL = (
        "extern void helion_add_slow(float*, float*, float*, const int*);\n"
        "void helion_add_slow(float* in0, float* in1, float* out0, const int* pid){\n"
        "    int base = pid[0] * 32;\n"
        "    for (int i = 0; i < 32; ++i) out0[base+i] = in0[base+i] + in1[base+i];\n"
        "}\n"
    )
    ADAPTER = (
        '#include "helion_hexagon_abi.h"\n'
        "extern void helion_add_slow(float*, float*, float*, const int*);\n"
        "int helion_kernel_entry(int mode,int M,int N,int K,float eps,\n"
        "    const unsigned char* in0,int in0Len,const unsigned char* in1,int in1Len,\n"
        "    const unsigned char* in2,int in2Len,unsigned char* out0,int out0Len){\n"
        "    (void)mode;(void)N;(void)K;(void)eps;(void)in2;(void)in2Len;\n"
        "    if(in0Len < M*4 || in1Len < M*4) return HEX_ERR_IN_TOO_SHORT;\n"
        "    if(out0Len < M*4) return HEX_ERR_OUT_TOO_SHORT;\n"
        "    for(int p=0; p*32 < M; ++p){ int pid=p;\n"
        "        helion_add_slow((float*)in0,(float*)in1,(float*)out0,&pid); }\n"
        "    return HEX_OK;\n"
        "}\n"
    )

    def _build(self, sub):
        import tempfile
        from pathlib import Path

        from helion._compiler.qualcomm.device import hexagon_cross as hx

        w = Path(tempfile.mkdtemp(prefix=f"helion_m41_{sub}_"))
        return hx, w, hx.cross_compile_skel(self.KERNEL, self.ADAPTER, w)

    def test_produces_hexagon_dsp6_elf(self):
        hx, _w, res = self._build("elf")
        self.assertIn("DSP6", hx.assert_hexagon_elf(res.so_path))
        self.assertEqual(res.so_path.name, hx.SKEL_SO_NAME)

    def test_manifest_pins_the_build(self):
        hx, w, res = self._build("manifest")
        tc = hx.CrossToolchain.from_env()
        recorded = hx.assert_loadable(w, hx.build_fingerprint(self.KERNEL, self.ADAPTER, tc))
        for key in (
            "abi_version",
            "kernel_c_sha256",
            "wrapper_sha256",
            "compiler_version",
            "dsp_arch",
            "codegen_flags",
        ):
            self.assertIn(key, recorded)
        self.assertEqual(recorded["abi_version"], abi_mod().ABI_VERSION)

    def test_changed_kernel_source_refuses_to_load(self):
        # STALE gate 3: same .so on disk, different source -> refuse. A timestamp
        # cannot see this; the fingerprint can.
        hx, w, _res = self._build("stale")
        tc = hx.CrossToolchain.from_env()
        other = self.KERNEL.replace("+ in1", "- in1")
        with self.assertRaises(hx.CrossCompileError):
            hx.assert_loadable(w, hx.build_fingerprint(other, self.ADAPTER, tc))

    def test_broken_c_fails_loud_with_compiler_output(self):
        import tempfile
        from pathlib import Path

        from helion._compiler.qualcomm.device import hexagon_cross as hx

        w = Path(tempfile.mkdtemp(prefix="helion_m41_bad_"))
        with self.assertRaises(hx.CrossCompileError) as cm:
            hx.cross_compile_skel("void broken(void){ syntax error }\n", self.ADAPTER, w)
        self.assertIn("rc=", str(cm.exception))
        # gate 1: a failed build leaves nothing loadable behind
        self.assertFalse((w / hx.SKEL_SO_NAME).exists())


def abi_mod():
    from helion._compiler.qualcomm.device import abi

    return abi


@unittest.skipUnless(
    os.environ.get("HEXAGON_SDK_ROOT") and os.environ.get("HELION_HEXAGON_NDK"),
    "needs HEXAGON_SDK_ROOT + HELION_HEXAGON_NDK (ARM64 runner toolchain)",
)
class TestRunnerBuild(unittest.TestCase):
    """M4.2: the fixed ARM64 runner is built once per ABI and is stale-proof."""

    def test_builds_aarch64_and_pins_manifest(self):
        import tempfile
        from pathlib import Path

        from helion._compiler.qualcomm.device import hexagon_runner as hr

        w = Path(tempfile.mkdtemp(prefix="helion_m42_"))
        b = hr.build_runner(w)
        self.assertIn("AArch64", hr.assert_aarch64_elf(b.path))
        tc = hr.NdkToolchain.from_env()
        rec = hr.assert_runner_loadable(w, hr.runner_fingerprint(tc, Path(os.environ["HEXAGON_SDK_ROOT"])))
        self.assertEqual(rec["abi_version"], abi_mod().ABI_VERSION)
        # the device has no libc++_shared.so, so the runner must be statically linked
        self.assertIn("-static-libstdc++", rec["ldflags"])

    def test_missing_ndk_fails_loud(self):
        from helion._compiler.qualcomm.device.hexagon_cross import CrossCompileError
        from helion._compiler.qualcomm.device.hexagon_runner import NdkToolchain

        saved = os.environ.pop("HELION_HEXAGON_NDK", None)
        try:
            with self.assertRaises(CrossCompileError):
                NdkToolchain.from_env()
        finally:
            if saved is not None:
                os.environ["HELION_HEXAGON_NDK"] = saved
