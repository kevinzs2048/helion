"""M4: device-dispatch orchestration -- rc fail-loud + env-path resolution,
unit-testable without a device (the mechanism itself was board-validated)."""

from __future__ import annotations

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
    """The marshaling-layer assert (Nth-recurrence unit/length pit structural fix)."""

    def _spec(self, name, fu, kb, writes=False):
        from helion._compiler.qualcomm.hexagon_device import MarshalSpec
        return MarshalSpec(name=name, float_units=fu, kernel_bytes=kb, writes=writes)

    def test_matching_lengths_pass(self):
        from helion._compiler.qualcomm.hexagon_device import assert_marshaling
        # act 1x256 u8 = 256B = 64 float-units; out 1x64 i32 = 256B = 64 units
        assert_marshaling([
            self._spec("act", 64, 256),
            self._spec("out", 64, 256, writes=True),
        ])

    def test_zero_output_length_fails_loud(self):
        from helion._compiler.qualcomm.hexagon_device import assert_marshaling
        from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError
        # the exact pit hit last night: out marshaled at 0 units -> silent zeros
        with self.assertRaises(DeviceDispatchError) as cm:
            assert_marshaling([self._spec("out", 0, 256, writes=True)])
        self.assertIn("silent zeros", str(cm.exception))

    def test_wrong_unit_fails_loud(self):
        from helion._compiler.qualcomm.hexagon_device import assert_marshaling
        from helion._compiler.qualcomm.hexagon_device import DeviceDispatchError
        # passing byte length where float-units expected (256 vs 64)
        with self.assertRaises(DeviceDispatchError):
            assert_marshaling([self._spec("w", 256, 256)])
