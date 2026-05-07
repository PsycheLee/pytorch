import os
import subprocess
import sys

from torch_npu.testing.common_utils import SupportedDevices
from torch_npu.testing.testcase import TestCase, run_tests


class TestInfNanMode(TestCase):

    @SupportedDevices(['Ascend950'])
    def test_inf_nan_always_enabled_on_a5(self):
        import torch_npu.npu.utils as utils
        self.assertTrue(utils.is_support_inf_nan())

    @SupportedDevices(['Ascend950'])
    def test_env_vars_ignored_on_a5(self):
        code = (
            "import torch_npu.npu.utils as utils;"
            "assert utils.is_support_inf_nan(), "
            "'INF_NAN_MODE_ENABLE=0 should be ignored on Ascend950'"
        )
        env = os.environ.copy()
        env['INF_NAN_MODE_ENABLE'] = '0'
        result = subprocess.run(
            [sys.executable, '-c', code],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0,
            f"INF_NAN_MODE_ENABLE=0 should be ignored on A5.\nstdout: {result.stdout}\nstderr: {result.stderr}")

        code = (
            "import torch_npu.npu.utils as utils;"
            "assert utils.is_support_inf_nan(), "
            "'INF_NAN_MODE_FORCE_DISABLE=1 should be ignored on Ascend950'"
        )
        env = os.environ.copy()
        env['INF_NAN_MODE_FORCE_DISABLE'] = '1'
        result = subprocess.run(
            [sys.executable, '-c', code],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0,
            f"INF_NAN_MODE_FORCE_DISABLE=1 should be ignored on A5.\nstdout: {result.stdout}\nstderr: {result.stderr}")


if __name__ == "__main__":
    run_tests()
