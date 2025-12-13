import os
import io
import logging
import importlib

_BASELINE_GETENV = os.getenv
_BASELINE_ENVIRON_GET = os.environ.get

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests


def _reload_patch_module():
    os.getenv = _BASELINE_GETENV
    os.environ.get = _BASELINE_ENVIRON_GET

    from torch_npu.utils import patch_getenv
    return importlib.reload(patch_getenv)


class TestPatchGetenv(TestCase):
    def setUp(self):
        for k in ("TORCH_NPU_LOGS", "TORCH_LOGS", "FOO_TEST"):
            os.environ.pop(k, None)

        _reload_patch_module()

        self.logger = logging.getLogger("torch_npu.env")
        for h in list(self.logger.handlers):
            self.logger.removeHandler(h)
        self.logger.propagate = False

        self.buf = io.StringIO()
        self.h = logging.StreamHandler(self.buf)
        self.h.setLevel(logging.NOTSET)
        self.h.setFormatter(logging.Formatter("%(message)s"))
        self.logger.addHandler(self.h)

    def tearDown(self):
        os.getenv = _BASELINE_GETENV
        os.environ.get = _BASELINE_ENVIRON_GET

        for k in ("TORCH_NPU_LOGS", "TORCH_LOGS", "FOO_TEST"):
            os.environ.pop(k, None)

        self.logger.removeHandler(self.h)
        self.logger.propagate = True

    def test_no_env_log_when_not_enabled(self):
        try:
            import torch_npu._logging
        except Exception as e:
            self.skipTest(f"torch_npu._logging unavailable: {e}")

        os.environ["FOO_TEST"] = "bar"
        _ = os.getenv("FOO_TEST")
        _ = os.environ.get("FOO_TEST")

        out = self.buf.getvalue()
        self.assertNotEqual("[os.getenv]", out)
        self.assertNotEqual("[os.environ.get]", out)

    def test_env_log_when_enabled_env(self):
        os.environ["TORCH_NPU_LOGS"] = "env"
        try:
            import torch_npu._logging
        except Exception as e:
            self.skipTest(f"torch_npu._logging unavailable: {e}")

        os.environ["FOO_TEST"] = "bar"
        _ = os.getenv("FOO_TEST")

        out = self.buf.getvalue()
        self.assertIn("[os.getenv] FOO_TEST = bar", out)


if __name__ == "__main__":
    run_tests()
