import os
import subprocess
import torch
from torch.testing._internal.common_utils import TestCase, run_tests
from torch.utils.checkpoint import checkpoint
import torch.distributed as dist
import torch.nn as nn
os.environ["ASCEND_LAUNCH_BLOCKING"] = '0'
import torch_npu


class TestMode(TestCase):

    def test_aclopCompile(self):
        def error_aclop():
            torch.npu.set_compile_mode(jit_compile=True)
            x1 = torch.randn(3).float().npu()
            x2 = torch.randn(1).long().npu()
            x3 = torch.randn(1).float().npu()
            y = torch.addcmul(x1, x2, x3)

        error_aclop()
        print("=========++++")
        # print(process.stdout.read())
        print("=====+++++")
        # print(process.stderr.read())
        # process.stderr.close()
        # process.stdout.close()
        # process.terminate()
        # process.wait()
        self.assertIn(
            "EZ9999",
            ""
        )


if __name__ == "__main__":
    run_tests()
