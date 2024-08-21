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
        # path = os.path.join(os.path.dirname(__file__), '_fault_mode_cases/error_aclopCompileAndExecute.py')
        process = subprocess.Popen(["python", os.path.join(os.path.dirname(__file__),
                                                           '_fault_mode_cases/error_aclopCompileAndExecute.py')],
                                   shell=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        message = process.stdout.read()
        print("=========++++")
        print(process.stdout.read())
        print("=====+++++")
        print(process.stderr.read())
        process.stderr.close()
        process.stdout.close()
        process.terminate()
        process.wait()
        self.assertIn(
            "EZ9999",
            message
        )


if __name__ == "__main__":
    run_tests()
