from typing import Any, Dict, List, Tuple, Union
import functools
import math
import numpy as np
from torch._functorch.aot_autograd import aot_module_simplified

import torch
from torch.library import Library, impl
from torch._subclasses.fake_tensor import FakeTensorMode

import meta
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests

fake_mode = FakeTensorMode()


class TestNpuRotaryMul(TestCase):
    def test_scatter_update(self):
        with fake_mode:
            src = torch.randn(1, 4, 4096, 256, dtype=torch.float16).npu()
            indices = torch.randint(src.shape[2], (src.shape[0],)).to(torch.int64).npu()
            source = torch.randn(1, 4, 1, 256, dtype=torch.float16).npu()
            src.requires_grad = True
            source.requires_grad = True
            ret = torch.ops.npu.npu_rotary_mul(src, indices, source)

            print("src.shape: ", src.shape)
            print("ret.shape: ", ret.shape)
            self.assertEqual(src.shape == ret.shape)

if __name__ == "__main__":
    run_tests()
