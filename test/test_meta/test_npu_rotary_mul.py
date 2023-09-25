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
            embedding = torch.randn(2, 8192, 5, 125, dtype=torch.float16).npu()
            cosine = torch.randn(1, 8192, 1, 128, dtype=torch.float16).npu()
            sine = torch.randn(1, 8192, 1, 128, dtype=torch.float16).npu()
            embedding.requires_grad = True
            cosine.requires_grad = True
            sine.requires_grad = True
            ret = torch.ops.npu.npu_rotary_mul(embedding, cosine, sine)

            print("embedding.shape: ", embedding.shape)
            print("ret.shape: ", ret.shape)
            self.assertEqual(embedding.shape == ret.shape)

if __name__ == "__main__":
    run_tests()
