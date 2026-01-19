# Owner(s): ["module: nested tensor"]

import itertools
import functools
import unittest
import pickle
import io
import sys
import warnings
from collections import namedtuple, OrderedDict
from multiprocessing.reduction import ForkingPickler

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.testing._internal.common_utils import TestCase, parameterize
from torch.testing._internal.common_cuda import TEST_CUDA

import torch_npu
import torch_npu.testing

class TestNestedTensor(TestCase):
    @parameterize("batch_size", [2, 4])
    @parameterize("max_seq_len", [3, 5])
    @parameterize("vocab_size", [16, 32])
    def test_2d_nested_tensor(self, batch_size, max_seq_len, vocab_size):
        data = []
        nested_tensor_ref_list = []
        for i in range(batch_size):
            if max_seq_len == 0:
                length = 0
            else:
                length = torch.random.randint(1, max_seq_len)
            row = list(np.random.randint(low=0, high=vocab_size, size=(length,)))
            data.append(row)
            nested_tensor_ref_list.append(torch.tensor(row))
        nested_tensor = torch.nested.nested_tensor(data)
        nested_tensor_list = nested_tensor.unbind()
        for id in range(batch_size):
            self.assertEqual(nested_tensor_list[id], nested_tensor_ref_list[id].type(torch.int64))
    @parameterize("batch_size", [2, 4])
    @parameterize("max_seq_len", [3, 5])
    @parameterize("vocab_size", [16, 32])
    def test_3d_nested_tensor(self, batch_size, max_seq_len, vocab_size):
        data = []
        nested_tensor_ref_list = []
        for i in range(batch_size):
            if max_seq_len == 0:
                length = 0
            else:
                length = torch.random.randint(1, max_seq_len)
            row = list(np.random.randint(low=0, high=vocab_size, size=(length,)))
            row = [list(item * np.arange(max_seq_len)) for item in row]
            data.append(row)
            nested_tensor_ref_list.append(torch.tensor(row))
        nested_tensor = torch.nested.nested_tensor(data)
        nested_tensor_list = nested_tensor.unbind()
        for id in range(batch_size):
            self.assertEqual(nested_tensor_list[id], nested_tensor_ref_list[id].type(torch.int64))
    @parameterize("batch_size", [2, 4])
    @parameterize("max_seq_len", [3, 5])
    @parameterize("vocab_size", [16, 32])
    def test_3d_nested_tensor(self, batch_size, max_seq_len, vocab_size):
        data = []
        nested_tensor_ref_list = []
        for i in range(batch_size):
            if max_seq_len == 0:
                length = 0
            else:
                length = torch.random.randint(1, max_seq_len)
            row = list(np.random.randint(low=0, high=vocab_size, size=(length,)))
            row = [list(item * np.arange(max_seq_len)) for item in row]
            data.append(row)
            nested_tensor_ref_list.append(torch.tensor(row))
        nested_tensor = torch.nested.nested_tensor(data)
        nested_tensor_list = nested_tensor.unbind()
        for id in range(batch_size):
            self.assertEqual(nested_tensor_list[id], nested_tensor_ref_list[id].type(torch.float32))
    def _test_unbind_case(self, a, b):
        nt=torch.nested.nested_tensor([a, b], dtype=a.dtype)
        nt_list = nt.unbind()
        self.assertEqual(len(nt_list), 2)
        self.assertEqual(nt_list[0], a)
        self.assertEqual(nt_list[1], b)
    
    def test_unbind_case1(self):
        a=torch.tensor([[1, 2, 3], [4, 5, 6]])
        b=torch.tensor([[7, 8], [10, 11]])
        self._test_unbind_case(a, b)
    def test_unbind_case2(self):
        a=torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
        b=torch.tensor([[7, 8], [10, 11]], dtype=torch.float32)
        self._test_unbind_case(a, b)
    def test_unbind_case3(self):
        a=torch.tensor([[], []])
        b=torch.tensor([[], [], []])
        self._test_unbind_case(a, b)

    def test_default_options_nested_tensor(self):
        default_nested_tensor = torch.nested.nested_tensor(torch.tensor([]))
        default_tensor = torch.tensor([])
        self.assertEqual(default_nested_tensor.dtype, default_tensor.dtype)
        self.assertEqual(default_nested_tensor.device, default_tensor.device)
        self.assertEqual(default_nested_tensor.layout, default_tensor.layout)
        self.assertEqual(default_nested_tensor.dim, default_tensor.dim)
        self.assertEqual(default_nested_tensor.requires_grad, default_tensor.requires_grad)
        self.assertEqual(default_nested_tensor.grad, default_tensor.grad)
    
    def test_nested_tensor_size(self):
        nt=torch.nested.nested_tensor([torch.tensor([[1, 2, 3], [4, 5, 6]]), torch.tensor([[7, 8], [10, 11], [12, 13]])])
        self.assertEqual(nt.size(0), 2)
        self.assertRaise(RuntimeError,
        "Given dimension 1 is irregular and does not have a size", 
        lambda: nt.size(1),
        )

        nt=torch.nested.nested_tensor([2])
        self.assertEqual(nt.size(0), 1)

if __name__ == '__main__':
    run_tests()