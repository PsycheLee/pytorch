import warnings

import numpy as np
import torch
import torch_npu._C

from torch_npu.testing.testcase import TestCase, run_tests
from unittest.mock import patch


class TestMudule(TestCase):

    def test_syncbn_forward_valid_npu_input_training(self):
        module = torch.nn.SyncBatchNorm(10).npu()
        input_tensor = torch.randn(5, 10, 3, 3).npu()

        with patch('torch.distributed.is_available', return_value=False):
            with patch('torch.distributed.is_initialized', return_value=False):
                result = module(input_tensor)
                self.assertIsInstance(result, torch.Tensor)

    def test_cast_weight_method(self):
        module = torch.nn.Linear(10, 5)
        with patch('torch_npu.npu.is_available', return_value=True):
            with patch('torch.npu.get_mm_bmm_format_nd', return_value=False):
                with patch('torch.npu.is_jit_compile_false', return_value=False):
                    with patch('torch_npu.npu_format_cast', side_effect=lambda x, y: x):
                        module.cast_weight(torch.device("npu"))

    def test_npu_method_with_npu_available(self):
        module = torch.nn.Linear(10, 5)
        with patch('torch_npu.npu.is_available', return_value=True):
            result = module.npu()
            self.assertEqual(result, module)

    def test_syncbn_forward_invalid_input(self):
        sync_bn = torch.nn.SyncBatchNorm(10)
        input_tensor = torch.randn(5, 10, 3, 3)

        with self.assertRaises(ValueError) as context:
            sync_bn(input_tensor)

        self.assertIn("SyncBatchNorm expected input tensor to be on NPU or GPU", str(context.exception))

    def test_cast_weight(self):
        linear_module = torch.nn.Linear(10, 5)
        conv2d_module = torch.nn.Conv2d(3, 16, 3)
        batch_norm_module = torch.nn.BatchNorm2d(16)

        device = torch.device("npu")

        linear_module.cast_weight(device)
        conv2d_module.cast_weight(device)
        batch_norm_module.cast_weight(device)

        self.assertIsNotNone(linear_module.weight)
        self.assertIsNotNone(conv2d_module.weight)
        self.assertIsNotNone(batch_norm_module.weight)

    def test_to_complex_dtype(self):
        module = torch.nn.Linear(10, 5)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = module.to(dtype=torch.complex64)
            self.assertTrue(len(w) > 0)
            self.assertTrue("Complex modules are a new feature" in str(w[0].message))
            self.assertEqual(result, module)

    def test_npu_not_available(self):
        with patch('torch_npu.npu.is_available') as mock_is_available:
            mock_is_available.return_value = False
            module = torch.nn.Linear(10, 5)
            result = module.npu()
            self.assertEqual(result, module)

    def test_cast_weght_batchnorm2d_format_casting(self):
        module = torch.nn.BatchNorm2d(16)

        with patch('torch_npu.npu.is_available', return_value=True):
            with patch('toch.npu.get_mm_bmm_format_nd', return_value=False):
                with patch('torch.npu.is_jit_compile_false', return_value=False):
                    with patch('torch.npu.format_cast', side_effect=lambda x, y: x):
                        module.cast_weight(torch.device("npu"))

    def test_lstm_forward_packed_sequence_batch_sizes_mismatch(self):
        module = torch.nn.LSTM(10, 20, batch_first=True)
        input_data = torch.randn(5, 3, 10)
        input_lengths = [3, 3, 2, 2, 1]
        packed_input = torch.nn.utils.rnn.pack_padded_sequence(input_data, input_lengths, batch_first=True,
                                                               enforce_sorted=True)

        output, (hidden, cell) = module(packed_input)
        self.assertIsInstance(output, torch.nn.utils.rnn.PackedSequence)
        self.assertIsInstance(hidden, torch.Tensor)
        self.assertIsInstance(cell, torch.Tensor)

    def test_syncbn_forward_eval_mode_no_buffers(self):
        module = torch.nn.SyncBatchNorm(10).npu()
        input_tensor = torch.randn(5, 10, 3, 3).npu()

        with patch('torch.distributed.is_available', return_value=False):
            with patch('torch.distributed.is_initialized', return_value=False):
                module.eval()
                module.running_mean = None
                module.running_var = None
                result = module(input_tensor)
                self.assertIsInstance(result, torch.Tensor)

    def test_lstm_forward_batch_first_bidirectional(self):
        module = torch.nn.LSTM(10, 20, batch_first=True, bidirectional=True)
        input_data = torch.randn(5, 3, 10)
        output, (hidden, cell) = module(input_data)

        self.assertIsInstance(output, torch.Tensor)
        self.assertIsInstance(hidden, torch.Tensor)
        self.assertIsInstance(cell, torch.Tensor)

    def test_to_method_invalid_dtype(self):
        module = torch.nn.Linear(10, 5)

        with self.assertRaises(TypeError) as context:
            module.to(dtype=torch.int32)
        self.assertIn("nn.Module.to only accepts floating point or complex dtypes", str(context.exception))


if __name__ == '__main__':
    run_tests