import unittest
from itertools import chain

import torch
import torch.nn as nn
import torch_npu

from torch_npu.testing.common_utils import SupportedDevices
from torch_npu.testing.testcase import TestCase, run_tests

from torch_npu._C import (
    notifyNPUGraphPlaceholdersBegin,
    notifyNPUGraphPlaceholdersEnd,
    enableAliasPrediction,
    disableAliasPrediction,
    copyTensorArgs,
)


callback_stream = torch.npu.Stream()


def callback_add(params):
    global callback_stream
    with torch.npu.stream(callback_stream):
        x, y, result = params
        result.copy_(x + y)


class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()
        self.result = torch.rand([5, 5]).npu()

    def forward(self, graph, x, y):
        call_params = [torch.matmul(x, y), torch.matmul(x, y), self.result]
        for _ in range(10000):
            torch_npu.npu._launch_host_func(torch.npu.current_stream(), callback_add, call_params)
        return self.result


class NPUGraphAliasPredictionCtx():
    def __init__(self, allocate_placeholder: bool = False):
        self.allocate_placeholder = allocate_placeholder

    def __enter__(self):
        enableAliasPrediction()
        if self.allocate_placeholder:
            notifyNPUGraphPlaceholdersBegin()
    
    def __exit__(self, *args):
        if self.allocate_placeholder:
            notifyNPUGraphPlaceholdersEnd()
        disableAliasPrediction()


class TestAclgraphUpdate(TestCase):

    @SupportedDevices(['Ascend910B'])
    def test_basic_with_alias_prediction(self):
        torch.npu.set_device(0)
        query = torch.randn(10, dtype=torch.float16, device="npu")
        key = torch.randn(10, dtype=torch.float16, device="npu")
        value = torch.randn(10, dtype=torch.float16, device="npu")
        with NPUGraphAliasPredictionCtx(True):
            query_placeholder = torch.zeros_like(query)
            key_placeholder = torch.zeros_like(key)
            value_placeholder = torch.zeros_like(value)

        g = torch.npu.NPUGraph()
        output = None

        with torch.npu.graph(g):
            output = query_placeholder * key_placeholder + value_placeholder

        # Warm up
        g.replay()

        for i in range(10):
            # Allocate new memory
            with NPUGraphAliasPredictionCtx():
                query = torch.randn(10, dtype=torch.float16, device="npu")
                key = torch.randn(10, dtype=torch.float16, device="npu")
                value = torch.randn(10, dtype=torch.float16, device="npu")

            # Validation result
            res_src = query * key + value

            # Replay prepare
            copyTensorArgs(query_placeholder, query)
            copyTensorArgs(key_placeholder, key)
            copyTensorArgs(value_placeholder, value)

            g.replay()
            if i:
                self.assertEqual(query.data_ptr(), query_placeholder.data_ptr())
                self.assertEqual(key.data_ptr(), key_placeholder.data_ptr())
                self.assertEqual(value.data_ptr(), value_placeholder.data_ptr())
            self.assertEqual(output.cpu(), res_src.cpu())

    @SupportedDevices(['Ascend910B'])
    def test_ifa_with_alias_prediction(self):
        torch.npu.set_device(0)
        length = [29]
        length_new = [100]
        scale = 1 / 0.0078125
        query = torch.randn(1, 32, 1, 128, dtype=torch.float16, device="npu")
        key = torch.randn(1, 32, 1, 128, dtype=torch.float16, device="npu")
        value = torch.randn(1, 32, 1, 128, dtype=torch.float16, device="npu")
        with NPUGraphAliasPredictionCtx(True):
            query_placeholder = torch.empty_like(query)
            key_placeholder = torch.empty_like(key)
            value_placeholder = torch.empty_like(value)

        g = torch.npu.NPUGraph()
        output = None

        with torch.npu.graph(g):
            output, _ = torch_npu.npu_fused_infer_attention_score(
                query_placeholder, key_placeholder, value_placeholder, num_heads=32, input_layout="BNSD", scale=scale,
                pre_tokens=65535, next_tokens=65535, softmax_lse_flag=False, actual_seq_lengths=length_new)

        # Warm up
        g.replay()

        for i in range(10):
            # Allocate new memory
            with NPUGraphAliasPredictionCtx():
                query = torch.randn(1, 32, 1, 128, dtype=torch.float16, device="npu")
                key = torch.randn(1, 32, 1, 128, dtype=torch.float16, device="npu")
                value = torch.randn(1, 32, 1, 128, dtype=torch.float16, device="npu")

            # Validation result
            res_src, _ = torch_npu.npu_fused_infer_attention_score(
                query, key, value, num_heads=32, input_layout="BNSD", scale=scale, pre_tokens=65535,
                next_tokens=65535, softmax_lse_flag=False, actual_seq_lengths=length_new)

            # Replay prepare
            copyTensorArgs(query_placeholder, query)
            copyTensorArgs(key_placeholder, key)
            copyTensorArgs(value_placeholder, value)

            g.replay()
            if i:
                self.assertEqual(query.data_ptr(), query_placeholder.data_ptr())
                self.assertEqual(key.data_ptr(), key_placeholder.data_ptr())
                self.assertEqual(value.data_ptr(), value_placeholder.data_ptr())
            self.assertEqual(output.cpu(), res_src.cpu())

    @SupportedDevices(['Ascend910B'])
    def test_launch_host_with_alias_prediction(self):
        torch_npu.npu.set_compile_mode(jit_compile=False)
        torch_npu.npu.set_device(0)

        capture_stream = torch_npu.npu.Stream()
        g = torch_npu.npu.NPUGraph()
        
        torch_npu.npu._subscribe_report(capture_stream)
        with NPUGraphAliasPredictionCtx(True):
            a = torch.randn([5, 5]).npu()
            b = torch.randn([5, 5]).npu()
        model = MyModel()
        output = None
        with torch_npu.npu.stream(capture_stream):
            with torch_npu.npu.graph(g, stream=capture_stream):
                output = model.forward(g, a, b)

            torch.npu.synchronize()
            for _ in range(5):
                # New input
                with NPUGraphAliasPredictionCtx():
                    new_a = torch.randn([5, 5]).npu()
                    new_b = torch.randn([5, 5]).npu()

                # Repaly prepare
                copyTensorArgs(a, new_a)
                copyTensorArgs(b, new_b)

                g.replay()
                torch.npu.synchronize()
                
                # Validation result
                res_src = torch.matmul(new_a, new_b) + torch.matmul(new_a, new_b)
                self.assertEqual(output.cpu(), res_src.cpu())
        torch_npu.npu._unsubscribe_report(capture_stream)

if __name__ == "__main__":
    run_tests()
