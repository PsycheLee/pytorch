import unittest

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
import torch_npu
from torch._dynamo.trace_rules import lookup
from torch._dynamo.utils import is_rng_state_getter_or_setter
from torch._dynamo.variables import SkipFunctionVariable, TorchInGraphFunctionVariable


class TestNPURngStateTraceRules(torch._dynamo.test_case.TestCase):
    def test_npu_rng_state_trace_rules(self):
        self.assertIs(lookup(torch.npu.get_rng_state), SkipFunctionVariable)
        self.assertIs(lookup(torch.npu.set_rng_state), SkipFunctionVariable)
        self.assertIs(lookup(torch_npu.npu.get_rng_state), SkipFunctionVariable)
        self.assertIs(lookup(torch_npu.npu.set_rng_state), SkipFunctionVariable)

        self.assertIs(
            lookup(torch.npu._get_rng_state_offset), TorchInGraphFunctionVariable
        )
        self.assertIs(
            lookup(torch.npu._set_rng_state_offset), TorchInGraphFunctionVariable
        )
        self.assertIs(
            lookup(torch_npu.npu._get_rng_state_offset), TorchInGraphFunctionVariable
        )
        self.assertIs(
            lookup(torch_npu.npu._set_rng_state_offset), TorchInGraphFunctionVariable
        )

    def test_npu_rng_state_getter_setter_detection(self):
        self.assertTrue(is_rng_state_getter_or_setter(torch.npu.get_rng_state))
        self.assertTrue(is_rng_state_getter_or_setter(torch.npu.set_rng_state))
        self.assertTrue(is_rng_state_getter_or_setter(torch_npu.npu.get_rng_state))
        self.assertTrue(is_rng_state_getter_or_setter(torch_npu.npu.set_rng_state))
        self.assertFalse(
            is_rng_state_getter_or_setter(torch.npu._get_rng_state_offset)
        )

    @unittest.skipIf(not torch.npu.is_available(), "requires npu")
    def test_npu_get_set_rng_state_graph_breaks(self):
        def fn(x):
            state = torch.npu.get_rng_state()
            before = torch.rand_like(x)
            torch.npu.set_rng_state(state)
            after = torch.rand_like(x)
            return before, after

        x = torch.empty(16, device="npu")
        cnt = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(cnt)(fn)

        torch.npu.manual_seed(123)
        before, after = opt_fn(x)

        self.assertEqual(before, after)
        self.assertEqual(cnt.frame_count, 2)
        self.assertEqual(cnt.op_count, 2)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
