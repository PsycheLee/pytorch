import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu


def cond_true_branch(x):
    return x * 2 + 1


def cond_false_branch(x):
    return x / 2 - 1


class TestHigherOrderCond(TestUtils):
    def op_calc(self, pred, x):
        return torch.ops.higher_order.cond(
            pred,
            cond_true_branch,
            cond_false_branch,
            [x],
        )

    @parametrize('shape', [(3,), (2, 4)])
    @parametrize('pred_value', [True, False])
    def test_pointwise_cases(self, shape, pred_value):
        npu_device = torch.device("npu")
        numel = 1
        for dim in shape:
            numel *= dim

        base = torch.arange(numel, dtype=torch.float32, device=npu_device) * 2
        input_element = base.reshape(shape)

        pred = torch.tensor(pred_value, dtype=torch.bool, device=npu_device)

        std_result = self.op_calc(pred, input_element)

        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_result = compiled_op_calc(pred, input_element)

        self.assertEqual(std_result, inductor_result)


instantiate_parametrized_tests(TestHigherOrderCond)

if __name__ == "__main__":
    run_tests()
