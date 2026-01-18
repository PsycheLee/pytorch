import torch
import torch_npu

B, N, S, D = (1, 12, 4096, 8)


def foo_with_permute_reshape(a, b, c):
    y = a + b
    y = y.permute(2, 0, 1, 3)
    y = y.reshape(S, B, N * D)
    y = c + y
    return y

input1, input2 = [torch.randn(1, 12, 4096, 8, requires_grad=False, dtype=torch.float32, device="npu") for _ in range(2)]
input3 = torch.randn(4096, 1, 96, requires_grad=False, dtype=torch.float32, device="npu")

c_foo_with_permute_reshape = torch.compile(foo_with_permute_reshape, backend="inductor")

compile_r = c_foo_with_permute_reshape(input1, input2, input3)
eager_r = foo_with_permute_reshape(input1, input2, input3)
torch.testing.assert_close(compile_r, eager_r)
