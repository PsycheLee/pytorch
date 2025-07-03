import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu


class TestPermute(TestUtils):
    _permute_dims = [
        (0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3), (0, 2, 3, 1),
        (0, 3, 1, 2), (0, 3, 2, 1), (1, 0, 2, 3), (1, 0, 3, 2),
        (1, 2, 0, 3), (1, 2, 3, 0), (1, 3, 0, 2), (1, 3, 2, 0),
        (2, 0, 1, 3), (2, 0, 3, 1), (2, 1, 0, 3), (2, 1, 3, 0),
        (2, 3, 0, 1), (2, 3, 1, 0), (3, 0, 1, 2), (3, 0, 2, 1),
        (3, 1, 0, 2), (3, 1, 2, 0), (3, 2, 0, 1), (3, 2, 1, 0),
    ]

    def op_calc(self, a, b, dim):
        a = a.permute(dim)
        b = b.permute(dim)
        y = a + b
        return y

    @parametrize('shape', [(8, 8, 512, 128)])
    @parametrize('dtype', ['float32', 'int32', 'float16', 'bfloat16', 'int64'])
    def test_view_cases(self, shape, dtype):
        a = self._generate_tensor(shape, dtype)
        b = self._generate_tensor(shape, dtype)

        for dim in self._permute_dims:
            std_permute = self.op_calc(a, b, dim)
            compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
            inductor_permute = compiled_op_calc(a, b, dim)

            self.assertEqual(std_permute, inductor_permute, atol=1e-3, rtol=1e-3)


    def foo(self, a, b, c, shape):
        y = a + b
        y = c + y.permute(shape)
        return y.clone()

    def deberta_permute(self, permute_2):
        permute_7: "f16[10, 4, 128, 255, 1, 1, 1, 1]" = torch.ops.aten.permute.default(permute_2, [0, 4, 6, 2, 7, 1, 3, 5])
        clone_3: "f16[10, 4, 128, 255, 1, 1, 1, 1]" = torch.ops.aten.clone.default(permute_7, memory_format=torch.contiguous_format)
        view_4: "f16[40, 128, 255]" = torch.ops.aten.view.default(clone_3, [40, 128, 255])
        return view_4

    def test_permute_deberta(self):
        permute_2 = torch.randn((10, 1, 255, 1, 4, 1, 128, 1), device='npu', dtype=torch.float16)
        eager_ret = deberta_permute(permute_2)
        compiled_func = torch.compile(deberta_permute, backend="inductor")
        inductor_ret = compiled_func(permute_2)
        self.assertEqual(eager_ret, inductor_ret, rtol=1e-3, atol=1e-3)

    base_shape = (8, 8, 512, 128)
    a, b = [torch.randn(base_shape, requires_grad=False, dtype=torch.float32, device="npu") for _ in range(2)]
    d = torch.randn(base_shape, requires_grad=False, dtype=torch.float32, device="npu")

    @parametrize('shape', [(2, 0, 1, 3), (1, 0, 2, 3), (1, 0, 2, 3), (0, 1, 3, 2), (3, 0, 1, 2), (0, 2, 1, 3)])
    def test_pointwise_cases(self, shape):
        c = self.d.permute(shape).contiguous()
        func = torch.compile(foo, backend="inductor")
        r = func(self.a, self.b, c, shape)
        r1 = foo(self.a, self.b, c, shape)
        self.assertEqual(r, r1, rtol=1e-3, atol=1e-3)


instantiate_parametrized_tests(TestPermute)

if __name__ == "__main__":
    run_tests()
