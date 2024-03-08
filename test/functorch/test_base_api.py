import torch
from torch.func import grad, vmap, vjp, jvp, jacrev, jacfwd, hessian
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu


class TestBaseApi(TestCase):
    def test_grad(self):
        x = torch.randn([]).npu()
        cos_x = grad(lambda x: torch.sin(x))(x)
        self.assertEqual(cos_x, x.cos())

        # Second-order gradients
        neg_sin_x = grad(grad(lambda x: torch.sin(x)))(x)
        self.assertEqual(neg_sin_x, -x.sin())

    def test_vmap(self):
        batch_size, feature_size = 3, 5
        weights = torch.randn(feature_size, requires_grad=True).npu()

        def model(feature_vec):
            # Very simple linear model with activation
            if feature_vec.dim() != 1:
                raise AssertionError("feature_vec.dim() need equal 1.")
            return feature_vec.dot(weights).relu()

        examples = torch.randn(batch_size, feature_size).npu()
        result = vmap(model)(examples)
        self.assertEqual(result[0], examples[0].dot(weights).relu())

    def test_grad_and_vmap(self):
        batch_size, feature_size = 3, 5

        def model(weights, feature_vec):
            # Very simple linear model with activation
            if feature_vec.dim() != 1:
                raise AssertionError("feature_vec.dim() need equal 1.")
            return feature_vec.dot(weights).relu()

        def compute_loss(weights, example, target):
            y = model(weights, example)
            return ((y - target) ** 2).mean()  # MSELoss

        weights = torch.randn(feature_size, requires_grad=True).npu()
        examples = torch.randn(batch_size, feature_size).npu()
        targets = torch.randn(batch_size).npu()
        inputs = (weights, examples, targets)
        grad_weight_per_example = vmap(grad(compute_loss), in_dims=(None, 0, 0))(*inputs)

    def test_vjp(self):
        inputs = torch.randn(3).npu()
        func = torch.sin
        cotangents = (torch.randn(3).npu(), )

        outputs, vjp_fn = vjp(func, inputs)
        vjps = vjp_fn(*cotangents)

    def test_jvp(self):
        x = torch.randn(5).npu()
        y = torch.randn(5).npu()

        def f(x, y):
            return x * y

        _, out_tangent = jvp(f, (x, y), (torch.ones(5).npu(), torch.ones(5).npu()))
        self.assertEqual(out_tangent, x + y)

    def test_jacrev(self):
        x = torch.randn(5).npu()
        jacobian = jacrev(torch.sin)(x)
        expected = torch.diag(torch.cos(x))
        self.assertEqual(jacobian, expected)

        x = torch.randn(64, 5).npu()
        jacobian = vmap(jacrev(torch.sin))(x)
        self.assertEqual(jacobian.shape, (64, 5, 5))

    def test_jacfwd(self):
        x = torch.randn(5).npu()
        jacobian = jacfwd(torch.sin)(x)
        expected = torch.diag(torch.cos(x))
        self.assertEqual(jacobian, expected)

    def test_hessian(self):
        def f(x):
            return x.sin().sum()

        x = torch.randn(5).npu()
        hessian0 = jacrev(jacrev(f))(x)
        hessian1 = jacfwd(jacrev(f))(x)
        hess = hessian(f)(x)

        self.assertEqual(hessian0, hessian1)
        self.assertEqual(hessian1, hess)


if __name__ == "__main__":
    run_tests()
