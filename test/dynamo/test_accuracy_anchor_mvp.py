import os
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.accuracy_anchor_mvp import AnchorAotEagerBackend, format_report


@contextmanager
def patch_env(**updates):
    old_values = {key: os.environ.get(key) for key in updates}
    os.environ.update({key: str(value) for key, value in updates.items()})
    try:
        yield
    finally:
        for key, old_value in old_values.items():
            if old_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_value


def get_test_device():
    device = os.environ.get("ANCHOR_MVP_DEVICE", "cpu")
    if device.startswith("npu"):
        import torch_npu  # noqa: F401

    return torch.device(device)


class TestAccuracyAnchorMVP(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()

    def tearDown(self):
        torch._dynamo.reset()

    def test_forward_anchor_survival_and_value_compare(self):
        device = get_test_device()

        def fn(x, y):
            a = x + y
            b = torch.relu(a)
            c = b * 2.0
            d = torch.sin(c)
            return d + b

        x = torch.randn(8, 16, device=device)
        y = torch.randn(8, 16, device=device)

        backend = AnchorAotEagerBackend(rtol=1e-4, atol=1e-5)
        compiled_fn = torch.compile(fn, backend=backend, fullgraph=True)

        expected = fn(x, y)
        actual = compiled_fn(x, y)

        self.assertTrue(torch.allclose(expected, actual, rtol=1e-4, atol=1e-5))
        self.assertIsNotNone(backend.last_report)

        report = backend.last_report
        print(format_report(report))

        self.assertGreater(report.stats.dynamo_anchor_count, 0)
        self.assertGreater(report.stats.survived_anchor_count, 0)
        self.assertGreater(len(report.comparisons), 0)
        self.assertEqual(report.failed, [])

    def test_training_boundary_with_forward_anchor_compare(self):
        device = get_test_device()

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(8, 4)

            def forward(self, x):
                y = self.linear(x)
                y = torch.relu(y)
                return (y * y).sum()

        eager_model = TinyModel().to(device)
        compiled_model = TinyModel().to(device)
        compiled_model.load_state_dict(eager_model.state_dict())

        x_eager = torch.randn(6, 8, device=device, requires_grad=True)
        x_compiled = x_eager.detach().clone().requires_grad_(True)

        eager_loss = eager_model(x_eager)
        eager_loss.backward()

        backend = AnchorAotEagerBackend(rtol=1e-4, atol=1e-5)
        compiled_forward = torch.compile(
            compiled_model, backend=backend, fullgraph=True
        )
        compiled_loss = compiled_forward(x_compiled)
        compiled_loss.backward()

        self.assertTrue(
            torch.allclose(eager_loss, compiled_loss, rtol=1e-4, atol=1e-5)
        )
        self.assertTrue(
            torch.allclose(x_eager.grad, x_compiled.grad, rtol=1e-4, atol=1e-5)
        )
        for eager_param, compiled_param in zip(
            eager_model.parameters(), compiled_model.parameters()
        ):
            self.assertTrue(
                torch.allclose(
                    eager_param.grad, compiled_param.grad, rtol=1e-4, atol=1e-5
                )
            )

        self.assertIsNotNone(backend.last_report)
        report = backend.last_report
        print(format_report(report))
        self.assertGreater(report.stats.dynamo_anchor_count, 0)
        self.assertGreater(report.stats.survived_anchor_count, 0)
        self.assertEqual(report.failed, [])

    def test_integrated_aot_eager_anchor_pipeline(self):
        device = get_test_device()

        from torch._dynamo.accuracy_anchor import get_last_report

        def fn(x, y):
            a = x + y
            b = torch.relu(a)
            c = torch.sin(b)
            return c * 3.0

        x = torch.randn(4, 8, device=device)
        y = torch.randn(4, 8, device=device)

        with patch_env(
            TORCH_COMPILE_ACCURACY_ANCHOR="1",
            TORCH_COMPILE_ACCURACY_ANCHOR_PRINT="0",
        ):
            compiled_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
            expected = fn(x, y)
            actual = compiled_fn(x, y)

        self.assertTrue(torch.allclose(expected, actual, rtol=1e-4, atol=1e-5))
        report = get_last_report()
        self.assertIsNotNone(report)
        print(format_report(report))
        self.assertGreater(report.stats.dynamo_anchor_count, 0)
        self.assertGreater(report.stats.survived_anchor_count, 0)
        self.assertGreater(len(report.comparisons), 0)
        self.assertEqual(report.failed, [])


if __name__ == "__main__":
    unittest.main()
