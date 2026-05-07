#!/usr/bin/env python3
# Owner(s): ["module: fx"]

import inspect

import torch
import torch.fx as fx
from torch.fx import _graph_pickler
from torch.testing._internal.common_utils import TestCase, run_tests


def _npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


def _build_traced_module(device: str) -> tuple[fx.GraphModule, torch.Tensor]:
    class SimpleModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.bn = torch.nn.BatchNorm2d(8)

        def forward(self, x):
            return torch.relu(self.bn(self.conv(x)))

    model = SimpleModel().eval().to(device)
    traced = fx.symbolic_trace(model)
    x = torch.randn(2, 3, 8, 8, device=device)
    return traced, x


def _to_executable_module(
    loaded_obj: object, root: fx.GraphModule, device: str
) -> torch.nn.Module:
    if isinstance(loaded_obj, fx.GraphModule):
        return loaded_obj.eval().to(device)
    if isinstance(loaded_obj, fx.Graph):
        return fx.GraphModule(root, loaded_obj).eval().to(device)
    return loaded_obj.eval().to(device)  # type: ignore[union-attr]


def _build_options():
    options_cls = getattr(_graph_pickler, "Options", None)
    if options_cls is None:
        return None

    signature = inspect.signature(options_cls)
    required = [
        name
        for name, param in signature.parameters.items()
        if name != "self" and param.default is inspect._empty
    ]
    if required:
        return None

    return options_cls()


class TestFxGraphPickler(TestCase):
    def test_graphpickler_dumps_loads_cpu(self):
        self.assertTrue(hasattr(_graph_pickler, "GraphPickler"))
        self.assertTrue(hasattr(_graph_pickler.GraphPickler, "dumps"))
        self.assertTrue(hasattr(_graph_pickler.GraphPickler, "loads"))

        traced, x = _build_traced_module("cpu")
        payload = _graph_pickler.GraphPickler.dumps(traced.graph)
        loaded = _graph_pickler.GraphPickler.loads(payload)
        loaded_module = _to_executable_module(loaded, traced, "cpu")

        with torch.no_grad():
            expected = traced(x)
            actual = loaded_module(x)
        self.assertTrue(torch.allclose(expected, actual, atol=1e-5, rtol=1e-5))

    def test_graphpickler_dumps_loads_npu(self):
        if not _npu_available():
            self.skipTest("NPU not available")

        traced, x = _build_traced_module("npu")
        payload = _graph_pickler.GraphPickler.dumps(traced.graph)
        loaded = _graph_pickler.GraphPickler.loads(payload)
        loaded_module = _to_executable_module(loaded, traced, "npu")

        with torch.no_grad():
            expected = traced(x)
            actual = loaded_module(x)
        self.assertTrue(torch.allclose(expected, actual, atol=1e-5, rtol=1e-5))

    def test_graphpickler_options(self):
        options = _build_options()
        if options is None:
            self.skipTest("torch.fx._graph_pickler.Options unavailable or requires args")

        traced, _ = _build_traced_module("cpu")
        dumps_signature = inspect.signature(_graph_pickler.GraphPickler.dumps)
        if "options" in dumps_signature.parameters:
            payload = _graph_pickler.GraphPickler.dumps(traced.graph, options=options)
        else:
            payload = _graph_pickler.GraphPickler.dumps(traced.graph, options)

        self.assertIsInstance(payload, (bytes, bytearray))
        loaded = _graph_pickler.GraphPickler.loads(payload)
        self.assertTrue(isinstance(loaded, (fx.Graph, fx.GraphModule)))


if __name__ == "__main__":
    run_tests()
