#!/usr/bin/env python3
# Owner(s): ["module: fx"]

import inspect

import torch
import torch.fx as fx
from torch.fx import _graph_pickler as graph_pickler
from torch.testing._internal.common_utils import TestCase, run_tests


def _is_npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


def _build_test_module(device: str) -> tuple[fx.GraphModule, torch.Tensor]:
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


def _graph_or_module_to_module(
    loaded_obj: object, original: fx.GraphModule
) -> torch.nn.Module:
    if isinstance(loaded_obj, fx.GraphModule):
        return loaded_obj.eval()
    if isinstance(loaded_obj, fx.Graph):
        rebuilt = fx.GraphModule(original, loaded_obj)
        return rebuilt.eval()
    return loaded_obj.eval()  # type: ignore[union-attr]


def _resolve_options_instance():
    option_cls = getattr(graph_pickler, "Option", None)
    options_cls = getattr(graph_pickler, "Options", None)
    cls = option_cls if option_cls is not None else options_cls
    if cls is None:
        return None

    signature = inspect.signature(cls)
    kwargs = {
        name: param.default
        for name, param in signature.parameters.items()
        if name != "self" and param.default is not inspect._empty
    }
    return cls(**kwargs)


class TestFxGraphPickler(TestCase):
    def test_graphpickler_dumps_and_loads_cpu(self):
        self.assertTrue(hasattr(graph_pickler, "GraphPickler"))
        self.assertTrue(hasattr(graph_pickler.GraphPickler, "dumps"))
        self.assertTrue(hasattr(graph_pickler.GraphPickler, "loads"))

        traced, x = _build_test_module("cpu")
        serialized = graph_pickler.GraphPickler.dumps(traced.graph)
        loaded_graph = graph_pickler.GraphPickler.loads(serialized)
        loaded_module = _graph_or_module_to_module(loaded_graph, traced)

        with torch.no_grad():
            expect = traced(x)
            actual = loaded_module(x)
        self.assertTrue(torch.allclose(expect, actual, atol=1e-5, rtol=1e-5))

    def test_graphpickler_dumps_and_loads_npu(self):
        if not _is_npu_available():
            self.skipTest("NPU not available")

        traced, x = _build_test_module("npu")
        serialized = graph_pickler.GraphPickler.dumps(traced.graph)
        loaded_graph = graph_pickler.GraphPickler.loads(serialized)
        loaded_module = _graph_or_module_to_module(loaded_graph, traced).to("npu")

        with torch.no_grad():
            expect = traced(x)
            actual = loaded_module(x)
        self.assertTrue(torch.allclose(expect, actual, atol=1e-5, rtol=1e-5))

    def test_graphpickler_options_api(self):
        options = _resolve_options_instance()
        if options is None:
            self.skipTest("Option/Options API not available")

        traced, _ = _build_test_module("cpu")
        dumps_signature = inspect.signature(graph_pickler.GraphPickler.dumps)

        if "options" in dumps_signature.parameters:
            serialized = graph_pickler.GraphPickler.dumps(traced.graph, options=options)
        else:
            serialized = graph_pickler.GraphPickler.dumps(traced.graph, options)

        self.assertIsInstance(serialized, (bytes, bytearray))


if __name__ == "__main__":
    run_tests()
