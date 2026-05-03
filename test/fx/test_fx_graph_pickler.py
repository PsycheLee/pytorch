#!/usr/bin/env python3
# Owner(s): ["module: fx"]
"""
Unified PyTorch GraphPickler NPU runner.

This script validates the following APIs across supported PyTorch versions:
  - torch.fx._graph_pickler.GraphPickler.dumps
  - torch.fx._graph_pickler.GraphPickler.loads
  - torch.fx._graph_pickler.Option / Options

The script selects the best available backend from:
  - torch.fx._graph_pickler
  - torch_npu.fx._graph_pickler
  - graphpickler_npu_adapter

It performs a round-trip serialization test on CPU and, when available, NPU.
"""

import inspect
import sys
import time
import traceback
from typing import Any

import torch
import torch.fx as fx
from torch.testing._internal.common_utils import TestCase


class GraphPicklerBackend:
    def __init__(self):
        self.backend_name = None
        self.module = None
        self.GraphPickler = None
        self.OptionClass = None
        self.OptionsClass = None
        self.load_signature = None
        self._init_backend()

    def _init_backend(self):
        candidates = [
            ("torch.fx._graph_pickler", self._import_torch_fx_graph_pickler),
            ("torch_npu.fx._graph_pickler", self._import_torch_npu_fx_graph_pickler),
            ("graphpickler_npu_adapter", self._import_adapter),
        ]

        last_error = None
        for name, importer in candidates:
            try:
                importer()
                self.backend_name = name
                self.load_signature = self._get_load_signature()
                return
            except Exception as exc:
                last_error = exc
                continue

        raise ImportError(
            f"No available GraphPickler backend found, last error: {last_error}"
        )

    def _import_torch_fx_graph_pickler(self):
        from torch.fx import _graph_pickler as backend

        if not hasattr(backend, "GraphPickler"):
            raise ImportError("torch.fx._graph_pickler does not expose GraphPickler")

        self.module = backend
        self.GraphPickler = backend.GraphPickler
        self.OptionClass = getattr(backend, "Option", None)
        self.OptionsClass = getattr(backend, "Options", None)

    def _import_torch_npu_fx_graph_pickler(self):
        import torch_npu.fx._graph_pickler as backend

        if not hasattr(backend, "GraphPickler"):
            raise ImportError(
                "torch_npu.fx._graph_pickler does not expose GraphPickler"
            )

        self.module = backend
        self.GraphPickler = backend.GraphPickler
        self.OptionClass = getattr(backend, "Option", None)
        self.OptionsClass = getattr(backend, "Options", None)

    def _import_adapter(self):
        import graphpickler_npu_adapter as backend

        if not hasattr(backend, "GraphPickler"):
            raise ImportError("graphpickler_npu_adapter does not expose GraphPickler")

        self.module = backend
        self.GraphPickler = backend.GraphPickler
        self.OptionClass = getattr(backend, "Option", None)
        self.OptionsClass = getattr(backend, "Options", None)

    def _get_load_signature(self):
        try:
            return inspect.signature(self.GraphPickler.loads)
        except Exception:
            return None

    def has_option(self) -> bool:
        return self.OptionClass is not None or self.OptionsClass is not None

    def get_option_class_name(self) -> str:
        if self.OptionClass is not None:
            return "Option"
        if self.OptionsClass is not None:
            return "Options"
        return "None"

    def create_options(self):
        if self.OptionClass is not None:
            try:
                return self.OptionClass()
            except Exception:
                return self.OptionClass

        if self.OptionsClass is not None:
            try:
                return self.OptionsClass()
            except Exception:
                for kwargs in [
                    {"preserve_module_stack": False},
                    {"verify_npu_compatibility": True},
                    {"preserve_device_info": True},
                ]:
                    try:
                        return self.OptionsClass(**kwargs)
                    except Exception:
                        continue

        return None

    def dumps(self, obj: Any, options: Any | None = None) -> bytes:
        targets = [obj]
        if hasattr(obj, "graph"):
            targets.append(obj.graph)

        last_error = None
        for target in targets:
            try:
                if options is None:
                    return self.GraphPickler.dumps(target)
                try:
                    return self.GraphPickler.dumps(target, options=options)
                except TypeError:
                    return self.GraphPickler.dumps(target, options)
            except Exception as exc:
                last_error = exc
                continue

        raise (
            last_error
            if last_error is not None
            else RuntimeError("GraphPickler.dumps failed")
        )

    def loads(self, data: bytes) -> Any:
        if self.load_signature is not None:
            params = list(self.load_signature.parameters.keys())
            if "fake_mode" in params:
                fake_mode = self._build_fake_mode()
                if fake_mode is not None:
                    try:
                        return self.GraphPickler.loads(data, fake_mode=fake_mode)
                    except TypeError:
                        pass
            if "options" in params:
                opts = self.create_options()
                if opts is not None:
                    try:
                        return self.GraphPickler.loads(data, options=opts)
                    except Exception:
                        pass

        try:
            return self.GraphPickler.loads(data)
        except TypeError as err:
            fake_mode = self._build_fake_mode()
            if fake_mode is not None:
                return self.GraphPickler.loads(data, fake_mode=fake_mode)
            raise err

    def _build_fake_mode(self):
        try:
            from torch._subclasses.fake_tensor import FakeTensorMode

            return FakeTensorMode()
        except Exception:
            return None

    def describe(self) -> str:
        return (
            f"backend={self.backend_name}, option_class={self.get_option_class_name()}"
        )


def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def check_environment() -> tuple[bool, bool, int]:
    print_header("Environment Check")
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")

    npu_available = False
    npu_count = 0
    if hasattr(torch, "npu"):
        try:
            npu_available = torch.npu.is_available()
            npu_count = torch.npu.device_count() if npu_available else 0
            print(f"NPU available: {npu_available} (device count: {npu_count})")
        except Exception as exc:
            print(f"NPU detection failed: {exc}")
    else:
        print("NPU unavailable: torch.npu not found")

    try:
        import torch_npu

        print(f"torch_npu: {torch_npu.__version__}")
    except Exception:
        print("torch_npu unavailable or not installed")

    return True, npu_available, npu_count


def verify_api_backend(backend: GraphPicklerBackend) -> bool:
    print_header("GraphPickler API Validation")
    print(f"Using backend: {backend.describe()}")

    if backend.GraphPickler is None:
        print("GraphPickler class missing")
        return False

    dump_ok = hasattr(backend.GraphPickler, "dumps")
    load_ok = hasattr(backend.GraphPickler, "loads")
    print(f"  GraphPickler.dumps available: {dump_ok}")
    print(f"  GraphPickler.loads available: {load_ok}")

    if not dump_ok or not load_ok:
        return False

    if backend.has_option():
        print(f"  {backend.get_option_class_name()} available")
    else:
        print("  Option/Options unavailable")

    return dump_ok and load_ok


def build_test_graph(device: str = "cpu") -> tuple[Any, torch.Tensor, Any]:
    class SimpleModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 16, 3, padding=1)
            self.bn = torch.nn.BatchNorm2d(16)

        def forward(self, x):
            return torch.relu(self.bn(self.conv(x)))

    model = SimpleModel()
    model.eval()
    if device != "cpu":
        model = model.to(device)

    input_tensor = torch.randn(1, 3, 32, 32, device=device)
    traced = fx.symbolic_trace(model)
    return traced, input_tensor, model


def safe_graph_module(
    graph_or_module: Any, root_module: torch.nn.Module
) -> torch.nn.Module:
    if isinstance(graph_or_module, (fx.GraphModule, torch.nn.Module)):
        loaded_module = graph_or_module
    else:
        try:
            loaded_module = fx.GraphModule(root_module, graph_or_module)
        except Exception:
            loaded_module = fx.GraphModule(root_module, graph_or_module, strict=False)

    if hasattr(loaded_module, "recompile"):
        try:
            loaded_module.recompile()
        except Exception:
            pass

    if isinstance(loaded_module, torch.nn.Module):
        loaded_module.eval()

    return loaded_module


def run_roundtrip_test(backend: GraphPicklerBackend, device: str = "cpu") -> bool:
    print_header(f"{device.upper()} round-trip test")
    traced, input_tensor, model = build_test_graph(device)
    print(f"  traced graph nodes: {len(list(traced.graph.nodes))}")

    try:
        start = time.time()
        pickled = backend.dumps(traced, None)
        elapsed = (time.time() - start) * 1000
        print(f"  dumps success, size: {len(pickled)} bytes, elapsed: {elapsed:.1f} ms")
    except Exception as exc:
        print(f"  dumps failed: {exc}")
        traceback.print_exc()
        return False

    try:
        start = time.time()
        loaded_obj = backend.loads(pickled)
        elapsed = (time.time() - start) * 1000
        loaded_nodes = None
        if hasattr(loaded_obj, "graph"):
            loaded_nodes = len(list(loaded_obj.graph.nodes))
        elif isinstance(loaded_obj, fx.Graph):
            loaded_nodes = len(list(loaded_obj.nodes))
        print(
            f"  loads success, nodes: {loaded_nodes if loaded_nodes is not None else '?'}, elapsed: {elapsed:.1f} ms"
        )
    except Exception as exc:
        print(f"  loads failed: {exc}")
        traceback.print_exc()
        return False

    try:
        loaded_module = safe_graph_module(loaded_obj, model)
        if device != "cpu" and isinstance(loaded_module, torch.nn.Module):
            loaded_module = loaded_module.to(device)

        with torch.no_grad():
            original = traced(input_tensor)
            loaded = loaded_module(input_tensor)

        if torch.allclose(original, loaded, atol=1e-5):
            print("  output match: PASS")
            return True
        diff = (original - loaded).abs().max().item()
        print(f"  output match: FAIL, max diff: {diff}")
        return False
    except Exception as exc:
        print(f"  verification failed: {exc}")
        traceback.print_exc()
        return False


def run_options_test(backend: GraphPicklerBackend) -> bool:
    print_header("Option / Options test")
    if not backend.has_option():
        print("  skipping: Option/Options unavailable")
        return True

    opts = backend.create_options()
    print(f"  created options: {opts}")

    try:
        traced, _, _ = build_test_graph("cpu")
        if opts is None:
            pickled = backend.dumps(traced)
        else:
            pickled = backend.dumps(traced, opts)

        print(f"  dumps with options success, size: {len(pickled)} bytes")
        backend.loads(pickled)
        print("  loads with options success")
        return True
    except Exception as exc:
        print(f"  options test failed: {exc}")
        traceback.print_exc()
        return False


def main() -> None:
    print_header("Unified GraphPickler NPU runner")

    _, npu_available, _ = check_environment()

    try:
        backend = GraphPicklerBackend()
        print(f"Backend selected: {backend.describe()}")
    except Exception as exc:
        print(f"Failed to initialize GraphPickler backend: {exc}")
        traceback.print_exc()
        sys.exit(1)

    api_ok = verify_api_backend(backend)
    cpu_ok = run_roundtrip_test(backend, "cpu")

    npu_ok = False
    if npu_available:
        npu_ok = run_roundtrip_test(backend, "npu")
    else:
        print_header("NPU round-trip test")
        print("  skipping: NPU unavailable")

    option_ok = run_options_test(backend)

    print_header("Result Summary")
    print(f"  backend: {backend.describe()}")
    print(f"  API validation: {api_ok}")
    print(f"  CPU round-trip: {cpu_ok}")
    print(f"  NPU round-trip: {npu_ok if npu_available else 'skipped'}")
    opt_label = (
        "skipped" if not backend.has_option() else ("PASS" if option_ok else "FAIL")
    )
    print(f"  Option/Options test: {opt_label}")
    print(f"  PyTorch version: {torch.__version__}")
    print("=" * 80)

    success = api_ok and cpu_ok and (npu_ok or not npu_available) and option_ok
    if success:
        print("Unified runner completed successfully.")
    else:
        print("Unified runner completed with failures or skipped items.")
    sys.exit(0 if success else 1)


class TestFxGraphPicklerRunner(TestCase):
    """Pytest/TestCase hooks for CI; manual diagnostics via ``python -m pytest`` or ``__main__``."""

    def test_graph_pickler_cpu_roundtrip(self):
        backend = GraphPicklerBackend()
        self.assertTrue(verify_api_backend(backend))
        self.assertTrue(run_options_test(backend))
        self.assertTrue(run_roundtrip_test(backend, "cpu"))

    def test_graph_pickler_npu_roundtrip(self):
        if not hasattr(torch, "npu"):
            self.skipTest("torch.npu not available")
        try:
            if not torch.npu.is_available():
                self.skipTest("NPU not available")
        except Exception as exc:
            self.skipTest(f"NPU detection failed: {exc}")
        backend = GraphPicklerBackend()
        self.assertTrue(verify_api_backend(backend))
        self.assertTrue(run_roundtrip_test(backend, "npu"))


if __name__ == "__main__":
    main()
