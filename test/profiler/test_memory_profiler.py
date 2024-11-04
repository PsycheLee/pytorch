import os
import io
import functools
import gc
import itertools as it
import textwrap
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import torch
from torch.profiler import _utils
from torch.testing._internal.common_utils import skipIfTorchDynamo
from torch.utils._pytree import tree_flatten
from unittest.mock import patch

import torch_npu
from torch_npu.utils.path_manager import PathManager
from torch_npu.profiler._profiler_path_creator import ProfPathCreator
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.profiler.analysis.prof_parse._event_tree_parser import EventTree
from torch_npu.profiler.analysis.prof_view import _memory_timeline_parser
from torch_npu.profiler.analysis.prof_view._memory_timeline_parser import (
    _EventType,
    _DeviceType,
    _TensorMetadata,
    Category,
    TensorKeyAndVersion,
    TensorKey,
    Action,
    MemoryProfile,
)


_DEVICE_DICT = {
    "cpu": _DeviceType.CPU.value,
    "npu": _DeviceType.NPU.value,
}


device = "npu:0"


class SimpleCNN(torch.nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = torch.nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, padding=1)
        self.conv2 = torch.nn.Conv2d(in_channels=8, out_channels=8, kernel_size=3, padding=1)

        self.pool = torch.nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        self.fc1 = torch.nn.Linear(8 * 2 * 2, 10)
        self.fc2 = torch.nn.Linear(10, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))

        x = x.view(-1, 8 * 2 * 2)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)

        return x


class TrainModel:
    def __init__(self):
        self.model = SimpleCNN().to(device)
        self.criterion = torch.nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)

        self.inputs = torch.randn(1, 3, 8, 8, device=device)
        self.labels = torch.rand_like(self.model(self.inputs))

    def train_one_step(self):
        self.optimizer.zero_grad(set_to_none=True)
        pred = self.model(self.inputs)
        self.criterion(pred, self.labels).backward()
        self.optimizer.step()


class TestExportMemoryTimeline(TestCase):
    model_train = TrainModel()
    train_steps = 3

    def test_export_memory_timeline_on_npu(self):
        def trace_handler(prof: torch_npu.profiler.profile):
            prof.export_memory_timeline(output_path="./mem_tl.json", device="npu:0")
            prof.export_memory_timeline(output_path="./mem_tl.raw.json.gz", device="npu:0")
        
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.CPU,
                        torch_npu.profiler.ProfilerActivity.NPU],
            schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=self.train_steps, repeat=1, skip_first=0),
            on_trace_ready=trace_handler,
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
            with_modules=True,
        ) as prof:
            for _ in range(self.train_steps):
                self.model_train.train_one_step()
                prof.step()

        has_prof = False
        prof_dir = ProfPathCreator().get_prof_dir()
        if self.has_prof_dir(prof_dir):
            has_prof = True
        if os.path.exists(prof_dir):
            PathManager.remove_path_safety(prof_dir)
        self.assertTrue(has_prof)

        has_result = False
        json_file = "./mem_tl.json"
        json_gz_file = "./mem_tl.raw.json.gz"
        if os.path.isfile(json_file) and os.path.isfile(json_gz_file):
            has_result = True
            PathManager.remove_file_safety(json_file)
            PathManager.remove_file_safety(json_gz_file)
        self.assertTrue(has_result)
    
    def test_export_memory_timeline_on_cpu(self):
        def trace_handler(prof: torch_npu.profiler.profile):
            prof.export_memory_timeline(output_path="./mem_tl.json", device="cpu")
            prof.export_memory_timeline(output_path="./mem_tl.raw.json.gz", device="cpu")
        
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.CPU,
                        torch_npu.profiler.ProfilerActivity.NPU],
            schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=self.train_steps, repeat=1, skip_first=0),
            on_trace_ready=trace_handler,
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
            with_modules=True,
        ) as prof:
            for _ in range(self.train_steps):
                self.model_train.train_one_step()
                prof.step()

        has_prof = False
        prof_dir = ProfPathCreator().get_prof_dir()
        if self.has_prof_dir(prof_dir):
            has_prof = True
        if os.path.exists(prof_dir):
            PathManager.remove_path_safety(prof_dir)
        self.assertTrue(has_prof)

        has_result = False
        json_file = "./mem_tl.json"
        json_gz_file = "./mem_tl.raw.json.gz"
        if os.path.isfile(json_file) and os.path.isfile(json_gz_file):
            has_result = True
            PathManager.remove_file_safety(json_file)
            PathManager.remove_file_safety(json_gz_file)
        self.assertTrue(has_result)

    @staticmethod
    def has_prof_dir(path: str) -> bool:
        if path is None:
            return False
        path = os.path.realpath(path)
        if not os.path.exists(path):
            return False
        if path.endswith("_pt"):
            return True
        return False


profile = functools.partial(torch.profiler.profile, record_shapes=True, profile_memory=True, with_stack=True)


@skipIfTorchDynamo("TorchDynamo removes profiler altogather")
class TestMemoryProfiler(TestCase):
    @patch("sys.stdout", new_callable=io.StringIO)
    def test_config_check(self, mock_stdout) -> None:
        with torch_npu.profiler.profile() as prof:
            pass
        prof.export_memory_timeline(output_path="test.json")
        prof_dir = ProfPathCreator().get_prof_dir()
        PathManager.remove_path_safety(prof_dir)
        self.assertIn("record_shapes=True, profiler_memory=True, with_stack=True or with_modules=True", mock_stdout.getvalue())

        with torch_npu.profiler.profile(record_shapes=True, with_stack=True) as prof:
            pass
        prof.export_memory_timeline(output_path="test.json")
        prof_dir = ProfPathCreator().get_prof_dir()
        PathManager.remove_path_safety(prof_dir)
        self.assertIn("profiler_memory=True required for memory profiling", mock_stdout.getvalue())


class ScaleLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.rand(()), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class LazyLinear(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x) -> torch.Tensor:
        if getattr(self, "weight", None) is None:
            self.weight = torch.nn.Parameter(
                torch.empty((self.out_features, self.in_features), device=device)
            )
            self.bias = torch.nn.Parameter(torch.empty(self.out_features, device=device))

        return torch.nn.functional.linear(x, self.weight, self.bias)


class RecordInputOutputDispatchMode(torch.utils._python_dispatch.TorchDispatchMode):
    def __init__(self) -> None:
        self.results = []

    def mark_region(self, name: str):
        self.results.append((name, (), ()))

    @staticmethod
    def flat_ids(args):
        flat_args = tree_flatten(args)[0]
        return tuple(
            (t._cdata, t.storage().data_ptr())
            for t in flat_args
            if isinstance(t, torch.Tensor) and t.storage()
        )

    def __torch_dispatch__(self, func, types, args=..., kwargs=None):
        args = args or []
        kwargs = kwargs or {}
        flat_inputs = self.flat_ids(args) + self.flat_ids(kwargs)
        out = func(*args, **kwargs)
        flat_outputs = self.flat_ids(out)
        if (
            flat_inputs or flat_outputs
        ) and "_record_function_enter" not in func.name():
            self.results.append((func.name(), flat_inputs, flat_outputs))
        return out


@skipIfTorchDynamo("TorchDynamo changes Python calls that memory profiling relies on.")
class TestIdentifyGradients(TestCase):
    def gradient_detected(
        self,
        prof_dir: str,
        ctx: _EventType,
        grad_tensor: torch.Tensor,
        parameter: Optional[torch.Tensor] = None,
    ) -> None:
        # This is not an exhaustive check, but for the purpose of unit testing
        # it is sufficient.
        def key_matches_tensor(key, tensor) -> bool:
            # Vacuous case.
            if tensor is None:
                return True

            if key is None:
                return False

            return tensor.storage().data_ptr() == key.storage.ptr

        tree = EventTree(prof_dir)
        for node in _utils.traverse_dfs(tree.get_root_nodes()):
            if node.tag == ctx:
                gradients_list = list(_memory_timeline_parser.extract_gradients(node))
                if not gradients_list:
                    continue

                for p_grad_key in gradients_list:
                    if key_matches_tensor(p_grad_key, grad_tensor):
                        return True

        return False

    def assertGradientDetected(self, name: str, *args, **kwargs) -> None:
        self.assertTrue(
            self.gradient_detected(*args, **kwargs),
            f"Failed to identify gradient `{name}` from profile.",
        )

    def assertOnlyGradients(
        self, prof_dir: str, tensors: Iterator[torch.Tensor]
    ) -> None:
        allowed_set = {t.storage().data_ptr() for t in tensors}
        tree = EventTree(prof_dir)
        for node in _utils.traverse_dfs(tree.get_root_nodes()):
            for p_grad_key in _memory_timeline_parser.extract_gradients(node):
                self.assertTrue(
                    p_grad_key.storage.ptr in allowed_set,
                    f"Tensor wrongly marked as gradient: {node.name}: {p_grad_key}",
                )

    def test_extract_gradients_low_level(self) -> None:
        x = torch.ones((1,), device=device)
        w0 = torch.ones((1,), requires_grad=True, device=device)
        w1 = torch.ones((1,), requires_grad=True, device=device)

        def check(cold_start: bool):
            self.assertEqual(w0.grad is None, cold_start)
            self.assertEqual(w1.grad is None, cold_start)
            with profile() as _:
                z = x.expand(4) * w0
                (z * w1).sum().backward()
            prof_dir = ProfPathCreator().get_prof_dir()

            # Gradient detection through op inspection does not provide a
            # reference to the parameter corresponding to the gradient.
            self.assertGradientDetected("w0", prof_dir, _EventType.TorchOp, w0.grad)
            self.assertGradientDetected("w1", prof_dir, _EventType.TorchOp, w1.grad)
            self.assertOnlyGradients(prof_dir, (w0.grad, w1.grad))

            PathManager.remove_path_safety(prof_dir)

        check(cold_start=True)
        check(cold_start=False)

    def test_extract_gradients_from_module(self) -> None:
        model = torch.nn.Sequential(torch.nn.Linear(2, 1), ScaleLayer()).to(device)
        named_parameters = dict(model.named_parameters())
        self.assertEqual(len(named_parameters), 3)

        def assert_only_gradients(prof_dir: str):
            gradients = tuple(i.grad for i in named_parameters.values())
            self.assertFalse(any(i is None for i in gradients))
            self.assertOnlyGradients(prof_dir, gradients)

        def check(cold_start: bool):
            x = torch.ones((2, 2), device=device)
            with profile() as _:
                model(x).sum().backward()
            prof_dir = ProfPathCreator().get_prof_dir()

            for name, p in named_parameters.items():
                # The first time we run a module none of the `.grad` fields
                # have been initialized. This is fine; in that case we can
                # detect everything we need in the profiled section.
                self.assertNotEqual(
                    self.gradient_detected(prof_dir, _EventType.PyCall, p.grad, p),
                    cold_start,
                    name,
                )

                # Op based detection should still identify the gradients.
                self.assertGradientDetected(name, prof_dir, _EventType.TorchOp, p.grad)
            assert_only_gradients(prof_dir)

            PathManager.remove_path_safety(prof_dir)

            # We can detect gradients even when `.backward()` is not called.
            with profile() as _:
                model(torch.ones((2, 2), device=device))
            prof_dir = ProfPathCreator().get_prof_dir()

            for name, p in named_parameters.items():
                self.assertGradientDetected(name, prof_dir, _EventType.PyCall, p.grad, p)
                self.assertFalse(
                    self.gradient_detected(prof_dir, _EventType.TorchOp, p.grad), name
                )
            assert_only_gradients(prof_dir)

            PathManager.remove_path_safety(prof_dir)

        check(cold_start=True)
        check(cold_start=False)

    def test_extract_gradients_from_optimizer(self) -> None:
        x = torch.ones((1,), device=device)
        w0 = torch.ones((1,), requires_grad=True, device=device)
        w1 = torch.ones((1,), requires_grad=True, device=device)
        optimizer = torch.optim.SGD((w0, w1), lr=0.1, momentum=0.9)

        def check(cold_start: bool):
            self.assertEqual(w0.grad is None, cold_start)
            self.assertEqual(w1.grad is None, cold_start)
            with profile() as _:
                optimizer.zero_grad()
                z = x.expand(4) * w0
                (z * w1).sum().backward()
                optimizer.step()
            prof_dir = ProfPathCreator().get_prof_dir()

            # Optimizer instrumentation runs late in the step, so we can detect
            # gradients for both cold and warm start.
            self.assertGradientDetected("w0", prof_dir, _EventType.PyCall, w0.grad, w0)
            self.assertGradientDetected("w1", prof_dir, _EventType.PyCall, w1.grad, w1)

            self.assertGradientDetected("w0", prof_dir, _EventType.TorchOp, w0.grad)
            self.assertGradientDetected("w1", prof_dir, _EventType.TorchOp, w1.grad)
            self.assertOnlyGradients(prof_dir, (w0.grad, w1.grad))

            PathManager.remove_path_safety(prof_dir)

            with profile() as _:
                for _ in range(2):
                    optimizer.zero_grad()
                    z = x.expand(4) * w0
                    (z * w1).sum().backward()
                    optimizer.step()
            prof_dir = ProfPathCreator().get_prof_dir()

            self.assertTrue(self.gradient_detected(prof_dir, _EventType.PyCall, w0.grad, w0))
            self.assertTrue(self.gradient_detected(prof_dir, _EventType.PyCall, w1.grad, w1))
            
            PathManager.remove_path_safety(prof_dir)

        check(cold_start=True)
        check(cold_start=False)

    def test_extract_gradients_from_module_and_optimizer(self) -> None:
        # Module and optimizer are thoroughly tested individually and should be
        # additive. Thus we can manage with a lightweight check that they don't
        # interact adversely.
        model = torch.nn.Sequential(torch.nn.Linear(2, 1), ScaleLayer()).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        with profile() as _:
            model(torch.ones((2, 2), device=device)).sum().backward()
            optimizer.step()
        prof_dir = ProfPathCreator().get_prof_dir()

        self.assertGradientDetected(
            "weight", prof_dir, _EventType.PyCall, model[0].weight.grad, model[0].weight
        )

        PathManager.remove_path_safety(prof_dir)


@skipIfTorchDynamo("TorchDynamo removes profiler altogether.")
class TestDataFlow(TestCase):
    def setUp(self) -> None:
        super().setUp()
        self.maxDiff = None

    @staticmethod
    def formatSchemas(
        prof_dir: str, indent: int = 12
    ) -> Tuple[Tuple[str, Tuple[bool, ...]], ...]:
        tree = EventTree(prof_dir)
        out: List[Tuple[str, Tuple[bool, ...]]] = []
        for node in _utils.traverse_dfs(tree):
            if node.tag == _EventType.TorchOp:
                e = node.extra_fields
                schemas = _memory_timeline_parser.SchemaMatcher.match_schemas(e)
                name = node.name
                if len(schemas) == 1:
                    name = f"{name}.{schemas[0].overload_name}"
                elif len(schemas) > 1:
                    name = f"{name}.{{{', '.join(s.overload_name for s in schemas)}}}"
                out.append((name, _memory_timeline_parser.SchemaMatcher.inputs_are_mutable(e)))
        return tuple(out)

    @staticmethod
    def _run_and_format_data_flow(
        inputs: Dict[str, torch.Tensor],
        f: Callable[..., Optional[Dict[str, torch.Tensor]]],
        indent: int = 12,
    ) -> str:
        with profile() as _:
            outputs = f(**inputs) or {}
            gc.collect()
        prof_dir = ProfPathCreator().get_prof_dir()
        memory_profile = MemoryProfile(prof_dir)
        PathManager.remove_path_safety(prof_dir)

        graph = memory_profile._data_flow_graph
        storage_to_id = {key.storage.ptr: key.id for key in graph._active_version}

        lines: List[str] = []
        for name, t in it.chain(inputs.items(), outputs.items()):
            lines.append(f"{name + ':':<8} T{storage_to_id.get(t.storage().data_ptr(), '?')}")
            if t.grad is not None:
                grad_id = storage_to_id[t.grad.storage().data_ptr()]
                lines.append(f"{name + '.grad:':<9} T{grad_id}")

        if lines:
            lines.append("")

        for node in graph.flow_nodes:
            destroyed = {k for k, v in node._edges.items() if v.is_deletion}

            inputs: List[str] = []
            for key, (_, v) in node.inputs.items():
                inputs.append(f"T{key.id}(v{v}{'*' if key in destroyed else ''})")

            outputs = [f"T{key.id}(v{v})" for key, v in node.outputs.items()]
            if inputs or outputs:
                event_name = node._event.name.replace("torch::autograd::", "")
                lines.append(
                    f"{event_name:<25} {', '.join(inputs):<15}  ->  {', '.join(outputs)}"
                )

        return textwrap.indent("\n".join([l.rstrip() for l in lines]), " " * indent)

    def test_match_schemas(self) -> None:
        with profile() as _:
            x = torch.ones((1,)).mul(2).add_(2)
            _ = torch.sin(x, out=torch.empty_like(x, device=device))
        prof_dir = ProfPathCreator().get_prof_dir()

        self.assertEqual(
            self.formatSchemas(prof_dir),
            (
                ("aten::ones.", (False,) * 5),
                ("empty_tensor", ()),
                ("aclnnInplaceOne", ()),
                #
                ("aten::mul.Tensor", (False, False)),
                ("empty_tensor", ()),
                ("aten::item.", (False,)),
                ("aten::_local_scalar_dense.", (False,)),
                ("aclnnMuls", ()),
                #
                ("aten::add_.Tensor", (True, False, False)),
                ("aten::item.", (False,)),
                ("aten::_local_scalar_dense.", (False,)),
                ("aclnnInplaceAdds", ()),
                #
                ("aten::empty_like.", (False,) * 6),
                ("empty_tensor", ()),
                # 
                ("aten::sin.out", (False, True)),
                ("aclnnSin", ()),
            ),
        )

        PathManager.remove_path_safety(prof_dir)

    def test_match_schemas_backward(self) -> None:
        x = torch.ones((1,), device=device)
        w = torch.ones((1,), requires_grad=True, device=device)
        with profile() as _:
            torch.mul(x, w).backward()
        prof_dir = ProfPathCreator().get_prof_dir()

        self.assertEqual(
            self.formatSchemas(prof_dir),
            (
                ("aten::mul.Tensor", (False, False)),
                ("empty_tensor", ()),
                ("aclnnMuls", ()),
                # 
                ("aten::ones_like.", (False,) * 6),
                ("aten::empty_like.", (False,) * 6),
                ("empty_tensor", ()),
                ("aclnnInplaceFillScalar", ()),
                #
                ("autograd::engine::evaluate_function: MulBackward0", ()),
                ("MulBackward0", (None,)),
                ("aten::mul.Tensor", (False, False)),
                ("empty_tensor", ()),
                ("aclnnMuls", ()),
                ("autograd::engine::evaluate_function: torch::autograd::AccumulateGrad", ()),
                ("torch::autograd::AccumulateGrad", (None,)),
                ("aten::detach.", (False,)),
                ("detach", (None,)),
            ),
        )

        PathManager.remove_path_safety(prof_dir)

    def test_match_schemas_tensorlist(self) -> None:
        x = torch.ones((1,), device=device)
        y = torch.ones((1,), device=device)
        with profile() as _:
            torch.cat([x, y], axis=0)
        prof_dir = ProfPathCreator().get_prof_dir()

        self.assertEqual(
            self.formatSchemas(prof_dir),
            (
                ("aten::cat.{, names}", (False, False)),
                ("empty_tensor", ()),
                ("aclnnCat", ()),
            )
        )

        PathManager.remove_path_safety(prof_dir)

    def test_data_flow_graph_with_annotations(self) -> None:
        def f(x, y):
            # torch._C._jit_get_schemas_for_operator will reject any name that
            # is missing a namespace. (denoted by the presence of "::") We want
            # to check that we skip both annotations which have no schema
            # (return empty tuple from SchemaMatcher.lookup_schemas) and
            # annotations which cannot have schema (return None from
            # SchemaMatcher.lookup_schemas).
            with torch.profiler.record_function("Namespaced::Annotation"):
                with torch.profiler.record_function("My Annotation"):
                    x.zero_()
                    y.zero_()
                    x0 = torch.ones_like(x, device=device)
                    y0 = torch.zeros_like(y, device=device)
                    return {"x0": x0, "y0": y0}

        inputs = {"x": torch.ones((1,), device=device), "y": torch.ones((1,), device=device)}
        self.assertExpectedInline(
            self._run_and_format_data_flow(inputs, f),
            """\
            x:       T0
            y:       T1
            x0:      T?
            y0:      T?

            aten::zero_               T0(v0)           ->  T0(v1)
            aten::zero_               T1(v0)           ->  T1(v1)
            aten::ones_like           T0(v1)           ->
            aten::zeros_like          T1(v1)           ->""",
        )

    def test_data_flow_graph_non_op_allocations(self) -> None:
        def f(x):
            x.mul(2)

        # The python arg parser will convert the python scalar `2` to a Tensor
        # to pass to `aten::mul`. As a result there is no op that "owns" the
        # allocation. The Tensor deletions also do not happen in an op; they
        # are collected as a result of the Python objects going out of scope.
        self.assertExpectedInline(
            self._run_and_format_data_flow({"x": torch.ones((1,), device=device)}, f),
            """\
            x:       T1

            [Memory]                                   ->  T0(v0)
            aten::mul                 T0(v0), T1(v0)   ->
            [Memory]                  T0(v0*)          ->""",
        )

    def test_data_flow_graph_simple(self) -> None:
        inputs = {"x": torch.ones((25,), device=device), "y": torch.ones((25,), requires_grad=True, device=device)}

        def f0(x, y):
            z = x.mul(y)
            return {"z": z.view_as(z)}

        def f1(x, y):
            with torch.no_grad():
                return f0(x, y)

        self.assertExpectedInline(
            self._run_and_format_data_flow(inputs, f0),
            """\
            x:       T0
            y:       T1
            z:       T2

            aten::mul                 T0(v0), T1(v0)   ->  T2(v0)
            aten::view_as             T2(v0)           ->""",
        )

        # Out of place is identical regardless of Autograd.
        self.assertExpectedInline(
            self._run_and_format_data_flow(inputs, f1),
            """\
            x:       T0
            y:       T1
            z:       T2

            aten::mul                 T0(v0), T1(v0)   ->  T2(v0)
            aten::view_as             T2(v0)           ->""",
        )

    def test_data_flow_graph_simple_inplace(self) -> None:
        inputs = {"x": torch.ones((25,), device=device), "y": torch.ones((25,), requires_grad=True, device=device)}

        def f0(x, y):
            x.mul_(y)

        def f1(x, y):
            with torch.no_grad():
                return f0(x, y)

        # When Autograd is enabled a second Tensor `T2` is created to store
        # the values of T0(v0) which are needed for backwards.
        self.assertExpectedInline(
            self._run_and_format_data_flow(inputs, f0),
            """\
            x:       T0
            y:       T1

            aten::mul_                T0(v0), T1(v0)   ->  T0(v1), T2(v0)""",
        )

        self.assertExpectedInline(
            self._run_and_format_data_flow(inputs, f1),
            """\
            x:       T0
            y:       T1

            aten::mul_                T0(v0), T1(v0)   ->  T0(v1)""",
        )

    def test_data_flow_graph_simple_backward(self) -> None:
        inputs = {
            "x": torch.ones((1,), device=device),
            "w": torch.ones((1,), requires_grad=True, device=device),
        }
        self.assertExpectedInline(
            self._run_and_format_data_flow(
                inputs, lambda x, w: (x * w).sin().backward()
            ),
            """\
            x:       T0
            w:       T1
            w.grad:   T7

            aten::mul                 T0(v0), T1(v0)   ->  T2(v0)
            aten::sin                 T2(v0)           ->  T3(v0)
            aten::ones_like           T3(v0)           ->  T4(v0)
            SinBackward0              T2(v0), T4(v0)   ->  T6(v0)
            [Memory]                  T2(v0*)          ->
            MulBackward0              T0(v0), T6(v0)   ->  T7(v0)
            [Memory]                  T6(v0*)          ->
            AccumulateGrad            T7(v0)           ->
            [Memory]                  T4(v0*)          ->
            [Memory]                  T3(v0*)          ->""",
        )

    def test_data_flow_graph_complicated(self) -> None:
        def f():
            x = torch.ones((25,), device=device)
            y = x.mul(2).add_(2)
            z = torch.sin(y, out=torch.empty_like(y, device=device))
            return {"x": x, "y": y, "z": z}

        # T1 is the `2` in `.mul(2)`. The Python arg parser automatically
        # converts Scalar arguments to Tensors. The same is true for `T4`
        # and `.add_(2)`.
        self.assertExpectedInline(
            self._run_and_format_data_flow({}, f),
            """\
            x:       T0
            y:       T2
            z:       T4

            aten::ones                                 ->  T0(v0)
            [Memory]                                   ->  T1(v0)
            aten::mul                 T0(v0), T1(v0)   ->  T2(v0)
            [Memory]                  T1(v0*)          ->
            [Memory]                                   ->  T3(v0)
            aten::add_                T2(v0), T3(v0)   ->  T2(v1)
            [Memory]                  T3(v0*)          ->
            aten::empty_like          T2(v1)           ->  T4(v0)
            aten::sin                 T2(v1), T4(v0)   ->  T4(v1)""",
        )

        with profile() as _:
            f()
        prof_dir = ProfPathCreator().get_prof_dir()
        memory_profile = MemoryProfile(prof_dir)
        PathManager.remove_path_safety(prof_dir)

        # `aten::mul` creates a temporary Tensor (T2), which is why the output
        # is has ID three rather than two.
        
        mul_node = memory_profile._data_flow_graph.flow_nodes[2]
        self.assertEqual(mul_node._event.name, "aten::mul")
        self.assertEqual(len(mul_node.intermediates), 0)

    def test_data_flow_graph_stacked(self) -> None:
        inputs = {
            "x": torch.ones((25,), device=device),
            "w0": torch.ones((1,), requires_grad=True, device=device),
            "w1": torch.ones((1,), requires_grad=True, device=device),
        }

        def f(x, w0, w1):
            return x.mul(w0).relu().mul(w1).relu().sum()

        def f_fwd(**kwargs):
            with torch.no_grad():
                f(**kwargs)

        def f_fwd_bwd(**kwargs):
            loss = f(**kwargs)
            loss.backward()
            return {"loss": loss}

        self.assertExpectedInline(
            self._run_and_format_data_flow(inputs, f_fwd),
            """\
            x:       T0
            w0:      T1
            w1:      T4

            aten::mul                 T0(v0), T1(v0)   ->  T2(v0)
            aten::relu                T2(v0)           ->  T3(v0)
            [Memory]                  T2(v0*)          ->
            aten::mul                 T3(v0), T4(v0)   ->  T5(v0)
            [Memory]                  T3(v0*)          ->
            aten::relu                T5(v0)           ->  T6(v0)
            [Memory]                  T5(v0*)          ->
            aten::sum                 T6(v0)           ->
            [Memory]                  T6(v0*)          ->""",
        )

        self.assertExpectedInline(
            self._run_and_format_data_flow(inputs, f_fwd_bwd),
            """\
            x:       T0
            w0:      T1
            w0.grad:  T15
            w1:      T4
            w1.grad:  T12
            loss:    T7

            aten::mul                 T0(v0), T1(v0)   ->  T2(v0)
            aten::relu                T2(v0)           ->  T3(v0)
            [Memory]                  T2(v0*)          ->
            aten::mul                 T3(v0), T4(v0)   ->  T5(v0)
            aten::relu                T5(v0)           ->  T6(v0)
            [Memory]                  T5(v0*)          ->
            aten::sum                 T6(v0)           ->  T7(v0)
            aten::ones_like           T7(v0)           ->  T8(v0)
            SumBackward0              T8(v0)           ->
            ReluBackward0             T6(v0), T8(v0)   ->  T9(v0)
            [Memory]                  T6(v0*)          ->
            MulBackward0              T3(v0), T4(v0), T9(v0)  ->  T10(v0), T11(v0)
            aten::sum                 T10(v0)          ->  T12(v0)
            [Memory]                  T10(v0*)         ->
            [Memory]                  T9(v0*)          ->
            AccumulateGrad            T12(v0)          ->
            ReluBackward0             T3(v0), T11(v0)  ->  T13(v0)
            [Memory]                  T11(v0*)         ->
            [Memory]                  T3(v0*)          ->
            MulBackward0              T0(v0), T13(v0)  ->  T14(v0)
            aten::sum                 T14(v0)          ->  T15(v0)
            [Memory]                  T14(v0*)         ->
            [Memory]                  T13(v0*)         ->
            AccumulateGrad            T15(v0)          ->
            [Memory]                  T8(v0*)          ->""",
        )

        # Second time grads are already initialized.
        self.assertExpectedInline(
            self._run_and_format_data_flow(inputs, f_fwd_bwd),
            """\
            x:       T0
            w0:      T1
            w0.grad:  T17
            w1:      T4
            w1.grad:  T13
            loss:    T7

            aten::mul                 T0(v0), T1(v0)   ->  T2(v0)
            aten::relu                T2(v0)           ->  T3(v0)
            [Memory]                  T2(v0*)          ->
            aten::mul                 T3(v0), T4(v0)   ->  T5(v0)
            aten::relu                T5(v0)           ->  T6(v0)
            [Memory]                  T5(v0*)          ->
            aten::sum                 T6(v0)           ->  T7(v0)
            aten::ones_like           T7(v0)           ->  T8(v0)
            SumBackward0              T8(v0)           ->
            ReluBackward0             T6(v0), T8(v0)   ->  T9(v0)
            [Memory]                  T6(v0*)          ->
            MulBackward0              T3(v0), T4(v0), T9(v0)  ->  T10(v0), T11(v0)
            aten::sum                 T10(v0)          ->  T12(v0)
            [Memory]                  T10(v0*)         ->
            [Memory]                  T9(v0*)          ->
            AccumulateGrad            T12(v0*), T13(v0)  ->  T13(v1)
            ReluBackward0             T3(v0), T11(v0)  ->  T14(v0)
            [Memory]                  T11(v0*)         ->
            [Memory]                  T3(v0*)          ->
            MulBackward0              T0(v0), T14(v0)  ->  T15(v0)
            aten::sum                 T15(v0)          ->  T16(v0)
            [Memory]                  T15(v0*)         ->
            [Memory]                  T14(v0*)         ->
            AccumulateGrad            T16(v0*), T17(v0)  ->  T17(v1)
            [Memory]                  T8(v0*)          ->""",
        )


@skipIfTorchDynamo("TorchDynamo changes Python calls that memory profiling relies on.")
class TestMemoryProfilerE2E(TestCase):
    @staticmethod
    def _lookup_tensor_categories(
        t: torch.Tensor, memory_profile: MemoryProfile
    ) -> Dict[TensorKeyAndVersion, Optional[Category]]:
        storage = t.storage()
        if storage is None:
            raise ValueError("Cannot look up uninitialized Tensor.")

        snapshot = memory_profile._category_snapshot()
        ids = {
            key.storage.allocation_id
            for key, _ in snapshot
            if (key.storage.ptr == storage.data_ptr()
            and key.device_type == _DEVICE_DICT.get(storage.device.type)
            and key.device_index == storage.device.index)
        }

        return {
            (key, version): category
            for (key, version), category in memory_profile._category_snapshot().items()
            #
            # If a Tensor is live we want the most recent ID
            if key.storage.allocation_id == max(ids | {-1})
        }

    def _run_and_check_parameters_and_gradients(
        self, inner_fn, model, grads_none: bool = False
    ):
        with profile() as prof:
            inner_fn()
        prof_dir = ProfPathCreator().get_prof_dir()
        memory_profile = MemoryProfile(prof_dir)
        PathManager.remove_path_safety(prof_dir)

        def assert_category(
            t: torch.Tensor,
            category: Category,
            should_be_none: bool = False,
        ):
            if should_be_none:
                assert t is None, "tensor should be None but is not."
                return
            self.assertIsNotNone(t)
            categories = self._lookup_tensor_categories(t, memory_profile)
            self.assertGreater(len(categories), 0)
            self.assertTrue(all(c == category for c in categories.values()), categories)

        for p in model.parameters():
            assert_category(p, Category.PARAMETER)
            assert_category(p.grad, Category.GRADIENT, grads_none)

        # Rely on internal asserts
        _ = memory_profile.timeline

    def _run_and_format_categories(self, fn, indent=12):
        """Generate summary of assigned categories for expecttest."""

        # Use `__torch_dispatch__` to collect ground truth.
        with RecordInputOutputDispatchMode() as record_ops, profile() as _:
            fn(lambda name: record_ops.mark_region(f"-- {name} ".ljust(105, "-")))
        prof_dir = ProfPathCreator().get_prof_dir()
        memory_profile = MemoryProfile(prof_dir)
        PathManager.remove_path_safety(prof_dir)

        ptr_pair_to_key: Dict[Tuple[int, int], Set[TensorKey]] = {}
        snapshot = memory_profile._category_snapshot()

        # Build map from observed live Tensors to the memory profiler's
        # TensorKey representation.
        for op in _utils.traverse_dfs(memory_profile._root_nodes):
            if op.tag == _EventType.TorchOp:
                inputs = tree_flatten(op.extra_fields.inputs)[0]
                for t in (i for i in inputs if isinstance(i, _TensorMetadata)):
                    key = TensorKey.from_tensor(t)
                    if key:
                        ptr_pair_to_key.setdefault((t.impl, t.ptr), set()).add(key)

        def format_categories(ptr_pair: int):
            target_key_set = ptr_pair_to_key.get(ptr_pair, None)
            if target_key_set is None or len(target_key_set) == 0:
                return "???"

            matches = tuple(
                (version, category.name if category else "???")
                for (key, version), category in snapshot.items()
                if key in target_key_set
            )
            assert matches, "Failed to lookup Tensor"

            # Deduplicate version bumps which don't change the category.
            categories = [matches[0][1]]
            for _, category in matches:
                if category != categories[-1]:
                    categories.append(category)

            return f"{','.join(map(str, [key.storage.allocation_id for key in target_key_set]))} ({','.join(categories)})"

        out: List[str] = []
        for name, inputs, outputs in record_ops.results:
            if inputs or outputs:
                # PyTorch ops
                inputs_str = ", ".join(format_categories(i) for i in inputs)
                outputs_str = ", ".join(format_categories(i) for i in outputs)
                out.append(f"{name:<40} {inputs_str:<45} -> {outputs_str}")
            else:
                # Marked regions.
                out.append(f"\n{name}")

        return textwrap.indent("\n".join(out), " " * indent)

    def test_parameters_and_gradients(self):
        model = torch.nn.Sequential(
            torch.nn.Linear(2, 2), ScaleLayer(), torch.nn.Linear(2, 1), ScaleLayer()
        ).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        def fwd_only():
            _ = model(torch.ones((2, 2), device=device))

        def fwd_bwd_step():
            optimizer.zero_grad()
            y = model(torch.ones((2, 2), device=device))
            torch.nn.functional.mse_loss(y, torch.rand((2, 1), device=device)).backward()
            optimizer.step()

        # If we profile the first step then gradients will not have been
        # created when we call `model.forward`, so if we don't call `.backward`
        # then gradients are never created.
        self._run_and_check_parameters_and_gradients(
            inner_fn=fwd_only, model=model, grads_none=True
        )

        # On the first step we must rely on `AccumulateGrad`, since gradients
        # did not exist when `model.forward` was called.
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self._run_and_check_parameters_and_gradients(inner_fn=fwd_bwd_step, model=model)

        # After one step the python tracer will also flag gradients.
        self.assertTrue(not any(p.grad is None for p in model.parameters()))
        self._run_and_check_parameters_and_gradients(inner_fn=fwd_bwd_step, model=model)

        # The parameter gradients are not used but we still detect them with
        # the python tracer.
        self._run_and_check_parameters_and_gradients(inner_fn=fwd_only, model=model)

    def test_parameters_and_gradients_set_to_none(self):
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1)).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        def fwd_bwd_step():
            for _ in range(3):
                # zero grads at the start so gradients are still live to be
                # checked.
                optimizer.zero_grad(set_to_none=True)

                y = model(torch.ones((2, 2), device=device))
                torch.nn.functional.mse_loss(y, torch.rand((2, 1), device=device)).backward()
                optimizer.step()

        fwd_bwd_step()
        self.assertTrue(not any(p.grad is None for p in model.parameters()))
        self._run_and_check_parameters_and_gradients(inner_fn=fwd_bwd_step, model=model)

        optimizer.zero_grad(set_to_none=True)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self._run_and_check_parameters_and_gradients(inner_fn=fwd_bwd_step, model=model)

    def test_inputs_fwd(self):
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1)).to(device)
        inputs = [torch.ones((2, 2)) for _ in range(2)]

        with profile() as _:
            # Inputs which were allocated before profiling began
            for x in inputs:
                _ = model(x)

            # Inputs which were allocated after profiling began
            for _ in range(2):
                x = torch.ones((2, 2), device=device)
                inputs.append(x)
                _ = model(x)
        prof_dir = ProfPathCreator().get_prof_dir()
        memory_profile = MemoryProfile(prof_dir)
        PathManager.remove_path_safety(prof_dir)

        for x in inputs:
            categories = self._lookup_tensor_categories(x, memory_profile)
            self.assertGreater(len(categories), 0)
            self.assertTrue(
                all(i == Category.INPUT for i in categories.values()),
                categories,
            )

        snapshot = memory_profile._category_snapshot()
        self.assertTrue(Category.INPUT in snapshot.values())

    def test_inputs_fwd_lazy(self):
        model = torch.nn.Sequential(LazyLinear(2, 2), LazyLinear(2, 1)).to(device)
        inputs = [torch.ones((2, 2), device=device) for _ in range(2)]

        with profile() as _:
            # Inputs which were allocated before profiling began
            for x in inputs:
                _ = model(x)

            # Inputs which were allocated after profiling began
            for _ in range(2):
                x = torch.ones((2, 2), device=device)
                inputs.append(x)
                _ = model(x)
        prof_dir = ProfPathCreator().get_prof_dir()
        memory_profile = MemoryProfile(prof_dir)
        PathManager.remove_path_safety(prof_dir)

        # For now we can't make any meaningful statements without a backward
        # pass. Here we simply ensure that passes don't generate false positive
        # category classifications.
        for x in inputs:
            categories = self._lookup_tensor_categories(x, memory_profile)
            self.assertGreater(len(categories), 0)
            self.assertTrue(all(i is None for i in categories.values()), categories)

        snapshot = memory_profile._category_snapshot()
        self.assertFalse(Category.INPUT in snapshot.values())

    def test_inputs_fwd_bwd(self):
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1)).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        inputs_targets = [(torch.ones((2, 2), device=device), torch.rand((2, 1), device=device)) for _ in range(2)]

        def fwd_bwd_step(x, targets):
            y = model(x)
            torch.nn.functional.mse_loss(y, targets).backward()
            optimizer.step()
            optimizer.zero_grad()

        with profile() as _:
            # Inputs which were allocated before profiling began
            for x, targets in inputs_targets:
                fwd_bwd_step(x, targets)

            # Inputs which were allocated after profiling began
            for _ in range(2):
                x = torch.ones((2, 2), device=device)
                targets = torch.rand((2, 1), device=device)
                inputs_targets.append((x, targets))
                fwd_bwd_step(x, targets)
        prof_dir = ProfPathCreator().get_prof_dir()
        memory_profile = MemoryProfile(prof_dir)
        PathManager.remove_path_safety(prof_dir)

        def check(t):
            categories = self._lookup_tensor_categories(t, memory_profile)
            self.assertGreater(len(categories), 0)
            self.assertTrue(
                all(i == Category.INPUT for i in categories.values())
            )

        for x, targets in inputs_targets:
            check(x)
            check(targets)

    def test_lazily_initialized(self) -> None:
        model = torch.nn.Sequential(
            torch.nn.Linear(2, 2),
            torch.nn.ReLU(),
            LazyLinear(2, 2),
            torch.nn.ReLU(),
            torch.nn.Linear(2, 1),
        ).to(device)

        self.assertEqual(len(list(model.parameters())), 4)

        def inner_fn():
            y = model(torch.ones((2, 2), device=device))
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            optimizer.zero_grad()
            torch.nn.functional.mse_loss(y, torch.rand((2, 1), device=device)).backward()
            optimizer.step()

        self._run_and_check_parameters_and_gradients(inner_fn=inner_fn, model=model)
        self.assertEqual(len(list(model.parameters())), 6)

    def test_manual_optimizer_step(self) -> None:
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1)).to(device)

        def inner_fn():
            y = model(torch.ones((2, 2), device=device))
            torch.nn.functional.mse_loss(y, torch.rand((2, 1), device=device)).backward()

            with torch.no_grad():
                for p in model.parameters():
                    grad = p.grad
                    self.assertIsNotNone(grad)
                    p.add_(grad, alpha=-0.1)

        self._run_and_check_parameters_and_gradients(inner_fn=inner_fn, model=model)

    def test_categories_e2e_simple_fwd(self) -> None:
        w0 = torch.ones((1,), requires_grad=True, device=device)
        w1 = torch.ones((1,), requires_grad=True, device=device)

        def step_fn(_):
            x = torch.ones((2, 2), device=device)
            y = torch.cat([x * w0, x * w1], dim=1)

        # NOTE: We expect that all unknown categories. This is simply a sanity
        #       check to ensure that we do not over-label.
        self.assertExpectedInline(
            self._run_and_format_categories(step_fn),
            """\
            aten::ones                                                                             -> 0 (???)
            aten::mul.Tensor                         0 (???), 1 (???)                              -> 2 (???)
            aten::mul.Tensor                         0 (???), 3 (???)                              -> 4 (???)
            aten::cat                                2 (???), 4 (???)                              -> ???""",
        )

    def test_categories_e2e_simple_fwd_bwd(self) -> None:
        w0 = torch.ones((1,), requires_grad=True, device=device)
        w1 = torch.ones((1,), requires_grad=True, device=device)

        def step_fn(mark_region):
            x = torch.ones((2, 2), device=device)
            targets = torch.ones((2, 4), device=device)

            mark_region("Forward & loss")
            y = torch.cat([x * w0, x * w1], dim=1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(y, targets)

            mark_region("Backward")
            loss.backward()

        self.assertExpectedInline(
            self._run_and_format_categories(step_fn),
            """\
            """,
        )

    def test_categories_e2e_simple_fwd_bwd_step(self) -> None:
        w0 = torch.ones((1,), requires_grad=True, device=device)
        w1 = torch.ones((1,), requires_grad=True, device=device)
        optimizer = torch.optim.SGD([w0, w1], lr=0.1)

        def step_fn(mark_region):
            x = torch.ones((2, 2), device=device)
            targets = torch.ones((2, 4), device=device)

            mark_region("Forward & loss")
            y = torch.cat([x * w0, x * w1], dim=1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(y, targets)

            mark_region("Backward")
            loss.backward()

            mark_region("Optimizer")
            optimizer.step()
            optimizer.zero_grad()

        self.assertExpectedInline(
            self._run_and_format_categories(step_fn),
            """\
            """,
        )

    def test_categories_e2e_simple_module_fwd(self) -> None:
        model = torch.nn.Linear(2, 4, bias=True).to(device)
        self.assertExpectedInline(
            self._run_and_format_categories(lambda _: model(torch.ones((2, 2), device=device))),
            """\
            aten::ones                                                                             -> 0 (INPUT)
            aten::t                                  1 (PARAMETER)                                 -> 1 (PARAMETER)
            aten::addmm                              2 (PARAMETER), 0 (INPUT), 1 (PARAMETER)       -> ???""",
        )

    def test_categories_e2e_simple_module_fwd_bwd(self) -> None:
        model = torch.nn.Linear(2, 1, bias=True).to(device)

        def step_fn(mark_region):
            mark_region("Forward & loss")
            loss = model(torch.ones((2, 2), device=device)).sum()

            mark_region("Backward")
            loss.backward()

        self.assertExpectedInline(
            self._run_and_format_categories(step_fn),
            """\

            -- Forward & loss ---------------------------------------------------------------------------------------
            aten::ones                                                                             -> 0 (INPUT)
            aten::t                                  1 (PARAMETER)                                 -> 1 (PARAMETER)
            aten::addmm                              2 (PARAMETER), 0 (INPUT), 1 (PARAMETER)       -> 3 (ACTIVATION)
            aten::sum                                3 (ACTIVATION)                                -> 4 (ACTIVATION)

            -- Backward ---------------------------------------------------------------------------------------------
            aten::ones_like                          4 (ACTIVATION)                                -> 6 (ACTIVATION)
            aten::expand                             6 (ACTIVATION)                                -> 6 (ACTIVATION)
            aten::t                                  6 (ACTIVATION)                                -> 6 (ACTIVATION)
            aten::mm                                 6 (ACTIVATION), 0 (INPUT)                     -> 7 (GRADIENT)
            aten::t                                  7 (GRADIENT)                                  -> 7 (GRADIENT)
            aten::sum.dim_IntList                    6 (ACTIVATION)                                -> 9 (GRADIENT)
            aten::view                               9 (GRADIENT)                                  -> 9 (GRADIENT)
            aten::detach                             9 (GRADIENT)                                  -> 9 (GRADIENT)
            aten::detach                             9 (GRADIENT)                                  -> ???
            aten::t                                  7 (GRADIENT)                                  -> 7 (GRADIENT)
            aten::detach                             7 (GRADIENT)                                  -> 7 (GRADIENT)
            aten::detach                             7 (GRADIENT)                                  -> ???""",
        )

    def test_categories_e2e_simple_module_fwd_bwd_step(self) -> None:
        model = torch.nn.Linear(2, 1, bias=True).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

        def step_fn(mark_region):
            mark_region("Forward & loss")
            loss = model(torch.ones((2, 2), device=device)).sum()

            mark_region("Backward")
            loss.backward()

            mark_region("Optimizer")
            optimizer.step()
            optimizer.zero_grad()

        self.assertExpectedInline(
            self._run_and_format_categories(step_fn),
            """\
""",
        )

    def test_categories_e2e_sequential_fwd(self) -> None:
        model = torch.nn.Sequential(
            torch.nn.Linear(2, 4, bias=True),
            torch.nn.ReLU(),
            torch.nn.Linear(4, 4, bias=False),
            torch.nn.Softmax(dim=1),
        ).to(device)
        self.assertExpectedInline(
            self._run_and_format_categories(lambda _: model(torch.ones((2, 2), device=device))),
            """\
            """,
        )

    def test_categories_e2e_sequential_fwd_bwd(self) -> None:
        model = torch.nn.Sequential(
            torch.nn.Linear(2, 4, bias=True),
            torch.nn.ReLU(),
            torch.nn.Linear(4, 4, bias=False),
            torch.nn.Softmax(dim=1),
        ).to(device)

        def step_fn(mark_region):
            x = torch.ones((2, 2), device=device)
            targets = torch.ones((2, 4), requires_grad=True, device=device)

            mark_region("Forward")
            y = model(x)

            mark_region("Loss")
            loss = torch.sum((y - targets) ** 2).mean()

            mark_region("Backward")
            loss.backward()

        self.assertExpectedInline(
            self._run_and_format_categories(step_fn),
            """\
""",
        )

    def test_memory_timeline(self) -> None:
        model = torch.nn.Sequential(
            torch.nn.Linear(64, 512, bias=True),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 512, bias=False),
            torch.nn.Softmax(dim=1),
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)

        with profile() as _:
            x = torch.ones((1024, 64), device=device)
            targets = torch.ones((1024, 512), device=device)
            y = model(x)
            loss = torch.nn.functional.mse_loss(y, targets)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        prof_dir = ProfPathCreator().get_prof_dir()
        memory_profile = MemoryProfile(prof_dir)
        PathManager.remove_path_safety(prof_dir)

        timeline = memory_profile.timeline
        times = tuple(t for t, _, _, _ in timeline)
        self.assertTrue(all(t1 >= t0 for t0, t1 in zip(times, times[1:])), times)
        self.assertTrue(
            all(
                (t == -1) if action == Action.PREEXISTING else (t > 0)
                for t, action, _, _ in timeline
            )
        )

        def category_name(category):
            return category.name if category else "???"

        def format_action(action, key, version):
            category = memory_profile._categories.get(key, version)
            if action == Action.INCREMENT_VERSION:
                new_category = memory_profile._categories.get(key, version + 1)
                if category != new_category:
                    return f"{category_name(category)} -> {category_name(new_category)}"
            return category_name(category)

        def format_size(size: int):
            if size < 1024:
                return f"{size / 1024:3.1f} kB"
            return f"{size // 1024} kB"

        # We generate sequential IDs for Tensors; however platforms vary
        # slightly in the exact computation executed. If this results in
        # tensor creation the IDs will be shifted and the unit test will fail.
        # (Even though the behavior we're testing is unchanged.) To correct for
        # this we assign sequential numbers to the tensors which are actually
        # tested, effectively suppressing the extraneous implementation details.
        id_map = {}

        def id_for_testing(key):
            if isinstance(key, TensorKey):
                return id_map.setdefault(key.storage.allocation_id, len(id_map))
            else:
                return id_map.setdefault(-1, len(id_map))

        lines = [
            f"{action.name.lower():<25}  {format_action(action, key, version):<25}  "
            f"{id_for_testing(key):>3}(v{version}) {format_size(size):>15}"
            for _, action, (key, version), size in timeline
            # We generally don't care about tiny allocations during memory
            # profiling and they add a lot of noise to the unit test.
            if size > 512
        ]

        self.assertExpectedInline(
            textwrap.indent("\n".join(lines), " " * 12),
            """\
            """,
        )

    def test_memory_timeline_no_id(self) -> None:
        x = torch.ones((1024,), device=device)

        with profile() as _:
            # We never see `x` used so we don't know the storage is for a
            # Tensor, but we do still see the free event.
            del x

            # For empty we see the allocation and free, but not any use.
            # So this also cannot be identified as a Tensor.
            y = torch.empty((64,), device=device)
            del y

            z = torch.empty((256,), device=device)
            z.view_as(z)  # Show `z` to the profiler
            del z
        prof_dir = ProfPathCreator().get_prof_dir()
        memory_profile = MemoryProfile(prof_dir)
        PathManager.remove_path_safety(prof_dir)

        expected = [
            # x
            (Action.PREEXISTING, 4096 + 512),
            (Action.DESTROY, 4096 + 512),
            # y
            (Action.CREATE, 512),
            (Action.DESTROY, 512),
            # z
            (Action.CREATE, 1024 + 512),
            (Action.DESTROY, 1024 + 512),
        ]

        actual = [(action, size) for _, action, _, size in memory_profile.timeline]

        self.assertEqual(
            actual,
            expected,
            f"expected does not match actual: {actual}",
        )


if __name__ == "__main__":
    run_tests()