import os

# Some ops (e.g. aten.matmul_backward) only get their NPU meta registration when
# compatible impl mode is enabled. This env var is read at torch_npu import time,
# so it must be set before importing torch_npu.
os.environ.setdefault("TORCH_NPU_USE_COMPATIBLE_IMPL", "1")

import contextlib
import gc
import math
import re
import sys
import unittest
import warnings
import weakref
from io import StringIO

import torch
import torch.nn as nn
import torch._dynamo.config as dynamo_config
from torch._inductor import config
from torch._inductor.compile_fx import compile_fx_inner
from torch._inductor.utils import run_and_get_code
from torch._inductor.test_case import TestCase as InductorTestCase
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing import FileCheck
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.logging_utils import logs_to_string
from torch.utils._python_dispatch import TorchDispatchMode

import torch_npu  # noqa: F401
from torch_npu.npu._graph_tree import get_container

TEST_NPU = torch.npu.is_available()
aten = torch.ops.aten

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_num_partitions(code):
    """Get the number of graph partitions from generated code."""
    code = "".join(code)
    found = re.search(r"partitions=\[(.*)\]", code)
    assert found is not None, "Could not find partitions in generated code"
    partitions = found.group(1)
    return len([p for p in partitions.split(",") if p])


class capture_stderr(list):
    """Replace sys.stderr with a temporary StringIO."""

    def __enter__(self):
        self.sys_stderr = sys.stderr
        self.stringio = StringIO()
        sys.stderr = self.stringio
        return self

    def __exit__(self, *args):
        self.append(str(self.stringio.getvalue()))
        del self.stringio
        sys.stderr = self.sys_stderr


# ---------------------------------------------------------------------------
# Base test class
# ---------------------------------------------------------------------------


class TestCase(InductorTestCase):
    device = "npu"

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._stack = contextlib.ExitStack()
        cls._stack.enter_context(
            config.patch(
                {
                    "debug": True,
                    "cpp.min_chunk_size": 1,
                    "triton.autotune_pointwise": False,
                    "implicit_fallbacks": False,
                }
            )
        )

    @classmethod
    def tearDownClass(cls):
        cls._stack.close()
        super().tearDownClass()

    def setUp(self):
        torch._dynamo.reset()
        super().setUp()

    def tearDown(self):
        super().tearDown()
        torch._dynamo.reset()


# ===========================================================================
# Graph Partition Tests — Codegen correctness
# (ported from test_torchinductor.py, device-agnostic via self.device)
# ===========================================================================


@unittest.skipIf(not TEST_NPU, "requires NPU")
class TestGraphPartitionCodegen(TestCase):
    """Tests that graph partition generates correct code and produces correct
    results. These tests do NOT verify npugraph tree state."""

    @config.patch("graph_partition", True)
    def test_graph_partition_no_inputs(self):
        def foo():
            torch.manual_seed(3)
            return torch.randint(0, 5, (5,))

        foo = torch.compile(foo)
        foo()

    @config.patch("graph_partition", True)
    def test_graph_partition_mutation_real_name(self):
        def f(x, y, z, other):
            mul = x * y
            diag = torch.diagonal(mul)
            diag.copy_(other)
            # force graph partition by device copy
            u = diag.cpu().to(self.device)
            return torch.mm(mul, z) + u + diag

        inps = (
            torch.randn(3, 3, device=self.device),
            torch.randn(3, 3, device=self.device),
            torch.randn(3, 3, device=self.device),
            torch.randn(3, device=self.device),
        )

        eager_out = f(*inps)
        compiled_f = torch.compile(f)
        compiled_out = compiled_f(*inps)
        torch.testing.assert_close(eager_out, compiled_out)

    @config.patch("graph_partition", True)
    def test_graph_partition_arange1(self):
        def fn(step, device):
            return torch.arange(512, -512, step, device=device)

        compiled_fn = torch.compile(fn)

        for step in (-1, -1.0):
            expect = fn(step, "cpu")
            actual = compiled_fn(step, "cpu")
            self.assertEqual(expect, actual)

        self.assertEqual(expect, actual)

    @config.patch("graph_partition", True)
    def test_graph_partition_arange2(self):
        def fn(x):
            return torch.arange(0.1, 8.0001, 1, dtype=x.dtype, device=x.device)

        compiled_fn = torch.compile(fn)

        x = torch.randn(1, device=self.device, dtype=torch.float32)
        self.assertEqual(fn(x), compiled_fn(x))

        x = torch.ones(1, device=self.device, dtype=torch.int64)
        self.assertEqual(fn(x), compiled_fn(x))

    @config.patch("graph_partition", True)
    def test_graph_partition_argmax(self):
        def fn():
            a = torch.zeros([2, 2])
            b = a.argmax(0)
            return b.float().mean()

        compiled_fn = torch.compile(fn)
        self.assertEqual(fn(), compiled_fn())

    @config.patch("graph_partition", True)
    def test_graph_partition_both_scalars(self):
        def fn(a, b):
            return (
                aten.add(a, b),
                aten.add(b, a),
                aten.sub(a, b),
                aten.sub(b, a),
                aten.mul(a, b),
                aten.mul(b, a),
            )

        compiled_fn = torch.compile(fn)
        self.assertEqual(fn(4, 3.3), compiled_fn(4, 3.3))

    @unittest.skip(
        "Same root cause as custom_op_no_split / custom_op_dynamoc_shapes: "
        "NPU dynamic shape codegen hardcodes kernel numel "
        "(torch_npu/_inductor/codegen/triton.py:add_numel_to_call_args downgrades "
        "symbolic numel_expr to Integer in subs). After a dynamic recompile, the "
        "kernel mask uses the first-compile numel, leaving later-shape elements "
        "unprocessed. Verified independent of graph_partition / npugraph / "
        "as_strided alignment - only NPU triton path errs, PTA fallback is correct."
    )
    @config.patch("graph_partition", True)
    @config.patch(assume_aligned_inputs=False)
    def test_graph_partition_misaligned_input(self):
        def fn(x):
            return x.cos() * x.sin()

        fn_c = torch.compile(fn, mode="reduce-overhead", dynamic=True)

        for size, stride, offset in (
            ((32, 32), (32, 1), 4),
            ((48, 48), (48, 1), 4),
            ((64, 64), (64, 1), 5),
        ):
            torch.manual_seed(42)
            base = torch.randn(
                64 * 64 + 64,
                dtype=torch.float32,
                device=self.device,
                requires_grad=True,
            )
            torch.manual_seed(42)
            base_ref = torch.randn(
                64 * 64 + 64,
                dtype=torch.float32,
                device=self.device,
                requires_grad=True,
            )

            inp = torch.as_strided(base, size, stride, offset)
            inp_ref = torch.as_strided(base_ref, size, stride, offset)

            inp.requires_grad_(True)
            inp_ref.requires_grad_(True)

            res = fn_c(inp)
            ref = fn(inp_ref)
            self.assertEqual(ref, res)

            res.sum().backward()
            ref.sum().backward()
            self.assertEqual(base.grad, base_ref.grad)

    @config.patch("graph_partition", True)
    def test_graph_partition_constant_tensor1(self):
        def fn():
            a = torch.zeros([1, 2], dtype=torch.int32)
            a = a + a
            b = a.to(dtype=torch.float32)
            return b * 0.8

        compiled_fn = torch.compile(fn)
        self.assertEqual(fn(), compiled_fn())

    @config.patch("graph_partition", True)
    def test_graph_partition_constant_tensor2(self):
        def fn(x):
            return torch.tensor(list(range(2, 40, 2)), device=self.device) + x

        compiled_fn = torch.compile(fn)
        x = torch.randn(1, device=self.device)
        self.assertEqual(fn(x), compiled_fn(x))

    @config.patch("graph_partition", True)
    def test_graph_partition_scalar_inputs(self):
        def fn(a, b):
            return (
                aten.div(a, b, rounding_mode=None),
                aten.div(a * 0.5, b, rounding_mode=None),
                aten.div(a, b * 1.0, rounding_mode=None),
                aten.div(a, b, rounding_mode="floor"),
                aten.div(a, b, rounding_mode="trunc"),
                a / b,
                a // b,
            )

        compiled_fn = torch.compile(fn)
        self.assertEqual(fn(1024, 100), compiled_fn(1024, 100))

    @config.patch("graph_partition", True)
    def test_graph_partition_unbacked_symint_as_output(self):
        def nested(x, repeats):
            rank = torch.arange(repeats.numel(), device=x.device)
            index = rank.repeat_interleave(repeats, dim=0)
            return torch.index_select(x, index=index, dim=0)

        example_inputs = (
            torch.randn((32, 64), device=self.device),
            repeats := torch.tensor([5, 10, 15], device=self.device),
        )
        torch._dynamo.mark_dynamic(repeats, 0)

        nested_opt = torch.compile(nested, backend="inductor")

        expect = nested(*example_inputs)
        actual = nested_opt(*example_inputs)
        self.assertEqual(expect, actual)

    @config.patch("graph_partition", True)
    def test_graph_partition_refcount(self):
        # Trigger NPU backend registration: compile_fx_inner is a low-level
        # entry that bypasses dynamo's lazy loading of torch_npu._inductor,
        # so without this warmup get_wrapper_codegen_for_device('npu') returns
        # None and init_wrapper_code asserts "Device npu not supported".
        @torch.compile
        def _warmup(x):
            return x + 1
        _warmup(torch.ones(2, device=self.device))

        contexts = [
            contextlib.nullcontext,
            lambda: config.patch({"triton.cudagraphs": True}),
        ]

        for context in contexts:
            with context():
                inps = [
                    torch.rand([5, 5]).to(self.device),
                    torch.rand([5, 5]).to(self.device),
                ]
                inp_refs = [weakref.ref(inp) for inp in inps]

                def fn(x, y):
                    a = x + y
                    return (a @ a,)

                fn_fx = make_fx(fn)(inps[0], inps[1])
                fn_compiled = compile_fx_inner(fn_fx, inps)

                matmul_seen = False

                class TestRefMode(TorchDispatchMode):
                    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                        kwargs = kwargs if kwargs else {}

                        nonlocal inps
                        nonlocal inp_refs
                        nonlocal matmul_seen

                        gc.collect()
                        if func is aten.mm.out:
                            matmul_seen = True
                            assert len(inps) == 0
                            assert inp_refs[0]() is None
                            assert inp_refs[1]() is None

                        return func(*args, **kwargs)

                with TestRefMode():
                    fn_compiled(inps)

                # do an extra run to make sure we are deallocating on warmup and record
                inps.extend(
                    [
                        torch.rand([5, 5]).to(self.device),
                        torch.rand([5, 5]).to(self.device),
                    ]
                )
                inp_refs.extend([weakref.ref(inp) for inp in inps])
                matmul_seen = False

                with TestRefMode():
                    fn_compiled(inps)

                assert len(inps) == 0

    @config.patch("graph_partition", True)
    def test_graph_partition_pad_dynamic(self):
        def get_same_padding(x: int, k: int, s: int, d: int):
            return max((math.ceil(x / s) - 1) * s + (k - 1) * d + 1 - x, 0)

        def pad_same(x, k, s, d=(1, 1), value=0):
            ih, iw = x.size()[-2:]
            pad_h, pad_w = (
                get_same_padding(ih, k[0], s[0], d[0]),
                get_same_padding(iw, k[1], s[1], d[1]),
            )
            if pad_h > 0 or pad_w > 0:
                x = torch.nn.functional.pad(
                    x,
                    [pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2],
                    value=value,
                )
            return x

        x = torch.randn(2, 24, 110, 110, device=self.device)
        opt = torch.compile(pad_same, dynamic=True)
        res = opt(x, (5, 5), (2, 2))
        self.assertEqual(res, pad_same(x, (5, 5), (2, 2)), atol=0, rtol=0)


# ===========================================================================
# Graph Partition Tests — Runtime & NPU Graph tree integration
# (ported from test_cudagraph_trees.py CudaGraphTreeTests)
# ===========================================================================


@unittest.skipIf(not TEST_NPU, "requires NPU")
class TestGraphPartitionNPU(TestCase):
    """Tests that graph partition works end-to-end with NPU graph trees.
    Many tests verify npugraph tree state (partition count, graph id, etc.).
    """

    def setUp(self):
        super().setUp()
        self.graph_stack = contextlib.ExitStack()
        self.graph_stack.enter_context(
            config.patch(
                {
                    "triton.cudagraphs": True,
                    "triton.cudagraph_trees": True,
                }
            )
        )
        self.graph_stack.enter_context(
            dynamo_config.patch(automatic_dynamic_shapes=True)
        )
        self.device_idx = torch.rand([0], device="npu").device.index
        warnings.filterwarnings("ignore")

    def tearDown(self):
        super().tearDown()
        torch._dynamo.reset()
        gc.collect()
        torch.npu.empty_cache()
        self.graph_stack.close()
        # NPU's TreeManagerContainer holds a strong reference to the tree manager;
        # explicitly clear it so each test sees a fresh manager state under
        # pytest single-process execution.
        from torch_npu.npu._graph_tree import reset_npugraph_trees
        reset_npugraph_trees()
        warnings.resetwarnings()

    def get_manager(self, device_index=None):
        return get_container(
            device_index if device_index else self.device_idx
        ).tree_manager

    # -----------------------------------------------------------------------
    # Basic partition tests
    # -----------------------------------------------------------------------

    def test_graph_partition(self):
        def f(x, y):
            x1 = x + 1
            y1 = y + 1
            y_cpu = y1.cpu() + 1
            z = x @ y
            return x1 + y1 + z + y_cpu.npu()

        x, y = [torch.randn(2, 2, device="npu") for _ in range(2)]
        x_cloned, y_cloned = [tmp.clone() for tmp in [x, y]]
        eager_out = f(x, y)

        f_compiled = torch.compile(f, mode="reduce-overhead")

        for _ in range(5):
            compiled_out = f_compiled(x_cloned, y_cloned)
            self.assertEqual(eager_out, compiled_out)

        # 2 graph partitions lead to 2 npugraphs
        self.assertEqual(self.get_manager().new_graph_id().id, 2)

    def test_graph_partition_simple(self):
        def f(x, y):
            x1 = x + 1
            y1 = y + 1
            y_cpu = y1.cpu() + 1
            z = x @ y
            return x1 + y1 + z + y_cpu.to("npu")

        x, y = [torch.ones(2, 2, device="npu") for _ in range(2)]
        x_cloned, y_cloned = [tmp.clone() for tmp in [x, y]]
        eager_out = f(x, y)

        f_compiled = torch.compile(f)
        compiled_out = f_compiled(x_cloned, y_cloned)
        self.assertEqual(eager_out, compiled_out)

        _, code = run_and_get_code(f_compiled, x_cloned, y_cloned)

        if not config.cpp_wrapper:
            FileCheck().check("def partition_0(args):").check(
                "recursively_apply_fns = runner.recursively_apply_fns"
            ).run(code[0])

    @config.patch("graph_partition", True)
    def test_graph_partition_view_fallback(self):
        def f(x):
            y = x + 1
            z = torch.ops.aten.view.dtype(y, torch.float8_e4m3fn)
            z_cpu = z.cpu()
            u_npu = z_cpu.npu()
            return u_npu

        compiled_f = torch.compile(f, mode="reduce-overhead")

        for _ in range(3):
            x = torch.ones(2, dtype=torch.int32, device="npu")
            eager_out = f(x)
            compiled_out = compiled_f(x)
            # NPU aclnnIsClose does not support float8, compare via int8 view
            self.assertEqual(
                eager_out.view(torch.int8), compiled_out.view(torch.int8)
            )

    @config.patch("graph_partition", True)
    def test_graph_partition_log_message(self):
        def foo(x, y):
            return (x + 1, y + 2)

        foo = torch.compile(foo, mode="reduce-overhead")

        # NPU 2.10 release does not yet contain upstream's `torch._inductor.scheduler`
        # `cudagraphs` artifact log line ("Created N graph partitions: ...");
        # partition messages are still emitted via `torch._inductor.utils` /
        # `perf_hints` (the older path).
        log_stream, ctx = logs_to_string("torch._inductor.utils", "perf_hints")
        with ctx():
            foo(torch.ones([10], device="npu"), torch.ones([20]))

        FileCheck().check_count(
            "cudagraph partition due to non gpu ops",
            1,
            exactly=True,
        ).check_count(
            "cudagraph partition into 2 partitions", 1, exactly=True
        ).run(log_stream.getvalue())

        log_stream, ctx = logs_to_string("torch_npu.aclgraph", "cudagraphs")
        with ctx():
            # trigger recording
            foo(torch.ones([10], device="npu"), torch.ones([20]))
            foo(torch.ones([10], device="npu"), torch.ones([20]))

        FileCheck().check_count(
            "Recording function 0 of graph recording id 0",
            1,
            exactly=True,
        ).run(log_stream.getvalue())

    # -----------------------------------------------------------------------
    # CPU scalar tests
    # -----------------------------------------------------------------------

    @config.patch("graph_partition", True)
    def test_graph_partition_cpu_scalar1(self):
        def f(x, y):
            return x + y

        compiled_f = torch.compile(f, mode="reduce-overhead")

        inputs = (torch.ones(2, 2, device="npu"), torch.ones((), device="cpu"))
        for i in range(3):
            if i == 0:
                _, code = run_and_get_code(compiled_f, *inputs)
                FileCheck().check_count(".copy_", 1, exactly=True).run(code[0])
            else:
                compiled_f(*inputs)
        self.assertEqual(compiled_f(*inputs), f(*inputs))
        self.assertEqual(self.get_manager().new_graph_id().id, 1)

    @config.patch("graph_partition", True)
    def test_graph_partition_cpu_scalar2(self):
        def f(x, y, z):
            return x + y, x + z

        compiled_f = torch.compile(f, mode="reduce-overhead")

        inputs = (
            torch.ones((), device="cpu"),
            torch.ones(2, 2, device="npu"),
            torch.ones(2, 2, device="npu"),
        )
        for i in range(3):
            if i == 0:
                _, code = run_and_get_code(compiled_f, *inputs)
                FileCheck().check_count(".copy_", 1, exactly=True).run(code[0])
            else:
                compiled_f(*inputs)
        self.assertEqual(compiled_f(*inputs), f(*inputs))
        self.assertEqual(self.get_manager().new_graph_id().id, 1)

    @config.patch("graph_partition", True)
    def test_graph_partition_cpu_scalar3(self):
        def f(x, y, cpu_scalar_tensor):
            z = x + y
            z = z + cpu_scalar_tensor
            return z

        compiled_f = torch.compile(f, mode="reduce-overhead")

        inputs = (
            torch.randn(2, 2, device="npu"),
            torch.randn(2, 2, device="npu"),
            torch.tensor(1, device="cpu"),
        )
        for i in range(3):
            if i == 0:
                _, code = run_and_get_code(compiled_f, *inputs)
                FileCheck().check_count(".copy_", 1, exactly=True).run(code[0])
            else:
                compiled_f(*inputs)
        self.assertEqual(compiled_f(*inputs), f(*inputs))
        self.assertEqual(self.get_manager().new_graph_id().id, 1)

    @config.patch("graph_partition", True)
    def test_graph_partition_cpu_scalar4(self):
        # cpu_scalar_tensor is accessed by cpu_scalar2 which is
        # added with a gpu tensor z. This test checks the cpu
        # scalar tensors are still moved in this case.
        def f(x, y, cpu_scalar_tensor):
            cpu_scalar2 = cpu_scalar_tensor + 1
            z = x + y
            z = z + cpu_scalar2
            return z

        compiled_f = torch.compile(f, mode="reduce-overhead")

        inputs = (
            torch.randn(2, 2, device="npu"),
            torch.randn(2, 2, device="npu"),
            torch.tensor(1, device="cpu"),
        )
        for i in range(3):
            if i == 0:
                _, code = run_and_get_code(compiled_f, *inputs)
                FileCheck().check_count(".copy_", 1, exactly=True).run(code[0])
            else:
                compiled_f(*inputs)
        self.assertEqual(compiled_f(*inputs), f(*inputs))
        self.assertEqual(self.get_manager().new_graph_id().id, 1)

    @config.patch("graph_partition", True)
    @config.patch("triton.cudagraph_support_input_mutation", True)
    def test_graph_partition_cpu_scalar_mutation(self):
        # tests that input mutation on a cpu scalar tensor x is correctly
        # handled when moving x to gpu at the beginning of the graph.

        @torch.compile(mode="reduce-overhead")
        def foo(x, y):
            return x.copy_(y)

        x = torch.tensor(1)
        y = torch.tensor(2, device="npu")

        for _ in range(3):
            foo(x, y)

        self.assertEqual(x, torch.tensor(2, device="cpu"))
        self.assertEqual(y, torch.tensor(2, device="npu"))
        self.assertEqual(self.get_manager().new_graph_id().id, 1)

    @config.patch("graph_partition", True)
    def test_graph_partition_cpu_scalar_device_put(self):
        @torch.compile(mode="reduce-overhead")
        def foo(x):
            y = x.to("npu")
            z = y.to("cpu")
            return z

        x = torch.tensor(1)
        for _ in range(3):
            foo(x)

        self.assertEqual(x, torch.tensor(1, device="cpu"))

    @config.patch("graph_partition", True)
    def test_graph_partition_cpu_scalar_multiple(self):
        def f(x, y, z):
            return x + y, x + z

        compiled_f = torch.compile(f, mode="reduce-overhead")

        inputs = (
            torch.ones((), device="cpu"),
            torch.ones((), device="cpu"),
            torch.ones(2, 2, device="npu"),
        )
        for i in range(3):
            if i == 0:
                _, code = run_and_get_code(compiled_f, *inputs)
                FileCheck().check_regex(r".copy_.*True").run(code[0])
                FileCheck().check_count(".copy_", 1, exactly=True).run(code[0])
            else:
                compiled_f(*inputs)
        self.assertEqual(compiled_f(*inputs), f(*inputs))
        self.assertEqual(self.get_manager().new_graph_id().id, 1)

    # -----------------------------------------------------------------------
    # Forward / backward
    # -----------------------------------------------------------------------

    @unittest.skip("NPU vector core runtime error (507035), unrelated to graph_partition/npugraph")
    @config.patch("graph_partition", True)
    def test_graph_partition_forward_backward(self):
        class Mod(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(16, 16)

            def forward(self, x):
                x1 = x + 1
                y1 = x + 2
                y_cpu = y1.cpu() + 1
                z = x @ y1
                inp = x1 + y1 + z + y_cpu.npu()
                return self.linear(inp)

        model = Mod().npu()
        input_data = torch.randn(16, 16).npu()
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        compiled_model = torch.compile(model, mode="reduce-overhead")

        for _ in range(5):
            output = compiled_model(input_data)
            loss = criterion(output, torch.randint(0, 10, (16,)).npu())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # 2 graph partitions lead to 2 fwd npugraphs and 1 bwd npugraph
        self.assertEqual(self.get_manager().new_graph_id().id, 3)

    @config.patch("graph_partition", True)
    def test_graph_partition_cpu_only(self):
        class Mod(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(16, 16)

            def forward(self, x):
                x1 = x + 1
                y1 = x + 2
                y_cpu = y1 + 1
                z = x @ y1
                inp = x1 + y1 + z + y_cpu
                return self.linear(inp)

        model = Mod().cpu()
        input_data = torch.randn(16, 16).cpu()
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        compiled_model = torch.compile(model, mode="default")

        for _ in range(5):
            output = compiled_model(input_data)
            loss = criterion(output, torch.randint(0, 10, (16,)).cpu())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # 0 npugraph since all ops are on cpu
        self.assertEqual(self.get_manager() is None, True)

    @config.patch("graph_partition", True)
    def test_graph_partition_forward_with_skipped_cudagraphed_backward(self):
        @torch.compile(mode="reduce-overhead")
        def foo(x):
            return x * x * x

        for _ in range(3):
            inp = torch.rand([20, 20], device="npu", requires_grad=True)
            out = foo(inp)

            with config.patch(always_complex_memory_overlap_TESTING_ONLY=True):
                back_inp = torch.empty_strided([20, 20], [0, 1], device="npu")
                out.backward(back_inp)

        # we should not have npugraph'd the backwards
        new_id = self.get_manager().new_graph_id().id
        self.assertEqual(new_id, 1)

        self.assertFalse(self.get_manager().running_forwards_with_pending_backwards)

    @config.patch("graph_partition", True)
    def test_graph_partition_forward_backward_not_called(self):
        # tests saved tensor is handled correctly
        def foo(x, y):
            x_out = x * x * x
            torch._dynamo.graph_break()
            y_out = y * y * y
            return x_out, y_out

        foo = torch.compile(foo, mode="reduce-overhead")

        for _ in range(3):
            inps = [
                torch.rand([20, 20], requires_grad=True, device="npu")
                for _ in range(2)
            ]
            x_out, y_out = foo(inps[0], inps[1])
            x_out.sum().backward()

        self.assertFalse(self.get_manager().running_forwards_with_pending_backwards)

        # we should not have npugraph'd the y backward
        new_id = self.get_manager().new_graph_id().id
        self.assertEqual(new_id, 3)

    # -----------------------------------------------------------------------
    # reduce-overhead mode effectiveness
    # -----------------------------------------------------------------------

    @config.patch("graph_partition", True)
    @config.patch("triton.cudagraphs", False)
    def test_graph_partition_reduce_overhead_mode_effectiveness(self):
        # test that `mode="reduce-overhead"` still controls whether
        # npugraph is applied. i.e., npugraph is not applied when
        # mode="default".
        def f(x, y):
            x1 = x + 1
            y1 = y + 1
            y_cpu = y1.cpu() + 1
            z = x @ y
            return x1 + y1 + z + y_cpu.npu()

        x, y = [torch.randn(2, 2, device="npu") for _ in range(2)]

        f_compiled = torch.compile(f)
        for _ in range(5):
            _out = f_compiled(x, y)
        self.assertEqual(self.get_manager() is None, True)

    # -----------------------------------------------------------------------
    # Dynamic shapes
    # -----------------------------------------------------------------------

    @config.patch("graph_partition", True)
    def test_graph_partition_dynamic_shapes(self):
        def foo(x):
            return x + 1

        compiled_foo = torch.compile(foo, mode="reduce-overhead", fullgraph=True)

        for input_shape in range(1, 4):
            for _ in range(3):
                compiled_foo(torch.randn(input_shape, device="npu"))

        # 3 npugraphs for 3 input shapes
        self.assertEqual(self.get_manager().new_graph_id().id, 3)

    @config.patch("graph_partition", True)
    def test_graph_partition_cpu_op_and_dynamic_shapes(self):
        def f(x, y):
            x1 = x + 1
            y1 = y + 1
            y_cpu = y1.cpu() + 1
            z = x @ y
            return x1 + y1 + z + y_cpu.npu()

        f_compiled = torch.compile(f)
        x, y = torch.ones(3, 3, device="npu"), torch.randn(3, 3, device="npu")
        for _ in range(3):
            compiled_out = f_compiled(x, y)
            self.assertEqual(compiled_out, f(x, y))

        x, y = torch.ones(4, 4, device="npu"), torch.randn(4, 4, device="npu")
        for _ in range(3):
            compiled_out = f_compiled(x, y)
            self.assertEqual(compiled_out, f(x, y))

        # 4 npugraphs, due to (2 dynamic shapes) x (2 graph partitions)
        self.assertEqual(self.get_manager().new_graph_id().id, 4)

    # -----------------------------------------------------------------------
    # Symint tests
    # -----------------------------------------------------------------------

    @config.patch("graph_partition", True)
    def test_graph_partition_symint(self):
        def f(x, y):
            x1 = x + 1
            y1 = y + 1
            y_cpu = y1.cpu() + 1
            z = x @ y
            return x1 + y1 + z + y_cpu.to("npu")

        f_compiled = torch.compile(f)
        x, y = torch.ones(3, 3, device="npu"), torch.randn(3, 3, device="npu")
        compiled_out = f_compiled(x, y)
        self.assertEqual(compiled_out, f(x, y))

        x, y = torch.ones(4, 4, device="npu"), torch.randn(4, 4, device="npu")
        compiled_out = f_compiled(x, y)
        self.assertEqual(compiled_out, f(x, y))

    @unittest.skip("NPU triton codegen raises CantSplit() without args required by upstream signature")
    @config.patch("graph_partition", True)
    def test_graph_partition_symint_cat_backward(self):
        def f(x, w):
            y = torch.cat((x, x), dim=0)
            z = y @ w
            return z @ z.T

        compiled_f = torch.compile(f)

        for shape in (2, 3):
            torch.manual_seed(42)
            eager_x = torch.randn(shape, 2, device="npu")
            eager_w = torch.randn(2, 2, device="npu", requires_grad=True)
            torch.manual_seed(42)
            compiled_x = torch.randn(shape, 2, device="npu")
            compiled_w = torch.randn(2, 2, device="npu", requires_grad=True)

            f(eager_x, eager_w).sum().backward()
            compiled_f(compiled_x, compiled_w).sum().backward()
            self.assertEqual(eager_w.grad, compiled_w.grad)

    @dynamo_config.patch("capture_dynamic_output_shape_ops", True)
    @config.patch(implicit_fallbacks=True)
    @config.patch("graph_partition", True)
    def test_graph_partition_symint_from_nested_indirect_indexing(self):
        def nested(x, repeats):
            rank = torch.arange(repeats.numel(), device=x.device)
            index = rank.repeat_interleave(repeats, dim=0)
            return torch.index_select(x, index=index, dim=0)

        example_inputs = (
            torch.randn((32, 64), device="npu"),
            repeats := torch.tensor([5, 10, 15], device="npu"),
        )
        torch._dynamo.mark_dynamic(repeats, 0)  # create backed symint

        nested_opt = torch.compile(nested, backend="inductor")

        expect = nested(*example_inputs)
        actual = nested_opt(*example_inputs)
        self.assertEqual(expect, actual)

    @config.patch("graph_partition", True)
    def test_graph_partition_symint_from_mutation_index(self):
        x = torch.zeros(7, device="npu")

        def fn(n, a):
            a[n] = -1
            return a

        opt_fn = torch.compile(fn, fullgraph=True)

        for n in range(2, x.shape[0]):
            opt_fn(n, x)
            self.assertEqual(x[n], -1)

        # Negative index triggers new compilation.
        opt_fn(-x.shape[0], x)
        self.assertEqual(x[0], -1)

    @config.patch("graph_partition", True)
    def test_graph_partition_unbacked_symint(self):
        def f(x, y):
            x1 = x + 1
            y1 = y + 1
            y_cpu = y1.cpu() + 1
            z = x @ y
            return x1 + y1 + z + y_cpu.to("npu")

        f_compiled = torch.compile(f)
        x, y = torch.ones(3, 3, device="npu"), torch.randn(3, 3, device="npu")

        torch._dynamo.decorators.mark_unbacked(x, 0)
        torch._dynamo.decorators.mark_unbacked(y, 1)

        compiled_out = f_compiled(x, y)
        eager_out = f(x, y)
        self.assertEqual(compiled_out, eager_out)

    @config.patch("graph_partition", True)
    def test_graph_partition_dynamic_scalar_inputs(self):
        def f(x, y, integer):
            x1 = x + 1
            y1 = y + 1
            y_cpu = y1.cpu() + 1
            z = x @ y
            z += integer
            return x1 + y1 + z + y_cpu.to("npu")

        f_compiled = torch.compile(f)
        x, y = torch.ones(3, 3, device="npu"), torch.randn(3, 3, device="npu")

        torch._dynamo.decorators.mark_unbacked(x, 0)
        torch._dynamo.decorators.mark_unbacked(y, 1)

        compiled_out = f_compiled(x, y, 5)
        self.assertEqual(compiled_out, f(x, y, 5))

        compiled_out = f_compiled(x, y, 6)
        self.assertEqual(compiled_out, f(x, y, 6))

    @config.patch("graph_partition", True)
    @dynamo_config.patch("capture_scalar_outputs", True)
    def test_graph_partition_item(self):
        def f(x):
            y = x + 1
            scalar = y.item()
            return x + y + scalar

        compiled_f = torch.compile(f)
        compiled_out = compiled_f(torch.tensor(1, device="npu"))
        self.assertEqual(compiled_out, f(torch.tensor(1, device="npu")))

    @unittest.skip(
        "NPU SplitTiling cannot compare unbacked symint with constant; "
        "torch_npu/_inductor/codegen/split_tiling.py meet_stop_condition uses "
        "Python `>=` on symbolic numel, which raises SymPy TypeError on `3*u0 >= 40`."
    )
    @config.patch("graph_partition", True)
    @dynamo_config.patch("capture_scalar_outputs", True)
    def test_graph_partition_unbacked_symint_multi_output_layout(self):
        def f(p, size_tensor):
            size_val = size_tensor.item()
            b = torch.ones([size_val, 3], device="npu")

            def true_fn(x):
                return torch.cos(x), torch.cos(x) + 1

            def false_fn(x):
                return torch.sin(x), torch.sin(x) + 1

            cond_out = torch.cond(p, true_fn, false_fn, [b])
            return cond_out[0] + cond_out[1]

        compiled_f = torch.compile(f)

        p = torch.tensor([True], device="npu")
        size_tensor = torch.tensor(2, device="npu")
        eager_out = f(p, size_tensor)
        compiled_out = compiled_f(p, size_tensor)
        self.assertEqual(eager_out, compiled_out)

    # -----------------------------------------------------------------------
    # Misc
    # -----------------------------------------------------------------------

    @config.patch("graph_partition", True)
    def test_graph_partition_foreach_op(self):
        def fn(a0, a1):
            c = torch._foreach_abs([a0, a1])
            return torch.mul(c[0], a0)

        compiled_fn = torch.compile(fn)

        a0 = torch.randn(2, 3, device="npu")
        a1 = torch.randn(2, 3, device="npu")
        eager_out = fn(a0, a1)
        compiled_out = compiled_fn(a0, a1)
        self.assertEqual(eager_out, compiled_out)

    @config.patch("graph_partition", True)
    def test_graph_partition_condition_op(self):
        def f(p, b):
            def true_fn(x):
                return torch.cos(x)

            def false_fn(x):
                return torch.sin(x)

            return torch.cond(p, true_fn, false_fn, [b])

        compiled_f = torch.compile(f)

        # static shape
        p = torch.tensor([True], device="npu")
        a = torch.ones([2, 3], device="npu")
        eager_out = f(p, a)
        compiled_out = compiled_f(p, a)
        self.assertEqual(eager_out, compiled_out)

        # dynamic shape with backed symint
        p = torch.tensor([True], device="npu")
        a = torch.ones([4, 5], device="npu")
        eager_out = f(p, a)
        compiled_out = compiled_f(p, a)
        self.assertEqual(eager_out, compiled_out)

    @config.patch("graph_partition", True)
    def test_graph_partition_buffer_reuse(self):
        def f(x, y):
            x1 = x + 1
            y1 = y + 1
            y_cpu = y1.cpu() + 1
            z = x1 + y1 + x @ y
            u = (y_cpu.to("npu") + 2) @ y + 3
            u_cpu = u.cpu() + 2
            return z + u_cpu.to("npu")

        x, y = [torch.ones(2, 2, device="npu") for _ in range(2)]
        x_cloned, y_cloned = [tmp.clone() for tmp in [x, y]]
        eager_out = f(x, y)

        f_compiled = torch.compile(f)
        compiled_out = f_compiled(x_cloned, y_cloned)
        self.assertEqual(eager_out, compiled_out)

    @config.patch("graph_partition", True)
    def test_graph_partition_fused_scheduler_node(self):
        def foo(x):
            x = x * 20
            x_alias = x[0]
            y = x * 10
            y_alias = y[0]
            torch._dynamo.graph_break()
            ind = torch.tensor(4, device="npu")
            x_alias2 = x[ind:]
            y_alias2 = y[ind:]
            return x, x_alias, x_alias2, y_alias, y_alias2

        compiled_foo = torch.compile(foo)
        x = torch.rand([20, 20], device="npu")

        eager_out = foo(x)
        compiled_out = compiled_foo(x)
        self.assertEqual(eager_out, compiled_out)

    # Use autotune_at_compile_time=True to test standalone_compile
    @parametrize("autotune_at_compile_time", [True, False])
    @config.patch("graph_partition", True)
    def test_graph_partition_kernel_reuse(self, autotune_at_compile_time):
        def foo(x):
            # partition 1
            x1 = x @ x
            y1 = x1 + 1
            z_cpu = y1.cpu() + 1
            # partition 2
            # partition 2 should reuse the fused triton kernel generated
            # in partition 1
            x2 = z_cpu.to("npu") @ z_cpu.to("npu")
            y2 = x2 + 1
            return y1, y2

        with config.patch(
            "triton.autotune_at_compile_time", autotune_at_compile_time
        ):
            compiled_foo = torch.compile(foo)
            x = torch.randn((20, 20), device="npu")
            eager_out = foo(x)
            compiled_out, code = run_and_get_code(compiled_foo, x)
            self.assertEqual(eager_out, compiled_out)

            # NPU triton kernel prefix is triton_unk_ (not triton_poi_).
            # Check kernel reuse by counting triton kernel definitions
            # (async_compile.triton calls) instead of name occurrences.
            kernel_def_pattern = "async_compile.triton("
            if autotune_at_compile_time:
                FileCheck().check_count(
                    "Compile-time auto-tuning block", 1, exactly=True
                ).run(code[0])
                # standalone compile: each partition defines its own kernel
                FileCheck().check_count(
                    kernel_def_pattern, 2, exactly=True
                ).run(code[0])
            else:
                # kernel reuse: only one triton kernel definition
                FileCheck().check_count(
                    kernel_def_pattern, 1, exactly=True
                ).run(code[0])

    # -----------------------------------------------------------------------
    # CPU tensor symints
    # -----------------------------------------------------------------------

    @config.patch("graph_partition", True)
    def test_graph_partition_cpu_tensor_symints(self):
        def f(x, y):
            return x + 1, y + 1

        compiled_f = torch.compile(f, mode="reduce-overhead")

        def run(shape_x, shape_y):
            x = torch.randn(shape_x, device="npu")
            y = torch.randn(shape_y, device="cpu")
            for _ in range(3):
                compiled_f(x, y)

        # static shape. record a NEW npugraph
        run(shape_x=(2, 3), shape_y=(4, 4))

        # shape_y becomes dynamic shape leading to a new dynamo graph.
        # This new dynamo graph forces a NEW npugraph although tensor y is on cpu
        run(shape_x=(2, 3), shape_y=(5, 6))

        # tensor y is on cpu so NO new npugraph is recorded
        run(shape_x=(2, 3), shape_y=(7, 8))

        # shape_x becomes dynamic shape, leading to a new dynamo graph
        # this new dynamo graph forces a NEW npugraph
        run(shape_x=(3, 4), shape_y=(4, 4))

        # tensor y is on cpu so NO new npugraph is recorded
        run(shape_x=(3, 4), shape_y=(10, 11))

        self.assertEqual(self.get_manager().new_graph_id().id, 3)

    # -----------------------------------------------------------------------
    # Reorder tests
    # -----------------------------------------------------------------------

    @config.patch("graph_partition", True)
    def test_graph_partition_reorder_cpu_and_gpu(self):
        def f(x_npu, y_cpu, z_npu, weight_npu, weight_cpu):
            x_npu0 = x_npu + 1
            x_npu1 = x_npu0 @ weight_npu
            x_npu2 = 2 * (x_npu1 + x_npu)

            y_cpu0 = y_cpu + 1
            y_cpu1 = y_cpu0 @ weight_cpu

            z_npu0 = z_npu + 1
            z_npu1 = z_npu0 @ weight_npu
            z_npu2 = 2 * (z_npu1 + z_npu)

            return x_npu2, y_cpu1, z_npu2

        x_npu = torch.randn(3, 3, device="npu")
        y_cpu = torch.randn(3, 3, device="cpu")
        z_npu = torch.randn(3, 3, device="npu")
        weight_npu = torch.randn(3, 3, device="npu")
        weight_cpu = torch.randn(3, 3, device="cpu")

        eager_out = f(x_npu, y_cpu, z_npu, weight_npu, weight_cpu)

        compiled_f = torch.compile(f, mode="reduce-overhead")
        for _ in range(3):
            compiled_out = compiled_f(x_npu, y_cpu, z_npu, weight_npu, weight_cpu)
            self.assertEqual(eager_out, compiled_out)

        # reorder merges ops on npu into 1 graph partition
        self.assertEqual(self.get_manager().new_graph_id().id, 1)

    @config.patch("graph_partition", True)
    def test_graph_partition_reorder_cpu_and_gpu_interleave(self):
        def f(x_npu, y_cpu, z_npu, weight_npu, weight_cpu):
            # partition 1 on npu, no dependency
            x_npu0 = x_npu + 1
            x_npu1 = x_npu0 @ weight_npu
            x_npu2 = 2 * (x_npu1 + x_npu)

            # partition 2 on cpu w/ dependency on partition 1
            y_cpu0 = y_cpu + 1
            x_npu2_cpu = x_npu2.cpu()  # adds dependency on gpu computations
            y_cpu1 = y_cpu0 @ weight_cpu + x_npu2_cpu

            # partition 3 on npu w/o dependency
            z_npu0 = z_npu + 1
            z_npu1 = z_npu0 @ weight_npu
            z_npu2 = 2 * (z_npu1 + z_npu)

            # partition 4 on cpu w/o dependency
            y_cpu2 = y_cpu + 5
            y_cpu3 = y_cpu2 @ weight_cpu

            # partition 5 on npu w/o dependency
            u_npu0 = z_npu + 3
            u_npu1 = u_npu0 @ weight_npu
            u_npu2 = 2 * (u_npu0 + u_npu1)

            return x_npu2, y_cpu1, z_npu2, y_cpu3, u_npu2

        x_npu = torch.randn(3, 3, device="npu")
        y_cpu = torch.randn(3, 3, device="cpu")
        z_npu = torch.randn(3, 3, device="npu")
        weight_npu = torch.randn(3, 3, device="npu")
        weight_cpu = torch.randn(3, 3, device="cpu")

        eager_out = f(x_npu, y_cpu, z_npu, weight_npu, weight_cpu)

        compiled_f = torch.compile(f, mode="reduce-overhead")
        for _ in range(3):
            compiled_out = compiled_f(x_npu, y_cpu, z_npu, weight_npu, weight_cpu)
            self.assertEqual(eager_out, compiled_out)

        # the optimal order is
        # [[partition 4 on cpu], [partition 1,3,5 on npu], [partition 2 on cpu]]
        # since partition2 depends on partition1. So we have 1 npugraph in total.
        self.assertEqual(self.get_manager().new_graph_id().id, 1)

    # -----------------------------------------------------------------------
    # Custom ops
    # -----------------------------------------------------------------------

    @config.patch(implicit_fallbacks=True)
    @config.patch("graph_partition", True)
    def test_graph_partition_custom_op(self):
        @torch.library.custom_op(
            "mylib::movement_npu",
            mutates_args=(),
            tags=(torch._C.Tag.cudagraph_unsafe,),
        )
        def movement(pic: torch.Tensor) -> torch.Tensor:
            img = pic.cpu()
            cropped_img = (img + 1) * 2
            return cropped_img.npu() / 255.0

        @movement.register_fake
        def _(pic):
            return torch.empty_like(pic)

        @torch.library.custom_op(
            "mylib::modify_npu",
            mutates_args=(),
            tags=(torch._C.Tag.cudagraph_unsafe,),
        )
        def modify(pic: torch.Tensor) -> torch.Tensor:
            pic1 = pic + 1
            pic1_cpu = (pic1.cpu() + 1) * 2
            return pic1_cpu.npu() + pic

        @modify.register_fake
        def _(pic):
            return torch.empty_like(pic)

        @torch.library.custom_op("mylib::transform_npu", mutates_args=())
        def transform(pic: torch.Tensor) -> torch.Tensor:
            return (pic + 1) * 2

        @transform.register_fake
        def _(pic):
            return torch.empty_like(pic)

        img = torch.randn(3, 64, 64, device="npu")

        def f(img):
            x = (img + 10) * 2
            y = movement(x)
            z = y + 1
            u = transform(z)
            v = 2 * u + 1
            out = modify(v)
            return out + 1

        compiled_f = torch.compile(f, fullgraph=True)

        eager_out = f(img)
        compiled_out = compiled_f(img)

        self.assertEqual(eager_out, compiled_out)

        compiled_f = torch.compile(f, mode="reduce-overhead", fullgraph=True)

        eager_out = f(img)

        for _ in range(3):
            compiled_out = compiled_f(img)
            self.assertEqual(eager_out, compiled_out)

        # splitting on 2 custom gives 3 npugraphs
        self.assertEqual(self.get_manager().new_graph_id().id, 3)

    @config.patch(implicit_fallbacks=True)
    @config.patch("graph_partition", True)
    def test_graph_partition_custom_op_mutation(self):
        @torch.library.custom_op(
            "mylib::mysin_npu",
            mutates_args=["out_list"],
            schema="(Tensor x, Tensor(a!)[]? out_list) -> Tensor",
            tags=(torch._C.Tag.cudagraph_unsafe,),
        )
        def mysin(x, out_list) -> torch.Tensor:
            r = x.sin()
            if out_list is not None:
                out_list[0].copy_(r)
            return r

        @mysin.register_fake
        def _(x, out_list) -> torch.Tensor:
            return torch.empty_like(x)

        def fn(x):
            x = x * 3
            s = [torch.empty_like(x)]
            x = mysin(x, s)
            x = x / 3
            return x, s[0]

        x = torch.randn(3, requires_grad=False, device="npu")
        expected = fn(x)
        compiled_f = torch.compile(fn, mode="reduce-overhead", fullgraph=True)

        for _ in range(3):
            result = compiled_f(x)
            self.assertEqual(result, expected)

    @config.patch(implicit_fallbacks=True)
    @config.patch("graph_partition", True)
    def test_graph_partition_custom_op_mutation_with_cudagraph_unsafe(self):
        """
        Test that custom ops with mutations work correctly with cudagraph-unsafe
        ops that cause partition splits. This tests that mutated buffers from
        custom ops are correctly passed across partition boundaries.
        """

        @torch.library.custom_op(
            "mylib::mutating_op_npu",
            mutates_args=["x"],
            schema="(Tensor(a!)? x) -> (Tensor, Tensor)",
        )
        def mutating_op(x) -> tuple[torch.Tensor, torch.Tensor]:
            x.add_(1)
            return (x + 1, x + 2)

        @mutating_op.register_fake
        def _(x) -> tuple[torch.Tensor, torch.Tensor]:
            return (torch.empty_like(x), torch.empty_like(x))

        @torch.library.custom_op(
            "mylib::cudagraph_unsafe_combine_npu",
            mutates_args=[],
            schema="(Tensor x, Tensor y, Tensor x1, Tensor y1) -> Tensor",
            tags=(torch._C.Tag.cudagraph_unsafe,),
        )
        def cudagraph_unsafe_combine(x0, x1, y0, y1) -> torch.Tensor:
            return x0 + x1 + y0 + y1

        @cudagraph_unsafe_combine.register_fake
        def _(x0, x1, y0, y1) -> torch.Tensor:
            return torch.empty_like(x0)

        def f(x):
            x = x + 1
            x = mutating_op(x)
            x0, x1 = x[0], x[1]
            y0 = x0 + 1
            y1 = x1 + 1
            y = cudagraph_unsafe_combine(x0, x1, y0, y1)
            z = y + x0 + x1
            z += 1
            return y + z

        f_compiled = torch.compile(f, mode="reduce-overhead")

        x = torch.randn((2, 4, 8), device="npu")

        # Verify we get multiple partitions
        _, code = run_and_get_code(f_compiled, x.clone())
        self.assertGreaterEqual(get_num_partitions(code), 2)

        # Verify correctness across multiple runs (tests npugraph replay)
        for _ in range(5):
            x = torch.randn((2, 4, 8), device="npu")
            x_cloned = x.clone()
            eager_out = f(x)
            compiled_out = f_compiled(x_cloned)
            self.assertEqual(eager_out, compiled_out)

    @config.patch(implicit_fallbacks=True)
    @config.patch("graph_partition", True)
    def test_graph_partition_custom_op_mutation_late_free(self):
        @torch.library.custom_op(
            "mylib::op1_npu",
            mutates_args=["x"],
            schema="(Tensor(a!)?  x) -> (Tensor, Tensor)",
        )
        def op1(x) -> tuple[torch.Tensor, torch.Tensor]:
            x = x + 1
            return (x + 1, x + 2)

        @op1.register_fake
        def _(x) -> tuple[torch.Tensor, torch.Tensor]:
            return (torch.empty_like(x), torch.empty_like(x))

        @torch.library.custom_op(
            "mylib::cg_unsafe_op_npu",
            mutates_args=[],
            schema="(Tensor x, Tensor y, Tensor x1, Tensor y1) -> Tensor",
            tags=(torch._C.Tag.cudagraph_unsafe,),
        )
        def cg_unsafe_op(x0, x1, y0, y1) -> torch.Tensor:
            return x0 + x1 + y0 + y1

        @cg_unsafe_op.register_fake
        def _(x0, x1, y0, y1) -> torch.Tensor:
            return torch.empty_like(x0)

        def f(x):
            x = x + 1
            x = op1(x)
            x0, x1 = x[0], x[1]
            y0 = x0 + 1
            y1 = x1 + 1
            y = cg_unsafe_op(x0, x1, y0, y1)
            z = y + x0 + x1
            z0, z1 = op1(z)
            z2 = z0 + z1
            res = cg_unsafe_op(z2, z2, y, y)
            return res

        x = torch.randn(2, 2, device="npu")
        x_cloned = x.clone()
        eager_out = f(x)

        f_compiled = torch.compile(f, mode="reduce-overhead")

        for _ in range(5):
            compiled_out = f_compiled(x_cloned)
            self.assertEqual(eager_out, compiled_out)

    @unittest.skip("Triton does not support dynamic shape on NPU yet")
    @config.patch(implicit_fallbacks=True)
    @config.patch("graph_partition", True)
    def test_graph_partition_custom_op_dynamoc_shapes(self):
        @torch.library.custom_op(
            "mylib::movement_npu_dyn",
            mutates_args=(),
            tags=(torch._C.Tag.cudagraph_unsafe,),
        )
        def movement(pic: torch.Tensor) -> torch.Tensor:
            img = pic.cpu()
            cropped_img = (img + 1) * 2
            return cropped_img.npu() / 255.0

        @movement.register_fake
        def _(pic):
            return torch.empty_like(pic)

        def f(img):
            x = (img + 10) * 2
            y = movement(x)
            z = y + 1
            v = 2 * z + 1
            return v + 1

        compiled_f = torch.compile(f, fullgraph=True)

        compiled_f = torch.compile(f, mode="reduce-overhead", fullgraph=True)

        def run(size):
            img = torch.randn(3, size, size, device="npu")
            eager_out = f(img)
            for _ in range(3):
                compiled_out = compiled_f(img)
                self.assertEqual(eager_out, compiled_out)

        run(64)
        run(17)
        run(42)

        # 2 (from splitting on 1 custom op) x 3 (dynamic shapes) = 6
        self.assertEqual(self.get_manager().new_graph_id().id, 6)

    @unittest.skip("Triton does not support dynamic shape on NPU yet")
    @config.patch(implicit_fallbacks=True)
    @config.patch("graph_partition", True)
    def test_graph_partition_custom_op_no_split(self):
        @torch.library.custom_op(
            "mylib::modify_npu_nosplit",
            mutates_args=(),
        )
        def modify(x: torch.Tensor) -> torch.Tensor:
            return (x + 1) * 2

        @modify.register_fake
        def _(pic):
            return torch.empty_like(pic)

        def f(img):
            x = (img + 10) * 2
            y = modify(x)
            z = y + 1
            v = 2 * z + 1
            return v + 1

        compiled_f = torch.compile(f, fullgraph=True)

        compiled_f = torch.compile(f, mode="reduce-overhead", fullgraph=True)

        def run(size):
            img = torch.randn(3, size, size, device="npu")
            eager_out = f(img)
            for _ in range(3):
                compiled_out = compiled_f(img)
                self.assertEqual(eager_out, compiled_out)

        run(64)
        run(17)
        run(42)

        # 1 (from not splitting on custom op) x 3 (dynamic shapes) = 3
        self.assertEqual(self.get_manager().new_graph_id().id, 3)

    @config.patch(implicit_fallbacks=True)
    @config.patch("graph_partition", True)
    def test_graph_partition_custom_rule(self):
        @torch.library.custom_op("mylib::bar_npu", mutates_args=())
        def bar(x: torch.Tensor, flag: int) -> torch.Tensor:
            return x.clone()

        @bar.register_fake
        def _(x, flag):
            return x.clone()

        def f(x, flag):
            x = x + 1
            x = bar(x, flag)
            x = x + 1
            return x

        x = torch.randn(2, device="npu")
        f_compiled = torch.compile(f, mode="reduce-overhead", fullgraph=True)
        _, code = run_and_get_code(f_compiled, x, True)
        num_partitions = get_num_partitions(code)
        self.assertEqual(num_partitions, 1)

        @torch.library.custom_op("mylib::baz_npu", mutates_args=())
        def baz(x: torch.Tensor) -> torch.Tensor:
            return x.clone()

        @baz.register_fake
        def _(x):
            return x.clone()

        # custom_should_partition_ops takes effect which lead to 2 partitions
        torch._inductor.config.custom_should_partition_ops = ["mylib::baz_npu"]

        def f2(x):
            x = x + 1
            x = baz(x)
            x = x + 1
            return x

        f2_compiled = torch.compile(f2, mode="reduce-overhead", fullgraph=True)
        _, code = run_and_get_code(f2_compiled, x)
        num_partitions = get_num_partitions(code)
        self.assertEqual(num_partitions, 2)

        # update the config should NOT force recompile
        torch._inductor.config.custom_should_partition_ops = []
        with torch.compiler.set_stance("fail_on_recompile"):
            f2_compiled(x)

        # run_and_get_code forces recompile. Now we should cache miss, recompile, and
        # only have 1 partition.
        _, code = run_and_get_code(f2_compiled, x)
        num_partitions = get_num_partitions(code)
        self.assertEqual(num_partitions, 1)

        # test that op_overload name takes effect which lead to 2 partitions
        torch._inductor.config.custom_should_partition_ops = [
            "mylib::baz_npu.default"
        ]

        f2_compiled = torch.compile(f2, mode="reduce-overhead", fullgraph=True)
        _, code = run_and_get_code(f2_compiled, x)
        num_partitions = get_num_partitions(code)
        self.assertEqual(num_partitions, 2)

    # -----------------------------------------------------------------------
    # Reorder with custom ops
    # -----------------------------------------------------------------------

    @config.patch(implicit_fallbacks=True)
    @config.patch("graph_partition", True)
    def test_graph_partition_reorder_custom_op_with_no_dependency(self):
        @torch.library.custom_op(
            "mylib::create_mask_npu",
            mutates_args=(),
            tags=(torch._C.Tag.cudagraph_unsafe,),
        )
        def create_mask(
            padded_size: int, original_size: int, device: torch.device
        ) -> torch.Tensor:
            mask = torch.zeros((padded_size,), dtype=torch.bool, device=device)
            mask[original_size:] = True
            return mask

        @create_mask.register_fake
        def _(padded_size, original_size, device):
            return torch.empty((padded_size,), dtype=torch.bool, device=device)

        def f(padded_tensor, original_tensor, weight):
            original_size = original_tensor.size()[0]
            padded_size = padded_tensor.size()[0]

            # element wise op so we don't care padding value
            padded_tensor = padded_tensor + 1
            padded_tensor = torch.nn.functional.relu(padded_tensor)

            # dot product requires padding with 0
            dot_res = padded_tensor.dot(weight)
            padded_tensor += dot_res

            # min requires padding with inf, so we create mask now
            mask = create_mask(padded_size, original_size, padded_tensor.device)
            min_res = torch.min(
                torch.ops.aten.masked_fill(padded_tensor, mask, float("inf"))
            )

            # max requires padding with inf. we can reuse previous mask
            max_res = torch.max(
                torch.ops.aten.masked_fill(padded_tensor, mask, -float("inf"))
            )

            return min_res + max_res + padded_tensor

        compiled_f = torch.compile(f, mode="reduce-overhead")

        def run(padded_size, original_size):
            padded_tensor = torch.randn(padded_size, device="npu")
            padded_tensor[original_size:] = 0
            original_tensor = torch.randn(original_size, device="meta")

            weight = torch.randn(padded_size, device="npu")
            eager_out = f(padded_tensor, original_tensor, weight)
            for _ in range(3):
                compiled_out = compiled_f(padded_tensor, original_tensor, weight)
                self.assertEqual(eager_out, compiled_out)

        # although custom op `create_mask` happens at the middle of function, reorder
        # moves it to the front so we only have 1 partition. This leads to 1 npugraph
        run(8, 4)

        # recompilation leads to 1 NEW npugraph
        run(8, 6)

        self.assertEqual(self.get_manager().new_graph_id().id, 2)

    @config.patch(implicit_fallbacks=True)
    @config.patch("graph_partition", True)
    def test_graph_partition_reorder_custom_op_with_no_dependency1(self):
        # wrap with custom op so this is not fused into other ops
        @torch.library.custom_op(
            "mylib::create_size_tensor_npu",
            mutates_args=(),
            tags=(torch._C.Tag.cudagraph_unsafe,),
        )
        def create_size_tensor(
            tensor: torch.Tensor, device: torch.device
        ) -> torch.Tensor:
            size = tensor.size()[0]
            zero = torch.zeros((), device=device)
            return zero + size

        @create_size_tensor.register_fake
        def _(tensor, device):
            size = tensor.size()[0]
            zero = torch.zeros((), device=device, dtype=torch.int64)
            return zero + size

        def fill(
            padded_tensor: torch.Tensor, original_size: torch.Tensor, value
        ) -> torch.Tensor:
            padded_size = padded_tensor.size()[0]
            size_range = torch.arange(padded_size, device=padded_tensor.device)
            padded_tensor = torch.where(
                size_range >= original_size, value, padded_tensor
            )
            return padded_tensor

        def f(padded_tensor, original_tensor, weight):
            # element wise op so we don't care padding value
            padded_tensor = padded_tensor + 1
            padded_tensor = torch.nn.functional.relu(padded_tensor)

            # dot product requires padding with 0
            dot_res = padded_tensor.dot(weight)
            padded_tensor += dot_res

            # min requires padding with inf, so we create mask now
            original_size_npu = create_size_tensor(original_tensor, "npu")
            padded_tensor = fill(padded_tensor, original_size_npu, float("inf"))
            min_res = torch.min(padded_tensor)

            # max requires padding with inf. we can reuse previous mask
            padded_tensor = fill(padded_tensor, original_size_npu, -float("inf"))
            max_res = torch.max(padded_tensor)

            return min_res + max_res + padded_tensor

        compiled_f = torch.compile(f, mode="reduce-overhead")

        def run(padded_size, original_size):
            padded_tensor = torch.randn(padded_size, device="npu")
            padded_tensor[original_size:] = 0
            original_tensor = torch.randn(original_size, device="meta")
            weight = torch.randn(padded_size, device="npu")
            eager_out = f(padded_tensor, original_tensor, weight)
            for _ in range(3):
                compiled_out = compiled_f(padded_tensor, original_tensor, weight)
                assert torch.allclose(eager_out, compiled_out)

        # although custom op `create_size_tensor` happens at the middle of function,
        # reorder moves it to the front so we only have 1 partition.
        run(8, 4)

        # recompilation leads to 1 NEW npugraph
        run(8, 6)

        # reuse previous npugraph
        run(8, 7)

        self.assertEqual(self.get_manager().new_graph_id().id, 2)

    # -----------------------------------------------------------------------
    # Memory plan reuse with custom op
    # -----------------------------------------------------------------------

    @unittest.skip("NPU vector core runtime error (507035), unrelated to graph_partition/npugraph")
    @config.patch("graph_partition", True)
    @config.patch("implicit_fallbacks", True)
    def test_graph_partition_with_memory_plan_reuse(self):
        BATCH_SIZE = 16
        MLP_SIZE = 128
        HIDDEN_SIZE = 128
        RANDOM_SEED = 0

        @torch.library.custom_op(
            "silly::attention_npu",
            mutates_args=["out"],
            tags=(torch._C.Tag.cudagraph_unsafe,),
        )
        def attention(
            q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor
        ) -> None:
            out.copy_(q + k + v)

        @attention.register_fake
        def _(q, k, v, out):
            return None

        class ParentModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x

        class Attention(nn.Module):
            def __init__(self, mlp_size: int, hidden_size: int) -> None:
                super().__init__()
                self.pre_attn = nn.Linear(mlp_size, hidden_size, bias=False)
                self.post_attn = nn.Linear(hidden_size, mlp_size, bias=False)
                self.rms_norm_weight = nn.Parameter(torch.ones(hidden_size))

            def rms_norm_ref(self, x: torch.Tensor) -> torch.Tensor:
                x_f32 = x.float()
                return (
                    x_f32
                    * torch.rsqrt(
                        torch.mean(x_f32.square(), dim=-1, keepdim=True) + 1e-6
                    )
                    * self.rms_norm_weight
                ).to(x.dtype)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = self.pre_attn(x)
                x = self.rms_norm_ref(x)
                attn_output = torch.empty_like(x)
                torch.ops.silly.attention_npu(x, x, x, attn_output)
                x = attn_output
                x = self.rms_norm_ref(x)
                x = self.post_attn(x)
                return x

        class CompiledAttention(nn.Module):
            def __init__(
                self,
                *,
                mlp_size: int,
                hidden_size: int,
            ) -> None:
                super().__init__()
                self.attn = Attention(mlp_size, hidden_size)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.attn(x)

        class CompiledAttentionTwo(CompiledAttention):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.attn(x) + x

        class SimpleModelWithTwoGraphs(ParentModel):
            def __init__(
                self,
                *,
                mlp_size: int,
                hidden_size: int,
            ) -> None:
                super().__init__()
                self.attn_one = CompiledAttention(
                    mlp_size=mlp_size,
                    hidden_size=hidden_size,
                )
                self.attn_two = CompiledAttentionTwo(
                    mlp_size=mlp_size,
                    hidden_size=hidden_size,
                )

                self.hidden_states = torch.zeros((BATCH_SIZE, MLP_SIZE)).npu()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                bsz = x.shape[0]
                # NPUGraph expects same tensor addresses for each run
                self.hidden_states[:bsz].copy_(x)
                x = self.attn_one(self.hidden_states[:bsz])
                self.hidden_states[:bsz].copy_(x)
                x = self.attn_two(self.hidden_states[:bsz])
                return x

        eager_model = (
            SimpleModelWithTwoGraphs(
                mlp_size=MLP_SIZE,
                hidden_size=HIDDEN_SIZE,
            )
            .eval()
            .npu()
        )

        compiled_model = torch.compile(eager_model, mode="reduce-overhead")

        inputs = torch.randn(BATCH_SIZE, MLP_SIZE).npu()

        for _ in range(3):
            eager_out = eager_model(inputs)
            compiled_out = compiled_model(inputs)
            self.assertEqual(eager_out, compiled_out)

    # -----------------------------------------------------------------------
    # GC
    # -----------------------------------------------------------------------

    @config.patch("graph_partition", True)
    @config.patch("triton.cudagraph_trees", False)
    def test_graph_partition_gc(self):
        def _test_dummy():
            def foo(x):
                return x + 1

            foo = torch.compile(foo)
            for _ in range(3):
                foo(torch.randn(2, 3, device="npu"))

        _test_dummy()
        gc.collect()
        self.assertIsNone(self.get_manager())

    # -----------------------------------------------------------------------
    # Probe tests for NPUSubgraphWrapperCodegen gap
    # -----------------------------------------------------------------------

    @unittest.skip(
        "Probe blocked by a separate NPU bug: numel hard-coding in "
        "torch_npu/_inductor/codegen/triton.py:669 (see custom_op_no_split). "
        "That bug downgrades symbolic numel_expr to Integer in subs(), so the "
        "else branch calling generate_node_numel_expr is never reached. "
        "Once the hard-coding bug is fixed, this probe should be un-skipped "
        "and will AttributeError if NPUSubgraphWrapperCodegen is still missing."
    )
    @config.patch("graph_partition", True)
    @config.patch("triton.cudagraphs", True)
    def test_graph_partition_subgraph_wrapper_numel_expr(self):
        """
        Probe for missing NPUSubgraphWrapperCodegen.generate_node_numel_expr.

        Trigger path (torch_npu/_inductor/codegen/triton.py:664-676
        add_numel_to_call_args):
          1. partition subgraph contains NPU pointwise triton kernel
          2. kernel numel = multi-dim symbolic product (s0*s1*s2), NOT a single
             Symbol
          3. enters else branch: V.graph.wrapper_code.generate_node_numel_expr(...)
          4. if wrapper_code is bare SubgraphPythonWrapperCodegen (upstream has
             no such method) -> AttributeError at compile time.
        """
        def f(x):
            cpu_val = torch.tensor(3)
            _ = cpu_val.to("npu")   # partition boundary (device_put)
            return x + 1.0          # pointwise kernel inside partition

        compiled_f = torch.compile(f, mode="reduce-overhead", dynamic=True)
        compiled_f(torch.randn(2, 3, 4, device="npu"))
        x = torch.randn(5, 7, 11, device="npu")
        out = compiled_f(x)
        self.assertEqual(out, f(x))

    @unittest.skip(
        "NPU 2.10 subgraph wrapper user-kernel codegen path: define_kernel "
        "override on `NPUSubgraphWrapperCodegen` is not invoked, so the "
        "partition_0 body emits `pointwise_npu_index` instead of "
        "`user_autotune_npu`. Restore once the user-defined-Triton-kernel "
        "codegen flow is wired through the subgraph wrapper."
    )
    @config.patch("graph_partition", True)
    @config.patch("triton.cudagraphs", True)
    def test_graph_partition_subgraph_wrapper_user_autotune(self):
        """
        Probe for missing NPUSubgraphWrapperCodegen.define_kernel user_autotune
        replacement.

        Trigger path:
          - user-defined @triton.jit kernel captured by torch.compile
          - upstream wrapper.py:2703 define_user_defined_triton_kernel produces
            kernel_body decorated with `@triton_heuristics.user_autotune(...)`
          - NPU must replace it to `npu_triton_heuristics.user_autotune_npu`,
            PrecomputedGrid/FixedGrid -> *Npu, and inject gen_triton_ext_imports.
          - if partition subgraph uses bare SubgraphPythonWrapperCodegen, the
            replacement never runs -> kernel_body keeps upstream CUDA-path
            decorator -> may core dump or misbehave on NPU.

        Construction: cpu op forces partition boundary; user triton kernel is
        invoked inside partition.
        """
        import triton
        import triton.language as tl

        @triton.jit
        def _my_add1_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            x = tl.load(x_ptr + offs, mask=mask)
            tl.store(out_ptr + offs, x + 1, mask=mask)

        def f(x):
            cpu_val = torch.tensor(3)
            _ = cpu_val.to("npu")   # partition boundary
            out = torch.empty_like(x)
            n = x.numel()
            grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
            _my_add1_kernel[grid](x, out, n, BLOCK=128)
            return out + 0.0        # 防止 out 被优化掉

        compiled_f = torch.compile(f, mode="reduce-overhead")
        x = torch.randn(128, device="npu")
        _, code = run_and_get_code(compiled_f, x)
        full_code = "\n".join(code) if isinstance(code, list) else code
        # Generated partition subgraph must carry NPU define_kernel overrides.
        # Currently failing because partition uses bare SubgraphPythonWrapperCodegen.
        self.assertIn(
            "user_autotune_npu", full_code,
            "partition subgraph did not apply NPU define_kernel override "
            "(expected `npu_triton_heuristics.user_autotune_npu`)",
        )
        self.assertIn(
            "FixedGridNpu", full_code,
            "partition subgraph did not apply NPU FixedGrid -> FixedGridNpu rewrite",
        )
        out = compiled_f(x)
        self.assertEqual(out, x + 1)


instantiate_parametrized_tests(TestGraphPartitionNPU)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    run_tests()
