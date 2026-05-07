# Owner(s): ["module: dynamo"]
import copy
import unittest
from dataclasses import dataclass
from typing import Any

from torch_npu.dynamo.guard_control import (
    _get_installed_guard_filter,
    make_npu_guard_filter,
    NpuGuardPolicy,
)

import torch
import torch.nn as nn
from torch._dynamo.test_case import TestCase
from torch.overrides import TorchFunctionMode


@dataclass
class FakeEntry:
    guard_type: str
    name: str = ""
    is_global: bool = False
    has_value: bool = False
    value: Any = None


def _entries(*types: str):
    return [FakeEntry(guard_type=t, name=f"L[{i}]") for i, t in enumerate(types)]


def _make_mlp(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))


def _recompile_count() -> int:
    from torch._dynamo.utils import counters

    return sum(counters["recompiles"].values())


def _reset_dynamo() -> None:
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()


class GlobalTorchFunctionMode(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        return func(*args, **kwargs)


class TestDictDimension(TestCase):
    def test_drops_dict_family(self):
        f = make_npu_guard_filter(disable_dict_version=True)
        es = _entries(
            "DICT_VERSION", "DICT_KEYS", "DICT_CONTAINS", "TENSOR_MATCH", "TYPE_MATCH"
        )
        self.assertEqual(f(es), [False, False, False, True, True])

    def test_inactive_keeps_all(self):
        f = make_npu_guard_filter()
        es = _entries("DICT_VERSION", "TENSOR_MATCH")
        self.assertEqual(f(es), [True, True])


class TestOptionalTypeDimension(TestCase):
    def test_drops_type_family(self):
        f = make_npu_guard_filter(disable_optional_type=True)
        es = _entries("TYPE_MATCH", "OPTIONAL_TENSOR", "TENSOR_MATCH", "DICT_VERSION")
        self.assertEqual(f(es), [False, False, True, True])


class TestHasattrDimension(TestCase):
    def test_drops_hasattr_family(self):
        f = make_npu_guard_filter(disable_hasattr=True)
        es = _entries("HASATTR", "NOT_PRESENT_IN_GENERIC_DICT", "TENSOR_MATCH")
        self.assertEqual(f(es), [False, False, True])


class TestRuntimeStateDimension(TestCase):
    def test_drops_runtime_state_family(self):
        f = make_npu_guard_filter(disable_runtime_state=True)
        es = _entries(
            "GRAD_MODE",
            "TORCH_FUNCTION_STATE",
            "GLOBAL_STATE",
            "DEFAULT_DEVICE",
            "DETERMINISTIC_ALGORITHMS",
            "AUTOCAST_STATE",
            "FSDP_TRAINING_STATE",
            "TENSOR_MATCH",
        )
        self.assertEqual(f(es), [False] * 7 + [True])


class TestUpstreamGuardFilterCoverage(TestCase):
    def setUp(self):
        super().setUp()
        _reset_dynamo()

    def test_guard_filter_fn_by_id(self):
        def guard_filter_fn(entries):
            return [entry.guard_type != "ID_MATCH" for entry in entries]

        @torch.compile(fullgraph=True, options={"guard_filter_fn": guard_filter_fn})
        def fn(x):
            return id(x)

        inputs = (torch.randn(3, 2),)
        fn(*inputs)

        inputs_1 = (torch.randn(3, 2),)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(fn(*inputs_1), id(inputs[0]))

    def test_guard_filter_fn_by_is_global(self):
        def guard_filter_fn(entries):
            return [not entry.is_global for entry in entries]

        global GLOBAL_INT

        @torch.compile(fullgraph=True, options={"guard_filter_fn": guard_filter_fn})
        def fn(x):
            return x + GLOBAL_INT

        GLOBAL_INT = 1
        fn(torch.randn(3, 2))

        GLOBAL_INT = 2
        inputs = (torch.randn(3, 2),)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertTrue(torch.equal(fn(*inputs), inputs[0] + 1))

    def test_guard_filter_fn_by_name_and_value(self):
        def guard_filter_fn(entries):
            return [
                not (entry.name == "y" and entry.value is None) for entry in entries
            ]

        @torch.compile(fullgraph=True, options={"guard_filter_fn": guard_filter_fn})
        def fn(x, y):
            if y is not None:
                x += y
            return x

        fn(torch.randn(3, 2), None)

        inputs = (torch.randn(3, 2), torch.tensor(1))
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertTrue(torch.equal(fn(*inputs), inputs[0]))

    def test_guard_filter_inbuilt_nn_modules(self):
        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = torch.nn.LayerNorm(8)

            def forward(self, x):
                return self.norm(x)

        mod = Mod()
        opt_mod = torch.compile(
            mod,
            options={
                "guard_filter_fn": torch.compiler.skip_guard_on_inbuilt_nn_modules_unsafe
            },
        )

        x = torch.rand(4, 8)
        opt_mod(x)

        mod.norm.eps = 1e-02
        with unittest.mock.patch("torch._dynamo.config.error_on_recompile", True):
            opt_mod(x)


class TestCombinedSwitches(TestCase):
    def test_union_drop(self):
        f = make_npu_guard_filter(
            disable_dict_version=True,
            disable_optional_type=True,
            disable_hasattr=True,
            disable_runtime_state=True,
        )
        es = _entries(
            "DICT_VERSION",
            "TYPE_MATCH",
            "HASATTR",
            "GRAD_MODE",
            "TENSOR_MATCH",
            "ID_MATCH",
        )
        self.assertEqual(f(es), [False, False, False, False, True, True])

    def test_returns_list_of_correct_length(self):
        f = make_npu_guard_filter(disable_dict_version=True)
        es = _entries("DICT_VERSION", "TENSOR_MATCH", "TYPE_MATCH")
        keep = f(es)
        self.assertIsInstance(keep, list)
        self.assertEqual(len(keep), len(es))


class TestPolicy(TestCase):
    def setUp(self):
        super().setUp()
        _reset_dynamo()

    def test_installs_and_restores(self):
        prev = _get_installed_guard_filter()
        with NpuGuardPolicy(disable_dict_version=True):
            self.assertIsNotNone(_get_installed_guard_filter())
            self.assertNotEqual(_get_installed_guard_filter(), prev)
        self.assertEqual(_get_installed_guard_filter(), prev)

    def test_restores_on_exception(self):
        prev = _get_installed_guard_filter()
        with self.assertRaises(RuntimeError):
            with NpuGuardPolicy(disable_runtime_state=True):
                raise RuntimeError("boom")
        self.assertEqual(_get_installed_guard_filter(), prev)

    def test_nesting(self):
        prev = _get_installed_guard_filter()
        with NpuGuardPolicy(disable_dict_version=True):
            outer_fn = _get_installed_guard_filter()
            with NpuGuardPolicy(disable_runtime_state=True):
                self.assertNotEqual(_get_installed_guard_filter(), outer_fn)
            self.assertEqual(_get_installed_guard_filter(), outer_fn)
        self.assertEqual(_get_installed_guard_filter(), prev)

    def test_with_custom_filter_fn(self):
        called = {"n": 0}

        def my_filter(entries):
            called["n"] += 1
            return [True] * len(entries)

        with NpuGuardPolicy(filter_fn=my_filter):
            c = torch.compile(_make_mlp())
            c(torch.randn(2, 8))
        self.assertGreaterEqual(called["n"], 1)

    def test_filter_fn_and_switches_are_exclusive(self):
        with self.assertRaises(ValueError):
            NpuGuardPolicy(
                filter_fn=lambda e: [True] * len(e), disable_dict_version=True
            )


class TestParity(TestCase):
    def setUp(self):
        super().setUp()
        _reset_dynamo()

    def _parity(self, **switches):
        torch.manual_seed(0)
        m = _make_mlp().eval()
        x = torch.randn(2, 8)
        with torch.no_grad():
            ref = m(x)

        m2 = copy.deepcopy(m)
        c = torch.compile(
            m2, options={"guard_filter_fn": make_npu_guard_filter(**switches)}
        )
        with torch.no_grad():
            got = c(x)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5, rtol=1e-5))

    def test_parity_dict(self):
        self._parity(disable_dict_version=True)

    def test_parity_optional_type(self):
        self._parity(disable_optional_type=True)

    def test_parity_hasattr(self):
        self._parity(disable_hasattr=True)

    def test_parity_runtime_state(self):
        self._parity(disable_runtime_state=True)

    def test_parity_all(self):
        self._parity(
            disable_dict_version=True,
            disable_optional_type=True,
            disable_hasattr=True,
            disable_runtime_state=True,
        )


class TestRuntimeStateRecompileBehavior(TestCase):
    def setUp(self):
        super().setUp()
        _reset_dynamo()

    def test_no_recompile_across_grad_mode_change(self):
        def foo(x):
            return x + 1

        x = torch.randn(3, 2)
        compiled_fn = torch.compile(
            foo,
            options={
                "guard_filter_fn": make_npu_guard_filter(disable_runtime_state=True)
            },
        )

        with torch.no_grad():
            compiled_fn(x)

        with torch.enable_grad(), torch.compiler.set_stance("fail_on_recompile"):
            self.assertTrue(torch.equal(compiled_fn(x), foo(x)))

    def test_no_recompile_across_torch_function_mode_change(self):
        def foo(x):
            return x + 1

        x = torch.randn(3, 2)
        with GlobalTorchFunctionMode():
            compiled_fn = torch.compile(
                foo,
                options={
                    "guard_filter_fn": make_npu_guard_filter(disable_runtime_state=True)
                },
            )
            compiled_fn(x)

        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertTrue(torch.equal(compiled_fn(x), foo(x)))


class TestRecompileCount(TestCase):
    def setUp(self):
        super().setUp()
        _reset_dynamo()

    def test_no_recompile_on_repeated_same_shape(self):
        m = _make_mlp()
        c = torch.compile(
            m,
            options={
                "guard_filter_fn": make_npu_guard_filter(
                    disable_dict_version=True,
                    disable_optional_type=True,
                    disable_hasattr=True,
                    disable_runtime_state=True,
                )
            },
        )
        for _ in range(5):
            c(torch.randn(2, 8))
        self.assertEqual(_recompile_count(), 0)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
