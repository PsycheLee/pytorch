import inspect

import torch_npu  # noqa: F401

import torch
import torch.fx.graph as fx_graph
from torch.testing._internal.common_utils import run_tests, TestCase


class TestFxGraphApi(TestCase):
    def test_format_args(self):
        if not hasattr(fx_graph, "_format_args"):
            self.skipTest(
                "torch.fx.graph._format_args is not a module-level API "
                "in this PyTorch version"
            )

        format_args = fx_graph._format_args
        self.assertTrue(callable(format_args))

        sig = inspect.signature(format_args)
        param_num = len(sig.parameters)

        if param_num == 2:
            result = format_args((1, "str_arg"), {"flag": True})
        elif param_num == 3:
            result = format_args("self", (1, "str_arg"), {"flag": True})
        else:
            self.fail(
                "Unexpected signature for torch.fx.graph._format_args: "
                f"{sig}"
            )

        self.assertIsInstance(result, str)
        self.assertIn("1", result)
        self.assertIn("str_arg", result)
        self.assertIn("flag", result)

    def test_format_target(self):
        self.assertTrue(
            hasattr(fx_graph, "_format_target"),
            "torch.fx.graph._format_target should exist",
        )

        format_target = fx_graph._format_target
        self.assertTrue(callable(format_target))

        sig = inspect.signature(format_target)
        param_num = len(sig.parameters)

        if param_num == 1:
            result = format_target("foo.bar")
            self.assertIsInstance(result, str)
            self.assertIn("foo", result)
            self.assertIn("bar", result)

            result_with_illegal_name = format_target("foo.0")
            self.assertIsInstance(result_with_illegal_name, str)
            self.assertIn("getattr", result_with_illegal_name)

        elif param_num == 2:
            result = format_target("root", "foo.bar")
            self.assertEqual(result, "root.foo.bar")

            result_with_illegal_name = format_target("root", "foo.0")
            self.assertEqual(result_with_illegal_name, 'getattr(root.foo, "0")')

        else:
            self.fail(
                "Unexpected signature for torch.fx.graph._format_target: "
                f"{sig}"
            )

    def test_is_from_torch(self):
        self.assertTrue(
            hasattr(fx_graph, "_is_from_torch"),
            "torch.fx.graph._is_from_torch should exist",
        )

        is_from_torch = fx_graph._is_from_torch
        self.assertTrue(callable(is_from_torch))

        self.assertTrue(is_from_torch(torch.add))
        self.assertTrue(is_from_torch(torch.relu))

        def user_defined_func(x):
            return x

        self.assertFalse(is_from_torch(user_defined_func))

        class UserDefinedClass:
            pass

        self.assertFalse(is_from_torch(UserDefinedClass))

    def test_origin_type_map_get(self):
        self.assertTrue(
            hasattr(fx_graph, "_origin_type_map"),
            "torch.fx.graph._origin_type_map should exist",
        )

        origin_type_map = fx_graph._origin_type_map
        self.assertTrue(
            hasattr(origin_type_map, "get"),
            "torch.fx.graph._origin_type_map.get should exist",
        )

        self.assertIsNotNone(origin_type_map.get(list))
        self.assertIsNotNone(origin_type_map.get(dict))
        self.assertIsNotNone(origin_type_map.get(set))
        self.assertIsNotNone(origin_type_map.get(tuple))
        self.assertIsNone(origin_type_map.get(TestFxGraphApi))

    def test_register_custom_builtin(self):
        self.assertTrue(
            hasattr(fx_graph, "_register_custom_builtin"),
            "torch.fx.graph._register_custom_builtin should exist",
        )

        register_custom_builtin = fx_graph._register_custom_builtin
        self.assertTrue(callable(register_custom_builtin))

        custom_name = "_test_fx_graph_custom_builtin_for_npu"

        def custom_builtin_func(x):
            return x

        custom_builtins = getattr(fx_graph, "_custom_builtins", None)
        illegal_names = getattr(fx_graph, "_illegal_names", None)

        if isinstance(custom_builtins, dict):
            custom_builtins.pop(custom_name, None)

        if isinstance(illegal_names, dict):
            illegal_names.pop(custom_name, None)

        register_custom_builtin(
            custom_name,
            "from __main__ import custom_builtin_func",
            custom_builtin_func,
        )

        if isinstance(custom_builtins, dict):
            self.assertIn(custom_name, custom_builtins)

            registered_obj = custom_builtins[custom_name]
            if hasattr(registered_obj, "obj"):
                self.assertIs(registered_obj.obj, custom_builtin_func)
            elif isinstance(registered_obj, tuple):
                self.assertIs(registered_obj[-1], custom_builtin_func)

            custom_builtins.pop(custom_name, None)

        if isinstance(illegal_names, dict):
            self.assertIn(custom_name, illegal_names)
            self.assertIs(illegal_names[custom_name], custom_builtin_func)
            illegal_names.pop(custom_name, None)


if __name__ == "__main__":
    run_tests()