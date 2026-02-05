import os
import io
from contextlib import redirect_stdout
from torch_npu.testing.testcase import TestCase, run_tests

from torch_npu.utils._npu_trace import (
    print_check_msg,
    CallbackRegistry
)


class TestNpuTrace(TestCase):

    def test_callback_registry_exception(self):
        registry = CallbackRegistry("test registry")
        call_args = []

        def failing_callback(arg):
            raise ValueError("Test exception")

        def success_callback(arg):
            call_args.append(arg)

        registry.add_callback(failing_callback, "failing_callback")
        registry.add_callback(success_callback, "success_callback")
        registry.fire_callbacks("test_arg")
        self.assertEqual(call_args, ["test_arg"])

    def test_callback_registry_success(self):
        registry = CallbackRegistry("test registry")
        call_args = []

        def test_callback(arg):
            call_args.append(arg)

        registry.add_callback(test_callback, "test_callback")
        registry.fire_callbacks("test_arg")
        self.assertEqual(call_args, ["test_arg"])

    def test_print_check_msg(self):
        pid = os.getpid()
        expected_msg = f"[sanitizer]({pid}) test message"
        f = io.StringIO()
        with redirect_stdout(f):
            print_check_msg("test message")

        output = f.getvalue().strip()
        self.assertIn(f"[sanitizer]({pid})", output)
        self.assertIn("test message", output)


if __name__ == "__main__":
    run_tests()