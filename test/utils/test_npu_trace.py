import os
import io
from contextlib import redirect_stdout
from torch_npu.testing.testcase import TestCase, run_tests

from torch_npu.utils._npu_trace import (
    print_check_msg,
    CallbackRegistry,
    register_callback_for_acl_start_execution,
    register_callback_for_acl_finish_execution,
    register_callback_for_npu_event_creation,
    register_callback_for_npu_event_deletion,
    register_callback_for_npu_event_record,
    register_callback_for_npu_event_wait,
    register_callback_for_npu_memory_allocation,
    register_callback_for_npu_memory_deallocation,
    register_callback_for_npu_stream_creation,
    register_callback_for_npu_device_synchronization,
    register_callback_for_npu_stream_synchronization,
    register_callback_for_npu_event_synchronization
)


class TestNpuTrace(TestCase):

    def test_register_callback_functions(self):
        def dummy_callback(*args):
            register_callback_for_acl_start_execution(dummy_callback, "acl_start")
            register_callback_for_acl_finish_execution(dummy_callback, "acl_finish")
            register_callback_for_npu_event_creation(dummy_callback, "event_create")
            register_callback_for_npu_event_deletion(dummy_callback, "event_delete")
            register_callback_for_npu_event_record(dummy_callback, "event_record")
            register_callback_for_npu_event_wait(dummy_callback, "event_wait")
            register_callback_for_npu_memory_allocation(dummy_callback, "mem_alloc")
            register_callback_for_npu_memory_deallocation(dummy_callback, "mem_dealloc")
            register_callback_for_npu_stream_creation(dummy_callback, "stream_create")
            register_callback_for_npu_device_synchronization(dummy_callback, "device_sync")
            register_callback_for_npu_stream_synchronization(dummy_callback, "stream_sync")
            register_callback_for_npu_event_synchronization(dummy_callback, "event_sync")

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