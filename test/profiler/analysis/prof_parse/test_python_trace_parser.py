from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.profiler.analysis.prof_parse._python_trace_parser import TraceTag, CallType, PyTraceEvent, PythonTraceParser


class TestFwkFileParser(TestCase):

    def test_py_trace_event_properties(self):
        event = PyTraceEvent(
            start_time=1000, end_time=2000, name="test_func", thread_id=1, process_id=2,
            self_id=3, parent_id=4, call_type=CallType.kPyCall, module_id=5,
            call_idx=6, return_idx=7, params={"arg1": "value1"}
        )

        self.assertEqual(event.end_time, 2000)
        self.assertEqual(event.return_idx, 7)
        self.assertEqual(event.parent_id, 4)
        self.assertEqual(event.self_id, 3)
        self.assertEqual(event.name, "test_func")
        self.assertEqual(event.pid, 2)
        self.assertEqual(event.tid, 1)
        self.assertEqual(event.ts, 1000)
        self.assertEqual(event.dur, 1000)
        self.assertEqual(event.params, {"arg1": "value1"})

        event.end_time = 3000
        event.return_idx = 8
        event.parent_idx = 5
        self.assertEqual(event.end_time, 3000)
        self.assertEqual(event.return_idx, 8)
        self.assertEqual(event.parent_idx, 5)

        event._call_type = CallType.kPyModuleCall
        event._module_id = 10
        args = event.args
        self.assertIn("Python id", args)
        self.assertIn("Python parent id", args)
        self.assertIn("Python module id", args)
        self.assertEqual(args["Python module id"], 10)

        event._call_type = CallType.kPyModuleCall
        event._name = "module_func"
        event._module_id = "module_1"
        self.assertEqual(event.name, "nn.Module: module_func_module_1")

        event._call_type = CallType.kPyCall
        self.assertEqual(event.name, "module_func")


if __name__ == "__main__":
    run_tests()