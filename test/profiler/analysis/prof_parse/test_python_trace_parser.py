from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.profiler.analysis.prof_parse._python_trace_parser import TraceTag, CallType, PyTraceEvent, PythonTraceParser


class TestFwkFileParser(TestCase):

    def test_python_trace_parser_edge_cases(self):
        mock_call_data = []
        parser = PythonTraceParser(
            torch_tids={1001},
            hash_data=[],
            python_call_data=mock_call_data,
            param_data=None
        )

        result = parser.get_python_trace_data()
        self.assertEqual(result, [])

        result = parser.get_python_trace_api_data()
        self.assertEqual(result, [])

        result = parser.get_pycall_data()
        self.assertEqual(result, [])

        class MockCallBean:
            def __init__(self, tid, key):
                self.tid = tid
                self.kdy = key
                self.trace_tag = TraceTag.kPy_Call.value
                self.start_ns = 1000

        mock_call_data = [MockCallBean(999, "test_func")]
        parser = PythonTraceParser(
            torch_tids={1001},
            hash_data=[],
            python_call_data=mock_call_data,
            param_data=None
        )

        result = parser._gen_python_trace_event_data()
        self.assertEqual(result, [])

        mock_call_data = [MockCallBean(1001, "test_func")]
        mock_call_data[0].trace_tag = 999

        parser = PythonTraceParser(
            torch_tids={1001},
            hash_data=[],
            python_call_data=mock_call_data,
            param_data=None
        )

        result = parser._gen_python_trace_event_data()
        self.assertIsInstance(result, list)

    def test_param_map_and_module_info(self):
        class MockCallBean:
            def __init__(self, tid, key):
                self.tid = tid
                self.kdy = key

        class MockParamBean:
            def __init__(self, key, params):
                self.key = key
                self.params = params

        mock_call_data = [MockCallBean(1001, "test_key")]
        mock_param_data = None

        parser = PythonTraceParser(
            torch_tids={1001},
            hash_data=[],
            python_call_data=mock_call_data,
            param_data=mock_param_data
        )

        parser._gen_param_map()
        self.assertEqual(parser._param_map, {})
        mock_param_data = [MockParamBean("test_kty", {"param1": "value1"})]
        parser = PythonTraceParser(
            torch_tids={1001},
            hash_data=[],
            python_call_data=mock_call_data,
            param_data=mock_param_data
        )

        parser._gen_param_map()
        self.assertEqual(parser._param_map, {"test_key": {"param1": "value1"}})

        module_name_counter = {}
        module_uid_map = {}
        name = "test_module######module_1"
        module_name, module_id = PythonTraceParser.get_module_info_from_value(
            name, module_name_counter, module_uid_map
        )
        self.assertEqual(module_name, "test_module")
        self.assertEqual(module_id, 0)
        self.assertEqual(module_name_counter, {"test_module": 1})
        self.assertEqual(module_uid_map, {"module_1": 1})

        name = "test_module######module_1"
        module_name, module_id = PythonTraceParser.get_module_info_from_value(
            name, module_name_counter, module_uid_map
        )
        self.assertEqual(module_name, "test_module")
        self.assertEqual(module_id, 0)

    def test_py_trace_event_properties(self):
        event = PyTraceEvent(
            start_time=1000, end_time=2000, name="test_func", thread_id=1, process_id=2,
            self_id=3, parent_id=4, call_type=CallType.kPyCallm, module_id=5,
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