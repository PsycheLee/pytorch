from unittest.mock import patch
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.profiler.analysis.prof_common_func._constant import Constant
from torch_npu.profiler.analysis.prof_view.prof_db_parse._trace_step_time_db_parser import TraceStepTimeDbParser


class TestTraceStepTimeDbParser(TestCase):

    def setUp(self):
        self.test_dir = "temp"
        self.param_dict = {
            "profiler_path": self.test_dir,
            "output_patch": self.test_dir
        }

    def test_get_compute_data_in_step_with_valid_data(self):
        parser = TraceStepTimeDbParser("test_trace_step_time", self.param_dict)
        step_info = {Constant.START_TS: 1000, Constant.END_TS: 5000}
        device_id = 0
        mock_compute_data = [
            ["op1", 1500, 2500, 0],
            ["op2", 3000, 4000, 0],
        ]
        parser.compute_task_info[device_id] = mock_compute_data
        result = parser._get_compute_data_in_step(step_info, device_id)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].start_ts, 1500)
        self.assertEqual(result[0].end_ts, 2500)
        self.assertEqual(result[1].start_ts, 3000)
        self.assertEqual(result[1].end_ts, 4000)

    def test_init_task_info_from_db_connection_failure(self):
        parser = TraceStepTimeDbParser("test_trace_step_time", self.param_dict)
        with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._trace_step_time_db_parser.TorchDb') as mock_db:
            mock_db_instance = mock_db.return_value
            mock_db_instance.create_connect_db.return_value = False
            with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._trace_step_time_db_parser.print_warn_msg'):
                parser._init_task_info_from_db()

    def test_get_prepare_time_none_first_task(self):
        parser = TraceStepTimeDbParser("test_trace_step_time", self.param_dict)
        result = parser.get_prepare_time(None, {})
        self.assertEqual(result, 0)

    def test_get_e2etime_empty_list(self):
        result = TraceStepTimeDbParser.get_e2e_time([])
        self.assertEqual(result, 0)


if __name__ == '__main__':
    run_tests()