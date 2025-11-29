from unittest.mock import patch

import torch_npu.profiler.analysis.prof_common_func._path_manager
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.profiler.analysis.prof_common_func._constant import Constant
from torch_npu.profiler.analysis.prof_view.prepare_parse._relation_parser import RelationParser


class TestRelationParser(TestCase):

    def setUp(self):
        self.test_dir = "temp"
        self.param_dict = {
            "profiler_path": self.test_dir,
            "output_path": self.test_dir
        }

    @patch("torch_npu.profiler.analysis.prof_common_func._path_manager.ProfilerPathManager.get_cann_path",
           return_value="/mock/cann/path")
    def test_relation_parser_handles_exception_in_kernel_dect_retrieval(self, mock_get_cann_path):
        parser = RelationParser("test_relation", self.param_dict)

        deps_data = {
            Constant.TASK_QUEUE_PARSER: {
                Constant.DEQUEUE_DATA: [{"name": "dequeue_op1"}]
            }
        }

        with patch('torch_npu.profiler.analysis.prof_view.prepare_parse._relation_parser.ProfilerLogger'):
            with patch('torch_npu.profiler.analysis.prof_view.prepare_parse._relation_parser.FwkCANNRelationParser') as mock_parser:
                mock_instance = mock_parser.return_value
                mock_instance.get_kernel_dict.side_effect = Exception("Test exception")

                status, result = parser.run(deps_data)
                self.assertEqual(status, Constant.FAIL)
                self.assertEqual(result, {})

    @patch("torch_npu.profiler.analysis.prof_common_func._path_manager.ProfilerPathManager.get_cann_path",
           return_value="/mock/cann/path")
    def test_relation_parser_successfully_processes_valid_data(self, mock_get_cann_path):
        parser = RelationParser("test_relation", self.param_dict)
        mock_dequeue_data = [{"name": "dequeue_op1", "ts": 2000}]
        deps_data = {
            Constant.TASK_QUEUE_PARSER: {
                Constant.DEQUEUE_DATA: mock_dequeue_data
            }
        }

        mock_kernel_dict = {"kernel1": "data1"}

        with patch('torch_npu.profiler.analysis.prof_view.prepare_parse._relation_parser.ProfilerLogger'):
            with patch('torch_npu.profiler.analysis.prof_view.prepare_parse._relation_parser.FwkCANNRelationParser') as mock_parser:
                mock_instance = mock_parser.return_value
                mock_instance.get_kernel_dict.return_value = mock_kernel_dict
                status, result = parser.run(deps_data)
                self.assertEqual(status, Constant.SUCCESS)
                self.assertEqual(result, mock_kernel_dict)

    @patch("torch_npu.profiler.analysis.prof_common_func._path_manager.ProfilerPathManager.get_cann_path",
           return_value="/mock/cann/path")
    def test_relation_parser_handles_missing_task_queue_data(self, mock_get_cann_path):
        parser = RelationParser("test_relation", self.param_dict)

        deps_data = {}

        with patch('torch_npu.profiler.analysis.prof_view.prepare_parse._relation_parser.ProfilerLogger'):
            status, result = parser.run(deps_data)

            self.assertEqual(status, Constant.FAIL)
            self.assertEqual(result, {})


if __name__ == "__main__":
    run_tests()