from unittest.mock import patch
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.profiler.analysis.prof_common_func._constant import Constant
from torch_npu.profiler.analysis.prof_view.prof_db_parse._db_parser import DbParser


class TestDbParser(TestCase):

    def setUp(self):
        self.test_dir = "temp"
        self.param_dict = {
            "profiler_path": self.test_dir,
            "output_patch": self.test_dir
        }

    @patch('torch_npu.profiler.analysis.prof_common_func._path_manager.ProfilerPathManager.get_cann_path',
           return_value="/mock/cann/path")
    def test_db_parser_with_cann_path_level_none(self, mock_set_cann_path):
        parser = DbParser("test_db_parser", self.param_dict)

        with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._db_parser.ProfilerConfig') as mock_config:
            mock_config.return_value.rank_id = -1
            mock_config.return_value.get_level.return_value = "LEVEL_0"

            with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._db_parser.TorchDb') as mock_torch_db:
                with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._db_parser.AnalysisDb') as mock_analysis_db:
                    with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._db_parser.ProfilerLogger'):
                        with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._db_parser.BasicDbParser.run') as mock_basic_run:
                            with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._db_parser.FwkApiDbParser.run') as mock_fwk_run:
                                with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._db_parser.MemoryDbParser.run') as mock_mem_run:
                                    with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._db_parser.GCRecordDbParser.run') as mock_gc_run:
                                        mock_basic_run.return_value = (Constant.SUCCESS, {})
                                        mock_fwk_run.return_value = (Constant.SUCCESS, {})
                                        mock_mem_run.return_value = (Constant.SUCCESS, {})
                                        mock_gc_run.return_value = (Constant.SUCCESS, {})

                                        status, result = parser.run({})

                                        self.assertEqual(status, Constant.SUCCESS)
                                        self.assertEqual(result, "")

    @patch('torch_npu.profiler.analysis.prof_common_func._path_manager.ProfilerPathManager.get_cann_path',
           return_value=None)  # _db_parser
    def test_db_parser_no_cann_path_level_none(self, mock_get_cann_path):
        parser = DbParser("test_db_parser", self.param_dict)

        with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._db_parser.ProfilerConfig') as mock_config:
            mock_config.return_value.rank_id = -1
            mock_config.return_value.get_level.return_value = Constant.LEVEL_NONE

            with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._db_parser.TorchDb') as mock_torch_db:
                with patch(
                        'torch_npu.profiler.analysis.prof_view.prof_db_parse._db_parser.AnalysisDb') as mock_analysis_db:
                    with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._db_parser.ProfilerLogger'):
                        status, result = parser.run({})

                        self.assertEqual(status, Constant.SUCCESS)
                        self.assertEqual(result, "")


if __name__ == '__main__':
    run_tests()