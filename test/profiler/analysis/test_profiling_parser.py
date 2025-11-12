import os
import re
from datetime import datetime
from unittest.mock import Mock, patch

from torch_npu.profiler.analysis.prof_common_func._constant import Constant, print_info_msg, print_error_msg, \
    print_warn_msg
from torch_npu.profiler.analysis.prof_common_func._cann_package_manager import CannPackageManager
from torch_npu.profiler.analysis.prof_common_func._path_manager import ProfilerPathManager
from torch_npu.profiler.analysis.prof_common_func._task_manager import ConcurrentTasksManager
from torch_npu.profiler.analysis.prof_common_func._log import ProfilerLogger
from torch_npu.profiler.analysis.prof_common_func._utils import no_exception_func
from torch_npu.profiler.analysis.prof_config._parser_config import ParserConfig
from torch_npu.profiler.analysis.prof_parse._cann_file_parser import CANNFileParser
from torch_npu.profiler.analysis._profiler_config import ProfilerConfig
from torch_npu.utils._path_manager import PathManager
import torch_npu.profiler.analysis._profiling_parser as profiling_parser
from torch_npu.testing.testcase import TestCase, run_tests


class TestProfilingParser(TestCase):
    def test_run_parser_with_cann_path_default_db_support(self):
        with patch('torch_npu.profiler.analysis.prof_common_func._path_manager.ProfilerPathManager') as mock_path_manager, \
                patch('torch_npu.profiler.analysis.prof_parse._cann_file_parser.CANNFileParser') as mock_cann_parser, \
                patch('torch_npu.profiler.analysis.prof_config._parser_config.ParserConfig') as mock_parser_config, \
                patch('torch_npu.profiler.prof_common_func._task_manager.ConcurrentTasksManager') as mock_manager, \
                patch('torch_npu.profiler.analysis.prof_common_func._cann_package_manager.CannPackageManager') as mock_cann_package:
            mock_path_manager.get_cann_path.return_value = "/cann/path"
            mock_cann_parser_instance = Mock()
            mock_cann_parser.return_value = mock_cann_parser_instance
            mock_parser_config.COMMON_CONFIG = {"text": {"analysis_type": [Mock()]}, "db": {"analysis_type": [Mock()]}}
            mock_parser_config.LEVEL_NONE_CONFIG = {"text": {"analysis_type": [Mock()]},
                                                    "db": {"analysis_type": [Mock()]}}
            mock_parser_config.PARSER_NAME_MAP = {Mock: "parser_name"}
            mock_manager_instance = Mock()
            mock_manager.return_value = mock_manager_instance
            mock_cann_package.is_support_default_export_db.return_value = True
            mock_cann_package.is_support_export_db.return_value = True

            parser = profiling_parser.ProfilingParser(
                profiler_path="/test/path",
                analysis_type="analysis_type",
                output_path="/output/path",
                kwargs={})

        with patch('torch_npu.profiler.analysis._profiler_config.ProfilerConfig') as mock_config:
            mock_config_instance = Mock()
            mock_config_instance.export_type = ["text"]
            mock_config_instance.activities = ["activity1"]
            mock_config_instance.get_level.return_value = "Level_1"
            mock_config.return_value = mock_config_instance

            parser.run_parser()
            mock_cann_parser_instance.del_summary_and_timeline_data.assert_called()
            mock_cann_parser_instance.del_output_path_data.assert_called()

            mock_manager.assert_called()
            mock_manager_instance.add_task.assert_called()
            mock_manager_instance.run.assert_called()

    def test_run_parser_without_cann_path(self):
        with patch('torch_npu.profiler.analysis.prof_common_func._path_manager.ProfilerPathManager') as mock_path_manager, \
                patch('torch_npu.profiler.analysis.prof_common_func._task_manager.ConcurrentTasksManager') as mock_manager, \
                patch('torch_npu.profiler.analysis.prof_config._parser_config.ParserConfig') as mock_parser_config:
            mock_path_manager.get_cann_path.return_value = None
            mock_parser_config.ONLY_FWK_CONFIG = {"text": {"analysis_type": [Mock()]}}
            mock_parser_config.PARSER_NAME_MAP = {Mock: "parser_name"}
            mock_manager_instance = Mock()
            mock_manager.return_value = mock_manager_instance

            parser = profiling_parser.ProfilingParser(
                profiler_path="/test/path",
                analysis_type="analysis_type",
                output_path="/output/path",
                kwargs={}
            )

            with patch('torch_npu.profiler.analysis._profiler_config.ProfilerConfig') as mock_config:
                mock_config_instance = Mock()
                mock_config_instance.export_type = ["text"]
                mock_config_instance.activities = ["activity1"]
                mock_config.return_value = mock_config_instance

                parser.run_parser()
                mock_manager.assert_called()
                mock_manager_instance.add_task.assert_called()
                mock_manager_instance.run.assert_called()

    def test_profiling_parser_init_tensorboard(self):
        with patch('torch_npu.utils._path_manager.PathManager') as mock_path_manager:
            mock_path_manager.remove_path_safety = Mock()
            mock_path_manager.make_dir_safety = Mock()
            parser = profiling_parser.ProfilingParser(
                profiler_path="/test/path",
                analysis_type=Constant.TENSORBOARD_TRACE_HANDLER,
                output_path="/output/path",
                kwargs={}
            )
            self.assertEqual(parser._profiler_path, "/test/path")
            self.assertEqual(parser._analysis_type, Constant.TENSORBOARD_TRACE_HANDLER)
            self.assertEqual(parser._output_path, "/test/path/ASCEND_PROFILER_OUTPUT")
            mock_path_manager.remove_path_safety.assert_called()
            mock_path_manager.make_dir_safety.assert_called()

    def test_simplify_data_without_flag(self):
        with patch('torch_npu.profiler.analysis.prof_common_func._path_manager.ProfilerPathManager') as mock_path_manager, \
                patch('torch_npu.utils._path_manager.PathManager') as mock_path_manager2:
            mock_path_manager.get_cann_path.return_value = "/cann/path"
            mock_path_manager.get_device_path.return_value = ["/device1", "/device2"]
            mock_path_manager.get_host_path.return_value = "/host/path"
            mock_path_manager2.remove_path_safety = Mock()

            profiling_parser.ProfilingParser.simplify_data("/test/path", False)
            self.assertEqual(mock_path_manager2.remove_path_safety.call_count, 3)

    def test_update_export_type_with_db_not_in_export(self):
        with patch('torch_npu.profiler.analysis._profiler_config.ProfilerConfig') as mock_config:
            mock_config_instance = Mock()
            mock_config_instance.export_type = ["text"]
            mock_config.return_value = mock_config_instance

            parser = profiling_parser.ProfilingParser(
                profiler_path="/test/path",
                analysis_type="other_type",
                output_path="/output/path",
                kwargs={'export_type': 'text'}
            )
            parser.update_export_type()
            self.assertEqual(mock_config_instance.export_type, "text")

    def test_analyse_profiling_data_exception_handling(self):
        with patch('torch_npu.profiler.analysis.prof_common_func._log.ProfilerLogger') as mock_logger, \
                patch('torch_npu.profiler.analysis._profiler_config.ProfilerConfig') as mock_config, \
                patch('torch_npu.profiler.analysis.prof_common_func._path_manager.ProfilerPathManager') as mock_path_manager, \
                patch('torch_npu.profiler.analysis.prof_parse._cann_file_parser.CANNFileParser') as mock_cann_parser, \
                patch('torch_npu.profiler.analysis.prof_common_func._task_manager.ConcurrentTasksManager') as mock_manager:
            mock_logger_instance = Mock()
            mock_logger.get_instance.return_value = mock_logger_instance
            mock_logger.init = Mock()

            mock_path_manager.get_cann_path.return_value = '/cann/path'
            mock_cann_parser_instance = Mock()
            mock_cann_parser.return_value = mock_cann_parser_instance

            mock_manager_instance = Mock()
            mock_manager.return_value = mock_manager_instance

            mock_config_instance = Mock()
            mock_config_instance.export_type = ["text"]
            mock_config_instance.activities = ["activity1"]
            mock_config.return_value = mock_config_instance

            parser = profiling_parser.ProfilingParser(
                profiler_path="/test/path",
                analysis_type="other_type",
                output_path="/output/path",
                kwargs={}
            )

            with patch.object(parser, 'run_parser', side_effect=Exception('Parsing failed')):
                parser.analyse_profiling_data()
                mock_logger_instance.error.assert_called()

    def test_update_export_type_no_db_support(self):
        with patch('torch_npu.profiler.analysis._profiler_config.ProfilerConfig') as mock_config, \
                patch('torch_npu.profiler.analysis.prof_common_func._path_manager.ProfilerPathManager') as mock_path_manager, \
                patch('torch_npu.profiler.analysis.prof_common_func._cann_package_manager.CannPackageManager') as mock_cann_package:
            mock_config_instance = Mock()
            mock_config_instance.export_type = ["db"]
            mock_config.return_value = mock_config_instance
            mock_path_manager.get_cann_path.return_value = "/cann/path"
            mock_cann_package.is_supprot_export_db.return_value = False
            parser = profiling_parser.ProfilingParser(
                profiler_path="/test/path",
                analysis_type="other_type",
                output_path="/output/path",
                kwargs={}
            )

            with self.assertRaises(RuntimeError) as context:
                parser.update_export_type()

        self.assertIn("Current CANN package version does not support export db", str(context.exception))

    def test_update_export_type_db_with_chrome_trace(self):
        with patch('torch_npu.profiler.analysis._profiler_config.ProfilerConfig') as mock_config, \
                patch('torch_npu.profiler.analysis.prof_common_func._constant.print_warn_msg') as mock_print_warn:
            mock_config_instance = Mock()
            mock_config_instance.export_type = ["db"]
            mock_config.return_value = mock_config_instance
            parser = profiling_parser.ProfilingParser(
                profiler_path="/test/path",
                analysis_type=Constant.EXPORT_CHROME_TRACE,
                output_path="/output/path",
                kwargs={}
            )
            parser.update_export_type()

            self.assertEqual(mock_config_instance.export_type, [Constant.Text])
            mock_print_warn.assert_called()


if __name__ == "__main__":
    run_tests()





