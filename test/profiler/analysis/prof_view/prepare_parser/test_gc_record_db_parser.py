from unittest.mock import patch
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.profiler.analysis.prof_common_func._constant import Constant
from torch_npu.profiler.analysis.prof_view.prof_db_parse._gc_record_db_parser import GCRecordDbParser


class TestGcRecordDbParser(TestCase):

    def setUp(self):
        self.test_dir = "temp"
        self.param_dict = {
            "profiler_path": self.test_dir,
            "output_patch": self.test_dir
        }

    def test_gc_record_db_parser_save_gc_record_data_to_db_empty(self):
        parser = GCRecordDbParser("test_gc_record", self.param_dict)
        parser._gc_record_data = []

        with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._gc_record_db_parser.ProfilerLogger'):
            with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._gc_record_db_parser.TorchDb') as mock_db:
                mock_db_instance = mock_db.return_value
                parser.save_gc_record_data_to_db()

                self.assertFalse(mock_db_instance.create_table_with_headers.called)
                self.assertFalse(mock_db_instance.insert_data_into_table.called)

    def test_gc_record_db_parser_run_db_connection_failure(self):
        parser = GCRecordDbParser("test_gc_record", self.param_dict)

        with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._gc_record_db_parser.ProfilerLogger'):
            with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._gc_record_db_parser.TorchDb') as mock_db:
                mock_db_instance = mock_db.return_value
                mock_db_instance.create_connect_db.return_value = False

                status, result = parser.run({})

                self.assertEqual(status, Constant.FAIL)
                self.assertIsNone(result)

    def test_gc_record_db_parser_run_success(self):
        parser = GCRecordDbParser("test_gc_record", self.param_dict)

        with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._gc_record_db_parser.ProfilerLogger'):
            with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._gc_record_db_parser.TorchDb') as mock_db:
                with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._gc_record_db_parser.FwkFileParser') as mock_parser:
                    mock_db_instance = mock_db.return_value
                    mock_db_instance.create_connect_db.return_value = True

                    mock_parser_instance = mock_parser.return_value
                    mock_parser_instance.get_gc_record_db_data.return_value = [{"name": "gc_op1", "ts": 1000}]

                    with patch.object(parser, 'save_gc_record_data_to_db'):
                        status, result = parser.run({})

                        self.assertEqual(status, Constant.SUCCESS)
                        self.assertIsNone(result)


if __name__ == '__main__':
    run_tests()