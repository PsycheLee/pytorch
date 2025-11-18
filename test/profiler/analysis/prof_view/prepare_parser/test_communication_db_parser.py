import math
from unittest.mock import patch

import torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.profiler.analysis.prof_common_func._constant import Constant
from torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser import CommunicationDbParser


class TestCommunicationDbParser(TestCase):

    def setUp(self):
        self.test_dir = "temp"
        self.param_dict = {
            "profiler_path": self.test_dir,
            "output_path": self.test_dir
        }

    def test_communication_db_parser_set_step_and_type_info_p2p(self):
        parser = CommunicationDbParser("test_comm", self.param_dict)
        parser.step_list = [{"step_id": "1", "start_ts": 0, "end_ts": 1000000}]

        with patch.object(parser, 'HCOM_SEND', 'hccl_send'):
            with patch.object(parser, 'HCOM_RECEIVE', 'hccl_receive'):
                with patch.object(parser, 'HCOM_BATCHSENDRECV', 'hccl_batchsendrecv'):
                    with patch.object(parser, 'P2P', 'P2P'):
                        with patch.object(parser, 'COLLECTIVE', 'COLLECTIVE'):
                            with patch.object(parser, 'TOTAL', 'hccl_total'):
                                band_width_data = [
                                    ["hccl_send_op1", "group1", "type1", 100, 200, 50.0, 0.5, 1024, 1, 300]
                                ]
                                matrix_data = [
                                    ["hccl_send_op1", "group1", "0", "1", "type1", 100, 200, 50.0]
                                ]
                                time_data = [
                                    ["hccl_send_op1", "group1", 1000, 500, 200, 100, 150, 50]
                                ]

                                step_band_width_data, step_matrix_data, step_time_data = \
                                    parser.set_step_and_type_info_for_db_data(band_width_data, matrix_data, time_data)

                                self.assertEqual(len(step_time_data), 1)
                                self.assertEqual(step_time_data[0][-1], 'P2P')
                                self.assertEqual(step_time_data[0][-2], 'step1')

    def test_communication_db_parser_save_communication_db_data_success(self):
        parser = CommunicationDbParser("test_comm", self.param_dict)

        mock_band_width_data = [("op1", "group1", "type1", 100, 200, 50.0, 0.5, 1024, 1, 300, "step1", "P2P")]
        mock_matrix_data = [("op1", "group1", "0", "1", "type1", 100, 200, 50.0, "step1", "P2P", "hccl_send_op1")]
        mock_time_data = [("op1", "group1", 1000, 500, 200, 100, 150, 50, "step1", "P2P")]

        with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.AnalysisDb') as mock_analysis_db:
            mock_db_instance = mock_analysis_db.return_value
            mock_db_instance.create_connect_db.return_value = True

            with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.ProfilerLogger'):
                parser.save_communication_db_data(mock_band_width_data, mock_matrix_data, mock_time_data)

                self.assertTrue(mock_db_instance.create_connect_db.called)
                self.assertTrue(mock_db_instance.create_table_with_headers.called)
                self.assertTrue(mock_db_instance.insert_data_into_table.called)

    def test_communication_db_parser_init_step_list_empty(self):
        parser = CommunicationDbParser("test_comm", self.param_dict)
        deps_data = {}
        parser._init_step_list(deps_data)
        self.assertEqual(len(parser.step_list), 1)
        self.assertIsNone(parser.step_list[0][Constant.STEP_ID])
        self.assertEqual(parser.step_list[0][Constant.START_TS], 0)
        self.assertTrue(math.isinf(parser.step_list[0][Constant.END_TS]))

    def test_communication_db_parser_set_step_and_type_info_collective(self):
        parser = CommunicationDbParser("test_comm", self.param_dict)
        parser.step_list = [{"step_id": "1", "start_ts": 0, "end_ts": 1000000}]

        with patch.object(parser, 'HCOM_SEND', 'hccl_send'):
            with patch.object(parser, 'HCOM_RECEIVE', 'hccl_receive'):
                with patch.object(parser, 'HCOM_BATCHSENDRECV', 'hccl_batchsendrecv'):
                    with patch.object(parser, 'P2P', 'P2P'):
                        with patch.object(parser, 'COLLECTIVE', 'COLLECTIVE'):
                            with patch.object(parser, 'TOTAL', 'hccl_total'):
                                band_width_data = [
                                    ["op1", "group1", "type1", 100, 200, 50.0, 0.5, 1024, 1, 300]
                                ]
                                matrix_data = [
                                    ["op1", "group1", "0", "1", "type1", 100, 200, 50.0]
                                ]
                                time_data = [
                                    ["op1", "group1", 1000, 500, 200, 100, 150, 50]
                                ]

                                step_band_width_data, step_matrix_data, step_time_data = \
                                    parser.set_step_and_type_info_for_db_data(band_width_data, matrix_data, time_data)

                                self.assertEqual(len(step_time_data), 1)
                                self.assertEqual(step_time_data[0][-1], 'COLLECTIVE')
                                self.assertEqual(step_time_data[0][-2], 'step1')


    def test_communication_db_parser_generate_communication_db_with_files(self):
        parser = CommunicationDbParser("test_comm", self.param_dict)

        with patch(
                'torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.CANNFileParser') as mock_parser:
            mock_instance = mock_parser.return_value
            mock_instance.get_file_list_by_type.return_value = {"mock_db_file.db"}

            with patch(
                    'torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.CommunicationDbParser.get_communication_db_data') as mock_get_data:
                mock_get_data.return_value = ([], [], [])

                with patch(
                        'torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.CommunicationDbParser.set_step_and_type_info_for_db_data') as mock_set_step:
                    mock_set_step.return_value = ([], [], [])

                    with patch(
                            'torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.CommunicationDbParser.reformat_matrix_db_data') as mock_reformat:
                        mock_reformat.return_value = []

                        with patch(
                                'torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.CommunicationDbParser.save_communication_db_data') as mock_save:
                            with patch(
                                    'torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.ProfilerLogger'):
                                parser.generate_communication_db()

                                # Should not raise any exception
                                self.assertTrue(True)

    def test_communication_db_parser_init_step_list_with_data(self):
        parser = CommunicationDbParser("test_comm", self.param_dict)
        deps_data = {
            Constant.STEP_INFO_DB_PARSER: [
                {
                    Constant.STEP_ID: "1",
                    Constant.START_TS: 1000,
                    Constant.END_TS: 2000,
                    Constant.TASK_INFO: []
                }
            ]
        }

        parser._init_step_list(deps_data)

        self.assertEqual(len(parser.step_list), 1)
        self.assertEqual(parser.step_list[0][Constant.STEP_ID], "1")
        self.assertEqual(parser.step_list[0][Constant.START_TS], 1000)
        self.assertEqual(parser.step_list[0][Constant.END_TS], 2000)

    def test_communication_db_parser_get_communication_db_data_all_tables(self):
        parser = CommunicationDbParser("test_comm", self.param_dict)

        mock_bandwidth_data = [("op1", "group1", "type1", 100, 10, 10.0, 0.5, 50, 2, 20)]
        mock_matrix_data = [("op1", "group1", 0, 1, "type1", 100, 10, 10.0)]
        mock_time_data = [("op1", "group1", 1000, 20, 10, 5, 3, 2)]

        with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.DbManager.create_connect_db') as mock_connect:
            mock_conn = mock_connect.return_value
            mock_conn.__iter__.return_value = [mock_conn, mock_conn]

            with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.DbManager.judge_table_exist') as mock_judge:
                mock_judge.side_effect = [True, True, True]

                with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.DbManager.fetch_all_data') as mock_fetch:
                    mock_fetch.side_effect = [mock_bandwidth_data, mock_matrix_data, mock_time_data]

                    with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.DbManager.destroy_db_connect'):
                        band_width_data, matrix_data, time_data = parser.get_communication_db_data("/mock/db/path")
                        self.assertEqual(band_width_data, mock_bandwidth_data)
                        self.assertEqual(matrix_data, mock_matrix_data)
                        self.assertEqual(time_data, mock_time_data)

    def test_communication_db_parser_generate_communication_db_no_files(self):
        parser = CommunicationDbParser("test_comm", self.param_dict)

        with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.CANNFileParser') as mock_parser:
            mock_instance = mock_parser.return_value
            mock_instance.get_file_list_by_type.return_value = set()

            with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.ProfilerLogger'):
                parser.generate_communication_db()
                self.assertTrue(True)

    def test_communication_db_parser_run_exception(self):
        parser = CommunicationDbParser("test_comm", self.param_dict)
        with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.ProfilerLogger'):
            with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.CommunicationDbparser._init_step_list') as mock_init_step_list:
                mock_init_step_list.side_effect = Exception("Test exception")

                status, result = parser.run({})
                self.assertEqual(status, Constant.FAIL)
                self.assertIsNone(result)

    def test_communication_db_parser_get_communication_db_data_no_files(self):
        parser = CommunicationDbParser("test_comm", self.param_dict)
        with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.CANNFileParser') as mock_parser:
            mock_instance = mock_parser.return_value
            mock_instance.get_file_list_by_type.return_value = set()

            band_width_data, matrix_data, time_data = parser.get_communication_db_data("/mock/path")

            self.assertEqual(band_width_data, [])
            self.assertEqual(matrix_data, [])
            self.assertEqual(time_data, [])

    def test_communication_db_parser_run_success(self):
        parser = CommunicationDbParser("test_comm", self.param_dict)
        with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.ProfilerLogger'):
            with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.CommunicationDbparser._init_step_list') as mock_init_step:
                with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._communication_db_parser.CommunicationDbparser.generate_view') as mock_generate_view:
                    mock_init_step.return_value = None
                    mock_generate_view.return_value = None

                    status, result = parser.run({})
                    self.assertEqual(status, Constant.SUCCESS)
                    self.assertIsNone(result)

    def test_communication_db_parser_reformat_matrix_db_data_empty(self):
        parser = CommunicationDbParser("test_comm", self.param_dict)
        result = parser.reformat_matrix_db_data([])
        self.assertEqual(result, [])


if __name__ == '__main__':
    run_tests()