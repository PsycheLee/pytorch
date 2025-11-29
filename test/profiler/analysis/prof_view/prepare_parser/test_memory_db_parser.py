from unittest.mock import patch

from torch_npu.profiler import profile
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.profiler.analysis.prof_common_func._constant import Constant
from torch_npu.profiler.analysis.prof_common_func._id_manager import Str2IdManager
from torch_npu.profiler.analysis.prof_view.prof_db_parse._memory_db_parser import MemoryRecordTableRow, OpMemoryTableRow, MemoryDbParser


class TestMemoryDbParser(TestCase):

    def setUp(self):
        self.test_dir = "temp"
        self.param_dict = {
            "profiler_path": self.test_dir,
            "output_patch": self.test_dir
        }

    def test_get_pta_memory_record_list_empty(self):
        parser = MemoryDbParser("test_memory_db", self.param_dict)
        parser._pta_memory_bean_list = []
        parser.get_pta_memory_record_list()
        self.assertEqual(parser._pta_record_list, [])

    def test_get_pta_ge_record_list_empty_lists(self):
        parser = MemoryDbParser("test_memory_db", self.param_dict)
        parser._ge_record_list = []
        parser._pta_record_list = []
        parser.get_pta_ge_record_list()
        self.assertEqual(parser._record_list, [])

    def test_get_ge_memory_data_record_type_not_found(self):
        parser = MemoryDbParser("test_memory_db", self.param_dict)
        mock_ge_mem_records = [
            ("op1", 100, 1, 1000, 2000, 3000, 4000, 0)
        ]

        with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._memory_db_parser.TorchDb') as mock_torch_db:
            mock_torch_db.return_value.judge_table_exist.return_value = True
            mock_torch_db.return_value.fetch_all_data.return_value = mock_ge_mem_records
            mock_torch_db.return_value.fetch_one_data.return_value = None

            with self.assertRaises(RuntimeError) as context:
                parser.get_ge_memory_data()

            self.assertIn("Failed to find ge memory record type", str(context.exception))

    def test_combine_record_with_existing_last_record(self):
        parser = MemoryDbParser("test_memory_db", self.param_dict)
        last_record = {0: [Str2IdManager().get_id_from_str(Constant.PTA_GE), 900, 50, 100, 25, None, 0]}
        cur_record = [Str2IdManager().get_id_from_str(Constant.PTA), 1000, 100, 200, 50, None, 0]

        result = Parser._combine_record(last_record, cur_record)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], cur_record)
        self.assertEqual(result[1][MemoryRecordTableRow.COMPONENT.value],
                         Str2IdManager().get_id_from_str(Constant.PTA_GE))
        self.assertEqual(result[1][MemoryRecordTableRow.TOTAL_ALLOCATED.value], 150)
        self.assertEqual(result[1][MemoryRecordTableRow.TOTAL_RESERVED.value], 300)
        self.assertEqual(result[1][MemoryRecordTableRow.TOTAL_RESERVED.value], 75)

    def test_combine_record_workspace_component(self):
        parser = MemoryDbParser("test_memory_db", self.param_dict)
        last_record = {}
        cur_record = [Str2IdManager().get_id_from_str(Constant.WORKSPACE), 1000, 100, 200, 50, None, 0]

        result = parser._combine_record(last_record, cur_record)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0], cur_record)

    def test_get_ge_op_mem_data_empty_records(self):
        parser = MemoryDbParser("test_memory_db", self.param_dict)
        ge_mem_records = []
        parser.get_ge_op_mem_data(ge_mem_records)
        self.assertEqual(len(parser._ge_op_memory_data), 0)

    def test_get_ge_memory_data_table_not_exist(self):
        parser = MemoryDbParser("test_memory_db", self.param_dict)

        with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._memory_db_parser.TorchDb') as mock_db:
            mock_db.return_value.judge_table_exist.return_value = False
            parser.get_ge_memory_data()
            self.assertTrue(True)

    def test_get_ge_op_mem_data_negative_size_records(self):
        parser = MemoryDbParser("test_memory_db", self.param_dict)
        ge_mem_records = [
            ("op1", 100, 1, 1000, 2000, 3000, 4000, 0),
            ("op1", 100, 1, -55, 2500, 3500, 4500, 0),
        ]

        parser.get_ge_op_mem_data(ge_mem_records)
        self.assertEqual(len(parser._ge_op_memory_data), 1)
        self.assertEqual(parser._ge_op_memory_data[0][OpMemoryTableRow.NAME.value], "op1")
        self.assertEqual(parser._ge_op_memory_data[0][OpMemoryTableRow.SIZE.value], 1000)
        self.assertEqual(parser._ge_op_memory_data[0][OpMemoryTableRow.ALLOCATION_TIME.value], 2000)
        self.assertEqual(parser._ge_op_memory_data[0][OpMemoryTableRow.RELEASE_TIME.value], 500)
        self.assertEqual(parser._ge_op_memory_data[0][OpMemoryTableRow.ACTIVATION_TIME.value], 500)

    def test_save_memory_data_to_db_empty_data(self):
        parser = MemoryDbParser("test_memory_db", self.param_dict)
        parser._ge_memory_data = []
        parser._pta_op_memory_data = []
        parser._ge_op_memory_data = []
        parser._pta_record_list = []
        parser._ge_record_list = []
        parser._record_list = []

        with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._memory_db_parser.TorchDb') as mock_db:
            mock_db.return_value.judge_table_exist.return_value = False
            mock_db.return_value.create_connect_db.return_value = True
            mock_db.return_value.get_db_path.return_value = "/mock/db/path"
            mock_db.return_value.create_table_with_headers.return_value = None
            mock_db.return_value.insert_data_into_table.return_value = None

            parser.save_memory_data_to_db()
            self.assertTrue(True)


if __name__ == '__main__':
    run_tests()