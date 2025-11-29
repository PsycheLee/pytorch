import math
from unittest.mock import patch
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.profiler.analysis.prof_common_func._constant import Constant
from torch_npu.profiler.analysis.prof_view.prof_db_parse._step_info_db_parser import StepInfoDbParser


class TestStepInfoDbParser(TestCase):

    def setUp(self):
        self.test_dir = "temp"
        self.param_dict = {
            "profiler_path": self.test_dir,
            "output_patch": self.test_dir
        }

    def test_step_info_db_parser_get_step_range_empty_step_list_no_tsk_data(self):
        parser = StepInfoDbParser("test_step_info", self.param_dict)

        with patch('torch_npu.profiler.analysis.prof_view.prof_db_parse._step_info_db_parser.TorchDb') as mock_db:
            mock_db_instance = mock_db.return_value
            mock_db_instance.create_connect_db.return_value = True
            mock_db_instance.judge_table_exist.side_effect = [True, True]
            mock_db_instance.fetch_all_data.side_effect = [[], []]

            result = parser.get_step_range(None)

            self.assertEqual(len(result), 1)
            self.assertIsNone(result[0][Constant.STEP_ID])
            self.assertEqual(result[0][Constant.START_TS], 0)
            self.assertTrue(math.isinf(result[0][Constant.END_TS]))
            self.assertEqual(result[0][Constant.TASK_INFO], {})
            self.assertEqual(result[0][Constant.FWK_START_TS], 0)


if __name__ == '__main__':
    run_tests()