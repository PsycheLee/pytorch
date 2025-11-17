from unittest.mock import patch, MagicMock
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.profiler.analysis.prof_common_func._constant import Constant
from torch_npu.profiler.analysis.prof_parse._fwk_cann_relation_parser import FwkCANNRelationParser


class TestFwkFileParser(TestCase):

    def test_merge_kernel_mappings_non_overlapping_intervals(self):
        acl_to_npu_dict = {1000000: ["kernel1"], 2000000: ["kernel2"]}
        dequeue_data_list = [
            MagicMock(ts=500000, dur=100000, corr_id=10),
            MagicMock(ts=1500000, dur=100000, corr_id=20)
        ]

        result = FwkCANNRelationParser.combine_kernel_dict(acl_to_npu_dict, dequeue_data_list)

        expected = {}
        self.assertEqual(result, expected)


    def test_get_step_range_empty_step_node_list(self):
        root_node = MagicMock()
        root_node.child_node_list = []

        parser = FwkCANNRelationParser("test_path")
        result = parser.get_step_range(root_node, {"1000000": ["kernel1"]})
        self.assertEqual(result, [])

    def test_get_kernel_dict_empty_acl_to_npu_with_none_level(self):
        with patch('torch_npu.profiler.analysis.prof_parse._fwk_cann_relation_parser.CANNFileParser') as mock_parser, \
                patch('torch_npu.profiler.analysis.prof_parse._fwk_cann_relation_parser.ProfilerConfig') as mock_config:
            mock_parser.return_value.get_acl_to_npu_data.return_value = {}
            mock_config.return_value.get_npu_level.return_value = Constant.LEVEL_NONE

            parser = FwkCANNRelationParser("test_path")
            result = parser.get_kernel_dict([])
            self.assertEqual(result, {})

    def test_merge_kernel_mappings_overlapping_intervals(self):
        acl_to_npu_dict = {1000000: ["kernel1"], 2000000: ["kernel2"]}
        dequeue_data_list = [
            MagicMock(ts=500000, dur=100000, corr_id=10),
            MagicMock(ts=1500000, dur=100000, corr_id=20)
        ]
        result = FwkCANNRelationParser.combine_kernel_dict(acl_to_npu_dict, dequeue_data_list)
        expected = {10: ["kernel1"], 20: ["kernel2"]}
        self.assertEqual(result, expected)

    def test_get_step_range_empty_kernel_dict(self):
        mock_root_node = MagicMock()
        mock_root_node.child_node_list = []
        parser = FwkCANNRelationParser("test_path")
        result = parser.get_step_range(mock_root_node, [])
        self.assertEqual(result, [])

    def test_combine_kernel_dict_empty_dequeue_list(self):
        acl_to_npu_dict = {1000000: ["kernel1", "kernel2"]}
        dequeue_data_list = []
        result = FwkCANNRelationParser.combine_kernel_dict(acl_to_npu_dict, dequeue_data_list)
        self.assertEqual(result, acl_to_npu_dict)

    def test_get_step_range_full_logic(self):
        step_node = MagicMock()
        step_node.is_profiler_step.return_value = True
        step_node.event.name = "ProfilerStep_1"
        step_node.start_time = 1000000
        step_node.end_time = 3000000
        step_node.corr_id_total = [10, 20]

        root_node = MagicMock()
        root_node.child_node_list = [step_node]

        kernel_dict = {
            10: [MagicMock(ts=1100000, end_ns=1200000)],
            20: [MagicMock(ts=2100000, end_ns=2200000)]
        }

        with patch('torch_npu.profiler.analysis.prof_parse._fwk_cann_relation_parser.FwkFileParser') as mock_fwk_parser:
            mock_fwk_parser.return_value.has_task_queue_data.return_value = False
            parser = FwkCANNRelationParser("test_path")
            result = parser.get_step_range(root_node, kernel_dict)

            self.assertEqual(len(result), 1)
            step_range = result[0]
            self.assertEqual(step_range[Constant.STEP_ID], "1")
            self.assertEqual(step_range[Constant.START_TS], 1100000)
            self.assertEqual(step_range[Constant.END_TS], 3000000)
            self.assertEqual(step_range[Constant.FWK_START_TS], 1000000)
            self.assertEqual(step_range[Constant.COMM_OPS], {})

    def test_update_step_nodes_info_overlapping_intervals(self):
        step_node_list = [
            MagicMock(start_time=1000000, end_time=2000000, corr_id_total=None),
            MagicMock(start_time=2500000, end_time=3500000, corr_id_total=None),
        ]
        acl_start_time_list = [1500000, 3000000]

        step_node_list[0].update_corr_id_total = MagicMock()
        step_node_list[1].update_corr_id_total = MagicMock()

        FwkCANNRelationParser._update_step_node_info(step_node_list, acl_start_time_list)

        step_node_list[0].update_corr_id_total.assert_call_once_with(1500000)
        step_node_list[1].update_corr_id_total.assert_call_once_with(3000000)


if __name__ == "__main__":
    run_tests()