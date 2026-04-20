import os
from collections import defaultdict

from ._fwk_file_parser import FwkFileParser
from .._profiler_config import ProfilerConfig
from ..prof_bean._torch_op_node import TorchOpNode
from ..prof_common_func._constant import Constant, print_error_msg
from ..prof_common_func._log import ProfilerLogger
from ..prof_parse._cann_file_parser import CANNFileParser

__all__ = []


class FwkCANNRelationParser:
    def __init__(self, profiler_path: str):
        self._profiler_path = profiler_path
        ProfilerLogger.init(self._profiler_path, "FwkCANNRelationParser")
        self.logger = ProfilerLogger.get_instance()

    @classmethod
    def combine_kernel_dict(cls, acl_to_npu_dict: dict, dequeue_data_list: list):
        if not dequeue_data_list:
            return acl_to_npu_dict

        from collections import defaultdict

        # Group by "tid" for dequeue
        tid_dequeue = defaultdict(list)
        for d in dequeue_data_list:
            tid_dequeue[d.tid].append(d)

        # Group ACL by tid ("Value" is a list, it needs to be expanded.)
        tid_acl_to_npu_dict = defaultdict(list)
        for acl_start_time, acl_event_list in acl_to_npu_dict.items():
            for acl_event in acl_event_list:
                tid_acl_to_npu_dict[acl_event.tid].append((acl_start_time, acl_event))

        # Sort by time
        for tid in tid_dequeue:
            tid_dequeue[tid].sort(key=lambda x: x.ts)
        for tid in tid_acl_to_npu_dict:
            tid_acl_to_npu_dict[tid].sort(key=lambda x: x[0])

        kernel_dict = {}
        for tid, dequeue_list in tid_dequeue.items():
            acl_list = tid_acl_to_npu_dict.get(tid, [])
            index = 0
            for acl_start, acl_obj in acl_list:
                while index < len(dequeue_list):
                    dq = dequeue_list[index]
                    if dq.ts > acl_start:
                        break
                    if acl_start <= dq.ts + dq.dur:
                        kernel_dict.setdefault(dq.corr_id, []).extend([acl_obj])
                        break
                    index += 1
        return kernel_dict

    @classmethod
    def _update_step_node_info(cls, step_node_list: list, acl_start_time_list: list):
        step_node_list.sort(key=lambda x: x.start_time)
        index = 0
        for acl_start_time in acl_start_time_list:
            while index < len(step_node_list):
                step_node = step_node_list[index]
                if step_node.start_time <= acl_start_time <= step_node.end_time:
                    step_node.update_corr_id_total(acl_start_time)
                    break
                if acl_start_time < step_node.start_time:
                    break
                index += 1

    def get_kernel_dict(self, dequeue_data: list) -> dict:
        acl_to_npu_dict = CANNFileParser(self._profiler_path).get_acl_to_npu_data()
        if not acl_to_npu_dict and ProfilerConfig().get_level() != Constant.LEVEL_NONE:
            error_msg = (
                f"Failed to get acl to npu flow events. "
                f"For details, please check the logs at: {os.path.join(self._profiler_path, 'logs')}"
            )
            print_error_msg(error_msg)
            return acl_to_npu_dict
        return self.combine_kernel_dict(acl_to_npu_dict, dequeue_data)

    def get_step_range(self, root_node: TorchOpNode, kernel_dict: dict):
        if not kernel_dict:
            self.logger.error("Get step range failed, the kernel dict is empty.")
            return []
        # Get ProfilerStep#x node
        step_node_list = [node for node in root_node.child_node_list if node.is_profiler_step()]
        if not step_node_list:
            self.logger.warning("Get step range failed, the step node list is empty.")
            return []
        
        # Gather flow events start time in each step node
        if not FwkFileParser(self._profiler_path).has_task_queue_data():
            acl_start_time_list = sorted(list(kernel_dict.keys()))
            self._update_step_node_info(step_node_list, acl_start_time_list)
        # Get step range on device by flow events
        step_range = []
        for step_node in step_node_list:
            step_id = step_node.event.name.split("#")[-1]
            if not step_node.corr_id_total:
                self.logger.error("There is no flow events in %s range.", step_node.event.name)
                continue
            corr_id_list = sorted(step_node.corr_id_total)
            min_index, max_index = 0, len(corr_id_list) - 1
            min_kernel_list, max_kernel_list = [], []
            while min_index < len(corr_id_list):
                min_kernel_list = kernel_dict.get(corr_id_list[min_index], [])
                if min_kernel_list:
                    break
                min_index += 1
            while max_index >= 0:
                max_kernel_list = kernel_dict.get(corr_id_list[max_index], [])
                if max_kernel_list:
                    break
                max_index -= 1

            device_start_ts = min(
                [kernel.ts for kernel in min_kernel_list]) if min_kernel_list else step_node.start_time
            device_end_ts = max(
                [kernel.end_ns for kernel in max_kernel_list]) if max_kernel_list else Constant.INVALID_VALUE
            step_range.append(
                {Constant.STEP_ID: step_id, Constant.START_TS: device_start_ts,
                 Constant.END_TS: max(device_end_ts, step_node.end_time), Constant.COMM_OPS: {},
                 Constant.FWK_START_TS: step_node.start_time})
        return step_range
