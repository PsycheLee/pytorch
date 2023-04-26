import collections

from torch_npu.profiler.analysis.prof_common_func.file_tag import FileTag
from torch_npu.profiler.analysis.prof_parse.bean.torch_acl_bean import TorchAclBean
from torch_npu.profiler.analysis.prof_parse.origin_file_parse.cann_file_parser import CANNFileParser
from torch_npu.profiler.analysis.prof_parse.origin_file_parse.fwk_file_parser import FwkFileParser


class FwkCANNRelationParser:
    def __init__(self, profiler_path: str):
        self._profiler_path = profiler_path

    @classmethod
    def _match_torch_op(cls, torch_op_data: list, mark_time: float, is_task_queue: bool = True) -> any:
        if is_task_queue:
            torch_op_data.sort(key=lambda x: x.ts + x.dur)
            for torch_op in torch_op_data:
                if torch_op.ts + torch_op.dur >= mark_time:
                    if torch_op.ts > mark_time:
                        break
                    return torch_op
        else:
            torch_op_data.sort(key=lambda x: x.ts, reverse=True)
            for torch_op in torch_op_data:
                if torch_op.ts <= mark_time:
                    if torch_op.ts + torch_op.dur < mark_time:
                        break
                    return torch_op

    def get_relation_data(self: any) -> list:
        relation_data = []
        acl_to_npu_dict = CANNFileParser(self._profiler_path).get_acl_and_npu_data()
        op_mark_data = FwkFileParser(self._profiler_path).get_file_data_by_tag(FileTag.OP_MARK)
        torch_op_data = FwkFileParser(self._profiler_path).get_file_data_by_tag(FileTag.TORCH_OP)
        if not torch_op_data or not acl_to_npu_dict:
            return relation_data
        acl_to_npu_dict = collections.OrderedDict(sorted(acl_to_npu_dict.items(), key=lambda x: x[0]))
        torch_op_data.sort(key=lambda x: x.ts + x.dur)
        if not op_mark_data:
            for acl_start_time, kernel_ids in acl_to_npu_dict.items():
                matched_torch_op = self._match_torch_op(torch_op_data, acl_start_time, is_task_queue=False)
                if not matched_torch_op:
                    continue
                relation_data.append(TorchAclBean(
                    {"torch_op_pid": matched_torch_op.pid, "torch_op_tid": matched_torch_op.tid,
                     "torch_op_start_time": matched_torch_op.ts, "op_name": matched_torch_op.name,
                     "acl_start_time": acl_start_time, "npu_kernel_list": kernel_ids}))
            return relation_data

        op_mark_data.sort(key=lambda x: x.time_us, reverse=True)
        enqueue_end_data, dequeue_start_data = [], []
        for op_mark in op_mark_data:
            if op_mark.is_enqueue_end:
                enqueue_end_data.append(op_mark)
            elif op_mark.is_dequeue_start:
                dequeue_start_data.append(op_mark)

        acl_corr_id_dict = {}
        for acl_start_time, kernel_ids in acl_to_npu_dict.items():
            corr_id = None
            while dequeue_start_data:
                if dequeue_start_data[-1].time_us > acl_start_time:
                    break
                corr_id = dequeue_start_data.pop().corr_id
            if corr_id is not None:
                acl_corr_id_dict[corr_id] = {"acl_start_time": acl_start_time, "kernel_ids": kernel_ids}

        for enqueue_data in enqueue_end_data:
            matched_torch_op = self._match_torch_op(torch_op_data, enqueue_data.time_us)
            if matched_torch_op:
                relation_data.append(TorchAclBean(
                    {"torch_op_pid": matched_torch_op.pid, "torch_op_tid": matched_torch_op.tid,
                     "torch_op_start_time": matched_torch_op.ts, "op_name": matched_torch_op.name,
                     "acl_start_time": acl_corr_id_dict.get(enqueue_data.corr_id, {}).get("acl_start_time"),
                     "npu_kernel_list": acl_corr_id_dict.get(enqueue_data.corr_id, {}).get("kernel_ids", [])}))
        return relation_data
