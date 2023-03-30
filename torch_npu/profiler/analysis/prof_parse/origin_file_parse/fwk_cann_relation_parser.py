import collections

from prof_common_func.file_tag import FileTag
from prof_parse.bean.torch_acl_bean import TorchAclBean
from prof_parse.origin_file_parse.cann_file_parser import CANNFileParser
from prof_parse.origin_file_parse.fwk_file_parser import FwkFileParser


class FwkCANNRelationParser:
    def __init__(self, profiler_path: str):
        self._profiler_path = profiler_path

    def get_relation_data(self: any) -> list:
        relation_data = []
        timeline_data = CANNFileParser(self._profiler_path).get_timeline_data()
        op_mark_data = FwkFileParser(self._profiler_path).get_file_data_by_tag(FileTag.OP_MARK)
        torch_op_data = FwkFileParser(self._profiler_path).get_file_data_by_tag(FileTag.TORCH_OP)
        if not all([timeline_data, op_mark_data, torch_op_data]):
            return relation_data

        acl_to_npu_dict = {}
        for data in timeline_data:
            if data.get("name") == "acl_to_npu" and data.get("ph") == "s":
                acl_to_npu_dict.setdefault(data.get("ts"), []).append(data.get("id"))
        if not acl_to_npu_dict:
            return relation_data
        acl_to_npu_dict = collections.OrderedDict(sorted(acl_to_npu_dict.items(), key=lambda x: x[0]))

        op_mark_data.sort(key=lambda x: x.time_us, reverse=True)
        op_name_dict = {}
        for mark_data in op_mark_data:
            acl_start_time = None
            npu_ids = []
            while acl_to_npu_dict:
                if list(acl_to_npu_dict.keys())[-1] < mark_data.time_us:
                    break
                acl_start_time, npu_ids = acl_to_npu_dict.popitem()
            setattr(mark_data, "acl_start_time", acl_start_time)
            setattr(mark_data, "npu_kernel_list", npu_ids)
            op_name_dict.setdefault(mark_data.name, []).append(mark_data)

        torch_op_data.sort(key=lambda x: x.ts)
        for torch_op in torch_op_data:
            acl_to_npu_list = op_name_dict.get(torch_op.name, [])
            if not acl_to_npu_list:
                continue
            acl_to_npu_data = acl_to_npu_list.pop()
            if acl_to_npu_data.acl_start_time:
                relation_data.append(TorchAclBean(
                    {"torch_op_pid": torch_op.pid, "torch_op_tid": torch_op.tid, "torch_op_start_time": torch_op.ts,
                     "op_name": torch_op.name, "acl_start_time": acl_to_npu_data.acl_start_time,
                     "npu_kernel_list": acl_to_npu_data.npu_kernel_list}))
        return relation_data
