from torch_npu.profiler.analysis.prof_common_func.constant import Constant
from torch_npu.profiler.analysis.prof_common_func.file_manager import FileManager
from torch_npu.profiler.analysis.prof_common_func.file_tag import FileTag
from torch_npu.profiler.analysis.prof_parse.origin_file_parse.cann_file_parser import CANNFileParser
from torch_npu.profiler.analysis.prof_parse.origin_file_parse.fwk_cann_relation_parser import FwkCANNRelationParser
from torch_npu.profiler.analysis.prof_parse.origin_file_parse.fwk_file_parser import FwkFileParser
from torch_npu.profiler.analysis.prof_parse.tb_view.base_view_parser import BaseViewParser


class TraceViewParser(BaseViewParser):

    def __init__(self, profiler_path: str):
        super().__init__(profiler_path)

    def generate_view(self: any, output_path: str = None) -> None:
        timeline_data = CANNFileParser(self._profiler_path).get_timeline_all_data()
        timeline_data = self._filter_iteration_id(timeline_data)
        self._add_torch_to_acl_and_npu_line(timeline_data)
        self._add_fwk_timeline(timeline_data)
        if output_path:
            FileManager.create_json_file_by_path(output_path, timeline_data)
            return
        FileManager.create_json_file(self._profiler_path, timeline_data, "trace_view.json")

    def _filter_iteration_id(self: any, json_data: list) -> list:
        result_json = []
        for data in json_data:
            if data.get("name", "").find("Iteration") == -1:
                result_json.append(data)
        return result_json

    def _add_fwk_timeline(self: any, json_data: list) -> None:
        torch_op_data = FwkFileParser(self._profiler_path).get_file_data_by_tag(FileTag.TORCH_OP)
        if not torch_op_data:
            return
        pid = None
        tid_set = set()
        torch_op_trace_list = []
        for torch_op in torch_op_data:
            pid = torch_op.pid
            tid_set.add(torch_op.tid)
            torch_op_trace_list.append({
                "ph": "X", "name": torch_op.name, "pid": f"0_{torch_op.pid}", "tid": torch_op.tid, "ts": torch_op.ts,
                "dur": torch_op.dur, "args": torch_op.args
            })
        json_data.extend(torch_op_trace_list)
        json_data.extend(
            [{"ph": "M", "name": Constant.PROCESS_NAME, "pid": f"0_{pid}", "tid": 0, "args": {"name": "Python"}},
             {"ph": "M", "name": Constant.PROCESS_LABEL, "pid": f"0_{pid}", "tid": 0, "args": {"labels": "CPU"}},
             {"ph": "M", "name": Constant.PROCESS_SORT, "pid": f"0_{pid}", "tid": 0, "args": {"sort_index": 0}}])
        for tid in tid_set:
            json_data.extend([{"ph": "M", "name": Constant.THREAD_NAME, "pid": f"0_{pid}", "tid": tid,
                               "args": {"name": f"Thread {tid}"}},
                              {"ph": "M", "name": Constant.THREAD_SORT, "pid": f"0_{pid}", "tid": tid,
                               "args": {"sort_index": tid}}])

        task_queue_data = FwkFileParser(self._profiler_path).get_file_data_by_tag(FileTag.OP_MARK)
        task_queue_data.sort(key=lambda x: x.time_us)

        has_add_dequeue_thread = False
        enqueue_start, dequeue_start = None, None
        for task_queue in task_queue_data:
            if task_queue.is_enqueue_start:
                enqueue_start = task_queue
            elif task_queue.is_enqueue_end:
                if enqueue_start:
                    json_data.append(
                        {"ph": "X", "name": task_queue.name, "pid": f"0_{task_queue.pid}", "tid": task_queue.tid,
                         "ts": enqueue_start.time_us, "dur": task_queue.time_us - enqueue_start.time_us, "args": {}})
                    enqueue_start = None
            elif task_queue.is_dequeue_start:
                if not has_add_dequeue_thread:
                    json_data.extend(
                        [{"ph": "M", "name": Constant.THREAD_NAME, "pid": f"0_{task_queue.pid}", "tid": task_queue.tid,
                          "args": {"name": f"Thread {task_queue.tid} :Dequeue"}},
                         {"ph": "M", "name": Constant.THREAD_SORT, "pid": f"0_{task_queue.pid}", "tid": task_queue.tid,
                          "args": {"sort_index": max(tid_set) + 1}}])
                    has_add_dequeue_thread = True
                dequeue_start = task_queue
            elif task_queue.is_dequeue_end:
                if dequeue_start:
                    json_data.append(
                        {"ph": "X", "name": task_queue.name, "pid": f"0_{task_queue.pid}", "tid": task_queue.tid,
                         "ts": dequeue_start.time_us, "dur": task_queue.time_us - dequeue_start.time_us, "args": {}})
                    dequeue_start = None

    def _add_torch_to_acl_and_npu_line(self: any, json_data: list) -> None:
        relation_data_list = FwkCANNRelationParser(self._profiler_path).get_relation_data()
        if not relation_data_list:
            return
        end_point_list = []
        for data in json_data:
            if data.get("name", "") in Constant.ACL_OP_EXE_NAME:
                end_point_list.append(
                    {"ph": "f", "bp": "e", "name": "torch_to_acl", "id": data.get("ts"), "pid": data.get("pid"),
                     "tid": data.get("tid"), "ts": data.get("ts"), "cat": "async_acl_npu"})
            elif data.get("name") == "acl_to_npu" and data.get("ph") == "f":
                end_point_list.append({"ph": "f", "bp": "e", "name": "torch_to_npu",
                                       "id": data.get("id", "").replace("-", "_"), "pid": data.get("pid"),
                                       "tid": data.get("tid"), "ts": data.get("ts"), "cat": "async_npu"})
        json_data.extend(end_point_list)

        for relation_data in relation_data_list:
            # torch to acl line start_point
            json_data.append({"ph": "s", "bp": "e", "name": "torch_to_acl", "id": relation_data.acl_start_time,
                              "pid": f"0_{relation_data.torch_op_pid}", "tid": relation_data.torch_op_tid,
                              "ts": relation_data.torch_op_start_time, "cat": "async_acl_npu"})
            # torch to npu line start_point
            for kernel_id in relation_data.npu_kernel_list:
                json_data.append({"ph": "s", "bp": "e", "name": "torch_to_npu", "id": kernel_id,
                                  "pid": f"0_{relation_data.torch_op_pid}", "tid": relation_data.torch_op_tid,
                                  "ts": relation_data.torch_op_start_time, "cat": "async_npu"})
