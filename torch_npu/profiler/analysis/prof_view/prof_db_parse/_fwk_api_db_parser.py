from collections import defaultdict
from enum import Enum
from ...prof_common_func._db_manager import TorchDb
from ...prof_common_func._file_manager import FileManager
from ...prof_common_func._id_manager import Str2IdManager, ConnectionIdManager, CallChainIdManager
from ...prof_common_func._constant import Constant, DbConstant, TableColumnsManager
from .._base_parser import BaseParser
from ...prof_common_func._log import ProfilerLogger
from ...prof_parse._fwk_file_parser import FwkFileParser

__all__ = []


class ApiType(Enum):
    TORCH_OP = 50001
    TASK_QUEUE = 50002
    PYTHON_TRACE = 50003
    MSTX_OP = 50004


class TorchOpDataOri(Enum):
    START_NS = 0
    END_NS = 1
    GLOBAL_TID = 2
    CONNECTION_ID = 3
    NAME = 4
    SEQUENCE_NUM = 5
    FWD_THREAD_ID = 6
    INPUT_DIMS = 7
    INPUT_SHAPES = 8
    CALL_STACK = 9


class TaskQueueDataOri(Enum):
    START_NS = 0
    END_NS = 1
    GLOBAL_TID = 2
    CORRELATION_ID = 3
    NAME = 4


class PythonTraceApiDataOri(Enum):
    START_NS = 0
    END_NS = 1
    GLOBAL_TID = 2
    NAME = 3


class CannNodeLaunchApiOri(Enum):
    START_NS = 0
    END_NS = 1
    GLOBAL_TID = 2
    CORRELATION_ID = 3


class FwkApiDbParser(BaseParser):

    def __init__(self, name: str, param_dict: dict):
        super().__init__(name, param_dict)
        self._max_cann_connection_id = 0
        self._fwk_apis = []
        ProfilerLogger.init(self._profiler_path, "FwkApiDbParser")
        self.logger = ProfilerLogger.get_instance()

    def run(self, deps_data: dict):
        try:
            self.init_db_connect()
            self.set_start_string_id()
            self.get_max_cann_id()
            fwk_api_data = FwkFileParser(self._profiler_path).get_fwk_api()
            self.get_api_data_for_db(fwk_api_data)
            self.save_api_data_to_db()
        except Exception as error:
            self.logger.error("Failed to generate framework api table, error: %s", str(error), exc_info=True)
            return Constant.FAIL, None
        return Constant.SUCCESS, None

    def get_api_data_for_db(self, fwk_api_data: dict):
        if not fwk_api_data:
            return
        task_enqueues = fwk_api_data.get("task_enqueues", [])
        task_dequeues = fwk_api_data.get("task_dequeues", [])
        for enqueue in task_enqueues:
            self._fwk_apis.append([enqueue[TaskQueueDataOri.START_NS.value],
                                   enqueue[TaskQueueDataOri.END_NS.value],
                                   enqueue[TaskQueueDataOri.GLOBAL_TID.value],
                                   ConnectionIdManager().get_id_from_connection_ids(
                                       [enqueue[TaskQueueDataOri.CORRELATION_ID.value] + self._max_cann_connection_id]),
                                   Str2IdManager().get_id_from_str(enqueue[TaskQueueDataOri.NAME.value]),
                                   None, None, None, None, None, ApiType.TASK_QUEUE.value])
        for dequeue in task_dequeues:
            self._fwk_apis.append([dequeue[TaskQueueDataOri.START_NS.value],
                                   dequeue[TaskQueueDataOri.END_NS.value],
                                   dequeue[TaskQueueDataOri.GLOBAL_TID.value],
                                   ConnectionIdManager().get_id_from_connection_ids(
                                       [dequeue[TaskQueueDataOri.CORRELATION_ID.value] + self._max_cann_connection_id]),
                                   Str2IdManager().get_id_from_str(dequeue[TaskQueueDataOri.NAME.value]),
                                   None, None, None, None, None, ApiType.TASK_QUEUE.value])
        python_trace_apis = fwk_api_data.get("python_trace", [])
        for python_trace_api in python_trace_apis:
            self._fwk_apis.append([python_trace_api[PythonTraceApiDataOri.START_NS.value],
                                   python_trace_api[PythonTraceApiDataOri.END_NS.value],
                                   python_trace_api[PythonTraceApiDataOri.GLOBAL_TID.value],
                                   None,
                                   Str2IdManager().get_id_from_str(python_trace_api[PythonTraceApiDataOri.NAME.value]),
                                   None, None, None, None, None, ApiType.PYTHON_TRACE.value])
        torch_op_apis = fwk_api_data.get("torch_op", [])
        if not torch_op_apis:
            return
        # update torch op api connection id if there is cann api
        if self._max_cann_connection_id != 0:
            for torch_op_api in torch_op_apis:
                # update torch op api inner connection id, include fwd_bwd id
                if torch_op_api[TorchOpDataOri.CONNECTION_ID.value]:
                    torch_op_api[TorchOpDataOri.CONNECTION_ID.value] = [conn_id + self._max_cann_connection_id for conn_id in torch_op_api[TorchOpDataOri.CONNECTION_ID.value]]
            self.get_torch_op_connection_ids_with_cann_api(task_enqueues, task_dequeues, torch_op_apis)
        for torch_op_api in torch_op_apis:
            self._fwk_apis.append([torch_op_api[TorchOpDataOri.START_NS.value],
                                   torch_op_api[TorchOpDataOri.END_NS.value],
                                   torch_op_api[TorchOpDataOri.GLOBAL_TID.value],
                                   None if not torch_op_api[TorchOpDataOri.CONNECTION_ID.value] else ConnectionIdManager().get_id_from_connection_ids(torch_op_api[TorchOpDataOri.CONNECTION_ID.value]),
                                   Str2IdManager().get_id_from_str(torch_op_api[TorchOpDataOri.NAME.value]),
                                   torch_op_api[TorchOpDataOri.SEQUENCE_NUM.value],
                                   torch_op_api[TorchOpDataOri.FWD_THREAD_ID.value],
                                   None if not torch_op_api[TorchOpDataOri.INPUT_DIMS.value] else Str2IdManager().get_id_from_str(torch_op_api[TorchOpDataOri.INPUT_DIMS.value]),
                                   None if not torch_op_api[TorchOpDataOri.INPUT_SHAPES.value] else Str2IdManager().get_id_from_str(torch_op_api[TorchOpDataOri.INPUT_SHAPES.value]),
                                   None if not torch_op_api[TorchOpDataOri.CALL_STACK.value] else CallChainIdManager().get_callchain_id_from_callstack(torch_op_api[TorchOpDataOri.CALL_STACK.value]),
                                   ApiType.TORCH_OP.value])
        mstx_mark_apis = fwk_api_data.get("mstx_op", [])
        if not mstx_mark_apis:
            return
        self.get_mstx_mark_op_connection_ids_with_cann_api(task_enqueues, task_dequeues, mstx_mark_apis)
        for mstx_mark_api in mstx_mark_apis:
            self._fwk_apis.append([mstx_mark_api[TorchOpDataOri.START_NS.value], mstx_mark_api[TorchOpDataOri.END_NS.value], mstx_mark_api[TorchOpDataOri.GLOBAL_TID.value],
                                   None if not mstx_mark_api[TorchOpDataOri.CONNECTION_ID.value] else ConnectionIdManager().get_id_from_connection_ids(mstx_mark_api[TorchOpDataOri.CONNECTION_ID.value]),
                                   Str2IdManager().get_id_from_str(mstx_mark_api[TorchOpDataOri.NAME.value]),
                                   None, mstx_mark_api[TorchOpDataOri.FWD_THREAD_ID.value], None, None, None,
                                   ApiType.MSTX_OP.value])

    def get_mstx_mark_op_connection_ids_with_cann_api(self, task_enqueues: list, task_dequeues: list, mstx_mark_apis: list):
        sql = "select startNs, endNs, globalTid, connectionId from {} order by startNs".format(
            DbConstant.TABLE_MSTX_EVENTS)
        cann_tx_apis = TorchDb().fetch_all_data(sql)
        if not cann_tx_apis:
            raise RuntimeWarning("Failed to get msprof_tx apis")
        mstx_mark_apis.sort(key=lambda x: x[TorchOpDataOri.START_NS.value])
        if task_enqueues and task_dequeues:
            self.get_torch_op_connection_ids_with_task_queue(task_enqueues, task_dequeues, mstx_mark_apis, cann_tx_apis)

    def get_torch_op_connection_ids_with_cann_api(self, task_enqueues: list, task_dequeues: list, torch_op_apis: list):
        torch_op_apis = [api for api in torch_op_apis if not api[TorchOpDataOri.NAME.value].startswith('ProfilerStep#')]
        if not torch_op_apis:
            return
        sql = "select id from {} where value = 'launch'".format(DbConstant.TABLE_STRING_IDS)
        node_launch_str_ids = TorchDb().fetch_one_data(sql)
        node_launch_str_id = 0
        if node_launch_str_ids and node_launch_str_ids[0]:
            node_launch_str_id = node_launch_str_ids[0]
        else:
            raise RuntimeWarning("Failed to find node launch str id")
        sql = "select startNs, endNs, globalTid, connectionId from {} " \
              "where name = {} and type = 10000 order by startNs" \
            .format(DbConstant.TABLE_CANN_API, node_launch_str_id)  # 10000 : node level
        node_launch_apis = TorchDb().fetch_all_data(sql)
        if not node_launch_apis:
            raise RuntimeWarning("Failed to get node launch apis")
        torch_op_apis.sort(key=lambda x: x[TorchOpDataOri.START_NS.value])
        task_dequeues.sort(key=lambda x: x[TaskQueueDataOri.START_NS.value])
        if task_enqueues and task_dequeues:
            self.get_torch_op_connection_ids_with_task_queue(task_enqueues, task_dequeues, torch_op_apis,
                                                             node_launch_apis)
        else:
            self._get_torch_op_connection_ids_without_task_queue(torch_op_apis, node_launch_apis)

    def get_torch_op_connection_ids_with_task_queue(self, task_enqueues: list, task_dequeues: list, torch_op_apis: list,
                                                    node_launch_apis: list):
        # 1. Match node launch and dequeue
        dequeue_corrections_ids = self._match_node_launch_and_dequeue(node_launch_apis, task_dequeues)

        if not dequeue_corrections_ids:
            return

        # 2. Match dequeue and enqueue
        enqueue_dict = self._match_dequeue_and_enqueue(dequeue_corrections_ids, task_enqueues)

        # 3. Match enqueue and torch op
        self._match_enqueue_and_torch_op(enqueue_dict, torch_op_apis)

    @staticmethod
    def _match_node_launch_and_dequeue(node_launch_apis, task_dequeues):
        dequeue_dict = defaultdict(list)
        node_launch_dict = defaultdict(list)
        for dequeue in task_dequeues:
            dequeue_dict[dequeue[TaskQueueDataOri.GLOBAL_TID.value]].append(dequeue)
        for node_launch in node_launch_apis:
            node_launch_dict[node_launch[CannNodeLaunchApiOri.GLOBAL_TID.value]].append(node_launch)
        common_keys = dequeue_dict.keys() & node_launch_dict.keys()
        dequeue_dict = {k: dequeue_dict[k] for k in common_keys}
        node_launch_dict = {k: node_launch_dict[k] for k in common_keys}
        dequeue_corrections_ids = []
        for tid in common_keys:
            dequeue_index = 0
            for node_launch in node_launch_dict[tid]:
                while dequeue_index < len(dequeue_dict[tid]):
                    if dequeue_dict[tid][dequeue_index][TaskQueueDataOri.START_NS.value] > node_launch[
                        CannNodeLaunchApiOri.START_NS.value]:
                        break
                    if dequeue_dict[tid][dequeue_index][TaskQueueDataOri.END_NS.value] < node_launch[
                        CannNodeLaunchApiOri.START_NS.value]:
                        break
                    if (
                            dequeue_dict[tid][dequeue_index][TaskQueueDataOri.START_NS.value] < node_launch[
                        CannNodeLaunchApiOri.START_NS.value]
                            and dequeue_dict[tid][dequeue_index][TaskQueueDataOri.END_NS.value] > node_launch[
                        CannNodeLaunchApiOri.END_NS.value]
                    ):
                        dequeue_correction_id = dequeue_dict[tid][dequeue_index][
                            TaskQueueDataOri.CORRELATION_ID.value]
                        node_launch_correction_id = node_launch[CannNodeLaunchApiOri.CORRELATION_ID.value]
                        dequeue_corrections_ids.append([dequeue_correction_id, node_launch_correction_id])
                    dequeue_index += 1
        return dequeue_corrections_ids

    @staticmethod
    def _match_dequeue_and_enqueue(dequeue_corrections_ids, task_enqueues):
        dequeue_corrections_ids.sort(key=lambda x: x[0])
        task_enqueues.sort(key=lambda x: x[TaskQueueDataOri.CORRELATION_ID.value])
        enqueue_dict = defaultdict(list)
        idx = 0
        for enqueue in task_enqueues:
            while idx < len(dequeue_corrections_ids):
                if enqueue[TaskQueueDataOri.CORRELATION_ID.value] < dequeue_corrections_ids[idx][0]:
                    break
                if enqueue[TaskQueueDataOri.CORRELATION_ID.value] == dequeue_corrections_ids[idx][0]:
                    enqueue_dict[enqueue[TaskQueueDataOri.GLOBAL_TID.value]].append((
                        dequeue_corrections_ids[idx][1],
                        enqueue[TaskQueueDataOri.START_NS.value],
                        enqueue[TaskQueueDataOri.END_NS.value]
                    ))
                    idx += 1
                    break
                idx += 1
        return enqueue_dict

    @staticmethod
    def _match_enqueue_and_torch_op(enqueue_dict, torch_op_apis):
        torch_op_dict = defaultdict(list)
        for torch_op_api in torch_op_apis:
            torch_op_dict[torch_op_api[TorchOpDataOri.GLOBAL_TID.value]].append(torch_op_api)
        common_keys = enqueue_dict.keys() & torch_op_dict.keys()
        enqueue_dict = {k: enqueue_dict[k] for k in common_keys}
        torch_op_dict = {k: torch_op_dict[k] for k in common_keys}
        for tid in common_keys:
            enqueues = enqueue_dict[tid]
            torch_ops = torch_op_dict[tid]
            torch_ops_len = len(torch_ops)
            last_torch_op_index = 0
            for correction_id, enqueue_start_time, enqueue_end_time in enqueues:
                last_torch_op_api = None
                while last_torch_op_index < torch_ops_len:
                    current_op = torch_ops[last_torch_op_index]
                    op_start = current_op[TorchOpDataOri.START_NS.value]
                    op_end = current_op[TorchOpDataOri.END_NS.value]
                    if op_start > enqueue_start_time:
                        break
                    if op_end < enqueue_start_time:
                        last_torch_op_index += 1
                        continue
                    if op_start < enqueue_start_time and op_end > enqueue_end_time:
                        last_torch_op_api = current_op
                        last_torch_op_index += 1
                    else:
                        if last_torch_op_api:
                            break
                        last_torch_op_index += 1

                if last_torch_op_api:
                    torch_ops[last_torch_op_index - 1][TorchOpDataOri.CONNECTION_ID.value].append(correction_id)

    @staticmethod
    def _get_torch_op_connection_ids_without_task_queue(torch_op_apis: list, node_launch_apis: list):
        torch_op_dict = defaultdict(list)
        node_launch_dict = defaultdict(list)
        for torch_op_api in torch_op_apis:
            torch_op_dict[torch_op_api[TorchOpDataOri.GLOBAL_TID.value]].append(torch_op_api)
        for node_launch in node_launch_apis:
            node_launch_dict[node_launch[CannNodeLaunchApiOri.GLOBAL_TID.value]].append(node_launch)
        common_keys = torch_op_dict.keys() & node_launch_dict.keys()
        node_launch_dict = {k: node_launch_dict[k] for k in common_keys}
        torch_op_dict = {k: torch_op_dict[k] for k in common_keys}
        for tid in common_keys:
            node_launch_apis = node_launch_dict[tid]
            torch_ops = torch_op_dict[tid]
            torch_ops_len = len(torch_ops)
            for node_launch_api in node_launch_apis:
                last_torch_op_api = None
                last_torch_op_index = 0
                node_start = node_launch_api[CannNodeLaunchApiOri.START_NS.value]
                node_end = node_launch_api[CannNodeLaunchApiOri.END_NS.value]
                node_corr_id = node_launch_api[CannNodeLaunchApiOri.CORRELATION_ID.value]
                while last_torch_op_index < torch_ops_len:
                    current_op = torch_ops[last_torch_op_index]
                    op_start = current_op[TorchOpDataOri.START_NS.value]
                    op_end = current_op[TorchOpDataOri.END_NS.value]
                    if op_start > node_start:
                        break
                    if node_start > op_end:
                        last_torch_op_index += 1
                        continue
                    if node_start > op_start and node_end < op_end:
                        last_torch_op_api = current_op
                        last_torch_op_index += 1
                    else:
                        if last_torch_op_api:
                            break
                        last_torch_op_index += 1

                if last_torch_op_api:
                    torch_ops[last_torch_op_index - 1][TorchOpDataOri.CONNECTION_ID.value].append(node_corr_id)

    def set_start_string_id(self):
        Str2IdManager().set_start_id(DbConstant.START_STRING_ID_FWK_API)

    def get_max_cann_id(self):
        if not TorchDb().judge_table_exist(DbConstant.TABLE_CANN_API):
            return
        sql = "select max(connectionId) from {}".format(DbConstant.TABLE_CANN_API)
        connectionIds = TorchDb().fetch_one_data(sql)
        if connectionIds and connectionIds[0]:
            self._max_cann_connection_id = connectionIds[0] + 1

    def init_db_connect(self) -> None:
        if not TorchDb().create_connect_db():
            raise RuntimeError(f"Failed to connect to db file: {TorchDb().get_db_path()}")

    def save_fwk_api(self):
        if not self._fwk_apis:
            return
        TorchDb().create_table_with_headers(DbConstant.TABLE_PYTORCH_API,
                                            TableColumnsManager.TableColumns.get(DbConstant.TABLE_PYTORCH_API))
        TorchDb().insert_data_into_table(DbConstant.TABLE_PYTORCH_API, self._fwk_apis)

    def save_string_ids(self):
        TorchDb().create_table_with_headers(DbConstant.TABLE_STRING_IDS,
                                            TableColumnsManager.TableColumns.get(DbConstant.TABLE_STRING_IDS))
        TorchDb().insert_data_into_table(DbConstant.TABLE_STRING_IDS,
                                         Str2IdManager().get_all_string_2_id_data())

    def sava_connection_ids(self):
        connection_ids = ConnectionIdManager().get_all_connection_ids()
        if not connection_ids:
            return
        save_connection_ids = []
        for index, conn_ids in connection_ids.items():
            for conn_id in conn_ids:
                save_connection_ids.append([index, conn_id])
        TorchDb().create_table_with_headers(DbConstant.TABLE_CONNECTION_IDS,
                                            TableColumnsManager.TableColumns.get(DbConstant.TABLE_CONNECTION_IDS))
        TorchDb().insert_data_into_table(DbConstant.TABLE_CONNECTION_IDS, save_connection_ids)

    def save_callchain_ids(self):
        callchain_ids = CallChainIdManager().get_all_callchain_id()
        if not callchain_ids:
            return
        save_callchain_ids = []
        for index, callstack_ids in callchain_ids.items():
            for callstack_id in callstack_ids:
                save_callchain_ids.append([index] + callstack_id)
        TorchDb().create_table_with_headers(DbConstant.TABLE_PYTORCH_CALLCHAINS,
                                            TableColumnsManager.TableColumns.get(DbConstant.TABLE_PYTORCH_CALLCHAINS))
        TorchDb().insert_data_into_table(DbConstant.TABLE_PYTORCH_CALLCHAINS, save_callchain_ids)

    def save_enum_api_types_to_db(self):
        if not TorchDb().judge_table_exist(DbConstant.TABLE_ENUM_API_TYPE):
            TorchDb().create_table_with_headers(DbConstant.TABLE_ENUM_API_TYPE,
                                                TableColumnsManager.TableColumns.get(DbConstant.TABLE_ENUM_API_TYPE))
        api_types = [
            (ApiType.TORCH_OP.value, 'op'),
            (ApiType.TASK_QUEUE.value, 'queue'),
            (ApiType.PYTHON_TRACE.value, 'trace'),
            (ApiType.MSTX_OP.value, 'mstx')
        ]
        TorchDb().insert_data_into_table(DbConstant.TABLE_ENUM_API_TYPE, api_types)

    def save_api_data_to_db(self):
        self.save_fwk_api()
        self.save_string_ids()
        self.sava_connection_ids()
        self.save_callchain_ids()
        self.save_enum_api_types_to_db()
