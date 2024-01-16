# Copyright (c) 2024, Huawei Technologies.
# All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from enum import Enum
from ..prof_common_func.constant import convert_ns2us_float
from ..prof_common_func.trace_event_manager import TraceEventManager


class TraceTag(Enum): 
    kPy_Call = 0
    kPy_Return = 1
    kC_Call = 2 
    kC_Return = 3


class CallType(Enum):
    kPyCall = 0
    kPyModuleCall = 1
    kCCall = 2


class PyTraceEvent:

    def __init__(self, start_time, end_time, name, thread_id, process_id, 
            self_id, parent_id, call_type, module_id, call_idx, return_idx):
        self.start_time = start_time
        self.end_time = end_time
        self.name = name
        self.thread_id = thread_id
        self.process_id = process_id
        self.self_id = self_id
        self.parent_id = parent_id
        self.call_type = call_type
        # Only set call_type == CallType.kPyModuleCall
        self.module_id = module_id
        # Index in the list of raw call and return events. This allows one to
        # convert a vector of PyTraceEvents back into the constituent call and
        # return events, even when events share the same timestamp.
        self.call_idx = call_idx
        self.return_idx = return_idx

    @property
    def args(self) -> dict:
        args = {
            "Python id": self.self_id,
            "Python parent id": self.parent_id
        }
        if self.call_type == CallType.kPyModuleCall:
            args['Python module id'] = self.module_id
        return args

    @property
    def show_name(self) -> str:
        if self.call_type == CallType.kPyModuleCall:
            return "%s_%s" % (self.name, self.module_id)
        return self.name


class PythonTraceParser:

    def __init__(self, module_call_data: list, python_call_data: list):
        self._module_call_data = module_call_data
        self._python_call_data = python_call_data
        self._module_name_map = {}
        self._module_id_map = {}

    def get_python_trace_data(self) -> list:
        self._module_name_map, self._module_id_map = self._gen_module_call_map()
        python_trace_event_list = self._replay_stack()
        if not python_trace_event_list:
            return []
        trace_data = [None] * len(python_trace_event_list)
        for i in range(len(python_trace_event_list)):
            event = python_trace_event_list[i]
            trace_data[i] = TraceEventManager.create_python_event(event)
        return trace_data

    def _make_replay_frame(self, call_bean, name, event_idx, call_type, module_id, cur_id, stack):
        return {
            'trace_event': PyTraceEvent(
                        call_bean.start_ns, # start_time
                        -1,                 # end_time, place_holder
                        name,               # name
                        call_bean.tid,      # thread_id
                        call_bean.pid,      # process_id
                        cur_id,             # self_id
                        None,               # parent_id, place_holder
                        call_type,          # call_type
                        module_id,          # module_id
                        event_idx,          # call_idx
                        0),                 # return_idx, place_hodler
            'id': cur_id,
            'parent_id': stack[-1]['id'] if len(stack) > 0 else 0
        }

    def _replay_stack(self) -> list:
        id_counter = 0
        event_idx = 0
        max_call_time = 0
        replay_stack = []
        replay_result = []
        for call_bean in self._python_call_data:
            if call_bean.trace_tag == TraceTag.kPy_Call.value:
                if event_idx in self._module_name_map:
                    replay_stack.append(self._make_replay_frame(
                        call_bean, self._module_name_map[event_idx], event_idx, CallType.kPyModuleCall,
                        self._module_id_map[event_idx], id_counter, replay_stack))
                else:
                    replay_stack.append(self._make_replay_frame(
                        call_bean, call_bean.name, event_idx, CallType.kPyCall,
                        0, id_counter, replay_stack
                    ))
            elif call_bean.trace_tag == TraceTag.kC_Call.value:
                replay_stack.append(self._make_replay_frame(
                    call_bean, call_bean.name, event_idx, CallType.kCCall,
                    0, id_counter, replay_stack))
            elif call_bean.trace_tag in (TraceTag.kPy_Return.value, TraceTag.kC_Return.value):
                if len(replay_stack) > 0:
                    replay_stack[-1]['trace_event'].end_time = call_bean.start_ns
                    replay_stack[-1]['trace_event'].return_idx = event_idx
                    replay_result.append(replay_stack[-1])
                    replay_stack.pop()
            id_counter += 1
            event_idx += 1
            max_call_time = max(max_call_time, call_bean.start_ns)

        while len(replay_stack) > 0:
            replay_stack[-1]['trace_event'].end_time = call_bean.start_ns
            replay_stack[-1]['trace_event'].return_idx = event_idx
            replay_result.append(replay_stack[-1])
            replay_stack.pop()
            event_idx += 1

        event_id_map = {}
        output = []
        for i in range(len(replay_result)):
            output.append(replay_result[i]['trace_event'])
            event_id_map[replay_result[i]['id']] = output[-1]

        # Link parents to children.
        for i in range(len(replay_result)):
            parent_event = event_id_map.get(replay_result[i]['parent_id'], None)
            output[i].parent_id = parent_event.self_id if parent_event is not None else 0
        return output

    def _gen_module_call_map(self):
        module_name_map = {}
        module_id_map = {}
        module_name_uid_map = {}
        for call_bean in self._module_call_data:
            module_name_map[call_bean.idx] = call_bean.module_name
            module_id_map[call_bean.idx] = call_bean.module_uid
            module_name_uid_map.setdefault(call_bean.module_name, set()).add(call_bean.module_uid)
        for module_name, uid_set in module_name_uid_map.items():
            module_name_uid_map[module_name] = sorted(map(int, uid_set))
        for call_idx, module_uid in module_id_map.items():
            module_name = module_name_map[call_idx]
            module_uid = int(module_uid)
            if module_uid in module_name_uid_map[module_name]:
                module_id_map[call_idx] = module_name_uid_map[module_name].index(module_uid)
        return module_name_map, module_id_map
