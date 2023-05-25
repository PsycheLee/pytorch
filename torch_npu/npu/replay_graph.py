# Copyright (c) 2020 Huawei Technologies Co., Ltd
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

from contextlib import contextmanager
import torch
import torch_npu
from typing import Any, Dict, List, Tuple, Union

class ReplayGraph(torch_npu._C._NPUReplayGraphBase):
    def __new__(cls, **kwargs):
        return super(ReplayGraph, cls).__new__(cls, **kwargs)

    def __generate_replay_graph(self, inputs: list, assigned_outputs: list,
                              returnable_outputs: list, retain_inner_outputs: bool=False):
        super(ReplayGraph, self).generate_replay_graph(inputs, assigned_outputs,
                                                       returnable_outputs, retain_inner_outputs)

    def __replay(self, inputs: list, assigned_outputs: list) -> tuple:
        return super(ReplayGraph, self).replay(inputs, assigned_outputs)

    def __get_inner_outputs(self, inputs: list) -> tuple:
        return super(ReplayGraph, self).get_inner_outputs(inputs)

    def __is_replay_cache_hit(self, inputs: list) -> bool:
        return super(ReplayGraph, self).is_replay_cache_hit(inputs)

def generate_replay_graph(replay_graph: ReplayGraph, inputs: list, assigned_outputs: list,
                          returnable_outputs: list, retain_inner_outputs: bool=False) -> ReplayGraph:
    if replay_graph is None:
        replay_graph = ReplayGraph()

    real_input = []
    for arg in inputs:
        if torch_npu.get_npu_format(arg) == 2:
            arg = torch_npu.npu_format_cast(arg, 0)
        real_input.append(arg)

    real_output = []
    for arg in returnable_outputs:
        if torch_npu.get_npu_format(arg) == 2:
            arg = torch_npu.npu_format_cast(arg, 0)
        real_output.append(arg)

    replay_graph._ReplayGraph__generate_replay_graph(real_input, assigned_outputs, real_output, retain_inner_outputs)
    return replay_graph

@contextmanager
def enable_replay_graph_mode(verbose: bool=False):
    torch_npu._C._npu_enable_replay_graph_mode(verbose)
    yield 1
    torch_npu._C._npu_disable_replay_graph_mode()

class ReplayModule(object):
    '''
    使用示例：
            replay_graph = ReplayModule(model, x)
            output = replay_graph.run(x)
    约束：
    1、当前只支持module的forward的replay执行, 未来支持function
    2、对于不能成一张整图的forward时,使用该接口将报错
    3、module的输入输出只支持能够被lowering基础python类型的结构,第一阶段目标跑通llama模型
    '''

    def __init__(self, fn: torch.nn.Module, *args, **kwargs):
        self.graph_outputs_bind = []
        self.replay_graph = None
        self.fn = fn
        self.build_replay_graph(*args, **kwargs)

    def trans_input_to_tensorlist(self, *args, **kwargs):
        # only trans tuple\list\dict type to list
        fwd_input = []
        fwd_input.extend(self.trans_ori_struct_to_tensorlist(args))
        fwd_input.extend(self.trans_ori_struct_to_tensorlist(kwargs))
        fwd_graph_info = [fwd_input, self.fn.parameters(), self.fn.buffers()]
        graph_inputs = []
        for fwd_info in fwd_graph_info:
            if not isinstance(a, torch.Tensor) or fwd_info.device == "cpu":
                raise AssertionError(r'replay graph input is not a torch.Tensor or cpu tensor!')
            graph_inputs.extend(fwd_info)
        return graph_inputs

    def trans_ori_struct_to_tensorlist(self, a: any):
        # Todo 类型校验
        if isinstance(a, torch.Tensor):
            return [a]
        elif isinstance(a, (tuple, list)):
            inner = []
            for elem in a:
                x = self.trans_ori_struct_to_tensorlist(elem)
                if x is not None:
                    inner.extend(x)
            return inner
        elif isinstance(a, dict):
            inner = []
            for v in a.values():
                x = self.trans_ori_struct_to_tensorlist(v)
                if x is not None:
                    inner.extend(x)
            return inner
        else:
            # 除tensor以外的其他类型 直接丢掉, 不作为图的输入（但是作为trace的输入）
            return []

    def trans_outputlist_to_ori_struct(self, a: any, graph_outputs: List[torch.Tensor]):
        if isinstance(a, torch.Tensor):
            return graph_outputs.pop(0)
        elif isinstance(a, (tuple, list)):
            inner = []
            for elem in a:
                inner.append(self.trans_outputlist_to_ori_struct(elem, graph_outputs))
            if isinstance(a, list):
                return inner
            elif isinstance(a, tuple):
                return tuple(inner)
        elif isinstance(a, dict):
            # tmp = {}
            for k, v in a.items():
                a[k] = self.trans_outputlist_to_ori_struct(v, graph_outputs)
            return a
        else:
            raise NotImplementedError(f"argument of type: {type(a)}")

    def build_replay_graph(self, *args, **kwargs):
        graph_inputs = self.trans_input_to_tensorlist(*args, **kwargs)

        with enable_replay_graph_mode():
            graph_outputs = self.fn.forward(*args, **kwargs)
            self.graph_outputs_bind = graph_outputs
            # 使用fx的args lowering功能，将用户的输出lowering为基本Python类型，也能借此检查是否有不支持的类型提前报错
            base = torch.fx.proxy.TracerBase()
            graph_outputs = base.create_arg(graph_outputs)
            graph_outputs = self.trans_ori_struct_to_tensorlist(graph_outputs)
            self.replay_graph = generate_replay_graph(None, graph_inputs, [], graph_outputs)

    def run_replay_graph(self, *args, **kwargs):
        inputs_full = self.trans_input_to_tensorlist(*args, **kwargs)
        return self.replay_graph._ReplayGraph__replay(inputs_full, [])

    def run(self, *args, **kwargs):
        outputs = self.run_replay_graph(*args, **kwargs)
        return self.trans_outputlist_to_ori_struct(self.graph_outputs_bind, list(outputs))
