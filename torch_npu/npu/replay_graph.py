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


class WrapModule(object):
    def __init__(self, module, fwd_func, requires_grad=False, warm_up_step=3, verbose=False):
        self.module = module
        self.fwd_func = fwd_func
        self.cur_step = 0
        self.fwd_graph = None
        self.bwd_graph = None
        self.param_grad = []
        self.verbose = verbose
        self.requires_grad = requires_grad
        self.none_output_idx = []
        self.warm_up_step = warm_up_step if self.requires_grad else 1

    def __wrap_forward(self, *args, **kwargs):
        for arg in args:
            if not isinstance(arg, torch.Tensor):
                raise TypeError("All args should be tensor in replay graph mode")

        for arg in kwargs.values():
            if not isinstance(arg, torch.Tensor):
                raise TypeError("All args should be tensor in replay graph mode")

        replay_cache = False
        if self.fwd_graph is not None:
            origin_inputs = [arg for arg in args if isinstance(arg, torch.Tensor)]
            replay_cache = self.fwd_graph._ReplayGraph__is_replay_cache_hit(origin_inputs)
            origin_inputs = []

        if self.cur_step < self.warm_up_step or not replay_cache:
            self.cur_step = self.cur_step + 1
            for p in self.module.parameters():
                p.grad = torch.zeros_like(p)
            shallow_args = ()
            fwd_inputs = []
            for arg in args:
                if isinstance(arg, torch.Tensor):
                    shallow_input = torch.empty_like(arg)
                    if self.requires_grad:
                        shallow_input.requires_grad_(True)
                    tu = (shallow_input,)
                    fwd_inputs.append(shallow_input)
                    shallow_args = shallow_args + tu
                else:
                    tu = (arg,)
                    shallow_args = shallow_args + tu

            with enable_replay_graph_mode(self.verbose):
                shallow_fwd_output = self.fwd_func(*shallow_args, **kwargs)
                
                if self.requires_grad and not isinstance(shallow_fwd_output, torch.Tensor):
                    raise TypeError("shallow_fwd_output shoule be one tensor.")

                # shallow_fwd_output must be a tensor list
                if isinstance(shallow_fwd_output, torch.Tensor):
                    shallow_fwd_output = [shallow_fwd_output]
                if isinstance(shallow_fwd_output, tuple):
                    shallow_fwd_output = list(shallow_fwd_output)
                
                shallow_fwd_output_tmp = shallow_fwd_output
                shallow_fwd_output = []
                iid = 0;
                for it in (shallow_fwd_output_tmp):
                  if (it is None):
                    print("shallow_fwd_output----", type(it), iid)
                    self.none_output_idx.append(iid)
                  else:
                    print("shallow_fwd_output----", type(it), it.size())
                    shallow_fwd_output.append(it)
                  iid = iid + 1

                fwd_graph_info = [fwd_inputs, self.module.parameters(), self.module.buffers()]
                fwd_graph_inputs = []
                for fwd_info in fwd_graph_info:
                    fwd_graph_inputs.extend(fwd_info)
                for it in (fwd_graph_inputs):
                  print("fwd_graph_inputs----", type(it), it.size())
                fwd_assigned_outputs = []

                self.fwd_graph = generate_replay_graph(replay_graph=self.fwd_graph,
                                                       inputs=fwd_graph_inputs,
                                                       assigned_outputs=fwd_assigned_outputs,
                                                       returnable_outputs=shallow_fwd_output,
                                                       retain_inner_outputs=self.requires_grad)


            saved_var, fwd_graph_inputs, bwd_graph_inputs, grad_input = [], [], [], []
            grad_output, shallow_fwd_output, fwd_inputs, shallow_input = [], [], [], []
            fwd_graph_info, bwd_graph_info = [], []


        class ReplayFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *args, **kwargs):
                fwd_inputs = [arg for arg in args if isinstance(arg, torch.Tensor)]
                fwd_inputs_full_info = [fwd_inputs, self.module.parameters(), self.module.buffers()]
                fwd_inputs_full = []
                for info in fwd_inputs_full_info:
                    fwd_inputs_full.extend(info)
                fwd_assigned_outputs = []
                
                iid = 0
                for iter in fwd_inputs_full:
                    if iter is None:
                        continue
                    print("--------------ins cpu {} {}".format(iid, iter.cpu()[0][:4]))
                    iid = iid + 1
                    
                fwd_output = self.fwd_graph._ReplayGraph__replay(inputs=fwd_inputs_full,
                                                                 assigned_outputs=fwd_assigned_outputs)

                all_outputs = []
                none_output_idx_tmp = self.none_output_idx
                none_output_idx = 0
                for i in range(len(fwd_output) + len(none_output_idx_tmp)):
                    if none_output_idx < len(none_output_idx_tmp):
                        if (i == none_output_idx_tmp[none_output_idx]):
                            all_outputs.append(None)
                            none_output_idx = none_output_idx + 1
                            continue
                    all_outputs.append(fwd_output[i - none_output_idx])
                return all_outputs

            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx, *grad_outputs):
                raise ValueError("Backward is not supported.")


        ret = ReplayFunction.apply(*args, **kwargs)
        if ret[0] is None:
            raise ValueError("ReplayFunction return has no value")
        iid=0
        for iter in ret:
            if iter is None:
                continue
            print("--------------out cpu {} {}".format(iid, iter.cpu()[0][:4]))
            iid = iid + 1

        return ret


def make_replay_graph(module: torch.nn.Module, requires_grad: bool=True, verbose_: bool=False) -> torch.nn.Module:
    wrap_module = WrapModule(module, module.forward, requires_grad=requires_grad, verbose=verbose_)
    module.forward = wrap_module._WrapModule__wrap_forward
    module.is_replay_graph = True
    return module


def generate_replay_graph(replay_graph: ReplayGraph, inputs: list, assigned_outputs: list,
                          returnable_outputs: list, retain_inner_outputs: bool=False) -> ReplayGraph:
    if replay_graph is None:
        replay_graph = ReplayGraph()
    replay_graph._ReplayGraph__generate_replay_graph(inputs, assigned_outputs, returnable_outputs, retain_inner_outputs)
    return replay_graph

@contextmanager
def enable_replay_graph_mode(verbose: bool=False):
    torch_npu._C._npu_enable_replay_graph_mode(verbose)
    yield 1
    torch_npu._C._npu_disable_replay_graph_mode()
