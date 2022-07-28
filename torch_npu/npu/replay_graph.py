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

import torch
import torch_npu

class ReplayGraph(torch_npu._C._NPUReplayGraphBase):
    def __new__(cls, **kwargs):
        return super(ReplayGraph, cls).__new__(cls, **kwargs)

    def generate_replay_graph(self, inputs, assigned_outputs,
                              returnable_outputs, retain_inner_outputs=False):
        super(ReplayGraph, self).generate_replay_graph(inputs, assigned_outputs,
                                                       returnable_outputs, retain_inner_outputs)

    def replay(self, inputs, assigned_outputs):
        return super(ReplayGraph, self).replay(inputs, assigned_outputs)

    def get_inner_outputs(self, inputs):
        return super(ReplayGraph, self).get_inner_outputs(inputs)

    def is_replay_cache_hit(self, inputs):
        return super(ReplayGraph, self).is_replay_cache_hit(inputs)


class WrapModule(object):
    def __init__(self, module, func, warm_up_step=3, verbose=False):
        self.module = module
        self.func = func
        self.warm_up_step = warm_up_step
        self.cur_step = 0
        self.fwd_graph = None
        self.bwd_graph = None
        self.call_func = None
        self.param_grad = []
        self.verbose = verbose

    def wrap_forward(self, *args, **kwargs):
        origin_inputs = []
        for arg in args:
            if isinstance(arg, torch.Tensor):
                arg.requires_grad_(True)
                origin_inputs.append(arg)

        replay_cache = False
        if (self.fwd_graph is not None):
            replay_cache = self.fwd_graph.is_replay_cache_hit(origin_inputs)

        if (self.cur_step < self.warm_up_step) or not (replay_cache):
            for p in self.module.parameters():
                p.grad = torch.zeros_like(p)
            shallow_args = ()
            fwd_inputs = []
            for arg in args:
                if isinstance(arg, torch.Tensor):
                    shallow_input = torch.empty_like(arg)
                    shallow_input.requires_grad_(True)
                    tu = (shallow_input,)
                    fwd_inputs.append(shallow_input)
                    shallow_args = shallow_args + tu
                else:
                    tu = (arg,)
                    shallow_args = shallow_args + tu

            torch_npu.npu.enable_replay_graph_mode(self.verbose)

            shallow_fwd_output = self.func(*shallow_args, **kwargs)
            fwd_graph_inputs = []
            fwd_graph_inputs.extend(fwd_inputs)
            fwd_graph_inputs.extend(self.module.parameters())
            fwd_graph_inputs.extend(self.module.buffers())
            fwd_assigned_outputs = []
            if (self.fwd_graph is None):
                self.fwd_graph = generate_replay_graph(inputs=fwd_graph_inputs,
                                                       assigned_outputs=fwd_assigned_outputs,
                                                       returnable_outputs=[shallow_fwd_output],
                                                       retain_inner_outputs=True)
            else:
                self.fwd_graph.generate_replay_graph(inputs=fwd_graph_inputs,
                                                     assigned_outputs=fwd_assigned_outputs,
                                                     returnable_outputs=[shallow_fwd_output],
                                                     retain_inner_outputs=True)

            saved_var = self.fwd_graph.get_inner_outputs(inputs=origin_inputs)
            grad_input = torch.empty_like(shallow_fwd_output)
            torch.autograd.backward(shallow_fwd_output, grad_input)

            self.param_grad = []
            for p in self.module.parameters():
                if p.grad is not None:
                    self.param_grad.append(p.grad)

            grad_output = []
            for fwd_input in fwd_inputs:
                grad_output.append(fwd_input.grad)

            bwd_graph_inputs = []
            bwd_graph_inputs.extend(fwd_graph_inputs)
            bwd_graph_inputs.extend(saved_var)
            bwd_graph_inputs.append(grad_input)
            bwd_graph_inputs.extend(self.param_grad)
            bwd_graph_inputs.extend([shallow_fwd_output])
            if (self.bwd_graph is None):
                self.bwd_graph = generate_replay_graph(inputs=bwd_graph_inputs,
                                                       assigned_outputs=self.param_grad,
                                                       returnable_outputs=grad_output)
            else:
                self.bwd_graph.generate_replay_graph(inputs=bwd_graph_inputs,
                                                     assigned_outputs=self.param_grad,
                                                     returnable_outputs=grad_output)

            torch_npu.npu.disable_replay_graph_mode()

        self.cur_step = self.cur_step + 1

        class ReplayFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *args, **kwargs):
                fwd_inputs = []
                for arg in args:
                    if isinstance(arg, torch.Tensor):
                        fwd_inputs.append(arg)

                fwd_inputs_full = []
                fwd_inputs_full.extend(fwd_inputs)
                fwd_inputs_full.extend(self.module.parameters())
                fwd_inputs_full.extend(self.module.buffers())
                fwd_assigned_outputs = []
                fwd_output = self.fwd_graph.replay(inputs=fwd_inputs_full, assigned_outputs=fwd_assigned_outputs)
                save_var = self.fwd_graph.get_inner_outputs(inputs=origin_inputs)
                ctx.fwd_input = fwd_inputs
                ctx.saved_var = save_var
                ctx.output = fwd_output[0]
                fwd_output[0].requires_grad_(True)
                return fwd_output

            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx, *grad_outputs):
                need_init_grad = False
                for p in self.module.parameters():
                    if p.grad is None:
                        need_init_grad = True
                        break

                if need_init_grad:
                    self.param_grad = []
                    for p in self.module.parameters():
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        self.param_grad.append(p.grad)

                bwd_inputs_full = []
                bwd_inputs_full.extend(ctx.fwd_input)
                bwd_inputs_full.extend(self.module.parameters())
                bwd_inputs_full.extend(self.module.buffers())
                bwd_inputs_full.extend(ctx.saved_var)
                bwd_inputs_full.extend(grad_outputs)
                bwd_inputs_full.extend(self.param_grad)
                bwd_inputs_full.extend([ctx.output])
                bwd_output = self.bwd_graph.replay(inputs=bwd_inputs_full, assigned_outputs=self.param_grad)
                ctx.saved_var = []
                ctx.output = []
                return bwd_output

        ret = ReplayFunction.apply(*args, **kwargs)
        return ret[0]


def make_replay_graph(module, verbose_=False):
    wrap_module = WrapModule(module, module.forward, verbose=verbose_)
    module.forward = wrap_module.wrap_forward
    module.is_replay_graph = True
    return module


def generate_replay_graph(inputs, assigned_outputs, returnable_outputs, retain_inner_outputs=False):
    replay_graph = ReplayGraph()
    replay_graph.generate_replay_graph(inputs, assigned_outputs, returnable_outputs, retain_inner_outputs)
    return replay_graph