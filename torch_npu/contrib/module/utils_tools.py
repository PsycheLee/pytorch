# Copyright (c) 2023, Huawei Technologies.All rights reserved.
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

import sys
import os
import torch
import torch_npu
from typing import Optional

class Profile(object):
    def __init__(self,
                 total_steps: int = 10,
                 save_path: str = "./npu_profiling",
                 profile_type: Optional[str] = None):
        r"""Dump TORCH/CANN/GE profiling data
        
        Parameters:
            total_steps:    The step to dump profiling data
            save_path:      Save path of data
            profile_type:   The type of profile, Optional['TORCH', 'CANN', 'GE']

        Note:
            When dumping GE profiling data, the configuration of 'GE_PROFILING_TO_STD_OUT'
        needs to be before model.to(device).

            Example:
                >>> model = Vgg16()
                >>> os.environ['GE_PROFILING_TO_STD_OUT'] = '1'
                >>> model.to(device)
        """
        self.step_count = 0
        self.save_path = save_path
        self.profile_type = profile_type
        self.enable = self.profile_type in ['TORCH', 'CANN', 'GE']
        self.total_steps = total_steps

        if self.enable:
            if self.profile_type == "TORCH":
                self.output_path = ps.path.join(save_path, 'torch_profiling')
                self.prof = torch.autograd.profiler.profile(record_shapes=True, use_npu=True)
            elif self.profile_type == "CANN":
                self.output_path = ps.path.join(save_path, 'cann_profiling')
                self.prof = torch.npu.profile(self.output_path)
            elif self.profile_type == "GE":
                self.output_path = ps.path.join(save_path, 'ge_profiling')
                self.prof = torch.npu.profile(self.output_path)
            elif self.profile_type is not None:
                raise ValueError("the profile type '%s' is invaild." % (self.profile_type))

            try:
                os.makedirs(self.output_path, exist_ok=True)
            except Exception:
                raise ValueError("the path of '%s' is invaild." % (self.save_path))

    def start(self):
        if self.enable:
            self.step_count = self.step_count + 1
            if self.step_count == self.total_steps:
                self.prof.__enter__()

    def end(self):
        if self.enable and self.step_count == self.total_steps:
            self.prof.__exit__(None, None, None)
            if self.profile_type == "TORCH":
                self.prof.export_chrome_trace(os.path.join(self.output_path, "torch_prof.json"))
            sys.exit()
