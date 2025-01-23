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
import warnings
import torch_npu._C


class mstx:
    @staticmethod
    def mark(message:str = "", stream=None):
        if stream:
            if isinstance(stream, torch_npu.npu.streams.Stream):
                stream = stream.npu_stream
                torch_npu._C._mark_with_stream(message, stream)
            else:
                warnings.warn("Invalid message for mstx.mark func. Please input valid stream.")
        else:
            torch_npu._C._mark_on_host(message)
