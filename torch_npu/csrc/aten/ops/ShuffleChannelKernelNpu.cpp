// Copyright (c) 2022 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {
    at::Tensor NPUNativeFunctions::channel_shuffle(const at::Tensor &self, int64_t group){
        TORCH_CHECK(self.dim() >= 3,
                    "pixel_shuffle expects input to have at least 3 dimensions, but got input with ",
                    self.dim(), " dimension(s)");
        TORCH_CHECK(
            group > 0,
            "channel_shuffle expects a positive upscale_factor, but got ",
            group);
        // Format: N, C, H, W
        int64_t n = self.size(0);
        int64_t c = self.size(1);
        int64_t h = self.size(2);
        int64_t w = self.size(3);
        TORCH_CHECK(
            c%group == 0,
            "channel_shuffle expects expects its input's 'channel' dimension to be divisible by the group ",
            group);
        at::Tensor result = OpPreparation::ApplyTensor(self);
        OpCommand cmd;
        cmd.Name("ShuffleChannel")
        .Input(self)
        .Attr("group", group)
        .Output(result)
        .Run();
        return result;
    }
}
}