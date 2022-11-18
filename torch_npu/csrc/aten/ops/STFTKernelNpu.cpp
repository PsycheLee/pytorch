// Copyright (c) 2022, Huawei Technologies.All rights reserved.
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

#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

namespace at_npu {
namespace native {
at::Tensor &stft_out_npu_nocheck(
    const at::Tensor &self,
    int64_t hop_length,
    int64_t win_length,
    bool normalized,
    bool onesided,
    bool return_complex,
    int64_t n_fft,
    at::Tensor &result) {
  OpCommand cmd;
  cmd.Name("STFT")
      .Input(self)
      .Output(result)
      .Attr("hop_length", hop_length)
      .Attr("win_length", win_length)
      .Attr("normalized", normalized)
      .Attr("onesided", onesided)
      .Attr("return_complex", return_complex)
      .Attr("n_fft", n_fft)
      .Run();
  return result;
}

at::Tensor &stft_out_npu_nocheck_window(
    const at::Tensor &self,
    const at::Tensor &window,
    int64_t hop_length,
    int64_t win_length,
    bool normalized,
    bool onesided,
    bool return_complex,
    int64_t n_fft,
    at::Tensor &result) {
  OpCommand cmd;
  cmd.Name("STFT")
      .Input(self)
      .Input(window)
      .Output(result)
      .Attr("hop_length", hop_length)
      .Attr("win_length", win_length)
      .Attr("normalized", normalized)
      .Attr("onesided", onesided)
      .Attr("return_complex", return_complex)
      .Attr("n_fft", n_fft)
      .Run();
  return result;
}

at::Tensor NPUNativeFunctions::stft(
    const at::Tensor &self,
    int64_t n_fft,
    c10::optional<int64_t> hop_length,
    c10::optional<int64_t> win_length,
    const c10::optional<at::Tensor> &window_opt,
    bool normalized,
    c10::optional<bool> onesided,
    c10::optional<bool> return_complex) {
  // infershape
  int64_t dims = self.dim();
  int64_t len = dims == 1 ? self.size(0) : self.size(1);
  int64_t batch = dims == 1 ? 1 : self.size(0);
  bool onesided_ = onesided.value_or(true);
  // for outputting real numbers, we need to set 'return_complex' default to false
  bool return_complex_ = return_complex.value_or(false);
  TORCH_CHECK(!return_complex_,
      "for stft npu kernel, the current version does not support outputting complex numbers.");
  auto hop_length_ = hop_length.value_or(n_fft >> 2);
  auto win_length_ = win_length.value_or(n_fft);
  int64_t n_frames = 1 + (len - n_fft) / hop_length_;
  std::vector<int64_t> result_shape;
  if (batch == 1 && dims == 1) {
    (void)result_shape.push_back((!onesided_) ? n_fft : (n_fft / 2 + 1));
    (void)result_shape.push_back(n_frames);
    (void)result_shape.push_back(2);
  } else {
    (void)result_shape.push_back(batch);
    (void)result_shape.push_back((!onesided_) ? n_fft : (n_fft / 2 + 1));
    (void)result_shape.push_back(n_frames);
    (void)result_shape.push_back(2);
  }

  at::Tensor result = OpPreparation::ApplyTensor(self, result_shape);
  if (window_opt.has_value()) {
    const at::Tensor &window = c10::value_or_else(window_opt, [] { return at::Tensor(); });
    stft_out_npu_nocheck_window(self, window, hop_length_, win_length_,
        normalized, onesided_, return_complex_, n_fft, result);
  }
  else {
    stft_out_npu_nocheck(self, hop_length_, win_length_, normalized, onesided_, return_complex_, n_fft, result);
  }

  return result;
}
} // namespace native
} // namespace at_npu
