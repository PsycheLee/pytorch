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
at::Tensor &istft_out_npu_nocheck(
    const at::Tensor &self,
    int64_t hop_length,
    int64_t win_length,
    bool center,
    bool normalized,
    bool onesided,
    bool return_complex,
    c10::optional<int64_t> length,
    int64_t n_fft,
    at::Tensor &result) {
  OpCommand cmd;
  cmd.Name("ISTFT")
      .Input(self)
      .Output(result)
      .Attr("hop_length", hop_length)
      .Attr("win_length", win_length)
      .Attr("center", center)
      .Attr("normalized", normalized)
      .Attr("onesided", onesided);
  if (length.has_value()) {
    cmd.Attr("length", length.value());
  }
   cmd.Attr("return_complex", return_complex)
      .Attr("n_fft", n_fft)
      .Run();
  return result;
}

at::Tensor &istft_out_npu_nocheck_window(
    const at::Tensor &self,
    const at::Tensor &window,
    int64_t hop_length,
    int64_t win_length,
    bool center,
    bool normalized,
    bool onesided,
    bool return_complex,
    c10::optional<int64_t> length,
    int64_t n_fft,
    at::Tensor &result) {
  OpCommand cmd;
  cmd.Name("ISTFT")
      .Input(self)
      .Input(window)
      .Output(result)
      .Attr("hop_length", hop_length)
      .Attr("win_length", win_length)
      .Attr("center", center)
      .Attr("normalized", normalized)
      .Attr("onesided", onesided);
  if (length.has_value()) {
    cmd.Attr("length", length.value());
  }
   cmd.Attr("return_complex", return_complex)
      .Attr("n_fft", n_fft)
      .Run();
  return result;
}

at::Tensor NPUNativeFunctions::istft(
    const at::Tensor &self,
    int64_t n_fft,
    c10::optional<int64_t> hop_length,
    c10::optional<int64_t> win_length,
    const c10::optional<at::Tensor> &window_opt,
    bool center,
    bool normalized,
    c10::optional<bool> onesided,
    c10::optional<int64_t> length,
    bool return_complex) {
  TORCH_CHECK(!return_complex,
              "for istft npu kernel, the current version does not support outputting complex numbers.");
  // initialize optional variables
  int64_t hop_length_ = hop_length.value_or(n_fft >> 2);
  int64_t win_length_ = win_length.value_or(n_fft);
  bool onesided_ = onesided.value_or(true);

  // infershape
  int64_t dims = self.dim();
  int64_t n_frames = (dims == 2 || (dims == 3 && at::isFloatingType(self.scalar_type()))) ? 
                     self.size(1) : self.size(2);
  int64_t batch = (dims == 2 || (dims == 3 && at::isFloatingType(self.scalar_type()))) ? 1 : self.size(0);
  int64_t expected_output_signal_len = n_fft + hop_length_ * (n_frames - 1);
  int64_t start = center ? n_fft / 2 : 0;
  int64_t end;
  if (length.has_value()) {
    end = start + length.value();
  } else {
    end = expected_output_signal_len - static_cast<int64_t>(n_fft / 2);
  }
  c10::SmallVector<int64_t, SIZE> result_shape;
  if (batch == 1 && (dims == 2 || (dims == 3 && at::isFloatingType(self.scalar_type())))) {
    result_shape.emplace_back(end - start);
  } else {
    result_shape.emplace_back(batch);
    result_shape.emplace_back(end - start);
  }
  at::Tensor result = OpPreparation::ApplyTensor(self, result_shape);

  if (window_opt.has_value()) {
    const at::Tensor &window = c10::value_or_else(window_opt, [] { return at::Tensor(); });
    istft_out_npu_nocheck_window(self, window, hop_length_, win_length_, center,
        normalized, onesided_, return_complex, length, n_fft, result);
  }
  else {
    istft_out_npu_nocheck(self, hop_length_, win_length_, center,
        normalized, onesided_, return_complex, length, n_fft, result);
  }

  return result;
}
} // namespace native
} // namespace at_npu
