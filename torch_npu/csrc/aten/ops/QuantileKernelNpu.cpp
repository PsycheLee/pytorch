// Copyright (c) 2022 Huawei Technologies Co., Ltd
// Copyright (c) 2022, Facebook CORPORATION.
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

#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

namespace at_npu {
namespace native {
namespace {
c10::SmallVector<int64_t, SIZE> quantile_npu_output_size(const at::Tensor& self, const at::Tensor &q, bool keep_dims, c10::optional<int64_t> _dim) {
  std::vector<int64_t> out_shape;
  int64_t dim = at::maybe_wrap_dim(_dim.value_or(0), self.dim(), true);

  if (_dim && self.dim() > 0) {
    out_shape = self.sizes().vec();
    if (keep_dims) {
      out_shape[dim] = 1;
    } else {
      out_shape.erase(out_shape.begin() + dim);
    }
  } else if (keep_dims) {
    out_shape = std::vector<int64_t>(self.dim(), 1);
  }
  if (q.dim() > 0) {
    out_shape.insert(out_shape.begin(), q.numel());
  }
  at::SmallVector<int64_t, SIZE> outputSize;
  for(auto size : out_shape) {
    outputSize.push_back(size);
  }
  return outputSize;
}
} // namespace

at::Tensor &quantile_out_npu_nocheck(const at::Tensor &self, const at::Tensor &q, int64_t dim, bool keep_dims, bool ignore_nan, at::Tensor &result) {
  OpCommand cmd;
  cmd.Name("Quantile")
      .Input(self)
      .Input(q)
      .Output(result)
      .Attr("dim", dim)
      .Attr("keep_dims", keep_dims)
      .Attr("ignore_nan", ignore_nan)
      .Run();
  return result;
}

at::Tensor NPUNativeFunctions::quantile(const at::Tensor &self, const at::Tensor &q, c10::optional<int64_t> _dim, bool keep_dims) {
  at::Tensor out = at::empty({0}, self.options());
  int64_t dim = at::maybe_wrap_dim(_dim.value_or(0), self.dim(), true);

  TORCH_CHECK(self.numel() > 0, "quantile() input tensor must be non-empty");
  TORCH_CHECK(q.dim() <= 1, "quantile() q must be a scalar or 1D tensor");
  TORCH_CHECK(self.scalar_type() == at::ScalarType::Double ||
                  self.scalar_type() == at::ScalarType::Float,
              "quantile() input tensor must be either float or double dtype");
  TORCH_CHECK(self.scalar_type() == q.scalar_type(),
              "quantile() q tensor must be same dtype as the input tensor");
  TORCH_CHECK(self.scalar_type() == out.scalar_type(),
              "quantile() out tensor must be same dtype as the input tensor");


  if (self.device().is_cpu()) {
    TORCH_CHECK(q.ge(0).logical_and_(q.le(1)).all().item<bool>(),
                "quantile() q values must be in the range [0, 1]");
  }

  auto out_shape = quantile_npu_output_size(self, q, keep_dims, _dim);
  out = OpPreparation::ApplyTensor(out, out_shape);
  quantile_out_npu_nocheck(self, q, dim, keep_dims, false, out);
  return out;
}

at::Tensor NPUNativeFunctions::quantile(const at::Tensor &self, double q, c10::optional<int64_t> dim, bool keep_dims) {
  TORCH_CHECK(q >= 0 && q <= 1,
              "quantile() q must be in the range [0, 1] but got ", q);
  return NPUNativeFunctions::quantile(self, at::scalar_tensor(q, self.options()), std::move(dim), keep_dims);
}

at::Tensor &NPUNativeFunctions::quantile_out(const at::Tensor &self, const at::Tensor &q, c10::optional<int64_t> _dim, bool keep_dims, at::Tensor &out) {
  int64_t dim = at::maybe_wrap_dim(_dim.value_or(0), self.dim(), true);

  TORCH_CHECK(self.numel() > 0, "quantile() input tensor must be non-empty");
  TORCH_CHECK(q.dim() <= 1, "quantile() q must be a scalar or 1D tensor");
  TORCH_CHECK(self.scalar_type() == at::ScalarType::Double ||
                  self.scalar_type() == at::ScalarType::Float,
              "quantile() input tensor must be either float or double dtype");
  TORCH_CHECK(self.scalar_type() == q.scalar_type(),
              "quantile() q tensor must be same dtype as the input tensor");
  TORCH_CHECK(self.scalar_type() == out.scalar_type(),
              "quantile() out tensor must be same dtype as the input tensor");

  if (self.device().is_cpu()) {
    TORCH_CHECK(q.ge(0).logical_and_(q.le(1)).all().item<bool>(),
                "quantile() q values must be in the range [0, 1]");
  }

  auto out_shape = quantile_npu_output_size(self, q, keep_dims, _dim);
  OpPreparation::CheckOut(
      {self},
      out,
      self,
      out_shape);
  quantile_out_npu_nocheck(self, q, dim, keep_dims, false, out);
  return out;
}

at::Tensor &NPUNativeFunctions::quantile_out(const at::Tensor &self, double q, c10::optional<int64_t> dim, bool keep_dims, at::Tensor &out) {
  TORCH_CHECK(q >= 0 && q <= 1,
              "quantile() q must be in the range [0, 1] but got ", q);
  return quantile_out(self, at::scalar_tensor(q, self.options()),
                      std::move(dim), keep_dims, out);
}
} // namespace native
} // namespace at_npu
