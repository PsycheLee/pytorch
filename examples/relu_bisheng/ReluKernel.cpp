// Copyright (c) 2020 Huawei Technologies Co., Ltd
// Copyright (c) 2019, Facebook CORPORATION.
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

#include <torch/extension.h>
#include <torch/script.h>
#include <acl/acl.h>
#include <sycl/sycl.hpp>

#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

namespace at_npu {
namespace native {

using namespace at;
using namespace sycl;
using namespace sycl::access;
template <typename T>
using LocalAccessor = accessor<T, 1, mode::read_write, target::local>;

const size_t UB_BUF_SIZE = 256 * 1024;

template <typename T, int group_count, typename kernel_name>
void relu_forward_kernel(
    queue& sycl_queue,
    const T* in,
    T* out,
    size_t length) {
  const size_t num_accessor = 2;
  const size_t ub_load = UB_BUF_SIZE / (sizeof(T) * num_accessor);
  const size_t times = length / ub_load;
  size_t inner_length;
  for (size_t n = 0; n <= times; ++n) {
    if (length >= ub_load) {
      inner_length = ub_load;
      length -= ub_load;
    } else {
      inner_length = length;
    }
    sycl_queue.submit([&](handler& cgh) {
      LocalAccessor<T> local_in(inner_length, cgh);
      LocalAccessor<T> local_out(inner_length, cgh);
      cgh.parallel_for_work_group<kernel_name>(
          sycl::range<1>{group_count}, [=](group<1> grp) {
            const auto gid = grp.get_id(0);
            const auto idx_base = gid * inner_length;
            [[loop::parallel]] for (size_t i = 0; i < inner_length; ++i) {
              local_in[i] = in[i + idx_base + n * ub_load];
              local_out[i] = local_in[i] < 0 ? (T)0 : local_in[i];
              out[i + idx_base + n * ub_load] = local_out[i];
            }
          });
    });
    sycl_queue.wait();
  }
}

template <class T, class kernel_name>
void relu_forward_launch(const at::Tensor& self, at::Tensor& result) {
  const T* self_ptr = static_cast<T*>(self.storage().data_ptr().get());
  T* result_ptr = static_cast<T*>(result.storage().data_ptr().get());

  aclrtContext acl_context;
  aclrtGetCurrentContext(&acl_context);
  sycl::context sycl_context =
      sycl::make_context<sycl::backend::cce>(acl_context);
  int device_id = 0;
  aclrtGetDevice(&device_id);
  auto npu_stream = c10_npu::getCurrentNPUStream(device_id);
  auto acl_stream = npu_stream.stream();
  queue sycl_queue = sycl::make_queue<sycl::backend::cce>(acl_stream, sycl_context);

  const T* input1 = self_ptr;
  constexpr size_t group_count = 1;
  size_t len = result.numel() / group_count;
  relu_forward_kernel<T, group_count, kernel_name>(sycl_queue, input1, result_ptr, len);
}

at::Tensor& relu_forward(const at::Tensor& self, at::Tensor& result) {
  auto npu_format = torch_npu::NPUBridge::GetNpuStorageImpl(self)->npu_desc_.npu_format_;
  at::Tensor fortmat_self = npu_format == ACL_FORMAT_ND ?
      self : NPUNativeFunctions::npu_format_cast(self, ACL_FORMAT_ND);
  at::Tensor fortmat_result = npu_format == ACL_FORMAT_ND ?
      result : NPUNativeFunctions::npu_format_cast(result, ACL_FORMAT_ND);

  at::Tensor self_dtype = fortmat_self.scalar_type() == at::kDouble ?
    NPUNativeFunctions::npu_dtype_cast(fortmat_self, at::kFloat) : fortmat_self;
  at::Tensor result_dtype = result.scalar_type() == at::kDouble ?
    NPUNativeFunctions::npu_dtype_cast(fortmat_result, at::kFloat) : fortmat_result;

  if (!NPUNativeFunctions::check_match(self_dtype)) {
    at::Tensor contiguous_self =
        NPUNativeFunctions::format_contiguous(self_dtype);
    self_dtype.copy_(contiguous_self);
  }

  if (self_dtype.scalar_type() == at::kHalf) {
    relu_forward_launch<half, class relu_forward_launch_half>(self_dtype, result_dtype);
  } else if (self_dtype.scalar_type() == at::kFloat) {
    relu_forward_launch<float, class relu_forward_launch_float>(self_dtype, result_dtype);
  } else if (self_dtype.scalar_type() == at::kInt) {
    relu_forward_launch<int, class relu_forward_launch_int>(self_dtype, result_dtype);
  } else {
    AT_ERROR("relu not implemented for '", toString(self_dtype.scalar_type()), "'");
  }

  result_dtype = result.scalar_type() == at::kDouble ?
      NPUNativeFunctions::npu_dtype_cast(result_dtype, at::kDouble) : result_dtype;
  result_dtype = npu_format == ACL_FORMAT_ND ?
      result_dtype : NPUNativeFunctions::npu_format_cast(result_dtype, ACL_FORMAT_ND);
  if (result.scalar_type() == at::kDouble || npu_format != ACL_FORMAT_ND) {
    result.copy_(result_dtype);
  } else {
    result = result_dtype;
  }

  return result;
}

at::Tensor NPUNativeFunctions::relu(const at::Tensor& self) {
  static auto warn_once = [](){
      std::cout << "Warning: kernel [relu] is written by BiShengCPP." << std::endl;
      return true;
  }();
  // calculate the output size
  auto output_size = input_same_output_size(self);
  // construct the output tensor of the NPU
  at::Tensor result = OpPreparation::ApplyTensor(self);
  // calculate the output result of the NPU
  relu_forward(self, result);

  return result;
}

at::Tensor& NPUNativeFunctions::relu_(at::Tensor& self) {
  static auto warn_once = [](){
      std::cout << "Warning: kernel [relu_] is written by BiShengCPP." << std::endl;
      return true;
  }();

  if (!NpuUtils::check_match(&self)) {
    at::Tensor self_contiguous = NpuUtils::format_contiguous(self);
    at::Tensor result = relu_forward(self_contiguous, self_contiguous);
    NpuUtils::format_fresh_view(self, result);
  } else {
    relu_forward(self, self);
  }

  return self;
}



} // namespace native
} // namespace at_npu
