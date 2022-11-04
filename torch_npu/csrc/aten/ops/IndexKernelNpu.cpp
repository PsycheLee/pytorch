// Copyright (c) 2020, Huawei Technologies.All rights reserved.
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
#include "torch_npu/csrc/framework/utils/AdvancedIndex.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

void print_tensor_list(at::TensorList indices) {
  std::cout<<"cur indices length: "<<indices.size()<<std::endl;
  for (int64_t i = 0; i < indices.size(); i++) {
    if (indices[i].defined()) {
      std::cout<<"indices[i] dtype: "<<indices[i].dtype()<<std::endl;
      std::cout<<"indices[i] shape: "<<indices[i].sizes()<<std::endl;
      std::cout<<"indices[i] strides: "<<indices[i].strides()<<std::endl;
      bool is_index_contgs = NpuUtils::check_match(&indices[i]);
      std::cout<<"indices[i] is_index_contgs: "<<is_index_contgs<<std::endl;
    } else {
      std::cout<<"index "<<i<<"there is a undefinded index."<<std::endl;
    }
  }
}

namespace at_npu {
namespace native {

at::Tensor& index_out_nocheck_npu(
    const at::Tensor& self,
    const at::IntArrayRef masks,
    const at::TensorList& indices,
    at::Tensor& result) {

  std::cout <<"------index_out_nocheck_npu self----------" <<std::endl;
  auto res_desc1 = torch_npu::NPUBridge::GetNpuStorageImpl(self.storage().unsafeGetStorageImpl())->get_npu_desc();
  std::cout <<"-self.sizes(): " <<self.sizes()<<std::endl;
  std::cout <<"-self.strides(): " <<self.strides()<<std::endl;
  std::cout <<"-self.strorage_offset(): " <<self.storage_offset()<<std::endl;
  std::cout <<"-self.format: " <<res_desc1.npu_format_<<std::endl;
  std::cout <<"-self.base_sizes_: " <<res_desc1.base_sizes_<<std::endl;
  std::cout <<"-self.base_strides_: " <<res_desc1.base_strides_<<std::endl;
  std::cout <<"-self.storage_sizes_: " <<res_desc1.storage_sizes_<<std::endl;

  std::cout<<"indices info: "<<std::endl;
  print_tensor_list(indices);

  OpCommand cmd;
  cmd.Name("Index")
      .Input(self)
      .Input(masks, at::kLong, CompileType::MEMORY_HOST_COMPILE_INDEPENDENT)
      .Input(result.sizes(), at::kLong, CompileType::MEMORY_HOST_COMPILE_INDEPENDENT);
  for (int i = 0; i < indices.size(); i++) {
    std::string name = "indices" + std::to_string(i);
    cmd.Input(indices[i], name);
  }
  cmd.Output(result)
      .Run();
  return result;
}

at::Tensor NPUNativeFunctions::index(const at::Tensor& self, const torch::List<c10::optional<at::Tensor>>& orig) {
  
  std::cout <<"------NPUNativeFunctions::index self----------" <<std::endl;
  auto res_desc = torch_npu::NPUBridge::GetNpuStorageImpl(self.storage().unsafeGetStorageImpl())->get_npu_desc();
  std::cout <<"-self.sizes(): " <<self.sizes()<<std::endl;
  std::cout <<"-self.strides(): " <<self.strides()<<std::endl;
  std::cout <<"-self.strorage_offset(): " <<self.storage_offset()<<std::endl;
  std::cout <<"-self.format: " <<res_desc.npu_format_<<std::endl;
  std::cout <<"-self.base_sizes_: " <<res_desc.base_sizes_<<std::endl;
  std::cout <<"-self.base_strides_: " <<res_desc.base_strides_<<std::endl;
  std::cout <<"-self.storage_sizes_: " <<res_desc.storage_sizes_<<std::endl;

  std::cout<<"orig info: "<<std::endl;
  print_tensor_list(orig);

  at::native::checkIndexTensorTypes(orig);
  // masks corresponds to indices. 0 indicates undefined tensor.
  at::SmallVector<int64_t, N> masks;
  std::vector<at::Tensor> allDefinedIndices;
  std::vector<at::Tensor> allValuedIndices;
  for (c10::optional<at::Tensor> index_opt : orig) {
    if (index_opt.has_value()) {
      at::Tensor index = std::move(*index_opt);
      allValuedIndices.emplace_back(index);
      if (index.defined()) {
        allDefinedIndices.emplace_back(index);
        masks.emplace_back(1);
      } else {
        masks.emplace_back(0);
      }
    } else {
      masks.emplace_back(0);
    }
  }
  at::Tensor formatCastOfSelf = NPUNativeFunctions::npu_format_cast(self, ACL_FORMAT_ND);
  auto outputSize = index_npu_output_size(formatCastOfSelf, allValuedIndices);
  at::Tensor result = OpPreparation::ApplyTensorWithFormat(formatCastOfSelf,  outputSize, ACL_FORMAT_ND);

  // calculate the output result of the NPU
  index_out_nocheck_npu(formatCastOfSelf, masks, allDefinedIndices, result);

  return result;
}

} // namespace native
} // namespace at_npu
