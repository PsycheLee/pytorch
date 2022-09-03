// Copyright (c) 2020 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at_npu
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef __PULGIN_NATIVE_NPU_UTILS_OP_PREPARATION__
#define __PULGIN_NATIVE_NPU_UTILS_OP_PREPARATION__

#include <ATen/native/IndexingUtils.h>
#include <ATen/ExpandUtils.h>

#include "torch_npu/csrc/framework/utils/NPUDefinition.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace at_npu
{
    namespace native
    {

        class OpPreparation
        {
        public:
            static UnifiedResult binary_op_check(
                at::Tensor &out,
                const at::Tensor &a,
                const at::Tensor &b,
                bool check_mem_overlap);
            static UnifiedResult binary_op_check(
                at::Tensor &out,
                const at::Tensor &a,
                const c10::Scalar b,
                bool check_mem_overlap);
            static UnifiedResult comparison_op_check(
                at::Tensor &out,
                const at::Tensor &a,
                const at::Tensor &b,
                bool check_mem_overlap);
            static UnifiedResult unary_op_check(
                at::Tensor &out,
                const at::Tensor &a,
                bool check_mem_overlap);
            static void nullary_op(at::Tensor &out);
            static UnifiedResult reduce_op_check(
                at::Tensor &out, const at::Tensor &a);
            static UnifiedResult reduce_op_check(
                at::Tensor &out1, at::Tensor &out2, const at::Tensor &a);

            static void CheckOut(
                const std::initializer_list<at::Tensor> &inputs,
                at::Tensor &output, at::Tensor dst);
            static void CheckOut(
                const std::initializer_list<at::Tensor> &inputs,
                at::Tensor &output, at::Tensor dst,
                c10::IntArrayRef shape);
            static void CheckOut(
                const std::initializer_list<at::Tensor> &input,
                at::Tensor &output, int64_t format,
                at::ScalarType dtype, c10::IntArrayRef shape);

            static at::Tensor CastBackToOriFormat(const at::Tensor &tensor);
            static at::Tensor &CastBackToOriFormat(at::Tensor &tensor);
            // used to apply output tensor
            static at::Tensor ApplyTensor(const at::Tensor &src);
            static at::Tensor ApplyTensor(const at::Tensor &src, c10::IntArrayRef sizes);
            static at::Tensor ApplyTensor(const at::Tensor &src, const c10::TensorOptions &options);
            static at::Tensor ApplyTensor(c10::IntArrayRef sizes, const c10::TensorOptions &options, const at::Tensor &src);
            static at::Tensor ApplyTensorWithFormat(const at::Tensor &src, int64_t format);
            static at::Tensor ApplyTensorWithFormat(const at::Tensor &src, c10::IntArrayRef sizes, int64_t format);
            static at::Tensor ApplyTensorWithFormat(c10::IntArrayRef sizes, const c10::TensorOptions &options, int64_t format);
            static at::Tensor ApplyTensorWithSizes(c10::IntArrayRef sizes, const c10::TensorOptions &options);
            // check memory
            static void CheckMemory(const std::initializer_list<at::Tensor> &inputs, const std::initializer_list<at::Tensor> &outputs);
        }; // namespace OpPreparation

        namespace advanced_index {

            static bool all_strides_match(at::TensorList tensors) {
                TORCH_CHECK(tensors.size() >= 1);
                auto strides = tensors[0].strides();
                for (auto& tensor : tensors.slice(1)) {
                    if (!strides.equals(tensor.strides())) {
                    return false;
                    }
                }
                return true;
            }

            static at::Tensor reshape_indexer(const at::Tensor& index, int64_t dims_before, int64_t dims_after) {
                auto orig_shape = index.sizes();
                auto shape = at::DimVector();
                shape.append(dims_before, 1);
                shape.append(orig_shape.begin(), orig_shape.end());
                shape.append(dims_after, 1);
                return index.reshape(shape);
            }

            static at::Tensor restride_src(const at::Tensor& src, int64_t dims_before, int64_t dims_indexed,
                                        at::IntArrayRef replacement_shape) {
                auto shape = at::DimVector(src.sizes());
                auto strides = at::DimVector(src.strides());
                int64_t end = dims_before + dims_indexed;
                shape.erase(shape.begin() + dims_before, shape.begin() + end);
                strides.erase(strides.begin() + dims_before, strides.begin() + end);
                shape.insert(shape.begin() + dims_before, replacement_shape.begin(), replacement_shape.end());
                strides.insert(strides.begin() + dims_before, replacement_shape.size(), 0);
                return src.as_strided(shape, strides);
            }

            struct AdvancedIndex {
                AdvancedIndex(const at::Tensor& src, at::TensorList indices);

                at::Tensor src;
                std::vector<at::Tensor> indices;
                at::DimVector indexed_sizes;
                at::DimVector indexed_strides;
                int64_t dims_before;
                int64_t dims_after;
            };

            static std::string shapes_as_str(at::TensorList tensors) {
                std::ostringstream os;
                bool first = true;
                for (auto& tensor : tensors) {
                    if (tensor.defined()) {
                    if (!first) {
                        os << ", ";
                    }
                    os << tensor.sizes();
                    first = false;
                    }
                }
                return os.str();
            }

            static AdvancedIndex make_info(at::Tensor self, const torch::List<c10::optional<at::Tensor>>& orig) {
                at::native::checkIndexTensorTypes(orig);
                // first expand BoolTensor (masks) or ByteTensor (masks) into 1 or more LongTensors
                auto indices = at::native::expandTensors(self, orig);
                // next broadcast all index tensors together
                try {
                    indices = at::expand_outplace(indices);
                } catch (std::exception& e) {
                    TORCH_CHECK_INDEX(false, "shape mismatch: indexing tensors could not be broadcast together"
                                " with shapes ", shapes_as_str(indices));
                }
                // add missing null Tensors so that it matches self.dim()
                while (indices.size() < (size_t)self.dim()) {
                    indices.emplace_back();
                }
                // if the non-null indices are not all adjacent, transpose self and indices
                // together so that they're adjacent at the front
                if (!at::native::hasContiguousSubspace(indices)) {
                    std::tie(self, indices) = at::native::transposeToFront(self, indices);
                }
                // Ensure indices are on the same device as self
                for (size_t i = 0; i < indices.size(); i++) {
                    if (indices[i].defined() && indices[i].device() != self.device()) {
                    indices[i] = indices[i].to(self.device());
                    }
                }
                return AdvancedIndex(self, indices);
            }
        }
    } // namespace native
} // namespace at_npu

#endif