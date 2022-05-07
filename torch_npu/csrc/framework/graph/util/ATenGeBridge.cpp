// Copyright (c) 2020 Huawei Technologies Co., Ltd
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

#include "ATenGeBridge.h"

#include <torch/csrc/autograd/variable.h>
#include <third_party/acl/inc/graph/operator_factory.h>
#include <third_party/acl/inc/op_proto/array_ops.h>

#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {
namespace {
std::map<at::ScalarType, ge::DataType> kScalarTypeToGeDType{
    {at::ScalarType::Byte, ge::DataType::DT_UINT8},
    {at::ScalarType::Char, ge::DataType::DT_INT8},
    {at::ScalarType::Bool, ge::DataType::DT_BOOL},
    {at::ScalarType::Double, ge::DataType::DT_DOUBLE},
    {at::ScalarType::Float, ge::DataType::DT_FLOAT},
    {at::ScalarType::Half, ge::DataType::DT_FLOAT16},
    {at::ScalarType::Short, ge::DataType::DT_INT16},
    {at::ScalarType::Int, ge::DataType::DT_INT32},
    {at::ScalarType::Long, ge::DataType::DT_INT64},
};

std::map<ge::DataType, at::ScalarType> kGeTypeToScalarType{
    {ge::DataType::DT_UINT8, at::ScalarType::Byte},
    {ge::DataType::DT_INT8, at::ScalarType::Char},
    {ge::DataType::DT_BOOL, at::ScalarType::Bool},
    {ge::DataType::DT_DOUBLE, at::ScalarType::Double},
    {ge::DataType::DT_FLOAT, at::ScalarType::Float},
    {ge::DataType::DT_FLOAT16, at::ScalarType::Half},
    {ge::DataType::DT_INT16, at::ScalarType::Short},
    {ge::DataType::DT_INT32, at::ScalarType::Int},
    {ge::DataType::DT_INT64, at::ScalarType::Long},
};

std::map<std::string, ge::DataType> kRealDtypeToGeType {
    {"uint16", ge::DataType::DT_UINT16},
};

at::Tensor ConstructCpuTenosr(const c10::Scalar& scalar_input, c10::ScalarType type) {
  return scalar_to_tensor(scalar_input).to(type);
}

at::Tensor ConstructCpuTenosr(
    const std::vector<int64_t>& list_input,
    c10::ScalarType dtype) {
  auto cpu_tensor = at::from_blob(
      const_cast<void*>(reinterpret_cast<const void*>(list_input.data())),
      {list_input.size()},
      c10::TensorOptions(at::kCPU).dtype(at::kLong));
  if (dtype != at::kLong) {
    return cpu_tensor.to(dtype);
  }
  return cpu_tensor;
}
} // namespace


std::vector<ge::Tensor> ATenGeBridge::MakeGeTensorFromATenTensor(const std::vector<at::Tensor> &aten_tensors) {
  vector<ge::Tensor> ge_tensors;
  if (aten_tensors.empty()) {
    TORCH_WARN("No ATen tensor need to be converted as Ge tensor");
    return ge_tensors;
  }
  bool is_npu = aten_tensors.front().is_npu();
  ge_tensors.reserve(aten_tensors.size());
  for (auto &at_tensor : aten_tensors) {
    TORCH_CHECK(at_tensor.is_npu() == is_npu, "All ATen tensors must have same backend.");
    TORCH_CHECK(at_tensor.is_cpu() != is_npu, "Only support cpu or npu ATen tensors.");
    TORCH_CHECK(at_tensor.is_contiguous(), "Only support contiguous ATen tensors.");
    ge::TensorDesc desc;
    size_t bytes = 0U;
    if (!is_npu) {
      desc.SetDataType(ATenGeBridge::GetGeDType(at_tensor.dtype()));
      desc.SetShape(ATenGeBridge::GetGeShape(at_tensor.sizes()));
      desc.SetPlacement(ge::kPlacementHost);
      bytes = at_tensor.nbytes();
    } else {
      auto storage_desc = at_tensor.storage().unsafeGetStorageImpl()->npu_desc_;
      desc.SetDataType(ATenGeBridge::GetGeDType(storage_desc.data_type_));
      desc.SetPlacement(ge::kPlacementDevice);
      desc.SetOriginShape(ATenGeBridge::GetGeShape(storage_desc.base_sizes_));
      desc.SetOriginFormat(ge::Format(storage_desc.origin_format_));
      desc.SetShape(ATenGeBridge::GetGeShape(storage_desc.storage_sizes_));
      desc.SetFormat(ge::Format(storage_desc.npu_format_));
      bytes = at_tensor.storage().unsafeGetStorageImpl()->nbytes();
    }


    desc.SetDataType(ATenGeBridge::GetGeDType(at_tensor.dtype()));
    desc.SetShape(ATenGeBridge::GetGeShape(at_tensor.sizes()));
    desc.SetPlacement(is_npu ? ge::kPlacementDevice : ge::kPlacementHost);
    desc.SetFormat(ge::Format::FORMAT_ND);
    ge::Tensor ge_tensor(desc);
    ge_tensor.SetData(reinterpret_cast<uint8_t *>(at_tensor.storage().data()), bytes, [](uint8_t *addr) {
      return;
    });
    ge_tensors.push_back(ge_tensor);
  }
  return ge_tensors;
}

std::vector<at::Tensor> ATenGeBridge::MakeATenTensorFromGeTensor(std::vector<ge::Tensor> &ge_tensors) {
  vector<at::Tensor> at_tensors;
  at_tensors.reserve(ge_tensors.size());
  for (auto &ge_tensor: ge_tensors) {
    auto ge_tensor_data_ptr = ge_tensor.ResetData().release();
    auto at_cpu_tensor = at::from_blob(
        const_cast<void *>(reinterpret_cast<const void *>(ge_tensor_data_ptr)),
        ge_tensor.GetTensorDesc().GetShape().GetDims(),
        c10::TensorOptions(at::kCPU).dtype(GetScalarType(ge_tensor.GetTensorDesc().GetDataType())));
    at_tensors.push_back(torch::autograd::make_variable(at_cpu_tensor, /*requires_grad=*/false));
  }
  return at_tensors;
}

std::vector<at::Tensor> ATenGeBridge::MakeATenTensorFromGeTensorDesc(
    const std::vector<ge::TensorDesc> &ge_tensor_desc,
    const std::map<int64_t, int64_t> &input_output_relations,
    const std::vector<at::Tensor> &aten_inputs) {
  std::vector<at::Tensor> at_tensors;
  at_tensors.reserve(ge_tensor_desc.size());
  for (int64_t out_index = 0; out_index < ge_tensor_desc.size(); ++out_index) {
    auto iter = input_output_relations.find(out_index);
    if (iter != input_output_relations.end()) {
      TORCH_CHECK(iter->second < aten_inputs.size() && iter->second >= 0,
                  "Input size: ", aten_inputs.size(), ", but given index is: ", iter->second);
      at_tensors.push_back(aten_inputs[iter->second]);
    } else {
      const auto& desc = ge_tensor_desc[out_index];
      auto at_tensor = NPUNativeFunctions::empty_with_format(desc.GetShape().GetDims(),
                                                             GetScalarType(desc.GetDataType()),
                                                             c10::nullopt,
                                                             at::DeviceType::NPU,
                                                             c10::nullopt,
                                                             desc.GetFormat());
      at_tensors.push_back(at_tensor);
    }
  }
  return at_tensors;
}

template <>
void ATenGeBridge::SetGeOpAttr<std::pair<std::string, std::string>>
    (const c10::any& attr_val, ge::OperatorPtr ge_op) {
  auto attr = TryToGetAnyValue<std::pair<std::string, std::string>>(attr_val);
  ge_op->SetAttr(attr.first.c_str(), ge::AscendString(attr.second.c_str()));
}

ge::DataType ATenGeBridge::GetGeDType(c10::ScalarType type) {
  auto iter = kScalarTypeToGeDType.find(type);
  if (iter == kScalarTypeToGeDType.end()) {
    AT_ERROR("Unsupported convert this ATen DType: %s to Ge DType", type);
  }
  return iter->second;
}

ge::DataType ATenGeBridge::GetGeDType(caffe2::TypeMeta type_meta) {
  auto aten_dtype = c10::typeMetaToScalarType(type_meta);
  return GetGeDType(aten_dtype);
}

ge::DataType ATenGeBridge::GetGeDType(const std::string& real_dtype) {
  auto iter = kRealDtypeToGeType.find(real_dtype);
  if (iter == kRealDtypeToGeType.end()) {
    AT_ERROR("Unsupported convert this ATen DType: %s to Ge DType", real_dtype);
  }
  return iter->second;
}

ge::Shape ATenGeBridge::GetGeShape(c10::ArrayRef<int64_t> vec) {
  return ge::Shape(std::vector<int64_t>(vec.begin(), vec.end()));
}


at::ScalarType ATenGeBridge::GetScalarType(const ge::DataType &ge_dtype) {
  auto iter = kGeTypeToScalarType.find(ge_dtype);
  if (iter == kGeTypeToScalarType.end()) {
    AT_ERROR("Unsupported convert this Ge DType: %s to ATen DType", ge_dtype);
  }
  return iter->second;
}

ge::TensorDesc ATenGeBridge::InferGeTenosrDesc(
    const c10::NPUStorageDesc& storage_desc,
    const c10::optional<std::string>& real_dtype,
    bool is_op_desc) {
  ge::TensorDesc desc;

  if (real_dtype.has_value()) {
    desc.SetDataType(ATenGeBridge::GetGeDType(real_dtype.value()));
  } else {
    desc.SetDataType(ATenGeBridge::GetGeDType(storage_desc.data_type_));
  }

  desc.SetPlacement(ge::kPlacementDevice);
  desc.SetOriginShape(
      ATenGeBridge::GetGeShape(storage_desc.base_sizes_));
  desc.SetOriginFormat(ge::Format(storage_desc.origin_format_));

  /*
   * NB
   * AOE does not support inner format
   * So we set Operator description as origin format and shape
   * Then we can dump ge graph to begin offline auto tune
   *
   *   data1          data2                                                            data1          data2
   * (nchw/nchw)   (nchw/nchw)                                                       (nchw/5hd)   (nchw/fz)
   *      \         /                                                                       \         /
   *       \       /           Param:input_tensors{tensor1(nchw/5hd), tensor2(nchw/fz)}      \       /
   *        \     /        -----------------RunGraphWithStreamAsync----------------->         \     /
   *         conv2d                                                                           conv2d
   *            |                                                                                |
   *            |                                                                                |
   *        netoutput                                                                        netoutput
   *
   * In graph, we set data node as data1:nchw(origin format) / nchw (format)
   * and data2: nchw(origin format) / nchw (format)
   * when we run graph, we give input tensors as tensor1:nchw(origin format) / 5hd(format)
   * and tensor2:nchw(origin format) / fz(format)
   * In interface RunGraphWithStreamAsync, ge will refresh data description with input tensor description
   * to support inner format
   * In aoe scene, we dump raw graph without inner format
   */
  if (is_op_desc) {
    desc.SetShape(ATenGeBridge::GetGeShape(storage_desc.base_sizes_));
    desc.SetFormat(ge::Format(storage_desc.origin_format_));
  } else {
    desc.SetShape(ATenGeBridge::GetGeShape(storage_desc.storage_sizes_));
    desc.SetFormat(ge::Format(storage_desc.npu_format_));
  }

  return desc;
}

template <typename ConstType>
void ATenGeBridge::SetGeOpConstInput(
    const c10::any& const_input,
    ge::OperatorPtr ge_op) {
  auto const_input_tuple =
      ATenGeBridge::TryToGetAnyValue<ConstType>(const_input);
  at::Tensor cpu_tensor = ConstructCpuTenosr(
      std::get<1>(const_input_tuple), std::get<2>(const_input_tuple));
  auto ge_data_type = GetGeDType(std::get<2>(const_input_tuple));
  ge::TensorDesc ge_tensor_desc{
      ge::Shape(cpu_tensor.sizes().vec()), ge::Format::FORMAT_ND, ge_data_type};
  ge::Tensor ge_tenosr{
      ge_tensor_desc,
      reinterpret_cast<uint8_t*>(cpu_tensor.data_ptr()),
      cpu_tensor.nbytes()};

  auto const_op = std::make_shared<ge::op::Const>();
  const_op->set_attr_value(ge_tenosr);
  ge_op->SetInput(std::get<0>(const_input_tuple), *const_op, 0);
}

void ATenGeBridge::SetSensitiveFormat(
    const c10::any& sensitive_format,
    ge::OperatorPtr ge_op,
    NodeExtInfoType ext_type) {
  auto sensitive_format_pair =
      TryToGetAnyValue<std::pair<std::string, aclFormat>>(sensitive_format);
  if (ext_type == NodeExtInfoType::SENSITIVE_FORMAT_OF_INPUT) {
    auto tmp_desc =
        ge_op->GetInputDescByName(sensitive_format_pair.first.c_str());
    tmp_desc.SetFormat(ge::Format(sensitive_format_pair.second));
    tmp_desc.SetOriginFormat(ge::Format(sensitive_format_pair.second));
    ge_op->UpdateInputDesc(sensitive_format_pair.first.c_str(), tmp_desc);
  } else {
    auto tmp_desc =
        ge_op->GetOutputDescByName(sensitive_format_pair.first.c_str());
    tmp_desc.SetFormat(ge::Format(sensitive_format_pair.second));
    tmp_desc.SetOriginFormat(ge::Format(sensitive_format_pair.second));
    ge_op->UpdateOutputDesc(sensitive_format_pair.first.c_str(), tmp_desc);
  }
}

void ATenGeBridge::AddNodeExtInfoIntoGeOp(
    c10::ArrayRef<std::pair<NodeExtInfoType, c10::any>> ext_info,
    ge::OperatorPtr ge_op) {
  for (const auto& info : ext_info) {
    switch (info.first) {
      case NodeExtInfoType::ATTR_TYPE_BOOL:
        SetGeOpAttr<std::pair<std::string, bool>>(info.second, ge_op);
        break;
      case NodeExtInfoType::ATTR_TYPE_LONG:
        SetGeOpAttr<std::pair<std::string, int64_t>>(info.second, ge_op);
        break;
      case NodeExtInfoType::ATTR_TYPE_FLOAT:
        SetGeOpAttr<std::pair<std::string, float>>(info.second, ge_op);
        break;
      case NodeExtInfoType::ATTR_TYPE_STRING:
        SetGeOpAttr<std::pair<std::string, std::string>>(info.second, ge_op);
        break;
      case NodeExtInfoType::ATTR_TYPE_LIST_LONG:
        SetGeOpAttr<std::pair<std::string, vector<int64_t>>>(info.second, ge_op);
        break;
      case NodeExtInfoType::ATTR_TYPE_LIST_FLOAT:
        SetGeOpAttr<std::pair<std::string, vector<float>>>(info.second, ge_op);
        break;
      case NodeExtInfoType::INPUT_TYPE_SCALAR:
        SetGeOpConstInput<std::tuple<uint32_t, c10::Scalar, c10::ScalarType>>(
            info.second, ge_op);
        break;
      case NodeExtInfoType::INPUT_TYPE_LIST_LONG:
        SetGeOpConstInput<std::tuple<uint32_t, vector<int64_t>, c10::ScalarType>>(
            info.second, ge_op);
        break;
      case NodeExtInfoType::SENSITIVE_FORMAT_OF_INPUT:
        SetSensitiveFormat(
            info.second, ge_op, NodeExtInfoType::SENSITIVE_FORMAT_OF_INPUT);
        break;
      case NodeExtInfoType::SENSITIVE_FORMAT_OF_OUTPUT:
        SetSensitiveFormat(
            info.second, ge_op, NodeExtInfoType::SENSITIVE_FORMAT_OF_OUTPUT);
        break;
      default:
        AT_ERROR(
            "Has no method to process node ext info type: %d",
            static_cast<std::underlying_type<NodeExtInfoType>::type>(
                info.first));
    }
  }
}

void ATenGeBridge::PorcessDynamicInputReg(
    NodePtr node,
    ge::OperatorPtr& ge_op,
    std::string op_name) {
  auto& ext_info = node->GetExtInfo();
  auto it = std::find_if(
      ext_info.begin(),
      ext_info.end(),
      [](const std::pair<NodeExtInfoType, c10::any>& item) {
        return item.first == NodeExtInfoType::DYNAMIC_INPUT_FUNC;
      });
  if (it != ext_info.end()) {
    auto func_and_para =
        TryToGetAnyValue<std::pair<DynamicInputRegFunc, DyNumAndIndex>>(
            it->second);
    ge_op = func_and_para.first(func_and_para.second, op_name);

    // no need to process it anymore
    ext_info.erase(it);
  }
  return;
}

void ATenGeBridge::CheckAndBuildGeOpForNode(NodePtr node) {
  if (node->GetGeOp() != nullptr) {
    return;
  }
  static uint64_t op_index = 0;
  const std::string op_type = node->GetOpType();
  TORCH_CHECK(
      ge::OperatorFactory::IsExistOp(op_type.c_str()),
      "Cur op type: %s is not exit",
      op_type);
  std::string op_name = op_type + std::to_string(op_index++);
  ge::OperatorPtr ge_op = nullptr;
  PorcessDynamicInputReg(node, ge_op, op_name);
  if (ge_op == nullptr) {
    ge_op = std::make_shared<ge::Operator>(
        ge::OperatorFactory::CreateOperator(op_name.c_str(), op_type.c_str()));
  }
  AddNodeExtInfoIntoGeOp(node->GetExtInfo(), ge_op);
  node->SetGeOp(ge_op);
  return;
}

} // namespace native
} // namespace at_npu