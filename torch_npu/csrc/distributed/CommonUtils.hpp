#pragma once

#include <map>
#include <ATen/ATen.h>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>

#include "hccl/hccl.h"
#include "hccl/hccl_types.h"

namespace c10d_npu {

void check_npu_tensors_different_devices(const std::vector<at::Tensor>& tensors);

HcclDataType getHcclDataType(at::ScalarType type);

HcclReduceOp getHcclReduceOp(const c10d::ReduceOp reduceOp, at::Tensor& input);

uint64_t getNumelForHCCL(const at::Tensor& self);

std::vector<at::Device> getDeviceList(const std::vector<at::Tensor>& tensors);

std::string getKeyFromDevices(const std::vector<at::Device>& devices);

// AllGather & Broadcast support all data type, no need do more check.
void checkSupportedDataType(HcclDataType type, std::string functionName);

std::string getHcclDataTypeSerialString(HcclDataType type);

bool check_same_size(const std::vector<at::Tensor>& input_tensors);

std::vector<at::Tensor> cast_to_origin_format(const std::vector<at::Tensor>& inputTensors);

std::vector<at::Tensor> flatten_for_scatter_gather(
    std::vector<std::vector<at::Tensor>>& tensor_lists,
    std::vector<at::Tensor>& other,
    size_t world_size);
}
