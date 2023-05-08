
#pragma once
#include<c10/core/StorageImpl.h>
#include"torch_npu/csrc/core/NPUTensorImpl.h"
#include"torch_npu/csrc/core/TensorImplMeta.h"

namespace torch_npu {

class NPUBridge {

public:
  // at::tensor to NPUStorageImpl
  static torch_npu::NPUStorageImpl* GetNpuStorageImpl(const at::Tensor &tensor);

  // c10::StorageImpl to NPUStorageImpl
  static torch_npu::NPUStorageImpl* GetNpuStorageImpl(c10::StorageImpl* storageImpl);

  // c10::Storage to NPUStorageImpl
  static torch_npu::NPUStorageImpl* GetNpuStorageImpl(c10::Storage&& storage);

};
}