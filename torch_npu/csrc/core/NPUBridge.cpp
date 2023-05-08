#include <torch_npu/csrc/core/NPUBridge.h>


namespace torch_npu {

torch_npu::NPUStorageImpl* NPUBridge::GetNpuStorageImpl(c10::StorageImpl* storageImpl) {
  return static_cast<torch_npu::NPUStorageImpl*>(storageImpl);
}

torch_npu::NPUStorageImpl* NPUBridge::GetNpuStorageImpl(c10::Storage&& storage) {
  return static_cast<torch_npu::NPUStorageImpl*>(storage.unsafeGetStorageImpl());
}

torch_npu::NPUStorageImpl* NPUBridge::GetNpuStorageImpl(const at::Tensor &tensor) {
  return static_cast<torch_npu::NPUStorageImpl*>(tensor.storage().unsafeGetStorageImpl());
}

}