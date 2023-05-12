#pragma once

#include <ATen/Tensor.h>
#include <c10/core/StorageImpl.h>
#include <c10/core/TensorImpl.h>
#include <c10/core/Allocator.h>
#include <c10/core/ScalarType.h>
#include <c10/util/typeid.h>
#include <torch_npu/csrc/framework/graph/util/NPUGraph.h>
#include <c10/util/order_preserving_flat_hash_map.h>
#include "third_party/acl/inc/acl/acl_rt.h"
#include "third_party/acl/inc/acl/acl_base.h"

namespace torch_npu {

struct NPUTensorDesc {
public:
  struct use_byte_size_t {};

  c10::SmallVector<int64_t,5> base_sizes_;
  c10::SmallVector<int64_t,5> base_strides_;
  c10::SmallVector<int64_t,5> storage_sizes_;
  int64_t base_offset_ = 0; // no use
  use_byte_size_t base_dtype_; // no use
  aclFormat origin_format_;
  aclFormat npu_format_ = ACL_FORMAT_ND;
  // used to make CANN GE tensor from storagImpl
  caffe2::TypeMeta data_type_;
};

struct NPUGraphDesc {
public:
  NPUGraphDesc() {
    static int64_t idx = 0;
    unique_id = idx++;
  }

  uint64_t unique_id = 0;
  at_npu::native::Value graph_value;
};

struct NPUStorageImpl : public c10::StorageImpl {
  explicit NPUStorageImpl(
      use_byte_size_t use_byte_size,
      size_t size_bytes,
      at::DataPtr data_ptr,
      at::Allocator* allocator,
      bool resizable) : c10::StorageImpl(
        use_byte_size,
        size_bytes,
        at::DataPtr(std::move(data_ptr)),
        allocator,
        resizable) {
    npu_graph_desc = std::make_unique<NPUGraphDesc>();
  }

  ~NPUStorageImpl() override = default;

  // not private
  NPUTensorDesc npu_desc_;

  std::unique_ptr<NPUGraphDesc> npu_graph_desc = nullptr;

  NPUTensorDesc get_npu_desc() const {
    return npu_desc_;
  }

  const NPUGraphDesc& get_npu_graph_desc() const {
    if (npu_graph_desc == nullptr) {
      AT_ERROR("npu graph desc has not been initialized");
    }
    return *npu_graph_desc;
  }

  NPUGraphDesc& get_mutable_npu_graph_desc() const {
    if (npu_graph_desc == nullptr) {
      AT_ERROR("npu graph desc has not been initialized");
    }
    return *npu_graph_desc;
  }
};

struct NPUBackendMetadata : public c10::BackendMeta {
  public:
  NPUBackendMetadata() {}
  NPUBackendMetadata(
      NPUTensorDesc tensor_desc,
      std::unique_ptr<NPUGraphDesc> graph_desc = nullptr) {
    npu_tensor_desc_ = std::make_unique<NPUTensorDesc>(tensor_desc);
    npu_graph_desc_ = std::move(graph_desc);
  }

  ~NPUBackendMetadata() {
    npu_tensor_desc_ = nullptr;
    npu_graph_desc_ = nullptr;
  }

  void set_npu_tensor_desc(const NPUTensorDesc desc) {
    npu_tensor_desc_ = std::make_unique<NPUTensorDesc>(desc);
  }

  void set_npu_graph_desc(const NPUGraphDesc desc) {
    npu_graph_desc_ = std::make_unique<NPUGraphDesc>(desc);
  }

  NPUTensorDesc& get_npu_tensor_desc() {
    return *npu_tensor_desc_;
  }

  NPUGraphDesc& get_npu_graph_desc() {
    return *npu_graph_desc_;
  }

  c10::intrusive_ptr<c10::BackendMeta> clone(
      const c10::intrusive_ptr<c10::BackendMeta>& ptr) const override {
    return c10::BackendMeta::clone(ptr);
  }

  std::unique_ptr<NPUTensorDesc> npu_tensor_desc_ = nullptr;
  std::unique_ptr<NPUGraphDesc> npu_graph_desc_ = nullptr;
};

}
