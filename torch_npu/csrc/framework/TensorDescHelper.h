#pragma once

#include <ATen/ATen.h>
#include "torch_npu/csrc/framework/utils/NPUDefinition.h"
#include "torch_npu/csrc/core/TensorImplMeta.h"
#include "torch_npu/csrc/framework/FormatHelper.h"
#include "torch_npu/csrc/framework/InferFormat.h"

namespace torch_npu {

class TensorDescHelper {
  public:
    static NPUBackendMetadata* get_npu_backend_metadata(c10::BackendMeta* meta_ptr);

    static c10::intrusive_ptr<c10::BackendMeta> make_npu_backend_meta(
        const torch_npu::NPUTensorDesc& tensor_desc);

    static c10::intrusive_ptr<c10::BackendMeta> make_npu_backend_meta(
        const caffe2::TypeMeta& dtype);

    static c10::intrusive_ptr<c10::BackendMeta> make_npu_backend_meta(
        const caffe2::TypeMeta& dtype,
        const c10::IntArrayRef& size,
        const c10::IntArrayRef& strides);

    static c10::intrusive_ptr<c10::BackendMeta> make_npu_backend_meta(
        const caffe2::TypeMeta& dtype,
        const c10::IntArrayRef& size,
        const c10::IntArrayRef& strides,
        aclFormat format);
    //get Part
    static torch_npu::NPUTensorDesc& get_tensor_desc(const at::Tensor& dst);

    static torch_npu::NPUGraphDesc& get_graph_desc(const at::Tensor& dst);

    // Set Part
    // TensorDesc Init/Set
    static void set_tensor_desc(at::Tensor& dst);
    static void set_tensor_desc(
        at::Tensor& dst,
        const c10::IntArrayRef& size,
        const c10::IntArrayRef& strides);

    static void set_tensor_desc(
        at::Tensor& dst,
        const c10::IntArrayRef& size,
        const c10::IntArrayRef& strides,
        aclFormat format);

    static void copy_tensor_desc(at::Tensor& dst, const at::Tensor &src);

    static void copy_tensor_desc(
        const at::Tensor& dst,
        const torch_npu::NPUTensorDesc& src_desc);

    static void update_tensor_desc(
        at::TensorImpl* self,
        const c10::IntArrayRef& new_data_sizes,
        const c10::IntArrayRef& new_shape_sizes);

    // Get Part
    // Set Part
    static torch_npu::NPUTensorDesc make_tensor_desc(
        const caffe2::TypeMeta& dtype);

    static torch_npu::NPUTensorDesc make_tensor_desc(
        const caffe2::TypeMeta& dtype,
        const c10::IntArrayRef& size,
        const c10::IntArrayRef& strides);

    static torch_npu::NPUTensorDesc make_tensor_desc(
        const caffe2::TypeMeta& dtype,
        const c10::IntArrayRef& size,
        const c10::IntArrayRef& strides,
        aclFormat format);
    // helper function of transdata op.
    static bool is_same_desc(
        const torch_npu::NPUTensorDesc& a,
        const torch_npu::NPUTensorDesc& b);
    static bool is_same_desc(const at::Tensor& a, const at::Tensor& b);

};

}
