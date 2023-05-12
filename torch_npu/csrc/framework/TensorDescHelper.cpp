#include "torch_npu/csrc/framework/TensorDescHelper.h"

namespace torch_npu {

    NPUBackendMetadata* TensorDescHelper::get_npu_backend_metadata(
        c10::BackendMeta* meta_ptr) {
      return dynamic_cast<NPUBackendMetadata*>(meta_ptr);
    }

    c10::intrusive_ptr<c10::BackendMeta> TensorDescHelper::make_npu_backend_meta(
        const torch_npu::NPUTensorDesc& tensor_desc) {
      return c10::make_intrusive<torch_npu::NPUBackendMetadata>(tensor_desc);
    }

    c10::intrusive_ptr<c10::BackendMeta> TensorDescHelper::make_npu_backend_meta(
        const caffe2::TypeMeta& dtype) {
      auto tensor_desc_ = make_tensor_desc(dtype, {0}, {});
      return c10::make_intrusive<torch_npu::NPUBackendMetadata>(tensor_desc_);
    }

    c10::intrusive_ptr<c10::BackendMeta> TensorDescHelper::make_npu_backend_meta(
        const caffe2::TypeMeta& dtype,
        const c10::IntArrayRef& size,
        const c10::IntArrayRef& strides) {
      auto tensor_desc_ = make_tensor_desc(dtype, size, strides,
          at_npu::native::InferFormat::GuessBaseFormat(size));
      return c10::make_intrusive<torch_npu::NPUBackendMetadata>(tensor_desc_);
    }

    c10::intrusive_ptr<c10::BackendMeta> TensorDescHelper::make_npu_backend_meta(
        const caffe2::TypeMeta& dtype,
        const c10::IntArrayRef& size,
        const c10::IntArrayRef& strides,
        aclFormat format) {
      struct torch_npu::NPUTensorDesc npu_desc;
      npu_desc.data_type_ = dtype;
      npu_desc.base_sizes_ = size;
      npu_desc.base_strides_ = strides;

      aclFormat baseFormat, npuFormat;
      std::tie(baseFormat, npuFormat) = at_npu::native::InferFormat::GuessFormatUnit(size, format);
      npu_desc.storage_sizes_ = at_npu::native::FormatHelper::GetStorageSizes(npuFormat, size);
      npu_desc.origin_format_ = baseFormat;
      npu_desc.npu_format_ = npuFormat;
      return c10::make_intrusive<torch_npu::NPUBackendMetadata>(npu_desc);
    }

    //get Part
    torch_npu::NPUTensorDesc& TensorDescHelper::get_tensor_desc(const at::Tensor& dst) {
        return get_npu_backend_metadata(
            dst.unsafeGetTensorImpl()->get_backend_meta())->get_npu_tensor_desc();
    }

    torch_npu::NPUGraphDesc& TensorDescHelper::get_graph_desc(const at::Tensor& dst) {
        return get_npu_backend_metadata(
            dst.unsafeGetTensorImpl()->get_backend_meta())->get_npu_graph_desc();
    }

    // Set Part
    // TensorDesc Init/Set
    void TensorDescHelper::set_tensor_desc(at::Tensor& dst) {
        dst.unsafeGetTensorImpl()->set_backend_meta(
            make_npu_backend_meta(dst.dtype()));
    }

    void TensorDescHelper::set_tensor_desc(
        at::Tensor& dst,
        const c10::IntArrayRef& size,
        const c10::IntArrayRef& strides) {
      dst.unsafeGetTensorImpl()->set_backend_meta(
          make_npu_backend_meta(dst.dtype(), size, strides));
    }

    void TensorDescHelper::set_tensor_desc(
        at::Tensor& dst,
        const c10::IntArrayRef& size,
        const c10::IntArrayRef& strides,
        aclFormat format) {
      dst.unsafeGetTensorImpl()->set_backend_meta(
          make_npu_backend_meta(dst.dtype(), size, strides, format));
    }

    void TensorDescHelper::copy_tensor_desc(at::Tensor& dst, const at::Tensor &src) {
      dst.unsafeGetTensorImpl()->set_backend_meta(
          src.unsafeGetTensorImpl()->get_backend_meta_intrusive_ptr());
    }

    void TensorDescHelper::copy_tensor_desc(
        const at::Tensor& dst,
        const torch_npu::NPUTensorDesc& src_desc) {
      dst.unsafeGetTensorImpl()->set_backend_meta(make_npu_backend_meta(src_desc));
    }

    void TensorDescHelper::update_tensor_desc(
        at::TensorImpl* self,
        const c10::IntArrayRef& new_data_sizes,
        const c10::IntArrayRef& new_shape_sizes) {
      int64_t new_data_numel = c10::multiply_integers(new_data_sizes);
      int64_t new_shape_numel = c10::multiply_integers(new_shape_sizes);
      const c10::IntArrayRef &new_size = new_data_numel >
          new_shape_numel ? new_data_sizes : new_shape_sizes;
      auto& npu_tensor_desc = get_npu_backend_metadata(
          self->get_backend_meta())->get_npu_tensor_desc();
      npu_tensor_desc.base_sizes_ = new_size;

      // 计算连续场景下size对应的stride值
      auto dim_ = new_size.size();
      c10::SmallVector<int64_t, 5> new_stride(dim_);
      if (dim_ > 0) {
        int last_idx = dim_ - 1;
        new_stride[last_idx] = 1;
        for (auto i = last_idx - 1; i >= 0; --i) {
          new_stride[i] = new_stride[i + 1] * std::max<int64_t>(new_size[i + 1], 1);
        }
      }
      npu_tensor_desc.base_strides_ = new_stride;

      // 更新物理内存信息
      npu_tensor_desc.storage_sizes_ = at_npu::native::FormatHelper::GetStorageSizes(npu_tensor_desc);
      if (new_data_numel > new_shape_numel) {
        // Refresh format to base format only when flattening storage data
        npu_tensor_desc.storage_sizes_ = new_size;
        npu_tensor_desc.npu_format_ = at_npu::native::InferFormat::GuessStorageFormat(
            npu_tensor_desc.storage_sizes_, ACL_FORMAT_ND);
      }
    }

    // Get Part
    // Set Part
    torch_npu::NPUTensorDesc TensorDescHelper::make_tensor_desc(
        const caffe2::TypeMeta& dtype) {
      return make_tensor_desc(dtype, {0}, {});
    }

    torch_npu::NPUTensorDesc TensorDescHelper::make_tensor_desc(
        const caffe2::TypeMeta& dtype,
        const c10::IntArrayRef& size,
        const c10::IntArrayRef& strides) {
      return make_tensor_desc(dtype, size, strides, at_npu::native::InferFormat::GuessBaseFormat(size));
    }

    torch_npu::NPUTensorDesc TensorDescHelper::make_tensor_desc(
        const caffe2::TypeMeta& dtype,
        const c10::IntArrayRef& size,
        const c10::IntArrayRef& strides,
        aclFormat format) {
      struct torch_npu::NPUTensorDesc npu_desc;
      npu_desc.data_type_ = dtype;
      npu_desc.base_sizes_ = size;
      npu_desc.base_strides_ = strides;
      // guess ori format and npu format unit by size and dst format
      // eg: size: [2,3,4,5] format: nd
      // we will return [NCHW, NCHW] because 4 dim tensor must be nchw,
      // then the tensor used to be the input of conv2d will not make mistake
      aclFormat baseFormat, npuFormat;
      std::tie(baseFormat, npuFormat) = at_npu::native::InferFormat::GuessFormatUnit(size, format);
      npu_desc.storage_sizes_ = at_npu::native::FormatHelper::GetStorageSizes(npuFormat, size);
      npu_desc.origin_format_ = baseFormat;
      npu_desc.npu_format_ = npuFormat;
      return npu_desc;
    }

    // helper function of transdata op.
    bool TensorDescHelper::is_same_desc(
        const torch_npu::NPUTensorDesc& a,
        const torch_npu::NPUTensorDesc& b) {
      if ((a.origin_format_ != b.origin_format_) || (a.npu_format_ != b.npu_format_)) {
        if ((!at_npu::native::FormatHelper::IsBaseFormatType(a.npu_format_)) ||
            (!at_npu::native::FormatHelper::IsBaseFormatType(b.npu_format_))) {
          return false;
        }
      }
      return (a.base_sizes_ == b.base_sizes_) &&
             (a.base_strides_ == b.base_strides_) &&
             (a.storage_sizes_ == b.storage_sizes_);
    }

    bool TensorDescHelper::is_same_desc(const at::Tensor& a, const at::Tensor& b) {
      const auto& desc_a = torch_npu::TensorDescHelper::get_tensor_desc(a);
      const auto& desc_b = torch_npu::TensorDescHelper::get_tensor_desc(b);
      return is_same_desc(desc_a, desc_b);
    }


}
