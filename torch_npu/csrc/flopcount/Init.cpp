#ifndef BUILD_LIBTORCH
#include "torch_npu/csrc/flopcount/Init.h"

#include <pybind11/chrono.h>
#include <pybind11/operators.h>
#include <torch/csrc/jit/python/pybind_utils.h>
#include <torch/csrc/python_headers.h>
#include <torch/csrc/utils/object_ptr.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/types.h>
#include <ATen/record_function.h>

#include "torch_npu/csrc/flopcount/FlopCountContext.h"
#include "op_plugin/OpApiInterface.h"
#include "op_plugin/AclOpsInterface.h"
#include "op_plugin/utils/op_api_common.h"
#include "op_plugin/utils/KernelNpuOutputSize.h"
#include "torch_npu/csrc/framework/StorageDescHelper.h"
#include "torch_npu/csrc/profiler/utils.h"
#include "torch_npu/csrc/framework/utils/OpPreparation.h"

namespace torch_npu {
namespace flopcount {

using npu_preparation = at_npu::native::OpPreparation;

inline static at::Tensor self_tensor_to_device(const at::Tensor &tensor, const at::ScalarType result_type,
                                        const c10::Device device)
{
    if (npu_preparation::is_scalar_wrapped_to_tensor(tensor) ||
       (tensor.dim() == 0 && !torch_npu::utils::is_npu(tensor))) {
        at::Scalar scalar = tensor.item();
        return npu_preparation::copy_scalar_to_device(scalar, result_type, device);
    }
    return tensor;
}

inline at::Tensor &mul_out_npu_no_check(const at::Tensor &self, const at::Tensor &other, at::Tensor &result)
{
    // check if other scalar tensor
    if (other.dim() == 0 && !torch_npu::utils::is_npu(other)) {
        c10::Scalar other_scalar = other.item();
        EXEC_NPU_CMD(aclnnMuls, self, other_scalar, result);
    } else {
        EXEC_NPU_CMD(aclnnMul, self, other, result);
    }
    return result;
}

static at::Tensor mul_dest_output(const at::Tensor &self, const at::Tensor &other)
{
    bool isSelfWrapped = npu_preparation::is_scalar_wrapped_to_tensor(self);
    return isSelfWrapped ? other : self;
}



inline at::Tensor empty(const at::Tensor &self) {
    RECORD_FUNCTION("empty_tensor", std::vector<c10::IValue>({}));
    auto device_ = self.device();
    auto size = self.sizes();
    c10::Allocator *allocator = c10_npu::NPUCachingAllocator::get();
    auto dtype = self.dtype();
    c10::intrusive_ptr<c10::StorageImpl> storage_impl = torch_npu::make_npu_storage_impl(
        c10::StorageImpl::use_byte_size_t(),
        self.sym_nbytes(),
        allocator,
        true);
    auto tensor = at::detail::make_tensor<torch_npu::NPUTensorImpl>(storage_impl, dtype);
    tensor.unsafeGetTensorImpl()->set_sizes_contiguous(size);
    tensor.unsafeGetTensorImpl()->empty_tensor_restride(c10::MemoryFormat::Contiguous);
    at_npu::native::StorageDescHelper::SetDesc(tensor, size, tensor.strides());
    return tensor;
}

at::Tensor mul(const at::Tensor &self, const at::Tensor &other)
{
    RECORD_FUNCTION("pybind-mul_kernel", {});
    // static at::Tensor result = empty(self);
    at::Tensor result = empty(self);
    // at::Tensor result = at::Tensor(self);
    // at::Tensor result = at_npu::native::OpPreparation::unsafe_empty_workspace(static_cast<uint64_t>(self.sym_nbytes().as_int_unchecked()));
    // at_npu::native::StorageDescHelper::SetDesc(result, self.sizes(), self.strides(), ACL_FORMAT_ND);
    // EXEC_NPU_CMD_V1_new_noqueue(aclnnMul, self, other, result);
    EXEC_NPU_CMD(aclnnMul, self, other, result);
    return result;
}



static c10::SmallVector<int64_t, op_infer::SIZE> get_output_size(const at::Tensor &tensor1, const at::Tensor &tensor2)
{
    c10::SmallVector<int64_t, op_infer::SIZE> output_size;
    auto dim_tensor1 = tensor1.dim();
    auto dim_tensor2 = tensor2.dim();

    TORCH_CHECK(dim_tensor1 > 0 && dim_tensor2 > 0, "matmul got error dimentions: ", "(", dim_tensor1, ", ",
                dim_tensor2, ")", OPS_ERROR(ErrCode::PARAM));

    if (dim_tensor1 == 1 && dim_tensor2 == 1) {
        output_size = {};
    } else if (dim_tensor1 == 2 && dim_tensor2 == 1) {
        output_size = {tensor1.size(0)};
    } else if (dim_tensor1 == 1 && dim_tensor2 == 2) {
        output_size = {tensor2.size(1)};
    } else if (dim_tensor1 == 2 && dim_tensor2 == 2) {
        output_size = {tensor1.size(0), tensor2.size(1)};
    } else if (dim_tensor1 >= 3 && (dim_tensor2 == 1 || dim_tensor2 == 2)) {
        // t1:(N, n, m) * t2:(m, p)
        auto size1 = tensor1.sizes();
        auto tmp = c10::SmallVector<int64_t, op_infer::SIZE>{tensor2.size(0), 1};
        auto size2 = dim_tensor2 == 1 ? tmp : tensor2.sizes();
        output_size.insert(output_size.end(), size1.begin(), size1.end() - 1);
        if (dim_tensor2 > 1) {
            output_size.push_back(size2[dim_tensor2 - 1]);
        }
    } else if ((dim_tensor1 == 1 || dim_tensor1 == 2) && dim_tensor2 >= 3) {
        auto tmp = c10::SmallVector<int64_t, op_infer::SIZE>{1, tensor1.size(0)};
        auto size1 = dim_tensor1 == 1 ? tmp : tensor1.sizes();
        auto size2 = tensor2.sizes();
        output_size.insert(output_size.end(), size2.begin(), size2.end() - 2);
        if (dim_tensor1 > 1) {
            output_size.push_back(size1[0]);
        }
        output_size.push_back(size2[dim_tensor2 - 1]);
    } else if (dim_tensor1 >= 3 && dim_tensor2 >= 3) {
        // t1:(b1, n, m1) * t2:(x2, m2, p)
        int64_t n = tensor1.size(-2);
        at::IntArrayRef batch_tensor1(tensor1.sizes().data(), dim_tensor1 - 2);
        int64_t p = tensor2.size(-1);
        at::IntArrayRef batch_tensor2(tensor2.sizes().data(), dim_tensor2 - 2);
        std::vector<int64_t> expand_batch_portion = at::infer_size(batch_tensor1, batch_tensor2);
        c10::SmallVector<int64_t, op_infer::SIZE> output_expand_size(expand_batch_portion);
        output_expand_size.insert(output_expand_size.end(), {n, p});
        output_size = output_expand_size;
    } else {
        TORCH_CHECK(false, "matmul got error sizes: ", "(", dim_tensor1, ", ", dim_tensor2, ")", OPS_ERROR(ErrCode::PARAM));
    }

    return output_size;
}

at::Tensor matmul_forward(const at::Tensor &self, const at::Tensor &mat2)
{
    // at::NoNamesGuard guard;
    auto output_size = get_output_size(self, mat2);
    auto out = at_npu::native::OpPreparation::apply_tensor_without_format(output_size, self.options());
    int8_t cube_math_type = npu_preparation::get_cube_math_type(at_npu::native::env::IsAllowMatmulHF32());
    EXEC_NPU_CMD(aclnnMatmul, self, mat2, out, cube_math_type);
    return out;
}

template <typename T>
using shared_ptr_class_ = py::class_<T, std::shared_ptr<T>>;

PyObject* flops_count_init(PyObject* _unused, PyObject* noargs)
{
    auto torch_npu_C_module = THPObjectPtr(PyImport_ImportModule("torch_npu._C"));
    if (!torch_npu_C_module) {
        Py_RETURN_FALSE;
    }
    auto torch_npu_C_m = py::handle(torch_npu_C_module).cast<py::module>();
    auto m = torch_npu_C_m.def_submodule("_flops_count", " flops count bindings");
    auto module = py::handle(m).cast<py::module>();

    shared_ptr_class_<FlopCountContext>(module, "_FlopCountContext")
        .def_static("GetInstance", &FlopCountContext::GetInstance, py::return_value_policy::reference)
        .def("enable", &FlopCountContext::enable)
        .def("disable", &FlopCountContext::disable)
        .def("pause", &FlopCountContext::pause)
        .def("resume", &FlopCountContext::resume)
        .def("reset", &FlopCountContext::reset)
        .def_readonly("recordedCount", &FlopCountContext::recordedCount)
        .def_readonly("traversedCount", &FlopCountContext::traversedCount);

    Py_RETURN_TRUE;
}

PyObject* fast_op_init(PyObject* _unused, PyObject* noargs)
{
    auto torch_npu_C_module = THPObjectPtr(PyImport_ImportModule("torch_npu._C"));
    if (!torch_npu_C_module) {
        Py_RETURN_FALSE;
    }
    auto torch_npu_C_m = py::handle(torch_npu_C_module).cast<py::module>();
    auto m = torch_npu_C_m.def_submodule("fast_op", "fast_op");
    auto module = py::handle(m).cast<py::module>();

    module.def("Mul", &torch_npu::flopcount::mul)
          .def("Matmul", &torch_npu::flopcount::matmul_forward);

    Py_RETURN_TRUE;
}

// autograd methods on torch._C
static PyMethodDef TorchFlopsMethods[] = { // NOLINT
    {"_flops_count_init", flops_count_init, METH_NOARGS, nullptr},
    {"_fast_op_init", fast_op_init, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};


PyMethodDef* flops_count_functions()
{
    return TorchFlopsMethods;
}

}
}
#endif