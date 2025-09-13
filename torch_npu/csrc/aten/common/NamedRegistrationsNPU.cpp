#include <torch/library.h>

#include <ATen/core/boxing/KernelFunction.h>

using torch::CppFunction;

TORCH_LIBRARY_IMPL(npu, Named, m) {
    m.impl("npu_dtype_cast", CppFunction::makeFallthrough());
    m.impl("_npu_dropout", CppFunction::makeFallthrough());
}

TORCH_LIBRARY_IMPL(aten, Named, m) {
    m.impl("_log_softmax", CppFunction::makeFallthrough());
}
