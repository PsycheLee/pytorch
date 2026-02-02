#ifndef BUILD_LIBTORCH
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>

#include "torch_npu/csrc/core/npu/NPUMacros.h"
#include "torch_npu/csrc/inductor/mlir/hacl_rt.h"
#include <torch/csrc/THP.h>
#include <torch/csrc/python_headers.h>
#include <torch/csrc/utils/pybind.h>

namespace {
static uint64_t kBiShengStartAddr = 0xbadbeef;

void ReadBinFile(const char* file_name, uint32_t& fileSize, char*& buffer)
{
    std::filebuf* pbuf;
    std::ifstream filestr;
    size_t size;
    filestr.open(file_name, std::ios::binary);
    if (!filestr) {
        printf("open file failed!");
        throw std::runtime_error("open file failed!\n");
    }
    pbuf = filestr.rdbuf();
    size = pbuf->pubseekoff(0, std::ios::end, std::ios::in);
    pbuf->pubseekpos(0, std::ios::in);

    buffer = new char[size];
    if (nullptr == buffer) {
        printf("cannot malloc buffer size\n");
        throw std::runtime_error("cannot malloc buffer size");
    }
    pbuf->sgetn(buffer, size);
    fileSize = size;

    filestr.close();
}

const uintptr_t RegisterBinaryKernel(const char* func_name, const char* bin_file, char* buffer)
{
    rtDevBinary_t binary;
    void* binHandle = nullptr;
    uint32_t bufferSize = 0;
    ReadBinFile(bin_file, bufferSize, buffer);
    if (nullptr == buffer) {
        printf("ReadBinFile failed\n");
        return reinterpret_cast<uintptr_t>(nullptr);
    }
    binary.data = buffer;
    binary.length = bufferSize;
    binary.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
    binary.version = 0;
    rtError_t rtRet = rtDevBinaryRegister(&binary, &binHandle);
    if (rtRet != RT_ERROR_NONE) {
        printf("rtDevBinaryRegister failed!\n");
        return reinterpret_cast<uintptr_t>(nullptr);
    }
    kBiShengStartAddr += 1;
    rtRet = rtFunctionRegister(binHandle, reinterpret_cast<void*>(kBiShengStartAddr), func_name, (void*)func_name, 0);
    if (rtRet != RT_ERROR_NONE) {
        printf("rtFunctionRegister failed!\n");
        return reinterpret_cast<const uintptr_t>(nullptr);
    }
    return reinterpret_cast<const uintptr_t>(kBiShengStartAddr);
}
} // namespace

void TORCH_NPU_API THNPMLIR_init(PyObject* module)
{
    auto torch_C_m = py::handle(module).cast<py::module>();
    auto mlir_m = torch_C_m.def_submodule("mlir", "MLIR bindings");
    mlir_m.def("load_kernel_binary", [](const char* func_name, const char* bin_file) {
        char* buffer = nullptr;
        const uintptr_t addr = RegisterBinaryKernel(func_name, bin_file, buffer);
        delete[] buffer;
        return addr;
    });
}
#endif
