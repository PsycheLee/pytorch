#pragma once

#ifndef BUILD_LIBTORCH

#include <Python.h>
#include <frameobject.h>

#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"


namespace c10_npu {
namespace NPUAliasAllocator {
// Data class to save allocation context
struct AllocationContext {
    // The top Python Code Object in which this data pointer is created
    PyCodeObject *f_code = nullptr;

    // The last instruction executed
    int f_lasti = 0;

    // Times this memory was consecutively requested by the same instruction
    size_t request_id = 0;
    c10::DeviceIndex device_id = 0;

    AllocationContext() = default;
    AllocationContext(
        PyCodeObject *const f_code, const int f_lasti, const size_t request_id, const c10::DeviceIndex device_id)
        : f_code(f_code), f_lasti(f_lasti), request_id(request_id), device_id(device_id) {}
};

// Wrapper class of c10::DataPtr for Hash map
struct DataPtrWrapper {
    void *data;
    c10::DeviceType device_type;
    c10::DeviceIndex device_id;

    DataPtrWrapper() : data(nullptr), device_type(c10::DeviceType::CPU), device_id(-1) {}
    DataPtrWrapper(
        void *data, c10::DeviceType device_type, c10::DeviceIndex device_id)
        : data(data), device_type(device_type), device_id(device_id) {}
    
    bool operator==(const DataPtrWrapper &dptr_wrapper) const
    {
        return (this->data == dptr_wrapper.data && this->device_type == dptr_wrapper.device_type &&
                this->device_id == dptr_wrapper.device_id);
    }
};

// Extention class of c10::DataPtr to match DataPtr and AllocationContext
struct DataPtrMetaData {
    AllocationContext alloc_ctx;
    bool is_npu_graph_placeholder = false;
    size_t npu_graph_placeholder_id;

    DataPtrMetaData() = default;
    DataPtrMetaData(
        const AllocationContext &alloc_ctx, bool is_npu_graph_placeholder, size_t npu_graph_placeholder_id)
        : alloc_ctx(alloc_ctx), is_npu_graph_placeholder(is_npu_graph_placeholder), 
          npu_graph_placeholder_id(npu_graph_placeholder_id) {}
};

const DataPtrMetaData &getDataPtrMetaData(const DataPtrWrapper &dptr_wrapper);
void resetAllocationContextCount();
void linkAllocationCtxToNPUGraphPlaceholder(
    const AllocationContext &alloc_ctx, const size_t &npu_graph_placeholder_id);

C10_NPU_API void notifyDeviceNPUGraphPlaceholdersBegin();
C10_NPU_API void notifyDeviceNPUGraphPlaceholdersEnd();
C10_NPU_API void enableAliasPrediction();
C10_NPU_API void disableAliasPrediction();
C10_NPU_API void checkPreemptiveAllocation(const size_t &npu_graph_placeholder_id);
C10_NPU_API void clearPreemptiveAllocation(const size_t &npu_graph_placeholder_id);
}   // namespace NPUAliasAllocator
}   // namespace c10_npu

#endif
