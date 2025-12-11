#ifndef BUILD_LIBTORCH

#include <torch/csrc/utils/pybind.h>

#include "torch_npu/csrc/core/npu/NPUAliasAllocator.h"

namespace py = pybind11;

inline std::pair<PyCodeObject*, int> getCurrentPyFrame()
{
    py::gil_scoped_acquire acquire;

    PyFrameObject *py_frame_obj = PyEval_GetFrame();
    if (py_frame_obj == nullptr) {
        return std::make_pair(nullptr, 0);
    }

    PyCodeObject *f_code = PyFrame_GetCode(py_frame_obj);

#if PY_MAJOR_VERSION >= 3 && PY_MINOR_VERSION >= 11
    int f_lasti = PyFrame_GetLasti(py_frame_obj);
#else
    int f_lasti = py_frame_obj->f_lasti;
#endif

    py::call_guard<py::gil_scoped_release>();

    return std::make_pair(f_code, f_lasti);
}

namespace c10_npu {
namespace NPUAliasAllocator {
using namespace c10_npu::NPUCachingAllocator;

// Const and static variables needed for alias prediction
constexpr uint32_t hash_value_offset = 0x9e3779b9;
constexpr unsigned char hash_left_shift_value = 6;
constexpr unsigned char hash_right_shift_value = 2;
static bool s_placeholder_allocation = false;
static PyCodeObject *s_last_py_code_obj = nullptr;
static int s_last_py_frame_last_instr = 0;
static size_t s_alloc_ctx_count = 0;

struct AllocationContextHasher {
    std::hash<void *> ptr_hasher;
    std::hash<int> int_hasher;
    std::hash<size_t> size_t_hasher;
    std::hash<c10::DeviceIndex> device_index_hasher;
    size_t operator()(const AllocationContext &alloc_ctx) const
    {
        size_t hash_val = ptr_hasher(alloc_ctx.f_code);
        hash_val ^= int_hasher(alloc_ctx.f_lasti) + hash_value_offset +
            (hash_val << hash_left_shift_value) + (hash_val >> hash_right_shift_value);
        hash_val ^= size_t_hasher(alloc_ctx.request_id) + hash_value_offset +
            (hash_val << hash_left_shift_value) + (hash_val >> hash_right_shift_value);
        hash_val ^= device_index_hasher(alloc_ctx.device_id) + hash_value_offset +
            (hash_val << hash_left_shift_value) + (hash_val >> hash_right_shift_value);

        return hash_val;
    }
};

struct AllocationContextComparator {
    bool operator()(const AllocationContext &lhs, const AllocationContext &rhs) const
    {
        return lhs.f_code == rhs.f_code && lhs.f_lasti == rhs.f_lasti && lhs.request_id == rhs.request_id &&
               lhs.device_id == rhs.device_id;
    }
};

static std::unordered_map<AllocationContext, size_t, AllocationContextHasher, AllocationContextComparator>
    s_alloc_ctx_to_npu_placeholder_id;

// Data class to corresponding data of placeholder
struct NPUGraphPlaceholderMetadata {
    void *devPtr = nullptr;
    void *realPtr = nullptr;
    size_t size = 0;
    bool has_been_preemptively_allocated = false;

    NPUGraphPlaceholderMetadata() = default;
    NPUGraphPlaceholderMetadata(void *const devPtr, void *const realPtr, const size_t size)
        : devPtr(devPtr), realPtr(realPtr), size(size) {}
};

static std::vector<NPUGraphPlaceholderMetadata> s_npu_graph_placeholders;

struct DataPtrWrapperHasher {
    std::hash<void *> ptr_hasher;
    std::hash<int8_t> device_hasher;
    size_t operator()(const DataPtrWrapper &data_ptr) const
    {
        int8_t device_type = static_cast<int8_t>(data_ptr.device_type);
        size_t hash_val = ptr_hasher(data_ptr.data);
        hash_val ^= device_hasher(device_type) + hash_value_offset +
            (hash_val << hash_left_shift_value) + (hash_val >> hash_right_shift_value);
        hash_val ^= device_hasher(data_ptr.device_index) + hash_value_offset +
            (hash_val << hash_left_shift_value) + (hash_val >> hash_right_shift_value);

        return hash_val;
    }
};

static std::unordered_map<DataPtrWrapper, DataPtrMetaData, DataPtrWrapperHasher> s_dptr_wrapper_dptr_metadata;

const DataPtrMetaData &getDataPtrMetaData(const DataPtrWrapper &dptr_wrapper)
{
    try {
        DataPtrMetaData &dptr_metadata = s_dptr_wrapper_dptr_metadata.at(dptr_wrapper);
        return dptr_metadata;
    } catch (std::out_of_range &err) {
        AT_ERROR("DataPtr{addr=", (long long)dptr_wrapper.data, ",device_id=", dptr_wrapper.device_index, "} not found.");
    }
}

void checkPreemptiveAllocation(const size_t &npu_graph_placeholder_id)
{
    try {
        NPUGraphPlaceholderMetadata &npu_graph_placeholder_metadata =
            s_npu_graph_placeholders.at(npu_graph_placeholder_id);
        if (npu_graph_placeholder_metadata.has_been_preemptively_allocated) {
            throw std::runtime_error("Preemptively allocated");
        }
    } catch (std::runtime_error &err) {
        AT_ERROR("NPU Graph Placeholder{id=", npu_graph_placeholder_id, "} has been preemptively allocated.");
    } catch (std::out_of_range &err) {
        AT_ERROR("NPU Graph Placeholder{id=", npu_graph_placeholder_id, "} does not exist.");
    }
}

void clearPreemptiveAllocation(const size_t &npu_graph_placeholder_id)
{
    try {
        NPUGraphPlaceholderMetadata &npu_graph_placeholder_metadata = s_npu_graph_placeholders.at(npu_graph_placeholder_id);
        npu_graph_placeholder_metadata.has_been_preemptively_allocated = false;
    } catch (std::out_of_range &err) {
        AT_ERROR("NPU Graph Placeholder{id=", npu_graph_placeholder_id, "} does not exist.");
    }
}

std::atomic<NPUAllocator*> native_allocator;

// An empty deleter to avoid placeholder release
static void null_delete(void *dptr)
{}


class NpuAliasAllocator : public NPUAllocator {
private:
    void getCurrentAllocationContext(AllocationContext &alloc_ctx) const
    {
        std::pair<PyCodeObject*, int> current_py_frame = getCurrentPyFrame();
        PyCodeObject *py_code_obj = current_py_frame.first;
        int py_frame_last_instr = current_py_frame.second;

        // Update the request times of current memory
        if (py_code_obj == s_last_py_code_obj && py_frame_last_instr == s_last_py_frame_last_instr) {
            s_alloc_ctx_count += 1;
        } else {
            s_alloc_ctx_count = 0;
            s_last_py_code_obj = py_code_obj;
            s_last_py_frame_last_instr = py_frame_last_instr;
        }

        // Save allocation context
        alloc_ctx.f_code = py_code_obj;
        alloc_ctx.f_lasti = py_frame_last_instr;
        alloc_ctx.request_id = s_alloc_ctx_count;
    }

    void linkDataPtrToAllocationContext(void *devPtr, void *realPtr, size_t size, const AllocationContext &alloc_ctx) const
    {
        size_t npu_graph_placeholder_id = 0;

        // Save the information of placeholder
        if (s_placeholder_allocation) {
            npu_graph_placeholder_id = s_npu_graph_placeholders.size();
            s_npu_graph_placeholders.emplace_back(devPtr, realPtr, size);
        }

        // Match DataPtr and Allocation Context
        DataPtrWrapper dptr_wrapper(devPtr, c10::DeviceType::PrivateUse1, alloc_ctx.device_id);
        DataPtrMetaData dptr_metadata(alloc_ctx, s_placeholder_allocation, npu_graph_placeholder_id);
        s_dptr_wrapper_dptr_metadata[dptr_wrapper] = dptr_metadata;

        ASCEND_LOGD("Link Memory{ addr=%llx } to Allocation Context{ %s:%d (%s) #%zu, device_id=%d } ",
            (long long)devPtr, PyUnicode_AsUTF8(alloc_ctx.f_code->co_filename), PyCode_Addr2Line(alloc_ctx.f_code, alloc_ctx.f_lasti),
            PyUnicode_AsUTF8(alloc_ctx.f_code->co_name), alloc_ctx.request_id,
            static_cast<int>(alloc_ctx.device_id));
    }

public:
    // Custom methods
    c10::DataPtr allocate(size_t size) override
    {
        int device_id = 0;
        NPU_CHECK_ERROR(c10_npu::Get_Device(&device_id));
        AllocationContext alloc_ctx(nullptr, 0, 0, device_id);

        getCurrentAllocationContext(alloc_ctx);

        auto alloc_ctx_to_npu_placeholder_id_iter = s_alloc_ctx_to_npu_placeholder_id.find(alloc_ctx);

        // Find a placeholder memory has been matched to the allocation context
        if (alloc_ctx_to_npu_placeholder_id_iter != s_alloc_ctx_to_npu_placeholder_id.end())
        {
            const size_t &npu_graph_placeholder_id = alloc_ctx_to_npu_placeholder_id_iter->second;
            try {
                NPUGraphPlaceholderMetadata &npu_graph_placeholder_metadata = 
                    s_npu_graph_placeholders.at(npu_graph_placeholder_id);
                if (size > npu_graph_placeholder_metadata.size) {
                    AT_ERROR("The requested size = ", size, " > the NPUGraph placeholder size = " + npu_graph_placeholder_metadata.size);
                }

                // Mark this placeholder memory has been allocated
                npu_graph_placeholder_metadata.has_been_preemptively_allocated = true;

                ASCEND_LOGD("Return preemptively allocated Placeholder{ id=%zu, addr=%llx } to Allocation Context{ %s:%d (%s) #%zu, device_id=%d }",
                            npu_graph_placeholder_id, (long long)npu_graph_placeholder_metadata.devPtr,
                            PyUnicode_AsUTF8(alloc_ctx.f_code->co_filename), PyCode_Addr2Line(alloc_ctx.f_code, alloc_ctx.f_lasti),
                            PyUnicode_AsUTF8(alloc_ctx.f_code->co_name), alloc_ctx.request_id,
                            static_cast<int>(alloc_ctx.device_id));

                // Return the address of the placeholder
                return c10::DataPtr(
                    npu_graph_placeholder_metadata.devPtr,
                    npu_graph_placeholder_metadata.realPtr,
                    &null_delete,
                    c10::Device(c10::DeviceType::PrivateUse1, device)
                );
            } catch (std::out_of_range &err) {
                AT_ERROR("NPU Graph Placeholder{id=", npu_graph_placeholder_id, "} does not exist.");
            }
        }

        // Allocate a new memory
        c10::DataPtr dataPtr = native_allocator.load()->allocate(size);

        // Record the correspondence between DataPtr, Placeholder and Allocation Context
        void *devPtr = const_cast<void*>(dataPtr.get());
        void *realPtr = const_cast<void*>(dataPtr.get_context());
        linkDataPtrToAllocationContext(devPtr, realPtr, size, alloc_ctx);

        return dataPtr;
    }

    c10::DataPtr allocate_with_aligned(sizet size, size_t, base_addr_aligned_kb) const override
    {
        int device_id = 0;
        NPU_CHECK_ERROR(c10_npu::Get_Device(&device_id));
        AllocationContext alloc_ctx(nullptr, 0, 0, device_id);

        getCurrentAllocationContext(alloc_ctx);

        auto alloc_ctx_to_npu_placeholder_id_iter = s_alloc_ctx_to_npu_placeholder_id.find(alloc_ctx);

        // Find a placeholder memory has been matched to the allocation context
        if (alloc_ctx_to_npu_placeholder_id_iter != s_alloc_ctx_to_npu_placeholder_id.end())
        {
            const size_t &npu_graph_placeholder_id = alloc_ctx_to_npu_placeholder_id_iter->second;
            try {
                NPUGraphPlaceholderMetadata &npu_graph_placeholder_metadata = 
                    s_npu_graph_placeholders.at(npu_graph_placeholder_id);
                if (size > npu_graph_placeholder_metadata.size) {
                    AT_ERROR("The requested size = ", size, " > the NPUGraph placeholder size = " + npu_graph_placeholder_metadata.size);
                }

                // Mark this placeholder memory has been allocated
                npu_graph_placeholder_metadata.has_been_preemptively_allocated = true;
                
                ASCEND_LOGD("Return preemptively allocated Placeholder{ id=%zu, addr=%llx } to Allocation Context{ %s:%d (%s) #%zu, device_id=%d }",
                            npu_graph_placeholder_id, (long long)npu_graph_placeholder_metadata.devPtr,
                            PyUnicode_AsUTF8(alloc_ctx.f_code->co_filename), PyCode_Addr2Line(alloc_ctx.f_code, alloc_ctx.f_lasti),
                            PyUnicode_AsUTF8(alloc_ctx.f_code->co_name), alloc_ctx.request_id,
                            static_cast<int>(alloc_ctx.device_id));

                // Return the address of the placeholder
                return c10::DataPtr(
                    npu_graph_placeholder_metadata.devPtr,
                    npu_graph_placeholder_metadata.realPtr,
                    &null_delete,
                    c10::Device(c10::DeviceType::PrivateUse1, device)
                );
            } catch (std::out_of_range &err) {
                AT_ERROR("NPU Graph Placeholder{id=", npu_graph_placeholder_id, "} does not exist.");
            }
        }

        // Allocate a new memory
        c10::DataPtr dataPtr = native_allocator.load()->allocate_with_aligned(size, base_addr_aligned_kb);

        // Record the correspondence between DataPtr, Placeholder and Allocation Context
        void *devPtr = const_cast<void*>(dataPtr.get());
        void *realPtr = const_cast<void*>(dataPtr.get_context());
        linkDataPtrToAllocationContext(devPtr, realPtr, size, alloc_ctx);

        return dataPtr;
    }

    std::string name() override
    {
        return "alias allocator";
    }

    // Native methods
    void *raw_alloc(size_t nbytes) override
    {
        return native_allocator.load()->raw_alloc(nbytes);
    }

    void *raw_alloc_with_stream(size_t nbytes, aclrtStream stream) override
    {
        return native_allocator.load()->raw_alloc_with_stream(nbytes, stream);
    }

    void raw_delete(void *ptr) override
    {
        return native_allocator.load()->raw_delete(ptr);
    }

    void init(int device_count) override
    {
        native_allocator.load()->init(device_count);
    }

    void initialized() override
    {
        native_allocator.load()->initialized();
    }

    void setMemoryFraction(double fraction, int device) override
    {
        native_allocator.load()->setMemoryFraction(fraction, device);
    }

    void emptyCacheImpl(bool check_error, bool free_physical) override
    {
        native_allocator.load()->emptyCacheImpl(check_error, free_physical);
    }

    void emptyCache(bool check_error) override
    {
        native_allocator.load()->emptyCache(check_error);
    }

    void emptyVirtAddrCache(bool check_error) override
    {
        native_allocator.load()->emptyVirtAddrCache(check_error);
    }

    void cacheInfo(int dev_id, size_t *cachedAndFree, size_t *largestBlock) override
    {
        native_allocator.load()->cacheInfo(dev_id, cachedAndFree, largestBlock);
    }

    void *getBaseAllocation(void *ptr, size_t *size) override
    {
        return native_allocator.load()->getBaseAllocation(ptr, size);
    }

    void recordStream(const c10::DataPtr &ptr, c10_npu::NPUStream stream) override
    {
        native_allocator.load()->recordStream(ptr, stream);
    }

    void eraseStream(const c10::DataPtr &ptr, c10_npu::NPUStream stream) override
    {
        native_allocator.load()->eraseStream(ptr, stream);
    }

    DeviceStats getDeviceStats(int device) override
    {
        return native_allocator.load()->getDeviceStats(device);
    }

    void resetAccumulatedStats(int device) override
    {
        native_allocator.load()->resetAccumulatedStats(device);
    }

    void resetPeakStats(int device) override
    {
        native_allocator.load()->resetPeakStats(device);
    }

    SnapshotInfo snapshot() override
    {
        return native_allocator.load()->snapshot();
    }

    void beginAllocateToPool(
        c10::DeviceIndex device,
        MempoolId_t mempool_id,
        std::function<bool(aclrtStream)> filter) override
    {
        native_allocator.load()->beginAllocateToPool(device, mempool_id, filter);
    }

    void endAllocateToPool(
        c10::DeviceIndex device,
        MempoolId_t mempool_id) override
    {
        native_allocator.load()->endAllocateToPool(device, mempool_id);
    }

    void releasePool(c10::DeviceIndex device, MempoolId_t mempool_id) override
    {
        native_allocator.load()->releasePool(device, mempool_id);
    }

    void FreeDeviceCachedMemory(int device) override
    {
        native_allocator.load()->FreeDeviceCachedMemory(device);
    }

    bool checkPoolLiveAllocations(
        c10::DeviceIndex device,
        MempoolId_t mempool_id,
        const std::unordered_set<void*>& expected_live_allocations) override
    {
        return native_allocator.load()->checkPoolLiveAllocations(device, mempool_id, expected_live_allocations);
    }

    ShareableHandle shareIpcHandle(void* ptr) override
    {
        return native_allocator.load()->shareIpcHandle(ptr);
    }

    std::shared_ptr<void> getIpcDevPtr(std::string handle) override
    {
        return native_allocator.load()->getIpcDevPtr(handle);
    }

    bool isHistoryEnabled() override
    {
        return native_allocator.load()->isHistoryEnabled();
    }

    void recordHistory(
        bool enabled,
        CreateContextFn context_recorder,
        size_t alloc_trace_max_entries,
        RecordContext when) override
    {
        native_allocator.load()->recordHistory(enabled, context_recorder, alloc_trace_max_entries, when);
    }

    void attachOutOfMemoryObserver(OutOfMemoryObserver observer) override
    {
        native_allocator.load()->attachOutOfMemoryObserver(observer);
    }

    bool checkUceInMemPool(int device) override
    {
        return native_allocator.load()->checkUceInMemPool(device);
    }

    checkBlockIsSafe(const c10::DataPtr &ptr) override
    {
        return native_allocator.load()->checkBlockIsSafe(ptr);
    }

    void markAllBlockUnsafe(int device) override
    {
        native_allocator.load()->markAllBlockUnsafe(device);
    }

    void updateBlockToSafe(const c10::DataPtr &ptr) override
    {
        native_allocator.load()->updateBlockToSafe(ptr);
    }

    void cleanEvent() override
    {
        native_allocator.load()->cleanEvent();
    }

    void buildServerMemMapForHccl(int device, std::shared_ptr<c10d_npu::HCCLComm> hcclComm) override
    {
        native_allocator.load()->buildServerMemMapForHccl(device, hcclComm);
    }

    std::shared_ptr<AllocatorState> getCheckpointState(c10::DeviceIndex device, MempoolId_t id) override
    {
        return native_allocator.load()->getCheckpointState(device, id);
    }

    CheckpointDelta setCheckpointPoolState(
        c10::DeviceIndex device,
        std::shared_ptr<AllocatorState> pps) override
    {
        return native_allocator.load()->setCheckpointPoolState(device, pps);
    }

    void copy_data(void *dest, const void *src, size_t count) const final override
    {
        native_allocator.load()->copy_data(dest, src, count);
    }
};

NpuAliasAllocator alias_allocator;

// APIs for alias prediction
void notifyNPUGraphPlaceholdersBegin()
{
    s_placeholder_allocation = true;
}

void notifyNPUGraphPlaceholdersEnd()
{
    s_placeholder_allocation = false;
}

void enableAliasPrediction()
{
    TORCH_CHECK(
        allocator.load()->initialized(),
        "Native allocator has not been initialized.",
        PTA_ERROR(ErrCode::PTR));
    
    // Save native allocator
    if (native_allocator.load() == nullptr) {
        native_allocator.store(allocator.load());
    }

    // Change current allocator
    allocator.store(&alias_allocator);
}

void disableAliasPrediction()
{
    // Change current allocator back to native allocator
    allocator.store(native_allocator.load());
}

void resetAllocationContextCount()
{
    s_alloc_ctx_count = 0;
}

void linkAllocationCtxToNPUGraphPlaceholder(
    const AllocationContext &alloc_ctx, const size_t &npu_graph_placeholder_id)
{
    if (alloc_ctx.f_code == nullptr) {
        return;
    }

    s_alloc_ctx_to_npu_placeholder_id[alloc_ctx] = npu_graph_placeholder_id;

    ASCEND_LOGD("Link Allocation Context{ %s:%d (%s) #%zu, device_id=%d } to Placeholder{ id=%zu }",
        PyUnicode_AsUTF8(alloc_ctx.f_code->co_filename), PyCode_Addr2Line(alloc_ctx.f_code, alloc_ctx.f_lasti),
        PyUnicode_AsUTF8(alloc_ctx.f_code->co_name), alloc_ctx.request_id,
        static_cast<int>(alloc_ctx.device_id), npu_graph_placeholder_id);
}

}   // namespace NPUAliasAllocator
}   // namespace c10_npu

#endif
