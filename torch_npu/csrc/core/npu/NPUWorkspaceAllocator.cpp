#include <memory>
#include <mutex>
#include <vector>

#include <c10/util/flat_hash_map.h>
#include <c10/util/irange.h>

#include "third_party/acl/inc/acl/acl_base.h"
#include "third_party/acl/inc/acl/acl_rt.h"
#include "torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.h"
#include "torch_npu/csrc/core/npu/register/OptionsManager.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUWorkspaceAllocator.h"

namespace c10_npu {
namespace NPUWorkspaceAllocator {

namespace {
constexpr size_t kMinBlockSize = 2048; // Alloceted memory is at least 512 bytes
constexpr size_t kMaxBlockSize = 536870912; // When required memory is larger than 512 MiB, will allocate as much as needed.
} // namespace

class DeviceWorkspaceAllocator {
private:
    size_t block_size;
    void* block_ptr;

public:
    DeviceWorkspaceAllocator() : block_size(0), block_ptr(nullptr) {}

    void* get_current_ptr()
    {
        return block_ptr;
    }

    void* malloc(size_t size)
    {
        size_t alloc_size = size + 32;

        if (block_size < alloc_size) {
            if (block_ptr == nullptr) {
                block_size = kMinBlockSize;
            } else {
                ASCEND_LOGI("NPUWorkingAllocator free by aclrtFree: size=%zu", block_size);
                NPU_CHECK_ERROR(aclrtSynchronizeDevice());
                NPU_CHECK_ERROR(aclrtFree(block_ptr));
            }

            if (alloc_size > kMaxBlockSize) {
                block_size = alloc_size;
            } else {
                while (block_size < alloc_size) block_size <<= 1;
            }

            TORCH_CHECK(
                alloc_size <= block_size,
                "The allocated memory ", block_size, " bytes is smaller than the required memory ", alloc_size, " bytes.",
                PTA_ERROR(ErrCode::MEMORY));

            aclError err = c10_npu::acl::AclrtMallocAlign32(
                &block_ptr, block_size, aclrtMemMallocPolicy::ACL_MEM_MALLOC_HUGE_FIRST);
            if (err != ACL_ERROR_NONE) {
                return nullptr;
            }

            ASCEND_LOGD("NPUWorkingAllocator malloc by AclrtMallocAlign32: size=%zu", block_size);
        }
        return block_ptr;
    }

    // return to the system allocator
    void empty_cache(bool check_error)
    {
        ASCEND_LOGI("NPUWorkingAllocator free by aclrtFree: size=%zu", block_size);
        auto acl_ret = aclrtSynchronizeDevice();
        if (check_error) {
            NPU_CHECK_ERROR(acl_ret, "aclrtSynchronizeDevice");
        } else {
            NPU_CHECK_WARN(acl_ret);
        }
        if (block_ptr != nullptr) {
            NPU_CHECK_ERROR(aclrtFree(block_ptr));
        }
        block_size = 0;
        block_ptr = nullptr;
    }

}; // class DeviceworkspaceAllocator

static void uncached_delete(void* ptr)
{
    NPU_CHECK_ERROR(aclrtSynchronizeDevice());
    NPU_CHECK_ERROR(aclrtFree(ptr));
}

static void local_raw_delete(void* ptr)
{
}

class NpuWorkspaceAllocator : public c10::Allocator {
private:
    std::mutex mutex;
    // allocated blocks by device pointer
    ska::flat_hash_map<void*, int> allocated_blocks;

    void add_allocated_block(void* ptr, int device)
    {
        std::lock_guard<std::mutex> lock(mutex);
        allocated_blocks[ptr] = device;
    }

    void remove_allocated_block(void* ptr)
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = allocated_blocks.find(ptr);
        if (it != allocated_blocks.end()) {
            allocated_blocks.erase(it);
        }
    }

public:
    std::vector<std::unique_ptr<DeviceWorkspaceAllocator>> device_allocator;

    void init(int device_count)
    {
        int size = static_cast<int>(device_allocator.size());
        if (size < device_count) {
            device_allocator.resize(device_count);
            for (const auto i : c10::irange(size, device_count)) {
                device_allocator[i] = std::make_unique<DeviceWorkspaceAllocator>();
            }
        }
    }

    void malloc(void** new_ptr, int device, size_t size)
    {
        void* old_ptr = device_allocator[device]->get_current_ptr();
        *new_ptr = static_cast<void*>(device_allocator[device]->malloc(size));

        // Free all cached blocks and try again.
        if ((*new_ptr) == nullptr) {
            empty_cache(true);
            c10_npu::NPUCachingAllocator::emptyCache(true);
            *new_ptr = static_cast<void*>(device_allocator[device]->malloc(size));
        }

        if ((*new_ptr) == nullptr) {
            int device = 0;
            NPU_CHECK_ERROR(c10_npu::GetDevice(&device));
            TORCH_CHECK(false,
                "NPU out of memory. NPUWorkingAllocator tried to allocate ",
                size,
                "bytes in NPU ", device, ". ", PTA_ERROR(ErrCode::MEMORY));
        }

        if (old_ptr != (*new_ptr)) {
            remove_allocated_block(old_ptr);
            add_allocated_block(*new_ptr, device);
        }
    }

    void empty_cache(bool check_error)
    {
        int count = static_cast<int>(device_allocator.size());
        for (int i = 0; i < count; i++) {
            device_allocator[i]->empty_cache(check_error);
        }
    }

    c10::DataPtr allocate(size_t size) const override
    {
        int device = 0;
        NPU_CHECK_ERROR(c10_npu::GetDevice(&device));
        void* dev_ptr = nullptr;
        void (*delete_func)(void*) = &local_raw_delete;

        if (c10_npu::option::OptionsManager::CheckForceUncached()) {
            delete_func = &uncached_delete;
            size_t alloc_size = size + 32;
            NPU_CHECK_ERROR(
                c10_npu::acl::AclrtMallocAlign32(&dev_ptr, alloc_size, aclrtMemMallocPolicy::ACL_MEM_MALLOC_HUGE_FIRST));
        } else {
            if (size != 0) {
                const_cast<NpuWorkspaceAllocator *>(this)->malloc(&dev_ptr, device, size);
            }
        }
        return {dev_ptr, dev_ptr, delete_func, c10::Device(c10::DeviceType::PrivateUse1, device)};
    }

    c10::DeleterFnPtr raw_deleter() const override
    {
        if (c10_npu::option::OptionsManager::CheckForceUncached()) {
            return &uncached_delete;
        } else {
            return &local_raw_delete;
        }
    }

}; // class NpuWorkspaceAllocator

NpuWorkspaceAllocator workspace_allocator;

c10::Allocator* get()
{
    return &workspace_allocator;
}

void init()
{
    uint32_t device_count = 0;
    NPU_CHECK_ERROR(aclrtGetDeviceCount(&device_count));
    workspace_allocator.init(device_count);
}

void emptyCache(bool check_error)
{
    workspace_allocator.empty_cache(check_error);
}

} // namespace NPUWorkspaceAllocator

namespace NPUFakeAllocator {

NpuFakeAllocator fake_allocator;

c10::Allocator* get()
{
    return &fake_allocator;
}

} // namespace NPUFakeAllocator
} // namespace c10_npu
