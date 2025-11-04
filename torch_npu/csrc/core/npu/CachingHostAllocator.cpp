#include <ATen/DeviceGuard.h>
#include <c10/core/thread_pool.h>
#include <future>

#include <c10/core/DeviceGuard.h>
#include <c10/util/llvmMathExtras.h>
#include "torch_npu/csrc/core/npu/npu_log.h"
#include <c10/util/Logging.h>
#include "torch_npu/csrc/core/npu/sys_ctrl/npu_sys_ctrl.h"
#include "torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.h"
#include "torch_npu/csrc/core/npu/interface/AclInterface.h"
#include "torch_npu/csrc/core/npu/register/OptionsManager.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"

#ifndef BUILD_LIBTORCH
#include <Python.h>
#endif

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "torch_npu/csrc/core/npu/CachingHostAllocator.h"
#include "torch_npu/csrc/core/npu/NPUEvent.h"

#include <ATen/core/CachingHostAllocator.h>

using Block = at::HostBlock<c10_npu::NPUStream>;

namespace at_npu::native {

void innerIniteNPU() {
    // static std::once_flag once;
    // std::call_once(once, []() {
    //     c10_npu::NpuSysCtrl::SysStatus status =
    //         c10_npu::NpuSysCtrl::GetInstance().Initialize();
    //     if (status != c10_npu::NpuSysCtrl::SysStatus::INIT_SUCC) {
    //         ASCEND_LOGE("Npu init fail.");
    //     }
    // });
    C10_LOG_API_USAGE_ONCE("aten.init.npu");
    c10_npu::NpuSysCtrl::SysStatus status =
        c10_npu::NpuSysCtrl::GetInstance().Initialize();
    if (status != c10_npu::NpuSysCtrl::SysStatus::INIT_SUCC) {
        ASCEND_LOGE("Npu init fail.");
    }
}

namespace {

class EventPool {
public:
    using Event = std::unique_ptr<
        c10_npu::NPUEvent,
        std::function<void(c10_npu::NPUEvent*)>>;
    EventPool() : pools_(c10_npu::device_count()) {}

    Event get(at::DeviceIndex device) {
        TORCH_INTERNAL_ASSERT(0 <= device, PTA_ERROR(ErrCode::PARAM));
        TORCH_INTERNAL_ASSERT(device < static_cast<at::DeviceIndex>(pools_.size()), PTA_ERROR(ErrCode::PARAM));
        auto& pool = pools_[device];
        auto destructor = [&pool](c10_npu::NPUEvent* event) {
        std::lock_guard<std::mutex> g(pool.mutex_);
        pool.event_pool_.push_back(std::unique_ptr<c10_npu::NPUEvent>(event));
    };

    // Try to acquire an event from the per-device pool.
    {
        std::lock_guard<std::mutex> g(pool.mutex_);
        if (!pool.event_pool_.empty()) {
            auto* event = pool.event_pool_.back().release();
            pool.event_pool_.pop_back();
            return Event(event, destructor);
        }
    }
    // otherwise, allocate a new event that will be returned to the pool on
    // destruction.
    return Event(
        std::make_unique<at::cuda::CUDAEvent>(ACL_EVENT_CAPTURE_STREAM_PROGRESS).release(),
        destructor);
    }

    void empty_cache() {
        for (auto& pool : pools_) {
            std::lock_guard<std::mutex> g(pool.mutex_);
            pool.event_pool_.clear();
        }
    }

private:
    struct PerDevicePool {
        alignas(64) std::mutex mutex_;
        std::vector<std::unique_ptr<c10_npu::NPUEvent>> event_pool_;
    };
    std::vector<PerDevicePool> pools_;
};

struct NPUCachingHostAllocatorImpl
    : public at::CachingHostAllocatorImpl<c10_npu::NPUStream, EventPool::Event> 
{
private:
    void allocate_host_memory(size_t size, void**ptr) override {
        if (get_reserved_segment().initialized()) {
            *ptr = get_reserved_segment().allocate(size);
            if (*ptr != nullptr) {
                return;
            }
        }
        allocate_host_memory_slowpath(size, ptr);
    }

    void allocate_host_memory_slowpath(size_t size, void** ptr) {

        // note : we do not need innerInitNPU here
        if (c10_npu::GetLocalDevice() < 0) {
            c10_npu::SetCurrentDevice();
        }
        
        auto start = std::chrono::steady_clock::now();
        aclError err = aclrtMallocHost(ptr, size);
        if (err != ACL_ERROR_NONE) {
            CHECK_AND_THROW_ERROR_WITH_SPECIFIC_MESSAGE(err);
        }
        auto end = std::chrono::steady_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        {
            std::lock_guard<std::mutex> g(stats_.timing_mutex_);
            stats_.host_alloc_time.increase(duration.count());
        }
    }

    void free_block(Block* block) override {
        if (get_reserve_segment().initialized()) {
            if (get_reserve_segment().owns(block->ptr_)) {
                return;
            }
        }

        free_block_slowpath(block);
    }

    void free_block_slowpath(Block* block) {
        auto start = std::chrono::steady_clock::now();
        void* ptr = block->ptr_;
        aclError err = aclrtFreeHost(block->ptr_);
        if (err != ACL_ERROR_NONE) {
            CHECK_AND_THROW_ERROR_WITH_SPECIFIC_MESSAGE(err);
        }
        auto end = std::chrono::steady_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        {
            std::lock_guard<std::mutex> g(stats_.timing_mutex_);
            stats_.host_free_time.increase(duration.count());
        }

    }

    void record_stream(
        std::optional<std::vector<EventPool::Event>>& events,
        c10_npu::NPUStream stream) override {
        auto event = create_event_internal(stream.device_index());
        event->record(stream);
        events->push_back(std::move(event));
    }

    bool query_event(EventPool::Event& event) override {
        aclrtEventRecordedStatus status = {};
        aclError err = aclrtEventQuery(*event, &status);
        if (err == ACL_EVENT_RECORDED_STATUS_NOT_READY) {
            return false;
        }
        return true;
    }

    EventPool::Event create_event_internal(at::DeviceIndex idx) override {
        static auto* event_pool = new EventPool();
        return event_pool_.get(idx);
    }

    at::PinnedReservedSegment& get_reserved_segment() {
        static auto reserve_segment = [&]() {
            if (true) { // add the config later
                void *ptr;
                size_t sz = 8 * 1024 * 1024; // 8MB for example
                allocate_host_memory_slowpath(sz, &ptr);
                return at::PinnedReservedSegment(ptr, sz);
            } else {
                return at::PinnedReservedSegment();
            }
        }();
        return reserve_segment;
    }
}; //struct end

DECLARE_HOST_ALLOCATOR(
    NPUCachingHostAllocator,
    NPUCachingHostAllocatorImpl,
    raw_local_deleter,
    caching_host_allocator
)

REGISTER_HOST_ALLOCATOR(
    at::kPrivateUse1,
    &caching_host_allocator
)

} // namespace anonymous
} // namespace at_npu::native