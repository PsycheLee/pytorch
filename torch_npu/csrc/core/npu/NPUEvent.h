#pragma once

#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUMacros.h"
#include "third_party/acl/inc/acl/acl.h"
#include <cstdint>
#include <utility>

namespace c10_npu {
/*
* NPUEvents are movable not copyable wrappers around NPU's events.
*
* NPUEvents are constructed lazily when first recorded unless it is
* reconstructed from a aclrtIpcEventHandle. The event has a device, and this
* device is acquired from the first recording stream. However, if reconstructed
* from a handle, the device should be explicitly specified; or if ipc_handle() is
* called before the event is ever recorded, it will use the current device.
* Later streams that record the event must match this device.
*/
struct C10_NPU_API NPUEvent {
    // Constructors
    // Default value for `flags` is specified below
    NPUEvent();
    NPUEvent(unsigned int flags) : flags_(flags) {}
    NPUEvent(c10::DeviceIndex device_index, const aclrtIpcEventHandle* handle);

    ~NPUEvent();

    NPUEvent(const NPUEvent&) = delete;
    NPUEvent& operator=(const NPUEvent&) = delete;

    NPUEvent(NPUEvent&& other);
    NPUEvent& operator=(NPUEvent&& other);

    operator aclrtEvent() const { return event(); }

    // aclrtEvent do not support Less than operator until now

    c10::optional<at::Device> device() const
    {
        if (is_created_) {
            return at::Device(c10::DeviceType::PrivateUse1, device_index_);
        } else {
            return {};
        }
    }

    bool isCreated() const { return is_created_; }
    c10::DeviceIndex device_index() const { return device_index_; }
    aclrtEvent event() const { return event_; }

    bool query() const;
    void record();
    void recordOnce(const NPUStream& stream);
    void record(const NPUStream& stream);
    void block(const NPUStream& stream);
    float elapsed_time(const NPUEvent& other) const;
    uint64_t recorded_time() const;
    void synchronize() const;
    void reset(const NPUStream& stream) const;
    void ipc_handle(aclrtIpcEventHandle * handle);

private:
    unsigned int flags_;
    bool is_created_ = false;
    bool was_recorded_ = false;
    c10::DeviceIndex device_index_ = -1;
    aclrtEvent event_ = nullptr;

    void createEvent(c10::DeviceIndex device_index);
    void moveHelper(NPUEvent&& other);
};

#if 0
using NPUEventPtr =
    std::unique_ptr<NPUEvent, std::function<void(NPUEvent*)>>;

class EventPool {
 public:
  EventPool() : pools_(c10_npu::device_count()) {}

  NPUEventPtr get(const DeviceIndex device) {
    // If the device is invalid, return a default event and no pooling
    if (device < 0 || device >= (DeviceIndex)pools_.size()) {
      auto deleter = [](NPUEvent* event) {
        delete event;
      };
      return NPUEventPtr(
        std::make_unique<NPUEvent>(ACL_EVENT_CAPTURE_STREAM_PROGRESS).release(), deleter);
    }

    auto& pool = pools_[device];

    // Create a destructor that returns the event to the appropriate device pool
    auto destructor = [&pool](NPUEvent* event) noexcept {
      if (event != nullptr) {
        std::lock_guard<std::mutex> lock(pool.mutex_);
        pool.event_pool_.emplace_back(event);
      }
    };

    {
      std::lock_guard<std::mutex> lock(pool.mutex_);
      if (!pool.event_pool_.empty()) {
        auto event = std::move(pool.event_pool_.back());
        pool.event_pool_.pop_back();
        return NPUEventPtr(event.release(), destructor);
      }
    }

    return NPUEventPtr(
        std::make_unique<NPUEvent>(ACL_EVENT_CAPTURE_STREAM_PROGRESS).release(),
        destructor);
  }

  void empty_cache() {
    for (auto& pool : pools_) {
      std::lock_guard<std::mutex> lock(pool.mutex_);
      pool.event_pool_.clear();
    }
  }

  void init_num_events(const size_t num_events) {
    for (DeviceIndex device_idx = 0; device_idx < c10_npu::device_count(); ++device_idx) {
        NPUGuard device_guard(device_idx);
        std::vector<NPUEventPtr> temp_events;
        temp_events.reserve(num_events);
        for (size_t i = 0; i < num_events; ++i) {
          auto event = get(device_idx);
          // Record the event to ensure it's properly initialized
          event->record();
          temp_events.emplace_back(std::move(event));
        }
        // Events will be returned to pool when temp_events is destroyed
    }
  }

 private:
  struct alignas(64) PerDevicePool {
    alignas(64) std::mutex mutex_;
    std::vector<std::unique_ptr<NPUEvent>> event_pool_;
  };

  std::vector<PerDevicePool> pools_;
};
#endif
} // namespace c10_npu
