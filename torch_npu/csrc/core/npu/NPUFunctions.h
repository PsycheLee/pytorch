#pragma once

// This header provides C++ wrappers around commonly used CUDA API functions.
// The benefit of using C++ here is that we can raise an exception in the
// event of an error, rather than explicitly pass around error codes.  This
// leads to more natural APIs.
//
// The naming convention used here matches the naming convention of torch.cuda

#include <c10/core/Device.h>
#include <c10/macros/Macros.h>

#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/core/npu/npu_log.h"
#include <third_party/acl/inc/acl/acl.h>

namespace c10_npu {

inline c10::DeviceIndex device_count() noexcept {
  unsigned int count = 1;
  // NB: In the past, we were inconsistent about whether or not this reported
  // an error if there were driver problems are not.  Based on experience
  // interacting with users, it seems that people basically ~never want this
  // function to fail; it should just return zero if things are not working.
  // Oblige them.
  aclError error = aclrtGetDeviceCount(&count);
  if (error != ACL_ERROR_NONE) {
    // Clear out the error state, so we don't spuriously trigger someone else.
    // (This shouldn't really matter, since we won't be running very much CUDA
    // code in this regime.)
    ASCEND_LOGE("get device count of NPU failed");
    return 0;
  }
  return static_cast<c10::DeviceIndex>(count);
}

inline c10::DeviceIndex current_device() {
  int cur_device = 0;
  NPU_CHECK_ERROR(aclrtGetDevice(&cur_device));
  return static_cast<c10::DeviceIndex>(cur_device);
}

inline void set_device(c10::DeviceIndex device) {
}

inline bool can_device_access_peer(c10::DeviceIndex device_id, c10::DeviceIndex peer_device_id) {
  int32_t can_access_peer = 0;
  c10::DeviceIndex num_npus = c10_npu::device_count();
  TORCH_CHECK(device_id >= 0 && device_id < num_npus);
  TORCH_CHECK(peer_device_id >= 0 && peer_device_id < num_npus);
  // To maintain consistency with cuda, returns false when deviceid and peerdeviceid are equal.
  if (device_id == peer_device_id) {
    return false;
  }
  NPU_CHECK_ERROR(aclrtDeviceCanAccessPeer(&can_access_peer, device_id, peer_device_id));
  return can_access_peer != 0;
}

} // namespace c10_npu
