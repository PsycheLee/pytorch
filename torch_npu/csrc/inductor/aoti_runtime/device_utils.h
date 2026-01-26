#pragma once

#if defined(USE_NPU)

#include "third_party/acl/inc/acl/acl_base.h"
#include "third_party/acl/inc/acl/acl_rt.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

#include <sys/mman.h>
#include <unistd.h>

typedef void* NPUdeviceptr;

typedef void* NPUfunction;

#define AOTI_RUNTIME_DEVICE_CHECK(EXPR)                                                                                \
    do {                                                                                                               \
        const aclError code = EXPR;                                                                                    \
        if (code != ACL_SUCCESS) {                                                                                     \
            throw std::runtime_error(std::string("NPU error core: ") + std::to_string(code) + std::string(" ") +       \
                                     std::string(__FILE__) + std::string(":") + std::to_string(__LINE__));             \
        }                                                                                                              \
    } while (0)

namespace torch::aot_inductor {

using DeviceStreamType = aclrtStream;

namespace npu_sim {
inline bool IsEnabled() {
    const char* v = std::getenv("SIMULATION_RUN");
    if (!v) {
        return false;
    }
    std::string s(v);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return (s == "1" || s == "true" || s == "on" || s == "yes" || s == "y" || s == "enable" || s == "enabled");
}

inline int32_t& SimDevice() {
    static thread_local int32_t d = 0;
    return d;
}

inline aclError GetDevice(int32_t* device) {
    if (!IsEnabled()) {
        return ::aclrtGetDevice(device);
    }
    if (!device) {
        return ACL_ERROR_INVALID_PARAM;
    }
    *device = SimDevice();
    return ACL_SUCCESS;
}

inline aclError SetDevice(int32_t device) {
    if (!IsEnabled()) {
        return ::aclrtSetDevice(device);
    }
    SimDevice() = device;
    return ACL_SUCCESS;
}

struct State {
    std::mutex mu;
    std::map<uintptr_t, size_t> allocs;
};

inline State& GetState() {
    static State s;
    return s;
}

inline size_t PageAlign(size_t n) {
    const long page = ::sysconf(_SC_PAGESIZE);
    const size_t p = page > 0 ? static_cast<size_t>(page) : 4096;
    return (n + p - 1) / p * p;
}

inline bool IsDevPtrNoLock(const State& s, const void* p) {
    if (p == nullptr || s.allocs.empty()) {
        return false;
    }
    const uintptr_t x = reinterpret_cast<uintptr_t>(p);
    auto it = s.allocs.upper_bound(x);
    if (it == s.allocs.begin()) {
        return false;
    }
    --it;
    const uintptr_t base = it->first;
    const size_t sz = it->second;
    return x >= base && (x - base) < sz;
}

inline aclError Malloc(void** devPtr, size_t size, aclrtMemMallocPolicy policy) {
    if (!IsEnabled()) {
        return ::aclrtMalloc(devPtr, size, policy);
    }
    (void)policy;
    if (!devPtr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (size == 0) {
        *devPtr = nullptr;
        return ACL_SUCCESS;
    }
    const size_t aligned = PageAlign(size);
    void* p = ::mmap(nullptr, aligned, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        *devPtr = nullptr;
        return ACL_ERROR_RT_MEMORY_ALLOCATION;
    }
    auto& st = GetState();
    {
        std::lock_guard<std::mutex> g(st.mu);
        st.allocs.emplace(reinterpret_cast<uintptr_t>(p), aligned);
    }
    *devPtr = p;
    return ACL_SUCCESS;
}

inline aclError Free(void* devPtr) {
    if (!IsEnabled()) {
        return ::aclrtFree(devPtr);
    }
    if (devPtr == nullptr) {
        return ACL_SUCCESS;
    }
    size_t sz = 0;
    auto& st = GetState();
    {
        std::lock_guard<std::mutex> g(st.mu);
        auto it = st.allocs.find(reinterpret_cast<uintptr_t>(devPtr));
        if (it == st.allocs.end()) {
            return ACL_ERROR_INVALID_PARAM;
        }
        sz = it->second;
        st.allocs.erase(it);
    }
    (void)::munmap(devPtr, sz);
    return ACL_SUCCESS;
}

inline aclError Memcpy(void* dst, size_t destMax, const void* src, size_t count, aclrtMemcpyKind kind) {
    if (!IsEnabled()) {
        return ::aclrtMemcpy(dst, destMax, src, count, kind);
    }
    (void)destMax;
    (void)kind;
    if (count == 0) {
        return ACL_SUCCESS;
    }
    if (!dst || !src) {
        return ACL_ERROR_INVALID_PARAM;
    }
    auto& st = GetState();
    bool dst_is_dev = false;
    bool src_is_dev = false;
    {
        std::lock_guard<std::mutex> g(st.mu);
        dst_is_dev = IsDevPtrNoLock(st, dst);
        src_is_dev = IsDevPtrNoLock(st, src);
    }
    if (dst_is_dev) {
        return ACL_SUCCESS;
    }
    if (src_is_dev) {
        std::memset(dst, 0, count);
        return ACL_SUCCESS;
    }
    std::memcpy(dst, src, count);
    return ACL_SUCCESS;
}
} // namespace npu_sim

} // namespace torch::aot_inductor

#else

#define AOTI_RUNTIME_DEVICE_CHECK(EXPR)                                                                                \
    bool ok = EXPR;                                                                                                    \
    if (!ok) {                                                                                                         \
        throw std::runtime_error("CPU runtime error");                                                                 \
    }

namespace torch::aot_inductor {

using DeviceStreamType = void*;

} // namespace torch::aot_inductor

#endif // USE_NPU
