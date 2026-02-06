#include "torch_npu/csrc/core/npu/Simulation.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <string>

#include <sys/mman.h>
#include <unistd.h>

#include "third_party/acl/inc/acl/acl_rt.h"

namespace c10_npu::simulation {
namespace {

bool ParseBoolEnv(const char* v) noexcept {
  if (v == nullptr) {
    return false;
  }
  std::string s(v);
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
  return (s == "1" || s == "true" || s == "on" || s == "yes" || s == "y" || s == "enable" || s == "enabled");
}

uint32_t ParseU32Env(const char* v, uint32_t def) noexcept {
  if (v == nullptr || *v == '\0') {
    return def;
  }
  char* end = nullptr;
  unsigned long x = std::strtoul(v, &end, 10);
  if (end == v) {
    return def;
  }
  if (x > static_cast<unsigned long>(std::numeric_limits<uint32_t>::max())) {
    return def;
  }
  return static_cast<uint32_t>(x);
}

size_t ParseSizeTEnv(const char* v, size_t def) noexcept {
  if (v == nullptr || *v == '\0') {
    return def;
  }
  // Only accept raw bytes as integer for now to keep parsing strict/stable.
  char* end = nullptr;
  unsigned long long x = std::strtoull(v, &end, 10);
  if (end == v) {
    return def;
  }
  return static_cast<size_t>(x);
}

struct Config {
  bool enabled{false};
  uint32_t device_count{1};
  size_t total_mem_bytes_per_device{34359738368ULL}; // 32GiB
  // Must match an entry in c10_npu::socVersionMap (see NpuVariables.cpp).
  std::string soc_name{"Ascend910B1"};
};

const Config& GetConfig() noexcept {
  static const Config cfg = []() {
    Config c;
    c.enabled = ParseBoolEnv(std::getenv("SIMULATION_RUN"));
    c.device_count = ParseU32Env(std::getenv("SIMULATION_DEVICE_COUNT"), 1);
    c.total_mem_bytes_per_device =
        ParseSizeTEnv(std::getenv("SIMULATION_TOTAL_MEM_BYTES"), 34359738368ULL);
    if (const char* n = std::getenv("SIMULATION_SOC_NAME")) {
      if (*n != '\0') {
        c.soc_name = n;
      }
    }
    // Clamp to sane minimums.
    if (c.device_count == 0) {
      c.device_count = 1;
    }
    if (c.total_mem_bytes_per_device == 0) {
      c.total_mem_bytes_per_device = 1;
    }
    return c;
  }();
  return cfg;
}

struct State {
  std::mutex mu;
  // address -> size (page-aligned). Stored as uintptr for map ordering.
  std::map<uintptr_t, size_t> allocs;
  MemoryStats stats;
};

State& GetState() {
  static State s;
  return s;
}

size_t PageAlign(size_t n) noexcept {
  const long page = ::sysconf(_SC_PAGESIZE);
  const size_t p = page > 0 ? static_cast<size_t>(page) : 4096;
  return (n + p - 1) / p * p;
}

bool IsSimDevPtrNoLock(const State& s, const void* p) noexcept {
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

} // namespace

bool IsEnabled() noexcept {
  return GetConfig().enabled;
}

uint32_t DeviceCount() noexcept {
  return GetConfig().device_count;
}

size_t TotalMemBytesPerDevice() noexcept {
  return GetConfig().total_mem_bytes_per_device;
}

const char* SocName() noexcept {
  return GetConfig().soc_name.c_str();
}

MemoryStats GetMemoryStats(int /*device*/) noexcept {
  auto& s = GetState();
  std::lock_guard<std::mutex> g(s.mu);
  return s.stats;
}

void ResetMemoryStats(int /*device*/) noexcept {
  auto& s = GetState();
  std::lock_guard<std::mutex> g(s.mu);
  s.stats = MemoryStats{};
}

int GetMemInfo(size_t* free_bytes, size_t* total_bytes) noexcept {
  if (!IsEnabled()) {
    return ACL_ERROR_INVALID_PARAM;
  }
  const size_t total = TotalMemBytesPerDevice();
  size_t used = 0;
  {
    auto& s = GetState();
    std::lock_guard<std::mutex> g(s.mu);
    used = s.stats.current_reserved_bytes;
  }
  if (total_bytes) {
    *total_bytes = total;
  }
  if (free_bytes) {
    *free_bytes = (used >= total) ? 0 : (total - used);
  }
  return ACL_SUCCESS;
}

int Malloc(void** devPtr, size_t size) noexcept {
  if (!IsEnabled() || devPtr == nullptr) {
    return ACL_ERROR_INVALID_PARAM;
  }
  if (size == 0) {
    *devPtr = nullptr;
    return ACL_SUCCESS;
  }

  const size_t aligned = PageAlign(size);
  size_t free_b = 0;
  size_t total_b = 0;
  (void)GetMemInfo(&free_b, &total_b);
  if (aligned > free_b) {
    return ACL_ERROR_RT_MEMORY_ALLOCATION;
  }

  void* p = ::mmap(nullptr, aligned, PROT_NONE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) {
    *devPtr = nullptr;
    return ACL_ERROR_RT_MEMORY_ALLOCATION;
  }

  auto& s = GetState();
  {
    std::lock_guard<std::mutex> g(s.mu);
    s.allocs.emplace(reinterpret_cast<uintptr_t>(p), aligned);
    s.stats.current_reserved_bytes += aligned;
    s.stats.total_allocated_bytes += aligned;
    s.stats.outstanding_allocations += 1;
    s.stats.peak_reserved_bytes = std::max(s.stats.peak_reserved_bytes, s.stats.current_reserved_bytes);
  }
  *devPtr = p;
  return ACL_SUCCESS;
}

int Free(void* devPtr) noexcept {
  if (!IsEnabled()) {
    return ACL_ERROR_INVALID_PARAM;
  }
  if (devPtr == nullptr) {
    return ACL_SUCCESS;
  }

  size_t sz = 0;
  {
    auto& s = GetState();
    std::lock_guard<std::mutex> g(s.mu);
    auto it = s.allocs.find(reinterpret_cast<uintptr_t>(devPtr));
    if (it == s.allocs.end()) {
      // Unknown pointer: treat as invalid in simulation mode.
      return ACL_ERROR_INVALID_PARAM;
    }
    sz = it->second;
    s.allocs.erase(it);
    s.stats.current_reserved_bytes -= sz;
    s.stats.total_freed_bytes += sz;
    if (s.stats.outstanding_allocations > 0) {
      s.stats.outstanding_allocations -= 1;
    }
  }

  (void)::munmap(devPtr, sz);
  return ACL_SUCCESS;
}

int Memcpy(void* dst, size_t /*destMax*/, const void* src, size_t count, int /*kind*/) noexcept {
  if (!IsEnabled()) {
    return ACL_ERROR_INVALID_PARAM;
  }
  if (count == 0) {
    return ACL_SUCCESS;
  }
  if (dst == nullptr || src == nullptr) {
    return ACL_ERROR_INVALID_PARAM;
  }

  auto& s = GetState();
  bool dst_is_dev = false;
  bool src_is_dev = false;
  {
    std::lock_guard<std::mutex> g(s.mu);
    dst_is_dev = IsSimDevPtrNoLock(s, dst);
    src_is_dev = IsSimDevPtrNoLock(s, src);
  }

  // We never touch simulated device memory to avoid paging/commit.
  if (dst_is_dev) {
    return ACL_SUCCESS;
  }
  if (src_is_dev) {
    // Deterministic: reading from simulated device yields zeros.
    std::memset(dst, 0, count);
    return ACL_SUCCESS;
  }

  // Host-to-host fallback (should be rare in this path).
  std::memcpy(dst, src, count);
  return ACL_SUCCESS;
}

} // namespace c10_npu::simulation


