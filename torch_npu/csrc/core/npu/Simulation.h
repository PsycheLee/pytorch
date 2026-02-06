#pragma once

#include <cstddef>
#include <cstdint>

namespace c10_npu::simulation {

// Runtime switch: enabled when env SIMULATION_RUN is truthy (e.g. 1/true/on/yes).
bool IsEnabled() noexcept;

// Optional config via env:
// - SIMULATION_DEVICE_COUNT (default: 1)
// - SIMULATION_TOTAL_MEM_BYTES (default: 34359738368 = 32GiB, per device)
// - SIMULATION_SOC_NAME (default: "Ascend910B1")
uint32_t DeviceCount() noexcept;
size_t TotalMemBytesPerDevice() noexcept;
const char* SocName() noexcept;

struct MemoryStats {
  size_t current_reserved_bytes{0};
  size_t peak_reserved_bytes{0};
  size_t total_allocated_bytes{0};
  size_t total_freed_bytes{0};
  size_t outstanding_allocations{0};
};

MemoryStats GetMemoryStats(int device = 0) noexcept;
void ResetMemoryStats(int device = 0) noexcept;

// Simulated "device memory" reserve/free. These do NOT consume device memory.
// Implementation reserves virtual address space (mmap MAP_NORESERVE) and tracks stats.
int Malloc(void** devPtr, size_t size) noexcept; // returns aclError-compatible int
int Free(void* devPtr) noexcept;                 // returns aclError-compatible int
int GetMemInfo(size_t* free_bytes, size_t* total_bytes) noexcept; // returns aclError-compatible int

// Simulated memcpy. For device->host copies, dst is zero-filled for determinism.
int Memcpy(void* dst, size_t destMax, const void* src, size_t count, int kind) noexcept; // aclrtMemcpyKind-compatible

} // namespace c10_npu::simulation


