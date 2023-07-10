#pragma once

#include <cstddef>

namespace c10_npu {
namespace NPUCachingAllocator {
namespace {
struct Block;
}
class BlockWrapper {
 public:
  BlockWrapper(const BlockWrapper&) = delete;
  BlockWrapper& operator=(const BlockWrapper&) = delete;
  BlockWrapper(BlockWrapper&& other) = delete;
  BlockWrapper& operator=(BlockWrapper&& other) = delete;
  // get device ptr
  void *ptr();
  // get block size
  size_t size();
  static BlockWrapper* MallocBlock(size_t size, void *stream, int device = -1);
  static void FreeBlock(BlockWrapper *block_wrapper);
};

static_assert(std::is_standard_layout<BlockWrapper>::value, "BlockWrapper must be standard layout");
} // namespace NPUCachingAllocator
} // namespace c10_npu
