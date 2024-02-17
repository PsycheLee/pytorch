#ifndef __PLUGIN_NATIVE_NPU_UTILS_KERNEL_NPU_OUTPUT_SIZE__
#define __PLUGIN_NATIVE_NPU_UTILS_KERNEL_NPU_OUTPUT_SIZE__

#include <ATen/ATen.h>


namespace at_npu {
namespace native {
// npu tensor max size
const int SIZE = 8;

c10::SmallVector<int64_t, SIZE> array_to_small_vector(c10::IntArrayRef shape);
}  // namespace native
}  // namespace at_npu

#endif
