#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/sanitizer/NPUTrace.h"

namespace at_npu {
namespace native {

void NPUNativeFunctions::record_stream(at::Tensor& self, c10::Stream stream)
{
    struct c10::StreamData3 data = stream.pack3();
    auto npu_stream = c10_npu::NPUStream::unpack3(
        data.stream_id, data.device_index, data.device_type);
    
    // Add sanitizer trace point for record_stream
#ifndef BUILD_LIBTORCH
    const c10_npu::impl::PyCallbackTrigger *trigger = c10_npu::impl::NPUTrace::getTrace();
    if (C10_UNLIKELY(trigger)) {
        trigger->traceNpuRecordStream(
            reinterpret_cast<uintptr_t>(self.storage().data_ptr().get()),
            reinterpret_cast<uintptr_t>(npu_stream.stream(false)));
    }
#endif
    
    c10_npu::NPUCachingAllocator::recordStream(
        self.storage().data_ptr(),
        npu_stream);
}

} // namespace native
} // namespace at_npu
