#include "NPUGraphsUtils.h"
#include "torch_npu/csrc/core/npu/sys_ctrl/npu_sys_ctrl.h"

#include <cstdint>

namespace c10_npu {
CaptureStatus currentStreamCaptureStatusMayInitCtx()
{
    if (!c10_npu::acl::IsCaptureSupported() || !c10_npu::NpuSysCtrl::GetInstance().GetInitFlag()) {
        return CaptureStatus::None;
    }

    aclmdlRICaptureStatus is_capturing{ACL_MODEL_RI_CAPTURE_STATUS_NONE};
    aclmdlRI model_ri;
    auto s = c10_npu::getCurrentNPUStream();
    NPU_CHECK_ERROR(
        c10_npu::acl::AclmdlRICaptureGetInfo(s.stream(false), &is_capturing, &model_ri));
    return CaptureStatus(is_capturing);
}

c10::optional<CaptureId_t> currentStreamCaptureIdMayInitCtx()
{
    if (!c10_npu::acl::IsCaptureSupported() || !c10_npu::NpuSysCtrl::GetInstance().GetInitFlag()) {
        return c10::nullopt;
    }

    aclmdlRICaptureStatus is_capturing{ACL_MODEL_RI_CAPTURE_STATUS_NONE};
    aclmdlRI model_ri{nullptr};
    auto s = c10_npu::getCurrentNPUStream();
    NPU_CHECK_ERROR(
        c10_npu::acl::AclmdlRICaptureGetInfo(s.stream(false), &is_capturing, &model_ri));
    if (is_capturing == ACL_MODEL_RI_CAPTURE_STATUS_NONE || model_ri == nullptr) {
        return c10::nullopt;
    }
    return static_cast<CaptureId_t>(reinterpret_cast<std::uintptr_t>(model_ri));
}

} // namespace c10_npu
