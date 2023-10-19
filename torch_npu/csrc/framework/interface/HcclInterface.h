#include "third_party/hccl/inc/hccl/hccl.h"

namespace at_npu {
namespace native {

/**
 * @ingroup AscendCL
 * @brief set hccl config option value
 *
 * @param config [IN]      hccl set config type
 * @param configValue [IN]   hccl set config value
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
extern HcclResult HcclSetConfigFace(HcclConfig config, HcclConfigValue configValue);

} // namespace native
} // namespace at_npu
