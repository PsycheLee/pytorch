#include "third_party/hccl/inc/hccl/hccl_types.h"
namespace c10d_npu {

using hcclUniqueId = HcclRootInfo;
using HCCL_UNIQUE_ID_BYTES = HCCL_ROOT_INFO_BYTES;
struct AutoHcclGroup {
  AutoHcclGroup() {
    ;
  };
  ~AutoHcclGroup() noexcept(false) {
    ;
  };
};

}
