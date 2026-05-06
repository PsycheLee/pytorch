#ifndef THNP_GETAFFINITY_INC
#define THNP_GETAFFINITY_INC
#include <string>
#include <vector>

namespace c10_npu {
CoreIdList GetAffinityCores(int card_id);
}
#endif