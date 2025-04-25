#pragma once

#include "third_party/dcmi/inc/dcmi_interface_api.h"

namespace c10_npu {
namespace dcmi {

int DcmiGetAffinityCpuInfoByDeviceId(int card_id, int device_id, char *affinity_cpu, int *length);

}

}