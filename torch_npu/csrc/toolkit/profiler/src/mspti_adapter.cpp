#include "torch_npu/csrc/toolkit/profiler/inc/mspti_adapter.h"

#include "mspti/mspti.h"
#include "mstx/ms_tools_ext.h"
#include "acl/acl_rt.h"

#include <atomic>
#include <iostream>
#include <stdint.h>

namespace torch_npu {
namespace toolkit {
namespace profiler {

msptiSubscriberHandle g_client{nullptr};
std::atomic<uint64_t> g_totalApi{0};
std::atomic<uint64_t> g_totalKernel{0};
std::atomic<uint64_t> g_totalMarker{0};

void UserBufferRequest(uint8_t **buffer, size_t *size, size_t *maxNumRecords) {
    constexpr uint32_t SIZE = 5 * 1024 * 1024;
    uint8_t *pBuffer = (uint8_t*)malloc(SIZE);
    *buffer = pBuffer;
    *size = SIZE;
    *maxNumRecords = 0;
}

static void ShowApiInfo(msptiActivityApi* api) {
    if (api == nullptr) {
        printf("Api nullptr\n");
        return;
    }
    g_totalApi++;
}

static void ShowKernelInfo(msptiActivityKernel* kernel) {
    if (kernel == nullptr) {
        printf("Kernel nullptr\n");
        return;
    }
    g_totalKernel++;
}

static void ShowMarkerInfo(msptiActivityMarker* marker) {
    if (marker == nullptr) {
        printf("Marker nullptr\n");
        return;
    }
    g_totalMarker++;
}

void UserBufferComplete(uint8_t *buffer, size_t size, size_t validSize) {
    if (validSize > 0) {
        msptiActivity *pRecord = nullptr;
        msptiResult status = MSPTI_SUCCESS;
        do {
            status = msptiActivityGetNextRecord(buffer, validSize, &pRecord);
            if (status == MSPTI_SUCCESS) {
                if (pRecord->kind == MSPTI_ACTIVITY_KIND_API) {
                    msptiActivityApi* api = reinterpret_cast<msptiActivityApi*>(pRecord);
                    ShowApiInfo(api);
                } else if (pRecord->kind == MSPTI_ACTIVITY_KIND_KERNEL) {
                    msptiActivityKernel* kernel = reinterpret_cast<msptiActivityKernel*>(pRecord);
                    ShowKernelInfo(kernel);
                } else if (pRecord->kind == MSPTI_ACTIVITY_KIND_MARKER) {
                    msptiActivityMarker* marker = reinterpret_cast<msptiActivityMarker*>(pRecord);
                    ShowMarkerInfo(marker);
                }
            } else if (status == MSPTI_ERROR_MAX_LIMIT_REACHED) {
                break;
            }
        } while (1);
    }
}

void UserCallback(void* pUserData, msptiCallbackDomain domain, msptiCallbackId id, const msptiCallbackData* pCallbackInfo) {
    thread_local uint64_t markId = 0;
    if (pCallbackInfo->callbackSite == MSPTI_API_ENTER) {
        mstxMarkA("start", nullptr);
        markId = mstxRangeStartA("Range start", nullptr);
    } else if (pCallbackInfo->callbackSite == MSPTI_API_EXIT) {
        mstxMarkA("end", nullptr);
        mstxRangeEnd(markId);
    }
}

void MsptiEnable() {
    msptiSubscribe(&g_client, UserCallback, nullptr);
    msptiEnableCallback(1, g_client, MSPTI_CB_DOMAIN_RUNTIME, MSPTI_CBID_RUNTIME_MALLOC);
    msptiEnableCallback(1, g_client, MSPTI_CB_DOMAIN_RUNTIME, MSPTI_CBID_RUNTIME_FREE);
    msptiEnableCallback(1, g_client, MSPTI_CB_DOMAIN_RUNTIME, MSPTI_CBID_RUNTIME_LAUNCH);
    msptiEnableCallback(1, g_client, MSPTI_CB_DOMAIN_RUNTIME, MSPTI_CBID_RUNTIME_FFTS_LAUNCH);
    msptiActivityRegisterCallbacks(UserBufferRequest, UserBufferComplete);
    msptiActivityEnable(MSPTI_ACTIVITY_KIND_MARKER);
    msptiActivityEnable(MSPTI_ACTIVITY_KIND_API);
    msptiActivityEnable(MSPTI_ACTIVITY_KIND_KERNEL);
}

void MsptiDisable() {
    msptiEnableCallback(0, g_client, MSPTI_CB_DOMAIN_RUNTIME, MSPTI_CBID_RUNTIME_MALLOC);
    msptiEnableCallback(0, g_client, MSPTI_CB_DOMAIN_RUNTIME, MSPTI_CBID_RUNTIME_FREE);
    msptiEnableCallback(0, g_client, MSPTI_CB_DOMAIN_RUNTIME, MSPTI_CBID_RUNTIME_LAUNCH);
    msptiEnableCallback(0, g_client, MSPTI_CB_DOMAIN_RUNTIME, MSPTI_CBID_RUNTIME_FFTS_LAUNCH);
    msptiActivityDisable(MSPTI_ACTIVITY_KIND_MARKER);
    msptiActivityDisable(MSPTI_ACTIVITY_KIND_API);
    msptiActivityDisable(MSPTI_ACTIVITY_KIND_KERNEL);
    msptiActivityFlushAll(1);
    msptiUnsubscribe(g_client);
    int32_t deviceId = 0;
    aclrtGetDevice(&deviceId);
    printf("[Total] device: %d, api: %lu, kernel: %lu, marker: %lu\n", deviceId, g_totalApi.load(), g_totalKernel.load(), g_totalMarker.load());
}

}
}
}