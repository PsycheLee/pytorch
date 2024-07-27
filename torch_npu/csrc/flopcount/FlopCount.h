#ifndef FLOP_COUNT_H
#define FLOP_COUNT_H

#include "torch_npu/csrc/flopcount/FlopCountImpl.h"

#define FLOP_COUNT(flopcount_func, ...) \
do { \
    FlopCountImpl& countImpl = FlopCountImpl::GetInstance(); \
    if (countImpl.isEnabled) { \
        int64_t flops = flopcount_func(__VA_ARGS__); \
        countImpl.traversedCount += flops; \
        if (!countImpl.isPaused) { \
            countImpl.recordedCount += flops; \
        } \
    } \
} while (0)

#endif
