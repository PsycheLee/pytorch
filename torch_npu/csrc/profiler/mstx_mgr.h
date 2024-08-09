#pragma once

#include <atomic>
#include <mutex>
#include <unordered_map>
#include "torch_npu/csrc/framework/interface/MstxInterface.h"
#include "torch_npu/csrc/toolkit/profiler/common/singleton.h"
#include "torch_npu/csrc/npu/Stream.h"

namespace torch_npu {
namespace profiler {
typedef enum tagMarkResult {
    MARK_SUCCESS = 0          /**< success */
} markResult_t;

class MstxMgr : public torch_npu::toolkit::profiler::Singleton<MstxMgr> {
friend class torch_npu::toolkit::profiler::Singleton<MstxMgr>;
public:
    void Mark(const std::string &message, const THNPStream* stream);
    mstxRangeId RangeStart(const std::string &message, const THNPStream* stream);
    void RangeEnd(mstxRangeId rangeId);

private:
    MstxMgr();
    explicit MstxMgr(const MstxMgr &obj) = delete;
    MstxMgr& operator=(const MstxMgr &obj) = delete;
    explicit MstxMgr(MstxMgr &&obj) = delete;
    MstxMgr& operator=(MstxMgr &&obj) = delete;

private:
    std::atomic<uint64_t> rangeId_{1};
};

}
} // namespace torch_npu
