#include "torch_npu/csrc/profiler/mstx_mgr.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/framework/interface/MstxInterface.h"
#include "torch_npu/csrc/core/npu/npu_log.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/profiler/profiler_mgr.h"
#include "torch_npu/csrc/toolkit/profiler/common/utils.h"

#include <cstdlib>
#include <sstream>
#include <vector>
#include <map>

namespace torch_npu {
namespace profiler {

static std::vector<unsigned long long> hcclCnts(11);
static std::vector<unsigned long long> hcclSetCnts(11);
static std::map<std::string, int> hcclTypes = {
    {"Allreduce", 0}, {"BatchSendRecv", 1}, {"Broadcast", 2},
    {"Reduce", 3}, {"AllGather", 4}, {"ReduceScatter", 5},
    {"Scatter", 6}, {"Send", 7}, {"Recv", 8}, {"AlltoAll", 9},
    {"AlltoAllV", 10},
};
static int stepId = 0;

const static std::map<HcclDataType, std::string> DATA_TYPES = {
    {HCCL_DATA_TYPE_INT8, "int8"},
    {HCCL_DATA_TYPE_INT16, "int16"},
    {HCCL_DATA_TYPE_INT32, "int32"},
    {HCCL_DATA_TYPE_FP16, "fp16"},
    {HCCL_DATA_TYPE_FP32, "fp32"},
    {HCCL_DATA_TYPE_INT64, "int64"},
    {HCCL_DATA_TYPE_UINT64, "uint64"},
    {HCCL_DATA_TYPE_UINT8, "uint8"},
    {HCCL_DATA_TYPE_UINT16, "uint16"},
    {HCCL_DATA_TYPE_UINT32, "uint32"},
    {HCCL_DATA_TYPE_FP64, "fp64"},
    {HCCL_DATA_TYPE_BFP16, "bfp16"}
};

static std::vector<std::string> hcclOpNames = {
    "HcclAllreduce", "HcclBatchSendRecv", "HcclBroadcast",
    "HcclReduce", "HcclAllGather", "HcclReduceScatter", "HcclScatter",
    "HcclSend", "HcclRecv", "HcclAlltoAll", "HcclAlltoAllV",
};

static std::map<HcclComm, std::vector<unsigned long long>> hcclCommCnts;

static std::vector<std::string> Split(const std::string& input, char delimiter)
{
    std::vector<std::string> result;
    size_t start = 0;
    size_t end = input.find(delimiter);

    while (end != std::string::npos) {
        result.push_back(input.substr(start, end - start));
        start = end + 1;
        end = input.find(delimiter, start);
    }

    if (start < input.length()) {
        result.push_back(input.substr(start));
    }

    return result;
}

MstxMgr::MstxMgr()
{
    SetHcclDataMaxCnt();
}

std::string MstxMgr::getMstxHcclMsg(uint64_t dataCnt, HcclDataType dataType, HcclComm comm, int type)
{
    static std::map<HcclComm, std::string> commNames;
    std::string hccl_message_str = "comm:" + hcclOpNames[type] + ",";
    auto nameIter = commNames.find(comm);
    if (nameIter == commNames.end()) {
        char commName[MAX_GROUP_NAME_LEN];
        at_npu::hccl::HcclGetCommNameFace(comm, commName);
        std::string name(commName);
        commNames.insert({comm, name});
        hccl_message_str += name;
    } else {
        hccl_message_str += nameIter->second;
    }
    hccl_message_str += ",";
    std::string data_type_str = "na";
    auto iter = DATA_TYPES.find(dataType);
    if (iter != DATA_TYPES.end()) {
        data_type_str = iter->second;
    }
    hccl_message_str = hccl_message_str + data_type_str + "," + std::to_string(dataCnt);
    return hccl_message_str;
}


void MstxMgr::SetHcclDataMaxCnt()
{
    char* envVal = std::getenv("PROF_MSTX_HCCL_CONFIG");
    if (envVal == nullptr) {
        return;
    }
    hcclCntSet_ = true;
    std::string config(envVal);
    auto result = Split(config, ';');
    for (size_t i = 0; i < result.size(); i++) {
        auto set = Split(result[i], ':');
        if (set.size() != 2) {
            continue;
        }
        if (set[0] == "all") {
            for (size_t j = 0; j < hcclCnts.size(); j++) {
                hcclCnts[j] = strtoull(set[1].c_str(), nullptr, 10);
            }
            continue;
        }
        hcclCnts[hcclTypes[set[0]]] = strtoull(set[1].c_str(), nullptr, 10);
    }
    hcclSetCnts.assign(hcclCnts.begin(), hcclCnts.end());
}

bool MstxMgr::HcclReachMaxCnt(int type, HcclComm comm)
{
    if (!hcclCntSet_) {
        return false;
    }
    auto iter = hcclCommCnts.find(comm);
    if (iter != hcclCommCnts.end()) {
        if (iter->second[type] == 0) {
            return true;
        }
        iter->second[type] -= 1;
        return false;
    }
    std::vector<unsigned long long> cnts(hcclSetCnts);
    cnts[type] -= 1;
    hcclCommCnts.insert({comm, std::move(cnts)});
    return false;
}

void MstxMgr::mark(const char* message, const aclrtStream stream)
{
    if (!isMstxEnable()) {
        return;
    }
    int id = ptRangeId_++;
    if (stream == nullptr) {
        (void)at_npu::native::MstxMarkA(message, nullptr);
        return;
    }
    auto mark_call = [msg_ptr = std::make_shared<std::string>(message), stream]() -> int {
        (void)at_npu::native::MstxMarkA(msg_ptr->c_str(), stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("mstx_mark_op", mark_call);
}

int MstxMgr::rangeStart(const char* message, const aclrtStream stream)
{
    if (!isMstxEnable()) {
        return 0;
    }
    int id = ptRangeId_++;
    if (stream == nullptr) {
        int res = at_npu::native::MstxRangeStartA(message, nullptr, id);
        return id;
    }
    {
        std::lock_guard<std::mutex> lock(mtx_);
        ptRangeIdsWithStream_.insert(id);
    }
    auto range_start_call = [msg_ptr = std::make_shared<std::string>(message), stream, id]() -> int {
        if (msg_ptr->substr(0, 4) == "step") {
            stepId = id;
        }
        int taskId = at_npu::native::MstxRangeStartA(msg_ptr->c_str(), stream, id);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("mstx_range_start_op", range_start_call);
    return id;
}

void MstxMgr::rangeEnd(int ptRangeId)
{
    if (!isMstxEnable() || ptRangeId == 0) {
        return;
    }
    bool rangeIdWithStream = false;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        auto iter = ptRangeIdsWithStream_.find(ptRangeId);
        if (iter != ptRangeIdsWithStream_.end()) {
            rangeIdWithStream = true;
            ptRangeIdsWithStream_.erase(iter);
        }
    }
    if (!rangeIdWithStream) {
        at_npu::native::MstxRangeEnd(ptRangeId);
        return;
    }
    auto range_end_call = [ptRangeId]() -> int {
        at_npu::native::MstxRangeEnd(ptRangeId);
        if (ptRangeId == stepId) {
            for (auto &cnt : hcclCommCnts) {
                cnt.second.assign(hcclSetCnts.begin(), hcclSetCnts.end());
            }
        }
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("mstx_range_end_op", range_end_call);
}

int MstxMgr::getRangeId()
{
    return ptRangeId_++;
}

bool MstxMgr::isProfTxEnable()
{
    return ProfilerMgr::GetInstance()->GetNpuTrace().load() && ProfilerMgr::GetInstance()->GetMsprofTx().load();
}

bool MstxMgr::isMsptiTxEnableImpl()
{
    bool ret = false;
    const char* envVal = std::getenv("LD_PRELOAD");
    if (envVal == nullptr) {
        return ret;
    }
    static const std::string soName = "libmspti.so";
    std::stringstream ss(envVal);
    std::string path;
    while (std::getline(ss, path, ':')) {
        path = torch_npu::toolkit::profiler::Utils::RealPath(path);
        if ((path.size() > soName.size()) && (path.substr(path.size() - soName.size()) == soName)) {
            ret = true;
            break;
        }
    }
    return ret;
}

bool MstxMgr::isMsptiTxEnable()
{
    static bool isEnable = isMsptiTxEnableImpl();
    return isEnable;
}

bool MstxMgr::isMstxEnable()
{
    return isProfTxEnable() || isMsptiTxEnable();
}
}
}