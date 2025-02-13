#include "LcclInterface.h"

#include <unordered_map>
#include <dlfcn.h>

#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/core/npu/register/FunctionLoader.h"

namespace c10_npu {
namespace lccl {
#undef LOAD_FUNCTION
#define LOAD_FUNCTION(funcName) \
  REGISTER_FUNCTION(liblcal, funcName)
#undef GET_FUNC
#define GET_FUNC(funcName) \
  GET_FUNCTION(liblcal, funcName)

REGISTER_LIBRARY(liblcal)
LOAD_FUNCTION(LcalCommInitRankLocal)
LOAD_FUNCTION(LcalCommInit)
LOAD_FUNCTION(LcclAllReduce)
LOAD_FUNCTION(LcclAllGather)
LOAD_FUNCTION(LcclReduceScatter)
LOAD_FUNCTION(LcclBroadcast)
LOAD_FUNCTION(LcclCommDestroy)

int LcalCommInitRankLocal(int rankSize, int rank, LcalCommPtr *comms)
{
    typedef int(*lcalCommInitRankLocal)(int, int, LcalCommPtr *);
    static lcalCommInitRankLocal func = nullptr;
    if (func == nullptr) {
        func = (lcalCommInitRankLocal)GET_FUNC(LcalCommInitRankLocal);
        if (func == nullptr) {
            return -1;
        }
    }
    return func(rankSize, rank, comms);
}

int LcalCommInit(int rank, int rankSize, LcalCommPtr *comms)
{
    typedef int(*lcalCommInit)(int, int, LcalCommPtr *);
    static lcalCommInit func = nullptr;
    if (func == nullptr) {
        func = (lcalCommInit)GET_FUNC(LcalCommInit);
        if (func == nullptr) {
            return -1;
        }
    }
    return func(rank, rankSize, comms);
}

int LcclAllReduce(void *sendBuf, void *recvBuf, int64_t count, HcclDataType dataType, HcclReduceOp op,
                  LcalCommPtr comm, aclrtStream stream)
{
    typedef int(*lcclAllReduce)(void *, void *, int64_t, HcclDataType, HcclReduceOp, LcalCommPtr, aclrtStream);
    static lcclAllReduce func = nullptr;
    if (func == nullptr) {
        func = (lcclAllReduce)GET_FUNC(LcclAllReduce);
        if (func == nullptr) {
            return -1;
        }
    }
    return func(sendBuf, recvBuf, count, dataType, op, comm, stream);
}

int LcclAllGather(void *sendBuf, void *recvBuf, int64_t sendCount, HcclDataType dataType, LcalCommPtr comm,
                  aclrtStream stream)
{
    typedef int(*lcclAllGather)(void *, void *, int64_t, HcclDataType, LcalCommPtr, aclrtStream);
    static lcclAllGather func = nullptr;
    if (func == nullptr) {
        func = (lcclAllGather)GET_FUNC(LcclAllGather);
        if (func == nullptr) {
            return -1;
        }
    }
    return func(sendBuf, recvBuf, sendCount, dataType, comm, stream);
}

int LcclReduceScatter(void *sendBuf, void *recvBuf, int64_t recvCount, HcclDataType dataType, HcclReduceOp op,
                      LcalCommPtr comm, aclrtStream stream)
{
    typedef int(*lcclReduceScatter)(void *, void *, int64_t, HcclDataType, HcclReduceOp, LcalCommPtr, aclrtStream);
    static lcclReduceScatter func = nullptr;
    if (func == nullptr) {
        func = (lcclReduceScatter)GET_FUNC(LcclReduceScatter);
        if (func == nullptr) {
            return -1;
        }
    }
    return func(sendBuf, recvBuf, recvCount, dataType, op, comm, stream);
}

int LcclBroadcast(void *buf, int64_t count, HcclDataType dataType, int root, LcalCommPtr comm,
                  aclrtStream stream)
{
    typedef int(*lcclBroadcast)(void *, int64_t, HcclDataType, int, LcalCommPtr, aclrtStream);
    static lcclBroadcast func = nullptr;
    if (func == nullptr) {
        func = (lcclBroadcast)GET_FUNC(LcclBroadcast);
        if (func == nullptr) {
            return -1;
        }
    }
    return func(buf, count, dataType, root, comm, stream);
}

int LcclCommDestroy(LcalCommPtr comm)
{
    typedef int(*lcclCommDestroy)(LcalCommPtr);
    static lcclCommDestroy func = nullptr;
    if (func == nullptr) {
        func = (lcclCommDestroy)GET_FUNC(LcclCommDestroy);
        if (func == nullptr) {
            return -1;
        }
    }
    return func(comm);
}

}
}