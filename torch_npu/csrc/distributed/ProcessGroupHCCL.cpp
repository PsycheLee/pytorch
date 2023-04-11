// Copyright (c) 2020 Huawei Technologies Co., Ltd
// Copyright (c) 2019, Facebook CORPORATION.
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <ATen/record_function.h>
#include <algorithm>
#include <map>
#include <tuple>
#include <unordered_set>

#include <c10/util/Optional.h>
#include <c10/util/irange.h>
#include <c10d/ParamCommsUtils.hpp>
#include <c10d/TraceUtils.h>

#include "torch_npu/csrc/distributed/ProcessGroupHCCL.hpp"
#include "third_party/acl/inc/acl/acl.h"
#include "third_party/acl/inc/acl/acl_base.h"
#include "torch_npu/csrc/core/NPUBridge.h"
#include "torch_npu/csrc/core/NPUStorageImpl.h"
#include "torch_npu/csrc/distributed/HCCLCompile.hpp"
#include "torch_npu/csrc/core/npu/NPURunMode.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/utils/OpPreparation.h"
#include "torch_npu/csrc/framework/FormatHelper.h"

namespace c10d_npu {

constexpr const char* const kHCCLAbortedCommStoreKey = "HCCLABORTEDCOMM";
namespace {
using hcclUs = std::chrono::steady_clock::time_point;
#define DURATION_US(x) \
  (std::chrono::duration_cast<std::chrono::microseconds>(x))
#define TIME_NOW() ({ std::chrono::steady_clock::now(); })

// HCCL ReduceOp mapping
std::map<c10d::ReduceOp, HcclReduceOp> hcclOp = {
    {c10d::ReduceOp::MIN, HCCL_REDUCE_MIN},
    {c10d::ReduceOp::MAX, HCCL_REDUCE_MAX},
    {c10d::ReduceOp::SUM, HCCL_REDUCE_SUM},
    {c10d::ReduceOp::PRODUCT, HCCL_REDUCE_PROD},
};

// HCCL DataType mapping
std::map<at::ScalarType, HcclDataType> kScalarTypeToHcclDataType = {
    {at::kByte, HCCL_DATA_TYPE_UINT8},
    {at::kChar, HCCL_DATA_TYPE_INT8},
    {at::kShort, HCCL_DATA_TYPE_INT16},
    {at::kInt, HCCL_DATA_TYPE_INT32},
    {at::kLong, HCCL_DATA_TYPE_INT64},
    {at::kHalf, HCCL_DATA_TYPE_FP16},
    {at::kFloat, HCCL_DATA_TYPE_FP32},
    {at::kDouble, HCCL_DATA_TYPE_FP64},
};

std::map <HcclDataType, std::string> kHcclDataTypeToStringMap = {
    {HCCL_DATA_TYPE_UINT8, "at::kByte"},
    {HCCL_DATA_TYPE_INT8,  "at::kChar"},
    {HCCL_DATA_TYPE_INT16, "at::kShort"},
    {HCCL_DATA_TYPE_INT32, "at::kInt"},
    {HCCL_DATA_TYPE_INT64, "at::kLong"},
    {HCCL_DATA_TYPE_FP16,  "at::kHalf"},
    {HCCL_DATA_TYPE_FP32,  "at::kFloat"},
    {HCCL_DATA_TYPE_FP64,  "at::kDouble"},
};

int64_t physical_numel(at::Tensor& self){
  auto sizes = torch_npu::NPUBridge::GetNpuStorageImpl(self)->npu_desc_.storage_sizes_;
  int64_t n = 1;
  for (auto s : sizes) {
    n *= s;
  }
  return n;
}

// use tensor numel when the format is ACL_FORMAT_ND or ACL_FORMAT_NCHW
uint64_t getNumelForHCCL(at::Tensor& self) {
    aclFormat format = torch_npu::NPUBridge::GetNpuStorageImpl(self)->npu_desc_.npu_format_;
    if (format != ACL_FORMAT_ND and format != ACL_FORMAT_NCHW) {
        if (self.storage().data_ptr().get() != self.data_ptr()) {
            TORCH_WARN_ONCE("The storage data_ptr is different from tensor data_ptr."
                            "Maybe this tensor is not suitable for HCCL.");
        }
        return physical_numel(self);
    } else {
        return self.numel();
    }
}

// Helper function that gets the data type and issues error if not supported
HcclDataType getHcclDataType(at::ScalarType type) {
  try {
    return kScalarTypeToHcclDataType.at(type);
  } catch (std::out_of_range& e) {
    throw std::runtime_error("Unsupported data type for HCCL process group");
  }
}

std::string getHcclDataTypeSerialString(HcclDataType type){
  const auto &iter = kHcclDataTypeToStringMap.find(type);
  if (iter != kHcclDataTypeToStringMap.end()){
    return iter->second;
  } else {
    TORCH_WARN_ONCE("Can not serialize undefined hccl data type.");
    return "";
  }
}

// AllGather & Broadcast support all data type, no need do more check.
void checkSupportedDataTypeOfAllReduce(HcclDataType type) {
  static std::set <HcclDataType> allReduceSupportedDataTypes = {HCCL_DATA_TYPE_INT8, HCCL_DATA_TYPE_INT16,
                                                                HCCL_DATA_TYPE_INT32, HCCL_DATA_TYPE_FP16,
                                                                HCCL_DATA_TYPE_FP32};
  TORCH_CHECK(allReduceSupportedDataTypes.count(type) != 0,
              "HCCL AllReduce & Reduce: Unsupported data type ",
              getHcclDataTypeSerialString(type));
}

// Get the deviceList String from the list of devices
std::string getKeyFromDevices(const std::vector<at::Device>& devices) {
  std::string deviceList;
  for (auto& device : devices) {
    if (deviceList.empty()) {
      deviceList = std::to_string(device.index());
    } else {
      deviceList += "," + std::to_string(device.index());
    }
  }
  return deviceList;
}

// Get the list of devices from list of tensors
std::vector<at::Device> getDeviceList(const std::vector<at::Tensor>& tensors) {
  std::vector<at::Device> res;
  res.reserve(tensors.size());
  for (auto& tensor : tensors) {
    res.push_back(tensor.device());
  }
  return res;
}

// Return device with ordinal given by input rank.
at::Device getDeviceForRank(int rank) {
  TORCH_CHECK(rank >= 0, "Invalid rank ", rank);
  auto numNPUs = c10_npu::device_count();
  int16_t deviceIdx = static_cast<int16_t>(rank % numNPUs);
  return at::Device(at_npu::key::NativeDeviceType, deviceIdx);
}

// [Sync Streams] Helper that lets the input hcclStreams to wait for the current
// stream. HCCL communications run on hcclStreams, but input tensors are
// allocated on different streams (i.e., current streams). Communications on
// hcclStreams cannot start before pending input tensor ops on current streams
// finish. Otherwise, ops on two streams might read/write same tensors
// concurrently.

// The synchronization above alone is not enough. We also need to make sure
// input tensors are not freed before their usages on hcclStreams finish. This
// can be achieved by calling ::recordStream,
// which remembers the usage stream (hcclStream), creates an event on the usage
// stream when GC attempts to free the input tensor, and delays GC until that
// event is done.
void syncStreams(
    const std::vector<at::Device>& devices,
    std::vector<c10_npu::NPUEvent>& hcclEvents,
    std::vector<c10_npu::NPUStream>& hcclStreams) {
  if (c10_npu::NpuRunMode::IsGraphMode()) {
    return;
  }
  for (size_t i = 0; i < devices.size(); ++i) {
    c10_npu::NPUStream& hcclStream = hcclStreams[i];
    c10_npu::NPUEvent& hcclEvent = hcclEvents[i];
    hcclEvent.record(c10_npu::getCurrentNPUStream(devices[i].index()));
    hcclEvent.block(hcclStream);
  }
}
std::string buildHcclUniqueIdStr(const HcclRootInfo& hcclID) {
  const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&hcclID);
  std::ostringstream oss;
  for (const auto i : c10::irange(HCCL_ROOT_INFO_BYTES)) {
    oss << std::hex << static_cast<int>(bytes[i]);
  }
  return oss.str();
}
std::string getHcclAbortedCommStoreKey(const std::string hcclIdStr) {
  return std::string(kHCCLAbortedCommStoreKey) + ":" + hcclIdStr;
}
std::string getExceptionMsgFromExceptionPtr(
    const std::exception_ptr& exceptionPtr) {
  TORCH_CHECK(exceptionPtr != nullptr);
  try {
    std::rethrow_exception(exceptionPtr);
  } catch (const std::exception& e) {
    return e.what();
  } catch (...) {
    return "Unknown exception type";
  }
}
// exit call back for allreduce error
void exceptionCallback(aclrtExceptionInfo* exceptionInfo) {
  std::string err = "AllReduce error in:" + std::string(__FILE__) + ": " +
      std::to_string(__LINE__);
  throw std::runtime_error(err);
}
} // namespace

const int64_t ProcessGroupHCCL::kWatchdogThreadSleepMillis = 1000;
constexpr int64_t kSynchronizeBusyWaitMillis = 10;
thread_local uint64_t ProcessGroupHCCL::hcclActiveGroupCounter_ = 0;
std::ostream& operator<<(
    std::ostream& output,
    const ProcessGroupHCCL::WorkHCCL& workHCCL) {
  std::string workInfo;
  if (workHCCL.outputs_) {
    workInfo = c10::str(
        "workHCCL(",
        "SeqNum=",
        workHCCL.seq_,
        ", OpType=",
        c10d::opTypeToString(workHCCL.opType_),
        ", TensorShape=",
        (*workHCCL.outputs_)[0].sizes(),
        ", Timeout(ms)=",
        workHCCL.opTimeout_.count(),
        ")");
  } else {
    workInfo = c10::str(
        "workHCCL(",
        "SeqNum=",
        workHCCL.seq_,
        ", OpType=",
        c10d::opTypeToString(workHCCL.opType_),
        ", Timeout(ms)=",
        workHCCL.opTimeout_.count(),
        ")");
  }
  return output << workInfo;
}
// const int64_t ProcessGroupHCCL::kProcessGroupHCCLOpTimeoutMillis = 10 * 1000;
ProcessGroupHCCL::WorkHCCL::WorkHCCL(
    const std::vector<at::Device>& devices,
    int rank,
    c10d::OpType opType,
    uint64_t seq,
    const char* profilingTitle,
    const c10::optional<std::vector<at::Tensor>>& inputs,
    bool desyncDebug)
    : c10d::Work(rank, opType, profilingTitle, inputs),
      devices_(devices),
      workStartTime_(std::chrono::steady_clock::now()),
      seq_(seq) {
  // Creates the npu event wrappers
  // Note: The actual events are lazily created when first recorded to with
  // DEFAULT_FLAGS = npuEventDisableTiming.
  hcclEndEvents_ =
      std::make_shared<std::vector<c10_npu::NPUEvent>>(devices.size());
  hcclComms_.resize(devices.size());
}

ProcessGroupHCCL::WorkHCCL::WorkHCCL(const WorkHCCL& w)
    : c10d::Work(w.rank_, w.opType_),
      std::enable_shared_from_this<WorkHCCL>(w),
      devices_(w.devices_),
      hcclStartEvents_(w.hcclStartEvents_),
      hcclEndEvents_(w.hcclEndEvents_),
      hcclComms_(w.hcclComms_),
      blockingWait_(w.blockingWait_),
      opTimeout_(w.opTimeout_),
      workStartTime_(w.workStartTime_),
      seq_(w.seq_),
      startTraceUpdated_(w.startTraceUpdated_),
      store_(w.store_) {
  exception_ = w.exception_;
}

ProcessGroupHCCL::WorkHCCL::~WorkHCCL() = default;

bool ProcessGroupHCCL::WorkHCCL::isCompleted() {
  checkAndSetException();
  return exception() || finishedNPUExecutionInternal();
}

bool ProcessGroupHCCL::WorkHCCL::isStarted() {
  checkAndSetException();
  return exception() || startedNPUExecutionInternal();
}

bool ProcessGroupHCCL::WorkHCCL::isSuccess() const {
  if (exception()) {
    // Already detected an exception.
    return false;
  }

  return !checkForHCCLErrors(hcclComms_) && finishedNPUExecutionInternal();
}

void ProcessGroupHCCL::WorkHCCL::checkAndSetException() {
  if (exception()) {
    // We already have an exception.
    return;
  }
  auto exception_ptr = checkForHCCLErrors(hcclComms_);
  std::unique_lock<std::mutex> lock(mutex_);
  exception_ = exception_ptr;
}


void ProcessGroupHCCL::WorkHCCL::setException(
    std::exception_ptr exception_ptr) {
  std::unique_lock<std::mutex> lock(mutex_);
  exception_ = exception_ptr;
}

// Helper that checks if the HCCL kernels are completed on the NPU
bool ProcessGroupHCCL::WorkHCCL::finishedNPUExecution() {
  checkAndSetException();
  return finishedNPUExecutionInternal();
}
bool ProcessGroupHCCL::WorkHCCL::startedNPUExecutionInternal() const {
  for (const auto i : c10::irange(devices_.size())) {
    // Checking the work's corresponding CUDA events' status
    c10_npu::acl::aclrtEventRecordedStatus status =
        c10_npu::acl::ACL_EVENT_RECORDED_STATUS_NOT_READY;
    aclError ret = c10_npu::acl::AclQueryEventRecordedStatus((*hcclStartEvents_)[i], &status);
    if (ret != ACL_ERROR_NONE ||
        status == c10_npu::acl::ACL_EVENT_RECORDED_STATUS_NOT_READY) {
      return false;
    }
  }
  return true;
}
// check if HCCL task is finished
bool ProcessGroupHCCL::WorkHCCL::finishedNPUExecutionInternal() const {
  for (size_t i = 0; i < devices_.size(); ++i) {
    // Checking Event completed by Eventquery
    c10_npu::acl::aclrtEventRecordedStatus status =
        c10_npu::acl::ACL_EVENT_RECORDED_STATUS_NOT_READY;
    aclError ret = c10_npu::acl::AclQueryEventRecordedStatus((*hcclEndEvents_)[i], &status);
    if (ret != ACL_ERROR_NONE ||
        status == c10_npu::acl::ACL_EVENT_RECORDED_STATUS_NOT_READY) {
      return false;
    }
  }
  return true;
}


bool ProcessGroupHCCL::WorkHCCL::checkTimeout() {
  auto currentTimepoint = std::chrono::steady_clock::now();
  auto timeElapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
      currentTimepoint - workStartTime_);

  if (timeElapsed < opTimeout_)
    return false;

  // Timed out

  // There is already an error, we don't override it
  if (exception())
    return true;

  std::string exceptionMsg = c10::str(
      "[Rank ",
      rank_,
      "] ",
      "Watchdog caught collective operation timeout: ",
      *this,
      " ran for ",
      timeElapsed.count(),
      " milliseconds before timing out.");

  std::exception_ptr exception_ptr =
      std::make_exception_ptr(std::runtime_error(exceptionMsg));
  setException(exception_ptr);
  return true;
}

void ProcessGroupHCCL::WorkHCCL::handleException(
    ErrorHandlingMode errorHandling) {
  if (exception_) {
    auto exceptionMsg = c10::str(
        "Some NCCL operations have failed or timed out. Due to the ",
        "asynchronous nature of CUDA kernels, subsequent GPU operations ",
        "might run on corrupted/incomplete data.");
    C10_LOG_API_USAGE_ONCE("ProcessGroupHCCL.WorkNCCL.handleException");

    if (errorHandling == TearDown) {
      auto tearDownMsg = c10::str(
          "To avoid data inconsistency, we are taking the entire process down.");
      std::rethrow_exception(exception_);
    }
  }
}
void ProcessGroupHCCL::WorkHCCL::synchronize() {
  // Call Synchronize without a timeout. We use this method to avoid adding a
  // timeout argument to the public synchronize API.
  synchronizeInternal(kNoTimeout);
}
void ProcessGroupHCCL::WorkHCCL::synchronizeStreams() {
  for (const auto i : c10::irange(devices_.size())) {
    auto currentStream = c10_npu::getCurrentNPUStream(devices_[i].index());
    // Block the current stream on the NCCL stream
    (*hcclEndEvents_)[i].block(currentStream);
  }

  if (avoidRecordStreams_) {
    stashed_for_allocator_safety_->clear();
  }
}

void ProcessGroupHCCL::WorkHCCL::synchronizeInternal(
    std::chrono::milliseconds timeout) {
  synchronizeStreams();

  // In case of blocking, wait for the operation to complete.
  if (blockingWait_) {
    while (!isCompleted()) {
      bool timedOut = checkTimeout();
      // Explicitly abort ncclComms here before throwing this timed out
      // exception to users.
      // If throwing timed out excepiton without aborting nccl communicators
      // here, it was observed that CUDA GPU will have 100% utilization and
      // can not run new events successfully.
      if (timedOut) {
        std::string exceptionMsg = c10::str(
            "[Rank ",
            rank_,
            "] Work ",
            (*this),
            " timed out in blocking wait (NCCL_BLOCKING_WAIT=1).");
        break;
      }
      // Yield
      std::this_thread::sleep_for(
          std::chrono::milliseconds(kSynchronizeBusyWaitMillis));
    }
    // exception() includes timeout and error during blocking wait
    if (exception()) {
      // Abort NCCL communicators
      abort();
      // Throw exception (from main thread here)
      handleException(TearDown);
    }
  }

  // Device synchronize only after we've completed timeout checks.
  if (!barrierTensors_.empty()) {
    // If we use the work to do barrier, we should block here
    for (auto& device : devices_) {
      c10_npu::NPUGuard npuGuard(device);
      c10_npu::npuSynchronizeDevice();
    }
  }
}


// Same as calling synchronize().
bool ProcessGroupHCCL::WorkHCCL::wait(std::chrono::milliseconds timeout) {
  if (!c10_npu::NpuRunMode::IsGraphMode()){
    synchronizeInternal(timeout);
  }
  // Always return true, because abort API is not implemented.
  return true;
}

void ProcessGroupHCCL::WorkHCCL::abort() {
  // Abort all communicators of this work
  for (const auto& hcclComm : hcclComms_) {
    hcclComm->destropyHcclComm();
  }
}

ProcessGroupHCCL::CoalescedWorkHCCL::CoalescedWorkHCCL(
    std::vector<ProcessGroupHCCL::WorkHCCL> works,
    int rank,
    c10d::OpType opType)
    : c10d::Work(rank, opType, nullptr), works_(std::move(works)) {}

ProcessGroupHCCL::CoalescedWorkHCCL::~CoalescedWorkHCCL() = default;

c10::intrusive_ptr<ProcessGroupHCCL::CoalescedWorkHCCL> ProcessGroupHCCL::
    initCoalescedWork(
        const std::vector<c10::intrusive_ptr<c10d::Work>>& works,
        int rank,
        c10d::OpType opType) {
  std::vector<ProcessGroupHCCL::WorkHCCL> hcclWorks;
  hcclWorks.reserve(works.size());
  for (auto& work : works) {
    hcclWorks.push_back(*static_cast<ProcessGroupHCCL::WorkHCCL*>(work.get()));
  }
  return c10::make_intrusive<ProcessGroupHCCL::CoalescedWorkHCCL>(
      hcclWorks, rank, opType);
}

// Same as calling synchronize().
bool ProcessGroupHCCL::CoalescedWorkHCCL::wait(
    std::chrono::milliseconds timeout) {
  for (auto& w : works_) {
    w.wait(timeout);
  }
  // Always return true, because abort API is not implemented.
  return true;
}

ProcessGroupHCCL::ProcessGroupHCCL(
    const c10::intrusive_ptr<c10d::Store>& store,
    int rank,
    int size,
    c10::intrusive_ptr<Options> options)
    : c10d::Backend(rank, size),
      store_(store),
      options_(options),
      hcclCommCounter_(0),
      traceKeyStart_(c10d::getTraceStartKey("HCCL", rank)),
      traceKeyEnd_(c10d::getTraceEndKey("HCCL", rank)),
      terminateProcessGroup_(false) {
  blockingWait_ = c10d::parseEnvVarFlag(HCCL_BLOCKING_WAIT);
  asyncErrorHandling_ = static_cast<ErrorHandlingMode>(1);
  desyncDebug_ = false;
  avoidRecordStreams_ = false;

}
void ProcessGroupHCCL::runHealthCheck() {
  ;
}
void ProcessGroupHCCL::setSequenceNumberForGroup() {}

uint64_t ProcessGroupHCCL::getSequenceNumberForGroup() {
  return seq_;
}

void ProcessGroupHCCL::abort(c10::optional<std::string> abortReason) {
  std::lock_guard<std::mutex> lock(mutex_);
  // The process may control multiple devices, loop through the communicators on
  // each device
  for (auto& it : devHCCLCommMap_) {
    auto& devName = it.first;
    auto& hcclComms = it.second;

    for (const auto& hcclComm : hcclComms) {
      hcclComm->destropyHcclComm();
    }
    // Note that we don't remove the aborted communicators from the
    // cache. The reason is that if we do remove the communicator
    // from the cache, it is possible that a new collective operation
    // calls `ncclCommInitRank` to create a new communicator whereas
    // other ranks might have failed/timed out and didn't enter
    // `ncclCommInitRank`. As a result, when there is a failure on
    // a communicator the application receives an exception and its
    // their responsibility to destroy the process group and recreate
    // it to recover from errors.

  }
}
ProcessGroupHCCL::~ProcessGroupHCCL() {
  terminateProcessGroup_.store(true);

  workMetaListCV_.notify_one();
  std::string abortReason = c10::str("Process Group destroyed on rank ", rank_);
  abort(abortReason);
}
void ProcessGroupHCCL::hcclCommWatchdog() {
  workCleanupLoop();
}
void ProcessGroupHCCL::logWorkStart(WorkHCCL& work) {
  ;
}
void ProcessGroupHCCL::logWorkEnd(WorkHCCL& work) {
  ;
}


void ProcessGroupHCCL::workCleanupLoop() {
  bool done = false;
  while (!done || !terminateProcessGroup_.load()) {
    std::unique_lock<std::mutex> lock(workMetaListMutex_);
    // We busy-poll the work vector every kWatchdogThreadSleepMillis
    // milliseconds as long as the atomic is True.
    workMetaListCV_.wait_for(
        lock,
        std::chrono::milliseconds(kWatchdogThreadSleepMillis),
        [&]() -> bool { return terminateProcessGroup_.load(); });

    for (auto it = workMetaList_.begin(); it != workMetaList_.end();
         /* no increment*/) {
      auto& work = *it;
      work.checkAndSetException();
      bool timedOut = work.checkTimeout();

      // If work hits an exception (either an error or timeout)
      if (work.exception()) {
        // Abort work and corresponding communicators
        work.abort();
        // PG level abort, which would abort all other communicators on this
        // rank
        abort();
        // Report desync state in case of timeout

        // Throw exception
        work.handleException(asyncErrorHandling_);
      }
      // Clean up completed work
      if (work.isCompleted()) {
        it = workMetaList_.erase(it);
      } else {
        // Increment the iterator if the current WorkNCCL object is not
        // completed.
        ++it;
      }
    }
    done = workMetaList_.empty();
  }
}

std::exception_ptr ProcessGroupHCCL::WorkHCCL::checkForHCCLErrors(
    const std::vector<std::shared_ptr<HCCLComm>>& hcclComms) const {
  return checkForHCCLErrorsInternal(hcclComms);
}

std::exception_ptr ProcessGroupHCCL::checkForHCCLErrors(
    const std::vector<std::shared_ptr<HCCLComm>>& hcclComms) {
  return checkForHCCLErrorsInternal(hcclComms);
}

std::exception_ptr ProcessGroupHCCL::checkForHCCLErrorsInternal(
    const std::vector<std::shared_ptr<HCCLComm>>& hcclComms) {

  return nullptr;
}

void ProcessGroupHCCL::broadcastUniqueHCCLID(
    HcclRootInfo* hcclID,
    bool isSingleP2POp,
    const std::string& p2pKey,
    int p2pRank) {
  // For every HCCL communicator that we create we need to broadcast
  // a unique ID from rank 0 to all other ranks. This broadcast is
  // done by rank 0 setting a key in the store and all other ranks
  // retrieving the contents of that key. A single process group
  // may create multiple HCCL communicators, so we use a sequence
  // number to differentiate between them.
  std::string storeKey;
  if (!isSingleP2POp) {
    storeKey = std::to_string(hcclCommCounter_++);
  } else {
    storeKey = p2pKey;
  }
  if (rank_ == 0) {
    auto vec = std::vector<uint8_t>(
        reinterpret_cast<uint8_t*>(hcclID),
        reinterpret_cast<uint8_t*>(hcclID) + HCCL_ROOT_INFO_BYTES);
    store_->set(storeKey, vec);
  } else {
    try {
      auto vec = store_->get(storeKey);
      TORCH_CHECK(vec.size() == HCCL_ROOT_INFO_BYTES);
      std::memcpy(hcclID, vec.data(), vec.size());
    } catch (const std::exception& e) {
      throw std::runtime_error(
          "store->get() got error: " +
          std::string(HCCL_BLOCKING_WAIT));
    } catch (...) {
      throw std::runtime_error(
          "Unknown exception: " +
          std::string(HCCL_BLOCKING_WAIT));
    }
  }
}

std::vector<std::shared_ptr<HCCLComm>>& ProcessGroupHCCL::getHCCLComm(
    const std::string& devicesKey,
    const std::vector<at::Device>& devices,
    c10d::OpType opType,
    int p2pRank,
    bool isSendRecvSelf) {
  // Sanity check
  if (devicesKey.empty()) {
    throw std::runtime_error(
        "Not able to create/get the HCCL Communicator since "
        "the NPU devices are not known");
  }

  for (auto& device : devices) {
    usedDeviceIdxs_.insert(device.index());
  }

  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (devHCCLCommMap_.find(devicesKey) != devHCCLCommMap_.end()) {
      // Reuse the cached communicator if there is one.
      return devHCCLCommMap_[devicesKey];
    }
  }

  // HCCL communicator not cached, create a new entry
  std::vector<std::shared_ptr<HCCLComm>> hcclComms;
  hcclComms.resize(devices.size());

  HcclRootInfo hcclID;

  // For batch_isend_irecv, ncclGroupStart() would be called upfront
  bool batchP2P = hcclActiveGroupCounter_ > 0;
  bool singleP2POp = isP2POp(opType, batchP2P);
  // For point-to-point communication, lower rank of the two will get unique id.
  if (rank_ == 0 || (singleP2POp && p2pRank == 0)) {
    C10D_HCCL_CHECK(HcclGetRootInfo(&hcclID));
  }

  broadcastUniqueHCCLID(&hcclID, singleP2POp, devicesKey, p2pRank);

  c10_npu::OptionalNPUGuard npuGuard;
  std::vector<c10_npu::NPUStream> streamVal;
  streamVal.reserve(devices.size());

  for (size_t i = 0; i < devices.size(); ++i) {
    int numRanks = getSize();
    int rank = getRank() * devices.size() + i;

    npuGuard.set_index(devices[i].index());
    hcclComms[i] = HCCLComm::create(numRanks, rank, hcclID);

    // Creates the HCCL streams
    streamVal.push_back(c10_npu::getStreamFromPool(options_->is_high_priority_stream));
  }

  hcclStreams_.emplace(devicesKey, std::move(streamVal));

  // Note: these events are created with the (default) cudaEventDisableTiming
  // flag This flag provides the best performance when used with
  // StreamWaitEvent() and EventQuery(). Since we here don't measure the
  // performance using npuEvent, this should be set.
  hcclEvents_.emplace(
      std::piecewise_construct,
      std::make_tuple(devicesKey),
      std::make_tuple(devices.size()));
std::lock_guard<std::mutex> lock(mutex_);
  hcclIdToCommMap_.emplace(buildHcclUniqueIdStr(hcclID), hcclComms);
  // Move the NCCL resource to cache
  devHCCLCommMap_.emplace(devicesKey, std::move(hcclComms));
  return devHCCLCommMap_[devicesKey];
}

namespace {

// Check that all `tensors' have the same type and shape and are distributed
// across distinct NPUs.
void check_npu_tensors_different_devices(const std::vector<at::Tensor>& tensors) {
  // HCCL support one NPU per process only
  if (tensors.size() != 1) {
    TORCH_CHECK(false,
        "Tensor list mustn't be larger than the number of available NPUs");
  }
  // HCCL support contiguous tensor only
  if (!tensors[0].is_contiguous()) {
    TORCH_CHECK(false, "Tensors must be contiguous");
  }
}

std::vector<at::Tensor> cast_to_origin_format(const std::vector<at::Tensor>& inputTensors) {
  std::vector<at::Tensor> inputTensors_;
  inputTensors_.resize(inputTensors.size());
  size_t index = 0;
  for (auto& tensor: inputTensors) {
    if (at_npu::native::FormatHelper::IsBaseFormatType(tensor)) {
      auto origin_format = torch_npu::NPUBridge::GetNpuStorageImpl(tensor)->npu_desc_.origin_format_;
      inputTensors_[index] = at_npu::native::NPUNativeFunctions::npu_format_cast(tensor, origin_format);
    } else {
      inputTensors_[index] = tensor;
    }
    index++;
  }
  return inputTensors_;
}

// Flatten each list in `tensor_lists' for a gather or scatter operation, and
// ensure compatibility with the corresponding tensor in `other'.
std::vector<at::Tensor> flatten_for_scatter_gather(
    std::vector<std::vector<at::Tensor>>& tensor_lists,
    std::vector<at::Tensor>& other,
    size_t world_size) {
  if (tensor_lists.size() != other.size()) {
    TORCH_CHECK(false,
        "Tensor list operands to scatter/gather must have the same length");
  }
  const auto num_devices = tensor_lists.size();

  std::vector<at::Tensor> flattened;
  flattened.resize(num_devices);

  for (auto i = size_t{}; i < num_devices; ++i) {
    if (tensor_lists[i].size() != world_size * num_devices) {
      TORCH_CHECK(false,
          "Tensor list input to scatter/gather must match number of collective"
          " participants");
    }

    // Only check device match for the first tensor in the list; the call to
    // newLikeFlat() below will check the rest.
    if (tensor_lists[i].front().get_device() != other[i].get_device()) {
      TORCH_CHECK(false,
          "Corresponding input/output tensors to scatter/gather must all reside"
          " on the same device");
    }

    for (const auto& t : tensor_lists[i]) {
      if (t.numel() != other[i].numel()) {
        TORCH_CHECK(false,
            "All tensor operands to scatter/gather must have the same size");
      }
    }
    // Flatten the tensors (from all ranks) into a single big tensor.
    flattened[i] = c10d::newLikeFlat(tensor_lists, i);
  }
  return flattened;
}

} // namespace

c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL> ProcessGroupHCCL::initWork(
    std::vector<at::Device> devices,
    int rank,
    c10d::OpType opType,
    const char* profilingTitle,
    const c10::optional<std::vector<at::Tensor>>& inputs) {
 return c10::make_intrusive<ProcessGroupHCCL::WorkHCCL>(
      devices, rank, opType, seq_, profilingTitle, inputs, desyncDebug_);
}
std::vector<at::Tensor> ProcessGroupHCCL::WorkHCCL::result() {
  return *outputs_;
}

c10::intrusive_ptr<c10::ivalue::Future> ProcessGroupHCCL::WorkHCCL::
    getFuture() {
  return future_;
}

void ProcessGroupHCCL::workEnqueue(
    c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL> work) {
  if (!terminateProcessGroup_.load()) {
    std::lock_guard<std::mutex> lock(workMetaListMutex_);
    // Avoid view tensors to be processed in cleanup thread.
    // View tensors' destruction invokes autograd_meta, which
    // needs to be destructed in user thread. Otherwise will
    // get deadlock. Here we enqueue work without outputs_.
    workMetaList_.emplace_back(*work);
  }
}
ProcessGroupHCCL::Options::Options(bool is_high_priority_stream)
    : c10d::Backend::Options(HCCL_BACKEND_NAME),
      is_high_priority_stream(is_high_priority_stream) {}

void ProcessGroupHCCL::startCoalescing() {
  coalescedDevices_.clear();
  coalescing_active_ = true;
  groupStart();
}
void ProcessGroupHCCL::endCoalescing(
    std::vector<c10::intrusive_ptr<c10d::Work>>& reqs) {
  groupEnd();
  if (reqs.size() != coalescedDevices_.size()) {
    TORCH_CHECK(false, "Number of requests do not match number of collectives");
  }

  int batch_idx = 0;
  for (const auto& req : reqs) {
    auto hcclWork = static_cast<ProcessGroupHCCL::WorkHCCL*>(req.get());
    // @lint-ignore CLANGTIDY
    std::vector<at::Device> devices = coalescedDevices_[batch_idx];
    const auto key = getKeyFromDevices(devices);
    auto& hcclStreams = hcclStreams_[key];
    for (const auto i : c10::irange(devices.size())) {
      (*hcclWork->hcclEndEvents_)[i].record(hcclStreams[i]);
    }
    batch_idx += 1;
  }
  coalescing_active_ = false;
}
template <typename Fn, typename PreProcess, typename PostProcess>
c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::collective(
    std::vector<at::Tensor>& inputs,
    std::vector<at::Tensor>& outputs,
    Fn fn,
    PreProcess pre,
    PostProcess post,
    c10d::OpType opType,
    const char* profilingTitle) {
  // Bump collective counter
  seq_++;
  
  const auto devices = getDeviceList(inputs);
  const bool inputs_same_dev = (devices.size() == 1);
  const auto key = getKeyFromDevices(devices);
  auto& hcclComms = getHCCLComm(key, devices, opType);
  if (coalescing_active_) {
    coalescedDevices_.push_back(devices);
  } 
  
  // Used many times below, so we stash the unordered_map lookup
  auto& hcclStreams = hcclStreams_[key];
  // First let HCCL streams wait for input tensors allocation streams
  syncStreams(devices, hcclEvents_[key], hcclStreams);
  // Work itself will create the events on all NPUs of tensors
  bool can_profile = false;//outputs.size() == 1;
  auto work = initWork(
      devices,
      rank_,
      opType,
      can_profile ? profilingTitle : nullptr,
      can_profile ? c10::optional<std::vector<at::Tensor>>(inputs)
                  : c10::nullopt);
  // Store references to outputs to be used by WorkNCCL::result and operator<<.
  work->outputs_ = std::make_shared<std::vector<at::Tensor>>(outputs);
  if (avoidRecordStreams_) {
    work->stashed_for_allocator_safety_ =
        std::make_shared<std::vector<at::Tensor>>(inputs);
  } 
  
  c10_npu::OptionalNPUGuard npuGuard;
  pre(hcclStreams, work);


  {
    c10d_npu::AutoHcclGroup hccl_group_guard;
    for (const auto i : c10::irange(inputs.size())) {
      if (!inputs_same_dev || (inputs_same_dev && i == 0)) {
        npuGuard.set_index(devices[i].index());
      }
      decltype(i) stream_comm_i = (inputs_same_dev ? 0 : i);
      auto& hcclStream = hcclStreams[stream_comm_i];
      auto& hcclComm = hcclComms[stream_comm_i];
      // Both `inputs' and `outputs' are created on a worker stream and used in
      // different ncclStreams.  Hence, both must record the ncclStream to
      // prevent being freed before the collective finishes.
      //
      // We only record `inputs' here, and leave recording `outputs' to `fn' for
      // operations where `inputs' and `outputs' are not the same.
      //
      // See [Sync Streams].
      if (!avoidRecordStreams_) {
              c10_npu::NPUCachingAllocator::recordStream(
            inputs[i].storage().data_ptr(), hcclStream);
      }
      C10D_HCCL_CHECK(
          fn(inputs[i], outputs[i], hcclComms[i]->getHcclComm(), hcclStream));
      }
  }
  post(hcclStreams);
  for (const auto i : c10::irange(devices.size())) {
    c10_npu::NPUStream& hcclStream = hcclStreams[i];
    if (!coalescing_active_) {
      (*work->hcclEndEvents_)[i].record(hcclStream);
    }
    work->hcclComms_[i] = hcclComms[i];
  }

  {

    c10_npu::NPUMultiStreamGuard guard(hcclStreams);
    work->future_ = c10::make_intrusive<at::ivalue::Future>(
        c10::ListType::create(c10::TensorType::get()),
        devices);
    // Add a callback that runs profiling end callbacks. wrapCallback() in CUDA
    // future blocks the stream this callback runs on the corresponding
    // ncclEndEvents_ ensuring appropriate synchronization.
    // if (work->recordFunctionEndCallback_) {
    //   work->future_->addCallback([work](at::ivalue::Future& /* unused */) {
    //     work->recordFunctionEndCallback_();
    //   });
    // }
    work->future_->markCompleted(at::IValue(*work->outputs_));
  }

  // Set appropriate work parameters.
  work->blockingWait_ = blockingWait_;
  work->avoidRecordStreams_ = avoidRecordStreams_;
  work->opTimeout_ = options_->timeout;
  work->store_ = store_;

  workEnqueue(work);

  return work;
}

template <typename Fn, typename PreProcess, typename PostProcess>
c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::pointToPoint(
    std::vector<at::Tensor>& tensors,
    Fn fn,
    int peer,
    c10d::OpType opType,
    PreProcess pre,
    PostProcess post,
    const char* profilingTitle) {
    ;
    }

template <typename Fn>
c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::collective(
    std::vector<at::Tensor>& inputs,
    std::vector<at::Tensor>& outputs,
    Fn fn,
    c10d::OpType opType,
    const char* profilingTitle) {
  return collective(
      inputs,
      outputs,
      fn,
      [](std::vector<c10_npu::NPUStream>&,
      c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {},
      [](std::vector<c10_npu::NPUStream>&) {},
      opType,
      profilingTitle);
}

template <typename Fn>
c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::pointToPoint(
    std::vector<at::Tensor>& tensor,
    Fn fn,
    int peer,
    c10d::OpType opType,
    const char* profilingTitle) {
  return pointToPoint(
      tensor,
      fn,
      peer,
      opType,
      [](std::vector<c10_npu::NPUStream>&,
         c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {},
      [](std::vector<c10_npu::NPUStream>&) {},
      profilingTitle);
}
void ProcessGroupHCCL::groupStart() {
  ++hcclActiveGroupCounter_;
}

void ProcessGroupHCCL::groupEnd() {
  --hcclActiveGroupCounter_;
}
c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::allreduce(
    std::vector<at::Tensor>& tensors,
    const c10d::AllreduceOptions& opts) {
  check_npu_tensors_different_devices(tensors);
  return collective(
      tensors,
      tensors,
      [&](at::Tensor& input,
          at::Tensor& output,
          HcclComm comm,
          c10_npu::NPUStream& stream) {
        aclrtSetExceptionInfoCallback(exceptionCallback);

        auto hcclType = getHcclDataType(input.scalar_type());
        checkSupportedDataTypeOfAllReduce(hcclType);
        RECORD_FUNCTION("HcclAllreduce", std::vector<c10::IValue>({input}));

        // allreduce_out is used in hook func by reducer, so fusion id can be specified correctly.
        // allreduce may be directly called by external users, so fusion id cannot be specified.
        // If the default fusion rule is used, it may not be a Direct Acyclic Graph after fusion.
        // To sum up, this pr adopts fusion parameter: no fusion.
        if (c10_npu::NpuRunMode::IsGraphMode()) {
          int64_t hccl_comm = static_cast<int64_t>(reinterpret_cast<intptr_t>(comm));
          at_npu::native::NPUNativeFunctions::npu_hcom_allreduce_out(
              input,
              "sum",
              "hccl_world_group",
              0,
              -1,
              1,
              0,
              hccl_comm,
              output);
          return HCCL_SUCCESS;
        }
        return HcclAllReduce(
            input.data_ptr(),
            output.data_ptr(),
            getNumelForHCCL(input),
            hcclType,
            hcclOp[opts.reduceOp],
            comm,
            stream.stream());
      },
      c10d::OpType::ALLREDUCE,
      "hccl:all_reduce");
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::broadcast(
    std::vector<at::Tensor>& tensors,
    const c10d::BroadcastOptions& opts) {
  check_npu_tensors_different_devices(tensors);
  return collective(
      tensors,
      tensors,
      [&](at::Tensor& input,
          at::Tensor& output,
          HcclComm comm,
          c10_npu::NPUStream& stream) {
        RECORD_FUNCTION("HcclBroadcast", std::vector<c10::IValue>({input}));
        const auto root = opts.rootRank * tensors.size() + opts.rootTensor;
        return HcclBroadcast(
            input.data_ptr(),
            getNumelForHCCL(input),
            getHcclDataType(input.scalar_type()),
            root,
            comm,
            stream.stream());
      },
      c10d::OpType::BROADCAST,
      "hccl:broadcast");
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::allreduce_coalesced(
    std::vector<at::Tensor>& /* unused */,
    const c10d::AllreduceCoalescedOptions& /* unused */) {
  throw std::runtime_error(
      "ProcessGroupHCCL does not support allreduce_coalesced");
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::reduce(
    std::vector<at::Tensor>& tensors,
    const c10d::ReduceOptions& opts) {
  check_npu_tensors_different_devices(tensors);
  uint64_t rank = opts.rootRank;
  return collective(
      tensors,
      tensors,
      [&](at::Tensor& input,
          at::Tensor& output,
          HcclComm comm,
          c10_npu::NPUStream& stream) {
        auto hcclType = getHcclDataType(input.scalar_type());
        checkSupportedDataTypeOfAllReduce(hcclType);
        RECORD_FUNCTION("HcclReduce", std::vector<c10::IValue>({input}));
        return hcclReduce(
            input.data_ptr(),
            output.data_ptr(),
            getNumelForHCCL(input),
            hcclType,
            hcclOp[opts.reduceOp],
            rank,
            comm,
            stream.stream());
      },
      c10d::OpType::REDUCE,
      "hccl:reduce");
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::allgather(
    std::vector<std::vector<at::Tensor>>& outputTensors,
    std::vector<at::Tensor>& inputTensors,
    const c10d::AllgatherOptions& opts) {
  check_npu_tensors_different_devices(inputTensors);
  auto inputTensors_ = cast_to_origin_format(inputTensors);
  auto outputFlattened =
      flatten_for_scatter_gather(outputTensors, inputTensors, size_);
  check_npu_tensors_different_devices(outputFlattened);

  return collective(
      inputTensors_,
      outputFlattened,
      [&](at::Tensor& input,
          at::Tensor& output,
          HcclComm comm,
          c10_npu::NPUStream& stream) {
        RECORD_FUNCTION("HcclAllgather", std::vector<c10::IValue>({input}));

        if (c10_npu::NpuRunMode::IsGraphMode()) {
          int64_t hccl_comm = static_cast<int64_t>(reinterpret_cast<intptr_t>(comm));
          at_npu::native::NPUNativeFunctions::npu_hcom_allgather_out(
              input,
              size_,
              "hccl_world_group",
              1,
              0,
              hccl_comm,
              output);
          return HCCL_SUCCESS;
        }
        if (!avoidRecordStreams_) {
          c10_npu::NPUCachingAllocator::recordStream(
            output.storage().data_ptr(), stream);
        }
        return HcclAllGather(
            input.data_ptr(),
            output.data_ptr(),
            getNumelForHCCL(input),
            getHcclDataType(input.scalar_type()),
            comm,
            stream.stream());
      },
      [](std::vector<c10_npu::NPUStream>& hcclStreams,
      c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {},
      [&](std::vector<c10_npu::NPUStream>& hcclStreams) {
        // Copy the flattened output tensors to the outputs.
        for (const auto i : c10::irange(outputTensors.size())) {
          c10_npu::NPUStreamGuard guard(hcclStreams[i]);
          for (const auto j : c10::irange(outputTensors[0].size())) {
            // See [Sync Streams].
            if (!avoidRecordStreams_) {
              c10_npu::NPUCachingAllocator::recordStream(
                outputTensors[i][j].storage().data_ptr(), hcclStreams[i]);
            }
            outputTensors[i][j].copy_(outputFlattened[i][j], true);
          }
        }
      },
      c10d::OpType::ALLGATHER,
      "hccl:all_gather");
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::_allgather_base(
    at::Tensor& /* unused */,
    at::Tensor& /* unused */,
    const c10d::AllgatherOptions& /* unused */) {
  throw std::runtime_error("ProcessGroupHCCL does not support allgather_base");
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::reduce_scatter(
    std::vector<at::Tensor>& outputTensors,
    std::vector<std::vector<at::Tensor>>& inputTensors,
    const c10d::ReduceScatterOptions& opts) {
  check_npu_tensors_different_devices(outputTensors);
  auto inputFlattened =
      flatten_for_scatter_gather(inputTensors, outputTensors, size_);
  check_npu_tensors_different_devices(inputFlattened);

  return collective(
      inputFlattened,
      outputTensors,
      [&](at::Tensor& input,
          at::Tensor& output,
          HcclComm comm,
          c10_npu::NPUStream& stream) {
        auto hcclType = getHcclDataType(input.scalar_type());
        checkSupportedDataTypeOfAllReduce(hcclType);
        RECORD_FUNCTION("HcclReduceScatter", std::vector<c10::IValue>({input}));
        c10_npu::NPUCachingAllocator::recordStream(
            output.storage().data_ptr(), stream);
        return HcclReduceScatter(
            input.data_ptr(),
            output.data_ptr(),
            getNumelForHCCL(output),
            hcclType,
            hcclOp[opts.reduceOp],
            comm,
            stream.stream());
      },
      [&](std::vector<c10_npu::NPUStream>& hcclStreams,
       c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {
        // Copy the input tensors to the flattened inputs.
        for (const auto i : c10::irange(inputTensors.size())) {
          c10_npu::NPUStreamGuard guard(hcclStreams[i]);
          for (const auto j : c10::irange(inputTensors[0].size())) {
            // See [Sync Streams].
            c10_npu::NPUCachingAllocator::recordStream(
                inputTensors[i][j].storage().data_ptr(), hcclStreams[i]);

            inputFlattened[i][j].copy_(inputTensors[i][j], true);
          }
        }
      },
      [&](std::vector<c10_npu::NPUStream>& hcclStreams) {},
      c10d::OpType::REDUCE_SCATTER,
      "hccl:reduce_scatter");
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::barrier(
    const c10d::BarrierOptions& opts) {
  std::vector<at::Device> devices;
  if (!opts.device_ids.empty()) {
    for (auto device : opts.device_ids) {
      devices.emplace_back(at_npu::key::NativeDeviceType, device);
    }
  } else if (usedDeviceIdxs_.empty()) {
    auto numNPUs = c10_npu::device_count();
    int16_t deviceIdx = static_cast<int16_t>(rank_ % std::max(static_cast<int>(numNPUs), 1));
    devices.push_back(getDeviceForRank(rank_));
  } else {
    for (auto usedDeviceIdx : usedDeviceIdxs_) {
      devices.push_back(at::Device(at_npu::key::NativeDeviceType, usedDeviceIdx));
    }
  }

  std::vector<at::Tensor> barrierTensors;
  barrierTensors.reserve(devices.size());

  c10_npu::OptionalNPUGuard npuGuard;
  for (auto& device : devices) {
    npuGuard.set_index(device.index());
    barrierTensors.push_back(at::ones(
        {1},
        at::TensorOptions().device(at_npu::key::NativeDeviceType).dtype(at::kFloat)));
  }

  auto work = allreduce(barrierTensors);

  // Work will take over barrierTensors
  auto hcclWork = dynamic_cast<ProcessGroupHCCL::WorkHCCL*>(work.get());
  TORCH_CHECK(hcclWork);
  hcclWork->barrierTensors_ = std::move(barrierTensors);

  return work;
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::gather(
    std::vector<std::vector<at::Tensor>>& /* unused */,
    std::vector<at::Tensor>& /* unused */,
    const c10d::GatherOptions& /* unused */) {
  throw std::runtime_error("ProcessGroupHCCL does not support gather");
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::scatter(
    std::vector<at::Tensor>& /* unused */,
    std::vector<std::vector<at::Tensor>>& /* unused */,
    const c10d::ScatterOptions& /* unused */) {
  throw std::runtime_error("ProcessGroupHCCL does not support scatter");
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::send(
    std::vector<at::Tensor>& tensors,
    int dstRank,
    int tag) {
  throw std::runtime_error("ProcessGroupHCCL does not support send");
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::recv(
    std::vector<at::Tensor>& tensors,
    int srcRank,
    int tag) {
  throw std::runtime_error("ProcessGroupHCCL does not support recv");
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::recvAnysource(
    std::vector<at::Tensor>& /* unused */,
    int /* unused */) {
  TORCH_CHECK(false, "ProcessGroupHCCL does not support recv");
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::alltoall_base(
    at::Tensor& outputTensor,
    at::Tensor& inputTensor,
    std::vector<int64_t>& outputSplitSizes,
    std::vector<int64_t>& inputSplitSizes,
    const c10d::AllToAllOptions& opts) {
    TORCH_CHECK(false, "ProcessGroupHCCL does not support alltoall_base");
  }
} // namespace c10d_npu
