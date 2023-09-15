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


#include <ATen/record_function.h>
#include <algorithm>
#include <map>
#include <tuple>
#include <unordered_set>

#include <c10/util/Optional.h>
#include <c10/util/irange.h>
#include <c10d/ParamCommsUtils.hpp>
#include <c10d/TraceUtils.h>

#include "torch_npu/csrc/core/npu/register/OptionsManager.h"
#include "torch_npu/csrc/distributed/HCCLUtils.hpp"
#include "torch_npu/csrc/distributed/ProcessGroupHCCL.hpp"
#include "third_party/acl/inc/acl/acl.h"
#include "third_party/acl/inc/acl/acl_base.h"
#include "torch_npu/csrc/core/NPUBridge.h"
#include "torch_npu/csrc/core/NPUStorageImpl.h"
#include "torch_npu/csrc/distributed/HcclCompile.h"
#include "torch_npu/csrc/core/npu/NPURunMode.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/utils/OpPreparation.h"
#include "torch_npu/csrc/framework/FormatHelper.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/aten/CustomFunctions.h"
#include "torch_npu/csrc/distributed/Utils.hpp"

#include "op_plugin/OpInterface.h"

namespace c10d_npu {
namespace {
static constexpr uint32_t kOpWaitTimeoutOffset = 30U; // second
static uint32_t kOpWaitTimeout = 1868U; // second

using hcclUs = std::chrono::steady_clock::time_point;
#define DURATION_US(x) \
  (std::chrono::duration_cast<std::chrono::microseconds>(x))
#define TIME_NOW() ({ std::chrono::steady_clock::now(); })
#define ENABLE_HCCL_ERROR_CHECKING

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
    {at::kBool, HCCL_DATA_TYPE_UINT8},
    {at::kBFloat16, HCCL_DATA_TYPE_BFP16},
};

std::map <HcclDataType, std::string> kHcclDataTypeToStringMap = {
    {HCCL_DATA_TYPE_UINT8, "at::kByte/at::kBool"},
    {HCCL_DATA_TYPE_INT8,  "at::kChar"},
    {HCCL_DATA_TYPE_INT16, "at::kShort"},
    {HCCL_DATA_TYPE_INT32, "at::kInt"},
    {HCCL_DATA_TYPE_INT64, "at::kLong"},
    {HCCL_DATA_TYPE_FP16,  "at::kHalf"},
    {HCCL_DATA_TYPE_FP32,  "at::kFloat"},
    {HCCL_DATA_TYPE_FP64,  "at::kDouble"},
    {HCCL_DATA_TYPE_BFP16, "at::kBFloat16"},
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

HcclReduceOp getHcclReduceOp(const c10d::ReduceOp reduceOp, at::Tensor& input) {
  if (reduceOp == c10d::ReduceOp::SUM && input.scalar_type() == at::kBool) {
    // For bool tensors, map sum to max, which both represent a bitwise or.
    // This is to prevent overflow issues with sum, since we use uint8 to
    // represent a bool (see ncclDataType mapping).
    return HCCL_REDUCE_MAX;
  }
  return hcclOp[reduceOp];
}

// AllGather & Broadcast support all data type, no need do more check.
void checkSupportedDataTypeOfAllReduce(HcclDataType type) {
  static std::set <HcclDataType> allReduceSupportedDataTypes = {HCCL_DATA_TYPE_INT8, HCCL_DATA_TYPE_INT16,
                                                                HCCL_DATA_TYPE_INT32, HCCL_DATA_TYPE_FP16,
                                                                HCCL_DATA_TYPE_FP32, HCCL_DATA_TYPE_BFP16,
                                                                HCCL_DATA_TYPE_INT64};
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

// Returns exception's what() given an exception_ptr instance.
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

/** redefine hccl unique ID in torch scope. this should be identical to native
 * nccl impp. */
#define HCCL_UNIQUE_ID_BYTES 128
// Given a ncclUniqueId, convert it to a string representation that can be put
// in the store.
std::string buildHcclUniqueIdStr(const HcclRootInfo& hcclID) {
  const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&hcclID);
  std::ostringstream oss;
  for (const auto i : c10::irange(HCCL_UNIQUE_ID_BYTES)) {
    oss << std::hex << static_cast<int>(bytes[i]);
  }
  return oss.str();
}

constexpr const char* const kHCCLAbortedCommStoreKey = "HCCLABORTEDCOMM";

std::string getHcclAbortedCommStoreKey(const std::string hcclIdStr) {
  return std::string(kHCCLAbortedCommStoreKey) + ":" + hcclIdStr;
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
    ASCEND_LOGI("Event: record hccl group is successfully executed, hcclEvent=%p.", hcclEvent.event());
    hcclEvent.block(hcclStream);
    ASCEND_LOGI("Event: block hccl group is successfully executed, hcclEvent=%p.", hcclEvent.event());
  }
}

// exit call back for allreduce error
void exceptionCallback(aclrtExceptionInfo* exceptionInfo) {
  // notice: Do not raise error, otherwise we will get call stacks of the rts callback function.
  fprintf(stdout, "AllReduce error, see details in Ascend logs.");
}
} // namespace

// const int64_t ProcessGroupHCCL::kWatchdogThreadSleepMillis = 3000;
// const int64_t ProcessGroupHCCL::kWorkCleanupThreadSleepMillis = 1000;
constexpr int64_t kWaitForAbortCommStoreKey = 1000;
bool onlyPrintRank0 = (atoi(std::getenv("onlyPrintRank0")) > 0);

const int64_t ProcessGroupHCCL::kWatchdogThreadSleepMillis = atoi(std::getenv("kWatchdogThreadSleepMillis"));
const int64_t ProcessGroupHCCL::kWorkCleanupThreadSleepMillis = atoi(std::getenv("kWorkCleanupThreadSleepMillis"));
// const int64_t kWaitForAbortCommStoreKey = atoi(std::getenv("kWaitForAbortCommStoreKey"));

constexpr int64_t kSynchronizeBusyWaitMillis = 10;
constexpr int64_t maxOpNumPerSyncPoint = 2;
const int64_t ProcessGroupHCCL::kProcessGroupHCCLOpTimeoutMillis = 10 * 1000;
thread_local uint64_t ProcessGroupHCCL::hcclActiveGroupCounter_ = 0;
// const int64_t ProcessGroupHCCL::kProcessGroupHCCLOpTimeoutMillis = 10 * 1000;
ProcessGroupHCCL::WorkHCCL::WorkHCCL(const std::vector<at::Device>& devices)
    : devices_(devices), workStartTime_(std::chrono::steady_clock::now()) {
  // Creates the npu event wrappers
  // Note: The actual events are lazily created when first recorded to with
  // DEFAULT_FLAGS = npuEventDisableTiming.
  npuEvents_.resize(devices.size());
  hcclComms_.resize(devices.size());
}

ProcessGroupHCCL::WorkHCCL::WorkHCCL(const WorkHCCL& w)
    : Work(w.rank_, w.opType_),
      // std::enable_shared_from_this<WorkHCCL>(w),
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

ProcessGroupHCCL::WorkHCCL::~WorkHCCL() {}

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
  return finishedNPUExecutionInternal();
}

void ProcessGroupHCCL::WorkHCCL::checkAndSetException() {
  if (exception()) {
    // We already have an exception.
    return;
  }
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
    if (!(*hcclStartEvents_)[i].query()) {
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
    aclError ret = c10_npu::acl::AclQueryEventRecordedStatus(npuEvents_[i], &status);
    if (ret != ACL_ERROR_NONE ||
        status == c10_npu::acl::ACL_EVENT_RECORDED_STATUS_NOT_READY) {
      return false;
    }
  }
  return true;
}

void ProcessGroupHCCL::WorkHCCL::checkAndThrowException() {
  // Set the appropriate exception if found.
  checkAndSetException();

  // Throw an exception, only if we have a valid exception.
  if (exception()) {
    std::rethrow_exception(exception());
  }
}

void ProcessGroupHCCL::WorkHCCL::handleHCCLGuard(
    ErrorHandlingMode asyncErrorHandling) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (exception_) {
    // auto exceptionMsg = c10::str(
    //     "Some HCCL operations have failed or timed out. Due to the ",
    //     "asynchronous nature of NPU kernels, subsequent NPU operations ",
    //     "might run on corrupted/incomplete data.");
    // LOG(ERROR) << exceptionMsg;
    // C10_LOG_API_USAGE_ONCE("ProcessGroupNCCL.WorkNCCL.handleNCCLGuard");
    if (asyncErrorHandling == TearDown) {
      // auto tearDownMsg = c10::str(
      //     "To avoid data inconsistency, we are taking the entire process down.");
      // LOG(ERROR) << tearDownMsg;
      std::rethrow_exception(exception_);
    }
  }
}

// Waiting on the work's corresponding NPU events
void ProcessGroupHCCL::WorkHCCL::synchronize() {
  for (const auto i : c10::irange(devices_.size())) {
    auto currentStream = c10_npu::getCurrentNPUStream(devices_[i].index());
    // Block the current stream on the HCCL stream
    npuEvents_[i].block(currentStream);
    ASCEND_LOGI("Event: block hccl work is successfully executed, npuEvents_=%p.", npuEvents_[i].event());
    // If we use the work to do barrier, we should block here
    if (!barrierTensors_.empty()) {
      c10_npu::NPUGuard npuGuard(devices_[i]);
      c10_npu::npuSynchronizeDevice();
    }
  }

  if (!recorded_inputs_.empty()) {
    for (auto it = recorded_inputs_.begin(); it != recorded_inputs_.end(); ++it) {
      auto storage = it->first.lock();
      if (storage) {
        c10_npu::NPUCachingAllocator::eraseStream(storage->data_ptr(), it->second);
      }
    }
  }
  if (!recorded_outputs_.empty()) {
    for (auto it = recorded_outputs_.begin(); it != recorded_outputs_.end(); ++it) {
      auto storage = it->first.lock();
      if (storage) {
        c10_npu::NPUCachingAllocator::eraseStream(storage->data_ptr(), it->second);
      }
    }
  }

  // In case of blocking, wait for the operation to complete.
  if (blockingWait_) {
    // Wait for the operation to complete.
    while (!isCompleted()) {
      auto currentTimepoint = std::chrono::steady_clock::now();
      if (std::chrono::duration_cast<std::chrono::milliseconds>(
              currentTimepoint - workStartTime_) > opTimeout_) {
        throw std::runtime_error("Operation timed out!");
      }
      // Check for errors and throw appropriate exception.
      checkAndThrowException();
      std::this_thread::sleep_for(
          std::chrono::milliseconds(kSynchronizeBusyWaitMillis));
    }
    checkAndThrowException();
  }
}

// Same as calling synchronize().
bool ProcessGroupHCCL::WorkHCCL::wait(std::chrono::milliseconds timeout) {
  if (!c10_npu::NpuRunMode::IsGraphMode()){
    synchronize();
  }
  // Always return true, because abort API is not implemented.
  return true;
}

bool ProcessGroupHCCL::WorkHCCL::timedOut() {
  auto currentTimepoint = std::chrono::steady_clock::now();
  return (
      std::chrono::duration_cast<std::chrono::milliseconds>(
          currentTimepoint - workStartTime_) >= opTimeout_);
}

ProcessGroupHCCL::ProcessGroupHCCL(
    const c10::intrusive_ptr<c10d::Store>& store,
    int rank,
    int size,
    c10::intrusive_ptr<Options> options)
    : c10d::ProcessGroup(rank, size),
      store_(store),
      options_(options),
      hcclCommCounter_(0),
      // opTimeout_(options->opTimeout),
      opTimeout_(50000),
      traceKeyStart_("HCCL_" + std::to_string(rank) + "_trace_start"),
      traceKeyEnd_("HCCL_" + std::to_string(rank) + "_trace_end"),
      terminateProcessGroup_(false) {
  if (rank == 0 || !onlyPrintRank0) {
    std::cout << "===== env kWatchdogThreadSleepMillis is " << std::to_string(kWatchdogThreadSleepMillis) << "  ================\n";
    std::cout << "===== env kWorkCleanupThreadSleepMillis is " << std::to_string(kWorkCleanupThreadSleepMillis) << "  ================\n";
  }
  uint32_t hccl_exec_timeout = c10_npu::option::OptionsManager::GetHCCLExecTimeout();
  // When no env, the default value is 0
  if (hccl_exec_timeout > 0) {
    kOpWaitTimeout = hccl_exec_timeout + kOpWaitTimeoutOffset;
    if (kOpWaitTimeout <= hccl_exec_timeout) {
      kOpWaitTimeout = UINT_MAX;
    }
  }
  NPU_CHECK_SUPPORTED_OR_ERROR(c10_npu::acl::AclrtSetOpWaitTimeout(kOpWaitTimeout));
  ASCEND_LOGI("Get env HCCL_EXEC_TIMEOUT value %u, and set op wait timeout to %u.",
              hccl_exec_timeout, kOpWaitTimeout);

  char* blockingWait = getenv(HCCL_BLOCKING_WAIT);
  asyncErrorHandling_ = static_cast<ErrorHandlingMode>(
    parseEnvVarIntDefault(HCCL_ASYNC_ERROR_HANDLING, 0));
  desyncDebug_ = parseEnvVarFlag(HCCL_DESYNC_DEBUG);
  // desyncDebug_ = parseEnvVarFlag(HCCL_DESYNC_DEBUG) ||
  //   (dist_debug_level_ >= DebugLevel::Detail);
  try {
    if (blockingWait != nullptr) {
      auto val = std::stoi(blockingWait);
      if (val == 1) {
        // Make wait() and synchronize() a blocking call.
        blockingWait_ = true;
      } else if (val != 0) {
        throw std::runtime_error(
            "Invalid value for environment variable: " +
            std::string(HCCL_BLOCKING_WAIT));
      }
    }
  } catch (std::exception& e) {
    throw std::runtime_error(
        "Invalid value for environment variable: " +
        std::string(HCCL_BLOCKING_WAIT));
  }
  int iPid = (int)getpid();
  if (rank == 0 || !onlyPrintRank0) {
    std::cout<<"The main process id is: "<<iPid<<std::endl;
  }
#ifdef ENABLE_HCCL_ERROR_CHECKING
  hcclCommWatchdogThread_ =
      std::thread(&ProcessGroupHCCL::hcclCommWatchdog, this);
#endif

  if (asyncErrorHandling_ != NoHandling) {
    workCleanupThread_ = std::thread(&ProcessGroupHCCL::workCleanupLoop, this);
  }
}

void ProcessGroupHCCL::hcclCommWatchdog() {
  if (rank_ == 0 || !onlyPrintRank0) {
    std::cout << "=============== hcclCommWatchdog thread start " << std::to_string(rank_) << "================\n";
    int iPid = (int)getpid();
    std::cout<<"The watch dog process id is: "<<iPid<<std::endl;
  }
  try {
    LOG(INFO) << "[Rank " << rank_ << "] NCCL watchdog thread started!";
    hcclCommWatchdogInternal();
    LOG(INFO) << "[Rank " << rank_
              << "] NCCL watchdog thread terminated normally";
    if (rank_ == 0 || !onlyPrintRank0) {
      std::cout << "=============== hcclCommWatchdog thread end " << std::to_string(rank_) << "================\n";
    }
  } catch (std::exception& e) {
    LOG(INFO) << "[Rank " << rank_
              << "] NCCL watchdog thread terminated with exception: "
              << e.what();
  } catch (...) {
    LOG(INFO) << "[Rank " << rank_
              << "] NCCL watchdog thread terminated with unknown exception";
  }
}

void ProcessGroupHCCL::abortTimedOutCollectives(
    std::unordered_set<std::string>& abortedCommIds) {
  std::unique_lock<std::mutex> lock(workMetaListMutex_);
  for (auto& work : workMetaList_) {
    work.checkAndSetException();
    // Aborting NCCL Communicators due to errors is already handled above.
    if (work.exception()) {
      continue;
    }

    auto cT = std::chrono::steady_clock::now();
    auto tE = std::chrono::duration_cast<std::chrono::milliseconds>(
          cT - work.workStartTime_);
    std::cout << "=== op " << std::to_string(work.seq_) << " exec time " << tE.count() << std::endl;

    // Check for Timeouts in the WorkNCCL Operations, and abort all
    // communicators accordingly.
    if (work.timedOut()) {
      auto currentTimepoint = std::chrono::steady_clock::now();
      auto timeElapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
          currentTimepoint - work.workStartTime_);
      std::string exceptionMsg = c10::str(
          "[Rank ",
          rank_,
          "] ",
          "Watchdog caught collective operation timeout: ",
          // work,
          " ran for ",
          timeElapsed.count(),
          " milliseconds before timing out.");
      std::cout << "=== abort timeout comm msg is : " << exceptionMsg << std::endl;
      if (desyncDebug_) {
        exceptionMsg += retrieveDesyncReport(store_, "NCCL", rank_, size_);
      }
      LOG(ERROR) << exceptionMsg;
      std::exception_ptr exception_ptr =
          std::make_exception_ptr(std::runtime_error(exceptionMsg));
      work.setException(exception_ptr);
      for (const auto& hcclComm : work.hcclComms_) {
        // hcclComm->hcclCommAbort(exceptionMsg);
        hcclComm->destropyHcclComm();
        abortedCommIds.emplace(buildHcclUniqueIdStr(hcclComm->getHcclId()));
      }
    }
  }
}

void ProcessGroupHCCL::hcclCommWatchdogInternal() {
  while (!terminateProcessGroup_.load()) {
    std::unordered_set<std::string> abortedCommIds;
    std::unordered_set<std::string> allCommIds;

    {
      if (rank_ == 0 || !onlyPrintRank0) {
        std::cout << "=============== hcclCommWatchdog step. " << std::to_string(rank_) << "================\n";
      }
      // Loop through the cache of communicators for NCCL errors.
      std::lock_guard<std::mutex> lock(mutex_);
      for (auto& it : devHCCLCommMap_) {
        // std::cout << "=============== watchdog step ================\n";
        auto& hcclComms = it.second;

        for (const auto& hcclComm : hcclComms) {
          allCommIds.emplace(buildHcclUniqueIdStr(hcclComm->getHcclId()));
        }
        // std::exception_ptr hcclErrorException = checkForHCCLErrors(hcclComms);
        // if (hcclErrorException) {
        //   auto exceptionMsg =
        //       getExceptionMsgFromExceptionPtr(hcclErrorException);
        //   LOG(INFO)
        //       << "[Rank " << rank_
        //       << "] Received NCCL errors for communicators in the cache: \n"
        //       << "NCCL error: \n"
        //       << exceptionMsg;

        //   if (blockingWait_ || asyncErrorHandling_ != NoHandling) {
        //     LOG(INFO) << "[Rank " << rank_
        //               << "] Aborting communicators that received errors";
        //     for (const auto& hcclComm : hcclComms) {

        //       // ncclComm->ncclCommAbort(exceptionMsg);
        //       hcclComm->destropyHcclComm();

        //       abortedCommIds.emplace(
        //           buildHcclUniqueIdStr(hcclComm->getHcclId()));
        //     }
        //   }
        // }
      }
    }

    if (asyncErrorHandling_ != NoHandling) {
      abortTimedOutCollectives(abortedCommIds);
    }

    if (blockingWait_) {
      // When we abort a communicator on one rank, it is likely that might cause
      // other ranks to hang indefinitely. As a result, whenever we abort a
      // communicator, we write its ID to the store. The watchdog on other ranks
      // then monitor the store, find an aborted communicator ID and abort their
      // respective communicator as well.

      // Record the aborted communicators locally and in the store.
      for (const auto& abortedCommId : abortedCommIds) {
        abortedComms_.emplace(abortedCommId);
        const auto& storeKey = getHcclAbortedCommStoreKey(abortedCommId);
        auto rankStr = std::to_string(rank_);
        store_->set(storeKey, rankStr);
        LOG(INFO) << "[Rank " << rank_
                  << "] Watchdog wrote aborted communicator id to store: "
                  << storeKey;
      }

      // Check for any communicators in the store and abort them if needed.
      for (const auto& commId : allCommIds) {
        if (abortedComms_.find(commId) == abortedComms_.end()) {
          // Check if we need to abort them if not already aborted (shouldn't
          // wait more than the watchdog sleep time.).
          const auto& storeKey = getHcclAbortedCommStoreKey(commId);
          try {
            store_->wait(
                {storeKey},
                std::chrono::milliseconds(kWaitForAbortCommStoreKey));
            auto val = store_->get(storeKey);
            std::string rank(reinterpret_cast<char*>(val.data()), val.size());
            std::stringstream ss;
            ss << "[Rank " << rank_ << "] Found key in store: " << storeKey
               << ", from rank: " << rank
               << ". This means that rank has aborted its NCCL communicators previously and is not in a healthy state."
               << ". Aborting appropriate communicators";
            std::string abortReason = ss.str();
            LOG(WARNING) << abortReason;

            // Now abort the appropriate communicators.
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = hcclIdToCommMap_.find(commId);
            TORCH_INTERNAL_ASSERT(it != hcclIdToCommMap_.end());
            for (const auto& hcclComm : it->second) {
              // The reason we are aborting is because some other ranks have
              // aborted their communicators originally, so propagate that
              // reason.
              // hcclComm->ncclCommAbort(abortReason);
              hcclComm->destropyHcclComm();
            }
            abortedComms_.emplace(commId);
            LOG(INFO) << "[Rank " << rank_
                      << "] Aborted communicators for key in store: "
                      << storeKey;
          } catch (std::exception& e) {
            VLOG(1) << "Did not find key in store: " << storeKey
                    << ", error: " << e.what();
          }
        }
      }
    }

    std::unique_lock<std::mutex> lock(watchdogCVMutex_);
    auto start = std::chrono::steady_clock::now();
    auto currentTimepoint = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
    // auto currentTimepoint = std::chrono::steady_clock::now();
    if (rank_ == 0 || !onlyPrintRank0) {
      std::cout << "=============== hcclCommWatchdog start wait " << std::to_string(rank_) << " time " <<
        // std::chrono::system_clock::to_time_t(currentTimepoint) << "================\n";
        currentTimepoint.count() << "================\n";
    }
    watchdogCV_.wait_for(
        lock,
        std::chrono::milliseconds(kWatchdogThreadSleepMillis),
        [&]() -> bool {
          // std::cout << "check condition is : " << terminateProcessGroup_.load() << "\n";
          return terminateProcessGroup_.load(); });
    currentTimepoint = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
    // currentTimepoint = std::chrono::steady_clock::now();
    if (rank_ == 0 || !onlyPrintRank0) {
      std::cout << "=============== hcclCommWatchdog wake up " << std::to_string(rank_) << " time " <<
        // std::chrono::system_clock::to_time_t(currentTimepoint) << "================\n";
        currentTimepoint.count() << "================\n";
    }
  }
}

// std::exception_ptr ProcessGroupHCCL::checkForHCCLErrors(
//     const std::vector<std::shared_ptr<HCCLComm>>& hcclComms) {
//   return checkForHCCLErrorsInternal(hcclComms);
// }

// std::exception_ptr ProcessGroupHCCL::checkForHCCLErrorsInternal(
//     const std::vector<std::shared_ptr<HCCLComm>>& hcclComms) {
//   for (const auto& hcclComm : hcclComms) {
//     // Prioritize commFailureReason over checkForNcclError() result if
//     // commFailureReason is set.
//     auto commFailureReason = hcclComm->getHcclCommFailureReason();
//     if (commFailureReason != c10::nullopt) {
//       return std::make_exception_ptr(std::runtime_error(c10::str(
//           "HCCL communicator encountered error set by ProcessGroupHCCL: ",
//           *commFailureReason)));
//     }
//     hcclResult_t hcclAsyncErr = hcclComm->checkForHcclError();
//     if (hcclAsyncErr != hcclSuccess) {
//       return std::make_exception_ptr(std::runtime_error(
//           "HCCL error: " + hcclGetErrorWithVersion(hcclAsyncErr) + "\n" +
//           getHcclErrorDetailStr(hcclAsyncErr)));
//     }
//   }

//   return nullptr;
// }

void ProcessGroupHCCL::workCleanupLoop() {
  bool done = false;
  if (rank_ == 0 || !onlyPrintRank0) {
    std::cout << "=============== workCleanupLoop start ================\n";
    int iPid = (int)getpid();
    std::cout<<"The clean up loop process id is: "<<iPid<<std::endl;
  }
  while (!terminateProcessGroup_.load() || !done) {
    if (rank_ == 0 || !onlyPrintRank0) {
      std::cout << "=============== workCleanupLoop step ================\n";
    }
    std::list<WorkHCCL> doneWorks;
    {
      std::unique_lock<std::mutex> lock(workMetaListMutex_);
      // We busy-poll the work vector every kWatchdogThreadSleepMillis
      // milliseconds as long as the atomic is True.
      workMetaListCV_.wait_for(
          lock,
          std::chrono::milliseconds(kWorkCleanupThreadSleepMillis),
          [&]() -> bool { return terminateProcessGroup_.load(); });

      for (auto it = workMetaList_.begin(); it != workMetaList_.end();
           /* no increment*/) {
        auto& work = *it;

        if (desyncDebug_ && !work.exception()) {
          if (!work.startTraceUpdated_ && work.isStarted() &&
              !terminateProcessGroup_.load() && !storeError_) {
            work.startTraceUpdated_ = true;
            storeError_ = !c10d::traceUpdate(
                store_,
                traceKeyStart_,
                work.seq_,
                opTypeToString(work.opType_));
            std::cout << "trace op line 790" << std::endl;
          }
        }

        if (work.isCompleted()) {
          if (desyncDebug_ && !work.exception()) {
            // To close the window between the check of work.isStarted() and
            // the check of work.isCompleted().
            if (!work.startTraceUpdated_ && !terminateProcessGroup_.load() &&
                !storeError_) {
              storeError_ = !c10d::traceUpdate(
                  store_,
                  traceKeyStart_,
                  work.seq_,
                  opTypeToString(work.opType_));
              std::cout << "trace op line 758" << std::endl;
            }
            if (!terminateProcessGroup_.load() && !storeError_) {
              storeError_ = !c10d::traceUpdate(
                  store_,
                  traceKeyEnd_,
                  work.seq_,
                  opTypeToString(work.opType_));
              std::cout << "trace op line 813" << std::endl;
            }
          }
          // Handle Exceptions on failed GPU operations and remove completed
          // workNCCL objects from work vector.
          if (!terminateProcessGroup_.load()) {
            work.handleHCCLGuard(asyncErrorHandling_);
          }
          doneWorks.push_back(std::move(*it));
          // doneWorks.push_back(*it);
          it = workMetaList_.erase(it);
        } else {
          // Increment the iterator if the current WorkNCCL object is not
          // completed.
          ++it;
        }
      }
      done = workMetaList_.empty();
    }
    doneWorks.clear();
  }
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

void ProcessGroupHCCL::setSequenceNumberForGroup() {}

uint64_t ProcessGroupHCCL::getSequenceNumberForGroup() {
  return seq_;
}

ProcessGroupHCCL::~ProcessGroupHCCL() {
  if (rank_ == 0 || !onlyPrintRank0) {
  std::cout << "=============== call ~ProcessGroupHCCL " << std::to_string(rank_) << "================\n";
  }
  terminateProcessGroup_.store(true);
  watchdogCV_.notify_one();
  if (rank_ == 0 || !onlyPrintRank0) {
  std::cout << "=============== hcclCommWatchdog notify " << std::to_string(rank_) << "================\n";
  }
#ifdef ENABLE_HCCL_ERROR_CHECKING
  hcclCommWatchdogThread_.join();
#endif
  if (asyncErrorHandling_ != NoHandling) {
    workMetaListCV_.notify_one();
    if (rank_ == 0 || !onlyPrintRank0) {
      std::cout << "=============== clean up loop notify " << std::to_string(rank_) << "================\n";
    }
    workCleanupThread_.join();
  }

  {
    // Destropy all HCCL Communicators on Process Group Destruction
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& it : devHCCLCommMap_) {
      auto& hcclComms = it.second;

      for (const auto& hcclComm : hcclComms) {
        hcclComm->destropyHcclComm();
      }
    }
  }
}

void ProcessGroupHCCL::broadcastMasterID(HcclRootInfo* hcclID) {
  // For every HCCL communicator that we create we need to broadcast
  // a unique ID from rank 0 to all other ranks. This broadcast is
  // done by rank 0 setting a key in the store and all other ranks
  // retrieving the contents of that key. A single process group
  // may create multiple HCCL communicators, so we use a sequence
  // number to differentiate between them.
  std::string storeKey = std::to_string(hcclCommCounter_++);
  std::string ver_key = "version_key";
  auto date_list = __DATE__ != nullptr ? __DATE__ : "";
  std::vector<uint8_t> ver_list;
#ifdef  PYTORCH_NPU_VERSION
  auto py_list = PYTORCH_NPU_VERSION != nullptr ? PYTORCH_NPU_VERSION : "";
  ver_list.insert(ver_list.end(), py_list, py_list + strlen(py_list));
#endif
  ver_list.insert(ver_list.end(), date_list, date_list + strlen(date_list));
  if (rank_ == 0) {
    auto vec = std::vector<uint8_t>(
        reinterpret_cast<uint8_t*>(hcclID),
        reinterpret_cast<uint8_t*>(hcclID) + HCCL_ROOT_INFO_BYTES);
    store_->set(storeKey, vec);
    store_->set(ver_key, ver_list);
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
    auto main_list = store_->get(ver_key);
    if (main_list != ver_list) {
      TORCH_WARN("PTA version mismatch");
    }
  }
}

std::vector<std::shared_ptr<HCCLComm>>& ProcessGroupHCCL::getHCCLComm(
    const std::string& devicesKey,
    const std::vector<at::Device>& devices) {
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
  if (rank_ == 0) {
    HCCL_CHECK_ERROR(HcclGetRootInfo(&hcclID));
  }
  broadcastMasterID(&hcclID);

  c10_npu::OptionalNPUGuard npuGuard;
  std::vector<c10_npu::NPUStream> streamVal;
  streamVal.reserve(devices.size());

  for (size_t i = 0; i < devices.size(); ++i) {
    int numRanks = getSize();
    int rank = getRank() * devices.size() + i;

    npuGuard.set_index(devices[i].index());
    hcclComms[i] = HCCLComm::create(numRanks, rank, hcclID);

    // Creates the HCCL streams
    streamVal.push_back(c10_npu::getNPUStreamFromPool(devices[i].index()));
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

  // stream length is 1024,
  rateCtrlEvents_.emplace(
      std::piecewise_construct,
      std::make_tuple(devicesKey),
      std::make_tuple(devices.size()));

  // record collectiveCnts.
  collectiveCnts_.emplace(
      std::piecewise_construct,
      std::make_tuple(devicesKey),
      std::make_tuple(devices.size()));

  // Hold the lock before modifying the cache.
  std::lock_guard<std::mutex> lock(mutex_);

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
      inputTensors_[index] = tensor;
    } else {
      auto origin_format = torch_npu::NPUBridge::GetNpuStorageImpl(tensor)->npu_desc_.origin_format_;
      inputTensors_[index] = at_npu::native::custom_ops::npu_format_cast(tensor, origin_format);
    }
    index++;
  }
  return inputTensors_;
}

std::vector<at::Tensor> create_base_format_tensors(const std::vector<at::Tensor>& inputTensors) {
  std::vector<at::Tensor> inputTensors_;
  inputTensors_.resize(inputTensors.size());
  for (size_t i = 0; i < inputTensors.size(); ++i) {
    if (at_npu::native::FormatHelper::IsBaseFormatType(inputTensors[i])) {
      inputTensors_[i] = inputTensors[i];
    } else {
      auto options = at::TensorOptions().dtype(inputTensors[i].dtype()).device(inputTensors[i].device());
      inputTensors_[i] = at_npu::native::NPUNativeFunctions::empty(
          inputTensors[i].sym_sizes(), options.dtype().toScalarType(), options.layout_opt(),
          options.device_opt(), options.pinned_memory_opt(), options.memory_format_opt());
    }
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
    std::vector<at::Device> devices) {
  if (devices.size() != 1) {
    throw std::runtime_error(
        "ProcessGroupHCCL support one device per process only");
  }
  return c10::make_intrusive<ProcessGroupHCCL::WorkHCCL>(devices);
}

ProcessGroupHCCL::Options::Options(bool is_high_priority_stream)
    : opTimeout(kProcessGroupHCCLOpTimeoutMillis),
    is_high_priority_stream(is_high_priority_stream){}

template <typename Fn, typename PreProcess, typename PostProcess>
c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::collective(
    std::vector<at::Tensor>& inputs,
    std::vector<at::Tensor>& outputs,
    Fn fn,
    PreProcess pre,
    PostProcess post) {

  // Bump collective counter
  seq_++;

  const auto devices = getDeviceList(inputs);
  const auto key = getKeyFromDevices(devices);
  auto& hcclComms = getHCCLComm(key, devices);
  if (rank_ == 0 || !onlyPrintRank0) {
    std::cout << "=============== create op key : " << key << "================\n";
  }
  // Used many times below, so we stash the unordered_map lookup
  auto& hcclStreams = hcclStreams_[key];
  // First let HCCL streams wait for input tensors allocation streams
  syncStreams(devices, hcclEvents_[key], hcclStreams);
  // Work itself will create the events on all NPUs of tensors
  auto work = initWork(devices);

  c10_npu::OptionalNPUGuard npuGuard;

  if (desyncDebug_) {
    for (const auto i : c10::irange(devices.size())) {
      c10_npu::NPUStream& hcclStream = hcclStreams[i];
      (*work->hcclStartEvents_)[i].record(hcclStream);
    }
  }

  pre(hcclStreams, work);

  if (!c10_npu::NpuRunMode::IsGraphMode()) {
    for (const auto i : c10::irange(inputs.size())) {
      npuGuard.set_index(devices[i].index());
      c10_npu::NPUStream& hcclStream = hcclStreams[i];

      // Both `inputs' and `outputs' are created on a worker stream and used in
      // different hcclStreams.  Hence, both must record the hcclStream to
      // prevent being freed before the collective finishes.
      //
      // We only record `inputs' here, and leave recording `outputs' to `fn' for
      // operations where `inputs' and `outputs' are not the same.
      //
      // See [Sync Streams].
      c10_npu::NPUCachingAllocator::recordStream(
          inputs[i].storage().data_ptr(), hcclStream);
      if (c10_npu::option::OptionsManager::IsMultiStreamMemoryReuse()) {
          work->recorded_inputs_.push_back(std::make_pair(inputs[i].storage().getWeakStorageImpl(), hcclStream));
      }
    }
  }
  {
    for (const auto i : c10::irange(inputs.size())) {
      npuGuard.set_index(devices[i].index());
      // to avoid to much task pushed to the stream, leading to stream overflow
      // insert sync point fluxLimit(key, i)
      c10_npu::NPUStream& hcclStream = hcclStreams[i];
      hcclUs startut = TIME_NOW();
      HCCL_CHECK_ERROR(
          fn(inputs[i], outputs[i], hcclComms[i]->getHcclComm(), hcclStream));
      if (c10_npu::option::OptionsManager::IsMultiStreamMemoryReuse()) {
          work->recorded_outputs_.push_back(std::make_pair(outputs[i].storage().getWeakStorageImpl(), hcclStream));
      }
    }
  }
  post(hcclStreams, work);

  if (!c10_npu::NpuRunMode::IsGraphMode()) {
    for (size_t i = 0; i < inputs.size(); ++i) {
      c10_npu::NPUStream& hcclStream = hcclStreams_[key][i];
      work->npuEvents_[i].record(hcclStream);
      ASCEND_LOGI("Event: record hccl work is successfully executed, npuEvents_=%p.", work->npuEvents_[i].event());
      work->hcclComms_[i] = hcclComms[i];
      work->blockingWait_ = blockingWait_;
      work->opTimeout_ = opTimeout_;
      work->store_ = store_;
      if (asyncErrorHandling_ != NoHandling) {
        workEnqueue(work);
      }

    }
  }
  return work;
}

template <typename Fn>
c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::collective(
    std::vector<at::Tensor>& inputs,
    std::vector<at::Tensor>& outputs,
    Fn fn) {
  return collective(
      inputs,
      outputs,
      fn,
      [](std::vector<c10_npu::NPUStream>&,
         c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {},
      [](std::vector<c10_npu::NPUStream>&,
         c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {});
}

int g_allreduceID = 0;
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
            getHcclReduceOp(opts.reduceOp, input),
            comm,
            stream.stream());
      });
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::allreduce_out(
    std::vector<at::Tensor>& inputs,
    std::vector<at::Tensor>& outputs,
    int64_t fusion_id,
    const c10d::AllreduceOptions& opts) {
    check_npu_tensors_different_devices(inputs);
    check_npu_tensors_different_devices(outputs);
    return collective(
        inputs,
        outputs,
        [&](at::Tensor& input,
            at::Tensor& output,
            HcclComm comm,
            c10_npu::NPUStream& stream) {
              aclrtSetExceptionInfoCallback(exceptionCallback);

              auto hcclType = getHcclDataType(input.scalar_type());
              checkSupportedDataTypeOfAllReduce(hcclType);
              RECORD_FUNCTION("HcclAllreduce", std::vector<c10::IValue>({input}));
              int64_t hccl_comm = static_cast<int64_t>(reinterpret_cast<intptr_t>(comm));
              at_npu::native::NPUNativeFunctions::npu_hcom_allreduce_out(
                  input,
                  "sum",
                  "hccl_world_group",
                  2,
                  fusion_id,
                  1,
                  0,
                  hccl_comm,
                  output);
              return HCCL_SUCCESS;
            });
}

int g_broadcastID = 100000;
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
      });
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
            getHcclReduceOp(opts.reduceOp, input),
            rank,
            comm,
            stream.stream());
      });
}

#define ADDRESS_ALIGNMENT_BYTE 512
at::Tensor ProcessGroupHCCL::byte_alignment(at::Tensor& tensors) {
  at::Tensor inter_tensors = at::reshape(tensors, {1, tensors.numel()});
  if (tensors.element_size() == 0) {
    return inter_tensors;
  }

  int64_t tensor_byte = tensors.numel() * tensors.element_size();
  int64_t byte_add = (tensor_byte % ADDRESS_ALIGNMENT_BYTE == 0) ?
                0 : (ADDRESS_ALIGNMENT_BYTE - tensor_byte % ADDRESS_ALIGNMENT_BYTE);
  int64_t num_add = byte_add / tensors.element_size();
  if (num_add != 0) {
    bool transflag = false;
    if (inter_tensors.scalar_type() == at::ScalarType::Bool) {
      inter_tensors = at_npu::native::custom_ops::npu_dtype_cast(inter_tensors, at::ScalarType::Int);
      transflag = true;
    }

    inter_tensors = op_plugin::constant_pad_nd(inter_tensors, {0, num_add}, 0);

    if (transflag == true) {
      inter_tensors = at_npu::native::custom_ops::npu_dtype_cast(inter_tensors, at::ScalarType::Bool);
    }
  }
  return inter_tensors;
}
c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::allgather(
    std::vector<std::vector<at::Tensor>>& outputTensors,
    std::vector<at::Tensor>& inputTensors,
    const c10d::AllgatherOptions& opts) {
  check_npu_tensors_different_devices(inputTensors);
  auto inputTensors_ = cast_to_origin_format(inputTensors);

  int outsize = outputTensors[0].size();
  uint64_t output_nums[outsize];
  for (const auto i : c10::irange(outputTensors.size())) {
    for (const auto j : c10::irange(outsize)) {
      output_nums[j] = outputTensors[0][j].numel();
    }
  }

  std::vector<at::Tensor> byte_alignment_inputTensors_ = {byte_alignment(inputTensors_[0])};
  std::vector<at::Tensor> byte_alignment_outputTensors_;
  for (int i = 0; i < outputTensors[0].size(); i++) {
    byte_alignment_outputTensors_.push_back(byte_alignment(outputTensors[0][i]));
  }
  std::vector<std::vector<at::Tensor>> byte_alignment_outputTensors;
  byte_alignment_outputTensors.push_back(byte_alignment_outputTensors_);

  auto outputFlattened =
      flatten_for_scatter_gather(byte_alignment_outputTensors, byte_alignment_inputTensors_, size_);
  check_npu_tensors_different_devices(outputFlattened);

  return collective(
      byte_alignment_inputTensors_, outputFlattened,
      [&](at::Tensor& input, at::Tensor& output, HcclComm comm,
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

        c10_npu::NPUCachingAllocator::recordStream(
            output.storage().data_ptr(), stream);
        return HcclAllGather(
            input.data_ptr(),
            output.data_ptr(),
            getNumelForHCCL(input),
            getHcclDataType(input.scalar_type()),
            comm,
            stream.stream());
      },
      [&](std::vector<c10_npu::NPUStream>& hcclStreams,
          c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {},
      [&](std::vector<c10_npu::NPUStream>& hcclStreams,
          c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {
        // Copy the flattened output tensors to the outputs.
        for (const auto i : c10::irange(outputTensors.size())) {
          c10_npu::NPUStreamGuard guard(hcclStreams[i]);
          for (const auto j : c10::irange(outputTensors[0].size())) {
            // See [Sync Streams].
            c10_npu::NPUCachingAllocator::recordStream(
                outputTensors[i][j].storage().data_ptr(), hcclStreams[i]);

            if (c10_npu::option::OptionsManager::IsMultiStreamMemoryReuse()) {
              work->recorded_outputs_.push_back(std::make_pair(
                  outputTensors[i][j].storage().getWeakStorageImpl(),
                  hcclStreams[i]));
            }
            at::Tensor output_tensor = outputFlattened[i][j].slice(1, 0, output_nums[j]);
            at::Tensor output_tensor_shape = at::reshape(output_tensor, outputTensors[i][j].sizes());
            outputTensors[i][j].copy_(output_tensor_shape, true);
          }
        }
      });
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::allgather_togather(
    std::vector<at::Tensor>& outputTensors,
    std::vector<at::Tensor>& inputTensors,
    const c10d::AllgatherOptions& opts) {
  check_npu_tensors_different_devices(inputTensors);
  check_npu_tensors_different_devices(outputTensors);
  auto inputTensors_ = cast_to_origin_format(inputTensors);

  return collective(
      inputTensors_,
      outputTensors,
      [&](at::Tensor& input,
          at::Tensor& output,
          HcclComm comm,
          c10_npu::NPUStream& stream) {
        RECORD_FUNCTION("HcclAllgatherTogather", std::vector<c10::IValue>({input}));
        c10_npu::NPUCachingAllocator::recordStream(
            output.storage().data_ptr(), stream);
        return HcclAllGather(
            input.data_ptr(),
            output.data_ptr(),
            getNumelForHCCL(input),
            getHcclDataType(input.scalar_type()),
            comm,
            stream.stream());
      },
      [&](std::vector<c10_npu::NPUStream>& hcclStreams,
          c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {},
      [&](std::vector<c10_npu::NPUStream>& hcclStreams,
          c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {}
      );
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::_allgather_base(
    at::Tensor& outputTensor,
    at::Tensor& inputTensor,
    const c10d::AllgatherOptions& opts) {
  std::vector<at::Tensor> inputTensors = {inputTensor};
  std::vector<at::Tensor> outputTensors = {outputTensor};
  check_npu_tensors_different_devices(inputTensors);
  check_npu_tensors_different_devices(outputTensors);
  auto inputTensors_ = cast_to_origin_format(inputTensors);

  return collective(
      inputTensors_,
      outputTensors,
      [&](at::Tensor& input,
          at::Tensor& output,
          HcclComm comm,
          c10_npu::NPUStream& stream) {
        RECORD_FUNCTION("HcclAllgatherBase", std::vector<c10::IValue>({input}));
        c10_npu::NPUCachingAllocator::recordStream(
            output.storage().data_ptr(), stream);
        return HcclAllGather(
            input.data_ptr(),
            output.data_ptr(),
            getNumelForHCCL(input),
            getHcclDataType(input.scalar_type()),
            comm,
            stream.stream());
      },
      [&](std::vector<c10_npu::NPUStream>& hcclStreams,
          c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {},
      [&](std::vector<c10_npu::NPUStream>& hcclStreams,
          c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {}
      );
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
            getHcclReduceOp(opts.reduceOp, input),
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

            if (c10_npu::option::OptionsManager::IsMultiStreamMemoryReuse()) {
              work->recorded_inputs_.push_back(std::make_pair(
                  inputTensors[i][j].storage().getWeakStorageImpl(),
                  hcclStreams[i]));
            }

            inputFlattened[i][j].copy_(inputTensors[i][j], true);
          }
        }
      },
      [&](std::vector<c10_npu::NPUStream>& hcclStreams,
          c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {});
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::_reduce_scatter_base(
    at::Tensor& outputTensor,
    at::Tensor& inputTensor,
    const c10d::ReduceScatterOptions& opts) {

  if (inputTensor.dtype() != outputTensor.dtype()) {
    TORCH_CHECK(false, "input tensor must be the same type as the output tensor.");
  }

  if (inputTensor.numel() != outputTensor.numel() * size_) {
    TORCH_CHECK(false, "input tensor must be the same size as output size times world size");
  }

  auto inputs = std::vector<at::Tensor> {inputTensor};
  auto outputs = std::vector<at::Tensor> {outputTensor};

  return collective(
      inputs,
      outputs,
      [&](at::Tensor& input,
          at::Tensor& output,
          HcclComm comm,
          c10_npu::NPUStream& stream) {
        c10_npu::NPUCachingAllocator::recordStream(
            output.storage().data_ptr(), stream);
        auto hcclType = getHcclDataType(input.scalar_type());
        checkSupportedDataTypeOfAllReduce(hcclType);
        RECORD_FUNCTION("HcclReduceScatterBase", std::vector<c10::IValue>({input}));
        return HcclReduceScatter(
            input.data_ptr(),
            output.data_ptr(),
            getNumelForHCCL(output),
            hcclType,
            hcclOp[opts.reduceOp],
            comm,
            stream.stream());
      },
      [&](std::vector<c10_npu::NPUStream>&,
          c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {},
      [&](std::vector<c10_npu::NPUStream>&,
          c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {});
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::barrier(
    const c10d::BarrierOptions& opts) {
  std::vector<at::Device> devices;
  if (usedDeviceIdxs_.empty()) {
    auto numNPUs = c10_npu::device_count();
    int16_t deviceIdx = static_cast<int16_t>(rank_ % std::max(static_cast<int>(numNPUs), 1));
    devices.push_back(at::Device(at_npu::key::NativeDeviceType));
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
  check_npu_tensors_different_devices(tensors);
  auto tensors_ = cast_to_origin_format(tensors);
  return collective(
      tensors_,
      tensors_,
      [&](at::Tensor& input,
          at::Tensor& output,
          HcclComm comm,
          c10_npu::NPUStream& stream) {
        RECORD_FUNCTION("HcclSend", std::vector<c10::IValue>({input}));
        return HcclSend(
            input.data_ptr(),
            getNumelForHCCL(input),
            getHcclDataType(input.scalar_type()),
            dstRank,
            comm,
            stream.stream());
      });
}

c10::intrusive_ptr<c10d::Work> ProcessGroupHCCL::recv(
    std::vector<at::Tensor>& tensors,
    int srcRank,
    int tag) {
  check_npu_tensors_different_devices(tensors);
  auto tensors_ = create_base_format_tensors(tensors);
  return collective(
      tensors,
      tensors_,
      [&](at::Tensor& input,
          at::Tensor& output,
          HcclComm comm,
          c10_npu::NPUStream& stream) {
        RECORD_FUNCTION("HcclRecv", std::vector<c10::IValue>({input}));
        c10_npu::NPUCachingAllocator::recordStream(output.storage().data_ptr(), stream);
        return HcclRecv(
            output.data_ptr(),
            getNumelForHCCL(output),
            getHcclDataType(output.scalar_type()),
            srcRank,
            comm,
            stream.stream());
      },
      [&](std::vector<c10_npu::NPUStream>& hcclStreams,
          c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {},
      [&](std::vector<c10_npu::NPUStream>& hcclStreams,
          c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work) {
        for (size_t i = 0; i < tensors_.size(); ++i) {
          c10_npu::NPUCachingAllocator::recordStream(tensors_[i].storage().data_ptr(), hcclStreams[i]);
          if (c10_npu::option::OptionsManager::IsMultiStreamMemoryReuse()) {
            work->recorded_outputs_.push_back(std::make_pair(
                tensors_[i].storage().getWeakStorageImpl(), hcclStreams[i]));
          }
          if (!at_npu::native::FormatHelper::IsBaseFormatType(tensors[i])) {
            tensors[i].copy_(tensors_[i], true);
          }
        }
      });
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
  if (rank_ == 0 || !onlyPrintRank0) {
    std::cout << "=============== call all to all v " << std::to_string(rank_) << "================\n";
  }
  std::vector<at::Tensor> inputTensors = {inputTensor};
  std::vector<at::Tensor> outputTensors = {outputTensor};
  int ranks = getSize();
  uint64_t index = inputTensor.numel() / ranks;
  if (outputSplitSizes.empty()) {
    for (int i = 0; i < ranks; i++) {
      inputSplitSizes.push_back(index);
      outputSplitSizes.push_back(index);
    }
  }

  int inputSize = inputSplitSizes.size();
  int outSize = outputSplitSizes.size();
  uint64_t inputCounts[inputSize];
  uint64_t inputSpl[inputSize];
  uint64_t outputCounts[outSize];
  uint64_t outputSpl[outSize];
  inputSpl[0] = 0;
  outputSpl[0] = 0;
  for (int i = 0; i < outSize; i++) {
    outputCounts[i] = outputSplitSizes[i];
    if(i > 0){
        outputSpl[i] = outputSpl[i-1] + outputCounts[i-1];
    }
  }
  for (int i = 0; i < inputSize; i++) {
    inputCounts[i] = inputSplitSizes[i];
    if (i > 0) {
        inputSpl[i] = inputSpl[i-1] + inputCounts[i-1];
    }
  }

  check_npu_tensors_different_devices(inputTensors);
  check_npu_tensors_different_devices(outputTensors);
  return collective(
      inputTensors,
      outputTensors,
      [&](at::Tensor& input,
          at::Tensor& output,
          HcclComm comm,
          c10_npu::NPUStream& stream) {
        RECORD_FUNCTION("HcclAlltoAllV", std::vector<c10::IValue>({input}));
        return hcclAlltoAllV(
            input.data_ptr(),
            inputCounts,
            inputSpl,
            getHcclDataType(input.scalar_type()),
            output.data_ptr(),
            outputCounts,
            outputSpl,
            getHcclDataType(output.scalar_type()),
            comm,
            stream.stream());
      });
}

} // namespace c10d_npu
