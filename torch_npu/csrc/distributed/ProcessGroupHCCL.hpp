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

#pragma once

#include <mutex>
#include <thread>
#include <unordered_map>
#include <c10d/ProcessGroup.hpp>
#include <c10d/Store.hpp>
#include <c10d/Utils.hpp>
#include <c10d/Work.hpp>

#include "third_party/hccl/inc/hccl/hccl.h"
#include "torch_npu/csrc/distributed/HCCLUtils.hpp"
#include "torch_npu/csrc/distributed/Hccl.h"
#include "torch_npu/csrc/npu/Event.h"


namespace c10d_npu {
// Environment variable which controls whether or not wait() is blocking or
// non-blocking.
constexpr const char* HCCL_BLOCKING_WAIT = "HCCL_BLOCKING_WAIT";
constexpr const char* HCCL_BACKEND_NAME = "hccl";

constexpr const char* ENABLE_HCCL_HEALTH_CHECK = "ENABLE_HCCL_HEALTH_CHECK";



// Environment variable which controls whether or not we perform Async Error
// Handling with NCCL.
constexpr const char* HCCL_ASYNC_ERROR_HANDLING = "HCCL_ASYNC_ERROR_HANDLING";

// Environment Variable to control whether Desync Debug is enabled.
// This variable must be set together with NCCL_ASYNC_ERROR_HANDLING.
constexpr const char* HCCL_DESYNC_DEBUG = "HCCL_DESYNC_DEBUG";

constexpr const char* TORCH_HCCL_AVOID_RECORD_STREAMS = "TORCH_HCCL_AVOID_RECORD_STREAMS";
// TearDown mode: tear down process upon error, see `WorkNCCL::handleException`
// Soft mode: just clean up collectives and abort communicators without tearing down process
enum ErrorHandlingMode { NoHandling = 0, TearDown = 1, CleanUpOnly = 2 };
// ProcessGroupHCCL implements HCCL bindings for c10d.
//
// All functions of the class are expected to be called in the same order
// across all processes in the process group.  This is the only way that we
// can guarantee to match up the same calls among all processes.
//
// All HCCL functions provided by this class are asynchronous functions. More
// specifically, each HCCL call is scheduled on a separate runtime stream that
// is different from the current runtime stream. This is for the purpose of
// achieving potentially concurrency and better performance. As a result,
// it is the callers' responsibilty to make sure that the runtime stream their
// code works on needs to wait for the HCCL operation from
// this class.
//
// This can be done by calling:
//
// either WorkHCCL::wait() or WorkHCCL::synchronize(), both achieves the same
// functionality and are synonyms.
//
// Also note that WorkHCCL::finishedGPUExecution() is a helper function only
// provided by ProcessGroupHCCL to check if the HCCL operation of WorkHCCL has
// finished execution on the NPU (not just scheduled).
//
// Example on using the HCCL process group
//
//   ProcessGroupHCCL pg(store, rank, size);
//   std::shared_ptr<WorkNCCL> work = pg.allreduce(tensors);
//
//   // At this point, HCCL kernel has already by queued successfully
//   // Now, let current stream wait for the HCCL to finish, this function is
//   // async operation as well
//
//   work->wait()
//
//   // Now continue on other work in the current stream.

class ProcessGroupHCCL : public c10d::Backend {
public:
  class WorkHCCL : public c10d::Work, 
    public std::enable_shared_from_this<WorkHCCL> {
  public:
    // Constructor takes a list of NPU devices to adapt framework
    // But HCCL support one device only!!!
       WorkHCCL(
        const std::vector<at::Device>& devices,
        int rank,
        c10d::OpType opType,
        uint64_t seq,
        const char* profilingTitle = nullptr,
        const c10::optional<std::vector<at::Tensor>>& inputs = c10::nullopt,
        bool desyncDebug = false);
    WorkHCCL(const WorkHCCL& w);
    ~WorkHCCL() override;

    bool isStarted();
    // Checks if request has completed. In this specific case of HCCL, it checks
    // if the HCCL operation has completed on the NPU in its own HCCL stream.
    // Non-blocking operation.
    bool isCompleted() override;

    bool isSuccess() const override;

    // Same as calling synchronize() for HCCL work.
    bool wait(std::chrono::milliseconds timeout) override;
    void abort() override;
    // Let current stream wait on the completing of the HCCL work
    // Throws on exceptions. Blocking operation, which will wait for work
    // completion.
    void synchronize() override;
    
    void synchronizeStreams();
    void handleException(ErrorHandlingMode asyncErrorHandling);
    // Helper function that checks if the HCCL have finished
    // execution on the NPUs
    bool finishedNPUExecution();
    c10::intrusive_ptr<c10::ivalue::Future> getFuture() override;
    void setException(std::exception_ptr exception_ptr);

    // Helper function that returns True if the WorkNCCL object has timed out
    // and False otherwise.
    // In case of timeout, set exception on the WorkNCCL object.
    bool checkTimeout();

    std::vector<at::Tensor> result() override;

  protected:
    // The cached list of NPU devices to operate on.
    // HCCL support one device per rank only
    std::vector<at::Device> devices_;
    std::shared_ptr<std::vector<c10_npu::NPUEvent>> hcclStartEvents_;

    // The end npu events of HCCL operator tracking this work item on
    // multiple npu devices.
    std::shared_ptr<std::vector<c10_npu::NPUEvent>> hcclEndEvents_;

    // The HCCL communicators used for this work item.
    std::vector<std::shared_ptr<HCCLComm>> hcclComms_;
    std::vector<at::Tensor> barrierTensors_;
    // // The HCCL communicators used for this work item.
    // std::vector<std::shared_ptr<HCCLComm>> hcclComms_;
    // The HCCL communicators used for this work item. on
    // multiple runtime devices. These start npu events are needed by desync
    // debugging if enabled.

    // Clone of blockingWait_ from ProcessGroupHCCL.
    bool blockingWait_ = false;
    bool avoidRecordStreams_ = false;
    // Clone of opTimeout_ from ProcessGroupHCCL.
    std::chrono::milliseconds opTimeout_;

    // Time point representing when the work started.
    std::chrono::time_point<std::chrono::steady_clock> workStartTime_;

    // Record the collective sequential number.
    uint64_t seq_;
    bool startTraceUpdated_{false};
    // Temporarily not implemented
    // virtual std::exception_ptr checkForHCCLErrors(const
    // std::vector<std::shared_ptr<HCCLComm>>& hcclComms) const;
    virtual std::exception_ptr checkForHCCLErrors(
        const std::vector<std::shared_ptr<HCCLComm>>& hcclComms) const;

    friend std::ostream& operator<<(
        std::ostream& output,
        const WorkHCCL& workHCCL);
  private:
    void synchronizeInternal(std::chrono::milliseconds timeout);
    // Checks for HCCL errors and sets an appropriate exception_ptr.
    void checkAndSetException();
    bool startedNPUExecutionInternal() const;
    bool finishedNPUExecutionInternal() const;

    // Temporarily not implemented
    c10::intrusive_ptr<c10d::Store> store_;
    
    // Store a reference to NCCL collective's outputs, used by result and to
    // give a more descriptive message when representing the Work as a string.
    std::shared_ptr<std::vector<at::Tensor>> outputs_;

    std::shared_ptr<std::vector<at::Tensor>> stashed_for_allocator_safety_;

    // The future returned by getFuture.
    c10::intrusive_ptr<at::ivalue::Future> future_;

    friend class ProcessGroupHCCL;
  };

  class CoalescedWorkHCCL
      : public c10d::Work,
        public std::enable_shared_from_this<CoalescedWorkHCCL> {
   public:
    // Constructor takes a list of WorkNCCL works
    CoalescedWorkHCCL(
        std::vector<ProcessGroupHCCL::WorkHCCL> works,
        int rank,
        c10d::OpType opType);

    ~CoalescedWorkHCCL() override;

    // Same as calling synchronize() for NCCL work.
    bool wait(std::chrono::milliseconds timeout = kNoTimeout) override;

   protected:
    // The cached list of CUDA devices to operate on
    std::vector<ProcessGroupHCCL::WorkHCCL> works_;

    friend class ProcessGroupHCCL;
  };

  struct Options : c10d::Backend::Options {
    explicit Options(bool is_high_priority_stream = false);

    // return intrusive_ptr of the object
    static c10::intrusive_ptr<Options> create(
        bool is_high_priority_stream = false) {
      return c10::make_intrusive<Options>(is_high_priority_stream);
    }
    // Schedule NCCL operations on high priority CUDA streams
    bool is_high_priority_stream;
  };

  // If you wish to create multiple process groups, each with a potentially
  // different rank and size, you can do so by passing a new store instance
  // to each one. If you have only a single store object, you can
  // use the `c10d::PrefixStore` to derive scoped instances.
  // This is also what the Python API in torch.distributed does.

  // The process group instance keeps a reference to the store because
  // it may be used long after the constructor runs. In fact, the constructor
  // doesn't create any HCCL communicators. A single HCCL communicator can
  // only be used on a specific set of devices, and are therefore created
  // on-demand when a collective runs. If another collective is executed later,
  // against a different set of devices, the process group creates another NCCL
  // communicator. These HCCL communicators are cached and reused if possible.
  ProcessGroupHCCL(
      const c10::intrusive_ptr<c10d::Store>& store,
      int rank,
      int size,
      c10::intrusive_ptr<Options> options = Options::create());

  // This constructor includes the deprecated `groupName` argument.
  // If you have existing code that uses the `groupName`, you can replace
  // it by specifying a `c10d::PrefixStore(groupName, store)` for store.
  C10_DEPRECATED ProcessGroupHCCL(
      const c10::intrusive_ptr<c10d::Store>& store,
      int rank,
      int size,
      const std::string& groupName,
      c10::intrusive_ptr<Options> options = Options::create())
      : ProcessGroupHCCL(store, rank, size, options) {}

  ~ProcessGroupHCCL() override;

  c10::intrusive_ptr<Options> getOptions() {
    return options_;
  }

  const std::string getBackendName() const {
      return std::string(HCCL_BACKEND_NAME);
  }

  void startCoalescing() override;
  void endCoalescing(
      std::vector<c10::intrusive_ptr<c10d::Work>>& reqs) override;

  c10::intrusive_ptr<c10d::Work> broadcast(
      std::vector<at::Tensor>& tensors,
      const c10d::BroadcastOptions& opts = c10d::BroadcastOptions()) override;

  c10::intrusive_ptr<c10d::Work> allreduce(
      std::vector<at::Tensor>& tensors,
      const c10d::AllreduceOptions& opts = c10d::AllreduceOptions()) override;

  c10::intrusive_ptr<c10d::Work> allreduce_out(
    std::vector<at::Tensor>& inputs,
    std::vector<at::Tensor>& outputs,
    int64_t fusion_id,
    const c10d::AllreduceOptions& opts = c10d::AllreduceOptions());

  c10::intrusive_ptr<c10d::Work> allreduce_coalesced(
      std::vector<at::Tensor>& tensors,
      const c10d::AllreduceCoalescedOptions& opts =
          c10d::AllreduceCoalescedOptions()) override;

  c10::intrusive_ptr<c10d::Work> reduce(
      std::vector<at::Tensor>& tensors,
      const c10d::ReduceOptions& opts = c10d::ReduceOptions()) override;

  c10::intrusive_ptr<c10d::Work> allgather(
      std::vector<std::vector<at::Tensor>>& outputTensors,
      std::vector<at::Tensor>& inputTensors,
      const c10d::AllgatherOptions& opts = c10d::AllgatherOptions()) override;

  c10::intrusive_ptr<c10d::Work> _allgather_base(
      at::Tensor& outputbuffer,
      at::Tensor& inputbuffer,
      const c10d::AllgatherOptions& opts = c10d::AllgatherOptions()) override;

  c10::intrusive_ptr<c10d::Work> reduce_scatter(
      std::vector<at::Tensor>& outputTensors,
      std::vector<std::vector<at::Tensor>>& inputTensors,
      const c10d::ReduceScatterOptions& opts = c10d::ReduceScatterOptions()) override;

  c10::intrusive_ptr<c10d::Work> barrier(
      const c10d::BarrierOptions& opts = c10d::BarrierOptions()) override;

  static void groupStart();

  static void groupEnd();
  // Unsupported Ops
  c10::intrusive_ptr<c10d::Work> gather(
      std::vector<std::vector<at::Tensor>>& outputTensors,
      std::vector<at::Tensor>& inputTensors,
      const c10d::GatherOptions& opts = c10d::GatherOptions()) override;

  c10::intrusive_ptr<c10d::Work> scatter(
      std::vector<at::Tensor>& outputTensors,
      std::vector<std::vector<at::Tensor>>& inputTensors,
      const c10d::ScatterOptions& opts = c10d::ScatterOptions()) override;

  c10::intrusive_ptr<c10d::Work> send(
      std::vector<at::Tensor>& tensors,
      int dstRank,
      int tag) override;

  c10::intrusive_ptr<c10d::Work> recv(
      std::vector<at::Tensor>& tensors,
      int srcRank,
      int tag) override;

  c10::intrusive_ptr<c10d::Work> recvAnysource(
      std::vector<at::Tensor>& tensors,
      int tag) override;

  c10::intrusive_ptr<c10d::Work> alltoall_base(
      at::Tensor& outputTensor,
      at::Tensor& inputTensor,
      std::vector<int64_t>& outputSplitSizes,
      std::vector<int64_t>& inputSplitSizes,
      const c10d::AllToAllOptions& opts = c10d::AllToAllOptions()) override;

  static const int64_t kProcessGroupHCCLOpTimeoutMillis;

  // Agrees on an initial sequence number for the whole group by having rank 0
  // create it and broadcast it to other ranks using the store.
  void setSequenceNumberForGroup() override;

  // Retrieves the current sequence number for the whole group, which should be
  // in sync. If the returned number is not consistent across the group, it
  // may indicate that there is some sort of collective desynchronization.
  uint64_t getSequenceNumberForGroup() override;
  void abort(c10::optional<std::string> abortReason = c10::nullopt);
protected:
  // Helper that broadcasts HCCL Master ID to all ranks through the store
  void broadcastUniqueHCCLID(
      hcclUniqueId* hcclID,
      bool isSingleP2POp,
      const std::string& devicesKey,
      int p2pRank);
  // Helper that either looks up the cached HCCL communicators or creates
  // a new set of NCCL communicators as a cache entry
  std::vector<std::shared_ptr<HCCLComm>>& getHCCLComm(
      const std::string& devicesKey,
      const std::vector<at::Device>& devices,
      c10d::OpType opType,
      int p2pRank = 0,
      bool isSendRecvSelf = false);
  // Wrapper method which can be overridden for tests.
  virtual std::exception_ptr checkForHCCLErrors(
      const std::vector<std::shared_ptr<HCCLComm>>& hcclComms);
  virtual c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL> initWork(
      std::vector<at::Device> devices,
      int rank,
      c10d::OpType opType,
      const char* profilingTitle=nullptr,
      const c10::optional<std::vector<at::Tensor>>& inputs = c10::nullopt);

  virtual c10::intrusive_ptr<ProcessGroupHCCL::CoalescedWorkHCCL>
  initCoalescedWork(
      const std::vector<c10::intrusive_ptr<c10d::Work>>& works,
      int rank,
      c10d::OpType opType);
private:

  template <typename Fn>
  c10::intrusive_ptr<c10d::Work> collective(
      std::vector<at::Tensor>& input,
      std::vector<at::Tensor>& output,
      Fn fn,
      c10d::OpType opType,
      const char* profilingTitle = nullptr);
  template <typename Fn, typename PreProcess, typename PostProcess>
  c10::intrusive_ptr<c10d::Work> collective(
      std::vector<at::Tensor>& input,
      std::vector<at::Tensor>& output,
      Fn fn,
      PreProcess pre,
      PostProcess post,
      c10d::OpType opType,
      const char* profilingTitle = nullptr);

  template <typename Fn>
  c10::intrusive_ptr<c10d::Work> pointToPoint(
      std::vector<at::Tensor>& tensor,
      Fn fn,
      int peer,
      c10d::OpType opType,
      const char* profilingTitle = nullptr);
  template <typename Fn, typename PreProcess, typename PostProcess>
  c10::intrusive_ptr<c10d::Work> pointToPoint(
      std::vector<at::Tensor>& tensor,
      Fn fn,
      int peer,
      c10d::OpType opType,
      PreProcess pre,
      PostProcess post,
      const char* profilingTitle);

  static std::exception_ptr checkForHCCLErrorsInternal(
      const std::vector<std::shared_ptr<HCCLComm>>& hcclComms);

  void hcclCommWatchdog();

  // Performs a health check by initializing dummy NCCL communicators and then
  // destroying them. This will help indicate and signal any NCCL-related issues
  // prior to the first collective. The actual initialization and subsequent
  // destruction is ran on a separate thread and the main thread is signalled
  // about timeouts/errors to report to the application.
  void runHealthCheck();


  void destroyHCCLComms(const std::string& devHCCLCommMapKey);

  // Watchdog's inside loop.
  // Takes care of cleaning up completed work, and aborting upon failure or timeout.
  void workCleanupLoop();

  // Desync debug helper
  void logWorkStart(WorkHCCL& work);

  // Desync debug helper
  void logWorkEnd(WorkHCCL& work);

 protected:
  static const int64_t kWatchdogThreadSleepMillis;

  // The store is used to broadcast the HCCL Master ID of rank 0.
  c10::intrusive_ptr<c10d::Store> store_;
  bool storeError_{false};
  const c10::intrusive_ptr<Options> options_;

  // The number of HCCL communicators that have been created during
  // the lifetime of this process group. This sequence number is
  // used to scope keys used in the store.
  uint64_t hcclCommCounter_{0};
  const std::string traceKeyStart_;
  const std::string traceKeyEnd_;
  // The HCCL communicator that the process group has cached.
  // The key is a list of NPU devices that an operation is operating on
  // The NPU devices are stored in a device sequence and the cache NCCL
  // communicator is associated with this NPU device sequence

  // e.g. If the process group op only uses device 0, then the value of
  // the used device string stored (value of the hashmap) would be "0".

  //      If the process group op uses device 0 - 7 and the each tensor of the
  //      input tensor list is on device, 0, 1, 2, 3, 4, 5, 6, 7 separately,
  //      then the value of the used device string (key) stored would be
  //      "0,1,2,3,4,5,6,7"

  //      If the process group op uses device 0 - 7 and the each tensor of the
  //      input tensor list is on device, 0, 4, 5, 6, 7, 1, 2, 3 separately,
  //      then the value of the used device string stored would be
  //      "0,4,5,6,7,1,2,3"
  //
  //      Note that the order of the device for the tensor list matters.
  std::unordered_map<std::string, std::vector<std::shared_ptr<HCCLComm>>>
      devHCCLCommMap_;
  // Map from ncclUniqueId to appropriate communicator.
  std::unordered_map<std::string, std::vector<std::shared_ptr<HCCLComm>>>
      hcclIdToCommMap_;
  // Mutex to guard maps like devHCCLCommMap_.
  std::mutex mutex_;

  // Watchdog thread which looks for errors on the cached NCCL communicators.
  std::thread hcclCommWatchdogThread_;

  // Whether or not we should terminate the watchdog and workCleanup threads.
  std::atomic<bool> terminateProcessGroup_;

  // Mutex to Guard workMetaList_
  std::mutex workMetaListMutex_;

  // Condition Variable for watchdog thread sleep
  std::condition_variable workMetaListCV_;

 std::list<ProcessGroupHCCL::WorkHCCL> workMetaList_;
void workEnqueue(c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>);

std::unordered_map<std::string, std::vector<c10_npu::NPUStream>>
      hcclStreams_;

  // The CUDA events used to sync NCCL streams
  std::unordered_map<std::string, std::vector<c10_npu::NPUEvent>> hcclEvents_;

  // Device Indexes used for all collectives in this group
  std::set<int> usedDeviceIdxs_;

  // Flag to denote if a coalescing groupStart/groupEnd block is active
  bool coalescing_active_ = false;

  // Stores device indexes for all collectives run inside a coalescing block
  std::vector<std::vector<at::Device>> coalescedDevices_;

static std::unordered_map<std::string, ssize_t> pgUniqueHCCLIDCnt_;

  static std::unordered_map<std::string, ssize_t> processGroupCounterMap_;

  // Whether or not wait() and synchronize() are blocking operations that wait
  // for the operation to complete.
  bool blockingWait_ = false;

  ErrorHandlingMode asyncErrorHandling_ = NoHandling;

  // Whether or not to enable timeout root cause analysis.
  bool desyncDebug_;

  // Whether or not TORCH_NCCL_AVOID_RECORD_STREAMS was set
  bool avoidRecordStreams_ = false;

  std::unordered_set<std::string> abortedComms_;

  // The number of active ncclGroupStart() calls. This counter will be increased
  // by 1 when ncclGroupStart() is called and decreased by 1 when ncclGroupEnd()
  // is called.
  static thread_local uint64_t hcclActiveGroupCounter_;

  // Counting for the sequential number of NCCL collective call.
  uint64_t seq_{0};

  std::exception_ptr watchDogException_ = nullptr;

};
} // namespace c10d_npu
