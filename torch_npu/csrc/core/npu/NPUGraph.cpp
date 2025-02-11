#include "torch_npu/csrc/core/npu/NPUGraph.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#include <ATen/Functions.h>
#include <torch/csrc/Exceptions.h>

namespace c10_npu {

static bool _npu_graphs_debug = false;
constexpr int kSynchronizeBusyWaitMillis = 10;

MempoolId_t graph_pool_handle() {
  // Sets just the second value, to distinguish it from MempoolId_ts created from
  // aclmdlGetCaptureInfo id_s in capture_begin.
  //  auto new_pool = c10::cuda::MemPool();
  //  return new_pool.id();

  MempoolId_t ids = {1, 0};
  return ids;
}

/**
 * Note [CUDA Graph Wrapper Class]
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 * Q: Why do we need graph capture and launch bindings in Pytorch?
 *    Why can't they live in a user extension, for example?
 *
 * A1: Convenience.
 * A2: To ensure valid numerics on replay, some native CUDA ops (like RNG ops with
 *     CPU statefulness) need cooperation from the capture and replay bindings
 *     (see Note [CUDA Graph-safe RNG states] in CUDAGeneratorImpl.h).
 *
 *     We can't expect users to know about this cooperation.  If users write capture
 *     bindings naively in an extension, they likely won't interact with the native
 *     ops properly.  Their graphs would yield invalid numerics on replay.
 */

/**
 * Note [Interaction with CUDA graph capture] in CUDACachingAllocator.cpp
 * describes memory management for captures.
 */

std::atomic<int> NPUGraph::pending_event_queries = 0;

// Track any outstanding event queries that could happen e.g., in a NCCL watchdog so that they
// can be resolved before the capture begins. Note that event queries are not allowed during a
// graph capture in the default capture mode.
void NPUGraph::inc_pending_event_queries() {
  pending_event_queries++;
}

void NPUGraph::dec_pending_event_queries() {
  TORCH_INTERNAL_ASSERT(pending_event_queries > 0,
    "Attempted to decrement the number of outstanding events to be queried, but it was <= 0.");
  pending_event_queries--;
}

int NPUGraph::num_pending_event_queries() {
  return pending_event_queries;
}

NPUGraph::NPUGraph()
  // NPUStreams may not be default-constructed.
  : capture_stream_(c10_npu::getCurrentNPUStream()) {
}

void NPUGraph::capture_begin(MempoolId_t pool/*=0*/, aclmdlCaptureMode capture_mode) {
  TORCH_CHECK(!has_graph_exec_,
              "This NPUGraph instance already owns a captured graph. "
              "To capture a new graph, create a new instance.");

  auto stream = c10_npu::getCurrentNPUStream();

  TORCH_CHECK(stream != c10_npu::getDefaultNPUStream(),
              "NPU graphs must be captured on a non-default stream. "
              "(However, after capture, it's ok to replay them on the "
              "default stream.)");

  capture_stream_ = stream;
  capture_dev_ = c10_npu::current_device();

  if (pool.first != 0 || pool.second != 0) {
    // Either value being nonzero means the user supplied a pool to share.
    // But only one should be nonzero.
    // If pool was created by another graph's capture_begin, first should be nonzero.
    // If pool was created by graph_pool_handle, second should be nonzero.
    TORCH_INTERNAL_ASSERT(!(pool.first && pool.second));
    mempool_id_ = pool;
  } else {
    // User did not ask us to share a mempool. Create graph pool handle using is_user_created=false.
    // Sets just the first value, to distinguish it from MempoolId_ts created by graph_pool_handle().
    //    auto mempool = c10::cuda::MemPool({}, false);
    //    mempool_id_ = mempool.id();
    MempoolId_t ids = {1, 0};
    mempool_id_ = ids;
    TORCH_INTERNAL_ASSERT(mempool_id_.first > 0);
  }

  // Addendum: beginAllocateStreamToPool is now called before cudaStreamBeginCapture to prevent an
  // autograd thread's free() call triggering an invalid cudaEventRecord in the caching allocator
  // due to the capture status being updated _after_ a capture had already started.
//  c10::cuda::CUDACachingAllocator::beginAllocateToPool(capture_dev_, mempool_id_, [this](cudaStream_t stream) {
//      cudaStreamCaptureStatus status;
//      CaptureId_t stream_capture_id;
//      AT_CUDA_CHECK(aclmdlGetCaptureInfo(stream, &status, &stream_capture_id));
//      return status == cudaStreamCaptureStatus::cudaStreamCaptureStatusActive && stream_capture_id == capture_id_;
//  });

  // At this point, any NCCL watchdogs should be aware that we are in capture mode
  // and therefore should not enqueue any additional work that could be event-queried.
  // We still must wait on any existing work that has not been cleaned up.
  while (num_pending_event_queries()) {
    TORCH_WARN_ONCE("Waiting for pending NCCL work to finish before starting graph capture.");
    std::this_thread::sleep_for(
      std::chrono::milliseconds(kSynchronizeBusyWaitMillis));
  }

  // cudaStreamCaptureModeGlobal is the most conservative option to
  // prevent potentially unsafe CUDA API calls during capture.  See
  // https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html#group__CUDART__STREAM_1g9d0535d93a214cbf126835257b16ba85
  NPU_CHECK_ERROR(aclmdlBeginCapture(capture_stream_, capture_mode));

  aclmdlCaptureStatus status;
//  NPU_CHECK_ERROR(aclmdlGetCaptureInfo(stream, &status, &capture_id_));
//  TORCH_INTERNAL_ASSERT(status == aclmdlCaptureStatus::ACL_MODEL_CAPTURE_STATUS_ACTIVE);

}

void NPUGraph::capture_end() {
  auto stream = c10_npu::getCurrentNPUStream();

  TORCH_CHECK(stream == capture_stream_,
              "Capture must end on the same stream it began on.");

  NPU_CHECK_ERROR(aclmdlEndCapture(capture_stream_, &model_id_));

//  c10::cuda::CUDACachingAllocator::endAllocateToPool(capture_dev_, mempool_id_);

//  TORCH_CHECK(graph_ != NULL, "Invalid capture.");
  has_graph_ = true;

  // In typical graph usage some tensors (e.g. the tensors used for graph IO) are not freed
  // between replays.
  // If Pytorch compiles and runs with a CUDA 11.4+ toolkit, there's a chance the allocator backend
  // is cudaMallocAsync.
  // cudaMallocAsync is generally graph-safe, but if some tensors are not freed between replays,
  // the graph's internal bookkeeping requires that we instantiate with
  // cudaGraphInstantiateFlagAutoFreeOnLaunch. See
  // cudaGraphLaunch
  // https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH.html#group__CUDART__GRAPH_1g1accfe1da0c605a577c22d9751a09597
  // cudaGraphInstantiateWithFlags
  // https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH.html#group__CUDART__GRAPH_1ga2c652a24ba93e52b99a47bec0888233
//#if (defined(CUDA_VERSION) && CUDA_VERSION >= 11040)
//  int version;
//  AT_CUDA_CHECK(cudaDriverGetVersion(&version));
//  if (version < 11040) {
//#endif
//    // Trailing NULL, NULL, 0 arguments were recommended by Cuda driver people,
//    // who prefer not to report error message through these arguments moving forward
//    // (they prefer return value, or errors on api calls internal to the capture)
//#if (defined(CUDA_VERSION) && CUDA_VERSION >= 12000)
//    AT_CUDA_CHECK(cudaGraphInstantiate(&graph_exec_, graph_, 0));
//#else
//    AT_CUDA_CHECK(cudaGraphInstantiate(&graph_exec_, graph_, NULL, NULL, 0));
//#endif
//#if (defined(CUDA_VERSION) && CUDA_VERSION >= 11040)
//  } else {
//    AT_CUDA_CHECK(cudaGraphInstantiateWithFlags(&graph_exec_,
//                                                graph_,
//                                                cudaGraphInstantiateFlagAutoFreeOnLaunch));
//  }
//#endif

  has_graph_exec_ = true;

  uint32_t numNPUGraphNodes = 0;
  NPU_CHECK_ERROR(aclmdlGetNodes(model_id_, &numNPUGraphNodes));
  if (numNPUGraphNodes == 0) {
      TORCH_WARN("The CUDA Graph is empty. This usually means that the graph was ",
                 "attempted to be captured on wrong device or stream.");
  }

  // check if debug path is set
  if (!_npu_graphs_debug) {
    // Now that we've instantiated graph_ into graph_exec_,
    // we don't need graph_ anymore.
    has_graph_ = false;
  } else {
    TORCH_WARN("DEBUG: TORCH_CUDAGRAPHS_DEBUG_PATH detected. graph_ will not be freed until debug_dump is called.");
  }
}

void NPUGraph::replay() {
  TORCH_CHECK(has_graph_exec_,
              "Called NPUGraph::replay without a preceding successful capture.");

  c10::OptionalDeviceGuard device_guard{capture_stream_.device()};


  // graph_exec_ may be replayed in any stream.
  aclmdlDataset *inputs = aclmdlCreateDataset();
  aclmdlDataset *outputs = aclmdlCreateDataset();
  NPU_CHECK_ERROR(aclmdlExecuteAsync(model_id_, inputs, outputs, c10_npu::getCurrentNPUStream()));

  int version;
//  AT_CUDA_CHECK(cudaDriverGetVersion(&version));
//  if (version < 11040) {
//    // Workaround for bug in libcuda.so that causes replayed graphs with
//    // certain topologies to be corrupted (kernels elided, internal syncs
//    // ignored) when replayed back to back without a sync in between.
//    // The bug is fixed in CUDA 11.4+.
//    AT_CUDA_CHECK(cudaDeviceSynchronize());
//  }
}

void NPUGraph::enable_debug_mode() {
  _npu_graphs_debug = true;
}

void NPUGraph::debug_dump(const std::string& debug_path) {
#if (defined(CUDA_VERSION) && CUDA_VERSION >= 11030)|| defined(USE_ROCM)
  if (_npu_graphs_debug) {
    TORCH_WARN("DEBUG: calling debug_dump()");
    if (has_graph_) {
      TORCH_WARN("DEBUG: calling cudaGraphDebugDotPrint() with ", debug_path);
//      C10_CUDA_CHECK_WARN(cudaGraphDebugDotPrint(graph_, debug_path.c_str(), cudaGraphDebugDotFlagsVerbose)); // most verbose output
//      NPU_CHECK_ERROR(cudaGraphDestroy(graph_));
      has_graph_ = false;
    }
  } else {
    TORCH_WARN("CUDA Graphs debug not enabled, set with torch._C._cuda_enable_graphs_debug_mode");
  }
#else
  TORCH_CHECK(false, "CUDA graphs may only be used in Pytorch built with CUDA >= 11.3 or ROCM >= 5.6");
#endif
}

void NPUGraph::reset() {
  // I'd prefer these checks throw exceptions, not print warnings,
  // but the destructor calls reset(), and at least one CI build
  // refuses to compile with a throwing destructor.
  //
  // Instead of calling reset() in the destructor to clean up, I could
  // call reset() in the __del__ method of a thin Python wrapper,
  // in which case reset would be allowed to throw exceptions.
  // But Stackoverflow does not like user-defined __del__.
  // __del__ prevents Graph instances from EVER being garbage collected
  // if they participate in a reference cycle.
  // And exceptions thrown in __del__ only print a warning anyway.
  //
  // Calling reset() in the C++ destructor, with warnings instead of exceptions
  // if calls fail, is the compromise we chose.
  //
  // If capture_begin, the capture, or capture_end failed at some point, this NPUGraph, the generator,
  // and the allocator could end up in all kinds of weird states depending where failure occurred.
  // If the user catches the failure exception in a script, or is running in REPL or (god forbid)
  // a Jupyter notebook, I don't see an easy way for reset() to gracefully fix all such possible error states.
  if (has_graph_ || has_graph_exec_) {
    // notifyCaptureDestroy may throw. How should we handle this?
//    c10::cuda::CUDACachingAllocator::releasePool(capture_dev_, mempool_id_);
  }
  if (has_graph_) {
//    C10_CUDA_CHECK_WARN(cudaGraphDestroy(graph_));
    has_graph_ = false;
  }
  if (has_graph_exec_) {
    NPU_CHECK_ERROR(aclmdlUnload(model_id_));
    has_graph_exec_ = false;
  }
}

// Returns an id another graph's capture_begin can use to share the same memory pool as this graph.
MempoolId_t NPUGraph::pool() {
TORCH_CHECK(has_graph_exec_,
              "Called NPUGraph::pool() without a preceding successful capture.");
  return mempool_id_;
}

NPUGraph::~NPUGraph() {
  reset();
}

} // namespace c10_npu
