#ifndef TORCH_NPU_TOOLKIT_PROFILER_DATA_DUMPER_INC
#define TORCH_NPU_TOOLKIT_PROFILER_DATA_DUMPER_INC
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <condition_variable>

#include "torch_npu/csrc/toolkit/profiler/common/thread.h"
#include "torch_npu/csrc/toolkit/profiler/common/ring_buffer.h"

namespace torch_npu {
namespace toolkit {
namespace profiler {
constexpr uint32_t DEFAULT_RING_BUFFER = 1024;
constexpr uint32_t BATCH_MAX_LEN = 5 * 1024 * 1024; // 5 MB

struct DumpDataChunk {
  DumpDataChunk(uint32_t devId = 0, std::string tagName = "")
    : deviceId(devId),
      tag(tagName),
      data("") {}

  int32_t deviceId;
  std::string tag;
  std::string data;
};

class DataDumper : public Thread {
public:
  explicit DataDumper();
  virtual ~DataDumper();
  void Init(const std::string &path, size_t capacity);
  void Flush();
  void Report(std::unique_ptr<DumpDataChunk> data);
  void Start();
  void Stop();

private:
  void Dump(const std::vector<std::unique_ptr<DumpDataChunk>> &dataChunks);
  void Run();
  void DataClassifyGather(std::vector<std::unique_ptr<DumpDataChunk>> &dataChunks);
  void SetBufferEmptyEvent();
  void WaitBufferEmptyEvent(uint64_t us);

private:
  std::string path_;
  std::atomic<bool> start_;
  std::atomic<uint32_t> entry_nums_;
  std::mutex cvBufferEmptyMtx_;
  std::condition_variable cvBufferEmpty_;
  RingBuffer<std::unique_ptr<DumpDataChunk>> dataChunkBuf_;
};
} // profiler
} // toolkit
} // torch_npu

#endif
