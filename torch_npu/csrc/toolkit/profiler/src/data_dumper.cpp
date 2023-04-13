#include <unistd.h>

#include <vector>
#include <map>
#include <fstream>

#include "torch_npu/csrc/toolkit/profiler/inc/data_dumper.h"
#include "torch_npu/csrc/toolkit/profiler/common/utils.h"

namespace torch_npu {
namespace toolkit {
namespace profiler {
DataDumper::DataDumper()
  : path_(""),
    start_(false) {}

DataDumper::~DataDumper() {
  start_.store(false);
}

void DataDumper::Init(const std::string &path, size_t capacity = DEFAULT_RING_BUFFER) {
  path_ = path;
  dataChunkBuf_.Init(capacity);
}

void DataDumper::Start() {
  bool ret = Utils::CreateDir(path_);
  if (ret != true) {
    return;
  }
  if (Thread::Start() != 0) {
    return;
  }
  start_.store(true);
}

void DataDumper::Stop() {
  if (start_.load() == true) {
    start_.store(false);
    Thread::Stop();
  }
}

void DataDumper::SetBufferEmptyEvent() {
  std::lock_guard<std::mutex> lk(cvBufferEmptyMtx_);
  cvBufferEmpty_.notify_all();
}

void DataDumper::WaitBufferEmptyEvent(uint64_t us) {
  std::unique_lock<std::mutex> lk(cvBufferEmptyMtx_);
  cvBufferEmpty_.wait_for(lk, std::chrono::microseconds(us));
}

void DataDumper::Run() {
  std::vector<std::unique_ptr<DumpDataChunk>> dataChunks;
  for (;;) {
    dataChunks.clear();
    DataClassifyGather(dataChunks);
    size_t size = dataChunks.size();
    if (size == 0) {
      SetBufferEmptyEvent();
      if (start_.load() != true) {
        break;
      }
      if (entry_nums_ >= 5) {
        entry_nums_ = 0;
      } else {
        usleep(1000);
      }
      continue;
    }
    Dump(dataChunks);
  }
}

void DataDumper::Flush() {
  if (!start_.load()) {
    return;
  }
  WaitBufferEmptyEvent(5000000);
}

void DataDumper::Report(std::unique_ptr<DumpDataChunk> data) {
  if (!start_.load() || data == nullptr) {
    return;
  }
  if (dataChunkBuf_.Push(std::move(data))) {
    entry_nums_++;
  }
}

void DataDumper::Dump(const std::vector<std::unique_ptr<DumpDataChunk>> &dataChunks) {
  std::ofstream file;
  for (auto &dataChunk : dataChunks) {
    std::string dump_file = path_ + "/" + dataChunk->tag;
    file.open(dump_file, std::ios::out | std::ios::app | std::ios::binary);
    if (!file.is_open()) {
      continue;
    }
    file.write(dataChunk->data.c_str(), dataChunk->data.size());
    file.close();
  }
}

static void DataGather(const std::vector<std::unique_ptr<DumpDataChunk>> &dataChunks, std::unique_ptr<DumpDataChunk> &data) {
  bool firstMsg = true;
  for (auto &dataChunk : dataChunks) {
    if (firstMsg == true) {
      data->deviceId = dataChunk->deviceId;
      data->tag = dataChunk->tag;
      data->data = dataChunk->data;
      firstMsg = false;
    } else {
      data->data += dataChunk->data;
    }
  }
}

void DataDumper::DataClassifyGather(std::vector<std::unique_ptr<DumpDataChunk>> &dataChunks) {
  std::map<std::string, std::vector<std::unique_ptr<DumpDataChunk>>> dataMap;
  uint64_t batchSize = 0;
  while (batchSize < BATCH_MAX_LEN) {
    std::unique_ptr<DumpDataChunk> data = nullptr;
    bool ret = dataChunkBuf_.Pop(data);
    if (!ret) {
      break;
    }
    if (data == nullptr) {
      return;
    }
    batchSize += data->data.size();
    std::string key = data->tag;
    auto iter = dataMap.find(key);
    if (iter == dataMap.end()) {
      std::vector<std::unique_ptr<DumpDataChunk>> newDataChunks;
      newDataChunks.push_back(std::move(data));
      dataMap.insert({
        key, std::vector<std::unique_ptr<DumpDataChunk>> (
          std::make_move_iterator(newDataChunks.begin()),
          std::make_move_iterator(newDataChunks.end())
        )
      });
    } else {
      iter->second.push_back(std::move(data));
    }
  }

  for (auto iter = dataMap.begin(); iter != dataMap.end(); ++iter) {
    if (iter->second.size() > 0) {
      auto fileChunk = std::make_unique<DumpDataChunk>();
      DataGather(iter->second, fileChunk);
      dataChunks.push_back(std::move(fileChunk));
    }
  }
}
} // profiler
} // toolkit
} // torch_npu