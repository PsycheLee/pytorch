#pragma once
#ifndef PYTORCH_IPCCLIENT_H
#define PYTORCH_IPCCLIENT_H
#include <vector>
#include <string>
#include <iostream>
#include <memory>
#include <mutex>
#include <cstring>
#include <deque>
#include <random>
#include <sstream>
#include "NpuIpcEndPoint.h"
#include "utils.h"
namespace torch_npu {
namespace profiler {
namespace dyno {
constexpr int TYPE_SIZE = 32;
constexpr int jobId = 0;
constexpr int npuId = 0;
constexpr const char *DynoIpcName = "dynolog";
constexpr const int DynoIpcType = 3;
constexpr const int maxIpcRetries = 5;
constexpr const int maxSleepUs = 10000;
struct NpuRequest {
    int type;
    int n;
    int64_t jobId;
    int32_t pids[];
};
struct NpuContext {
    int32_t npu;
    pid_t pid;
    int64_t jobId;
};
struct Metadata {
    size_t size = 0;
    char type[TYPE_SIZE] = "";
};
struct Message {
    Metadata metadata;
    std::unique_ptr<unsigned char[]> buf;
    std::string src;
    template <class T> static std::unique_ptr<Message> ConstructMessage(const T &data, const std::string &type)
    {
        std::unique_ptr<Message> ipcNpuMessage = std::make_unique<Message>(Message());
        if (type.size() + 1 > sizeof(ipcNpuMessage->metadata.type)) {
            TerminateByTorchCheck("Type string is too long to fit in metadata.type");
        }
        auto res = memcpy_s(ipcNpuMessage->metadata.type, sizeof(ipcNpuMessage->metadata.type), type.c_str(), type.size() + 1);
        if (res != 0) {
            TerminateByTorchCheck("Memmcpy message failed !");
        }
#if __cplusplus >= 201703L
        if constexpr (std::is_same<std::string, T>::value == true) {
            ipcNpuMessage->metadata.size = data.size();
            ipcNpuMessage->buf = std::make_unique<unsigned char[]>(ipcNpuMessage->metadata.size);
            auto res = memcpy_s(ipcNpuMessage->buf.get(), ipcNpuMessage->metadata_size, data.c_str(), data.size());
            if (res != 0) {
                TerminateByTorchCheck("Memmcpy message failed !");
            }
            return ipcNpuMessage;
        }
#endif
        static_assert(std::is_trivially_copyable<T>::value);
        ipcNpuMessage->metadata.size = sizeof(data);
        ipcNpuMessage->buf = std::make_unique<unsigned char[]>(ipcNpuMessage->metadata.size);
        auto res = memcpy_s(ipcNpuMessage->buf.get(), ipcNpuMessage->metadata.size, &data, sizeof(data));
        if (res != 0) {
            TerminateByTorchCheck("Memmcpy message failed !");
        }
        return ipcNpuMessage;
    }

    template <class T, class U>
    static std::unique_ptr<Message> ConstructMessage(const T &data, const std::string &type, int n)
    {
        std::unique_ptr<Message> ipcNpuMessage = std::make_unique<Message>(Message());
        if (type.size() + 1 > sizeof(ipcNpuMessage->metadata.type)) {
            TerminateByTorchCheck("Type string is too long to fit in metadata.type");
        }
        auto res = memcpy_s(ipcNpuMessage->metadata.type, sizeof(ipcNpuMessage->metadata.type), type.c_str(), type.size() + 1);
        if (res != 0) {
            TerminateByTorchCheck("Memmcpy message failed !");
        }
        static_assert(std::is_trivially_copyable<T>::value);
        static_assert(std::is_trivially_copyable<U>::value);
        ipcNpuMessage->metadata.size = sizeof(data) + sizeof(U) * n;
        ipcNpuMessage->buf = std::make_unique<unsigned char[]>(ipcNpuMessage->metadata.size);
        auto res = memcpy_s(ipcNpuMessage->buf.get(), ipcNpuMessage->metadata.size, &data, sizeof(data));
        if (res != 0) {
            TerminateByTorchCheck("Memmcpy message failed !");
        }
        return ipcNpuMessage;
    }
};
class IpcClient {
public:
    IpcClient(const IpcClient &) = delete;
    IpcClient &operator = (const IpcClient &) = delete;
    IpcClient() = default;
    int32_t RegisterInstance(int32_t npu);
    std::string IpcClientNpuConfig();

private:
    std::vector<int32_t> pids_ = GetPids();
    NpuIpcEndPoint<0> ep_{ "dynoconfigclient" + GenerateUuidV4() };
    std::mutex dequeLock_;
    std::deque<std::unique_ptr<Message>> msgDynoDeque_;
    std::unique_ptr<Message> ReceiveMessage();
    bool SyncSendMessage(const Message &message, const std::string &destName, int numRetry = 10,
        int seepTimeUs = 10000);
    bool Recv();
    std::unique_ptr<Message> PollRecvMessage(int maxRetry, int sleeTimeUs);
};
} // namespace dyno
} // namespace profiler
} // namespace torch_npu
#endif // PYTORCH_IPCCLIENT_H
