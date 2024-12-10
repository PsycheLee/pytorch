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
namespace torch_npu{
namespace profiler{
namespace dyno{

constexpr int TYPE_SIZE = 32;
constexpr int jobId = 0;
constexpr int npuId = 0;
constexpr const char* DynoIpcName = "dynolog";
constexpr int maxIpcRetries = 5;
constexpr int maxSleepUs = 10000;
struct NpuRequest {
    int type;
    int n;
    int64_t jobId;
    int32_t pids[];

};
struct NpuContext {
    int32_t gpu;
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
    template<class T>
            static std::unique_ptr<Message> constructMessage(
                    const T& data,
                    const std::string& type) {
                std::unique_ptr<Message> ipcNpuMessage = std::make_unique<Message>(Message());
                memcpy(ipcNpuMessage->metadata.type, type.c_str(), type.size() + 1);
#if __cplusplus >= 201703L
                if constexpr (std::is_same<std::string, T>::value == true) {
                    ipcNpuMessage->metadata.size = data.size();
                    ipcNpuMessage->buf = std::make_unique<unsigned char[]>(ipcNpuMessage->metadata.size);
                    memcpy(ipcNpuMessage->buf.get(), &data.c_str(), ipcNpuMessage->metadata.size);
                    return ipcNpuMessage;
                }
#endif
                static_assert(std::is_trivially_copyable<T>::value);
                ipcNpuMessage->metadata.size = sizeof(data);
                ipcNpuMessage->buf = std::make_unique<unsigned char[]>(ipcNpuMessage->metadata.size);
                memcpy(ipcNpuMessage->buf.get(), &data, ipcNpuMessage->metadata.size);
                return ipcNpuMessage;
            }

    template<class T, class U>
            static std::unique_ptr<Message>
            constructMessage(const T& data, const std::string& type, int n) {
                std::unique_ptr<Message> ipcNpuMessage = std::make_unique<Message>(Message());
                memcpy(ipcNpuMessage->metadata.type, type.c_str(), type.size() + 1);
                static_assert(std::is_trivially_copyable<T>::value);
                static_assert(std::is_trivially_copyable<U>::value);
                ipcNpuMessage->metadata.size = sizeof(data) + sizeof(U) * n;
                ipcNpuMessage->buf = std::make_unique<unsigned char[]>(ipcNpuMessage->metadata.size);
                memcpy(ipcNpuMessage->buf.get(), &data, ipcNpuMessage->metadata.size);
                return ipcNpuMessage;
            }

};
class IpcClient {
public:
    IpcClient(const IpcClient&) = delete;
    IpcClient& operator=(const IpcClient&) = delete;
    IpcClient() = default;
    int32_t registerInstance(int32_t npu);
    std::string ipcClientNpuConfig();

private:
    std::vector<int32_t> pids_ = getPids();
    NpuIpcEndPoint<0> ep_{"dynoconfigclient" + generateUuidV4()};
    std::mutex dequeLock_;
    std::deque<std::unique_ptr<Message>> messageDeque_;
    std::unique_ptr<Message> receiveMessage();
    bool syncSendMessage(
            const Message& message,
            const std::string& destName,
            int numRetry = 10,
            int seepTimeUs = 10000);
    bool recv();
    std::unique_ptr<Message> pollRecvMessage(int maxRetry, int sleeTimeUs);

};
}
}
}




#endif //PYTORCH_IPCCLIENT_H
