#pragma once
#include <thread>
#include <memory>
#include <string>
#include <condition_variable>
#include "StoreClient.hpp"
#include "StoreMessagePacker.hpp"
#include "ParallelTcpServer.hpp"

namespace c10d {
namespace pta {
class ParallelStoreServer;
class Proxy {
public:
    explicit Proxy(const std::string& localSocketPath, const std::string& host, uint16_t port,
        const std::chrono::milliseconds timeout) noexcept;
    void Start() noexcept;
    void Stop() noexcept;
    int SyncCall(const pta::StoreMessage &request, pta::StoreMessage &response) noexcept;
    StoreMessage HandleLocalServerMessage(const int &fd, const pta::StoreMessage &message) noexcept;
    void WriteData(const int &fd, std::vector<uint8_t> &buf, int64_t &unpackSize) noexcept;
    int LoopProcessData() noexcept;

private:
    const std::string host_{};
    const uint16_t port_{ 0 };
    bool running_ { false };
    std::mutex proxyMutex_;
    std::mutex localMutex_;
    std::condition_variable localWaitCond_;
    pta::StoreMessage proxyMsg_;
    std::thread processThread_;
    std::unique_ptr<pta::ParallelStoreServer> localServer_;
    std::unique_ptr<pta::Client> tcpClient_;
};
} // namespace pta
} // namespace c10d