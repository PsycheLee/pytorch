#pragma once

#include <memory>
#include <string>
#include "StoreClient.hpp"
#include "StoreMessagePacker.hpp"
#include "ParallelTcpServer.hpp"

namespace c10d {
namespace pta {
class ParallelStoreServer;
class Proxy {
public:
    Proxy(std::string localSocketPath, const std::string host, uint16_t port);
    virtual ~Proxy() noexcept;
    void Start() noexcept;
    void Stop() noexcept;
    int SyncCall(const pta::StoreMessage &request, pta::StoreMessage &response) noexcept;
    StoreMessage HandleLocalServerMessage(const StoreMessage &message) noexcept;
    StoreMessage HandleLocalCacheMessage(const StoreMessage &message) noexcept;

private:
    std::mutex proxyMutex_;
    std::int64_t cacheAddValueCount_{0};
    std::int64_t cacheGetValueCount_{0};
    std::chrono::milliseconds cacheTimeout_ {std::chrono::milliseconds(10)};
    std::chrono::steady_clock::time_point cacheStartTime_ { std::chrono::steady_clock::now()};
    std::unique_ptr<pta::ParallelStoreServer> localServer_;
    std::unique_ptr<pta::Client> tcpClient_;
};
} // namespace pta
} // namespace c10d