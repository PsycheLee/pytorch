#include "ParallelStoreProxy.hpp"
#include "ParallelTcpStore.hpp"
#include "StoreClient.hpp"
#include "c10/util/Exception.h"
#include <stdexcept>
#include "StoreMessagePacker.hpp"
#include "ParallelTcpServer.hpp"

namespace c10d {
namespace pta {
Proxy::Proxy(const std::string& localSocketPath, const std::string& host, uint16_t port) noexcept
    : localServer_{ std::make_unique<pta::ParallelStoreServer>(localSocketPath,
    [this](const StoreMessage &msg) { return this->HandleLocalServerMessage(msg); },
    [this](const StoreMessage &msg) { return this->HandleLocalCacheMessage(msg); }) },
      tcpClient_{ std::make_unique<pta::Client>(host, port) }
{}

void Proxy::Start() noexcept
{
    if (tcpClient_->Connect() != 0) {
        throw std::runtime_error("Failed to connect to TCP server");
    }
}

void Proxy::Stop() noexcept
{
    tcpClient_->Close();
}

int Proxy::SyncCall(const pta::StoreMessage &request, pta::StoreMessage &response) noexcept
{
    return tcpClient_->SyncCall(request, response);
}

StoreMessage Proxy::HandleLocalServerMessage(const StoreMessage &message) noexcept
{
    std::lock_guard<std::mutex> localGuard {proxyMutex_};
    StoreMessage response;
    if (tcpClient_->SyncCall(message, response) != 0) {
        throw std::runtime_error("Failed to sync call with TCP server");
    }
    return response;
}

StoreMessage Proxy::HandleLocalCacheMessage(const StoreMessage &message) noexcept
{
    /* STORE_BASED_BARRIER_PREFIX = "store_based_barrier_key" */
    std::string barrierPrefix = "store_based_barrier_key";
    size_t prefixPos = message.keys[0].find(barrierPrefix);
    if (prefixPos != std::string::npos) {
        auto delta = pta::StoreMessagePacker::UnpackPod<int64_t>(message.values[0]);
        cacheAddValueCount_ += delta;

        auto endTime = std::chrono::steady_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - cacheStartTime_);
        if (duration.count() > cacheTimeout_.count()) {
            pta::StoreMessage request{pta::MessageType::ADD, message.keys[0], pta::StoreMessagePacker::PackPod(cacheAddValueCount_)};
            StoreMessage response;
            {
                std::lock_guard<std::mutex> localGuard{proxyMutex_};
                if (tcpClient_->SyncCall(request, response) != 0) {
                    throw std::runtime_error("Failed to sync call with TCP server");
                }
            }
            auto rspDelta = pta::StoreMessagePacker::UnpackPod<int64_t>(response.values[0]);
            cacheGetValueCount_ = rspDelta;
            cacheStartTime_ = std::chrono::steady_clock::now();
            cacheAddValueCount_ = 0;
            return response;
        }
        return {pta::MessageType::ADD, pta::StoreMessagePacker::PackPod(cacheGetValueCount_)};
    } else {
        return HandleLocalServerMessage(message);
    }
}

} // namespace pta
} // namespace c10d