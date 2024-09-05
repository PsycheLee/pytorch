#include "ParallelStoreProxy.hpp"
#include "ParallelTcpStore.hpp"
#include "StoreClient.hpp"
#include "c10/util/Exception.h"
#include <stdexcept>
#include "StoreMessagePacker.hpp"

namespace c10d {
namespace pta {
Proxy::Proxy(const std::string localSocketPath, const std::string host, uint16_t port)
    : localServer_{ std::make_unique<pta::ParallelStoreServer>(localSocketPath,
    [this](const StoreMessage &msg) { return this->HandleLocalServerMessage(msg); }) },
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
    StoreMessage response;
    if (tcpClient_->SyncCall(message, response) != 0) {
        throw std::runtime_error("Failed to sync call with TCP server");
    }
    return response;
}
} // namespace pta
} // namespace c10d