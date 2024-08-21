#include "Proxy.hpp"
#include "ParallelStoreServer.hpp"
#include "c10/util/Exception.h"
#include <stdexcept>

namespace c10d {
namespace pta {

Proxy::Proxy(const std::string& localSocketPath, const std::string& tcpHost, uint16_t tcpPort)
    : localServer_(std::make_unique<ParallelStoreServer>(localSocketPath,
    [this](const StoreMessage& msg) { return this->HandleLocalServerMessage(msg); }
    )),
    tcpClient_(std::make_unique<Client>(tcpHost, tcpPort))
{
}

Proxy::~Proxy()
{
    Stop();
}

void Proxy::Start()
{
    if (tcpClient_->Connect() != 0) {
        throw std::runtime_error("Failed to connect to TCP server");
    }
}

void Proxy::Stop()
{
    tcpClient_->Close();
}

int Proxy::SyncCall(const pta::StoreMessage& request, pta::StoreMessage& response) {
    return tcpClient_->SyncCall(request, response);
}

StoreMessage Proxy::HandleLocalServerMessage(const StoreMessage& message)
{
    StoreMessage response;
    if (tcpClient_->SyncCall(message, response) != 0) {
        throw std::runtime_error("Failed to sync call with TCP server");
    }
    return response;
}

} // namespace pta
} // namespace c10d