#include "Proxy.hpp"
#include "c10/util/Exception.h"
#include <stdexcept>

namespace c10d {
namespace pta {

Proxy::Proxy(const std::string& localSocketPath, const std::string& tcpHost, uint16_t tcpPort)
    : localServer_(std::make_unique<LocalServer>(localSocketPath, c10::nullopt))
{
    localServer_->setProxyCallback([this](const StoreMessage& msg) {
        this->HandleLocalServerMessage(msg);
    });

    if (!tcpHost.empty() && tcpPort != 0) {
        tcpClient_ = std::make_unique<TcpClient>(tcpHost, tcpPort);
    }
}

void Proxy::Start()
{
    localServer_->Start();
    if (tcpClient_) {
        tcpClient_->Connect();
    }
}

void Proxy::Stop()
{
    localServer_->Stop();
    if (tcpClient_) {
        tcpClient_->Close();
    }
}

void Proxy::HandleLocalServerMessage(const StoreMessage& message)
{
    if (tcpClient_) {
        StoreMessage response;
        tcpClient_->SyncCall(message, response);
        // 如果需要，可以将响应发送回 LocalServer
        // localServer_->HandleResponse(response);
    }
}

} // namespace pta
} // namespace c10d