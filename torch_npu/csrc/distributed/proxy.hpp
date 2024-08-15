#pragma once

#include <memory>
#include <string>
#include "LocalServer.hpp"
#include "TcpClient.hpp"

namespace c10d {
namespace pta {

class Proxy {
public:
    Proxy(const std::string& localSocketPath, const std::string& tcpHost, uint16_t tcpPort);
    void Start();
    void Stop();

private:
    void HandleLocalServerMessage(const StoreMessage& message);

    std::unique_ptr<LocalServer> localServer_;
    std::unique_ptr<TcpClient> tcpClient_;
};

} // namespace pta
} // namespace c10d