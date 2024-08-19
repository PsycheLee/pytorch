#pragma once

#include <memory>
#include <string>
#include "ParallelTcpStore.hpp"
#include "Client.hpp"

namespace c10d {
namespace pta {

class Proxy {
public:
    Proxy(const std::string& localSocketPath, const std::string& tcpHost, uint16_t tcpPort);
    void Start();
    void Stop();
    void SyncCall();

private:
    void HandleLocalServerMessage(const StoreMessage& message);

    std::unique_ptr<ParallelStoreServer> localServer_;
    std::unique_ptr<Client> tcpClient_;
};

} // namespace pta
} // namespace c10d