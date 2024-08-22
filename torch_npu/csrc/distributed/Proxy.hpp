#pragma once

#include <memory>
#include <string>
#include "Client.hpp"
#include "StoreMessagePacker.hpp"

namespace c10d {
namespace pta {

class ParallelStoreServer;

class Proxy {
public:
    Proxy(const std::string localSocketPath, const std::string host, uint16_t port);
    void Start();
    void Stop();
    int SyncCall();

private:
    void HandleLocalServerMessage(const StoreMessage& message);

    std::unique_ptr<pta::ParallelStoreServer> localServer_;
    std::unique_ptr<pta::Client> tcpClient_;
};

} // namespace pta
} // namespace c10d