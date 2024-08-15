#pragma once

#include <string>
#include <chrono>

#include "StoreMessagePacker.hpp"

namespace c10d {
namespace pta {
class LocalClient {
public:
    explicit LocalClient(std::string socketPath) noexcept;
    int Connect() noexcept;
    int Close() noexcept;
    int SyncCall(const StoreMessage &request, StoreMessage &response) noexcept;
    int SetReceiveTimeout(const std::chrono::milliseconds &value) const noexcept;

private:
    const std::string socketPath_;
    int socketFd_;
};
} // pta
} // c10d