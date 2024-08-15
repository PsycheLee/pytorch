// LocalServer.cpp
#include "LocalServer.hpp"
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#include "c10/util/Logging.h"

namespace c10d {
namespace pta {

LocalServer::LocalServer(std::string socketPath, c10::optional<std::size_t> numWorkers)
    : numWorkers_(numWorkers), socketPath_(std::move(socketPath)), serverSocket_(-1), running_(false)
{
    InitializeHandlers();
}

LocalServer::~LocalServer() noexcept
{
    Stop();
}

void LocalServer::Start()
{
    serverSocket_ = socket(AF_UNIX, SOCK_STREAM, 0);
    if (serverSocket_ < 0) {
        throw std::runtime_error("Failed to create Unix domain socket");
    }

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, socketPath_.c_str(), sizeof(addr.sun_path) - 1);

    unlink(socketPath_.c_str());  // Remove any existing socket file

    if (bind(serverSocket_, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        close(serverSocket_);
        throw std::runtime_error("Failed to bind Unix domain socket");
    }

    if (listen(serverSocket_, 5) < 0) {
        close(serverSocket_);
        throw std::runtime_error("Failed to listen on Unix domain socket");
    }

    running_ = true;
    serverThread_ = std::thread(&LocalServer::RunServer, this);
}

void LocalServer::Stop()
{
    running_ = false;
    if (serverThread_.joinable()) {
        serverThread_.join();
    }
    if (serverSocket_ >= 0) {
        close(serverSocket_);
        serverSocket_ = -1;
    }
    unlink(socketPath_.c_str());
}

void LocalServer::WaitWorkers(const std::chrono::milliseconds &timeout) noexcept
{
    if (numWorkers_ == c10::nullopt) {
        return;
    }

    const auto start = std::chrono::steady_clock::now();
    while (!workersReady_) {
        std::unique_lock<std::mutex> lockGuard{ initWaitMutex_ };
        if (timeout == Store::kNoTimeout) {
            initWaitCond_.wait(lockGuard);
        } else {
            initWaitCond_.wait_until(lockGuard, start + timeout);
        }
    }
}

void LocalServer::RunServer()
{
    while (running_) {
        int clientSocket = accept(serverSocket_, nullptr, nullptr);
        if (clientSocket < 0) {
            if (errno != EINTR) {
                LOG(ERROR) << "Failed to accept client connection: " << strerror(errno);
            }
            continue;
        }

        std::thread clientThread(&LocalServer::HandleClient, this, clientSocket);
        clientThread.detach();
    }
}

void LocalServer::HandleClient(int clientSocket)
{
    std::vector<uint8_t> buffer(1024);
    while (running_) {
        ssize_t bytesRead = recv(clientSocket, buffer.data(), buffer.size(), 0);
        if (bytesRead <= 0) {
            break;
        }

        StoreMessage request;
        auto unpackResult = StoreMessagePacker::Unpack(buffer, request);
        if (unpackResult <= 0) {
            LOG(ERROR) << "Failed to unpack client request";
            continue;
        }

        StoreMessage response = ProcessRequest(clientSocket, request);
        auto packedResponse = StoreMessagePacker::Pack(response);
        send(clientSocket, packedResponse.data(), packedResponse.size(), 0);
    }
    close(clientSocket);
}

pta::StoreMessage LocalServer::ProcessRequest(int fd, const pta::StoreMessage &request) noexcept
{
    auto pos = requestHandlers_.find(request.mt);
    if (pos != requestHandlers_.end()) {
        auto response = pos->second(fd, request);
        
        // 在成功处理请求后通知 Proxy
        if (proxyCallback_) {
            proxyCallback_(request);
        }
        
        return response;
    }

    LOG(ERROR) << "unsupported message type " << static_cast<uint32_t>(request.mt);
    return request;
}

// Implement other ProcessXXXRequest methods similar to ParallelStoreServer...

void LocalServer::InitializeHandlers() noexcept
{
    requestHandlers_.emplace(pta::MessageType::SET,
        [this](int fd, const pta::StoreMessage &req) { return ProcessSetRequest(fd, req); });
    requestHandlers_.emplace(pta::MessageType::COMPARE_SET,
        [this](int fd, const pta::StoreMessage &req) { return ProcessCompareSetRequest(fd, req); });
    requestHandlers_.emplace(pta::MessageType::GET,
        [this](int fd, const pta::StoreMessage &req) { return ProcessGetRequest(fd, req); });
    requestHandlers_.emplace(pta::MessageType::ADD,
        [this](int fd, const pta::StoreMessage &req) { return ProcessAddRequest(fd, req); });
    requestHandlers_.emplace(pta::MessageType::CHECK,
        [this](int fd, const pta::StoreMessage &req) { return ProcessCheckRequest(fd, req); });
    requestHandlers_.emplace(pta::MessageType::WAIT,
        [this](int fd, const pta::StoreMessage &req) { return ProcessWaitKeysRequest(fd, req); });
    requestHandlers_.emplace(pta::MessageType::GET_NUM_KEYS,
        [this](int fd, const pta::StoreMessage &req) { return ProcessGetNumKeyRequest(fd, req); });
    requestHandlers_.emplace(pta::MessageType::DELETE_KEY,
        [this](int fd, const pta::StoreMessage &req) { return ProcessDeleteRequest(fd, req); });
}

bool LocalServer::CheckAllKeysExistInLock(const std::vector<std::string> &keys) noexcept
{
    return std::all_of(keys.begin(), keys.end(), [this](const std::string &key) { return keyStore_.count(key) > 0; });
}

} // namespace pta
} // namespace c10d