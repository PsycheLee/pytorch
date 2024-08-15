// LocalServer.hpp
#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <mutex>
#include <atomic>
#include <condition_variable>
#include <thread>
#include "StoreMessage.hpp"

namespace c10d {
namespace pta {

class LocalServer {
public:
using ProxyCallback = std::function<void(const StoreMessage&)>;
    LocalServer(std::string socketPath, c10::optional<std::size_t> numWorkers);
    virtual ~LocalServer() noexcept;
    void Start();
    void Stop();
    void WaitWorkers(const std::chrono::milliseconds &timeout) noexcept;
    void setProxyCallback(ProxyCallback callback) {
        proxyCallback_ = std::move(callback);
    }

private:
    
    void RunServer();
    void HandleClient(int clientSocket);
    pta::StoreMessage ProcessRequest(int fd, const pta::StoreMessage &request) noexcept;
    pta::StoreMessage ProcessGetRequest(int fd, const pta::StoreMessage &request) noexcept;
    pta::StoreMessage ProcessSetRequest(int fd, const pta::StoreMessage &request) noexcept;
    pta::StoreMessage ProcessAddRequest(int fd, const pta::StoreMessage &request) noexcept;
    pta::StoreMessage ProcessCheckRequest(int fd, const pta::StoreMessage &request) noexcept;
    pta::StoreMessage ProcessDeleteRequest(int fd, const pta::StoreMessage &request) noexcept;
    pta::StoreMessage ProcessCompareSetRequest(int fd, const pta::StoreMessage &request) noexcept;
    pta::StoreMessage ProcessGetNumKeyRequest(int fd, const pta::StoreMessage &request) noexcept;
    pta::StoreMessage ProcessWaitKeysRequest(int fd, const pta::StoreMessage &request) noexcept;
    void InitializeHandlers() noexcept;
    bool CheckAllKeysExistInLock(const std::vector<std::string> &keys) noexcept;

    using RequestHandler = std::function<pta::StoreMessage(int, const pta::StoreMessage &)>;
    std::unordered_map<pta::MessageType, RequestHandler> requestHandlers_;
    std::unordered_map<std::string, std::vector<uint8_t>> keyStore_;
    SpinLock serverLock_;
    std::mutex initWaitMutex_;
    std::condition_variable initWaitCond_;
    std::atomic<bool> workersReady_{ false };
    const c10::optional<std::size_t> numWorkers_;
    const std::string socketPath_;
    const std::string initKey_ = "init/";
    const std::string keyPrefix_ = "/";
    int serverSocket_;
    std::atomic<bool> running_;
    std::thread serverThread_;
    ProxyCallback proxyCallback_;
};

} // namespace pta
} // namespace c10d