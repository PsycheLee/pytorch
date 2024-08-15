#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <chrono>
#include <thread>

#include "c10/util/Logging.h"
#include "LocalClient.hpp"

namespace c10d {
namespace pta {
static constexpr uint32_t READ_BUF_SZ = 256;

LocalClient::LocalClient(std::string socketPath) noexcept
    : socketPath_{ std::move(socketPath) }, socketFd_{ -1 }
{}

int LocalClient::Connect() noexcept
{
    socketFd_ = socket(AF_UNIX, SOCK_STREAM, 0);
    if (socketFd_ < 0) {
        LOG(ERROR) << "create local client socket failed " << errno << " : " << strerror(errno);
        return -1;
    }

    struct sockaddr_un servAddr {};
    servAddr.sun_family = AF_UNIX;
    strncpy(servAddr.sun_path, socketPath_.c_str(), sizeof(servAddr.sun_path) - 1);

    int lastError = 0;
    auto endTime = std::chrono::steady_clock::now() + std::chrono::minutes(1);
    while (std::chrono::steady_clock::now() < endTime) {
        auto ret = connect(socketFd_, reinterpret_cast<const struct sockaddr *>(&servAddr), sizeof(servAddr));
        if (ret == 0) {
            return 0;
        }

        if (errno != lastError) {
            LOG(ERROR) << "connect socket to local server(" << socketPath_ << ") failed " << errno << " : " <<
                strerror(errno);
            lastError = errno;
        }

        if (errno == ENOENT || errno == ECONNREFUSED) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            continue;
        }

        break;
    }

    return -1;
}

int LocalClient::Close() noexcept
{
    auto ret = close(socketFd_);
    if (ret == 0) {
        socketFd_ = -1;
        return 0;
    }

    LOG(ERROR) << "close socket to local server(" << socketPath_ << ") failed " << errno << " : " <<
        strerror(errno);
    return ret;
}

int LocalClient::SyncCall(const StoreMessage &request, StoreMessage &response) noexcept
{
    auto packedRequest = StoreMessagePacker::Pack(request);
    auto ret = write(socketFd_, packedRequest.data(), packedRequest.size());
    if (ret < 0) {
        LOG(ERROR) << "write data to local server(" << socketPath_ << ") failed " << errno << " : " <<
            strerror(errno);
        return -1;
    }

    uint8_t buffer[READ_BUF_SZ];
    std::vector<uint8_t> responseBuf;

    bool finished = false;
    int result = -1;
    while (!finished) {
        do {
            ret = read(socketFd_, buffer, READ_BUF_SZ);
            if (ret < 0) {
                LOG(ERROR) << "read data from local server(" << socketPath_ << ") failed " << errno << " : " <<
                    strerror(errno);
                return -1;
            }

            responseBuf.insert(responseBuf.end(), buffer, buffer + ret);
        } while (!StoreMessagePacker::Full(responseBuf));

        auto unpackRet = StoreMessagePacker::Unpack(responseBuf, response);
        if (unpackRet < 0L) {
            LOG(ERROR) << "unpack response data from local server(" << socketPath_ << ") failed " << unpackRet;
            finished = true;
            result = -1;
            continue;
        }

        if (response.mt == request.mt) {
            finished = true;
            result = 0;
            continue;
        }

        responseBuf.erase(responseBuf.begin(), responseBuf.begin() + unpackRet);
    }

    return result;
}

int LocalClient::SetReceiveTimeout(const std::chrono::milliseconds &value) const noexcept
{
    if (value == std::chrono::milliseconds::zero()) {
        return 0;
    }
    struct timeval timeoutTV = {
        .tv_sec = static_cast<time_t>(value.count() / 1000),
        .tv_usec = static_cast<suseconds_t>((value.count() % 1000) * 1000)
    };

    auto ret = setsockopt(socketFd_, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<char *>(&timeoutTV), sizeof(timeoutTV));
    if (ret != 0) {
        LOG(ERROR) << "set local connection receive timeout failed: " << errno << " : " << strerror(errno);
    }

    return ret;
}
} // pta
} // c10d