/**
 * @copyright Copyright (c) 2024 Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Licensed under the BSD 3-Clause License  (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * https://opensource.org/licenses/BSD-3-Clause
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include <cstdint>
#include <string>
#include <chrono>

#include "StoreMessagePacker.hpp"

namespace c10d {
namespace pta {
class Client {
public:
    Client(const std::string localSocketPath) noexcept;  // for local client
    Client(const std::string host, uint16_t port) noexcept;  // for tcp client
    // Client() noexcept;
    // void init(const std::string localSocketPath) noexcept;
    // void init(const std::string host, uint16_t port) noexcept;
    int Connect() noexcept;
    int Close() noexcept;
    int LocalConnect() noexcept;
    int LocalClose() noexcept;
    int SyncCall(const StoreMessage &request, StoreMessage &response) noexcept;
    int SetReceiveTimeout(const std::chrono::milliseconds &value) const noexcept;

private:
    const std::string localSocketPath_;
    const std::string host_;
    const uint16_t port_;
    int socketFd_;
};
} // pta
} // c10d

