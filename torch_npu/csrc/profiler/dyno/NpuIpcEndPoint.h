//
// Created by liyou on 2024/11/30.
//
#pragma once
#ifndef PYTORCH_UTILS_H
#define PYTORCH_UTILS_H
#include <iostream>
#include <cstdlib>
#include <sys/stat.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <cstring>
#include <stdexcept>
#include <string>
#include <memory>
#include <vector>
#include <c10/util/Exception.h>
namespace torch_npu{
namespace profiler{
namespace dyno{
using fileDesT = int;
constexpr const char  strEndChar = '\0';
constexpr static int socketFdChmod = 0666;
// Define dyno work process terminate function and message
[[noreturn]] inline void terminate_by_torch_check(const std::string& msg) {
    TORCH_CHECK(false, msg);
}

struct NpuPayLoad{
    size_t size;
    void * data;
    NpuPayLoad(size_t size, void* data): size(size), data(data){}
};
template<size_t MaxNumFileDes = 0>
struct NpuIpcEndPointCtxt{
    struct sockaddr_un messageName;
    size_t messageLen;
    fileDesT * fileDesPtr;
    struct msghdr msghdr;
    std::vector<struct iovec> iov;
    char ancillaryBuf[CMSG_SPACE(MaxNumFileDes * sizeof(fileDesT))];
    explicit NpuIpcEndPointCtxt(size_t num): iov(std::vector<struct iovec>(num)) {};
};

template<size_t MaxNumFileDes = 0>
class NpuIpcEndPoint final {
    using Ctxt = NpuIpcEndPointCtxt<MaxNumFileDes>;
public:
    constexpr static size_t addressMaxLen = 108 -2; // Max unix socket path length
    explicit NpuIpcEndPoint(const std::string& addressName){
        socketFd = socket(AF_UNIX, SOCK_DGRAM, 0);
        if (socketFd == -1){
            throw std::runtime_error(std::strerror(errno));
        }
        struct sockaddr_un address;
        size_t addressLen = setSocketAdress(addressName, address);
        if (address.sun_path[0] != strEndChar){
            unlink(address.sun_path);
        }
        int res = bind(socketFd, (const struct sockaddr*)&address, addressLen);
        if (res == -1){
            throw std::runtime_error(std::strerror(errno));
        }
        if (address.sun_path[0] != strEndChar){
            chmod(address.sun_path, socketFdChmod);
        }
    }

    ~NpuIpcEndPoint(){
        close(socketFd);
    }

     [[nodiscard]] auto buildSendNpuCtxt(
            const std::string& desAddrName,
            const std::vector<NpuPayLoad>& npuPayLoad,
            const std::vector<fileDesT>& fileDes){

        if (fileDes.size() > MaxNumFileDes){
            terminate_by_torch_check("Request to fill more than max connections");
        }
        if (desAddrName.empty()){
            terminate_by_torch_check("Can not send to dest point, because dest socket name is empty");
        }
        auto ctxt = buildNpuCtxt_(npuPayLoad, fileDes.size());
        ctxt->msghdr.msg_namelen = setSocketAdress(desAddrName, ctxt->messageName);
        if (!fileDes.empty()){
            memcpy(ctxt->fileDesPtr, fileDes.data(), fileDes.size() * sizeof(int));
        }
         return ctxt;
    }

    [[nodiscard]] bool trySendMessage(
            Ctxt const& ctxt,
            bool retryOnConnRefused = true){
        ssize_t ret = sendmsg(socketFd, &ctxt.msghdr, MSG_DONTWAIT);
        if (ret > 0){
            return true;
        }
        if (ret == -1 && (errno == EAGAIN || errno == EWOULDBLOCK)){
            return false;
        }
        if (ret == -1 && retryOnConnRefused && errno == ECONNREFUSED){
            return false;
        }
        throw std::runtime_error(std::strerror(errno));
    }

    [[nodiscard]] auto buildNpuRcvCtxt(const std::vector<NpuPayLoad>& npuPayLoad){
        return buildNpuCtxt_(npuPayLoad, MaxNumFileDes);
    }

    [[nodiscard]] bool tryRcvMessage(Ctxt& ctxt) noexcept {
        size_t retCode = recvmsg(socketFd, &ctxt.msghdr, MSG_DONTWAIT);
        if (retCode > 0){
            return true;
        }
        if (retCode == 0){
            return false;
        }
        if (errno == EWOULDBLOCK || errno == EAGAIN){
            return false;
        }
        terminate_by_torch_check("tryRcvMessage() occur " +  std::string(std::strerror(errno)));
    }

    [[nodiscard]] bool tryPeekMessage(Ctxt& ctxt){
        ssize_t ret = recvmsg(socketFd, &ctxt.msghdr, MSG_DONTWAIT | MSG_PEEK);
        if (ret > 0){
            return true;
        }
        if (ret == 0){
            return false;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK){
            return false;
        }
        terminate_by_torch_check("tryPeekMessage() occur " + std::string(std::strerror(errno)));
    }

    const char* getName(Ctxt const& ctxt) const noexcept{
        if (ctxt.messageName.sun_path[0] != strEndChar){
            terminate_by_torch_check("getName() want to got abstract socket, but got "+
            std::string(ctxt.messageName.sun_path));
        }
        return ctxt.messageName.sun_path + 1;
    }

    std::vector<fileDesT> getFileDes(const Ctxt& ctxt) const {
        struct cmsghdr* cmg = CMSG_FIRSTHDR(&ctxt.msghdl);
        unsigned numFileDes;
        numFileDes = (cmg->cmsg_len - sizeof(struct cmsghdr)) / sizeof(fileDesT);
        return {ctxt.fileDesPtr, ctxt.fileDesPtr + numFileDes};
    }


protected:
    fileDesT socketFd;
    size_t setSocketAdress(const std::string& srcSocket, struct sockaddr_un& destSocket){
        if (srcSocket.size() > addressMaxLen){
            terminate_by_torch_check("Abstract UNIX Socket path cannot be larger than addressMaxLen");
        }
        destSocket.sun_family = AF_UNIX;
        destSocket.sun_path[0] = strEndChar;
        if (srcSocket.empty()){
            return sizeof(sa_family_t);
        }
        srcSocket.copy(destSocket.sun_path + 1, srcSocket.size());
        destSocket.sun_path[srcSocket.size() + 1] = strEndChar;
        return sizeof(sa_family_t) + srcSocket.size() + 2;
    }

    auto buildNpuCtxt_(const std::vector<NpuPayLoad>& npuPayLoad, unsigned numFileDes) {
        auto ctxt = std::make_unique<Ctxt>(npuPayLoad.size());
        memset(&ctxt->msghdr, 0, sizeof(decltype(ctxt->msghdr)));
        for (int i=0; i<npuPayLoad.size(); i++) {
            ctxt->iov[i] = {npuPayLoad[i].data, npuPayLoad[i].size};
        }
        ctxt->msghdr.msg_name = &ctxt->messageName;
        ctxt->msghdr.msg_namelen= sizeof(decltype(ctxt->messageName));
        ctxt->msghdr.msg_iov = ctxt->iov.data();
        ctxt->msghdr.msg_iovlen = npuPayLoad.size();
        ctxt->fileDesPtr = nullptr;
        if (numFileDes == 0) {
            return ctxt;
        }
        const size_t fileDesSize = sizeof(fileDesT) * numFileDes;
        ctxt->msghdr.msg_control = ctxt->ancillaryBuf;
        ctxt->msghdr.msg_controllen = CMSG_SPACE(fileDesSize);

        struct cmsghdr* cmsg = CMSG_FIRSTHDR(&ctxt->msghdr);
        cmsg->cmsg_level = SOL_SOCKET;
        cmsg->cmsg_type = SCM_RIGHTS;
        cmsg->cmsg_len = CMSG_LEN(fileDesSize);
        ctxt->fileDesPtr = (fileDesT*)CMSG_DATA(cmsg);
        return ctxt;

    }

};
}
}
}
#endif //PYTORCH_UTILS_H
