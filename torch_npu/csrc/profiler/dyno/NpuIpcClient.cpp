#include "NpuIpcClient.h"
#include <memory>

namespace torch_npu{
namespace profiler{
namespace dyno{

int32_t torch_npu::profiler::dyno::IpcClient::registerInstance(int32_t npu) {
    NpuContext ctxt{
        .gpu=npu,
        .pid=getpid(),
        .jobId=jobId,
    };
    std::unique_ptr<Message> message = Message::constructMessage<decltype(ctxt)>(ctxt, "ctxt");
    try {
        if (!syncSendMessage(*message, std::string(DynoIpcName))) {
            std::cout << "Failed to register pid " << ctxt.pid << "with dyno" << std::endl;
            return -1;
        }

    }catch (const std::runtime_error &ex) {
        return -1;
    }
    std::cout << "Resigterd instance with demon" << std::endl;
    std::cout << "test........" << std::endl;
    return *(int *) message->buf.get();
}

std::string IpcClient::ipcClientNpuConfig() {
    int size = pids_.size();
    std::cout << "SIZE IS :" << size << std::endl;
    auto * req = (NpuRequest *) malloc(sizeof(NpuRequest) + sizeof(int32_t) * size);
    req->type = 3;
    req->n = size;
    req->jobId = jobId;
    for (int i=0; i<size; i++) {
        req->pids[i] = pids_[i];
        std::cout << "PID IS: " << pids_[i] << std::endl;
    }
    std::cout << "TEST IPC CLIENT npu config" << std::endl;
    std::unique_ptr<Message> message = Message::constructMessage<NpuRequest, int32_t>(
            *req, "req", size);
    if (!syncSendMessage(*message, std::string(DynoIpcName))) {
        std::cout << "Failed to send config type=" << req->type << "to dyno ipc syssend faill" << std::endl;
        free(req);
        req = nullptr;
        return "";
    }
    free(req);
    message = pollRecvMessage(maxIpcRetries, maxSleepUs);
    if (!message) {
        std::cout << "Failed to revceive ondemand config type=" << req->type << std::endl;
        return "";
    }
    std::cout << "success receive poll message !" << std::endl;
    std::string  res = std::string((char*)message->buf.get(), message->metadata.size);
    return res;
}

std::unique_ptr<Message> IpcClient::receiveMessage() {
    std::lock_guard<std::mutex> wguard(dequeLock_);
    if (messageDeque_.empty()) {
        return nullptr;
    }
    std::unique_ptr<Message> message = std::move(messageDeque_.front());
    messageDeque_.pop_front();
    return message;
}

bool IpcClient::syncSendMessage(const Message &message,
                                const std::string &destName, int numRetry, int seepTimeUs) {
    if (destName.empty()) {
        std::cout << "Can not send to empty socket name " << std::endl;
        return false;
    }
    int i = 0;
    std::vector<NpuPayLoad> npuPayLoad{
            NpuPayLoad(sizeof(struct Metadata), (void *) &message.metadata),
            NpuPayLoad(message.metadata.size, message.buf.get())};
    try {
        auto ctxt = ep_.buildSendNpuCtxt(destName, npuPayLoad, std::vector<int>());
        while (!ep_.trySendMessage(*ctxt) && i < numRetry) {
            i++;
            usleep(seepTimeUs);
            seepTimeUs *= 2;
        }
    }catch (std::exception &e){
        std::cout << "Error when send message" << e.what();
        return false;
    }
    return i < numRetry;
}

bool IpcClient::recv() {
    try{
        Metadata recvMetadata;
        std::vector<NpuPayLoad> peekNpuPayLoad{
            NpuPayLoad(sizeof(struct Metadata), &recvMetadata)};
        auto peekCtxt = ep_.buildNpuRcvCtxt(peekNpuPayLoad);
        bool successFlag = false;
        try {
            successFlag = ep_.tryPeekMessage(*peekCtxt);
        } catch (std::exception &e){
            std::cout << "ERROR when tryPeekMessage(): " << e.what();
            return false;
        }
        if (successFlag) {
            std::unique_ptr<Message> message = std::make_unique<Message>(Message());
            message->metadata = recvMetadata;
            message->buf = std::unique_ptr<unsigned char[]>(
                    new unsigned char[recvMetadata.size]);
            message->src = std::string(ep_.getName(*peekCtxt));
            std::vector<NpuPayLoad> npuPayLoad{
                    NpuPayLoad(sizeof(struct Metadata), (void *) &message->metadata),
                    NpuPayLoad(recvMetadata.size, message->buf.get())};
            auto recvCtxt = ep_.buildNpuRcvCtxt(npuPayLoad);
            try{
                successFlag = ep_.tryRcvMessage(*recvCtxt);
            } catch (std::exception &e) {
                std::cout << "Error when tryRecvMsg: " << e.what();
                return false;
            }
            if (successFlag) {
                std::lock_guard<std::mutex>wguard(dequeLock_);
                messageDeque_.push_back(std::move(message));
                return true;
            }
        }
    } catch (std::exception &e) {
        std::cout << "Error in recv(): " << e.what();
        return false;
    }
    return false;
}

std::unique_ptr<Message> IpcClient::pollRecvMessage(int maxRetry, int sleeTimeUs) {
    for (int i=0; i<maxRetry; i++) {
        if (recv()) {
            return receiveMessage();
        }
        usleep(sleeTimeUs);
    }
    return nullptr;
}

}
}
}