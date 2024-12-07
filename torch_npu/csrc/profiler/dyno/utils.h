//
// Created by liyou on 2024/12/3.
//
#pragma once
#ifndef DYNO_UTILS_H
#define DYNO_UTILS_H
#include <sys/types.h>
#include <unistd.h>
#include <cstdint>
#include <memory>
#include <vector>
#include <string>
#include <random>
namespace torch_npu{
namespace profiler{
namespace dyno{
static int32_t getProcessId(){
    int32_t pid = 0;
    pid = (int32_t)getpid();
    return pid;
}

static std::pair<int32_t, std::string> getParentPidAndCommand(int32_t pid) {
    std::string fileName = "/proc/" + std::to_string(pid) + "/stat";
    std::unique_ptr<FILE, decltype(&fclose)> statFile(
            fopen(fileName.c_str(), "r"), &fclose);
    if (!statFile){
        return std::make_pair(0, "");
    }
    int32_t parentPid;
    char *command = nullptr;
    int scanned = fscanf(statFile.get(), "%*d (%m[^)]) %*c %d", &command, &parentPid);
    if (scanned == 2) {
        return std::make_pair(parentPid, std::string(command));
    }
    else {
        std::cerr << "Failed to parse /proc/" << pid << "/stat" << std::endl;
        return std::make_pair(0, "");
    }
}
static constexpr int MaxParentPids = 5;
static std::vector<std::pair<int32_t, std::string>> getPidCommandPairsofAncestors() {
    std::vector<std::pair<int32_t, std::string>> pairs;
    pairs.reserve(MaxParentPids + 1);
    int32_t currPid = getProcessId();
    for (int i = 0; i <= MaxParentPids && ( i == 0 || currPid > 1); i++){
        std::pair<int32_t , std::string> ppidAndCommand = getParentPidAndCommand(currPid);
        pairs.push_back(std::make_pair(currPid, ppidAndCommand.second));
        currPid = ppidAndCommand.first;
    }
    return pairs;
}

static std::vector<int32_t> getPids() {
    const auto &pids = getPidCommandPairsofAncestors();
    std::vector<int32_t> res;
    res.reserve(pids.size());
    for (const auto &pidPair : pids) {
        res.push_back(pidPair.first);
    }
    return res;
}
static std::string generateUuidV4() {
    static std::random_device randomDevice;
    static std::mt19937 gen(randomDevice());
    static std::uniform_int_distribution<> dis(0, 15);
    static std::uniform_int_distribution<> dis2(8,11);

    std::stringstream stringStream;
    int i;
    stringStream << std::hex;
    for (int i=0; i<8; i++) {
        stringStream << dis(gen);
    }
    stringStream << "-";
    for (int i=0; i<4; i++) {
        stringStream << dis(gen);
    }
    stringStream << "-4";
    for (int i=0; i<3; i++) {
        stringStream << dis(gen);
    }
    stringStream << "-";
    stringStream << dis2(gen);
    for (int i=0; i<3; i++) {
        stringStream << dis(gen);
    }
    stringStream << "-";
    for (int i=0; i<12; i++) {
        stringStream << dis(gen);
    }
    return stringStream.str();

}
}
}
}
#endif //DYNO_UTILS_H
