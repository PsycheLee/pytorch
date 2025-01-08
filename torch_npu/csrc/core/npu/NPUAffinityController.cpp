
#include "torch_npu/csrc/core/npu/NPUAffinityController.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"

#include <pthread.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <cstdio>
#include <sys/prctl.h>
#include <string>
#include <unordered_map>
#include <cctype>
#include <algorithm>
#include <sstream>
#include <vector>
#include <cstdlib>
#include <fstream>
#include <regex>
#include <sys/wait.h>

namespace c10_npu {

    static pthread_t mainthread_tid;
    static pid_t parentPid;
    static coreIdRange originalRange;

    const std::unordered_map<ThreadType, std::string> threadTypeToNameMap = {
        {releaseThread, "release_thread"},
        {aclThread, "acl_thread"},
        {mainThread, "main_thread"},
        {hcclCommWatchdogThread, "hcclComm_watchd"}, // thread name no more than 15 chars
        {backwardThread, "backward_thread"}};

    const std::unordered_map<std::string, ThreadType> threadNameToTypeMap = {
        {"release_thread", releaseThread},
        {"acl_thread", aclThread},
        {"main_thread", mainThread},
        {"hcclComm_watchd", hcclCommWatchdogThread},
        {"backward_thread", backwardThread}};

    coreIdRange FindLongestCoreAffinityRange(pthread_t thread)
    {
        cpu_set_t mask;
        CPU_ZERO(&mask);

        coreIdRange range = {-1, -1};
        int max_length = 0;
        int current_start = -1;
        int current_length = 0;

        if (pthread_getaffinity_np(thread, sizeof(mask), &mask) == 0) {
            for (int i = 0; i < CPU_SETSIZE; i++) {
                if (CPU_ISSET(i, &mask)) {
                    if (current_start == -1) {
                        current_start = i;
                    }
                    current_length++;
                } else {
                    if (current_length > max_length) {
                        max_length = current_length;
                        range.start = current_start;
                        range.end = i - 1;
                    }
                    current_start = -1;
                    current_length = 0;
                }
            }

            if (current_length > max_length) {
                max_length = current_length;
                range.start = current_start;
                range.end = CPU_SETSIZE - 1;
            }
        } else {
            ASCEND_LOGW("[affinity] Failed to get thread affinity");
        }

        return range;
    }

    void GetAffinityInfo()
    {
        mainthread_tid = pthread_self();
        parentPid = getpid();
        originalRange = FindLongestCoreAffinityRange(mainthread_tid);
        ASCEND_LOGI("[affinity] Original Affinity is %d-%d", originalRange.start, originalRange.end);
    }

    ThreadType getCurrentThreadType()
    {
        char thread_name[16];

        if (prctl(PR_GET_NAME, thread_name, 0, 0, 0) == 0) {
            std::string name(thread_name);

            auto it = threadNameToTypeMap.find(name);
            if (it != threadNameToTypeMap.end()) {
                return std::get<1>(*it);
            }
        }
        return ThreadType::unknownThread;
    }

    ThreadType getThreadType(pid_t tid)
    {
        char thread_name[16];
        std::string commFile = "/proc/" + std::to_string(tid) + "/comm"; // Path to thread name

        std::ifstream commStream(commFile);
        if (commStream.is_open()) {
            commStream.getline(thread_name, sizeof(thread_name));

            std::string name(thread_name);
            auto it = threadNameToTypeMap.find(name);
            if (it != threadNameToTypeMap.end()) {
                return std::get<1>(*it);
            }
        }

        return ThreadType::unknownThread; // Default if not found
    }

    aclError SetThreadAffinity(coreIdRange core_range, pthread_t thread)
    {
        cpu_set_t mask;
        CPU_ZERO(&mask);

        for (auto i = core_range.start; i <= core_range.end; i++) {
            CPU_SET(i, &mask);
        }
        if (!pthread_setaffinity_np(thread, sizeof(mask), &mask)) {
            ASCEND_LOGI("[affinity] Set Thread Affinity to %d-%d", core_range.start, core_range.end);
            return ACL_ERROR_NONE;
        } else {
            ASCEND_LOGW("[affinity] Set Thread Affinity to %d-%d failed", core_range.start, core_range.end);
        }
        return ACL_ERROR_FEATURE_UNSUPPORTED;
    }

    void bindToCoreRange(pid_t pid, const coreIdRange &core_range)
    {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);

        for (int core = core_range.start; core <= core_range.end; ++core) {
            CPU_SET(core, &cpuset);
        }

        if (sched_setaffinity(pid, sizeof(cpu_set_t), &cpuset) == -1) {
            ASCEND_LOGW("[affinity] sched_setaffinity failed");
        } else {
            ASCEND_LOGI("[affinity] Set Thread %d Affinity to %d-%d", pid, core_range.start, core_range.end);
        }
    }

    coreIdRange GetCPUDefaultRange(c10::DeviceIndex device_id)
    {
        int offset = originalRange.start;
        int core_nums = originalRange.end - originalRange.start + 1;
        int device_nums = device_count_ensure_non_zero();
        int block_size = (core_nums > 0 && device_nums > 0) ? (core_nums + device_nums - 1) / device_nums : 0;
        return coreIdRange{offset + static_cast<unsigned int>(device_id * block_size),
                           offset + static_cast<coreId>(std::min((device_id + 1) * block_size, core_nums) - 1)};
    }

    std::string GetAffinityMapAsString(const std::unordered_map<ThreadType, coreIdRange> &threadToCoreidMap, c10::DeviceIndex device_id)
    {
        std::ostringstream oss;
        oss << "threadToCoreidMap plan to bind device " << static_cast<unsigned int>(device_id) << " to "
            << " [" << threadToCoreidMap.at(unknownThread).start << "," << threadToCoreidMap.at(unknownThread).end << "]、"
            << " [" << threadToCoreidMap.at(mainThread).start << "," << threadToCoreidMap.at(mainThread).end << "]、"
            << " [" << threadToCoreidMap.at(backwardThread).start << "," << threadToCoreidMap.at(backwardThread).end << "]、"
            << " [" << threadToCoreidMap.at(aclThread).start << "," << threadToCoreidMap.at(aclThread).end << "]、"
            << " [" << threadToCoreidMap.at(releaseThread).start << "," << threadToCoreidMap.at(releaseThread).end << "]、"
            << " [" << threadToCoreidMap.at(hcclCommWatchdogThread).start << "," << threadToCoreidMap.at(hcclCommWatchdogThread).end << "]";

        return oss.str();
    }

    std::unordered_map<ThreadType, coreIdRange> GetCpuAffinityMap(c10::DeviceIndex device_id, coreIdRange current_core_range)
    {
        std::unordered_map<ThreadType, coreIdRange> threadToCoreidMap;
        std::initializer_list<ThreadType> thread_types = {unknownThread, mainThread, backwardThread, aclThread,
                                                          releaseThread, hcclCommWatchdogThread};

        coreId offset = current_core_range.start;

        // calculate env2 default map
        coreId core_nums = current_core_range.end - current_core_range.start;
        if (core_nums < thread_types.size()) {
            ASCEND_LOGW("[affinity] Available core numbers (%d) are insufficient for all %zu thread types. Binding available cores to all threads.",
                        core_nums, thread_types.size());
            for (auto thread_type : thread_types) {
                threadToCoreidMap[thread_type] = current_core_range;
            }
        } else {
            int remaining_type_count = thread_types.size() - 1;
            int i = 0;
            for (auto thread_type : thread_types) {
                if (thread_type == ThreadType::unknownThread) {
                    threadToCoreidMap[ThreadType::unknownThread] = coreIdRange{current_core_range.start + remaining_type_count, current_core_range.end};
                } else {
                    threadToCoreidMap[thread_type] = coreIdRange{offset + i, offset + (i++)};
                }
            }
        }

        ASCEND_LOGI("[affinity] Thread affinity map for device %d: %s", device_id, GetAffinityMapAsString(threadToCoreidMap, device_id).c_str());

        return threadToCoreidMap;
    }

    aclError SetThreadAffinity(c10::DeviceIndex device_id)
    {
        return SetThreadAffinity(device_id, getCurrentThreadType());
    }

    void printCoreRanges(const std::vector<coreIdRange> &ranges, uint32_t mode)
    {
        std::ostringstream oss;
        oss << "Mode: " << mode << " ";

        for (size_t i = 0; i < ranges.size(); ++i) {
            oss << "Device " << i << " Core Range: " << ranges[i].start << " - " << ranges[i].end << " ";
        }

        ASCEND_LOGI("[affinity] Core ranges: %s", oss.str().c_str());
    }

    bool isAllDigits(const std::string &str)
    {
        if (str.empty()) {
            return false;
        }
        return std::all_of(str.begin(), str.end(), [](unsigned char c) {
            return std::isdigit(c);
        });
    }

    void parseCPUAffinityConf(uint32_t &mode, std::vector<coreIdRange> &ranges)
    {
        const char *input = c10_npu::option::OptionsManager::GetCpuAffinityConf();

        if (input == nullptr || strlen(input) == 0) {
            mode = 0;
            return;
        }

        mode = 0;
        int device_nums = device_count_ensure_non_zero();
        ranges.clear();
        ranges.resize(device_nums);

        // init
        for (int i = 0; i < device_nums; ++i) {
            ranges[i] = GetCPUDefaultRange(i);
        }

        std::string inputStr(input);
        std::istringstream stream(inputStr);
        std::string option;

        // Handle cases where only `mode` is provided, or `mode:` without value
        if (isAllDigits(inputStr)) {
            mode = static_cast<uint32_t>(std::stoi(inputStr));
            return; // Return directly, `mode` has already been processed
        }

        // Parse each option
        while (std::getline(stream, option, ',')) {
            // Split `option` based on colon
            size_t colonPos = option.find(':');
            if (colonPos != std::string::npos) {
                std::string key = option.substr(0, colonPos);
                std::string value = option.substr(colonPos + 1);

                // Process `mode`
                if (key == "mode") {
                    if (isAllDigits(value)) {
                        mode = static_cast<uint32_t>(std::stoi(value));
                    } else {
                        ASCEND_LOGW("[affinity] mode is %s, should be all digits", value.c_str());
                    }
                } else if (key.rfind("npu", 0) == 0) {
                    // Handle NPU core binding range
                    if (isAllDigits(key.substr(3))) {
                        int device_id = std::stoi(key.substr(3)); // Parse NPU device ID
                        if (device_id < device_nums) {
                            size_t dashPos = value.find('-');
                            if (dashPos != std::string::npos) {
                                std::string startStr = value.substr(0, dashPos);
                                std::string endStr = value.substr(dashPos + 1);
                                if (isAllDigits(startStr) && isAllDigits(endStr)) {
                                    coreId start = static_cast<coreId>(std::stoi(startStr));
                                    coreId end = static_cast<coreId>(std::stoi(endStr));
                                    ranges[device_id] = {start, end};
                                } else {
                                    ASCEND_LOGW("[affinity] core range is %s-%s, should be all digits", startStr.c_str(), endStr.c_str());
                                }
                            } else {
                                if (isAllDigits(value)) {
                                    coreId singleCore = static_cast<coreId>(std::stoi(value));
                                    ranges[device_id] = {singleCore, singleCore};
                                } else {
                                    ASCEND_LOGW("[affinity] core range is string : %s, should be all digits", value.c_str());
                                }
                            }
                        }
                    }
                }
            } else if (isAllDigits(option)) {
                // If no colon and the value is a number, use it directly as `mode`
                mode = static_cast<uint32_t>(std::stoi(option));
            }
        }
    }

    // Function to execute a shell command and capture its output
    std::string executeCommand(const std::string &exe)
    {
        std::array<char, 128> buffer;
        std::string result;
        std::shared_ptr<FILE> pipe(popen(exe.c_str(), "r"), pclose);
        if (!pipe) {
            ASCEND_LOGE("[affinity] %s failed.", exe.c_str());
        }
        while (fgets(buffer.data(), buffer.size(), pipe.get()) != nullptr) {
            result += buffer.data();
        }
        return result;
    }

    // Function to parse PIDs and TIDs from pstree output
    std::vector<pid_t> parsePIDsFromPstree(const std::string &pstreeOutput)
    {
        std::vector<pid_t> pids;
        std::regex pidRegex(R"(\((\d+)\))"); // Matches numbers inside parentheses
        std::smatch match;
        std::string::const_iterator searchStart(pstreeOutput.cbegin());
        while (std::regex_search(searchStart, pstreeOutput.cend(), match, pidRegex)) {
            pids.push_back(std::stoi(match[1]));
            searchStart = match.suffix().first;
        }
        return pids;
    }

    void SetAffinityForRemainingTasks(coreIdRange core_range)
    {
         // Check if the platform is Linux
#ifdef __linux__
            // Check if pstree command exists
            if (access("/usr/bin/pstree", F_OK) == 0) {
                // Run pstree to get child processes and threads
                std::string pstreeCommand = "/usr/bin/pstree -p " + std::to_string(parentPid) + " -t";
                std::string pstreeOutput = executeCommand(pstreeCommand);

                // Parse PIDs/TIDs from the pstree output
                std::vector<pid_t> pids = parsePIDsFromPstree(pstreeOutput);
                ASCEND_LOGI("[affinity] Parse %d PIDs/TIDs from the pstree output of parentPid %d", pids.size(), parentPid);

                // Bind each PID/TID to the core range
                for (pid_t pid : pids) {
                    ThreadType type = getThreadType(pid);
                    if (type == ThreadType::unknownThread && pid != parentPid) {
                        bindToCoreRange(pid, core_range);
                    }
                }
            } else {
                ASCEND_LOGW("[affinity] pstree not found. Please install pstree or check your PATH.");
            }
#else
            ASCEND_LOGW("[affinity] This function is only supported on Linux platforms.");
#endif
    }

    aclError SetThreadAffinity(c10::DeviceIndex device_id, ThreadType current_thread_type)
    {
        uint32_t bind_conf;
        std::vector<coreIdRange> ranges;
        parseCPUAffinityConf(bind_conf, ranges);
        printCoreRanges(ranges, bind_conf);

        // bind_conf=1, bind cores averagely based on device_id
        if (bind_conf == 1) {
            return SetThreadAffinity(ranges[device_id], pthread_self());
        } else if (bind_conf == 2) {
            auto thread_core_map = GetCpuAffinityMap(device_id, ranges[device_id]);
            // When the PTA_init function runs on device 0, the main thread is initially assigned to this device 0.
            // However, when the acl_thread is initialized, the target device ID(maybe 0-7) is determined.
            // Therefore, the main thread should be rescheduled to the target device.
            if (current_thread_type == ThreadType::aclThread)
                SetThreadAffinity(thread_core_map.at(ThreadType::mainThread), mainthread_tid);
            // To isolate interference, all such processes must be confined to separate regions before the dispatch phase.
            if (current_thread_type == ThreadType::backwardThread || current_thread_type == ThreadType::unknownThread) {
                SetThreadAffinity(thread_core_map.at(ThreadType::mainThread), mainthread_tid);
                SetAffinityForRemainingTasks(thread_core_map.at(ThreadType::unknownThread));
            }
            return SetThreadAffinity(thread_core_map.at(current_thread_type), pthread_self());
        } else {
            ASCEND_LOGI("[affinity] Thread affinity setting is disabled.");
        }
        return ACL_ERROR_NONE;
    }

    void SetBackwardThreadName(c10::DeviceIndex device_id)
    {
        static thread_local bool seted = false;
        if (!seted) {
            seted = true;
            if (syscall(SYS_gettid) != getpid()) {
                ASCEND_LOGI("[affinity] Set Backward Thread Name");
                SetThreadName(ThreadType::backwardThread);
                SetThreadAffinity(device_id);
            }
        }
    }

    void SetThreadName(ThreadType type)
    {
        // Ensure this is called at the start of the thread's execution to avoid frequent triggering of this function.
        if (prctl(PR_SET_NAME, threadTypeToNameMap.at(type).c_str()) != 0) {
            ASCEND_LOGW("[affinity] set thread name failed!");
        }
    }

}