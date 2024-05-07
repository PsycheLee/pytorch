#include "torch_npu/csrc/distributed/HCCLUtils.hpp"


namespace c10d_npu {
std::string getHcclErrorDetailStr(HcclResult error, c10::optional<std::string> processGroupFailureReason)
{
    // Prioritize failure reason provided by PG HCCL first, as it can abort
    // communicators when it encounters collective timeouts, etc.
    if (processGroupFailureReason != c10::nullopt) {
        return *processGroupFailureReason;
    }
    std::string interpret;

    switch (error) {
        case HCCL_E_REMOTE:
            interpret =
                "HCCL_E_REMOTE: A call failed possibly due to a network error or a remote process exiting prematurely.";
            break;
        default:
            interpret = "Unknown HCCL error!";
    }
    return interpret;
}

std::string getIPAddress()
{
    char hname[128];
    struct hostent *hent;
    int i;

    gethostname(hname, sizeof(hname));

    hent = gethostbyname(hname);

    std::string ip_addresses;
    for (i = 0; hent->h_addr_list[i]; i++) {
        std::string ip_address = inet_ntoa(*(struct in_addr*)(hent->h_addr_list[i]));
        ip_addresses += ip_address;
        if (hent->h_addr_list[i + 1]) {
            ip_addresses += ".";
        }
    }

    return ip_addresses;
}

bool isFileExists(std::string& name)
{
    std::ifstream f(name.c_str());
    return f.good();
}
}