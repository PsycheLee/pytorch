#pragma once
#include <iostream>
#include <sstream>
#include <sys/types.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace mocker {
class Logger : public std::basic_ostringstream<char> {
public:
  Logger() { *this << "PID:" << getpid() << " TID:" << syscall(SYS_gettid) << " "; }
  ~Logger() override { std::cerr << str() << std::endl; }
};
} // namespace mocker

static bool IsEnvEnabled(const char *envVar) {
  auto env = std::getenv(envVar);
  return (env != nullptr) && (std::string(env) == "1");
}

const static bool kIsDebug = IsEnvEnabled("TORCH_NPU_FAKE_MODE_DEBUG");

#define M_DLOG()                                                               \
  if (kIsDebug) mocker::Logger()

#define RECORD_MOCKER_LOADED(V)                                                \
  std::cerr << "PID:" << getpid() << " loaded mocker " << V << std::endl

#define RECORD_MOCKER_UNLOADED(V)                                              \
  std::cerr << "PID:" << getpid() << " unloaded mocker " << V << std::endl

#define RECORD_MOCK() M_DLOG() << "Mocking " << __FUNCTION__