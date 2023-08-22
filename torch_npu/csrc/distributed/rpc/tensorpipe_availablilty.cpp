#include <tensorpipe_availablilty.h>
#include <iostream>

#include <tensorpipe/tensorpipe.h>

namespace torch_npu {
namespace distributed {
namespace rpc {

void makeTransports() {
  auto context_uv = tensorpipe::transport::uv::create();
  auto context_shm = tensorpipe::transport::shm::create();
  auto context_ibv = tensorpipe::transport::ibv::create();
}

} // namespace rpc
} // namespace distributed
} // namespace torch_npu


int main() {
    torch_npu::distributed::rpc::makeTransports();
    std::cout << tensorpipe::tensorpipe_availability_test() << std::endl;
    return 0;
}
