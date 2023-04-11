#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/util/intrusive_ptr.h>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/Types.hpp>
#include <torch/library.h>

namespace c10d_npu {
namespace ops {

// Below are c10d::ProcessGroup's corresponding ops for each backend. Ops are but
// routed through the dispatcher to be dispatched to the appropriate backend.
// Currently a no-op as the process group does not have a list of backends.
c10::intrusive_ptr<c10d::Work> send_npu(
    at::TensorList tensors,
    const c10::intrusive_ptr<c10d::ProcessGroup>& process_group,
    int64_t dstRank,
    int64_t tag) {
  auto tensor_vec = tensors.vec();
  return process_group->getBackend(c10::DeviceType::PrivateUse1)
      ->send(tensor_vec, static_cast<int>(dstRank), static_cast<int>(tag));
}

c10::intrusive_ptr<c10d::Work> recv_npu_(
    at::TensorList tensors,
    const c10::intrusive_ptr<c10d::ProcessGroup>& process_group,
    int64_t srcRank,
    int64_t tag) {
  auto tensor_vec = tensors.vec();
  return process_group->getBackend(c10::DeviceType::PrivateUse1)
      ->recv(tensor_vec, static_cast<int>(srcRank), static_cast<int>(tag));
}

c10::intrusive_ptr<c10d::Work> recv_any_source_npu_(
    at::TensorList tensors,
    const c10::intrusive_ptr<c10d::ProcessGroup>& process_group,
    int64_t tag) {
  auto tensor_vec = tensors.vec();
  return process_group->getBackend(c10::DeviceType::PrivateUse1)
      ->recvAnysource(tensor_vec, static_cast<int>(tag));
}

c10::intrusive_ptr<c10d::Work> reduce_npu_(
    at::TensorList tensors,
    const c10::intrusive_ptr<c10d::ProcessGroup>& process_group,
    const c10::intrusive_ptr<c10d::ReduceOp>& reduce_op,
    int64_t root_rank,
    int64_t root_tensor,
    int64_t timeout) {
  auto tensor_vec = tensors.vec();
  return process_group->getBackend(c10::DeviceType::PrivateUse1)
      ->reduce(
          tensor_vec,
          c10d::ReduceOptions{
              *reduce_op.get(),
              root_rank,
              root_tensor,
              std::chrono::milliseconds(timeout)});
}

std::tuple<std::vector<at::Tensor>, c10::intrusive_ptr<c10d::Work>> broadcast_npu_(
    at::TensorList tensors,
    const c10::intrusive_ptr<c10d::ProcessGroup>& process_group,
    int64_t root_rank,
    int64_t root_tensor,
    int64_t timeout) {
  auto tensor_vec = tensors.vec();
  auto work =
      process_group->getBackend(c10::DeviceType::PrivateUse1)
          ->broadcast(
              tensor_vec,
              c10d::BroadcastOptions{
                  root_rank, root_tensor, std::chrono::milliseconds(timeout)});

  return std::tuple<std::vector<at::Tensor>, c10::intrusive_ptr<c10d::Work>>(
      std::move(tensor_vec), work);
}

std::tuple<std::vector<at::Tensor>, c10::intrusive_ptr<c10d::Work>> allreduce_npu_(
    at::TensorList tensors,
    const c10::intrusive_ptr<c10d::ProcessGroup>& process_group,
    const c10::intrusive_ptr<c10d::ReduceOp>& reduce_op,
    int64_t timeout) {
  auto tensor_vec = tensors.vec();
  auto work =
      process_group->getBackend(c10::DeviceType::PrivateUse1)
          ->allreduce(
              tensor_vec,
              c10d::AllreduceOptions{
                  *reduce_op.get(), std::chrono::milliseconds(timeout)});

  // Return input tensors as output tensors to make inplace allreduce look like
  // a functional API, so that make_fx can correctly build the dependencies in
  // the graph later.
  return std::tuple<std::vector<at::Tensor>, c10::intrusive_ptr<c10d::Work>>(
      std::move(tensor_vec), work);
}

c10::intrusive_ptr<c10d::Work> allreduce_coalesced_npu_(
    at::TensorList tensors,
    const c10::intrusive_ptr<c10d::ProcessGroup>& process_group,
    const c10::intrusive_ptr<c10d::ReduceOp>& reduce_op,
    int64_t timeout) {
  auto tensor_vec = tensors.vec();
  c10d::AllreduceCoalescedOptions opts = c10d::AllreduceCoalescedOptions{};
  opts.reduceOp = *reduce_op.get();
  opts.timeout = std::chrono::milliseconds(timeout);

  return process_group->getBackend(c10::DeviceType::PrivateUse1)
      ->allreduce_coalesced(tensor_vec, opts);
}

std::tuple<std::vector<std::vector<at::Tensor>>, c10::intrusive_ptr<c10d::Work>>
allgather_npu_(
    const std::vector<std::vector<at::Tensor>>& output_tensors,
    at::TensorList input_tensors,
    const c10::intrusive_ptr<c10d::ProcessGroup>& process_group,
    int64_t timeout) {
  auto input_tensors_vec = input_tensors.vec();
  auto work =
      process_group->getBackend(c10::DeviceType::PrivateUse1)
          ->allgather(
              const_cast<std::vector<std::vector<at::Tensor>>&>(output_tensors),
              input_tensors_vec,
              c10d::AllgatherOptions{std::chrono::milliseconds(timeout)});

  // Copy output tensors (not storage) so that this can be used in a functional
  // manner
  return std::
      tuple<std::vector<std::vector<at::Tensor>>, c10::intrusive_ptr<c10d::Work>>(
          output_tensors, work);
}

std::tuple<at::Tensor, c10::intrusive_ptr<c10d::Work>> _allgather_base_npu_(
    at::Tensor& output_tensor,
    at::Tensor& input_tensor,
    const c10::intrusive_ptr<c10d::ProcessGroup>& process_group) {
  auto work = process_group->getBackend(c10::DeviceType::PrivateUse1)
                  ->_allgather_base(output_tensor, input_tensor);

  return std::tuple<at::Tensor, c10::intrusive_ptr<c10d::Work>>(output_tensor, work);
}

c10::intrusive_ptr<c10d::Work> allgather_coalesced_npu_(
    const std::vector<std::vector<at::Tensor>>& output_lists,
    const at::TensorList& input_list,
    const c10::intrusive_ptr<c10d::ProcessGroup>& process_group) {
  auto input_list_vec = input_list.vec();
  return process_group->getBackend(c10::DeviceType::PrivateUse1)
      ->allgather_coalesced(
          const_cast<std::vector<std::vector<at::Tensor>>&>(output_lists),
          input_list_vec);
}

std::tuple<std::vector<at::Tensor>, c10::intrusive_ptr<c10d::Work>>
reduce_scatter_npu_(
    const at::TensorList& output_tensors,
    const std::vector<std::vector<at::Tensor>>& input_tensors,
    const c10::intrusive_ptr<c10d::ProcessGroup>& process_group,
    const c10::intrusive_ptr<c10d::ReduceOp>& reduce_op,
    int64_t timeout) {
  auto output_tensors_vec = output_tensors.vec();
  auto work =
      process_group->getBackend(c10::DeviceType::PrivateUse1)
          ->reduce_scatter(
              output_tensors_vec,
              const_cast<std::vector<std::vector<at::Tensor>>&>(input_tensors),
              c10d::ReduceScatterOptions{
                  *reduce_op.get(), std::chrono::milliseconds(timeout)});

  return std::tuple<std::vector<at::Tensor>, c10::intrusive_ptr<c10d::Work>>(
      output_tensors_vec, work);
}

std::tuple<at::Tensor, c10::intrusive_ptr<c10d::Work>> _reduce_scatter_base_npu_(
    at::Tensor& output_tensor,
    at::Tensor& input_tensor,
    const c10::intrusive_ptr<c10d::ProcessGroup>& process_group,
    const c10::intrusive_ptr<c10d::ReduceOp>& reduce_op,
    int64_t timeout) {
  auto work =
      process_group->getBackend(c10::DeviceType::PrivateUse1)
          ->_reduce_scatter_base(
              output_tensor,
              input_tensor,
              c10d::ReduceScatterOptions{
                  *reduce_op.get(), std::chrono::milliseconds(timeout)});

  return std::tuple<at::Tensor, c10::intrusive_ptr<c10d::Work>>(output_tensor, work);
}

c10::intrusive_ptr<c10d::Work> gather_npu_(
    const std::vector<std::vector<at::Tensor>>& output_tensors,
    const at::TensorList& input_tensors,
    const c10::intrusive_ptr<c10d::ProcessGroup>& process_group,
    int64_t root_rank,
    int64_t timeout) {
  auto input_tensors_vec = input_tensors.vec();
  return process_group->getBackend(c10::DeviceType::PrivateUse1)
      ->gather(
          const_cast<std::vector<std::vector<at::Tensor>>&>(output_tensors),
          input_tensors_vec,
          c10d::GatherOptions{root_rank, std::chrono::milliseconds(timeout)});
}

std::tuple<std::vector<at::Tensor>, c10::intrusive_ptr<c10d::Work>> scatter_npu_(
    const at::TensorList& output_tensors,
    const std::vector<std::vector<at::Tensor>>& input_tensors,
    const c10::intrusive_ptr<c10d::ProcessGroup>& process_group,
    int64_t root_rank,
    int64_t timeout) {
  auto output_tensors_vec = output_tensors.vec();
  auto work =
      process_group->getBackend(c10::DeviceType::PrivateUse1)
          ->scatter(
              output_tensors_vec,
              const_cast<std::vector<std::vector<at::Tensor>>&>(input_tensors),
              c10d::ScatterOptions{root_rank, std::chrono::milliseconds(timeout)});

  return std::tuple<std::vector<at::Tensor>, c10::intrusive_ptr<c10d::Work>>(
      std::move(output_tensors_vec), work);
}

std::tuple<std::vector<at::Tensor>, c10::intrusive_ptr<c10d::Work>> alltoall_npu_(
    const at::TensorList& output_tensors,
    const at::TensorList& input_tensors,
    const c10::intrusive_ptr<c10d::ProcessGroup>& process_group,
    int64_t timeout) {
  auto output_tensors_vec = output_tensors.vec();
  auto input_tensors_vec = input_tensors.vec();
  auto work = process_group->getBackend(c10::DeviceType::PrivateUse1)
                  ->alltoall(
                      output_tensors_vec,
                      input_tensors_vec,
                      c10d::AllToAllOptions{std::chrono::milliseconds(timeout)});
  return std::tuple<std::vector<at::Tensor>, c10::intrusive_ptr<c10d::Work>>(
      std::move(output_tensors_vec), work);
}

c10::intrusive_ptr<c10d::Work> alltoall_base_npu_(
    at::Tensor& output,
    at::Tensor& input,
    const c10::intrusive_ptr<c10d::ProcessGroup>& process_group,
    std::vector<int64_t> output_split_sizes,
    std::vector<int64_t> input_split_sizes,
    int64_t timeout) {
  return process_group->getBackend(c10::DeviceType::PrivateUse1)
      ->alltoall_base(
          output,
          input,
          output_split_sizes,
          input_split_sizes,
          c10d::AllToAllOptions{std::chrono::milliseconds(timeout)});
}

c10::intrusive_ptr<c10d::Work> barrier_npu(
    at::Tensor /* unused */,
    const c10::intrusive_ptr<c10d::ProcessGroup>& process_group,
    const std::vector<int64_t>& device_ids,
    int64_t timeout) {
  return process_group->getBackend(c10::DeviceType::PrivateUse1)
      ->barrier(c10d::BarrierOptions{device_ids, std::chrono::milliseconds(timeout)});
}



// register functions to dispatcher
namespace {  

// TORCH_LIBRARY_IMPL(, AutogradPrivateUse1, m) {
//   m.fallback(torch::CppFunction::makeFallthrough());
// }
 
TORCH_LIBRARY_IMPL(c10d, PrivateUse1, m){
  m.impl("send", send_npu);
  m.impl("recv_", recv_npu_);
  m.impl("recv_any_source_", recv_any_source_npu_);
  m.impl("reduce_", reduce_npu_);
  m.impl("broadcast_", broadcast_npu_);
  m.impl("allreduce_", allreduce_npu_);
  m.impl("allreduce_coalesced_", allreduce_coalesced_npu_);
  m.impl("allgather_", allgather_npu_);
  m.impl("_allgather_base_", _allgather_base_npu_);
  m.impl("allgather_coalesced_", allgather_coalesced_npu_);
  m.impl("reduce_scatter_", reduce_scatter_npu_);
  m.impl("_reduce_scatter_base_", _reduce_scatter_base_npu_);
  m.impl("gather_", gather_npu_);
  m.impl("scatter_", scatter_npu_);
  m.impl("alltoall_", alltoall_npu_);
  m.impl("alltoall_base_", alltoall_base_npu_);
  m.impl("barrier", barrier_npu);
}

// TORCH_LIBRARY_IMPL(c10d, AutogradPrivateUse1, m){
//   m.impl("send", send_npu);
//   m.impl("recv_", recv_npu_);
//   m.impl("recv_any_source_", recv_any_source_npu_);
//   m.impl("reduce_", reduce_npu_);
//   m.impl("broadcast_", broadcast_npu_);
//   m.impl("allreduce_", allreduce_npu_);
//   m.impl("allreduce_coalesced_", allreduce_coalesced_npu_);
//   m.impl("allgather_", allgather_npu_);
//   m.impl("_allgather_base_", _allgather_base_npu_);
//   m.impl("allgather_coalesced_", allgather_coalesced_npu_);
//   m.impl("reduce_scatter_", reduce_scatter_npu_);
//   m.impl("_reduce_scatter_base_", _reduce_scatter_base_npu_);
//   m.impl("gather_", gather_npu_);
//   m.impl("scatter_", scatter_npu_);
//   m.impl("alltoall_", alltoall_npu_);
//   m.impl("alltoall_base_", alltoall_base_npu_);
//   m.impl("barrier", barrier_npu);
// }
} // namespace

} // namespace ops    
} // namespace c10d_npu