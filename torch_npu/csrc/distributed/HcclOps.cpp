#include <c10/util/intrusive_ptr.h>
#include <torch/library.h>
#include "torch_npu/csrc/distributed/ProcessGroupHCCL.hpp"

namespace npu {
namespace ops {
namespace {
c10::intrusive_ptr<c10d::Work> reduce_scatter_base_uneven_(
    at::Tensor& output_tensor,
    at::Tensor& input_tensor,
    std::vector<int64_t> input_split_sizes,
    c10::intrusive_ptr<c10d_npu::ProcessGroupHCCL> process_group_hccl,
    c10::intrusive_ptr<c10d::ReduceOp> reduce_op,
    int64_t timeout) {
  auto work = process_group_hccl -> _reduce_scatter_base_uneven_inner(
                      output_tensor,
                      input_tensor,
                      input_split_sizes,
                      c10d::ReduceScatterOptions{
                          *reduce_op.get(),
                          std::chrono::milliseconds(timeout)});
  return work;
}

c10::intrusive_ptr<c10d::Work> allgather_base_uneven_(
    at::Tensor& output_tensor,
    at::Tensor& input_tensor,
    std::vector<int64_t> output_split_sizes,
    c10::intrusive_ptr<c10d_npu::ProcessGroupHCCL> process_group_hccl,
    int64_t timeout) {
  auto work = process_group_hccl -> _allgather_base_uneven_inner(
                      output_tensor,
                      input_tensor,
                      output_split_sizes,
                      c10d::AllgatherOptions{std::chrono::milliseconds(timeout)});
  return work;
}

c10::intrusive_ptr<c10d::Work> batch_isend_irecv_(
    std::vector<std::string> op_type,
    std::vector<at::Tensor> tensors,
    std::vector<int64_t> remote_rank_list,
    c10::intrusive_ptr<c10d_npu::ProcessGroupHCCL> process_group_hccl) {
  auto work = process_group_hccl -> batch_isend_irecv_inner(
                      op_type,
                      tensors,
                      remote_rank_list);
  return work;
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m) {
    m.impl("reduce_scatter_base_uneven_", TORCH_FN(reduce_scatter_base_uneven_));
    m.impl("allgather_base_uneven_", TORCH_FN(allgather_base_uneven_));
    m.impl("batch_isend_irecv_", TORCH_FN(batch_isend_irecv_));
}

}
} // namespace ops
} // namespace npu
