import torch
import torch.distributed as dist
from torch.distributed import ReduceOp


def _apply_allgather_base_patch():
    """
    Patch torch.distributed.nn.functional to support HCCL backend on NPU.

    Today torch.distributed.nn.functional._AllGatherBase.backward only supports NCCL.
    On NPU we use HCCL, so we replace the backend check accordingly.
    """
    # Guard in case distributed / nn.functional is unavailable in this build.
    functional_nn = getattr(getattr(torch.distributed, "nn", None), "functional", None)
    if functional_nn is None or not hasattr(functional_nn, "_AllGatherBase"):
        return

    _AllGatherBase = functional_nn._AllGatherBase

    @staticmethod
    def _allgather_base_backward_hccl(ctx, grad_output):
        if dist.get_backend(group=ctx.group) in (dist.Backend.NCCL, dist.Backend.HCCL):
            world_size = dist.get_world_size(group=ctx.group)
            out_size = list(grad_output.size())
            if out_size[0] % world_size != 0:
                raise RuntimeError(
                    f"Tensor with dimensions: {out_size} does "
                    f"not have first dimension divisible by world_size: {world_size}"
                )
            out_size[0] = out_size[0] // dist.get_world_size(group=ctx.group)
            gx = torch.empty(
                out_size, device=grad_output.device, dtype=grad_output.dtype
            )
            dist._reduce_scatter_base(gx, grad_output, ReduceOp.SUM, ctx.group)
        else:
            raise RuntimeError("Backend not supported!")
        return (None, gx, None)

    _AllGatherBase.backward = _allgather_base_backward_hccl
