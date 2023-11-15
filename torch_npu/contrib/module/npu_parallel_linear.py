import torch

import torch_npu


class ColumnSeqParallelLinear(torch.autograd.Function):

    @staticmethod
    def forword(ctx, input_, weight, bias, group):
        if group is None:
            raise ValueError("Invalid process group specified!")
        ctx.save_for_backward(input_, weight)
        ctx.use_bias = bias is not None

        rank = torch.distributed.get_rank(group)
        world_size = torch.distributed.get_world_size(group)
        hcom_name = None
        if torch.__version__ > '2.0':
            hcom_name = group._get_backend(torch.device('npu')).get_hccl_comm_name(rank)
        else:
            hcom_name = group.get_hccl_comm_name(rank)

        input_tensor = input_.reshape(input_.shape[0] * input_.shape[1], input_.shape[2])
        weight_tensor = weight.t()
        output, all_gather_output = torch_npu.all_gather_base_mm(input_tensor,
                                                                 weight_tensor,
                                                                 hcom_name,
                                                                 world_size,
                                                                 bias=bias,
                                                                 gather_index=0,
                                                                 gather_output=False)
        output = output.view(int(output.shape[0] / input_.shape[1]), input_.shape[1], output.shape[1])

        ctx.all_gather_output = all_gather_output
        ctx.world_size = world_size
        ctx.group = group
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input_, weight = ctx.saved_tensors
        grad_output_ = grad_output.reshape(grad_output.shape[0] * grad_output.shape[1], grad_output.shape[2])
        all_gather_output = ctx.all_gather_output
        grad_input = grad_output_.matmul(weight)
        grad_input = grad_input.reshape(grad_output.shape[0], grad_output.shape[1], weight.shape[1])

        sub_grad_input = torch.empty(list(input_.size()), dtype=input_.dtype, device=torch.cuda.current_device())
        reduce_scatter_work = torch.distributed._reduce_scatter_base(sub_grad_input,
                                                                     grad_input,
                                                                     group=ctx.group,
                                                                     async_op=True)

        all_gather_output = all_gather_output.reshape(all_gather_output.shape[0] * all_gather_output.shape[1],
                                                      all_gather_output.shape[2])

        grad_weight = grad_output_.t().matmul(all_gather_output)
        is_grad_bias_needed = ctx.needs_input_grad[2]
        if is_grad_bias_needed and ctx.use_bias:
            grad_bias = grad_output_.sum(dim=0) if grad_output_.is_contiguous() else grad_output_.t().summ(dim=1)
        else:
            grad_bias = None

        reduce_scatter_work.wait()
        return sub_grad_input, grad_weight, grad_bias, None


class RowSeqParallelLinear(torch.autograd.Function):

    @staticmethod
    def forword(ctx, input_, weight, bias, group):
        if group is None:
            raise ValueError("Invalid process group specified!")
        ctx.save_for_backward(input_, weight)
        ctx.use_bias = bias is not None

        rank = torch.distributed.get_rank(group)
        world_size = torch.distributed.get_world_size(group)
        hcom_name = None
        if torch.__version__ > '2.0':
            hcom_name = group._get_backend(torch.device('npu')).get_hccl_comm_name(rank)
        else:
            hcom_name = group.get_hccl_comm_name(rank)

        input_tensor = input_.reshape(input_.shape[0] * input_.shape[1], input_.shape[2])
        weight_tensor = weight.t()
        output = torch_npu.mm_reduce_scatter_base(input_tensor,
                                                  weight_tensor,
                                                  hcom_name,
                                                  world_size,
                                                  reduce_op="sum",
                                                  bias=bias)
        output = output.view(int(output.shape[0] / input_.shape[1]), input_.shape[1], output.shape[1])

        ctx.hcom_name = hcom_name
        ctx.world_size = world_size
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input_, weight = ctx.saved_tensors
        hcom_name = ctx.hcom_name
        world_size = ctx.world_size

        grad_output_ = grad_output.reshape(grad_output.shape[0] * grad_output.shape[1], grad_output.shape[2])

        grad_input, all_gather_grad_output = torch_npu.all_gather_base_mm(grad_output_,
                                                                          weight,
                                                                          hcom_name,
                                                                          world_size,
                                                                          bias=None,
                                                                          gather_index=0)

        grad_input = grad_input.view_as(input_)
        input_tensor = input_.reshape(input_.shape[0] * input_.shape[1], input_.shape[2])

        grad_weight = all_gather_grad_output.t().matmul(input_tensor)

        is_grad_bias_needed = ctx.needs_input_grad[2]
        if is_grad_bias_needed and ctx.use_bias:
            grad_bias = grad_output.sum(dim=0) if grad_output.is_contiguous() else grad_output.t().summ(dim=1)
        else:
            grad_bias = None

        return grad_input, grad_weight, grad_bias, None


class ColumnParallelLinear(torch.nn.Module):

    def __init__(self, ):
        super().__init__()

    def forward(self, input_):
        bias = self.bias if not self.skip_bias_add else None

        output = ColumnSeqParallelLinear.apply(input_, self.weight, bias, self.group)
        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias


class RowParallelLinear(torch.nn.Module):

    def __init__():
        super().__init__()

    def forward(self, input_):
        output = RowSeqParallelLinear.apply(input_, self.weight, None, self.group)

        if not self.skip_bias_add:
            output = output + self.bias if self.bias is not None else output
            output_bias = None
        else:
            output_bias = self.bias
        return output, output_bias
