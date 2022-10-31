
from torch.onnx import symbolic_helper
import torch
import torch_npu

class wrap_op_name(torch.autograd.Function):
    
    @staticmethod
    def forward(ctx, *args, **kwargs):
        return torch.op_name(*args, **kwargs)

    @staticmethod
    def symbolic(g, *args, **kwargs):
        # Tensor: 
        # Scalar: constant
        # float: constant
        # int: attribute
        # int[]: attribute
        # string: attribute
        # 
        return g.op(...)

    
class wrap_npu_transpose_to_contiguous(torch.autograd.Function):

    @staticmethod
    def forward(ctx, self):
        return torch_npu.npu_transpose_to_contiguous(self)

    @staticmethod
    def symbolic(g, self):
        return g.op("npu_transpose_to_contiguous", self)

class wrap_npu_bert_apply_adam(torch.autograd.Function):
    
    @staticmethod
    def forward(ctx, lr, beta1, beta2, eps, grad, max_grad_norm, 
                global_grad_norm,weight_decay,adam_mode):
        return torch_npu.npu_bert_apply_adam(self)

    @staticmethod
    def symbolic(g, self):
        return g.op("npu_transpose_to_contiguous", self)