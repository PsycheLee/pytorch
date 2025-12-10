import torch

aten = torch.ops.aten
prims = torch.ops.prims
DVM_OP_REGISTRY = {}


def register_dvm_op(*ops):
    def decorator(func):
        for op in ops:
            DVM_OP_REGISTRY[op] = func
        return func
    return decorator


def to_shape(shape):
    return "[" + ", ".join(map(str, shape)) + "]"


@register_dvm_op(aten.add.Tensor, aten.add.Scalar)
def add(x, y):
    return f"k.add({x}, {y})"


@register_dvm_op(aten.sub.Tensor, aten.sub.Scalar)
def sub(x, y):
    return f"k.sub({x}, {y})"


@register_dvm_op(aten.mul.Tensor, aten.mul.Scalar)
def mul(x, y):
    return f"k.mul({x}, {y})"


@register_dvm_op(aten.div.Tensor, aten.div.Scalar)
def div(x, y):
    return f"k.div({x}, {y})"


@register_dvm_op(aten.pow.Tensor_Tensor, aten.pow.Tensor_Scalar, aten.pow.Scalar)
def pow_op(x, y):
    return f"k.pow({x}, {y})"


@register_dvm_op(aten.lt.Tensor, aten.lt.Scalar)
def less(x, y):
    return f"k.less({x}, {y})"


@register_dvm_op(aten.le.Tensor, aten.le.Scalar)
def less_equal(x, y):
    return f"k.less_equal({x}, {y})"


@register_dvm_op(aten.gt.Tensor, aten.gt.Scalar)
def greater(x, y):
    return f"k.greater({x}, {y})"


@register_dvm_op(aten.ge.Tensor, aten.ge.Scalar)
def greater_equal(x, y):
    return f"k.greater_equal({x}, {y})"


@register_dvm_op(aten.maximum.default)
def maximum(x, y):
    return f"k.maximum({x}, {y})"


@register_dvm_op(aten.minimum.default)
def minimum(x, y):
    return f"k.minimum({x}, {y})"


@register_dvm_op(aten.logical_and.default)
def logical_and(x, y):
    return f"k.logical_and({x}, {y})"


@register_dvm_op(aten.logical_or.default)
def logical_or(x, y):
    return f"k.logical_or({x}, {y})"


@register_dvm_op(aten.eq.Tensor, aten.eq.Scalar)
def equal(x, y):
    return f"k.equal({x}, {y})"


@register_dvm_op(aten.ne.Tensor, aten.ne.Scalar)
def not_equal(x, y):
    return f"k.not_equal({x}, {y})"


@register_dvm_op(aten.sqrt.default)
def sqrt(x):
    return f"k.sqrt({x})"


@register_dvm_op(aten.rsqrt.default)
def rsqrt(x):
    return div(1, sqrt(x))


@register_dvm_op(aten.abs.default)
def abs_op(x):
    return f"k.abs({x})"


@register_dvm_op(aten.log.default)
def log(x):
    return f"k.log({x})"


@register_dvm_op(aten.exp.default)
def exp(x):
    return f"k.exp({x})"


@register_dvm_op(aten.reciprocal.default)
def reciprocal(x):
    return f"k.reciprocal({x})"


@register_dvm_op(aten.isfinite.default)
def is_finite(x):
    return f"k.is_finite({x})"


@register_dvm_op(aten.logical_not.default)
def logical_not(x):
    return f"k.logical_not({x})"


@register_dvm_op(aten.round.default, aten.round.decimals)
def round_op(x):
    return f"k.round({x})"


@register_dvm_op(aten.floor.default)
def floor(x):
    return f"k.floor({x})"


@register_dvm_op(aten.ceil.default)
def ceil(x):
    return f"k.ceil({x})"


@register_dvm_op(aten.trunc.default)
def trunc(x):
    return f"k.trunc({x})"


@register_dvm_op(prims.convert_element_type.default,
                 torch.ops.npu.npu_dtype_cast.default,
                 torch.ops.npu.npu_dtype_cast_backward.default,
                 torch.ops.npu._npu_dtype_cast.default,
                 torch.ops.npu._npu_dtype_cast_backward.default)
def cast(x, dtype):
    return f"k.cast({x}, {dtype})"


@register_dvm_op(aten.expand.default)
def broadcast(x, shape):
    return f"k.broadcast({x}, {to_shape(shape)})"


@register_dvm_op(aten.where.default, aten.where.self)
def select(x, y, z):
    return f"k.select({x}, {y}, {z})"


@register_dvm_op(aten.sum.dim_IntList)
def reduce_sum(x, dim, keepdim=False, dtype=torch.float32):
    return f"k.sum({x}, {to_shape(dim)}, {keepdim})"


@register_dvm_op(aten.view.default, aten.reshape.default)
def reshape(x, shape):
    return f"k.reshape({x}, {to_shape(shape)})"


@register_dvm_op(aten.neg.default)
def neg(x):
    return mul(x, -1)


@register_dvm_op(aten.relu.default)
def relu(x):
    return maximum(x, 0)


def copy(x):
    return f"k.copy({x})"


@register_dvm_op(aten.full.default)
def full(size,
         fill_value,
         dtype=None,
         layout=None,
         device=None,
         pin_memory=None,
         ):
    assert layout == torch.strided
    assert pin_memory == False
    return f"k.broadcast_scalar({fill_value}, {to_shape(size)}, {dtype})"


@register_dvm_op(aten.mm.default, aten.bmm.default)
def matmul(x, y, transA, transB):
    return f"k.matmul({x}, {y}, {transA}, {transB})"


def matmul_bias(bias, x, y, transA, transB, beta=1, alpha=1):
    return f"k.matmul({x}, {y}, {transA}, {transB},{bias})"


@register_dvm_op(aten.addmm.default)
def addmm(z, x, y, transA, transB, use_bias, beta=1, alpha=1):
    if use_bias:
        return matmul_bias(z, x, y, transA, transB)
    if beta != 1:
        z = mul(z, beta)
    mm = matmul(x, y, transA, transB)
    if alpha != 1:
        mm = mul(mm, alpha)
    return add(mm, z)
