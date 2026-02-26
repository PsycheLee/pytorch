from typing import Callable, Optional, TypeVar, Union
from typing_extensions import ParamSpec
from collections import defaultdict, deque, namedtuple, OrderedDict

import torch
from torch._meta_registrations import register_meta
from torch._decomp import (
    _add_op_to_registry,
    _convert_out_params,
    global_decomposition_table,
    meta_table,
)
from torch._ops import OpOverload

_T = TypeVar("_T")
_P = ParamSpec("_P")

aten = torch.ops.aten

MODIFICATION_LIST = [aten.index_put.default, aten._unsafe_index_put.default]

def modifier_meta(op) -> Callable[[Callable[_P, _T]], Callable[_P, _T]]:
    def wrapper(fn):
        fn = _convert_out_params(fn)
        deque(map(meta_table.pop, set(op)&set(MODIFICATION_LIST)), maxlen=0)
        def register(op):
            _add_op_to_registry(meta_table, op, fn)

        pytree.tree_map_(register, op)
        return fn

    return wrapper

@modifier_meta([aten.index_put.default, aten._unsafe_index_put.default])
def meta_index_put_patch(self, indices, values, accumulate=False):
    return self.new_empty(self.shape)

def activate_meta_patch():
    activate_meta_table = {}

    # For a given op, we pick the most specific decomp function from
    # global_decomp_table in the precedence order of meta > post_autograd > pre_autograd
    for type in ["meta", "post_autograd", "pre_autograd"]:
        registry = global_decomposition_table[type]

        for opo in registry:
            if opo not in activate_meta_table:
                activate_meta_table[opo] = registry[opo]

    for op_overload, fn in activate_meta_table.items():
        # Don't register meta for HigherOrderOp's decomp.
        # We can reconsider this in the future, but in general,
        # the way you do a meta for a HigherOrderOp is different from
        # OpOverload.
        if isinstance(op_overload, torch._ops.HigherOrderOperator):
            continue
        assert isinstance(op_overload, OpOverload)

        # Clear py_kernels within OpOverload and re-register OpOverload to apply the patch.
        if op_overload in MODIFICATION_LIST:
            op_overload.py_kernels.clear()
            op_overload.py_impl(torch._C.DispatchKey.Meta)(fn)



