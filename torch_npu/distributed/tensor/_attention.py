import itertools
from typing import cast, Any, Dict, Optional, Tuple

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._op_schema import (
    OpSchema,
    OpStrategy,
    OpSpec,
)
from torch.distributed.tensor._ops.utils import (
    generate_redistribute_costs,
    register_op_strategy,
)
from torch.distributed._tensor.experimental import register_sharding
from torch.distributed._tensor.placement_types import DTensorSpec

import torch_npu

npu = torch.ops.npu


@register_sharding(npu.npu_fusion_attention.default)
# pylint:disable=huawei-too-many-arguments
def npu_fusion_attention_strategy(query, key, value, head_num, input_layout, pse=None, padding_mask=None,
                                  atten_mask=None, scale=1.0, keep_prob=1.0, pre_tockens=2147483647,
                                  next_tockens=2147483647, inner_precise=0, prefix=None, actual_seq_qlen=None,
                                  actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False,
                                  softmax_layout=""):
    # func: npu_fusion_attention(Tensor query, Tensor key, Tensor value, int head_num, str input_layout,
    #                            Tensor? pse=None, Tensor? padding_mask=None, Tensor? atten_mask=None, float scale=1.,
    #                            float keep_prob=1., int pre_tockens=2147483647, int next_tockens=2147483647,
    #                            int inner_precise=0, int[]? prefix=None, int[]? actual_seq_qlen=None,
    #                            int[]? actual_seq_kvlen=None, int sparse_mode=0, bool gen_mask_parallel=True,
    #                            bool sync=False, str softmax_layout="")
    #                           -> (Tensor, Tensor, Tensor, Tensor, int, int, int)
    strategies = []

    # all replicate strategy
    replicate_strategy = (
        # attention_out, softmax_max, softmax_sum, reserve(not used), others
        [Replicate(), Replicate(), Replicate(), Replicate(), None, None, None],
        [
            Replicate(), Replicate(), Replicate(), None, None, # query, key, value, head_num, input_layout
            None if pse is None else Replicate(),              # pse
            None if padding_mask is None else Replicate(),     # padding_mask
            None if atten_mask is None else Replicate(),       # atten_mask
            None,                                              # others
        ]
    )
    strategies.append(replicate_strategy)

    # only support sharding for sdpa currently, in which pse and padding_mask are not used
    # keep_prob < 1.0 may effect different results under sharding
    unused_args_in_sdpa = [pse, padding_mask, prefix, actual_seq_qlen, actual_seq_kvlen]
    if not all(arg is None for arg in unused_args_in_sdpa) or keep_prob < 1.0:
        return strategies

    # input layout: BSH, SBH, BSND, BNSD, TND
    # atten_mask layout: BNSS, B1SS, 11SS, SS
    # dp sharding strategy
    if 'B' in input_layout:
        batch_dim = input_layout.index('B')
        atten_mask_sharding = None
        if atten_mask is not None:
            if atten_mask.ndim == 4 and atten_mask.shape[0] != 1: # BNSS, B1SS
                atten_mask_sharding = Shard(0)
            else: # 11SS, SS
                atten_mask_sharding = Replicate()
        dp_sharding_strategy = (
            [Shard(batch_dim), Shard(batch_dim), Shard(batch_dim), Replicate(), None, None, None],
            [Shard(batch_dim), Shard(batch_dim), Shard(batch_dim), None, None, None, None, atten_mask_sharding, None]
        )
        strategies.append(dp_sharding_strategy)

    # add tp sharding strategy
    if 'N' in input_layout:
        head_dim = input_layout.index('N')
        atten_mask_sharding = None
        if atten_mask is not None:
            if atten_mask.ndim == 4 and atten_mask.shape[1] != 1: # BNSS
                atten_mask_sharding = Shard(1)
            else:
                atten_mask_sharding = Replicate() # B1SS, 11SS, SS
        tp_sharding_strategy = (
            [Shard(head_dim), Shard(head_dim), Shard(head_dim), Replicate(), None, None, None],
            [Shard(head_dim), Shard(head_dim), Shard(head_dim), None, None, None, None, atten_mask_sharding, None]
        )
        strategies.append(tp_sharding_strategy)

    return strategies


# # npu_fusion_attention_grad(Tensor query, Tensor key, Tensor value, Tensor dy, int head_num, str input_layout, *, Tensor? pse=None, Tensor? padding_mask=None, Tensor? atten_mask=None, Tensor? softmax_max=None, Tensor? softmax_sum=None, Tensor? softmax_in=None, Tensor? attention_in=None, float scale_value=1., float keep_prob=1., int pre_tockens=2147483647, int next_tockens=2147483647, int inner_precise=0, int seed=0, int offset=0, int numels=0, int[]? prefix=None, int[]? actual_seq_qlen=None, int[]? actual_seq_kvlen=None, int sparse_mode=0, bool gen_mask_parallel=True, bool sync=False, str softmax_layout="") -> (Tensor, Tensor, Tensor, Tensor)
# @register_op_strategy(npu.npu_fusion_attention_grad.default)
# def npu_fusion_attention_grad_strategy(op_schema: OpSchema) -> OpStrategy:
#     # We only adapt all replicate strategy for forward and backward for npu_fusion_attention now,
#     # placement of DTensor in kwargs should be Replicate here unless it has been redistributed by other ops.
#     # Since DTensor in kwargs will not be redistributed in current sharding propagation process,
#     # we need to check their placements to avoid unexpected precision error.
#     def check_placement_replicate(key):
#         spec = op_schema.kwargs_schema.get(key, None)
#         if spec is None:
#             return
#         for placement in spec.placements:
#             if not isinstance(placement, Replicate):
#                 raise RuntimeError(f"npu_fusion_attention_grad expects all replicate placement for DTensor in kwargs, "
#                                    f"but got {placement} for {key}")
#     kwargs_keys = ['pse', 'padding_mask', 'atten_mask', 'softmax_max', 'softmax_sum', 'softmax_in', 'attention_in']
#     for key in kwargs_keys:
#         check_placement_replicate(key)

#     mesh = op_schema.get_mesh_from_args()
#     (
#         query_spec, # Tensor query
#         key_spec,   # Tensor key
#         value_spec, # Tensor value
#         dy_spec,    # Tensor dy
#         _,          # int head_num
#         _,          # str input_layout
#     ) = op_schema.args_schema

#     output_specs: list[Optional[DTensorSpec]] = []
#     input_specs: list[DTensorSpec] = []
#     redistribute_costs = []
#     target_placements = tuple(Replicate() for _ in range(mesh.ndim))

#     args_tensor_num = 4  # Tensor query, Tensor key, Tensor value, Tensor dy, int head_num, str input_layout
#     for i in range(args_tensor_num):
#         target_spec = DTensorSpec(mesh, target_placements)
#         input_specs.append(target_spec)
#         redistribute_costs.append(
#             generate_redistribute_costs(op_schema.args_schema[i], target_spec)
#         )

#     output_tensor_num = 4  # Tensor grad_query, Tensor grad_key, Tensor grad_value, Tensor grad_dy
#     for _ in range(output_tensor_num):
#         output_target_spec = DTensorSpec(mesh, target_placements)
#         output_specs.append(output_target_spec)

#     return OpStrategy([
#         OpSpec(
#             output_specs=tuple(output_specs),
#             input_specs=input_specs,
#             redistribute_cost=redistribute_costs,
#         )
#     ])


def _npu_fusion_attention_handler(
        op_call: torch._ops.OpOverload,
        args: Tuple[object, ...],
        kwargs: Dict[str, object],
) -> object:
    def npu_attention_input_fn(
            mesh: DeviceMesh, *args: Tuple[Any, ...], **kwargs: Dict[str, Any]
    ) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
        all_args = []

        for arg in itertools.chain(args, kwargs.values()):
            if isinstance(arg, torch.Tensor) and not isinstance(arg, DTensor):
                arg = DTensor.from_local(arg, mesh, [Replicate()], run_check=False)

            all_args.append(arg)

        new_args = tuple(all_args[0: len(args)])
        new_kwargs = dict(zip(kwargs.keys(), all_args[len(args):]))

        return new_args, new_kwargs

    runtime_schema_info = (
        DTensor._op_dispatcher.sharding_propagator.op_to_schema_info.get(op_call, None)
    )

    if runtime_schema_info is not None and runtime_schema_info.needs_pytree:
        try:
            from torch.utils import _cxx_pytree as pytree
        except ImportError:
            from torch.utils import _pytree as pytree  # type: ignore[no-redef]
        from typing import Sequence

        tree_args, args_spec = pytree.tree_flatten(args)
        args_list: Sequence[object] = tree_args
    else:
        args_list, args_spec = args, None

    args, kwargs = npu_attention_input_fn(args_list[0].device_mesh, *args, **kwargs)

    # extract local tensor and sharding infos to a OpInfo
    op_info = DTensor._op_dispatcher.unwrap_to_op_info(op_call, args, kwargs)

    # sharding propagation
    DTensor._op_dispatcher.sharding_propagator.propagate(op_info)
    output_sharding = op_info.output_sharding

    mesh = op_info.compute_mesh
    participating = mesh.get_coordinate() is not None
    if participating:
        # computation that happens in the current rank of the mesh, normal case
        if output_sharding.needs_redistribute:
            DTensor._op_dispatcher.redistribute_local_args(
                op_info,
                output_sharding.redistribute_schema,
                output_sharding.use_val_from_redistribute_schema,
            )
        local_args = (
                pytree.tree_unflatten(
                    cast(list[object], op_info.local_args), op_info.args_tree_spec
                )
                if op_info.args_tree_spec
                else op_info.local_args
            )

        if op_call == npu.npu_fusion_attention.default:
            # if sharding head_dim in qkv, recalculate head_num in local args
            input_layout = op_info.local_args[4]
            if 'N' in input_layout:
                head_dim = input_layout.index('N')
                local_args = list(local_args)
                local_query = local_args[0]
                local_args[3] = local_query.size(head_dim)
                local_args = tuple(local_args)

            # run local op computation with potentially modified args/kwargs
            local_args = cast(tuple[object, ...], local_args)
            local_results = torch_npu.npu_fusion_attention(
                *local_args, **op_info.local_kwargs
            )
        elif op_call == npu.npu_fusion_attention_grad.default:
            # TODO: recalculate args/kwargs? redistribute kwargs if needed?
            local_args = cast(tuple[object, ...], local_args)
            local_results = torch_npu.npu_fusion_attention_grad(
                *local_args, **op_info.local_kwargs
            )
        else:
            raise NotImplementedError(
                "_npu_fusion_attention_handler only supports npu_fusion_attention and npu_fusion_attention_grad now."
        )
    else:
        # For a non-participating device (happens on rank that does not belong to the device mesh),
        # return empty tensor(s) with correct dtype.
        spec = output_sharding.output_spec

        def default_tensor(spec: DTensorSpec) -> torch.Tensor:
            if spec.tensor_meta is not None:
                shape = spec.tensor_meta.shape
                dtype = spec.tensor_meta.dtype
                if len(shape) == 0:
                    # scalar tensor
                    return torch.zeros((), dtype=dtype)
                else:
                    # non-scalar tensor
                    return torch.tensor([], dtype=dtype)
            else:
                raise RuntimeError(f"{spec} has no tensor metadata.")

        assert isinstance(spec, Sequence)
        local_results = [
            default_tensor(s) if s is not None else 0 for s in spec # only have Tensor and int outputs here
        ]

    return DTensor._op_dispatcher.wrap(local_results, output_sharding.output_spec)


customized_ops = {
    npu.npu_fusion_attention.default: _npu_fusion_attention_handler,
    npu.npu_fusion_attention_grad.default: _npu_fusion_attention_handler,
}

old_handlers = DTensor._op_dispatcher._custom_op_handlers
DTensor._op_dispatcher._custom_op_handlers = {**old_handlers, **customized_ops}
