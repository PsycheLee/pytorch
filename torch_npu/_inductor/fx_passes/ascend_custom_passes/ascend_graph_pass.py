import operator
import math
import torch
import torch.fx
from .register_custom_pass import register_custom_pass
from ..utils.check_op_util import (
    is_zero_like, 
    check_op_by_targets, 
    is_one_like, 
    try_match, 
    is_cast_node, 
    normalize_dtype, 
    get_node_dtype, 
    get_cast_dtype, 
    check_cat_op, 
    get_input_node, 
    get_input_kw_node, 
    check_support_op, 
    _get_tensor_meta, 
    check_view, 
    check_act_op, 
    check_squeeze_op, 
    check_unsqueeze_op, 
    check_where_op,
    match,
)
from ..utils.get_binary_fold_result import (
    get_binary_fold_result, 
    get_node_meta, 
    get_node_shape, 
    get_node_unique_id, 
    has_storage_or_layout, 
    _get_fold_result, 
    _fold_slice, 
    _fold_slice_scatter, 
    get_slice_dim, 
    get_pad_dim_and_size,
    propagate_fake_tensor,
)
from ..utils.fx_pass_level import PassType
from ...config import log


torch.library.define("npu_ext::masked_fill_inf", "(Tensor x, Tensor mask, float value) -> Tensor")


@register_custom_pass(PassType.PRE)
def cat_slice_cat_fold_pass(graph: torch.fx.Graph) -> None:
    changed = False
    for node in reversed(list(graph.nodes)):
        if node.op != 'call_function' or node.target not in (torch.cat, torch.concat):
            continue
        cat2_node = node
        cat2_inputs = cat2_node.args[0]
        cat2_dim = cat2_node.kwargs.get('dim', -1)
        cat2_shape = get_node_shape(cat2_node)
        if not cat2_shape:
            continue
        cat2_rank = len(cat2_shape)
        cat2_dim = cat2_dim + cat2_rank if cat2_dim == -1 else cat2_dim
        all_slices = True
        slice_inputs = []
        slice_ranges = []
        for inp in cat2_inputs:
            if inp.op != 'call_function' or inp.target != operator.getitem:
                all_slices = False
                break
            if len(inp.args) < 2 or not isinstance(inp.args[1], tuple):
                all_slices = False
                break
            slice_input = inp.args[0]
            slice_args = inp.args[1]
            slice_dim = get_slice_dim(slice_args, cat2_dim)
            if slice_dim is None or slice_dim != cat2_dim:
                all_slices = False
                break
            slice_ranges.append(slice_args[cat2_dim])
            slice_inputs.append(slice_input)
        if not all_slices:
            continue
        cat1_node = slice_inputs[0]
        if not all(s == cat1_node for s in slice_inputs):
            continue
        if cat1_node.op != 'call_function' or cat1_node.target not in (torch.cat, torch.concat):
            continue
        cat1_inputs = cat1_node.args[0]
        cat1_dim = cat1_node.kwargs.get('dim', -1)
        cat1_shape = get_node_shape(cat1_node)
        if not cat1_shape:
            continue
        cat1_rank = len(cat1_shape)
        cat1_dim = cat1_dim + cat1_rank if cat1_dim == -1 else cat1_dim
        if cat1_dim != cat2_dim or cat1_shape != cat2_shape:
            continue
        sorted_ranges = [
            (sl.start, sl.stop, sl.step)
            for sl in slice_ranges
            if isinstance(sl.start, int) and isinstance(sl.stop, int)
        ]
        ranges_match = True
        expected_start = 0
        for start, stop, step in sorted_ranges:
            if start != expected_start or step not in (1, None):
                ranges_match = False
                break
            expected_start = stop
        ranges_match = ranges_match and len(sorted_ranges) == len(cat1_inputs)

        if not ranges_match:
            continue
        with graph.inserting_before(cat2_node):
            cat2_node.replace_all_uses_with(cat1_node)
        graph.erase_node(cat2_node)
        for slice_node in cat2_inputs:
            graph.erase_node(slice_node)
        changed = True
    eliminate_dead_code(graph, changed, cat_slice_cat_fold_pass.__name__, False)


@register_custom_pass(PassType.PRE)
def pad_slice_fold(graph: torch.fx.Graph) -> None:
    # padding -> slice
    changed = False
    for node in reversed(list(graph.nodes)):
        # 检查是否为 linear 节点
        if node.op != "call_function" or node.target != torch._C._nn.pad:
            continue
        # 获取 pad 节点的输入和参数
        input_tensor = node.args[0]
        pad = node.args[1]
        input_shape = get_node_shape(input_tensor)
        if input_shape is None:
            continue
        pad_dim, _ = get_pad_dim_and_size(pad, input_shape)
        if pad_dim is None:
            continue
        # 查找 pad 节点的消费者（后续节点）
        # 检查所有下游 slice 节点
        all_slices_valid = True
        slice_nodes = []
        for user in list(node.users):
            if user.op != "call_function" or user.target != operator.getitem:
                all_slices_valid = False
                break
            # 取出索引 tuple
            idx = user.args[1]
            if not isinstance(idx, (tuple, list)) or len(idx) <= pad_dim:
                all_slices_valid = False
                break
            start = idx[pad_dim].start
            end = idx[pad_dim].stop
            step = idx[pad_dim].step
            slice_start = start if isinstance(start, int) else 0
            slice_end = end if isinstance(end, int) else None
            slice_step = step if isinstance(step, int) else 1
            # 检查是否在维度上发生的切片，且切片范围不包含填充部分
            is_valid_prefix = (
                isinstance(slice_end, int)
                and slice_end <= input_shape[pad_dim]
                and slice_step in (1, None)
                and slice_start <= slice_end
            )
            if not is_valid_prefix:
                all_slices_valid = False
                break
            slice_nodes.append((user, (input_tensor, idx)))

        # 如果所有 slice 节点都满足条件，替换 pad + slice 为直接 slice
        if all_slices_valid and slice_nodes:
            for user, new_args in slice_nodes:
                user.args = new_args
            graph.erase_node(node)  # 删除 pad 节点
            changed = True
    eliminate_dead_code(graph, changed, pad_slice_fold.__name__, False)


@register_custom_pass(PassType.POST)
def fold_four_op_pass(graph: torch.fx.Graph) -> None:
    changed = False
    add_ops = (torch.add, torch.ops.aten.add.Tensor, torch.ops.aten.add.Scalar)
    sub_ops = (torch.sub, torch.ops.aten.sub.Tensor, torch.ops.aten.sub.Scalar)
    rsub_ops = (torch.rsub, torch.ops.aten.rsub.Tensor, torch.ops.aten.rsub.Scalar)
    mul_ops = (torch.mul, torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar)
    div_ops = (torch.div, torch.ops.aten.div.Tensor, torch.ops.aten.div.Scalar)
    changed = True 
    total_changed = False
    while changed:
        changed = False
        for node in reversed(list(graph.nodes)):
            if node.op != 'call_function' or node.target not in (add_ops + sub_ops + rsub_ops + mul_ops + div_ops):
                continue
            if len(node.args) < 2:
                continue
            inp0 = node.args[0]
            inp1 = node.args[1]
            target_val = None
            is_match = False
            if check_op_by_targets(node, add_ops):
                is_match, target_val = try_match(inp0, inp1, is_zero_like)
            elif check_op_by_targets(node, sub_ops):
                is_match, target_val = try_match(inp0, inp1, is_zero_like, "right")
            elif check_op_by_targets(node, rsub_ops):
                is_match, target_val = try_match(inp0, inp1, is_zero_like, "left")
            elif check_op_by_targets(node, div_ops):
                is_match, target_val = try_match(inp0, inp1, is_one_like, "right")
            elif check_op_by_targets(node, mul_ops):
                is_match, target_val = try_match(inp0, inp1, is_one_like)

            if is_match:
                with graph.inserting_before(node):
                    fold_res = get_binary_fold_result(graph, target_val, node.meta)
                if fold_res is not None:
                    node.replace_all_uses_with(fold_res)
                    graph.erase_node(node)
                    changed = True
                    total_changed = True
    if total_changed:
        eliminate_dead_code(graph, total_changed, fold_four_op_pass.__name__)


@register_custom_pass(PassType.POST)
def fold_cast(graph: torch.fx.Graph) -> None:
    changed = False

    for node in list(graph.nodes):
        if not is_cast_node(node):
            continue

        src_cast = node
        if len(src_cast.args) == 0 or not isinstance(src_cast.args[0], torch.fx.Node):
            continue
        src_input = src_cast.args[0]
        src_input_dtype = normalize_dtype(get_node_dtype(src_input))
        cur_cast_dtype = normalize_dtype(get_cast_dtype(src_cast))

        if src_input_dtype is None or cur_cast_dtype is None:
            continue
        if src_input_dtype == cur_cast_dtype:
            with graph.inserting_before(src_cast):
                src_cast.replace_all_uses_with(src_input)
                propagate_fake_tensor(src_input, src_cast, lambda x: x)
            graph.erase_node(src_cast)
            changed = True
    eliminate_dead_code(graph, changed, fold_cast.__name__)


@register_custom_pass(PassType.POST)
def fold_cat(graph: torch.fx.Graph) -> None:
    changed = False
    flag = True
    while flag:
        flag = False
        for node in list(graph.nodes):
            is_cat, cat_axis = check_cat_op(node)
            if not is_cat:
                continue
            node_shape = get_node_shape(node)
            if not node_shape:
                continue
            if cat_axis == len(node_shape) - 1:
                cat_axis = -1
            cat_input = []
            foldable = False
            for inp in node.args[0]:
                is_input_cat, input_cat_axis = check_cat_op(inp)
                if is_input_cat:
                    if len(inp.users) == 1:
                        inp_shape = get_node_shape(inp)
                        effective_input_axis = input_cat_axis
                        if inp_shape and input_cat_axis == len(inp_shape) - 1:
                            effective_input_axis = -1

                        if cat_axis == effective_input_axis:
                            cat_input += inp.args[0]
                            foldable = True
                        else:
                            cat_input.append(inp)
                    else:
                        cat_input.append(inp)
                else:
                    cat_input.append(inp)
            if foldable:
                with graph.inserting_before(node):
                    concat_node = graph.create_node(
                        op="call_function",
                        target=torch.ops.aten.cat.default,
                        args=(cat_input, cat_axis),
                        name=node.name + "_1",
                    )
                    propagate_fake_tensor(concat_node, cat_input, lambda fake: concat_node.target(fake, cat_axis))
                node.replace_all_uses_with(concat_node)
                graph.erase_node(node)
                changed = True
                flag = True
    eliminate_dead_code(graph, changed, fold_cat.__name__)


@register_custom_pass(PassType.POST)
def fold_clone(graph: torch.fx.Graph) -> None:
    changed = False
    output_node: torch.fx.Node = list(graph.nodes)[-1]
    if output_node.op != "output":
        return
    output_storages = set()
    for n in output_node.all_input_nodes:
        identity = get_node_unique_id(n)
        if identity is not None:
            output_storages.add(identity)
    if not output_storages:
        return

    candidates = [
        node
        for node in graph.nodes
        if node.op == "call_function"
        and node.target == torch.ops.aten.clone.default
        and has_storage_or_layout(node)
        and get_node_unique_id(node) not in output_storages
    ]
    for clone in candidates:
        inp = clone.args[0]
        if "tensor_meta" not in inp.meta:
            continue
        org_memoryformat = inp.meta['tensor_meta'].memory_format
        target_memoryformat = (
            clone.kwargs['memory_format']
            if 'memory_format' in clone.kwargs
            else org_memoryformat
        )
        if org_memoryformat == target_memoryformat:
            clone.replace_all_uses_with(inp)
            propagate_fake_tensor(inp, clone, lambda x: x)
            graph.erase_node(clone)
            changed = True
    eliminate_dead_code(graph, changed, fold_clone.__name__)


@register_custom_pass(PassType.POST)
def fold_detach(graph: torch.fx.Graph) -> None:
    changed = False
    candidates = [
        node
        for node in graph.nodes
        if node.op == "call_function"
        and node.target == torch.ops.aten.detach.default
    ]
    for detach in candidates:
        inp = detach.args[0]
        detach.replace_all_uses_with(inp)
        propagate_fake_tensor(inp, detach, lambda x: x)
        graph.erase_node(detach)
        changed = True
    eliminate_dead_code(graph, changed, fold_detach.__name__)


@register_custom_pass(PassType.POST)
def fold_expand(graph: torch.fx.Graph) -> None:
    changed = False
    candidates = [
        node
        for node in graph.nodes
        if node.op == "call_function"
        and node.target == torch.ops.aten.expand.default
    ]

    def _same_shape(org_shape, target_shape) -> bool:
        if len(org_shape) != len(target_shape):
            return False
        for os, ts in zip(org_shape, target_shape):
            if os != ts and ts != -1:
                return False
        return True

    for expand in candidates:
        inp = expand.args[0]
        target_shape = expand.args[1]
        if not isinstance(target_shape, list):
            continue
        inp_shape = get_node_shape(inp)
        if inp_shape is None:
            continue
        org_shape = list(inp_shape)
        if _same_shape(org_shape, target_shape):
            expand.replace_all_uses_with(inp)
            propagate_fake_tensor(inp, expand, lambda x: x)
            graph.erase_node(expand)
            changed = True
    eliminate_dead_code(graph, changed, fold_expand.__name__)


@register_custom_pass(PassType.POST)
def fold_reduce(graph: torch.fx.Graph) -> None:
    changed = False
    reduce_tup = (torch.ops.aten.sum.dim_IntList,)
    candidates = [node for node in graph.nodes if node.op == "call_function" and node.target in reduce_tup]

    for reduce in reversed(candidates):
        inp = get_input_node(reduce, 0)
        shape = get_node_shape(inp)
        if shape is None:
            continue
        dims = get_input_kw_node(reduce, "dim") or list(range(len(shape)))
        if not isinstance(dims, list):
            dims = [dims]
        keep_dim = get_input_kw_node(reduce, "keepdim") or False
        if all([shape[dim] == 1 for dim in dims]):
            with graph.inserting_before(reduce):
                fold_res = _get_fold_result(graph, inp, dims, keep_dim)
            if fold_res:
                reduce.replace_all_uses_with(fold_res)
                graph.erase_node(reduce)
                changed = True
    eliminate_dead_code(graph, changed, fold_reduce.__name__)


@register_custom_pass(PassType.POST)
def fold_sink_view(graph: torch.fx.Graph) -> None:
    changed = False
    for node in reversed(graph.nodes):
        if not check_view(node):
            continue
        if len(node.users) != 1:
            continue
        view_shape = get_node_shape(node)
        if view_shape is None:
            continue
        user = list(node.users)[0]
        if check_act_op(user)[0]:
            with graph.inserting_before(user):
                new_act = graph.create_node(
                    op="call_function",
                    target=user.target,
                    args=(node.args[0],),
                    name=user.name + "_replacement",
                )
                propagate_fake_tensor(new_act, node.args[0], lambda fake: user.target(fake))
                new_act_view = graph.create_node(
                    op="call_function",
                    target=node.target,
                    args=(new_act, node.args[1]),
                    name=node.name + "_replacement",
                )
                propagate_fake_tensor(new_act_view, new_act, lambda fake: node.target(fake, node.args[1]))
            user.replace_all_uses_with(new_act_view)
            graph.erase_node(user)
            changed = True
        elif check_support_op(user):
            if user.args[0] is node:
                other_node = user.args[1]
            else:
                other_node = user.args[0]
            if isinstance(other_node, (float, int, bool)):
                other_shape = []
                other_val = other_node
            else:
                other_shape = get_node_shape(other_node)
                other_val = get_node_meta(other_node)
            result_shape = get_node_shape(user)
            orig_shape = get_node_shape(node.args[0])
            if other_shape is not None and result_shape is not None and view_shape is not None and orig_shape is not None:
                no_broadcast_dims = min(len(other_shape), len(orig_shape))
                if result_shape == view_shape and (
                    len(other_shape) == 0 or orig_shape[-no_broadcast_dims:] == view_shape[-no_broadcast_dims:]
                ):
                    with graph.inserting_before(user):
                        new_args = list(user.args)
                        for x, arg in enumerate(new_args):
                            if arg is node:
                                new_args[x] = node.args[0]
                                view_index = x
                        new_add = graph.create_node(
                            op="call_function",
                            target=user.target,
                            args=tuple(new_args),
                            name=user.name + "_replacement",
                        )
                        if view_index == 0:
                            propagate_fake_tensor(new_add, node.args[0], lambda fake: user.target(fake, other_val))
                        else:
                            propagate_fake_tensor(new_add, node.args[0], lambda fake: user.target(other_val, fake))
                        new_add_view = graph.create_node(
                            op="call_function",
                            target=node.target,
                            args=(new_add, node.args[1]),
                            name=node.name + "_replacement",
                        )

                        propagate_fake_tensor(new_add_view, new_add, lambda fake: node.target(fake, node.args[1]))
                    user.replace_all_uses_with(new_add_view)
                    graph.erase_node(user)
                    changed = True
    eliminate_dead_code(graph, changed, fold_sink_view.__name__)


@register_custom_pass(PassType.POST)
def fold_slice(graph: torch.fx.Graph) -> None:
    changed = False
    for node in graph.nodes:
        if node.op != "call_function":
            continue

        if node.target == torch.ops.aten.slice.Tensor:
            if _fold_slice(node, graph):
                changed = True
                log.info(f"FoldSliceLike: Folded slice node {node.name}")
        elif node.target == torch.ops.aten.slice_scatter.default:
            if _fold_slice_scatter(node, graph):
                log.info(f"FoldSliceLike: Folded slice_scatter node {node.name}")
                changed = True
    eliminate_dead_code(graph, changed, fold_slice.__name__)


@register_custom_pass(PassType.POST)
def fold_squeeze(graph: torch.fx.Graph) -> None:
    changed = False
    for node in reversed(graph.nodes):
        if not check_squeeze_op(node):
            continue
        prev = node.args[0]
        if len(prev.users) > 1:
            continue
        # case1: squeeze → squeeze
        if check_squeeze_op(prev):
            if len(node.args) == 1:
                node.replace_input_with(prev, prev.args[0])
                changed = True
            elif len(prev.args) == 1:
                node.replace_all_uses_with(prev)
                propagate_fake_tensor(prev, node, lambda x: x)
                graph.erase_node(node)
                changed = True
        # case2: squeeze → unsqueeze
        elif check_unsqueeze_op(prev):
            if len(node.args) == 1:
                node.replace_input_with(prev, prev.args[0])
                changed = True
            elif match(prev.args[1], node.args[1]):
                node.replace_all_uses_with(prev.args[0])
                propagate_fake_tensor(prev.args[0], node, lambda x: x)
                changed = True
    eliminate_dead_code(graph, changed, fold_squeeze.__name__)


@register_custom_pass(PassType.POST)
def fold_to_copy(graph: torch.fx.Graph) -> None:
    changed = False
    output_node: torch.fx.Node = list(graph.nodes)[-1]
    if output_node.op != "output":
        return
    output_storages = set()
    for n in output_node.all_input_nodes:
        identity = get_node_unique_id(n)
        if identity is not None:
            output_storages.add(identity)
    if not output_storages:
        return
    candidates = [
        node
        for node in graph.nodes
        if node.op == "call_function"
        and node.target == torch.ops.aten._to_copy.default
        and has_storage_or_layout(node)
        and get_node_unique_id(node) not in output_storages
    ]

    def _useless_to_copy(copy: torch.fx.Node) -> bool:
        inp = copy.args[0]
        copy_dtype = copy.kwargs.get("dtype", None)
        copy_meta = get_node_meta(copy)
        in_meta = get_node_meta(inp)
        if copy_meta is None or in_meta is None:
            return False
        if copy_dtype is not None and copy_dtype != in_meta.dtype:
            return False
        if in_meta.dtype != copy_meta.dtype:
            return False
        if "layout" in copy.kwargs:
            return False

        if hasattr(copy_meta, "device") and hasattr(in_meta, "device"):
            if in_meta.device != copy_meta.device:
                return False
            
        if "pin_memory" in copy.kwargs or "non_blocking" in copy.kwargs:
            return False
        if "memory_format" in copy.kwargs:
            return (
                "tensor_meta" in inp.meta
                and "tensor_meta" in copy.meta
                and inp.meta["tensor_meta"].memory_format
                == copy.meta["tensor_meta"].memory_format
            )
        return True

    for _to_copy in candidates:
        if _useless_to_copy(_to_copy):
            _to_copy.replace_all_uses_with(_to_copy.args[0])
            propagate_fake_tensor(_to_copy.args[0], _to_copy, lambda x: x)
            graph.erase_node(_to_copy)
            changed = True
    eliminate_dead_code(graph, changed, fold_to_copy.__name__)


@register_custom_pass(PassType.POST)
def view_fold_pass(graph) -> None:
    changed = False
    view_tup = (
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
    )
    _view_like_ops = (
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.squeeze.default,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.dims,
        torch.ops.aten.unsqueeze.default,
    )
    candidates = [
        node
        for node in graph.nodes
        if node.op == "call_function" and node.target in view_tup
    ]
    for view in candidates:
        inp = view.args[0]
        if (
          isinstance(inp, torch.fx.Node)
          and inp.op == "call_function"
          and inp.target in _view_like_ops
        ):
            view.replace_input_with(inp, inp.args[0])
            changed = True
        else:
            target_shape = view.args[1]
            if not isinstance(target_shape, list):
                continue
            inp_shape = get_node_shape(inp)
            if inp_shape is not None:
                if target_shape == list(inp_shape):
                    view.replace_all_uses_with(inp)
                    propagate_fake_tensor(inp, view, lambda x: x)
                    graph.erase_node(view)
                    changed = True
    eliminate_dead_code(graph, changed, view_fold_pass.__name__)


@register_custom_pass(PassType.POST)
def fold_where(graph: torch.fx.Graph) -> None:
    changed = False

    for where in reversed(graph.nodes):
        if not check_where_op(where):
            continue
        inp = where.args[1]
        other = where.args[2]
        if (
            (inp == other)
            or (is_one_like(inp) and is_one_like(other))
            or (is_zero_like(inp) and is_zero_like(other))
        ):
            with graph.inserting_before(where):
                res = get_binary_fold_result(graph, inp, where.meta)

            if res is not None:
                where.replace_all_uses_with(res)
                graph.erase_node(where)
                changed = True
    eliminate_dead_code(graph, changed, fold_where.__name__)


@register_custom_pass(PassType.POST)
def fold_redundant_ops(graph: torch.fx.Graph):
    changed = False
    while True:
        any_removed = False
        nodes = list(graph.nodes)
        for node in nodes:
            if node.op != "call_function":
                continue
            if node.target not in (torch.ops.aten.view.default, torch.ops.aten.reshape.default):
                continue

            view_node = node
            if not view_node.args:
                continue
            first_arg = view_node.args[0]
            if not isinstance(first_arg, torch.fx.Node):
                continue
            users = list(view_node.users)
            for user in users:
                if user.op != "call_function" or user.target != torch.ops.aten.squeeze.dim:
                    continue
                squeeze_node = user
                if not squeeze_node.args:
                    continue
                if squeeze_node.args[0] is not view_node:
                    continue
                in_meta = _get_tensor_meta(first_arg)
                squeeze_out_meta = _get_tensor_meta(squeeze_node)
                in_shape = get_node_shape(first_arg)
                squeeze_out_shape = get_node_shape(squeeze_node)  
                if in_meta is None or squeeze_out_meta is None:
                    continue
                if in_shape is None or squeeze_out_shape is None:
                    continue
                if in_shape != squeeze_out_shape:
                    continue
                if in_meta.dtype != squeeze_out_meta.dtype:
                    continue
                squeeze_node.replace_all_uses_with(first_arg)
                propagate_fake_tensor(first_arg, squeeze_node, lambda x: x)
                graph.erase_node(squeeze_node)
                if not list(view_node.users):
                    graph.erase_node(view_node)

                any_removed = True
                changed = True
                break

            if any_removed:
                break

        if not any_removed:
            break
    eliminate_dead_code(graph, changed, fold_redundant_ops.__name__)


@register_custom_pass(PassType.PRE)
def dtype_optimal_pass(graph: torch.fx.Graph) -> None:
    int32_min, int32_max = -2**31, 2**31 - 1
    cast_dtype_limit = [torch.float32, torch.int32, torch.bool, torch.int16, torch.int8]
    changed = False
    for node in list(graph.nodes):  # 使用list避免修改时迭代问题
        if node.op == 'call_function' and node.target == torch.arange \
            and node.kwargs.get('dtype', None) == torch.int64:
            # 步骤1: 动态提取 start/end/step (处理不同 args 长度)
            args_len = len(node.args)
            start = 0
            end = None
            step = 1
            if args_len == 1:
                end = node.args[0]  # arange(end)
            elif args_len == 2:
                start = node.args[0]
                end = node.args[1]  # arange(start, end)
            elif args_len >= 3:
                start = node.args[0]
                end = node.args[1]
                step = node.args[2]  # arange(start, end, step)
            # 合并 kwargs 覆盖 (e.g., 用户指定 kwargs['start'])
            start = node.kwargs.get('start', start)
            end = node.kwargs.get('end', end)
            step = node.kwargs.get('step', step)
            # 如果 end 为 None，假设无限或跳过 (罕见，但安全)
            if end is None:
                continue
            # 静态范围检查 (所有参数是常量)
            if all(isinstance(p, (int, float)) for p in [start, step, end]):
                if step == 0:
                    continue
                # 如果 step 非整数且 dtype 是 int，警告 (arange 会自动转为 float)
                if not isinstance(step, int):
                    continue
                # 计算序列长度和 min/max 值
                num_elements = math.ceil((end - start) / step) if step > 0 else math.ceil((start - end) / -step)
                seq_min = min(start, start + (num_elements - 1) * step)
                seq_max = max(start, start + (num_elements - 1) * step)
                if seq_min > int32_min and seq_max < int32_max:
                    node.kwargs = {**node.kwargs, 'dtype': torch.int32}
                    changed = True
        if node.op == 'call_method':
            input_node = node.args[0]
            input_fake = input_node.meta.get('example_value', None) if hasattr(input_node, 'meta') else None
            input_dtype = input_fake.dtype if input_fake is not None else None
            target_dtype = node.args[1] if len(node.args) > 1 else node.kwargs.get('dtype', None)
            if input_dtype in cast_dtype_limit and node.target == 'to' and target_dtype == torch.int64:
                if len(node.args) > 1:
                    node.args = (node.args[0], torch.int32)  # 更新 positional dtype
                else:
                    node.kwargs = {**node.kwargs, 'dtype': torch.int32}  # 更新 kwargs dtype
                changed = True
    eliminate_dead_code(graph, changed, dtype_optimal_pass.__name__, False)


@register_custom_pass(PassType.PRE)
def fusion_attention_v3_pass(graph: torch.fx.Graph) -> None:
    changed = False
    for node in list(graph.nodes):  # 使用list避免迭代时修改图结构
        if node.op == 'call_function' and node.target == torch.ops.npu.npu_fusion_attention.default:
            # 创建新节点调用v3版本
            with graph.inserting_before(node):
                new_node = graph.call_function(
                    torch.ops.npu.npu_fusion_attention_v3.default,
                    args=node.args,
                    kwargs=node.kwargs
                )
                new_node.meta.update(node.meta)
            node.replace_all_uses_with(new_node)
            graph.erase_node(node)
            changed = True
    eliminate_dead_code(graph, changed, fusion_attention_v3_pass.__name__, False)


@register_custom_pass(PassType.POST)
def cat_to_view_pass(graph: torch.fx.Graph) -> None:
    """POST pass — collapse ``cat([slice(p, d, k_i, k_{i+1}) for i],
    dim=d)`` when the slices tile ``p`` along ``d`` with a
    contiguous, non-overlapping full cover.

    Two rewrite paths, picked by cat-order:

    * **Identity order** — slices appear in the cat in the same order
      as their ``start`` offsets, reconstructing ``p`` verbatim.  The
      ``cat`` is replaced by ``p`` directly (a zero-op view
      elimination).  This is the post-hoisting DLRM path, where
      :func:`batch_embedding_fusion_pass` surfaces ``N`` slices of a
      single ``embedding(W, parent)`` that a downstream layer
      unintentionally recat-reconstructs.

    * **Cyclic rotation** — slices appear in a cyclic permutation of
      the sorted order (the first ``k`` elements are rolled off the
      front to the back, for some ``k``).  The ``cat`` is replaced
      by ``aten.roll.default(p, [-k], [d])`` — single op, single
      kernel, no strided reads; this removes ``N`` slice buffers and
      the ``N``-ary cat.  Typical triggers: rotary position
      embedding's half-swap ``cat([x[..., half:], x[..., :half]], -1)``,
      sequence-shift augmentation in recommendation encoders, and
      feature-shard round-robin rebalancers.

    Non-cyclic permutations (e.g. arbitrary reshuffles) are *not*
    rewritten — ``roll`` cannot express them and a generic
    ``index_select`` would trade the ``N`` slice reads for one
    gather whose profitability is unclear.  The pass falls through
    for those cases.

    Distinct from :func:`cat_slice_cat_fold_pass`, which requires
    the parent to itself be an ``aten.cat`` and matches by exact
    tensor identity of the original inputs; here the parent is **any**
    node and the rewrite is grounded purely in shape-and-range
    reasoning.

    Four guards (all paths):

    1. Every cat input is ``aten.slice.Tensor`` of the **same**
       parent ``p`` along the **same** integer-stepped dim.
    2. ``cat_dim == slice_dim`` (after normalising negative indices
       against the rank).
    3. Intervals, when sorted by ``start``, exactly cover
       ``[0, p.shape[slice_dim])`` — no gap, no overlap.
    4. ``cat.shape == parent.shape`` (no implicit broadcasting shift).

    Identity-path guard additionally requires the cat order to equal
    the sorted order; rotation-path additionally requires it to be
    a cyclic permutation.
    """
    target_cat = torch.ops.aten.cat.default
    target_slice = torch.ops.aten.slice.Tensor
    changed = False

    for cat in list(graph.nodes):
        if cat.op != 'call_function' or cat.target != target_cat:
            continue
        if not cat.args:
            continue
        cat_inputs = cat.args[0]
        if not isinstance(cat_inputs, (list, tuple)) or len(cat_inputs) < 2:
            continue
        cat_shape = get_node_shape(cat)
        if cat_shape is None:
            continue
        rank = len(cat_shape)
        cat_dim_raw = cat.args[1] if len(cat.args) > 1 else cat.kwargs.get('dim', 0)
        if not isinstance(cat_dim_raw, int):
            continue
        cat_dim = cat_dim_raw + rank if cat_dim_raw < 0 else cat_dim_raw

        parent = None
        intervals = []
        valid = True
        for inp in cat_inputs:
            if not (isinstance(inp, torch.fx.Node)
                    and inp.op == 'call_function'
                    and inp.target == target_slice
                    and len(inp.args) >= 2):
                valid = False
                break
            p = inp.args[0]
            sl_dim_raw = inp.args[1]
            if not isinstance(sl_dim_raw, int):
                valid = False
                break
            sl_dim = sl_dim_raw + rank if sl_dim_raw < 0 else sl_dim_raw
            if sl_dim != cat_dim:
                valid = False
                break
            sl_step = inp.args[4] if len(inp.args) > 4 else 1
            if sl_step not in (1, None):
                valid = False
                break
            sl_start = inp.args[2] if len(inp.args) > 2 else 0
            sl_end = inp.args[3] if len(inp.args) > 3 else None
            if not isinstance(sl_start, int):
                valid = False
                break
            if sl_end is not None and not isinstance(sl_end, int):
                valid = False
                break
            if parent is None:
                parent = p
            elif parent is not p:
                valid = False
                break
            intervals.append((sl_start, sl_end))

        if not valid or parent is None:
            continue
        parent_shape = get_node_shape(parent)
        if parent_shape is None or len(parent_shape) != rank:
            continue
        if list(parent_shape) != list(cat_shape):
            continue
        dim_size_raw = parent_shape[cat_dim]
        if isinstance(dim_size_raw, torch.SymInt):
            continue
        dim_size = int(dim_size_raw)

        normalised = []
        ok = True
        for s, e in intervals:
            s_norm = s if s >= 0 else s + dim_size
            e_norm = dim_size if e is None else (e if e >= 0 else e + dim_size)
            e_norm = min(e_norm, dim_size)
            if s_norm < 0 or e_norm <= s_norm:
                ok = False
                break
            normalised.append((s_norm, e_norm))
        if not ok:
            continue

        sorted_intervals = sorted(normalised, key=lambda se: se[0])
        expected = 0
        full_cover = True
        for s, e in sorted_intervals:
            if s != expected:
                full_cover = False
                break
            expected = e
        if not full_cover or expected != dim_size:
            continue

        if normalised == sorted_intervals:
            cat.replace_all_uses_with(parent)
            changed = True
            log.info(
                "cat_to_view_pass: collapsed cat(%d slices, dim=%d) of %s "
                "→ identity view (full cover [0, %d))",
                len(cat_inputs), cat_dim, parent.name, dim_size,
            )
            continue

        rotation = None
        n_blocks = len(sorted_intervals)
        for i in range(1, n_blocks):
            if normalised == sorted_intervals[i:] + sorted_intervals[:i]:
                rotation = i
                break
        if rotation is None:
            continue

        shift = -normalised[0][0]

        parent_fake = parent.meta.get('val')
        fake_mode = (getattr(parent_fake, 'fake_mode', None)
                     if parent_fake is not None else None)
        roll_fake = None
        if fake_mode is not None and parent_fake is not None:
            try:
                with fake_mode:
                    roll_fake = torch.ops.aten.roll.default(
                        parent_fake, [shift], [cat_dim],
                    )
            except Exception:
                roll_fake = None

        with graph.inserting_before(cat):
            roll_node = graph.call_function(
                torch.ops.aten.roll.default,
                args=(parent, [shift], [cat_dim]),
            )
            if roll_fake is not None:
                roll_node.meta['val'] = roll_fake
            elif 'val' in cat.meta:
                roll_node.meta['val'] = cat.meta['val']

        cat.replace_all_uses_with(roll_node)
        changed = True
        log.info(
            "cat_to_view_pass: collapsed cat(%d slices, dim=%d) of %s "
            "→ roll(shift=%d) (cyclic rotation of full cover [0, %d))",
            len(cat_inputs), cat_dim, parent.name, shift, dim_size,
        )

    eliminate_dead_code(graph, changed, cat_to_view_pass.__name__)


_REPEAT_BROADCAST_FRIENDLY_OPS = frozenset({
    torch.ops.aten.mul.Tensor,
    torch.ops.aten.add.Tensor,
    torch.ops.aten.sub.Tensor,
    torch.ops.aten.div.Tensor,
    torch.ops.aten.where.self,
    torch.ops.aten.eq.Tensor,
    torch.ops.aten.ne.Tensor,
    torch.ops.aten.lt.Tensor,
    torch.ops.aten.le.Tensor,
    torch.ops.aten.gt.Tensor,
    torch.ops.aten.ge.Tensor,
    torch.ops.aten.eq.Scalar,
    torch.ops.aten.ne.Scalar,
    torch.ops.aten.lt.Scalar,
    torch.ops.aten.le.Scalar,
    torch.ops.aten.gt.Scalar,
    torch.ops.aten.ge.Scalar,
    torch.ops.aten.logical_and.default,
    torch.ops.aten.logical_or.default,
    torch.ops.aten.logical_xor.default,
    torch.ops.aten.logical_not.default,
    torch.ops.aten.bitwise_and.Tensor,
    torch.ops.aten.bitwise_or.Tensor,
    torch.ops.aten.bitwise_xor.Tensor,
    torch.ops.aten.bitwise_not.default,
    torch.ops.aten.maximum.default,
    torch.ops.aten.minimum.default,
    torch.ops.aten.fmod.Tensor,
    torch.ops.aten.pow.Tensor_Tensor,
    torch.ops.aten.masked_fill.Scalar,
    torch.ops.aten.masked_fill.Tensor,
})


@register_custom_pass(PassType.POST)
def repeat_to_expand_pass(graph: torch.fx.Graph) -> None:
    """POST pass — rewrite ``aten.repeat.default`` into
    ``aten.expand.default`` whenever the repeat is purely a broadcast
    (only size-1 input dims are repeated) and every consumer can
    handle a stride-0 (broadcast) input directly.

    ``aten.repeat`` always materialises a new contiguous tensor —
    ``[B, 1, 1, K] → repeat([1, H, 1, 1]) → [B, H, 1, K]`` is an
    explicit copy of the same data ``H`` times even though every
    consumer that reads it (``mul``, ``where``, comparisons, …)
    natively broadcasts a stride-0 dim for free.  ``aten.expand``
    produces an equivalent logical shape as a zero-copy view, so the
    rewrite drops one pointwise kernel and one ``H``-fold buffer per
    matched site.

    Surfaces densely in attention-style layouts (multi-head padding
    masks, score-bias tiling) and in any recommendation tower that
    aligns a per-batch mask to a per-head / per-feature broadcast
    target.  ETA's ``view([-1, 1, 1, K]) → repeat([1, H, 1, 1])``
    pattern in target-attention masking fires this pass on every
    retrieval branch.

    Fires iff:

    1. ``rpt`` is ``aten.repeat.default(input, repeats)``.
    2. ``input`` has a fully-static (no ``SymInt``) shape and
       ``len(repeats) == input.rank`` (we don't handle the
       rank-extending form where ``repeats`` is longer than
       ``input.rank`` — those are rare and require leading
       ``unsqueeze`` insertion).
    3. For every dim where ``repeats[i] != 1``, ``input.shape[i] == 1``
       — i.e. the repeat is broadcast-equivalent, never a true
       per-element duplication of distinct values.
    4. Every consumer of ``rpt`` is a call_function in
       :data:`_REPEAT_BROADCAST_FRIENDLY_OPS` (broadcast-aware
       elementwise / comparison / logical / where / masked_fill).
       A non-broadcasting consumer (``cat``, ``stack``, BLAS, etc.)
       aborts because its semantics may genuinely depend on the
       materialised contiguous form.

    Replacement: ``aten.expand.default(input, [r₀·s₀, r₁·s₁, …])``
    inserted before ``rpt``; original repeat node is replaced and
    DCE'd.  The expand output has stride 0 along the formerly
    size-1 dims that were repeated, which is exactly the broadcast
    semantics consumers expect.
    """
    target_repeat = torch.ops.aten.repeat.default
    changed = False

    for rpt in list(graph.nodes):
        if rpt.op != 'call_function' or rpt.target is not target_repeat:
            continue
        if len(rpt.args) < 2:
            continue
        inp = rpt.args[0]
        repeats = rpt.args[1]
        if not isinstance(inp, torch.fx.Node):
            continue
        if not isinstance(repeats, (list, tuple)):
            continue

        in_shape = get_node_shape(inp)
        if in_shape is None:
            continue
        if len(repeats) != len(in_shape):
            continue

        valid = True
        for r, s in zip(repeats, in_shape):
            if isinstance(r, torch.SymInt) or isinstance(s, torch.SymInt):
                valid = False
                break
            if not (isinstance(r, int) and isinstance(s, int)):
                valid = False
                break
            if r != 1 and s != 1:
                valid = False
                break
        if not valid:
            continue

        users_ok = all(
            (u.op == 'call_function'
             and u.target in _REPEAT_BROADCAST_FRIENDLY_OPS)
            for u in rpt.users
        )
        if not users_ok or not list(rpt.users):
            continue

        out_shape = [int(r) * int(s) for r, s in zip(repeats, in_shape)]

        inp_fake = inp.meta.get('val')
        fake_mode = (
            getattr(inp_fake, 'fake_mode', None)
            if inp_fake is not None else None
        )

        with graph.inserting_before(rpt):
            exp = graph.call_function(
                torch.ops.aten.expand.default,
                args=(inp, list(out_shape)),
            )
        if 'val' in rpt.meta:
            exp.meta['val'] = rpt.meta['val']
        elif fake_mode is not None and inp_fake is not None:
            try:
                with fake_mode:
                    exp.meta['val'] = torch.ops.aten.expand.default(
                        inp_fake, out_shape,
                    )
            except Exception:
                pass

        rpt.replace_all_uses_with(exp)
        changed = True
        log.info(
            "repeat_to_expand_pass: rewrote repeat(%s, %s) → "
            "expand(%s, %s) (broadcast-only, %d consumer%s)",
            inp.name, list(repeats), inp.name, out_shape,
            len(exp.users), '' if len(exp.users) == 1 else 's',
        )

    eliminate_dead_code(graph, changed, repeat_to_expand_pass.__name__)


_IOTA_DTYPE_TRANSPARENT_OPS = frozenset({
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten._unsafe_view.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
    torch.ops.aten.permute.default,
    torch.ops.aten.transpose.int,
    torch.ops.aten.expand.default,
    torch.ops.aten.broadcast_to.default,
    torch.ops.aten.clone.default,
    torch.ops.aten.add.Tensor,
    torch.ops.aten.sub.Tensor,
    torch.ops.aten.mul.Tensor,
    torch.ops.aten.neg.default,
    torch.ops.aten.abs.default,
})

_IOTA_DTYPE_CLOSING_OPS = frozenset({
    torch.ops.aten.ge.Scalar, torch.ops.aten.ge.Tensor,
    torch.ops.aten.gt.Scalar, torch.ops.aten.gt.Tensor,
    torch.ops.aten.le.Scalar, torch.ops.aten.le.Tensor,
    torch.ops.aten.lt.Scalar, torch.ops.aten.lt.Tensor,
    torch.ops.aten.eq.Scalar, torch.ops.aten.eq.Tensor,
    torch.ops.aten.ne.Scalar, torch.ops.aten.ne.Tensor,
    torch.ops.aten._to_copy.default,
    torch.ops.prims.convert_element_type.default,
})


def _prims_iota_value_range(node):
    """Return ``(lo, hi_exclusive)`` — the closed-open value range of
    the tensor produced by a ``prims.iota.default`` node, or ``None``
    if any of length/start/step isn't a concrete Python int.
    """
    if not (node.op == 'call_function'
            and node.target is torch.ops.prims.iota.default
            and node.args):
        return None
    length = node.args[0]
    start = node.kwargs.get('start', 0)
    step = node.kwargs.get('step', 1)
    if not (isinstance(length, int) and isinstance(start, int)
            and isinstance(step, int)):
        return None
    if length <= 0:
        return (start, start)
    last = start + (length - 1) * step
    lo = min(start, last)
    hi = max(start, last)
    return (lo, hi + 1)


def _collect_iota_downcast_closure(iota_node):
    """Forward-BFS from ``iota_node`` to verify every transitive user
    is either a dtype-transparent pointwise / view-like op or a
    dtype-closing op (comparison / cast).  Returns the list of
    transparent "middle" nodes whose ``meta['val']`` must be
    refreshed after the downcast, or ``None`` if any user falls
    outside the whitelists (which aborts the downcast).
    """
    middle_ids = set()
    queue = [iota_node]
    while queue:
        cur = queue.pop(0)
        for user in cur.users:
            if user.op != 'call_function':
                return None
            t = user.target
            if t in _IOTA_DTYPE_CLOSING_OPS:
                continue
            if t in _IOTA_DTYPE_TRANSPARENT_OPS:
                if id(user) in middle_ids:
                    continue
                middle_ids.add(id(user))
                queue.append(user)
                continue
            return None
    return middle_ids


def _refresh_fake_meta(node, fake_mode):
    """Recompute ``node.meta['val']`` by re-running ``node.target``
    under ``fake_mode`` with the current meta of its inputs.  Silent
    no-op on failure (leaves stale meta in place).
    """
    def resolve(arg):
        if isinstance(arg, torch.fx.Node):
            return arg.meta.get('val', arg)
        if isinstance(arg, (list, tuple)):
            return type(arg)(resolve(x) for x in arg)
        return arg

    try:
        with fake_mode:
            new_val = node.target(
                *[resolve(a) for a in node.args],
                **{k: resolve(v) for k, v in node.kwargs.items()},
            )
        node.meta['val'] = new_val
    except Exception:
        pass


_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1


def _hashable_const_key(value):
    """Canonicalise an FX-call argument value into a hashable key for
    constant-call CSE.  Lists become ``('__list__', …)`` tuples, dicts
    become sorted ``('__dict__', …)`` tuples, and any other unhashable
    object surfaces as ``TypeError`` (the caller treats this as an
    abort signal and skips that node).  Plain scalars, strings,
    ``torch.dtype`` / ``torch.device`` / ``torch.layout`` / ``torch.memory_format``,
    and ``None`` all pass through unchanged because they're already
    hashable.
    """
    if isinstance(value, list):
        return ('__list__',) + tuple(_hashable_const_key(v) for v in value)
    if isinstance(value, tuple):
        return ('__tuple__',) + tuple(_hashable_const_key(v) for v in value)
    if isinstance(value, dict):
        return ('__dict__',) + tuple(
            sorted((k, _hashable_const_key(v)) for k, v in value.items())
        )
    hash(value)
    return value


def _cse_constant_call(graph, target):
    """Common-subexpression-eliminate every ``call_function`` node
    targeting ``target`` whose ``(args, kwargs)`` are byte-identical
    after :func:`_hashable_const_key` normalisation.  Returns ``True``
    iff at least one duplicate was merged.

    Used for purely-constant producers (``prims.iota.default``,
    ``aten.arange.default``, ``aten.full.default``) that surface as
    repeated nodes when the model code constructs the same constant
    in multiple Python sites — extremely common in recommendation
    feature-tower / mask-padding paths where the same scalar
    fill (e.g. ``-2³² + 1``) or zero buffer is built once per
    feature column.
    """
    seen = {}
    changed = False
    for n in list(graph.nodes):
        if n.op != 'call_function' or n.target is not target:
            continue
        try:
            key = (
                tuple(_hashable_const_key(a) for a in n.args),
                tuple(sorted(
                    (k, _hashable_const_key(v)) for k, v in n.kwargs.items()
                )),
            )
        except TypeError:
            continue
        if key in seen:
            n.replace_all_uses_with(seen[key])
            changed = True
        else:
            seen[key] = n
    return changed


@register_custom_pass(PassType.POST)
def fold_iota_arithmetic_pass(graph: torch.fx.Graph) -> None:
    """POST pass — three micro-folds for iota-derived arithmetic chains
    that surface in the DLRM upper-triangular mask construction.

    **(1) constant-call CSE** — duplicate ``prims.iota.default``,
    ``aten.arange.default`` and ``aten.full.default`` nodes whose
    args (and kwargs) are byte-identical (after hashable
    normalisation of list/dict/tuple containers) are merged into one.
    Tracing routinely emits

    * two iotas of the same length when the model code writes
      ``iota[None, :] - iota[:, None]`` because the two unsqueeze
      indexings desugar through independent ``__getitem__`` calls;
    * one ``aten.full([...], 0, dtype=int64)`` per
      ``where(feature == -1, zeros_like, feature)`` sentinel-replace
      site — recommendation models with N sparse columns emit N
      identical zero fills;
    * one ``aten.full([...], -inf-ish)`` per masked-topk / masked-
      softmax site — ETA's LSH retrieval head emits up to seven
      identical ``-2³²`` paddings per behaviour column, plus another
      seven identical ``[B, H, 1, K]`` shapes for the attention
      score padding.

    Keeping these duplicates alive costs a const-init kernel and a
    full-sized buffer per copy; CSE reduces this to one shared node
    that all consumers fan out from.

    **(2) int64 → int32 downcast** — a ``prims.iota.default`` node
    whose full value range ``[start, start + length*step)`` fits in
    signed int32 and whose transitive users are all
    dtype-transparent (view-like + arithmetic ``add/sub/mul/neg/abs``)
    or dtype-closing (comparison / ``_to_copy`` / ``convert_element_type``)
    is rewritten to produce ``int32`` values instead of ``int64``.
    ``meta['val']`` is refreshed along the closure so downstream
    passes observe the correct reduced dtype.

    Indexing users (``aten.embedding``, ``gather``, ``index``,
    ``index_select``, ``scatter``, ``index_put``) abort the downcast
    because they semantically require ``int64`` indices on most NPU
    backends.  A conservative whitelist is used rather than a
    blacklist so any unknown consumer aborts safely.

    For the DLRM ``triu`` mask with ``L ≤ 2³¹-1`` (here ``L=408``)
    the iota values fit comfortably in int32; the downcast halves
    the memory footprint of the iota and its intermediate ``sub``
    buffer and feeds an int32→bool comparison into
    ``broadcast_const_mask_compress`` downstream.

    **(3) sub-then-cmp fold** — comparison-against-zero of a
    subtraction is rewritten through the algebraic identity
    ``cmp(a - b, 0) ≡ cmp(a, b)``.  The ``Scalar`` overload (rhs
    literal 0) is folded into the corresponding ``Tensor`` overload
    on ``a, b`` directly::

        sub.Tensor(a, b) ≥  0  →  ge.Tensor(a, b)
        sub.Tensor(a, b) >  0  →  gt.Tensor(a, b)
        sub.Tensor(a, b) ≤  0  →  le.Tensor(a, b)
        sub.Tensor(a, b) <  0  →  lt.Tensor(a, b)
        sub.Tensor(a, b) == 0  →  eq.Tensor(a, b)
        sub.Tensor(a, b) != 0  →  ne.Tensor(a, b)

    Only the ``alpha=1`` form of ``sub.Tensor`` is folded; with a
    non-unit ``alpha`` the identity above no longer holds.  Only the
    rhs-literal-0 case is folded; folding ``cmp(sub(a, k), k)`` would
    introduce overflow risks under signed-integer wrap-around so it
    is intentionally left alone.

    Pass ordering — (1) runs first so two originally-duplicate
    iotas coalesce into one before (2) computes their closure;
    (2) then runs before (3) so the ``sub → cmp.Scalar`` chain is
    still intact and its intermediate ``sub`` buffer shrinks with
    the downcast; (3) finally erases the ``sub`` entirely.

    Net effect on the DLRM mask:
    ``2× iota[i64] → unsqueeze ×2 → sub.Tensor[i64] → ge.Scalar[b8]``
    becomes
    ``1× iota[i32] → unsqueeze ×2 → ge.Tensor[b8]`` — one less
    iota, one less kernel, and every surviving int64 intermediate
    halved to int32.  Paired with the ``broadcast_const_mask_compress``
    POST pass, the full mask construction drops from seven ops to
    three.
    """
    changed = False

    iota_target = torch.ops.prims.iota.default
    for tgt in (
        iota_target,
        torch.ops.aten.arange.default,
        torch.ops.aten.full.default,
    ):
        if _cse_constant_call(graph, tgt):
            changed = True

    for iota in list(graph.nodes):
        if iota.op != 'call_function' or iota.target is not iota_target:
            continue
        if iota.kwargs.get('dtype') is not torch.int64:
            continue
        rng = _prims_iota_value_range(iota)
        if rng is None:
            continue
        lo, hi_exc = rng
        if lo < _INT32_MIN or hi_exc - 1 > _INT32_MAX:
            continue

        fake = iota.meta.get('val')
        fake_mode = getattr(fake, 'fake_mode', None) if fake is not None else None
        if fake_mode is None:
            continue

        middle_ids = _collect_iota_downcast_closure(iota)
        if middle_ids is None:
            continue

        new_kwargs = dict(iota.kwargs)
        new_kwargs['dtype'] = torch.int32
        iota.kwargs = new_kwargs
        _refresh_fake_meta(iota, fake_mode)
        if iota.meta.get('val') is None or iota.meta['val'].dtype is not torch.int32:
            new_kwargs['dtype'] = torch.int64
            iota.kwargs = new_kwargs
            _refresh_fake_meta(iota, fake_mode)
            continue

        middle_nodes_in_topo = [
            n for n in graph.nodes if id(n) in middle_ids
        ]
        for n in middle_nodes_in_topo:
            _refresh_fake_meta(n, fake_mode)
        for n in list(graph.nodes):
            if (n.op == 'call_function'
                    and n.target in _IOTA_DTYPE_CLOSING_OPS
                    and any(u is iota or id(u) in middle_ids
                            for u in n.all_input_nodes)):
                _refresh_fake_meta(n, fake_mode)

        changed = True
        log.info(
            "fold_iota_arithmetic_pass: downcast iota[%d,%d) int64 → int32"
            " (%d transparent user%s in closure)",
            lo, hi_exc, len(middle_ids),
            '' if len(middle_ids) == 1 else 's',
        )

    cmp_scalar_to_tensor = {
        torch.ops.aten.ge.Scalar: torch.ops.aten.ge.Tensor,
        torch.ops.aten.gt.Scalar: torch.ops.aten.gt.Tensor,
        torch.ops.aten.le.Scalar: torch.ops.aten.le.Tensor,
        torch.ops.aten.lt.Scalar: torch.ops.aten.lt.Tensor,
        torch.ops.aten.eq.Scalar: torch.ops.aten.eq.Tensor,
        torch.ops.aten.ne.Scalar: torch.ops.aten.ne.Tensor,
    }

    for cmp in list(graph.nodes):
        if cmp.op != 'call_function' or cmp.target not in cmp_scalar_to_tensor:
            continue
        if len(cmp.args) < 2:
            continue
        sub = cmp.args[0]
        rhs = cmp.args[1]
        if not (isinstance(rhs, (int, float)) and rhs == 0):
            continue
        if not (isinstance(sub, torch.fx.Node)
                and sub.op == 'call_function'
                and sub.target == torch.ops.aten.sub.Tensor):
            continue
        if len(sub.args) < 2:
            continue
        alpha = sub.kwargs.get('alpha', 1)
        if alpha != 1:
            continue

        a, b = sub.args[0], sub.args[1]
        new_target = cmp_scalar_to_tensor[cmp.target]
        with graph.inserting_before(cmp):
            new_cmp = graph.call_function(new_target, args=(a, b))
        if 'val' in cmp.meta:
            new_cmp.meta['val'] = cmp.meta['val']
        cmp.replace_all_uses_with(new_cmp)
        changed = True
        log.info(
            "fold_iota_arithmetic_pass: folded %s(sub(a, b), 0) → %s(a, b)",
            cmp.target, new_target,
        )

    eliminate_dead_code(graph, changed, fold_iota_arithmetic_pass.__name__)


def _extract_const_full_scalar(node):
    """Return the scalar fill of ``aten.full.default`` when it is a
    compile-time numeric literal, else ``None``.
    """
    if not (isinstance(node, torch.fx.Node)
            and node.op == 'call_function'
            and node.target == torch.ops.aten.full.default):
        return None
    if len(node.args) < 2:
        return None
    v = node.args[1]
    return v if isinstance(v, (int, float, bool)) else None


@register_custom_pass(PassType.POST)
def broadcast_const_mask_compress(graph: torch.fx.Graph) -> None:
    """POST pass — collapse the redundant
    ``cast_to_dtype(where(bool_mask, full(c_true), full(c_false)))``
    idiom where a compact constant ``bool`` mask is *explicitly*
    materialised into a batched dtype (``bool`` or numeric) purely
    to match a downstream consumer's dtype.

    The canonical DLRM trigger (``dtype = torch.bool``) is the
    dot-interaction upper-triangular mask::

        ge      : b8[L, L]                            (iota - iota >= 0)
        full_T  : f32[B, L, L] = aten.full(1.0)
        full_F  : f32[]        = aten.full(0.0)
        w       : f32[B, L, L] = where(ge, full_T, full_F)
        cvt     : b8[B, L, L]  = w.to(bool)            # double-encode
                              └─► where.self(cvt, zero, bmm)

    The inner ``where`` is a branch-free 1/0 encoding of ``ge``
    broadcast to ``[B, L, L]``; casting it yields a tensor that
    elementwise equals ``ge`` (or ``logical_not(ge)`` if the two
    scalars swap) up to the target dtype's 0/1 representation.  All
    downstream consumers (``where.self``, ``masked_fill``, pointwise
    ops, ``mul`` by the float mask, …) natively broadcast, so the
    explicitly materialised ``B*L*L`` intermediate can be dropped
    entirely — the consumer reads the compact ``L*L`` mask directly.

    Two recovery forms are emitted depending on target dtype:

    * ``dtype == torch.bool``
      — the cast is a no-op (a bool-view of 0/1); it is erased and
      ``cvt ↦ cond`` (or ``cvt ↦ logical_not(cond)``).
    * ``dtype ≠ torch.bool`` with ``(c_true, c_false) ∈ {(1,0),(0,1)}``
      — the cast is kept (it actually changes element width) but its
      input is rewired straight to ``cond`` (or to
      ``logical_not(cond)``), dropping the f32-encoded full/where
      intermediates.

    Fires iff:

    1. ``cvt`` is a cast (``prims.convert_element_type`` /
       ``aten.to.dtype`` / ``aten._to_copy`` /
       ``npu._npu_dtype_cast``).
    2. ``cvt``'s input is ``aten.where.self(cond, full_T, full_F)``
       with ``cond`` already ``torch.bool``.
    3. ``full_T`` / ``full_F`` are ``aten.full.default`` with
       compile-time numeric scalars; for the bool target any pair
       whose truthiness differs, for numeric targets strictly
       ``(1, 0)`` or ``(0, 1)``.
    4. The intermediate ``where`` has exactly one user (``cvt``) so
       erasing the broadcast chain is side-effect free.

    Savings for DLRM (B=128, L=408): two 21M-element f32 buffers and
    two pointwise kernels eliminated per step.  For recommendation
    attention variants (DIN/DIEN) this also fires on sequence masks
    lifted to f32 through ``mask.float()``/``mask.to(x.dtype)`` —
    any model whose mask construction routes through a
    ``where(mask, full, full)`` idiom benefits.
    """
    changed = False

    for node in list(graph.nodes):
        if not is_cast_node(node):
            continue
        target_dtype = normalize_dtype(get_cast_dtype(node))
        if target_dtype is None:
            continue

        w = node.args[0] if node.args else None
        if not (isinstance(w, torch.fx.Node)
                and w.op == 'call_function'
                and w.target == torch.ops.aten.where.self):
            continue
        if len(w.args) < 3:
            continue

        w_users = [u for u in w.users if u.op != 'output']
        if len(w_users) != 1 or w_users[0] is not node:
            continue

        cond, full_t, full_f = w.args[0], w.args[1], w.args[2]
        if not (isinstance(cond, torch.fx.Node)
                and get_node_dtype(cond) == torch.bool):
            continue

        t_val = _extract_const_full_scalar(full_t)
        f_val = _extract_const_full_scalar(full_f)
        if t_val is None or f_val is None:
            continue

        t_true = bool(t_val)
        f_true = bool(f_val)
        if t_true == f_true:
            continue

        if target_dtype != torch.bool:
            if not ((t_val == 1 and f_val == 0)
                    or (t_val == 0 and f_val == 1)):
                continue

        if t_true:
            new_cond = cond
            replacement_kind = 'mask'
        else:
            cond_fake = cond.meta.get('val')
            fake_mode = (getattr(cond_fake, 'fake_mode', None)
                         if cond_fake is not None else None)

            with graph.inserting_before(node):
                new_cond = graph.call_function(
                    torch.ops.aten.logical_not.default, args=(cond,),
                )
            if fake_mode is not None:
                try:
                    with fake_mode:
                        new_cond.meta['val'] = (
                            torch.ops.aten.logical_not.default(cond_fake)
                        )
                except Exception:
                    pass
            replacement_kind = 'logical_not(mask)'

        if target_dtype == torch.bool:
            node.replace_all_uses_with(new_cond)
            action = 'drop cast, substitute mask'
        else:
            node.replace_input_with(w, new_cond)
            action = 'rewire cast input from where → mask'

        changed = True

        log.info(
            "broadcast_const_mask_compress: collapsed "
            "cast[%s](where(bool_mask, full(%s), full(%s))) → %s "
            "(%s; dropping explicit broadcast to %s)",
            target_dtype, t_val, f_val, replacement_kind, action,
            get_node_shape(w),
        )

    eliminate_dead_code(graph, changed, broadcast_const_mask_compress.__name__)


def _is_zero_tensor_source(node):
    """True iff ``node`` is a graph node that materialises an all-zero
    tensor — covers ``aten.full.default([...], 0)``, ``aten.zeros``,
    ``aten.zeros_like``, and the Python literal ``0`` / ``0.0``.
    Post-grad graphs typically lift scalar zeros into ``aten.full``
    or ``aten.zeros``, so the local check here complements
    :func:`is_zero_like` (which only covers ``zeros`` variants).
    """
    if isinstance(node, (int, float)) and node == 0:
        return True
    if not isinstance(node, torch.fx.Node):
        return False
    if node.op != 'call_function':
        return False
    if node.target in (
        torch.ops.aten.zeros.default,
        torch.ops.aten.zeros_like.default,
    ):
        return True
    if node.target is torch.ops.aten.full.default:
        fill = node.args[1] if len(node.args) > 1 else None
        return isinstance(fill, (int, float, bool)) and fill == 0
    return False


def _strip_logical_not(node):
    """If ``node`` is ``aten.logical_not.default(x)`` (or the bool
    variant ``aten.bitwise_not.default(x)`` on a bool tensor), return
    ``(x, True)``; otherwise ``(node, False)``.  Used to detect the
    ``mask`` / ``~mask`` pairing across add-compose.
    """
    if not isinstance(node, torch.fx.Node) or node.op != 'call_function':
        return node, False
    if node.target is torch.ops.aten.logical_not.default:
        return node.args[0], True
    if (node.target is torch.ops.aten.bitwise_not.default
            and get_node_dtype(node.args[0]) == torch.bool):
        return node.args[0], True
    return node, False


def _are_logically_negated_masks(m1, m2):
    """True iff ``m1`` and ``m2`` are each-other's ``logical_not``
    (walking through at most one negation layer on either side).
    """
    if m1 is m2:
        return False
    s1, neg1 = _strip_logical_not(m1)
    s2, neg2 = _strip_logical_not(m2)
    return s1 is s2 and (neg1 ^ neg2)


def _match_masked_zero_where(node):
    """If ``node`` is ``aten.where.self(cond, val, zero)``, return
    ``(cond, val)`` — else ``None``.  Both the ``cond`` slot and the
    ``val`` slot must be regular graph nodes (not scalars); the
    ``other`` slot must be a zero-tensor source.
    """
    if not (isinstance(node, torch.fx.Node)
            and node.op == 'call_function'
            and node.target is torch.ops.aten.where.self
            and len(node.args) == 3):
        return None
    cond, val, other = node.args
    if not isinstance(cond, torch.fx.Node):
        return None
    if not isinstance(val, torch.fx.Node):
        return None
    if not _is_zero_tensor_source(other):
        return None
    return cond, val


@register_custom_pass(PassType.POST)
def masked_add_compose_pass(graph: torch.fx.Graph) -> None:
    """POST pass — collapse the dual-``where`` masked-add composition
    ``where(m, a, 0) + where(~m, b, 0)`` into a single
    ``where(m, a, b)``.

    Pattern surfaces whenever a model encodes a two-branch selection
    via masked arithmetic instead of a direct branch — common in
    recommendation towers:

    * MMOE / PLE gate fan-out where one branch masks *in*-domain
      experts and the other masks *out*-of-domain ones.
    * DIN / DIEN sequence encoders that zero out padded positions on
      both the ``query·key`` path and the ``value`` path.
    * Any feature interaction that is routed through
      ``mask.float() * a + (1-mask).float() * b`` after the
      companion :func:`bool_cast_mul_to_where_pass` rewrites each
      ``cast(mask) * x`` into ``where(mask, x, 0)``.

    Rewrite: given an ``aten.add.Tensor`` whose two operands are
    ``where(m1, a, 0)`` and ``where(m2, b, 0)`` with ``m2`` the
    (direct) ``logical_not`` / ``bitwise_not`` of ``m1`` (or vice
    versa), the add is replaced by ``where(m_pos, val_pos, val_neg)``
    where ``m_pos`` is whichever of ``m1``, ``m2`` is the positive
    (non-negated) mask.

    Correctness: elementwise, exactly one of the two input wheres
    contributes a non-zero value (because ``m`` and ``~m`` are
    disjoint and exhaustive on a bool mask), so their sum equals the
    active branch — which is precisely what a direct ``where`` of
    the two values selects.  Saves one ``where`` and one ``add``
    kernel plus one intermediate buffer of the output shape.

    Guards:

    1. ``add`` is exactly binary ``aten.add.Tensor`` (``alpha=1``;
       non-unit ``alpha`` would introduce a scale we cannot absorb).
    2. Both operands are *zero-other* ``where.self`` nodes (matched
       by :func:`_match_masked_zero_where`).
    3. Each ``where`` has exactly one user (the ``add``); otherwise
       we may not erase them.
    4. Masks are each other's exact logical negation
       (:func:`_are_logically_negated_masks`).
    """
    changed = False

    for add in list(graph.nodes):
        if add.op != 'call_function' or add.target is not torch.ops.aten.add.Tensor:
            continue
        if len(add.args) < 2:
            continue
        alpha = add.kwargs.get('alpha', 1)
        if alpha != 1:
            continue

        lhs_match = _match_masked_zero_where(add.args[0])
        rhs_match = _match_masked_zero_where(add.args[1])
        if lhs_match is None or rhs_match is None:
            continue
        w_lhs, w_rhs = add.args[0], add.args[1]
        if len(w_lhs.users) != 1 or len(w_rhs.users) != 1:
            continue
        m_lhs, v_lhs = lhs_match
        m_rhs, v_rhs = rhs_match
        if not _are_logically_negated_masks(m_lhs, m_rhs):
            continue

        _, m_lhs_is_neg = _strip_logical_not(m_lhs)
        if m_lhs_is_neg:
            mask_pos, val_pos, val_neg = m_rhs, v_rhs, v_lhs
        else:
            mask_pos, val_pos, val_neg = m_lhs, v_lhs, v_rhs

        pos_fake = val_pos.meta.get('val')
        fake_mode = (getattr(pos_fake, 'fake_mode', None)
                     if pos_fake is not None else None)

        with graph.inserting_before(add):
            new_where = graph.call_function(
                torch.ops.aten.where.self,
                args=(mask_pos, val_pos, val_neg),
            )
        if fake_mode is not None:
            try:
                mp_fake = mask_pos.meta.get('val')
                vp_fake = val_pos.meta.get('val')
                vn_fake = val_neg.meta.get('val')
                if None not in (mp_fake, vp_fake, vn_fake):
                    with fake_mode:
                        new_where.meta['val'] = (
                            torch.ops.aten.where.self(mp_fake, vp_fake, vn_fake)
                        )
            except Exception:
                pass
        if 'val' not in new_where.meta and 'val' in add.meta:
            new_where.meta['val'] = add.meta['val']

        add.replace_all_uses_with(new_where)
        changed = True
        log.info(
            "masked_add_compose_pass: folded "
            "where(m, a, 0) + where(~m, b, 0) → where(m, a, b) "
            "(mask=%s)", mask_pos.name,
        )

    eliminate_dead_code(graph, changed, masked_add_compose_pass.__name__)


_BCM_VIEW_CHAIN_OPS = frozenset({
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten._unsafe_view.default,
    torch.ops.aten.expand.default,
    torch.ops.aten.broadcast_to.default,
    torch.ops.aten.flatten.using_ints,
})


def _walk_back_view_chain_to_cast(node):
    """Walk back from ``node`` through purely view-like ops collecting
    the chain in *outer→inner* order, returning ``(chain, cast_node)``
    when the chain terminates at a cast node, else ``(None, None)``.

    Each intermediate view node is required to have exactly one user
    along the chain so the original f32-side buffers can be DCE'd
    after the rewrite (multi-user view nodes would force us to keep
    the f32 path alive, defeating the purpose).  The terminal cast
    node is also required to be single-user (sole consumer is the
    next link in the view chain, or the caller's ``mul`` directly).
    """
    chain = []
    cur = node
    visited = set()
    while True:
        if not isinstance(cur, torch.fx.Node) or cur.op != 'call_function':
            return None, None
        if id(cur) in visited:
            return None, None
        visited.add(id(cur))
        if is_cast_node(cur):
            return chain, cur
        if cur.target not in _BCM_VIEW_CHAIN_OPS:
            return None, None
        if len(cur.users) != 1:
            return None, None
        chain.append(cur)
        if not cur.args:
            return None, None
        cur = cur.args[0]


def _replay_view_chain(graph, fake_mode, base_node, chain):
    """Re-emit the view chain captured by :func:`_walk_back_view_chain_to_cast`
    on top of ``base_node``, preserving each node's ``args[1:]`` /
    ``kwargs`` verbatim (only the data input is rewired).  Returns the
    outermost rebuilt node, or ``base_node`` if ``chain`` is empty.

    Fake-meta is recomputed per layer when ``fake_mode`` is available
    so downstream passes see the correct shape on the bool side.
    """
    cur = base_node
    for view in reversed(chain):
        new_args = (cur,) + tuple(view.args[1:])
        new_node = graph.call_function(
            view.target, args=new_args, kwargs=dict(view.kwargs),
        )
        if fake_mode is not None:
            try:
                cur_fake = cur.meta.get('val')
                if cur_fake is not None:
                    def _resolve(arg, fm=fake_mode):
                        if isinstance(arg, torch.fx.Node):
                            return arg.meta.get('val', arg)
                        if isinstance(arg, (list, tuple)):
                            return type(arg)(_resolve(x, fm) for x in arg)
                        return arg
                    with fake_mode:
                        new_node.meta['val'] = view.target(
                            *[_resolve(a) for a in new_args],
                            **{k: _resolve(v) for k, v in view.kwargs.items()},
                        )
            except Exception:
                pass
        cur = new_node
    return cur


@register_custom_pass(PassType.POST)
def bool_cast_mul_to_where_pass(graph: torch.fx.Graph) -> None:
    """POST pass — rewrite ``view_chain(cast_to_dtype(bool_mask)) * x``
    into ``where(view_chain(bool_mask), x, 0)``.

    Common across recommendation models whenever a ``bool`` mask is
    multiplicatively applied via the idiom
    ``mask.to(x.dtype) * x`` — frequently with a layout-shaping view
    chain (``unsqueeze`` / ``view`` / ``reshape`` / ``expand`` /
    ``squeeze`` / ``broadcast_to`` / ``flatten``) inserted between
    the cast and the multiply to align the mask for broadcasting.
    On NPU codegen the cast materialises a dtype-sized intermediate
    of the mask (e.g. ``f32[B, L, 1]``) that the ``mul`` then streams
    through memory; rewriting to a single ``where`` collapses both
    kernels and drops the intermediate buffer.

    The bool mask itself is rewired through the same view chain — it
    is dtype-transparent under view-like ops, so the post-rewrite
    ``where`` sees exactly the same broadcast shape that the
    materialised f32 mask had.

    The DLRM-only direct-cast form (``cast(bool) * x`` with no view
    in between) is the empty-chain special case and continues to fire.

    Fires iff:

    1. ``mul`` is exactly ``aten.mul.Tensor``.
    2. Exactly one operand is reachable through a (possibly empty)
       chain of view-like ops to a cast node whose **source** has
       ``torch.bool`` dtype; the other operand is an ordinary graph
       node of the target dtype.
    3. Every node in the view chain (including the cast) has a single
       user along the chain so DCE can erase the materialised mask
       path after the rewrite.
    4. ``mul``'s output dtype agrees with the non-cast operand's
       dtype (no surprise promotion left for the caller to unpick).

    Correctness: for ``bool`` source, ``cast(mask) ∈ {0, 1}``
    elementwise; view-like ops are dtype-transparent and shape-only
    rearrangements, so ``view_chain(cast(mask)) * x ==
    where(view_chain(mask), x, 0)`` — bit-identical for any finite
    ``x`` and integer types alike.

    Zero is materialised via ``aten.full.default([], 0, dtype=x.dtype,
    device=x.device)`` — a scalar tensor which ``where.self``
    broadcasts to the full output shape exactly as the ``0`` branch
    of the original multiply.
    """
    changed = False

    for mul in list(graph.nodes):
        if mul.op != 'call_function' or mul.target is not torch.ops.aten.mul.Tensor:
            continue
        if len(mul.args) != 2:
            continue
        a, b = mul.args

        a_is_node = isinstance(a, torch.fx.Node)
        b_is_node = isinstance(b, torch.fx.Node)

        chain, cast_node, other = None, None, None
        if a_is_node:
            chain_a, cast_a = _walk_back_view_chain_to_cast(a)
            if cast_a is not None and b_is_node:
                chain, cast_node, other = chain_a, cast_a, b
        if cast_node is None and b_is_node:
            chain_b, cast_b = _walk_back_view_chain_to_cast(b)
            if cast_b is not None and a_is_node:
                chain, cast_node, other = chain_b, cast_b, a
        if cast_node is None or other is None:
            continue

        if len(cast_node.users) != 1:
            continue

        cast_src = cast_node.args[0] if cast_node.args else None
        if not (isinstance(cast_src, torch.fx.Node)
                and get_node_dtype(cast_src) == torch.bool):
            continue

        cast_target_dtype = normalize_dtype(get_cast_dtype(cast_node))
        other_dtype = get_node_dtype(other)
        if cast_target_dtype is None or other_dtype is None:
            continue
        if cast_target_dtype != other_dtype:
            continue

        other_fake = other.meta.get('val')
        if other_fake is None:
            continue
        fake_mode = getattr(other_fake, 'fake_mode', None)
        if fake_mode is None:
            continue
        device = getattr(other_fake, 'device', None)

        try:
            with fake_mode:
                zero_fake = torch.ops.aten.full.default(
                    [], 0, dtype=other_dtype, device=device,
                )
        except Exception:
            continue

        with graph.inserting_before(mul):
            new_cond = _replay_view_chain(
                graph, fake_mode, cast_src, chain,
            )
            zero_node = graph.call_function(
                torch.ops.aten.full.default,
                args=([], 0),
                kwargs={'dtype': other_dtype, 'device': device},
            )
            zero_node.meta['val'] = zero_fake
            new_where = graph.call_function(
                torch.ops.aten.where.self,
                args=(new_cond, other, zero_node),
            )

        try:
            with fake_mode:
                nc_fake = new_cond.meta.get('val')
                if nc_fake is not None:
                    new_where.meta['val'] = torch.ops.aten.where.self(
                        nc_fake, other_fake, zero_fake,
                    )
        except Exception:
            pass
        if 'val' not in new_where.meta and 'val' in mul.meta:
            new_where.meta['val'] = mul.meta['val']

        mul.replace_all_uses_with(new_where)
        changed = True
        chain_desc = (
            ' → '.join(v.target.__name__ for v in chain) if chain else 'direct'
        )
        log.info(
            "bool_cast_mul_to_where_pass: folded "
            "cast[%s](bool_mask) * x → where(bool_mask, x, 0) "
            "(mask=%s, view-chain=[%s], shape=%s)",
            cast_target_dtype, cast_src.name, chain_desc,
            get_node_shape(other),
        )

    eliminate_dead_code(graph, changed, bool_cast_mul_to_where_pass.__name__)


def _peel_single_user_relu_sign(node):
    """Match a ``relu(sign(src))`` chain where each intermediate has
    exactly one user (the next op in the chain).  Returns ``src`` or
    ``None`` if the pattern does not hold.  The single-user constraint
    guarantees that rewriting the consumer allows DCE to erase the
    whole ``sign → relu`` chain, so the rewrite is a strict win.
    """
    if not (isinstance(node, torch.fx.Node)
            and node.op == 'call_function'
            and node.target is torch.ops.aten.relu.default
            and len(node.users) == 1
            and node.args):
        return None
    sign = node.args[0]
    if not (isinstance(sign, torch.fx.Node)
            and sign.op == 'call_function'
            and sign.target is torch.ops.aten.sign.default
            and len(sign.users) == 1
            and sign.args):
        return None
    return sign.args[0]


@register_custom_pass(PassType.POST)
def sign_diff_hamming_fuse_pass(graph: torch.fx.Graph) -> None:
    """POST-grad pass — fuse the float-encoded LSH Hamming-distance
    chain ``sum(abs(sub(relu(sign(x)), relu(sign(y)))), dim)`` into the
    bool-domain equivalent
    ``sum(ne(gt(x, 0), gt(y, 0)), dim, dtype=out_dtype)``.

    **Why this is safe.** For any finite ``x`` one has
    ``relu(sign(x)) = 1 if x > 0 else 0``.  Thus ``relu(sign(x)) -
    relu(sign(y)) ∈ {-1, 0, +1}`` and ``|·|`` collapses that to a
    0/1 indicator equal to ``(x > 0) ≠ (y > 0)``.  Summing the
    indicator along ``dim`` is the Hamming distance between the two
    sign-bit codes.  The only value that diverges is ``NaN``
    (``sign(NaN) = NaN`` → ``relu(NaN) = NaN`` but ``(NaN > 0) =
    False``); LSH hash buckets are fed by finite ``mm`` outputs in
    practice, so this is acceptable for recommendation workloads.

    **Why it pays.** On ETA each of 14 pairs materialises four
    ``[B, L, D] f32`` intermediates (``sign, relu, sub, abs``); in
    bool form the corresponding ``gt, gt, ne`` buffers are 4× smaller,
    and the trailing ``aten.sum`` carries an explicit ``dtype`` kwarg
    so the accumulator emits the original float dtype in one fused
    step.  The chain collapses from seven ops to four, with the three
    surviving pointwise tensors elementwise-bool.

    The match enforces *single-user* on every link of the
    ``sign → relu → sub → abs → sum`` spine so the rewrite is strictly
    additive-free; multi-fanout ``relu(sign(·))`` outputs are left
    alone to avoid keeping both the f32 chain and the new bool chain
    live simultaneously.
    """
    changed = False
    for sum_node in list(graph.nodes):
        if (sum_node.op != 'call_function'
                or sum_node.target is not torch.ops.aten.sum.dim_IntList):
            continue
        if len(sum_node.args) < 2:
            continue
        abs_node = sum_node.args[0]
        if not (isinstance(abs_node, torch.fx.Node)
                and abs_node.op == 'call_function'
                and abs_node.target is torch.ops.aten.abs.default
                and len(abs_node.users) == 1
                and abs_node.args):
            continue
        sub_node = abs_node.args[0]
        if not (isinstance(sub_node, torch.fx.Node)
                and sub_node.op == 'call_function'
                and sub_node.target is torch.ops.aten.sub.Tensor
                and len(sub_node.users) == 1
                and len(sub_node.args) == 2
                and sub_node.kwargs.get('alpha', 1) == 1):
            continue

        a, b = sub_node.args
        x_src = _peel_single_user_relu_sign(a)
        y_src = _peel_single_user_relu_sign(b)
        if x_src is None or y_src is None:
            continue

        out_dtype = get_node_dtype(sum_node)
        if out_dtype is None:
            continue

        dim_arg = sum_node.args[1]
        keepdim_arg = (
            sum_node.args[2] if len(sum_node.args) > 2
            else sum_node.kwargs.get('keepdim', False)
        )

        # Resolve fake_mode for meta refresh from any incoming tensor.
        src_fake = x_src.meta.get('val') if isinstance(x_src, torch.fx.Node) else None
        fake_mode = getattr(src_fake, 'fake_mode', None) if src_fake is not None else None

        with graph.inserting_before(sum_node):
            gt_x = graph.call_function(
                torch.ops.aten.gt.Scalar, args=(x_src, 0)
            )
            gt_y = graph.call_function(
                torch.ops.aten.gt.Scalar, args=(y_src, 0)
            )
            ne_node = graph.call_function(
                torch.ops.aten.ne.Tensor, args=(gt_x, gt_y)
            )
            new_sum = graph.call_function(
                torch.ops.aten.sum.dim_IntList,
                args=(ne_node, dim_arg, keepdim_arg),
                kwargs={'dtype': out_dtype},
            )

        if fake_mode is not None:
            for n in (gt_x, gt_y, ne_node, new_sum):
                _refresh_fake_meta(n, fake_mode)
        if 'val' not in new_sum.meta and 'val' in sum_node.meta:
            new_sum.meta['val'] = sum_node.meta['val']

        sum_node.replace_all_uses_with(new_sum)
        changed = True
        log.info(
            "sign_diff_hamming_fuse_pass: folded "
            "sum(abs(sub(relu(sign(%s)), relu(sign(%s))))) → "
            "sum(ne(gt(·,0), gt(·,0)), dtype=%s) "
            "(dim=%s, keepdim=%s)",
            x_src.name if isinstance(x_src, torch.fx.Node) else x_src,
            y_src.name if isinstance(y_src, torch.fx.Node) else y_src,
            out_dtype, dim_arg, keepdim_arg,
        )

    eliminate_dead_code(graph, changed, sign_diff_hamming_fuse_pass.__name__)


def _has_default_embedding_args(node):
    """True iff ``aten.embedding.default`` uses only default optional
    args (``padding_idx=-1``, ``scale_grad_by_freq=False``,
    ``sparse=False``).  Non-default values would require per-table
    handling that the batched op cannot preserve.
    """
    if len(node.args) > 2 and node.args[2] != -1:
        return False
    if len(node.args) > 3 and node.args[3]:
        return False
    if len(node.args) > 4 and node.args[4]:
        return False
    for k, v in node.kwargs.items():
        if k == 'padding_idx' and v != -1:
            return False
        if k in ('scale_grad_by_freq', 'sparse') and v:
            return False
    return True


def _symbolic_shape_key(shape):
    """Hashable grouping key for a shape that may contain SymInt."""
    return tuple(
        str(d) if isinstance(d, torch.SymInt) else int(d) for d in shape
    )


def _weight_node_key(w):
    """Stable identity key for a weight FX node.

    ``get_attr`` / ``placeholder`` share ``(op, target)`` — the
    ``target`` string uniquely identifies the underlying parameter
    even across duplicate node objects.  Other node kinds fall back to
    Python object identity.
    """
    if w.op in ('get_attr', 'placeholder'):
        return (w.op, w.target)
    return id(w)


_REDUCE_OPS_DIM_LIST = {
    torch.ops.aten.sum.dim_IntList: 'sum',
    torch.ops.aten.mean.dim: 'mean',
    torch.ops.aten.amax.default: 'amax',
    torch.ops.aten.amin.default: 'amin',
}

_REDUCE_OPS_DIM_INT = {
    torch.ops.aten.prod.dim_int: 'prod',
}


def _reduce_call_args(target, input_node, reduce_dim):
    if target in _REDUCE_OPS_DIM_INT:
        return (input_node, reduce_dim)
    return (input_node, [reduce_dim])


def _detect_reduce_pattern(nodes, cat_dim):
    """Condition 3: every embedding is consumed by exactly one reduce
    op that reduces the ``cat_dim`` axis (``keepdim=False``).  Returns
    ``(aten_target, reduce_nodes)`` on success, ``None`` otherwise.
    """
    reduce_target = None
    reduce_nodes = []
    for node in nodes:
        users = [u for u in node.users if u.op != 'output']
        if len(users) != 1:
            return None
        user = users[0]
        if user.op != 'call_function':
            return None

        target = user.target
        if target in _REDUCE_OPS_DIM_LIST:
            dims = user.args[1] if len(user.args) > 1 else None
            if dims != [cat_dim]:
                return None
            keepdim = (user.args[2] if len(user.args) > 2
                       else user.kwargs.get('keepdim', False))
        elif target in _REDUCE_OPS_DIM_INT:
            dim_arg = user.args[1] if len(user.args) > 1 else None
            if dim_arg != cat_dim:
                return None
            keepdim = (user.args[2] if len(user.args) > 2
                       else user.kwargs.get('keepdim', False))
        else:
            return None

        if keepdim:
            return None
        if reduce_target is None:
            reduce_target = target
        elif reduce_target is not target:
            return None
        reduce_nodes.append(user)
    return reduce_target, reduce_nodes


def _detect_indices_parent(nodes):
    """Condition 1: all embedding indices are contiguous slices of
    the same parent tensor along the same dimension, covering the
    full range.

    Returns ``(parent_node, slice_dim)`` on success,
    ``(None, None)`` otherwise.
    """
    if not nodes:
        return None, None

    parent = None
    slice_dim = None
    slices_info = []

    for node in nodes:
        idx = node.args[1]
        if not (isinstance(idx, torch.fx.Node)
                and idx.op == 'call_function'
                and idx.target == torch.ops.aten.slice.Tensor):
            return None, None

        src = idx.args[0]
        dim = idx.args[1] if len(idx.args) > 1 else 0
        start = idx.args[2] if len(idx.args) > 2 else 0
        end = idx.args[3] if len(idx.args) > 3 else None

        if isinstance(dim, torch.fx.Node):
            return None, None
        dim = int(dim)

        if parent is None:
            parent = src
            slice_dim = dim
        elif src is not parent or dim != slice_dim:
            return None, None

        if isinstance(start, torch.fx.Node) or isinstance(end, torch.fx.Node):
            return None, None
        slices_info.append((int(start) if start is not None else 0, end))

    parent_shape = get_node_shape(parent)
    if parent_shape is None or slice_dim >= len(parent_shape):
        return None, None
    dim_size = parent_shape[slice_dim]
    if isinstance(dim_size, torch.SymInt):
        return None, None
    dim_size = int(dim_size)

    resolved = [(s, int(e) if e is not None else dim_size)
                for s, e in slices_info]
    resolved_sorted = sorted(resolved, key=lambda x: x[0])
    expected = 0
    for s, e in resolved_sorted:
        if s != expected:
            return None, None
        expected = e
    if expected != dim_size:
        return None, None

    return parent, slice_dim


def _fuse_embedding_subgroup(graph, nodes, node_order, D):
    """Fuse N (>=2) ``aten.embedding`` nodes sharing the same weight
    into a single embedding via the reshape-first + cat-collapse path.
    See :func:`batch_embedding_fusion_pass` for the four profitability
    conditions enforced here.

    Returns ``True`` if the fusion was performed.
    """
    if len(nodes) < 2:
        return False

    weight_node = nodes[0].args[0]
    w_fake = weight_node.meta.get('val')
    if w_fake is None:
        return False
    V = int(get_node_shape(weight_node)[0])

    fake_mode = getattr(w_fake, 'fake_mode', None)
    if fake_mode is None:
        return False

    parent_node, slice_dim = _detect_indices_parent(nodes)
    if parent_node is None:
        return False
    parent_fake = parent_node.meta.get('val')
    if parent_fake is None:
        return False

    reduce_info = _detect_reduce_pattern(nodes, slice_dim)
    if reduce_info is None:
        return False
    reduce_target, reduce_nodes = reduce_info

    return _apply_pattern_c_reshape_first(
        graph, nodes, reduce_nodes, weight_node, parent_node,
        reduce_target, slice_dim, fake_mode, w_fake, parent_fake, V, D,
    )


def _try_collapse_select_chain_into_cat_reshape(
    graph, source_node, source_fake, ordered_chain_nodes,
    source_axis, fake_mode,
):
    """Collapse ``N`` graph nodes that all feed exclusively into one
    common ``cat(..., dim=-1)`` at **contiguous, ordered** positions
    into a single ``reshape(source_node, [..., N*D])`` inlined into
    that cat's input list.

    Caller contract — ``ordered_chain_nodes[i]`` is semantically
    equivalent to ``select(source_node, source_axis, i)`` (so that
    replacing them with ``reshape(source_node, [..., N*D])`` preserves
    the cat's elementwise value).  In the in-
    ``_apply_pattern_c_reshape_first`` fast path, the chain nodes are
    the original **reduce** nodes that *would have been* replaced by
    freshly-inserted selects pointing at ``source_node`` — collapsing
    them skips the select-materializing step entirely.

    Semantics::

        # Precondition: source_node.shape == [..., N, D] (N at ndim-2)
        cat([select(source_node, source_axis, i) for i in 0..N-1], dim=-1)
          ≡ reshape(source_node, [..., N*D])

    Both materialize the row-major traversal of the last two dims;
    hence the single ``reshape`` is byte-identical to the original
    chain of ``N`` selects followed by the ``cat`` concatenation, but
    emits **zero** ``select`` nodes and **collapses** the ``N + m``-ary
    cat into ``1 + m``-ary (``m`` being the unrelated cat inputs, if
    any).  Downstream kernels observe a linearly-indexed contiguous
    buffer instead of ``N`` strided views.

    Returns ``True`` on success and leaves the graph in a state where
    every ``ordered_chain_nodes[i]`` has its ``users`` count decreased
    by one (the cat's reference is gone); the caller is expected to
    erase the now-dead nodes (``len(n.users) == 0``).  Returns
    ``False`` (without mutating the graph) whenever any precondition
    fails, so the caller falls back to its own path with zero
    regression.
    """
    src_shape = get_node_shape(source_node)
    if src_shape is None:
        return False
    ndim = len(src_shape)
    if source_axis != ndim - 2:
        return False

    cat_node = None
    for cn in ordered_chain_nodes:
        if len(cn.users) != 1:
            return False
        user = next(iter(cn.users.keys()))
        if user.op != 'call_function' or user.target != torch.ops.aten.cat.default:
            return False
        if cat_node is None:
            cat_node = user
        elif user is not cat_node:
            return False
    if cat_node is None:
        return False

    cat_args_in = cat_node.args
    cat_inputs = list(cat_args_in[0])
    cat_dim = cat_args_in[1] if len(cat_args_in) > 1 else 0
    chain_out_ndim = ndim - 1
    if cat_dim not in (-1, chain_out_ndim - 1):
        return False

    for cn in ordered_chain_nodes:
        if sum(1 for x in cat_inputs if x is cn) != 1:
            return False

    N = len(ordered_chain_nodes)
    try:
        start = cat_inputs.index(ordered_chain_nodes[0])
    except ValueError:
        return False
    if start + N > len(cat_inputs):
        return False
    for i in range(N):
        if cat_inputs[start + i] is not ordered_chain_nodes[i]:
            return False

    D = src_shape[-1]
    new_shape = list(src_shape[:-2]) + [src_shape[-2] * D]
    try:
        with fake_mode:
            flat_fake = torch.ops.aten.reshape.default(
                source_fake, list(new_shape),
            )
    except Exception:
        return False

    with graph.inserting_after(source_node):
        flat = graph.call_function(
            torch.ops.aten.reshape.default,
            args=(source_node, list(new_shape)),
        )
        flat.meta['val'] = flat_fake

    new_cat_inputs = cat_inputs[:start] + [flat] + cat_inputs[start + N:]
    cat_node.args = (new_cat_inputs,) + tuple(cat_args_in[1:])
    return True


def _apply_pattern_c_reshape_first(
    graph, nodes, reduce_nodes, weight_node, parent_node,
    reduce_target, slice_dim, fake_mode, w_fake, parent_fake, V, D,
):
    """Pattern C (reshape-first) — applicable when every index slice
    has the **same** length ``L`` (i.e. ``parent`` packs ``N``
    equal-sized feature lookups along ``slice_dim``).

    Rewrites the per-feature chain::

        parent [..., N*L, ...]
          ├─ slice_i [..., L, ...]           (N zero-copy views)
          │    └─ emb(W)                     (N kernels)
          │         └─ reduce(dim=slice_dim) (N kernels on stride-
          │                                   tricky slice views →
          │                                   ModularIndexing)

    into a single contiguous chain::

        parent [..., N*L, ...]
          └─ reshape [..., N, L, ...]        (int64 metadata, ~free)
               └─ emb(W)                     (1 kernel)
                   └─ reduce(dim=slice_dim+1)   (1 kernel on
                                                 contiguous L axis)
                       └─ select_i(dim=slice_dim, i=0..N-1)

    With **cat-collapse fast path** (see
    :func:`_try_collapse_select_chain_into_cat_reshape`): if all
    ``N`` reduce outputs feed a single downstream ``cat(..., dim=-1)``
    at contiguous positions, the ``N`` selects collapse into one
    ``reshape(new_reduce, [..., N*D])`` inlined into the cat input
    list.  Typical DLRM trigger:
    ``emb → sum → 50× select → cat([relu, s0, ..., s49], -1)`` becomes
    ``emb → sum → reshape → cat([relu, flat], -1)`` — dropping 50
    select ops and a 51-ary cat to a 2-ary cat.

    Equivalence rests on two facts already guaranteed by
    :func:`_detect_indices_parent`:

    * slices are contiguous and cover the full ``slice_dim`` range —
      so ``parent.reshape(...)`` is row-major and
      ``reshape(parent)[i, l] == parent[i*L + l]``.
    * each embedding's reduce target / dim / keepdim are consistent
      — verified up-stream by :func:`_detect_reduce_pattern`.

    Returns ``False`` (without mutating the graph) when slice lengths
    are unequal so the caller may abort the fusion attempt.
    """
    N = len(nodes)

    parent_shape = get_node_shape(parent_node)
    if parent_shape is None:
        return False
    if slice_dim >= len(parent_shape):
        return False
    dim_size_raw = parent_shape[slice_dim]
    if isinstance(dim_size_raw, torch.SymInt):
        return False
    dim_size = int(dim_size_raw)

    lengths = set()
    starts = []
    for node in nodes:
        idx = node.args[1]
        start = idx.args[2] if len(idx.args) > 2 else 0
        end = idx.args[3] if len(idx.args) > 3 else None
        if isinstance(start, torch.fx.Node) or isinstance(end, torch.fx.Node):
            return False
        start_i = int(start) if start is not None else 0
        end_i = int(end) if end is not None else dim_size
        lengths.add(end_i - start_i)
        starts.append((node, start_i))
    if len(lengths) != 1:
        return False
    L = lengths.pop()
    if L <= 0 or N * L != dim_size:
        return False

    new_idx_shape = list(parent_shape)
    new_idx_shape[slice_dim] = N
    new_idx_shape.insert(slice_dim + 1, L)
    new_reduce_dim = slice_dim + 1

    order = sorted(range(N), key=lambda i: starts[i][1])
    ordered_emb_nodes = [nodes[i] for i in order]
    ordered_reduce_nodes = [reduce_nodes[i] for i in order]

    try:
        with fake_mode:
            new_idx_fake = torch.ops.aten.reshape.default(
                parent_fake, list(new_idx_shape),
            )
            new_emb_fake = torch.ops.aten.embedding.default(
                w_fake, new_idx_fake,
            )
            new_reduce_fake = reduce_target(
                *_reduce_call_args(reduce_target, new_emb_fake, new_reduce_dim),
            )
    except Exception:
        return False

    with graph.inserting_before(ordered_emb_nodes[0]):
        reshaped_parent = graph.call_function(
            torch.ops.aten.reshape.default,
            args=(parent_node, list(new_idx_shape)),
        )
        reshaped_parent.meta['val'] = new_idx_fake

        new_emb = graph.call_function(
            torch.ops.aten.embedding.default,
            args=(weight_node, reshaped_parent),
        )
        new_emb.meta['val'] = new_emb_fake

        new_reduce = graph.call_function(
            reduce_target,
            args=_reduce_call_args(reduce_target, new_emb, new_reduce_dim),
        )
        new_reduce.meta['val'] = new_reduce_fake

    collapsed = _try_collapse_select_chain_into_cat_reshape(
        graph, new_reduce, new_reduce_fake, ordered_reduce_nodes,
        slice_dim, fake_mode,
    )

    if not collapsed:
        for i, rn in enumerate(ordered_reduce_nodes):
            try:
                with fake_mode:
                    sel_fake = torch.ops.aten.select.int(
                        new_reduce_fake, slice_dim, i,
                    )
            except Exception:
                return False

            with graph.inserting_before(rn):
                sel = graph.call_function(
                    torch.ops.aten.select.int,
                    args=(new_reduce, slice_dim, i),
                )
                sel.meta['val'] = sel_fake

            rn.replace_all_uses_with(sel)

    for rn in reversed(ordered_reduce_nodes):
        if len(rn.users) == 0:
            graph.erase_node(rn)
    for en in reversed(ordered_emb_nodes):
        if len(en.users) == 0:
            graph.erase_node(en)

    if collapsed:
        log.info(
            "batch_embedding_fusion_pass: Pattern C "
            "(reshape-first + cat-collapse) — replaced %d "
            "(slice+emb+reduce) + %d downstream selects with "
            "1 reshape + 1 emb + 1 reduce + 1 reshape "
            "(N=%d, L=%d, V=%d, D=%d)",
            N, N, N, L, V, D,
        )
    else:
        log.info(
            "batch_embedding_fusion_pass: Pattern C (reshape-first) "
            "— replaced %d (slice+emb+reduce) with "
            "1 reshape + 1 emb + 1 reduce + %d select "
            "(N=%d, L=%d, V=%d, D=%d)",
            N, N, N, L, V, D,
        )
    return True


@register_custom_pass(PassType.POST)
def batch_embedding_fusion_pass(graph: torch.fx.Graph) -> None:
    """POST pass: fuse N (>=2) ``aten.embedding`` lookups that share
    the same weight into a single embedding, when doing so introduces
    **no new operators**.

    **Pre-condition**: ``inductor_indirect_memory_mode`` must be falsy
    (embedding is aclNN-lowered).  With Triton-lowered embedding the
    Inductor scheduler inlines indirect weight-table lookups through
    slice views, producing catastrophically slow fused kernels.

    Four profitability conditions must **all** be satisfied:

    1. **Indices from parent** — every index is a contiguous
       ``aten.slice.Tensor`` of the same parent tensor, with the
       slices covering the full range.  No new ``cat`` is needed.
    2. **Same weight** — all embeddings use the identical weight.
       No weight ``cat`` is needed.
    3. **No slice-then-reduce mismatch** — every embedding is consumed
       by the *same* reduce op (``sum`` / ``mean`` / …) along the
       slice dim, with ``keepdim=False``.
    4. **Equal slice lengths** — enforced inside the reshape-first
       rewrite; required so ``parent`` reshapes row-major into
       ``[..., N, L, ...]``.

    The single rewrite path is **reshape-first + cat-collapse**::

        parent  ──► reshape ──► emb ──► reduce(contig L axis)
                                          │
                                          ├─► (default)  N × select_i
                                          │
                                          └─► (fast path) reshape [..., N*D]
                                                inlined into the
                                                downstream cat(dim=-1)

    The reduce now operates on the contiguous ``L`` axis, eliminating
    the stride-induced ``ModularIndexing`` that the slice-view path
    produced.  When all N reduce outputs feed one downstream
    ``cat(..., dim=-1)`` at contiguous positions (the DLRM pattern),
    the cat-collapse fast path skips materialising ``N`` selects
    entirely.

    **Grouping rule**: embeddings are keyed by
    ``(weight_identity, D, idx_shape)``.
    """
    changed = False

    emb_nodes = [
        n for n in graph.nodes
        if n.op == 'call_function'
        and n.target == torch.ops.aten.embedding.default
    ]
    if len(emb_nodes) < 2:
        return

    groups = {}
    for node in emb_nodes:
        if not _has_default_embedding_args(node):
            continue

        weight = node.args[0]
        indices = node.args[1]

        w_shape = get_node_shape(weight)
        idx_shape = get_node_shape(indices)
        if w_shape is None or idx_shape is None or len(w_shape) != 2:
            continue
        if len(idx_shape) < 1:
            continue
        if any(isinstance(d, torch.SymInt) for d in w_shape):
            continue

        D = int(w_shape[1])
        key = (_weight_node_key(weight), D, _symbolic_shape_key(idx_shape))
        groups.setdefault(key, []).append(node)

    node_order = {n: i for i, n in enumerate(graph.nodes)}

    for key, all_nodes in groups.items():
        if len(all_nodes) < 2:
            continue
        all_nodes.sort(key=lambda n: node_order.get(n, 0))

        if _fuse_embedding_subgroup(graph, all_nodes, node_order, key[1]):
            changed = True

    eliminate_dead_code(graph, changed, batch_embedding_fusion_pass.__name__)


def eliminate_dead_code(graph, changed, fn_name, POST=True):
    if changed:
        if POST:
            graph.lint()
            graph.eliminate_dead_code()
        log.info(f"[inductor_fx] {fn_name} works")