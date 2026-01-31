import traceback
import typing
from collections.abc import Sequence
from typing import List, Tuple, Dict, Any, Optional, cast, Callable, Union
from unittest.mock import patch
import os
import itertools
import sympy
import torch
from sympy import Expr
from torch._inductor import config
from torch._inductor import ir
from torch._inductor.ir import (ReductionHint, IRNode, ModularIndexing, FloorDiv)
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.utils import sympy_subs, sympy_index_symbol, has_free_symbols
from torch._inductor.virtualized import V, ops
from torch._inductor.loop_body import MemoryUsageType
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import Identity
from torch.utils._sympy.value_ranges import IntInfinity, ValueRanges
from torch_npu._inductor import ir as npu_ir
from torch_npu._inductor.codegen.triton import NPUIndexTritonKernel
from torch_npu._inductor.codegen.triton_utils import get_byte_per_numel
from .triton_utils import get_indirect_var, get_indirect_mem_var, NPUKernelType
from ..config import log, inductor_indirect_memory_mode
from .. import config as npu_config
from ..lowering import (
    fetch_graphs,
    merge_traced_graphs,
    node_id,
    clone,
    create_fake_input,
    subtract_graph
)

# NPU doesn't need to support ReductionHint.OUTER, and persistent reduction
def num_splits(
        device,
        dst_dtype,
        src_dtype,
        inner_fn,
        ranges,
        reduction_ranges,
        reduction_type,
        reduction_numel,
        input_node: Optional[IRNode] = None,
):
    return ReductionHint.DEFAULT, 1


def detect_flattened_dims(kernel, index):
    new_vars = {}
    if not isinstance(index, (sympy.core.add.Add, ModularIndexing, FloorDiv)):
        return new_vars

    def detect_flattened_axis(expr):
        def init_new_vars(var, length):
            if var not in new_vars:
                new_vars[var] = {length: [None, None]}
            if length not in new_vars[var]:
                new_vars[var][length] = [None, None]

        if isinstance(expr, ModularIndexing):
            var, divisor, length = expr.args
            init_new_vars(var, length)
            new_vars[var][length][1] = (expr, divisor, length)
        elif isinstance(expr, FloorDiv):
            var, divisor = expr.args
            init_new_vars(var, divisor)
            # over than 1 node_schedule, var may be deleted in kernel.range_tree_nodes
            # it shoule be find in range_tree_nodes_removed dict
            if (var in kernel.range_tree_nodes):
                numel = kernel.range_tree_nodes[var].length
            else:
                numel = kernel.range_tree_nodes_removed[var].length

            length = expr.eval(numel, divisor)
            new_vars[var][divisor][0] = (expr, divisor, length)

        else:
            for x in expr.args:
                detect_flattened_axis(x)

    # add
    if isinstance(index, sympy.core.add.Add):
        for x in index.args:
            detect_flattened_axis(x)
    elif isinstance(index, (ModularIndexing, FloorDiv)):
        detect_flattened_axis(index)
    else:
        pass

    # make sure FloorDiv, MouldarIndexing must be in-pair
    for var, divisors in new_vars.items():
        if var in kernel.range_tree_nodes:
            parent_axis = kernel.range_tree_nodes[var]
        else:
            parent_axis = kernel.range_tree_nodes_removed[var]
        for divisor, pair in divisors.items():
            if not pair[0] and not pair[1]:
                pass
            # FloorDiv not inplace
            elif not pair[0]:
                _, _, length = pair[1]
                expr = FloorDiv(var, length)
                new_vars[var][divisor][0] = (expr, length, parent_axis.length // length)
            # ModularIndexing not inplace
            elif not pair[1]:
                expr = ModularIndexing(var, 1, divisor)
                new_vars[var][divisor][1] = (expr, 1, divisor)
            else:
                pass

    return new_vars


def rebuild_flattened_dims(indexing):
    def rebuild_flattened_dim(key, index, old_node, flatten_dim):
        for _, pair in flatten_dim.items():
            new_var_expr = sympy.Integer(0)
            origin_axis_length = 0
            pair_is_valid = True
            # don't create duplicated axis, e.g. y1:1024, y1 % 1024 is duplicated
            expr, divisor, length = pair[1]
            if not old_node.parent.duplicated_check(divisor, length):
                if expr not in V.kernel.expr_substituted:
                    V.kernel.expr_substituted[expr] = old_node.symbol()
                break

            for axis in pair:
                expr, divisor, length = axis
                # 3. try to rebuild the axis in kernel
                new_node = old_node.parent.lookup(divisor, length)

                # 4. substitute div/mod expression in indexing
                index = index.subs(expr, new_node.symbol())
                indexing[key] = index
                if isinstance(expr, FloorDiv):
                    new_var_expr = new_var_expr + new_node.symbol() * divisor
                    origin_axis_length = divisor * length
                elif isinstance(expr, ModularIndexing):
                    new_var_expr = new_var_expr + new_node.symbol()
                V.kernel.expr_substituted[expr] = new_node.symbol()

            if var not in V.kernel.range_tree_nodes_substituted:
                V.kernel.range_tree_nodes_substituted[var] = []
            V.kernel.range_tree_nodes_substituted[var].append((origin_axis_length, new_var_expr))

    def find_index_in_substitute(index, kernel):
        return any([index.find(key) for key in kernel.expr_substituted.keys()])

    kernel = V.kernel
    for key, index in indexing.items():
        # 1. try to find out flattened axis from indexing
        flatten_dims = detect_flattened_dims(kernel, index)
        # 2. try to rebuild these flattened dims
        for var, flatten_dim in flatten_dims.items():
            if (var in kernel.range_tree_nodes):
                old_node = kernel.range_tree_nodes[var]
            else:
                old_node = kernel.range_tree_nodes_removed[var]

            rebuild_flattened_dim(key, index, old_node, flatten_dim)

        if find_index_in_substitute(index, kernel):
            new_index = sympy_subs(index, kernel.expr_substituted)
            indexing[key] = new_index


def substituted_dims_in_indexing(self, indexing, kernel, range_tree_nodes_substituted):
    substituted = False
    for var, candidates in range_tree_nodes_substituted.items():
        if not (len(candidates) > 0):
            raise RuntimeError("assert len(candidates) > 0, candidates")
        exprs = sorted(candidates, reverse=True, key=lambda x: x[0])
        # the best candidate is with the longest numel
        numel = exprs[0][0]
        expr = exprs[0][1]
        node = kernel.range_tree_nodes[var]
        if node.length != numel:
            log.debug("sub nodes (expr%s, numel:%d) can not substitute parent node(%s:%d)",
                      expr, numel, node.symbol(), node.length)
            continue
        for key, index in indexing.items():
            if var in index.free_symbols:
                index = index.subs(var, expr)
                indexing[key] = index
                substituted = True

    return substituted


def generate_body_indexing(body, indices):
    index = list(itertools.chain.from_iterable(indices))
    if not (len(index) == len(body.var_ranges)):
        raise RuntimeError("assert len(index) == len(body.var_ranges), (index, body.var_ranges)")
    if not (all(v not in body.var_ranges for v in index)):
        raise RuntimeError("assert all(v not in body.var_ranges for v in index)")

    replacements = dict(zip(body.var_ranges.keys(), index))
    indexing_map = dict(zip(index, body.var_ranges.keys()))
    setattr(body, 'indexing_map', indexing_map)
    body.indexing = {
        name: sympy_subs(expr, replacements)
        for name, expr in body.indexing_exprs.items()
    }
    setattr(body, 'indirect_replacements', {})
    body.generate_indirect_replacements()


def remove_zero_terms_impl(expr, var_ranges):
    shape_env = V.graph.sizevars.shape_env
    var_to_range = dict(shape_env.var_to_range)
    var_to_range.update(
        {
            k: ValueRanges(
                0, max(0, v - 1) if not has_free_symbols([v]) else IntInfinity()
            )
            for k, v in var_ranges.items()
        }
    )
    for var in expr.free_symbols:
        if var not in var_to_range:
            var_to_range[var] = ValueRanges(0, IntInfinity())

    var_to_range_tuple = cast(
        tuple[tuple[sympy.Symbol, ValueRanges[sympy.Expr]]],
        tuple(var_to_range.items()),
    )

    axioms = []
    for var, upper_bound in var_ranges.items():
        axioms.append(0 <= var)
        axioms.append(var < upper_bound)
    axioms = tuple(axioms) + shape_env.get_axioms()

    def statically_known(expr):
        evaluated = shape_env._maybe_evaluate_static(
            expr,
            axioms=axioms,
            var_to_range=var_to_range_tuple,
        )
        return bool(evaluated)

    def _remove_zero_terms(base, divisor):
        if statically_known(base < divisor):
            return sympy.Integer(0)
        return FloorDiv(base, divisor)
    
    replacements = {}
    for sub_expr in expr.atoms(FloorDiv):
        base, divisor = sub_expr.args
        if statically_known(base < divisor):
            replacements[sub_expr] = sympy.Integer(0)
    
    if replacements:
        expr = expr.xreplace(replacements)
    
    return expr


# Eliminate terms such as 2560(((320p1 + p2)//2560)) when (320*p1 + p2)//2560 is constantly zero
def remove_zero_terms(indexing, var_ranges):
    for key, expr in indexing.items():
        if expr.has(FloorDiv):
            new_expr = remove_zero_terms_impl(expr, var_ranges)
            indexing[key] = new_expr


def transform_dims_in_indexing(self, indices):
    if self.indexing is None:
        remove_zero_terms(self.indexing_exprs, self.var_ranges)
        generate_body_indexing(self, indices)

    if V.kernel is not None and isinstance(V.kernel, NPUIndexTritonKernel):
        rebuild_flattened_dims(self.indexing)


# subsititude indirct var with real axis var 
def substitube_indirect_index(self, index):
    indirect_var = None 
    
    for symbol in index.free_symbols:
        indirect_var = get_indirect_var(str(symbol))
        if indirect_var:
            break

    if indirect_var:
        indirect_symbol = sympy_index_symbol(indirect_var)
        if not self.indirect_replacements.get(indirect_symbol, None):
            return None
        tmp_index = sympy_subs(index, self.indirect_replacements)
        return self.substitube_indirect_index(tmp_index)
    return index


def get_load_index_from_subblock(loop_body, subblock):
    node_map = {}
    for node in subblock.graph.nodes:
        node_map[node.name] = node
        load_index = get_indirect_index(loop_body, node, node_map)
        if load_index:
            return load_index
    
    return None


def analyze_all_index(all_indexs):
    if not all_indexs:
        return None

    if not all(all_indexs[0] == index for index in all_indexs):
        return None
    return all_indexs[0]


def get_indirect_index(loop_body, find_node, node_map):
    all_indexs = []
    for node in find_node.args:
        if not isinstance(node, torch.fx.node.Node):
            continue
        node = node_map[node.name]
        if 'get_index' in node.name:
            return node.args[0]
        if 'masked_subblock' in node.name:
            if node.name not in loop_body.subblocks:
                raise RuntimeError(f"can't find {node.name} in loopbody")
            load_index = get_load_index_from_subblock(loop_body, loop_body.subblocks[node.name])
        else:
            load_index = get_indirect_index(loop_body, node, node_map)
        if load_index:
            all_indexs.append(load_index)

    return analyze_all_index(all_indexs)


def generate_indirect_replacements(self):
    '''
    ir:
        get_index=self.get_index('index0')
        load=ops.load('arg2_1', get_index)
        set_indirect0=ops.set_indirect(load)
    find { indirect0 : index0 }
    '''
    node_map = {}
    indirect_node_map = {}
    for node in self.root_block.graph.nodes:
        node_map[node.name] = node
        index_select_var = get_indirect_mem_var(node.name)
        if index_select_var:
            indirect_var = node.args[4]
            if indirect_var in indirect_node_map:
                indirect_node = indirect_node_map[indirect_var]
                indirect_node.meta['indirect_template'] = True
            indirect_var_symbol = sympy_index_symbol(indirect_var)
            origin_index = self.indirect_replacements.get(indirect_var_symbol, "")
            if 'indirect' in str(origin_index):
                node.meta['multi_indirect_index'] = True
            continue
        indirect_var = get_indirect_var(node.name)
        if indirect_var is None:
            continue
        indirect_var_symbol = sympy_index_symbol(indirect_var)
        if inductor_indirect_memory_mode:
            V.kernel.npu_kernel_type = NPUKernelType(inductor_indirect_memory_mode)
        indirect_node_map[indirect_var] = node

        load_index = get_indirect_index(self, node, node_map)
        if load_index is None:
            continue

        origin_index = self.indexing[load_index]
        self.indirect_replacements[indirect_var_symbol] = origin_index


# select tiling axis, recover missing dimensions,
def loopbody__call__(self, *indices):
    if self.indexing is None:
        generate_body_indexing(self, indices)
    result = self.root_block()
    self.indexing = None
    return result


def loop_body_block_index_select(self, name: str, index: sympy.Expr, indirect_var, set_indirect, bound, index_select_type):
    index = self._simplify(index)
    index = self._add_index(index, MemoryUsageType.LOAD, buffer_name=name)
    return self._inner.index_select(name, index, indirect_var, str(set_indirect), bound, index_select_type)


def simplify_indexing_index_select(self, name: str, index: sympy.Expr, indirect_var, set_indirect, bound, index_select_type):
    return self._inner.index_select(name, self._simplify(index), indirect_var, str(set_indirect), bound, index_select_type)


def loop_body_block_gather_template(self, name: str, index: sympy.Expr, indirect_var, set_indirect, index_boundary):
    index = self._simplify(index)
    index = self._add_index(index, MemoryUsageType.LOAD, buffer_name=name)
    return self._inner.gather_template(name, index, indirect_var, str(set_indirect), index_boundary)


def simplify_indexing_gather_template(self, name: str, index: sympy.Expr, indirect_var, set_indirect, index_boundary):
    return self._inner.gather_template(name, self._simplify(index), indirect_var, str(set_indirect), index_boundary)


def loop_body_block_indexput_template(self, name, index, value, indirect_var, boundary):
    index = self._simplify(index)
    index = self._add_index(
        index, MemoryUsageType.STORE, buffer_name=name
    )
    return self._inner.indexput_template(name, index, value, str(indirect_var), boundary)


def simplify_indexing_indexput_template(self, name, index, value, indirect_var, boundary):
    return self._inner.indexput_template(name, self._simplify(index), value, str(indirect_var), boundary)


def loop_body_block_scatter_template(self, name, index, value, indirect_var, boundary):
    index = self._simplify(index)
    index = self._add_index(
        index, MemoryUsageType.STORE, buffer_name=name
    )
    return self._inner.scatter_template(name, index, value, str(indirect_var), boundary)


def simplify_indexing_scatter_template(self, name, index, value, indirect_var, boundary):
    return self._inner.scatter_template(name, self._simplify(index), value, str(indirect_var), boundary)


def loop_body_block_cat_store(self, dst, src, size, store_offset_index, output_buffer_index):
    store_offset_index = self._simplify(store_offset_index)
    store_offset_index = self._add_index(store_offset_index, MemoryUsageType.STORE, buffer_name=dst)
    output_buffer_index = self._simplify(output_buffer_index)
    output_buffer_index = self._add_index(output_buffer_index, MemoryUsageType.STORE, buffer_name=dst)
    return self._inner.cat_store(dst, src, size, store_offset_index, output_buffer_index)


def simplify_indexing_cat_store(self, dst, src, size, store_offset_index, output_buffer_index):
    return self._inner.cat_store(dst, src, size, self._simplify(store_offset_index), self._simplify(output_buffer_index))


if npu_config.dump_fx_graph:
    def _patch_loops_get_name(self):
        return self.node_name


    def _patch_loops_get_traced_graph(self):
        return self.traced_graph


    @classmethod
    def _patch_loops_create(cls, *args, **kwargs):
        origin_node = kwargs.pop("origin_node", None)
        traced_graph = kwargs.pop("traced_graph", None)
        node_name = kwargs.pop("node_name", None)
        tb = kwargs.pop("traceback", None)
        r = cls(*args, **kwargs)
        # Need to explicitly set origin_node here to propagate it down.
        # todo(chilli): I think it would be better for IRNode to directly set
        # origin_node
        r._post_init_setattr("origin_node", origin_node)
        r._post_init_setattr("traceback", tb or r.traceback)
        r._post_init_setattr("traced_graph", traced_graph)
        r._post_init_setattr("node_name", node_name)
        return ir.TensorBox.create(r)


    def _patch_pointwise_constant_to_device(self, device, traced_graph=None, node_name=None):
        """Move this to a given device. Requires that all reads are to constants."""
        loader = self.make_loader()
        loader = patch.object(ir.ConstantBuffer, "override_device", device)(loader)

        r = ir.Pointwise(device=device, dtype=self.dtype, inner_fn=loader, ranges=self.ranges)
        r._post_init_setattr("traced_graph", traced_graph)
        r._post_init_setattr("node_name", node_name)
        return r


    @classmethod
    def _patch_reduction_create(
            cls,
            device: torch.device,
            dst_dtype: torch.dtype,
            src_dtype: torch.dtype,
            inner_fn: Callable[..., Any],
            ranges: ir.Sequence[Expr],
            reduction_ranges: ir.Sequence[Expr],
            reduction_type: str,
            reduction_hint: ir.ReductionHint = ir.ReductionHint.DEFAULT,
            input_node: Optional[ir.IRNode] = None,
            traced_graph=None,
            node_name: str = None
    ) -> ir.TensorBox:
        reduction_numel = V.graph.sizevars.simplify(ir.sympy_product(reduction_ranges))

        if reduction_numel == 0:
            # N.B. This is a hack to generate the literal of the given type
            # Ideally, we should be fixing `def constant` in triton.py
            # but it breaks due to hardcoded dtypes in other places
            def py_cnst(val: object) -> Union[bool, float, int]:
                if dst_dtype == torch.bool:
                    return bool(val)
                elif dst_dtype.is_floating_point:
                    if not isinstance(val, typing.SupportsFloat):
                        raise RuntimeError("assert val must support float conversion")
                    return float(val)
                else:
                    if not isinstance(val, typing.SupportsInt):
                        raise RuntimeError("assert val must support int conversion")
                    return int(val)

            rtypes_to_inits = {
                "sum": py_cnst(0),
                "xor_sum": py_cnst(0),
                "prod": py_cnst(1),
                "any": py_cnst(0),
                # "all" is desugared to `!any(!val)`
            }

            if reduction_type not in rtypes_to_inits:
                raise RuntimeError(f"assert {reduction_type} not supported for zero-dimension tensors!")

            def const_fn(index: int) -> ir.OpsValue:
                return ops.constant(rtypes_to_inits[reduction_type], dst_dtype)

            return ir.Pointwise.create(
                device=device,
                dtype=src_dtype,
                inner_fn=const_fn,
                ranges=list(ranges),
                traced_graph=traced_graph,
                node_name=node_name
            )

        if reduction_numel == 1:
            # this reduction is actually a pointwise op
            if reduction_type in ("argmin", "argmax"):

                def fn(index: int) -> ir.OpsValue:
                    return ops.constant(0, dst_dtype)

            else:

                def fn(index: int) -> ir.OpsValue:
                    reduction_index = [sympy.S.Zero for _ in reduction_ranges]
                    return inner_fn(index, reduction_index)

            return ir.Pointwise.create(
                device=device, dtype=dst_dtype, inner_fn=fn, ranges=ranges,
                traced_graph=traced_graph,
                node_name=node_name
            )

        if (
                isinstance(reduction_numel, ir.Integer)
                and V.graph.sizevars.size_hint(reduction_numel)
                < config.unroll_reductions_threshold
                and (ir.sympy_product(ranges) != 1 or ir.is_gpu(device.type))
        ):
            # NB: This works around pytorch issues 140457
            # since turning reductions into pointwise ops can exacerbate this problem
            return ir.Pointwise.create(
                device=device,
                dtype=dst_dtype,
                inner_fn=cls._unroll_reduction_fn(
                    inner_fn, reduction_ranges, reduction_type, src_dtype
                ),
                ranges=ranges,
                traced_graph=traced_graph,
                node_name=node_name
            )

        # triton doesn't support reduce to single element well, so break it up
        hint, split = cls.num_splits(
            device,
            dst_dtype,
            src_dtype,
            inner_fn,
            ranges,
            reduction_ranges,
            reduction_type,
            reduction_numel,
            input_node,
        )
        # intermediate reduction in split can contain complex indexing,
        # and num_splits will fail to correctly set the hint
        # reuse the passed hint if available
        if reduction_hint == ir.ReductionHint.DEFAULT:
            reduction_hint = hint
        if split == -1:
            if input_node is None:
                raise RuntimeError("assert input_node cannot be None")
            new_ranges, new_reduction_ranges = ir.extract_input_node_reduction_ranges(
                input_node
            )
            if new_ranges is None:
                raise RuntimeError("assert new_ranges cannot be None")
            if new_reduction_ranges is None:
                raise RuntimeError("assert new_reduction_ranges cannot be None")
            r = cls.create_multilayer_existing_ranges(
                device,
                dst_dtype,
                src_dtype,
                inner_fn,
                ranges,
                reduction_ranges,
                new_ranges,
                new_reduction_ranges,
                reduction_type,
                reduction_hint,
            )
            r._post_init_setattr("traced_graph", traced_graph)
            r._post_init_setattr("node_name", node_name)
            return r
        elif split > 1:
            # triton doesn't support reduce to single element well, so break it up
            r = cls.create_multilayer(
                device,
                dst_dtype,
                src_dtype,
                inner_fn,
                ranges,
                reduction_ranges,
                reduction_type,
                split,
                reduction_hint,
            )
            r._post_init_setattr("traced_graph", traced_graph)
            r._post_init_setattr("node_name", node_name)
            return r

        r = ir.Reduction(
            device=device,
            dtype=dst_dtype,
            inner_fn=inner_fn,
            ranges=ranges,
            reduction_ranges=reduction_ranges,
            reduction_type=reduction_type,
            src_dtype=src_dtype,
            reduction_hint=reduction_hint,
        )
        r._post_init_setattr("traced_graph", traced_graph)
        r._post_init_setattr("node_name", node_name)

        return ir.TensorBox.create(r)


    def _patch_baseview_get_traced_graph(self):
        if hasattr(self, 'traced_graph') and self.traced_graph is not None:
            return self.traced_graph
        return self.data.get_traced_graph()


    def _patch_base_view_get_reads(self):
        with patch.object(ir.FlexibleLayout, "allow_indexing", True):
            r = ir.extract_read_writes(
                self.make_loader(),
                self.get_size(),
            ).reads
        for md in r:
            if md.index.has(ir.ModularIndexing):
                if md.index.has(ir.FloorDiv):
                    self.realize()
                    return r
                else:
                    for m in md.index.find(ir.ModularIndexing):
                        for arg in m.args:
                            if arg.has(ir.ModularIndexing):
                                self.realize()
                                return r
        return r


    def has_buffer(inp):
        if not hasattr(inp, 'data'):
            return False
        if isinstance(inp.data, ir.Buffer):
            return True
        return has_buffer(inp.data)


    def try_get_buffer(inp):
        if not hasattr(inp, 'data'):
            return False
        if isinstance(inp.data, ir.Buffer):
            return inp.data
        return try_get_buffer(inp.data)


    def _patch_baseview_realize(self):
        if hasattr(self, 'traced_graph') and self.traced_graph is not None:
            r = self.data.realize()
            buffer = try_get_buffer(self)
            if not buffer:
                return r
            if isinstance(buffer, (ir.MultiOutput, ir.InputBuffer, ir.ConcatKernel, npu_ir.ConcatKernel, ir.ExternKernelOut, ir.MultiTemplateBuffer)):
                return r
            traced_graph = buffer.data.get_traced_graph()
            buf_name = buffer.get_name()
            new_traced_graph, placeholder = subtract_graph(self.traced_graph, traced_graph, node_name=buf_name)
            if placeholder is not None:
                placeholder.name = buf_name
                device = buffer.get_device()
                dtype = buffer.get_dtype()
                size = buffer.get_size()
                stride = buffer.get_stride()
                fake_input = create_fake_input(size, stride, device, dtype)
                placeholder.meta['val'] = fake_input
            self._post_init_setattr("traced_graph", new_traced_graph)
            return r
        else:
            return self.data.realize()


    def _patch_baseview_realize_hint(self):
        if hasattr(self, 'traced_graph') and self.traced_graph is not None:
            r = self.data.realize_hint()
            buffer = try_get_buffer(self)
            if not buffer:
                return r
            if isinstance(buffer, (ir.MultiOutput, ir.InputBuffer, ir.ConcatKernel, npu_ir.ConcatKernel, ir.ExternKernelOut)):
                return r
            traced_graph = buffer.data.get_traced_graph()
            buf_name = buffer.get_name()
            new_traced_graph, placeholder = subtract_graph(self.traced_graph, traced_graph, node_name=buf_name)
            if placeholder is not None:
                placeholder.name = buf_name
                device = buffer.get_device()
                dtype = buffer.get_dtype()
                size = buffer.get_size()
                stride = buffer.get_stride()
                fake_input = create_fake_input(size, stride, device, dtype)
                placeholder.meta['val'] = fake_input
            self._post_init_setattr("traced_graph", new_traced_graph)
            return r
        else:
            return self.data.realize_hint()


    def _patch_mark_reuse(self, users):
        if hasattr(self, 'traced_graph') and self.traced_graph is not None:
            r = self.data.mark_reuse(users)
            buffer = try_get_buffer(self)
            if not buffer:
                return r
            if isinstance(buffer, (ir.MultiOutput, ir.InputBuffer, ir.ConcatKernel, npu_ir.ConcatKernel, ir.ExternKernelOut)):
                return r
            traced_graph = buffer.data.get_traced_graph()
            buf_name = buffer.get_name()
            new_traced_graph, placeholder = subtract_graph(self.traced_graph, traced_graph, node_name=buf_name)
            if placeholder is not None:
                placeholder.name = buf_name
                device = buffer.get_device()
                dtype = buffer.get_dtype()
                size = buffer.get_size()
                stride = buffer.get_stride()
                fake_input = create_fake_input(size, stride, device, dtype)
                placeholder.meta['val'] = fake_input
            self._post_init_setattr("traced_graph", new_traced_graph)
            return r
        else:
            return self.data.mark_reuse(users)


    @classmethod
    def _patch_expandview_create(cls, x, new_size, traced_graph=None, node_name=None):
        new_size = cls._normalize_size(x, new_size)

        if ir.is_storage_and_layout(x):
            storage, old_layout = ir.as_storage_and_layout(x)
            skip = len(new_size) - len(old_layout.size)
            if skip < 0:
                raise RuntimeError(f"assert Internal error: skip must be non-negative, got {skip}")
            new_stride = [sympy.Integer(0)] * skip
            for stride, size in zip(old_layout.stride, old_layout.size):
                new_stride.append(
                    stride
                    if not V.graph.sizevars.shape_env.evaluate_expr(
                        sympy.Eq(size, 1), size_oblivious=True
                    )
                    else sympy.Integer(0)
                )
            new_layout = ir.FixedLayout(
                old_layout.device,
                old_layout.dtype,
                list(new_size),
                new_stride,
                old_layout.offset,
            )

            r = ir.ReinterpretView(data=storage, layout=new_layout)
            r._post_init_setattr("traced_graph", traced_graph)
            r._post_init_setattr("node_name", node_name)
            return r

        r = ir.ExpandView(data=x, size=new_size)
        r._post_init_setattr("traced_graph", traced_graph)
        r._post_init_setattr("node_name", node_name)

        return r


    @classmethod
    def _patch_permuteview_create(cls, x, dims, traced_graph=None, node_name=None):
        dims = cls._map_neg_dims(dims)
        if OrderedSet(dims) != OrderedSet(range(len(dims))):
            raise RuntimeError("assert OrderedSet(dims) != OrderedSet(range(len(dims)))")
        if ir.is_storage_and_layout(x):
            storage, old_layout = ir.as_storage_and_layout(x)
            new_layout = ir.FixedLayout(
                old_layout.device,
                old_layout.dtype,
                [old_layout.size[i] for i in dims],
                [old_layout.stride[i] for i in dims],
                old_layout.offset,
            )
            r = ir.ReinterpretView(data=storage, layout=new_layout)
            r._post_init_setattr("traced_graph", traced_graph)
            r._post_init_setattr("node_name", node_name)
            return r

        r = ir.PermuteView(data=x, dims=dims)
        r._post_init_setattr("traced_graph", traced_graph)
        r._post_init_setattr("node_name", node_name)
        return r


    @classmethod
    def _patch_view_create(cls, x, new_size, traced_graph=None, node_name=None):
        if not isinstance(new_size, (tuple, list)):
            raise RuntimeError("assert new_size must be tuple, list, or tuple")
        old_size, new_size = cls.resolve_negative_size(x.get_size(), new_size)
        # Skip pointless views
        if V.graph.sizevars.statically_known_list_equals(old_size, new_size):
            return x

        unbacked_symbols_in_sizes = False
        if (
                len(ir.free_unbacked_symbols(old_size)) > 0
                or len(ir.free_unbacked_symbols(new_size)) > 0
        ):
            unbacked_symbols_in_sizes = True

        if 0 in new_size:

            def fake_reindex(index):
                return tuple([0] * len(old_size))

            r = cls(data=x, size=list(new_size), reindex=fake_reindex)
            r._post_init_setattr("traced_graph", traced_graph)
            r._post_init_setattr("node_name", node_name)
            return r

        #  next: a new class for FixedTransferLayout that output layout is constrained by input layout
        elif (ir.is_contiguous_storage_and_layout(
                x) or unbacked_symbols_in_sizes):  # and not isinstance(x.data, ir.ReinterpretView):
            if unbacked_symbols_in_sizes and (not ir.is_contiguous_storage_and_layout(x)):
                # realize x; otherwise, the dynamic_reshape_indexer below will fail
                # due to the size_hint's inability to process unbacked SymInts
                x = ir.ExternKernel.realize_input(x)

            storage, old_layout = ir.as_storage_and_layout(x, want_contiguous=True)
            new_layout = ir.FixedLayout(
                old_layout.device,
                old_layout.dtype,
                new_size,
                ir.FlexibleLayout.contiguous_strides(new_size),
                old_layout.offset,
            )

            r = ir.ReinterpretView(data=storage, layout=new_layout)
            r._post_init_setattr("traced_graph", traced_graph)
            r._post_init_setattr("node_name", node_name)
            return r

        reindex = cls.dynamic_reshape_indexer(old_size, new_size)

        r = cls(data=x, size=list(new_size), reindex=reindex)
        r._post_init_setattr("traced_graph", traced_graph)
        r._post_init_setattr("node_name", node_name)
        return r


    @classmethod
    def _patch_sliceview_create(cls, x, dim, start, end, step=1, clamp=True, traced_graph=None,
                                node_name=None):  # next: crm, clamp=True
        step = sympy.expand(step)
        if not (isinstance(step, sympy.Expr) or step > 0):
            raise RuntimeError("assert step must be a sympy.Expr or a positive number")
        try:
            if start == 0 and end >= 2 ** 63 - 1 and step == 1:
                return x
        except TypeError:
            pass
        sizevars = V.graph.sizevars
        new_size = list(x.get_size())

        if clamp:
            start, end = cls.normalize_start_end(x, dim, start, end)

        new_size[dim] = ir.FloorDiv(end - start + (step - 1), step)

        if ir.is_storage_and_layout(x):
            # Fast path
            storage, old_layout = ir.as_storage_and_layout(x)
            new_stride = list(old_layout.stride)
            new_stride[dim] = new_stride[dim] * step
            new_layout = ir.FixedLayout(
                old_layout.device,
                old_layout.dtype,
                new_size,
                new_stride,
                old_layout.offset + old_layout.stride[dim] * start,
            )
            r = ir.ReinterpretView(data=storage, layout=new_layout)
            r._post_init_setattr("traced_graph", traced_graph)
            r._post_init_setattr("node_name", node_name)
            return r

        def reindex(index):
            if len(index) != len(new_size):
                raise RuntimeError(f"assert wrong ndim {index} {new_size}")
            index = list(index)
            index[dim] = index[dim] * step + start
            return index

        # redirect to a generic view
        r = ir.SliceView(data=x, size=new_size, reindex=reindex)
        r._post_init_setattr("traced_graph", traced_graph)
        r._post_init_setattr("node_name", node_name)
        return r


    def _patch_buffer_get_traced_graph(self):
        return self.traced_graph


    @classmethod
    def _patch_concatkernel_create(cls, inputs, dim):
        device = inputs[0].get_device()
        dtype = inputs[0].get_dtype()
        new_size = list(inputs[0].get_size())
        offsets_start = [0]
        offsets_end = [new_size[dim]]
        if not (0 <= dim < len(new_size)):
            raise RuntimeError(f"assert dim ({dim}) must be between 0 and {len(new_size) - 1}")
        for i in range(1, len(inputs)):
            input_size = inputs[i].get_size()
            offsets_start.append(new_size[dim])
            if len(input_size) != len(new_size):
                raise RuntimeError(
                    f"assert input_size and new_size is not same. Got {len(input_size)} vs {len(new_size)}")
            if inputs[i].get_dtype() != dtype:
                raise RuntimeError(f"assert Expected dtype {dtype}, but got {inputs[i].get_dtype()}")
            if inputs[i].get_device() != device:
                raise RuntimeError(f"assert Expected device {device}, but got {inputs[i].get_device()}")

            for j in range(len(new_size)):
                if j == dim:
                    new_size[j] = new_size[j] + input_size[j]
                else:
                    new_size[j] = V.graph.sizevars.guard_equals(
                        new_size[j], input_size[j]
                    )
            offsets_end.append(new_size[dim])

        output_stride = ir.FlexibleLayout.contiguous_strides(new_size)
        # If any of the inputs is in CL format, use CL format for the output
        for i in range(len(inputs)):
            x = inputs[i]
            if ir.is_storage_and_layout(x):
                layout = x.get_layout()
                if (
                        isinstance(layout, ir.FixedLayout)
                        and layout.is_channels_last_contiguous(layout.size, layout.stride)
                ):
                    # use CL stride for the output
                    output_stride = ir.make_channels_last_strides_for(new_size)
                    break

        any_input_is_storage_and_layout = any(ir.is_storage_and_layout(x) for x in inputs)
        fx_node_args = V.graph.current_node.args[0]
        if not isinstance(fx_node_args, list):
            raise RuntimeError("assert fx_node_args must be a list")
        # If any of the inputs has meta tensor and the meta tensor is in CL format, use CL format for the output
        if any_input_is_storage_and_layout is False and any(
                "val" in arg.meta
                and (
                        arg.meta["val"].is_contiguous(memory_format=torch.channels_last)
                        or arg.meta["val"].is_contiguous(memory_format=torch.channels_last_3d)
                )
                for arg in fx_node_args
        ):
            output_stride = ir.make_channels_last_strides_for(new_size)

        concat_kernel = ir.ConcatKernel(
            name=None,
            layout=ir.FixedLayout(
                device=device,
                dtype=dtype,
                size=new_size,
                stride=output_stride,
            ),
            inputs=[],
        )

        kernel = ir.StorageBox(concat_kernel)
        op_names = []
        for i in range(len(inputs)):
            input_buffer = cls.realize_into(
                inputs[i],
                ir.SliceView.create(
                    kernel, dim, offsets_start[i], offsets_end[i], clamp=False
                ),
            )
            concat_kernel.inputs.append(input_buffer)

            if isinstance(inputs[i].data, ir.BaseView):
                input_unwrapped = inputs[i].data.unwrap_view()
            else:
                input_unwrapped = inputs[i].data

            if (
                    input_unwrapped.is_input_buffer()
                    and ir.is_gpu(inputs[i].get_device().type)
                    and not ir.is_dynamic(input_buffer)
            ):
                op_names.append(input_buffer.get_operation_name())

        if len(op_names) > 1 and V.graph.has_feature(device, ir.BackendFeature.FOREACH):
            V.graph.register_operation_list(op_names)

        cat_inputs = [ir.TensorBox(ir.StorageBox(inp)) for inp in concat_kernel.inputs]
        input_graphs = fetch_graphs([cat_inputs])
        node_name = f'cat_{next(node_id)}'
        new_graph = merge_traced_graphs(input_graphs, torch.ops.aten.cat, node_name, dim=dim)

        concat_kernel._post_init_setattr("name", V.graph.register_buffer(concat_kernel))
        concat_kernel._post_init_setattr("inputs", cls.unwrap_storage(concat_kernel.inputs))
        concat_kernel._post_init_setattr("traced_graph", new_graph)
        concat_kernel._post_init_setattr("node_name", node_name)

        return kernel


    def _patch_concatkernel_get_traced_graph(self):
        return self.traced_graph


    @classmethod
    def _patch_concatkernel_realize_into(cls, src, dst):
        # Attempt to turn this into a ReinterpretView rather than assert.
        # This has concessions around layout, as as_storage_and_layout
        # can cause us to go from flexible to fixed layout.
        if not isinstance(dst, ir.ReinterpretView):
            if ir.is_storage_and_layout(dst):
                storage, layout = ir.as_storage_and_layout(dst)
                dst = ir.ReinterpretView(data=storage, layout=layout)
        if not isinstance(dst, ir.ReinterpretView):
            raise RuntimeError(f"assert Expected dst to be an instance of ir.ReinterpretView. Got: {dst}")
        if isinstance(src, ir.TensorBox):
            # unwrap a TensorBox
            return cls.realize_into(src.data, dst)
        if isinstance(src, ir.StorageBox):
            src.realize()
            # ExternKernelAlloc has specific requirements for output layout, should create a copy
            if not hasattr(src.data, "layout"):
                raise RuntimeError("assert src.data has no attribute 'layout'")
            if cls.can_realize_into_without_copy(src):
                src.data.layout = ir.NonOwningLayout(dst)
                return src.data
        pw = clone(src, memory_format=torch.contiguous_format)
        return cls.realize_into(pw, dst)


    @classmethod
    def _patch__npu_concatkernel_create(cls, inputs, dim, is_reindex):
        new_size = list(inputs[0].get_size())
        offsets_start = [0]
        offsets_end = [new_size[dim]]

        for i in range(1, len(inputs)):
            input_size = inputs[i].get_size()
            offsets_start.append(new_size[dim])
            new_size[dim] = new_size[dim] + input_size[dim]
            offsets_end.append(new_size[dim])

        output_stride: Sequence[int] = ir.FlexibleLayout.contiguous_strides(new_size)

        concat_kernel = npu_ir.ConcatKernel(
            name=None,
            layout=FixedLayout(
                device=inputs[0].get_device(),
                dtype=inputs[0].get_dtype(),
                size=new_size,
                stride=output_stride,
            ),
            inputs=[],
        )
        kernel = ir.StorageBox(concat_kernel)

        if is_reindex:
            for i, inp in enumerate(inputs):
                input_buffer = cls.single_realize_into(inp, ir.SliceView.create(
                    kernel, dim, offsets_start[i], offsets_end[i], clamp=False))
                concat_kernel.inputs.append(input_buffer)
        else:
            max_numel_in_per_kernel = npu_config.max_cat_size_in_per_kernel // get_byte_per_numel(inputs[0].get_dtype())
            input_sub = []
            prev = 0
            for i, inp in enumerate(inputs):
                input_sub.append(inp)
                if i == len(inputs) - 1 or offsets_end[i + 1] - offsets_start[prev] > max_numel_in_per_kernel:
                    input_buffer = cls.realize_into(input_sub, ir.SliceView.create(
                        kernel, dim, offsets_start[prev], offsets_end[i], clamp=False
                    ), dim)
                    concat_kernel.inputs.append(input_buffer)
                    input_sub = []
                    prev = i + 1

        concat_kernel.name = V.graph.register_buffer(concat_kernel)
        concat_kernel.inputs = cls.unwrap_storage(concat_kernel.inputs)
        V.graph.register_operation(concat_kernel)

        cat_inputs = [ir.TensorBox(ir.StorageBox(inp)) for inp in concat_kernel.inputs]
        input_graphs = fetch_graphs([cat_inputs])
        node_name = f'cat_{next(node_id)}'
        new_graph = merge_traced_graphs(input_graphs, torch.ops.aten.cat, node_name, dim=dim)

        concat_kernel._post_init_setattr("traced_graph", new_graph)
        concat_kernel._post_init_setattr("node_name", node_name)

        return kernel


    @classmethod
    def _patch_npu_concatkernel_realize_into(cls, inputs: Sequence[IRNode], dst: IRNode, dim) -> IRNode:
        if len(inputs) == 1:
            return cls.single_realize_into(inputs[0], dst)

        inputs_ranges = [0]
        prev_end = 0
        for inp in inputs:
            inputs_ranges.append((prev_end + inp.get_size()[dim]))
            prev_end = inputs_ranges[-1]

        output_size = list(inputs[0].get_size())
        output_size[dim] = inputs_ranges[-1]

        def inner_fn_insert_slice(idx):
            idx_load = list(idx)
            output = ops.index_expr(output_size[dim], torch.float32)
            for i, inp in enumerate(inputs):
                output = ops.cat_insert_slice(output, inp.make_loader()(idx_load), int(inputs_ranges[i]),
                                            int(inp.get_size()[dim]), int(output_size[dim]))
            return output

        def inner_fn_store(idx):
            idx_load = list(idx)
            output = ops.index_expr(output_size[dim], torch.float32)
            for i, inp in enumerate(inputs):
                idx_output = list(idx)
                idx_output[dim] = Identity(idx_output[dim] + inputs_ranges[i])
                output = ops.cat_store(dst.get_name(), inp.make_loader()(idx_load), int(inp.get_size()[dim]),
                                    dst.make_indexer()(idx_output), dst.make_indexer()(idx_load))
            return output

        input_graphs = fetch_graphs([inputs])
        node_name = f'cat_{next(node_id)}'
        new_graph = merge_traced_graphs(input_graphs, torch.ops.aten.cat, node_name, dim=dim)

        input_strides = [inp.get_stride()[dim - 1] == output_size[dim] for inp in inputs if inp.maybe_get_stride() is not None]
        is_split_inputs = input_strides and all(input_strides)
        if npu_config.use_store_in_cat or is_split_inputs:
            pw = npu_ir.ConcatOutputKernel.create(
                device=inputs[0].get_device(),
                dtype=inputs[0].get_dtype(),
                inner_fn=inner_fn_store,
                ranges=output_size,
                traced_graph=new_graph,
                node_name=node_name
            )
        else:
            pw = ir.Pointwise.create(
                device=inputs[0].get_device(),
                dtype=inputs[0].get_dtype(),
                inner_fn=inner_fn_insert_slice,
                ranges=output_size,
                traced_graph=new_graph,
                node_name=node_name
            )

        pw.realize()
        pw.data.data.layout = ir.NonOwningLayout(dst)
        return pw.data.data


    @classmethod
    def _patch_npu_concatkernel_single_realize_into(cls, src, dst):
        pw = clone(src, memory_format=torch.contiguous_format)
        pw.realize()
        pw.data.data.layout = ir.NonOwningLayout(dst)
        return pw.data.data


    def _patch_externkernel_copy_input(x):
        traced_graph = x.get_traced_graph()
        node_name = x.get_name()
        if traced_graph is None:
            traced_graph = fetch_graphs([x])[0]
            node_name = f'getitem_{next(node_id)}'

        pw = ir.Pointwise.create(
            device=x.get_device(),
            dtype=x.get_dtype(),
            inner_fn=x.make_loader(),
            ranges=x.get_size(),
            origin_node=x.get_origin_node(),
            traceback=x.get_traceback(),
            traced_graph=traced_graph,
            node_name=node_name
        )
        pw.realize()
        return pw


    @classmethod
    def _patch_externkernel_convert_to_reinterpret_view(cls, x):
        """
        In order to pass this to an extern kernel we need a
        ReinterpretView not a View.  This allows us to avoid some
        unneeded copies.
        """
        if not isinstance(x, ir.BaseView):
            raise RuntimeError(f"assert Expected type {ir.BaseView}, got {type(x)}")
        if isinstance(x, ir.ReinterpretView):
            return x

        # NOTE: Don't use extract_read_writes here as it fails when
        # make_loader() inlines the computation
        x_unwrap_view = x.unwrap_view()
        buf = V.graph.get_buffer(x_unwrap_view.get_name())
        if buf is None:
            raise RuntimeError("assert buf cannot be None")
        x_unwrap_view_fx_node = buf.get_origin_node()
        # Prefer channels last format according to how the format is set from eager.
        if (
                x_unwrap_view_fx_node is not None
                and "val" in x_unwrap_view_fx_node.meta
                and isinstance(x_unwrap_view.layout, ir.FlexibleLayout)
                and (
                x_unwrap_view_fx_node.meta["val"].is_contiguous(
                    memory_format=torch.channels_last
                )
                or x_unwrap_view_fx_node.meta["val"].is_contiguous(
            memory_format=torch.channels_last_3d
        )
        )
        ):
            x_unwrap_view.freeze_layout_with_same_order(
                ir.make_channels_last_strides_for(x_unwrap_view.get_size())
            )
        else:
            x_unwrap_view.freeze_layout()

        index_args, var_ranges = ir.dependencies.index_vars_squeeze(
            x.get_size(), prefix="r"
        )
        range_vars = index_args[0]
        index = x.make_indexer()(range_vars)

        index = V.graph.sizevars.simplify_with_ranges(index, var_ranges)
        strides = V.graph.sizevars.stride_vars(index, range_vars)
        offset = V.graph.sizevars.offset_var(index, range_vars)
        expected = ir.sympy_dot(range_vars, strides) + offset

        if index != expected:
            ir.log.debug(
                "convert_to_reinterpret_view failed: stride=%s offset=%s index=%s",
                strides,
                offset,
                index,
            )
            raise NotImplementedError

        r = ir.ReinterpretView(
            data=x.data,
            layout=ir.FixedLayout(
                device=x.get_device(),
                dtype=x.get_dtype(),
                size=x.get_size(),
                stride=strides,
                offset=offset,
            ),
        )
        r._post_init_setattr("traced_graph", x.get_traced_graph())
        r._post_init_setattr("node_name", x.get_name())
        return r


    @classmethod
    def _patch_devicecopy_create(cls, x, device, non_blocking, traced_graph=None, node_name=None):
        if (
                not x.is_extern()
                and all(r in V.graph.constants for r in x.get_read_names())
                and not config.aot_inductor.use_runtime_constant_folding
        ):
            return x.constant_to_device(device)

        V.graph.add_device_info(device)
        V.graph.add_device_info(x.get_device())

        ir.developer_warning("DeviceCopy in input program")
        constant_args = (non_blocking,)
        r = ir.DeviceCopy(
            ir.FlexibleLayout(
                device=device,
                dtype=x.get_dtype(),
                size=x.get_size(),
            ),
            [cls.realize_input(x)],
            constant_args,
        )
        r._post_init_setattr("traced_graph", traced_graph)
        r._post_init_setattr("node_name", node_name)
        return r


    def _patch_devicecopy_get_traced_graph(self):
        return self.traced_graph


    def _patch_multioutput_get_traced_graph(self):
        return None


    ir.MultiOutput.get_traced_graph = _patch_multioutput_get_traced_graph


    def _patch_mutablebox_get_name(self):
        return self.data.get_name()


    def _patch_mutablebox_get_traced_graph(self):
        return self.data.get_traced_graph()


    @classmethod
    def _patch_mutationlayout_realize_into(cls, src, dst, unsafe_alias=False):
        dst.realize()
        # NOTE: We must realize users of `dst` before we realize `src`, since
        # realization order determines scheduling order. Otherwise, src's
        # mutation would be scheduled before the existing users of dst!
        V.graph.mark_buffer_mutated(dst.get_name())

        if isinstance(src, ir.TensorBox):
            src = src.data

        # We copy the contents of src into dst. In most cases this should
        # be fused into a single kernel by the scheduler.
        # NOTE: We cannot change src's layout to mutate dst directly as this
        # would alias src to dst, which is not correct as further s to
        # dst would effect users of src. However if there are no more users of
        # dst, we can alias src to dst.
        src.realize_hint()

        if not unsafe_alias:
            input_graphs = fetch_graphs([dst, src])
            node_name = f'copy__{next(node_id)}'
            new_graph = merge_traced_graphs(input_graphs, torch.ops.aten.copy, node_name)

            src = ir.Pointwise.create(
                device=src.get_device(),
                dtype=src.get_dtype(),
                inner_fn=src.make_loader(),
                ranges=[
                    V.graph.sizevars.guard_equals(a, b)
                    for a, b in zip(src.get_size(), dst.get_size())
                ],
                traced_graph=new_graph,
                node_name=node_name,
            ).data

        src.realize()
        if not isinstance(src.data.layout, ir.FlexibleLayout):
            raise RuntimeError("assert src.data.layout should be isinstance if ir.FlexibleLayout")
        src.data.layout = ir.MutationLayoutSHOULDREMOVE(dst)
        return src.data


    def _patch_npu_inductor_ir():
        ir.Reduction.create = _patch_reduction_create
        ir.BaseView.get_traced_graph = _patch_baseview_get_traced_graph
        ir.BaseView.get_reads = _patch_base_view_get_reads
        ir.BaseView.realize = _patch_baseview_realize
        ir.BaseView.realize_hint = _patch_baseview_realize_hint
        ir.BaseView.mark_reuse = _patch_mark_reuse
        ir.ExpandView.create = _patch_expandview_create
        ir.PermuteView.create = _patch_permuteview_create
        ir.View.create = _patch_view_create
        ir.SliceView.create = _patch_sliceview_create
        ir.Buffer.traced_graph = None
        ir.Buffer.get_traced_graph = _patch_buffer_get_traced_graph
        ir.ConcatKernel.create = _patch_concatkernel_create
        ir.ConcatKernel.get_traced_graph = _patch_concatkernel_get_traced_graph
        ir.ConcatKernel.realize_into = _patch_concatkernel_realize_into
        npu_ir.ConcatKernel.create = _patch__npu_concatkernel_create
        npu_ir.ConcatKernel.get_traced_graph = _patch_concatkernel_get_traced_graph
        npu_ir.ConcatKernel.realize_into = _patch_npu_concatkernel_realize_into
        npu_ir.ConcatKernel.single_realize_into = _patch_npu_concatkernel_single_realize_into
        ir.ExternKernel.copy_input = _patch_externkernel_copy_input
        ir.ExternKernel.convert_to_reinterpret_view = _patch_externkernel_convert_to_reinterpret_view
        ir.DeviceCopy.create = _patch_devicecopy_create
        ir.DeviceCopy.get_traced_graph = _patch_devicecopy_get_traced_graph
        ir.MutableBox.get_name = _patch_mutablebox_get_name
        ir.MutableBox.get_traced_graph = _patch_mutablebox_get_traced_graph
        ir.Loops.get_name = _patch_loops_get_name
        ir.Loops.get_traced_graph = _patch_loops_get_traced_graph
        ir.Loops.create = _patch_loops_create
        ir.Pointwise.constant_to_device = _patch_pointwise_constant_to_device
        ir.MutationLayoutSHOULDREMOVE.realize_into = _patch_mutationlayout_realize_into
