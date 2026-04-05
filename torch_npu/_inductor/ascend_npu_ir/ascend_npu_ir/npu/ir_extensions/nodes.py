from typing import Optional, List, Any, Callable, ClassVar, Dict
import sympy
from sympy import Expr, Integer

import torch
from torch._inductor import ir, config
from torch._inductor.virtualized import ops, V
from torch.utils._ordered_set import OrderedSet

from .base import TracedGraphMixin

class ExtendedLoops(TracedGraphMixin, ir.Loops):
    """扩展的Loops类，支持traced_graph"""

    def get_name(self):
        return self._node_name

    def get_traced_graph(self):
        return self._traced_graph


class ExtendedPointwise(TracedGraphMixin, ir.Pointwise):
    """扩展的Pointwise类，支持traced_graph"""

    def constant_to_device(self, device, traced_graph=None, node_name=None):
        """Move this to a given device. Requires that all reads are to constants."""
        from unittest.mock import patch

        loader = self.make_loader()
        loader = patch.object(ir.ConstantBuffer, "override_device", device)(loader)

        r = ir.Pointwise(device, self.dtype, loader, self.ranges)
        r._traced_graph = traced_graph or self._traced_graph
        r._node_name = node_name or self._node_name
        return r


class ExtendedReduction(TracedGraphMixin, ir.Reduction):
    """扩展的Reduction类，支持traced_graph"""

    @classmethod
    def create(
        cls,
        device: torch.device,
        dst_dtype: torch.dtype,
        src_dtype: torch.dtype,
        inner_fn: Callable[..., Any],
        ranges: List[Expr],
        reduction_ranges: List[Expr],
        reduction_type: str,
        reduction_hint: ir.ReductionHint = ir.ReductionHint.DEFAULT,
        input_node: Optional[ir.IRNode] = None,
        traced_graph=None,
        node_name: str = None
    ):
        reduction_numel = V.graph.sizevars.simplify(ir.sympy_product(reduction_ranges))

        if reduction_numel == 0:
            def py_cnst(val):
                return (
                    bool(val)
                    if dst_dtype == torch.bool
                    else float(val)
                    if dst_dtype.is_floating_point
                    else int(val)
                )

            rtypes_to_inits = {
                "sum": py_cnst(0),
                "xor_sum": py_cnst(0),
                "prod": py_cnst(1),
                "any": py_cnst(0),
            }

            assert (
                reduction_type in rtypes_to_inits.keys()
            ), f"{reduction_type} not supported for zero-dimension tensors!"

            def const_fn(index):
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
            if reduction_type in ("argmin", "argmax"):
                def fn(index):
                    return ops.constant(0, dst_dtype)
            else:
                def fn(index):
                    reduction_index = [sympy.Integer(0) for _ in reduction_ranges]
                    return inner_fn(index, reduction_index)

            return ir.Pointwise.create(
                device=device,
                dtype=dst_dtype,
                inner_fn=fn,
                ranges=ranges,
                traced_graph=traced_graph,
                node_name=node_name
            )

        if (
            isinstance(reduction_numel, sympy.Integer)
            and V.graph.sizevars.size_hint(reduction_numel)
            < config.unroll_reductions_threshold
            and ir.sympy_product(ranges) != 1
        ):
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
        r._traced_graph = traced_graph
        r._node_name = node_name

        return ir.TensorBox.create(r)


class ExtendedBaseView(TracedGraphMixin, ir.BaseView):
    """扩展的BaseView类，支持traced_graph"""

    def get_traced_graph(self):
        if self._traced_graph is not None:
            return self._traced_graph
        if hasattr(self.data, 'get_traced_graph'):
            return self.data.get_traced_graph()
        return None

    def get_reads(self):
        from unittest.mock import patch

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
                    for m in md md.index.find(ir.ModularIndexing):
                        for arg in m.args:
                            if arg.has(ir.ModularIndexing):
                                self.realize()
                                return r
        return r

    def realize(self):
        """重写realize方法，处理traced_graph"""
        from .utils import try_get_buffer, create_fake_input, subtract_graph

        if self._traced_graph is not None:
            r = self.data.realize()
            buffer = try_get_buffer(self)
            if not buffer:
                return r
            if isinstance(buffer, (ir.MultiOutput, ir.InputBuffer, ir.ConcatKernel)):
                return r
            traced_graph = buffer.data.get_traced_graph()
            buf_name = buffer.get_name()
            new_traced_graph, placeholder = subtract_graph(self._traced_graph, traced_graph, node_name=buf_name)
            if placeholder is not None:
                placeholder.name = buf_name
                device = buffer.get_device()
                dtype = buffer.get_dtype()
                size = buffer.get_size()
                stride = buffer.get_stride()
                fake_input = create_fake_input(size, stride, device, dtype)
                placeholder.meta['val'] = fake_input
            self._traced_graph = new_traced_graph
            return r
        else:
            return self.data.realize()

    def realize_hint(self):
        """重写realize_hint方法，处理traced_graph"""
        from .utils import try_get_buffer, create_fake_input, subtract_graph

        if self._traced_graph is not None:
            r = self.data.realize_hint()
            buffer = try_get_buffer(self)
            if not buffer:
                return r
            if isinstance(buffer, (ir.MultiOutput, ir.InputBuffer, ir.ConcatKernel)):
                return r
            traced_graph = buffer.data.get_traced_graph()
            buf_name = buffer.get_name()
            new_traced_graph, placeholder = subtract_graph(self._traced_graph, traced_graph, node_name=buf_name)
            if placeholder is not None:
                placeholder.name = buf_name
                device = buffer.get_device()
                dtype = buffer.get_dtype()
                size = buffer.get_size()
                stride = buffer.get_stride()
                fake_input = create_fake_input(size, stride, device, dtype)
                placeholder.meta['val'] = fake_input
            self._traced_graph = new_traced_graph
            return r
        else:
            return self.data.realize_hint()

    def mark_reuse(self, users):
        """重写mark_reuse方法，处理traced_graph"""
        from .utils import try_get_buffer, create_fake_input, subtract_graph

        if self._traced_graph is not None:
            r = self.data.mark_reuse(users)
            buffer = try_get_buffer(self)
            if not buffer:
                return r
            if isinstance(buffer, (ir.MultiOutput, ir.InputBuffer, ir.ConcatKernel)):
                return r
            traced_graph = buffer.data.get_traced_graph()
            buf_name = buffer.get_name()
            new_traced_graph, placeholder = subtract_graph(self._traced_graph, traced_graph, node_name=buf_name)
            if placeholder is not None:
                placeholder.name = buf_name
                device = buffer.get_device()
                dtype = buffer.get_dtype()
                size = buffer.get_size()
                stride = buffer.get_stride()
                fake_input = create_fake_input(size, stride, device, dtype)
                placeholder.meta['val'] = fake_input
            self._traced_graph = new_traced_graph
            return r
        else:
            return self.data.mark_reuse(users)


class ExtendedExpandView(TracedGraphMixin, ir.ExpandView):
    """扩展的ExpandView类，支持traced_graph"""

    @classmethod
    def create(cls, x, new_size, traced_graph=None, node_name=None):
        new_size = cls._normalize_size(x, new_size)

        if ir.is_storage_and_layout(x):
            storage, old_layout = ir.as_storage_and_layout(x)
            skip = len(new_size) - len(old_layout.size)
            assert skip >= 0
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
            r._traced_graph = traced_graph
            r._node_name = node_name
            return r

        r = ir.ExpandView(data=x, size=new_size)
        r._traced_graph = traced_graph
        r._node_name = node_name

        return r


class ExtendedPermuteView(TracedGraphMixin, ir.PermuteView):
    """扩展的PermuteView类，支持traced_graph"""

    @classmethod
    def create(cls, x, dims, traced_graph=None, node_name=None):
        dims = cls._map_neg_dims(dims)
        assert OrderedSet(dims) == OrderedSet(range(len(dims)))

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
            r._traced_graph = traced_graph
            r._node_name = node_name
            return r

        r = ir.PermuteView(data=x, dims=dims)
        r._traced_graph = traced_graph
        r._node_name = node_name
        return r


class ExtendedView(TracedGraphMixin, ir.View):
    """扩展的View类，支持traced_graph"""

    @classmethod
    def create(cls, x, new_size, traced_graph=None, node_name=None):
        assert isinstance(new_size, (tuple, list))
        old_size, new_size = cls.resolve_negative_size(x.get_size(), new_size)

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
            r._traced_graph = traced_graph
            r._node_name = node_name
            return r

        elif ir.is_contiguous_storage_and_layout(x) or unbacked_symbols_in_sizes:
            if unbacked_symbols_in_sizes and (not ir.is_contiguous_storage_and_layout(x)):
                x = ir.ExternKernel.require_exact_strides(
                    x, ir.FlexibleLayout.contiguous_strides(x.get_size())
                )

            storage, old_layout = ir.as_storage_and_layout(x, want_contiguous=True)
            new_layout = ir.FixedLayout(
                old_layout.device,
                old_layout.dtype,
                new_size,
                ir.FlexibleLayout.contiguous_strides(new_size),
                old_layout.offset,
            )
            r = ir.ReinterpretView(data=storage, layout=new_layout)
            r._traced_graph = traced_graph
            r._node_name = node_name
            return r

        reindex = cls.dynamic_reshape_indexer(old_size, new_size)
        r = cls(data=x, size=list(new_size), reindex=reindex)
        r._traced_graph = traced_graph
        r._node_name = node_name
        return r


class ExtendedSliceView(TracedGraphMixin, ir.SliceView):
    """扩展的SliceView类，支持traced_graph"""

    @classmethod
    def create(cls, x, dim, start, end, step=1, clamp=True, traced_graph=None, node_name=None):
        step = sympy.expand(step)
        assert isinstance(step, sympy.Expr) or step > 0
        try:
            if start == 0 and end >= 2**63 - 1 and step == 1:
                return x
        except TypeError:
            pass

        sizevars = V.graph.sizevars
        new_size = list(x.get_size())

        if clamp:
            start, end = cls.normalize_start_end(x, dim, start, end)

        new_size[dim] = ir.FloorDiv(end - start + (step - 1), step)

        if ir.is_storage_and_layout(x):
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
            r._traced_graph = traced_graph
            r._node_name = node_name
            return r

        def reindex(index):
            assert len(index) == len(new_size), f"wrong ndim {index} {new_size}"
            index = list(index)
            index[dim] = index[dim] * step + start
            return index

        r = ir.SliceView(data=x, size=new_size, reindex=reindex)
        r._traced_graph = traced_graph
        r._node_name = node_name
        return r


class ExtendedBuffer(TracedGraphMixin, ir.Buffer):
    """扩展的Buffer类，支持traced_graph"""

    def __init__(self, *args, **kwargs):
        self._traced_graph = kwargs.pop('traced_graph', None)
        self._node_name = kwargs.pop('node_name', None)
        super().__init__(*args, **kwargs)

    def get_traced_graph(self):
        return self._traced_graph


class ExtendedConcatKernel(TracedGraphMixin, ir.ConcatKernel):
    """扩展的ConcatKernel类，支持traced_graph"""

    def get_traced_graph(self):
        return None

    @classmethod
    def realize_into(cls, src, dst):
        """重写realize_into方法，处理traced_graph"""
        from .utils import fetch_graphs, merge_traced_graphs, node_id

        if not isinstance(dst, ir.ReinterpretView):
            if ir.is_storage_and_layout(dst):
                storage, layout = ir.as_storage_and_layout(dst)
                dst = ir.ReinterpretView(data=storage, layout=layout)
        assert isinstance(dst, ir.ReinterpretView), dst

        if isinstance(src, ir.TensorBox):
            return cls.realize_into(src.data, dst)

        if isinstance(src, ir.StorageBox):
            src.realize()
            assert hasattr(src.data, "layout")
            if cls.can_realize_into_without_copy(src):
                src.data.layout = ir.NonOwningLayout(dst)
                return src.data

        input_graphs = fetch_graphs(src)
        node_name = f'clone_{next(node_id)}'
        new_graph = merge_traced_graphs(input_graphs, torch.ops.aten.clone, node_name)

        pw = ir.Pointwise.create(
            device=src.get_device(),
            dtype=src.get_dtype(),
            inner_fn=src.make_loader(),
            ranges=[
                V.graph.sizevars.guard_equals(a, b)
                for a, b in zip(src.get_size(), dst.get_size())
            ],
            traced_graph=new_graph,
            node_name=node_name
        )
        return cls.realize_into(pw, dst)


class ExtendedExternKernel:
    """扩展的ExternKernel类，支持traced_graph"""

    @staticmethod
    def copy_input(x):
        """重写copy_input方法，处理traced_graph"""
        from .utils import fetch_graphs, node_id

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

    @staticmethod
    def convert_to_reinterpret_view(x):
        """重写convert_to_reinterpret_view方法，处理traced_graph"""
        assert isinstance(x, ir.BaseView)
        if isinstance(x, ir.ReinterpretView):
            return x

        x_unwrap_view = x.unwrap_view()
        buf = V.graph.get_buffer(x_unwrap_view.get_name())
        assert buf is not None
        x_unwrap_view_fx_node = buf.get_origin_node()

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
        r._traced_graph = x.get_traced_graph()
        r._node_name = x.get_name()
        return r


class ExtendedDeviceCopy(TracedGraphMixin, ir.DeviceCopy):
    """扩展的DeviceCopy类，支持traced_graph"""

    @classmethod
    def create(cls, x, device, non_blocking, traced_graph=None, node_name=None):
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

        r._traced_graph = traced_graphic_graph
        r._node_name = node_name
        return r

    def get_traced_graph(self):
        return self._traced_graph


class ExtendedMultiOutput(TracedGraphMixin, ir.MultiOutput):
    """扩展的MultiOutput类，支持traced_graph"""

    def get_traced_graph(self):
        return None


class ExtendedMutableBox(TracedGraphMixin, ir.MutableBox):
    """扩展的MutableBox类，支持traced_graph"""

    def get_name(self):
        return self.data.get_name()

    def get_traced_graph(self):
        return self.data.get_traced_graph()
