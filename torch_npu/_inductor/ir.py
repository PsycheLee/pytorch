from collections.abc import Sequence

import torch
from torch._inductor.ir import (NopKernel, SliceView, IRNode, StorageBox, FlexibleLayout, FixedLayout, NonOwningLayout,
                                Pointwise, TensorBox, ComputedBuffer, View)
from torch._inductor.virtualized import ops, OpsValue, V
from torch._inductor.ir import log, Layout

from torch._inductor import lowering


def patch_fallback_kernel_codegen():
    def codegen_npu(self, wrapper) -> None:  # type: ignore[no-untyped-def]
        kernel = self.op_overload
        if kernel.namespace == "aten":  # type: ignore[union-attr]
            if not isinstance(kernel, torch._ops.OpOverload):
                raise AssertionError(f"kernel should be OpOverload, but got {type(kernel)}")
            if V.graph.cpp_wrapper:
                # Fallback all npu op to proxy executor and warn when gpu do not.
                from torchgen.aoti.fallback_ops import inductor_fallback_ops
                self.use_runtime_dispatch = True
                if str(kernel) in inductor_fallback_ops:
                    log.warning(
                        "%s is using proxy executor as fallback instead of aoti shim.",
                        kernel,
                    )

        elif kernel.namespace == "_quantized":  # type: ignore[union-attr]
            # Internal Quantized Fallback Ops
            if not isinstance(kernel, torch._ops.OpOverload):
                raise AssertionError
        else:
            # For non-aten OpOverload, i.e. custom ops
            if V.graph.cpp_wrapper:
                self.use_runtime_dispatch = True

        if self.use_runtime_dispatch:
            self.codegen_comment(wrapper)

            exported_args = None
            args = None
            exported_args = self.export_extern_kernel_node()

            wrapper.generate_fallback_kernel_with_runtime_lookup(
                self.get_name(),
                self.python_kernel_name,
                self.cpp_kernel_name,
                args,
                self.op_overload,
                exported_args,
                # NOTE: [special handling of all_reduce_coalesced_'s return value]
                self.outputs if self.outputs else self.mutation_outputs,
            )
        else:
            self.codegen_comment(wrapper)
            args = [*self.codegen_args(), *self.codegen_kwargs()]
            V.graph.wrapper_code.generate_fallback_kernel(self, args)
            if isinstance(self.layout, Layout):
                self.codegen_size_asserts(wrapper)

        self.codegen_unbacked_symbol_defs(wrapper)

    from torch._inductor.ir import FallbackKernel
    FallbackKernel.codegen = codegen_npu


class ConcatKernel(NopKernel):
    @classmethod
    def create(cls, inputs: Sequence[IRNode], dim: int, is_reindex: bool) -> StorageBox:
        new_size = list(inputs[0].get_size())
        offsets_start = [0]
        offsets_end = [new_size[dim]]

        for i in range(1, len(inputs)):
            input_size = inputs[i].get_size()
            offsets_start.append(new_size[dim])
            new_size[dim] = new_size[dim] + input_size[dim]
            offsets_end.append(new_size[dim])

        output_stride: Sequence[int] = FlexibleLayout.contiguous_strides(new_size)

        concat_kernel = ConcatKernel(
            name=None,
            layout=FixedLayout(
                device=inputs[0].get_device(),
                dtype=inputs[0].get_dtype(),
                size=new_size,
                stride=output_stride,
            ),
            inputs=[],
        )
        kernel = StorageBox(concat_kernel)

        if is_reindex:
            for i, inp in enumerate(inputs):
                input_buffer = cls.single_realize_into(inp, SliceView.create(
                    kernel, dim, offsets_start[i], offsets_end[i], clamp=False))
                concat_kernel.inputs.append(input_buffer)
        else:
            MAX_SIZE_IN_PER_KERNEL = 1024

            input_sub = []
            prev = 0
            for i, inp in enumerate(inputs):
                input_sub.append(inp)
                if i == len(inputs) - 1 or offsets_end[i + 1] - offsets_start[prev] > MAX_SIZE_IN_PER_KERNEL:
                    input_buffer = cls.realize_into(input_sub, SliceView.create(
                        kernel, dim, offsets_start[prev], offsets_end[i], clamp=False
                    ), dim)
                    concat_kernel.inputs.append(input_buffer)
                    input_sub = []
                    prev = i + 1

        concat_kernel.name = V.graph.register_buffer(concat_kernel)
        concat_kernel.inputs = cls.unwrap_storage(concat_kernel.inputs)
        V.graph.register_operation(concat_kernel)

        return kernel

    @classmethod
    def single_realize_into(cls, src: IRNode, dst: IRNode) -> IRNode:
        pw = Pointwise.create(
            device=src.get_device(),
            dtype=src.get_dtype(),
            inner_fn=src.make_loader(),
            ranges=src.get_size(),
        )
        pw.realize()
        pw.data.data.layout = NonOwningLayout(dst)
        return pw.data.data

    @classmethod
    def realize_into(cls, inputs: Sequence[IRNode], dst: IRNode, dim) -> IRNode:
        if len(inputs) == 1:
            return cls.single_realize_into(inputs[0], dst)

        inputs_ranges = [0]
        prev_end = 0
        for inp in inputs:
            inputs_ranges.append((prev_end + inp.get_size()[dim]))
            prev_end = inputs_ranges[-1]

        output_size = list(inputs[0].get_size())
        output_size[dim] = inputs_ranges[-1]

        def inner_fn(idx):
            idx_load = list(idx)
            output = ops.index_expr(output_size[dim], inputs[0].get_dtype())
            for i, inp in enumerate(inputs):
                output = ops.cat(output, inp.make_loader()(idx_load), int(inputs_ranges[i]),
                                 int(inp.get_size()[dim]), int(output_size[dim]))
            return output

        pw = Pointwise.create(
            device=inputs[0].get_device(),
            dtype=inputs[0].get_dtype(),
            inner_fn=inner_fn,
            ranges=output_size,
        )

        pw.realize()
        pw.data.data.layout = NonOwningLayout(dst)
        return pw.data.data

    @classmethod
    def lowering_cat(cls, inputs, dim):
        if len(inputs) == 1:
            return lowering.clone(inputs[0])

        def is_reindex_view(x) -> bool:
            if isinstance(x, (TensorBox, StorageBox)):
                return is_reindex_view(x.data)
            if isinstance(x, View) and "ModularIndexing" in x.reindex_str():
                return True
            return False

        inputs_ranges = [0]
        prev_end = 0
        for inp in inputs:
            if is_reindex_view(inp):
                return TensorBox(cls.create(inputs, dim, True))
            inputs_ranges.append((prev_end + inp.get_size()[dim]))
            prev_end = inputs_ranges[-1]

        inputs_loaders = [inp.make_loader() for inp in inputs]
        new_size = list(inputs[0].get_size())
        new_size[dim] = inputs_ranges[-1]

        def insert_slice_inner_fn(idx):
            idx_load = list(idx)
            output = ops.index_expr(new_size[dim], inputs[0].get_dtype())
            for i, inp in enumerate(inputs):
                output = ops.cat(output, inputs_loaders[i](idx_load), int(inputs_ranges[i]),
                                 int(inp.get_size()[dim]), int(new_size[dim]))
            return output

        def where_inner_fn(idx):
            from torch.utils._sympy.functions import Identity

            idx_dim = ops.index_expr(idx[dim], torch.int64)

            masks = []
            masked_loads = []
            for i in range(len(inputs)):
                end = ops.index_expr(inputs_ranges[i + 1], torch.int32)
                end_cond = ops.lt(idx_dim, end)
                mask = end_cond

                masks.append(mask)
                idx_load = list(idx)

                idx_load[dim] = Identity(idx_load[dim] - inputs_ranges[i])

                masked_loads.append(
                    ops.masked(
                        mask,
                        lambda: inputs_loaders[i](idx_load),
                        0.0,  # this value should be unused
                    ),
                )

            next_val = masked_loads[-1]
            for i in range((len(inputs)) - 2, -1, -1):
                next_val = ops.where(
                    masks[i],
                    masked_loads[i],
                    next_val,
                )
            return next_val

        MAX_SIZE_IN_PER_KERNEL = 1024
        input_dims = len(inputs[0].get_size())

        if input_dims > 1 and (dim == -1 or dim == input_dims - 1):
            if new_size[dim] <= MAX_SIZE_IN_PER_KERNEL:
                return Pointwise.create(device=inputs[0].get_device(), dtype=inputs[0].get_dtype(),
                                        inner_fn=insert_slice_inner_fn,
                                        ranges=new_size, )
            else:
                return TensorBox(cls.create(inputs, dim, False))

        output = lowering.cat(inputs, dim=dim)

        def is_pointwise_ir(x) -> bool:
            if isinstance(x, (TensorBox, StorageBox)):
                return is_pointwise_ir(x.data)

            if isinstance(x, Pointwise):
                return True
            return False

        if not is_pointwise_ir(output):
            return output

        return Pointwise.create(device=inputs[0].get_device(), dtype=inputs[0].get_dtype(),
                                inner_fn=where_inner_fn,
                                ranges=new_size, )