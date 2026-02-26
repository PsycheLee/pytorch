__all__ = ["scope_begin", "scope_end"]

import torch
from torch.fx.node import has_side_effect

from torch_npu._C import (
    _super_kernel_scope_begin,
    _super_kernel_scope_end,
)


def super_kernel_scope_begin(scope_name):
    _super_kernel_scope_begin(scope_name)


def super_kernel_scope_end(scope_name):
    _super_kernel_scope_end(scope_name)

lib = torch.library.Library("npu", "Impl")

if not hasattr(torch.ops.npu.super_kernel, "scope_begin"):
    lib.define(
        """
        scope_begin(str scope_name) -> None
        """
    )
    has_side_effect(torch.ops.npu.super_kernel.scope_begin.default)


    @torch.library.impl(lib, "super_kernel.scope_begin", "Meta")
    def kernel_meta(scope_name: str):
        _super_kernel_scope_begin(scope_name)


    def kernel_impl(scope_name: str):
        _super_kernel_scope_begin(scope_name)


    torch.library.impl(lib, "super_kernel.scope_begin", "CPU")(kernel_impl)
    torch.library.impl(lib, "super_kernel.scope_begin", "PrivateUse1")(kernel_impl)
    torch.library.impl(lib, "super_kernel.scope_begin", "BackendSelect")(kernel_impl)


if not hasattr(torch.ops.npu.super_kernel, "scope_end"):
    lib.define(
        """
        scope_end(str scope_name) -> None
        """
    )
    has_side_effect(torch.ops.super_kernel.scope_end.default)


    @torch.library.impl(lib, "super_kernel.scope_end", "Meta")
    def kernel_meta(scope_name: str):
        _super_kernel_scope_end(scope_name)        


    def kernel_impl(scope_name: str):
        _super_kernel_scope_end(scope_name)


    torch.library.impl(lib, "super_kernel.scope_end", "CPU")(kernel_impl)
    torch.library.impl(lib, "super_kernel.scope_end", "PrivateUse1")(kernel_impl)
    torch.library.impl(lib, "super_kernel.scope_end", "BackendSelect")(kernel_impl)