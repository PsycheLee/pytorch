from typing import Optional, List

import torch
from torch._inductor import utils, graph, scheduler

import torch_npu

from torch._inductor.utils import (
    use_max_autotune,
    _use_autotune_backend,
)

NPU_TYPES = ["npu"]


# Not good implementation, but no other way
def get_current_raw_stream(device):
    return torch.npu.current_stream(device).npu_stream


def is_npu(device: Optional[str]):
    assert isinstance(device, str) or device is None, device
    return device in NPU_TYPES


def patch_device_need_guard():
    def device_need_guard_npu(device: str):
        assert isinstance(device, str)
        return utils.is_gpu(device) or is_npu(device)

    utils.device_need_guard = device_need_guard_npu
    scheduler.device_need_guard = device_need_guard_npu


def patch_is_same_tensor():
    from torch._subclasses.fake_tensor import FakeTensor

    def is_same_tensor(data: torch.Tensor, value: torch.Tensor):
        if isinstance(data, FakeTensor) or isinstance(value, FakeTensor):
            return False
        return (
            not data.is_mkldnn
            and data.size() == value.size()
            and data.stride() == value.stride()
            and data.dtype == value.dtype
            and data.device == value.device
            and data.untyped_storage().data_ptr() == value.untyped_storage().data_ptr()
            and data.storage_offset() == value.storage_offset()
        )
    
    utils.is_same_tensor = is_same_tensor
    # We need to do extra-patch because of code like `from xxx import is_same_tensor`
    graph.is_same_tensor = is_same_tensor


class classproperty:
    def __init__(self, func):
        self.func = func

    def __get__(self, instance, owner):
        return self.func(owner)


def _use_template_for_npu(layout, allowed_layout_dtypes: List[torch.dtype]) -> bool:
    return layout.device.type == "npu" and layout.dtype in allowed_layout_dtypes


def use_catlass_template(layout, m, n, k):
    from torch._inductor.virtualized import V
    from . import config as npu_config

    gemm_size = V.graph.sizevars.size_hint(m * n * k, fallback=-1)
    if gemm_size <= 0 or gemm_size < npu_config.npu.catlass_backend_min_gemm_size:
        return False

    # Do not use catlass template on ROCm
    if torch.version.hip:
        return False

    layout_dtypes = [torch.float16, torch.bfloat16, torch.float32, torch.int32]
    res = (
        _use_template_for_npu(layout, layout_dtypes)
        and use_max_autotune()
        and _use_autotune_backend("CATLASS")
    )

    return res
