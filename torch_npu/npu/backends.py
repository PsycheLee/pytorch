# Copyright (c) 2023, Huawei Technologies.All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
from typing import Union

import warnings


def flash_sdp_enabled() -> bool:
    """Currently, the flash sdp is not available and does not support it.
    By default, it returns False.
    """
    warnings.warn("torch.npu.flash_sdp_enabled isn't implemented!")
    return False


def enable_flash_sdp(enable: bool):
    """Currently, the flash sdp is not available and does not support it.
    By default, it returns None.
    """
    warnings.warn("torch.npu.enable_flash_sdp isn't implemented!")


def mem_efficient_sdp_enabled() -> bool:
    """Currently, the mem_efficient sdp is not available and does not support it.
    By default, it returns False.
    """
    warnings.warn("torch.npu.mem_efficient_sdp_enabled isn't implemented!")
    return False


def enable_mem_efficient_sdp(enable: bool):
    """Currently, the mem_efficient sdp is not available and does not support it.
    By default, it returns None.
    """
    warnings.warn("torch.npu.enable_mem_efficient_sdp isn't implemented!")


def math_sdp_enabled() -> bool:
    """Currently, the math sdp is not available and does not support it.
    By default, it returns False.
    """
    warnings.warn("torch.npu.math_sdp_enabled isn't implemented!")
    return False


def enable_math_sdp(enable: bool):
    """Currently, the math sdp is not available and does not support it.
    By default, it returns None.
    """
    warnings.warn("torch.npu.enable_math_sdp isn't implemented!")


def sdp_kernel(enable_flash: bool = True, enable_math: bool = True, enable_mem_efficient: bool = True):
    """Currently, the sdp is not available and does not support it.
    By default, it returns None.
    """
    warnings.warn("torch.npu.sdp_kernel isn't implemented!")


def preferred_linalg_library(backend: Union[None, str, torch._C._LinalgBackend] = None) -> torch._C._LinalgBackend:
    """Currently, the linalg lib is not available and does not support it.
    By default, it returns Default type.
    """
    warnings.warn("torch.npu.preferred_linalg_library isn't implemented!")
    return torch._C._LinalgBackend.Default
