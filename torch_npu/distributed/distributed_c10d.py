# Copyright (c) 2020 Huawei Technologies Co., Ltd
# Copyright (c) 2019, Facebook CORPORATION.
# All rights reserved.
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

from torch.distributed import _rank_not_in_group, BarrierOptions
from torch.distributed.distributed_c10d import (
    get_backend, _get_default_group, exception_handler, GroupMember,
    _warn_not_in_group
)
from torch._C._distributed_c10d import (
    BarrierOptions,
)


@exception_handler
def barrier(group=GroupMember.WORLD, async_op=False, device_ids=None):
    """
    Synchronizes all processes.

    This collective blocks processes until the whole group enters this function,
    if async_op is False, or if async work handle is called on wait().

    Args:
        group (ProcessGroup, optional): The process group to work on. If None,
            the default process group will be used.
        async_op (bool, optional): Whether this op should be an async op
        device_ids ([int], optional): List of device/GPU ids.

    Returns:
        Async work handle, if async_op is set to True.
        None, if not async_op or if not part of the group
    """
    if _rank_not_in_group(group):
        _warn_not_in_group("barrier")
        return

    opts = BarrierOptions()
    if device_ids is not None:
        if isinstance(device_ids, list):
            opts.device_ids = device_ids
        else:
            raise RuntimeError(
                "Invalid function argument: " "device_ids type should be List[int]"
            )

    if group is None:
        default_pg = _get_default_group()
       
        work = default_pg._get_backend(torch.device("npu")).barrier(opts=opts)
    else:
        work = group._get_backend(torch.device("npu")).barrier(opts=opts)

    if async_op:
        return work
    else:
        work.wait()

def all_gather_togather(tensor_ouput,
                        tensor,
                        group=None,
                        async_op=False):
    """
    Gathers tensors from the whole group to a whole tensor.
    This API is only used for `syncbn`, so use with caution.

    Complex tensors are supported.

    Args:
        tensor_ouput (Tensor): Output tensor. It should contain
            correctly-sized tensors to be used for output of the collective.
        tensor (Tensor): Tensor to be broadcast from current process.
        group (ProcessGroup, optional): The process group to work on. If None,
            the default process group will be used.
        async_op (bool, optional): Whether this op should be an async op

    Returns:
        Async work handle, if async_op is set to True.
        None, if not async_op or if not part of the group

    Examples:
        >>> # All tensors below are of torch.int64 dtype.
        >>> # We have 2 process groups, 2 ranks.
        >>> tensor_ouput = torch.zeros((rank, 2), dtype=torch.int64)
        >>> tensor_ouput
        tensor([[0, 0], [0, 0]]) # Rank 0, Rank 1
        >>> tensor = torch.arange(2, dtype=torch.int64) + 1 + 2 * rank
        >>> tensor
        tensor([1, 2]) # Rank 0
        tensor([3, 4]) # Rank 1
        >>> dist.all_gather_togather(tensor_ouput, tensor)
        >>> tensor_ouput
        tensor([[1, 2], [3, 4]]) # Rank 0
        tensor([[1, 2], [3, 4]]) # Rank 1

        >>> # All tensors below are of torch.cfloat dtype.
        >>> # We have 2 process groups, 2 ranks.
        >>> tensor_ouput = torch.zero((2,2), dtype=torch.cfloat)
        >>> tensor_ouput
        tensor([[0.+0.j, 0.+0.j], [0.+0.j, 0.+0.j]]) # Rank 0 and 1
        >>> tensor = torch.tensor([1+1j, 2+2j], dtype=torch.cfloat) + 2 * rank * (1+1j)
        >>> tensor
        tensor([1.+1.j, 2.+2.j]) # Rank 0
        tensor([3.+3.j, 4.+4.j]) # Rank 1
        >>> dist.all_gather_togather(tensor_ouput, tensor)
        >>> tensor_ouput
        tensor([[1.+1.j, 2.+2.j], [3.+3.j, 4.+4.j]]) # Rank 0
        tensor([[1.+1.j, 2.+2.j], [3.+3.j, 4.+4.j]]) # Rank 1

    """
    _check_single_tensor(tensor_ouput, "tensor_ouput")
    _check_single_tensor(tensor, "tensor")
    if _rank_not_in_group(group):
        return

    tensor_ouput = tensor_ouput if not tensor_ouput.is_complex() else torch.view_as_real(tensor_ouput)
    tensor = tensor if not tensor.is_complex() else torch.view_as_real(tensor)

    if group is None:
        default_pg = _get_default_group()
        work = default_pg._get_backend(torch.device("npu")).allgather_togather([tensor_ouput], [tensor])
    else:
        work = group._get_backend(torch.device("npu")).allgather_togather([tensor_ouput], [tensor])

    if async_op:
        return work
    else:
        work.wait()


def apply_c10d_patch():
    torch.distributed.barrier = barrier
    setattr(torch.distributed, "all_gather_togather", all_gather_togather)
