import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
from torch.distributed._functional_collectives import (
    AsyncCollectiveTensor,
    all_reduce,
)
from torch.testing._internal.common_distributed import MultiProcessTestCase
from torch.testing._internal.common_utils import run_tests

import torch_npu
from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU


class AsyncCollectiveTensorTest(MultiProcessTestCase):
    """测试自定义分布式API对AsyncCollectiveTensor的支持"""

    def setUp(self):
        super().setUp()
        self._spawn_processes()

    @property
    def world_size(self):
        return 2

    @property
    def device(self):
        return torch.device(f"npu:{self.rank}")

    def _init_process_group(self):
        torch.npu.set_device(self.device)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="hccl",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        torch._C._distributed_c10d._register_process_group("default", dist.group.WORLD)

    @skipIfUnsupportMultiNPU(2)
    def test_batch_isend_irecv(self):
        """测试batch_isend_irecv对AsyncCollectiveTensor的支持"""
        self._init_process_group()

        input_tensor = torch.ones(4, 4, dtype=torch.float32, device=self.device) * (self.rank + 1)
        async_tensor = all_reduce(input_tensor.clone(), "sum", "default")

        assert isinstance(async_tensor, AsyncCollectiveTensor)
        assert not async_tensor.completed

        recv_tensor = torch.zeros(4, 4, dtype=torch.float32, device=self.device)
        p2p_op_list = []
        for src in range(self.world_size):
            for dst in range(self.world_size):
                p2p_op_list.append(dist.P2POp(dist.isend, async_tensor, dst))
                p2p_op_list.append(dist.P2POp(dist.irecv, recv_tensor, src))

        reqs = dist.batch_isend_irecv(p2p_op_list)
        for req in reqs:
            req.wait()

        assert async_tensor.completed

    @skipIfUnsupportMultiNPU(2)
    def test_reduce_scatter_tensor_uneven(self):
        """测试reduce_scatter_tensor_uneven对AsyncCollectiveTensor的支持"""
        self._init_process_group()

        input_list = [torch.ones(4, 4, dtype=torch.float32, device=self.device) * (i + 1) 
                      for i in range(self.world_size)]
        input_tensor = torch.cat(input_list)

        async_input = all_reduce(input_tensor.clone(), "sum", "default")

        assert isinstance(async_input, AsyncCollectiveTensor)
        assert not async_input.completed

        output_async = torch.zeros(4, 4, dtype=torch.float32, device=self.device)
        torch_npu.distributed.reduce_scatter_tensor_uneven(output_async, async_input)

        assert async_input.completed

        regular_input = all_reduce(input_tensor.clone(), "sum", "default")
        regular_input = funcol.wait_tensor(regular_input)
        output_regular = torch.zeros(4, 4, dtype=torch.float32, device=self.device)
        torch_npu.distributed.reduce_scatter_tensor_uneven(output_regular, regular_input)
        
        assert torch.allclose(output_async.cpu(), output_regular.cpu())

    @skipIfUnsupportMultiNPU(2)
    def test_all_gather_into_tensor_uneven(self):
        """测试all_gather_into_tensor_uneven对AsyncCollectiveTensor的支持"""
        self._init_process_group()

        input_tensor = torch.ones(4, 4, dtype=torch.float32, device=self.device) * (self.rank + 1)
        output_split_sizes = [4] * self.world_size

        async_input = all_reduce(input_tensor.clone(), "sum", "default")

        assert isinstance(async_input, AsyncCollectiveTensor)
        assert not async_input.completed

        output_async = torch.zeros(4 * self.world_size, 4, dtype=torch.float32, device=self.device)
        torch_npu.distributed.all_gather_into_tensor_uneven(output_async, async_input, output_split_sizes)

        assert async_input.completed

        regular_input = all_reduce(input_tensor.clone(), "sum", "default")
        regular_input = funcol.wait_tensor(regular_input)
        output_regular = torch.zeros(4 * self.world_size, 4, dtype=torch.float32, device=self.device)
        torch_npu.distributed.all_gather_into_tensor_uneven(output_regular, regular_input, output_split_sizes)
        
        assert torch.allclose(output_async.cpu(), output_regular.cpu())


if __name__ == '__main__':
    run_tests()
