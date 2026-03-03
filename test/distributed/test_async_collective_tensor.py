import os

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import torch_npu
from torch.distributed._functional_collectives import (
    AsyncCollectiveTensor,
    all_reduce,
)
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor
from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU

from test_batch_isend_irecv import HcomBatchIsendIrecvTest
from test_reduce_scatter_tensor import HcclReduceScatterTensorTest
from test_allgather_into_tensor import HcclAllGatherIntoTensorTest


class BatchIsendIrecvAsyncTensorTest(HcomBatchIsendIrecvTest):

    @classmethod
    def _test_batch_isend_irecv_with_async(cls, rank, world_size, init_pg, c2p, p2p):
        _ = init_pg(rank, world_size)
        recv_tensors = [None for _ in range(world_size)]
        expected_tensors = [None for _ in range(world_size)]
        p2p_op_list = []

        for src in range(0, world_size):
            send_tensor = torch.empty(rank + 1, rank + 1, rank + 1, dtype=torch.float).fill_(src).npu(rank)
            async_send_tensor = all_reduce(send_tensor.clone(), "sum", "default")
            assert isinstance(async_send_tensor, AsyncCollectiveTensor)
            assert not async_send_tensor.completed

            recv_tensors[src] = torch.empty(src + 1, src + 1, src + 1, dtype=torch.float).fill_(-1).npu(rank)
            expected_tensors[src] = torch.empty(src + 1, src + 1, src + 1, dtype=torch.float).fill_(rank * world_size)

            recv_op = dist.P2POp(dist.irecv, recv_tensors[src], src)
            p2p_op_list.append(recv_op)
            send_op = dist.P2POp(dist.isend, async_send_tensor, src)
            p2p_op_list.append(send_op)

        reqs = dist.batch_isend_irecv(p2p_op_list)
        for req in reqs:
            req.wait()

        assert async_send_tensor.completed
        c2p.put([[i for i in expected_tensors], [i.cpu() for i in recv_tensors]])
        p2p.get()

    @skipIfUnsupportMultiNPU(2)
    def test_batch_isend_irecv_with_async(self):
        ranks = [2]
        for world_size in ranks:
            self._test_multiprocess(BatchIsendIrecvAsyncTensorTest._test_batch_isend_irecv_with_async,
                                    BatchIsendIrecvAsyncTensorTest._init_dist_hccl, world_size)


class ReduceScatterTensorUnevenAsyncTensorTest(HcclReduceScatterTensorTest):

    @classmethod
    def _test_reduce_scatter_tensor_uneven_with_async(cls, rank, input_list, world_size, init_pg, c2p, p2c):
        init_pg(rank, world_size)
        input_list_npu = [input.npu() for input in input_list]
        input_tensor = torch.cat(input_list_npu)

        async_input = all_reduce(input_tensor.clone(), "sum", "default")
        assert isinstance(async_input, AsyncCollectiveTensor)
        assert not async_input.completed

        output = torch.empty_like(input_list_npu[rank])
        torch_npu.distributed.reduce_scatter_tensor_uneven(output, async_input)

        assert async_input.completed
        c2p.put((rank, output.cpu()))
        dist.barrier()
        p2c.get()

    @skipIfUnsupportMultiNPU(2)
    def test_reduce_scatter_tensor_uneven_with_async(self):
        ranks = [2]
        dtype_list = [np.float32, np.float16]
        format_list = [0, 2, 3, 29]
        shape_format = [
            [i, j, [4, 9]] for i in dtype_list for j in format_list] + \
            [[i, j, [8]] for i in dtype_list for j in format_list]
        for world_size in ranks:
            for shape in shape_format:
                if shape[0] == np.int8:
                    shape[1] = 0
                input_list = []
                for _ in range(world_size):
                    _, input1 = create_common_tensor(shape, -10, 10)
                    input_list.append(input1.cpu())
                expected = self._construct_excepted_result(input_list, world_size, torch_npu.distributed.reduce_scatter_tensor_uneven)
                expected = [e * world_size for e in expected]
                self._test_multiprocess(ReduceScatterTensorUnevenAsyncTensorTest._test_reduce_scatter_tensor_uneven_with_async,
                                        ReduceScatterTensorUnevenAsyncTensorTest._init_dist_hccl, expected, input_list, world_size)


class AllGatherIntoTensorUnevenAsyncTensorTest(HcclAllGatherIntoTensorTest):

    @classmethod
    def _test_all_gather_into_tensor_uneven_with_async(cls, rank, input1, world_size, init_pg, c2p, p2c):
        init_pg(rank, world_size)
        input1 = input1.npu()

        async_input = all_reduce(input1.clone(), "sum", "default")
        assert isinstance(async_input, AsyncCollectiveTensor)
        assert not async_input.completed

        shape = list(input1.size())
        shape[0] = shape[0] * world_size
        gather_tensor = torch.empty(shape, device=input1.device, dtype=input1.dtype)
        torch_npu.distributed.all_gather_into_tensor_uneven(gather_tensor, async_input)

        assert async_input.completed
        c2p.put((rank, gather_tensor.cpu()))
        dist.barrier()
        p2c.get()

    @skipIfUnsupportMultiNPU(2)
    def test_all_gather_into_tensor_uneven_with_async(self):
        ranks = [2]
        dtype_list = [np.float32, np.float16]
        format_list = [0, 2, 3, 29]
        shape_format = [
            [i, j, [4, 9]] for i in dtype_list for j in format_list] + \
            [[i, j, [8]] for i in dtype_list for j in format_list]
        for world_size in ranks:
            for shape in shape_format:
                if shape[0] == np.int8:
                    shape[1] = 0
                _, input1 = create_common_tensor(shape, -10, 10)
                expected = self._construct_excepted_result(input1, world_size, torch_npu.distributed.all_gather_into_tensor_uneven)
                expected = expected * world_size
                self._test_multiprocess(AllGatherIntoTensorUnevenAsyncTensorTest._test_all_gather_into_tensor_uneven_with_async,
                                        AllGatherIntoTensorUnevenAsyncTensorTest._init_dist_hccl, expected, input1, world_size)


if __name__ == '__main__':
    run_tests()
