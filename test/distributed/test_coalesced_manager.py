import unittest
import os
import numpy as np

import torch
import torch.distributed as dist
from torch.distributed.distributed_c10d import _coalescing_manager
import torch.multiprocessing as mp

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor, SkipIfNotGteCANNVersion
from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU


class HcomCoalescedManagerTest(TestCase):
    @classmethod
    def _init_dist_hccl(cls, rank, world_size):
        os.environ['MASTER_ADDR'] = '127.0.0.1'
        os.environ['MASTER_PORT'] = '29500'
        os.environ['HCCL_WHITELIST_DISABLE'] = '1'
        torch_npu.npu.set_device(rank)
        dist.init_process_group(backend='hccl', world_size=world_size, rank=rank)
        return dist

    @classmethod
    def _test_all_reduce_coalesced_manager_hccl(cls, rank, input1_list, world_size, init_pg, c2p, reduce_op=dist.ReduceOp.SUM, done_event=None):
        dist_group = init_pg(rank, world_size)
        process_group = dist.distributed_c10d._get_default_group()
        dst = 0
        device = torch.device(f"npu:{rank:d}")
        input1_list = [input1.npu() for input1 in input1_list]
        with _coalescing_manager(group=process_group, device=device, async_ops=True) as cm:
            for tensor in input1_list:
                dist.all_reduce(tensor, op=reduce_op)
        cm.wait()
        c2p.put((rank, dst, [input1.cpu() for input1 in input1_list]))

    @classmethod
    def _test_all_gather_into_tensor_coalesced_manager_hccl(cls, rank, input1_list, world_size, init_pg, c2p, done_event=None):
        dist_group = init_pg(rank, world_size)
        process_group = dist.distributed_c10d._get_default_group()
        dst = 0
        device = torch.device(f"npu:{rank:d}")
        input1_list = [input1.npu() for input1 in input1_list]
        
        output_tensors = []
        for input_tensor in input1_list:
            output_shape = list(input_tensor.shape)
            output_shape[0] = output_shape[0] * world_size
            output_tensor = torch.empty(output_shape, device=device, dtype=input_tensor.dtype)
            output_tensors.append(output_tensor)
        
        with _coalescing_manager(group=process_group, device=device, async_ops=True) as cm:
            for input_tensor, output_tensor in zip(input1_list, output_tensors):
                dist.all_gather_into_tensor(output_tensor, input_tensor)
        cm.wait()
        c2p.put((rank, dst, [output.cpu() for output in output_tensors]))

    @classmethod
    def _test_reduce_scatter_tensor_coalesced_manager_hccl(cls, rank, input1_list, world_size, init_pg, c2p, reduce_op=dist.ReduceOp.SUM, done_event=None):
        dist_group = init_pg(rank, world_size)
        process_group = dist.distributed_c10d._get_default_group()
        dst = 0
        device = torch.device(f"npu:{rank:d}")
        input1_list = [input1.npu() for input1 in input1_list]
        output_tensors = []
        for input_tensor in input1_list:
            output_shape = list(input_tensor.shape)
            output_shape[0] = output_shape[0] // world_size  # First dimension divided by world_size
            output_tensor = torch.empty(output_shape, device=device, dtype=input_tensor.dtype)
            output_tensors.append(output_tensor)

        concat_tensors = []
        for input_tensor in input1_list:
            concat_shape = list(input_tensor.shape)
            concat_shape[0] = concat_shape[0] * world_size
            concat_tensor = torch.empty(concat_shape, device=device, dtype=input_tensor.dtype)
            
            for i in range(world_size):
                start_idx = i * (concat_shape[0] // world_size)
                end_idx = (i + 1) * (concat_shape[0] // world_size)
                concat_tensor[start_idx:end_idx] = input_tensor
            
            concat_tensors.append(concat_tensor)
        
        with _coalescing_manager(group=process_group, device=device, async_ops=True) as cm:
            for concat_tensor, output_tensor in zip(concat_tensors, output_tensors):
                dist.reduce_scatter_tensor(output_tensor, concat_tensor, reduce_op)
        cm.wait()
        
        results = [output.cpu().numpy() for output in output_tensors]
        c2p.put((rank, dst, results))

    def _test_multiprocess(self, f, init_pg, expected_list, input1_list, world_size, reduce_op=dist.ReduceOp.SUM):
        ctx = mp.get_context('spawn')
        c2p = ctx.Queue(world_size)
        done_event = ctx.Event()

        ps = []
        for i in range(world_size):
            # Check if the function accepts reduce_op parameter
            import inspect
            sig = inspect.signature(f)
            params = list(sig.parameters.keys())
            if 'reduce_op' in params:
                p = ctx.Process(
                    target=f,
                    args=(i, [input1.cpu() for input1 in input1_list], world_size, init_pg, c2p, reduce_op, done_event))
            else:
                p = ctx.Process(
                    target=f,
                    args=(i, [input1.cpu() for input1 in input1_list], world_size, init_pg, c2p, done_event))
            p.start()
            ps.append(p)

        for _ in range(world_size):
            rank, dst, output_list = c2p.get()
            output_num = len(output_list)
            if rank == dst:
                for i in range(output_num):
                    expected_np = expected_list[i].cpu().numpy()
                    output_np = output_list[i]
                    self.assertEqual(output_np, expected_np,
                                    "rank {} world_size {} dtype {} shape {} Expect receive tensor {} but got {}.".format(
                                        rank, world_size, expected_list[i].dtype, expected_list[i].shape, expected_list[i], output_list[i]))
        done_event.set()
        for p in ps:
            p.join()

    def _construct_excepted_result(self, inputs, world_size, dtype=np.float32, reduce_op=dist.ReduceOp.SUM):
        expected = 0
        for _ in range(world_size):
            expected += inputs

        if reduce_op == dist.ReduceOp.AVG:
            if dtype in [np.int32, np.int8, np.int64, np.uint8]:
                expected //= world_size
            else:
                expected /= world_size

        return expected

    def _construct_all_gather_expected_result(self, inputs, world_size):
       return torch.cat([inputs] * world_size, dim=0)

    def _construct_reduce_scatter_expected_result(self, inputs, world_size, reduce_op=dist.ReduceOp.SUM):
        if reduce_op == dist.ReduceOp.AVG:
            full_result = inputs
        else:
            full_result = inputs * world_size
        
        slice_size = inputs.shape[0] // world_size
        expected = full_result[:slice_size]
        return expected

    @skipIfUnsupportMultiNPU(2)
    @SkipIfNotGteCANNVersion("9.0.0")
    def test_all_reduce_coalesced_manager_hccl(self):
        ranks = [2]
        shape_format = [[np.float32, 2, [2, 3, 16]]]
        op_times = 5
        input1_list = []
        expected_list = []
        for world_size in ranks:
            for shape in shape_format:
                for _ in range(op_times):
                    exp_input, input1 = create_common_tensor(shape, -10, 10)
                    expected = self._construct_excepted_result(exp_input, world_size)
                    input1_list.append(input1)
                    expected_list.append(expected)
                self._test_multiprocess(HcomCoalescedManagerTest._test_all_reduce_coalesced_manager_hccl,
                                        HcomCoalescedManagerTest._init_dist_hccl, expected_list, input1_list, world_size)

    @skipIfUnsupportMultiNPU(2)
    @SkipIfNotGteCANNVersion("9.0.0")
    def test_all_gather_into_tensor_coalesced_manager_hccl(self):
        ranks = [2]
        shape_format = [[np.float32, 2, [2, 3, 16]]]
        op_times = 5
        input1_list = []
        expected_list = []
        for world_size in ranks:
            for shape in shape_format:
                for _ in range(op_times):
                    exp_input, input1 = create_common_tensor(shape, -10, 10)
                    expected = self._construct_all_gather_expected_result(exp_input, world_size)
                    input1_list.append(input1)
                    expected_list.append(expected)
                self._test_multiprocess(HcomCoalescedManagerTest._test_all_gather_into_tensor_coalesced_manager_hccl,
                                        HcomCoalescedManagerTest._init_dist_hccl, expected_list, input1_list, world_size)

    @skipIfUnsupportMultiNPU(2)
    @SkipIfNotGteCANNVersion("9.0.0")
    def test_reduce_scatter_tensor_coalesced_manager_hccl(self):
        ranks = [2]
        shape_format = [[np.float32, 2, [4, 3, 16]]]  # First dimension must be divisible by world_size
        op_times = 5
        input1_list = []
        expected_list = []
        for world_size in ranks:
            for shape in shape_format:
                for _ in range(op_times):
                    exp_input, input1 = create_common_tensor(shape, -10, 10)
                    expected = self._construct_reduce_scatter_expected_result(exp_input, world_size)
                    input1_list.append(input1)
                    expected_list.append(expected)
                self._test_multiprocess(HcomCoalescedManagerTest._test_reduce_scatter_tensor_coalesced_manager_hccl,
                                        HcomCoalescedManagerTest._init_dist_hccl, expected_list, input1_list, world_size)


if __name__ == '__main__':
    run_tests()