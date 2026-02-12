import os
import numpy as np

import torch
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d
import torch.multiprocessing as mp

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor
from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU
import torch_npu


class HCCLOpExpansionModeTest(TestCase):
    """测试HCCL通信域展开模式配置功能"""
    
    @classmethod
    def _init_dist_hccl(cls, rank, options, world_size):
        os.environ['MASTER_ADDR'] = '127.0.0.1'
        os.environ['MASTER_PORT'] = '29500'
        os.environ['HCCL_WHITELIST_DISABLE'] = '1'
        torch_npu.npu.set_device(rank)
        dist.init_process_group(backend='hccl', pg_options=options, world_size=world_size, rank=rank)

    @classmethod
    def _test_expansion_mode_config(cls, rank, ranks, world_size, input1, mode):
        """测试指定展开模式的配置"""
        options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        options.hccl_config = {"hccl_op_expansion_mode": mode}
        
        cls._init_dist_hccl(rank, options, world_size)
        input1 = input1.npu(rank)
        
        # 执行all_reduce验证通信域正常工作
        dist.all_reduce(input1)
        
        # 验证配置已正确设置
        default_pg = c10d._get_default_group()._get_backend(torch.device(f'npu:{rank}'))
        test_case = TestCase()
        test_case.assertEqual(
            default_pg.options.hccl_config.get("hccl_op_expansion_mode"), 
            mode,
            f"展开模式配置不匹配，期望: {mode}"
        )

    @classmethod
    def _test_ccu_ms_mode(cls, rank, ranks, world_size, input1):
        """测试CCU_MS模式 (mode=5)"""
        cls._test_expansion_mode_config(rank, ranks, world_size, input1, 5)

    @classmethod
    def _test_ccu_sched_mode(cls, rank, ranks, world_size, input1):
        """测试CCU_SCHED模式 (mode=6)"""
        cls._test_expansion_mode_config(rank, ranks, world_size, input1, 6)

    @classmethod
    def _test_default_mode(cls, rank, ranks, world_size, input1):
        """测试默认模式 (mode=0)"""
        cls._test_expansion_mode_config(rank, ranks, world_size, input1, 0)

    def _test_multiprocess(self, f, input1, world_size):
        ctx = mp.get_context('spawn')
        ps = []
        ranks = range(world_size)
        
        for rank in ranks:
            p = ctx.Process(target=f, args=(rank, ranks, world_size, input1.cpu()))
            p.start()
            ps.append(p)

        for p in ps:
            p.join()

        for p in ps:
            self.assertEqual(p.exitcode, 0)

    @skipIfUnsupportMultiNPU(2)
    def test_ccu_ms_mode(self):
        """测试CCU_MS模式配置"""
        shape = [np.int32, 0, [2, 3, 16]]
        exp_input, input1 = create_common_tensor(shape, -10, 10)
        self._test_multiprocess(HCCLOpExpansionModeTest._test_ccu_ms_mode, input1, 2)

    @skipIfUnsupportMultiNPU(2)
    def test_ccu_sched_mode(self):
        """测试CCU_SCHED模式配置"""
        shape = [np.int32, 0, [2, 3, 16]]
        exp_input, input1 = create_common_tensor(shape, -10, 10)
        self._test_multiprocess(HCCLOpExpansionModeTest._test_ccu_sched_mode, input1, 2)

    @skipIfUnsupportMultiNPU(2)
    def test_default_mode(self):
        """测试默认模式配置"""
        shape = [np.int32, 0, [2, 3, 16]]
        exp_input, input1 = create_common_tensor(shape, -10, 10)
        self._test_multiprocess(HCCLOpExpansionModeTest._test_default_mode, input1, 2)


if __name__ == '__main__':
    run_tests()
