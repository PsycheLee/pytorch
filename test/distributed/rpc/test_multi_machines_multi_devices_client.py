import os
import torch
from torch import multiprocessing as mp
import torch.distributed.rpc as rpc
import torch_npu
from torch_npu.distributed.rpc.options import NPUTensorPipeRpcBackendOptions
from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU
from torch_npu.testing.testcase import TestCase, run_tests


class TestRpc(TestCase):
    world_size = 4
    local_size = 2
    test_case_num = 7

    @classmethod
    def worker_loop(cls, process_id, world_size):
        npu_id_ = f'npu:{process_id}'
        worker_name_ = f'worker{process_id}'
        torch.npu.set_device(npu_id_)
        rpc.init_rpc(worker_name_, rank=process_id, world_size=world_size,
                     backend=rpc.backend_registry.BackendType.NPU_TENSORPIPE)
        rpc.shutdown()

    @classmethod
    def echo(cls, input1, input2):
        return (input1, input2)

    def _test_case(self):
        os.environ['GLOO_SOCKET_IFNAME'] = 'enp189s0f0'
        os.environ['TP_SOCKET_IFNAME'] = 'enp189s0f0'
        os.environ['HCCL_SOCKET_IFNAME'] = 'enp189s0f0'
        os.environ['MASTER_ADDR'] = '90.90.85.191'
        os.environ['MASTER_PORT'] = '29501'

        ctx = mp.get_context('spawn')
        ps = []
        for i in range(self.local_size, self.world_size):
            p = ctx.Process(target=TestRpc.worker_loop, args=(i, self.world_size))
            p.start()
            ps.append(p)

        for p in ps:
            p.join()

    @skipIfUnsupportMultiNPU(2)
    def test_spawn_subprocess(self):
        for _ in range(self.test_case_num):
            self._test_case()


if __name__ == '__main__':
    run_tests()
