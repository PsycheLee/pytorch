import os
import time
import warnings
import torch
import torch.distributed as dist
from torch import multiprocessing as mp
import torch.distributed.rpc as rpc
import torch_npu
from torch_npu.distributed.rpc.options import NPUTensorPipeRpcBackendOptions
from torch_npu.testing.common_utils import skipIfUnsupportMultiNPU
from torch_npu.testing.testcase import TestCase, run_tests


class TestRpc(TestCase):
    world_size_2p = 2
    world_size_3p = 3

    def setUp(self):
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = '29501'

    @classmethod
    @rpc.functions.async_execution
    def async_add_chained(cls, to, x, y, z):
        # This function runs on "worker1" and returns immediately when
        # the callback is installed through the `then(cb)` API. In the
        # mean time, the `rpc_async` to "worker2" can run concurrently.
        # When the return value of that `rpc_async` arrives at
        # "worker1", "worker1" will run the lambda function accordingly
        # and set the value for the previously returned `Future`, which
        # will then trigger RPC to send the result back to "worker0".
        return rpc.rpc_async(to, torch.add, args=(x, y)).then(
            lambda fut: fut.wait() + z
        )

    @classmethod
    def set_options(cls):
        options = NPUTensorPipeRpcBackendOptions(num_worker_threads=8, device_maps={'worker1': {'npu:0': 'npu:1'}})
        options.rpc_timeout = 60
        options.num_worker_threads = 16
        options.set_devices(['npu:0'])
        return options

    @classmethod
    def init_worker_info(cls, npu_id, worker_id):
        npu_id_ = f'npu:{npu_id}'
        worker_name_ = f'worker{worker_id}'
        torch.npu.set_device(npu_id_)
        warnings.filterwarnings('ignore', category=UserWarning)
        return npu_id_, worker_name_

    @classmethod
    def _test_async_call_for_cpu(cls, npu_id, worker_id, rank_id, inputs, world_size, c2p):
        npu_id_, worker_name_ = TestRpc.init_worker_info(npu_id, worker_id)
        if rank_id == 0:
            options = TestRpc.set_options()
            rpc.init_rpc(worker_name_, rank=rank_id, world_size=world_size,
                         backend=rpc.backend_registry.BackendType.NPU_TENSORPIPE, rpc_backend_options=options)

            start = time.time()
            fut = rpc.rpc_async('worker1', torch.add, args=(inputs[0], inputs[1]))
            rets = fut.wait()
            print('test_async_call_for_cpu cost:', time.time() - start, 's')
            c2p.put((rets, torch.add(inputs[0], inputs[1])))
        else:
            rpc.init_rpc(worker_name_, rank=rank_id, world_size=world_size,
                         backend=rpc.backend_registry.BackendType.NPU_TENSORPIPE)
        rpc.shutdown()

    @classmethod
    def _test_sync_call_for_cpu(cls, npu_id, worker_id, rank_id, inputs, world_size, c2p):
        npu_id_, worker_name_ = TestRpc.init_worker_info(npu_id, worker_id)
        if rank_id == 0:
            options = TestRpc.set_options()
            rpc.init_rpc(worker_name_, rank=rank_id, world_size=world_size,
                         backend=rpc.backend_registry.BackendType.NPU_TENSORPIPE, rpc_backend_options=options)

            start = time.time()
            rets = rpc.rpc_sync('worker1', torch.add, args=(inputs[0], inputs[1]))
            print('test_sync_call_for_cpu cost:', time.time() - start, 's')
            c2p.put((rets, torch.add(inputs[0], inputs[1])))
        else:
            rpc.init_rpc(worker_name_, rank=rank_id, world_size=world_size,
                         backend=rpc.backend_registry.BackendType.NPU_TENSORPIPE)
        rpc.shutdown()

    @classmethod
    def _test_async_call_for_npu(cls, npu_id, worker_id, rank_id, inputs, world_size, c2p):
        npu_id_, worker_name_ = TestRpc.init_worker_info(npu_id, worker_id)
        if rank_id == 0:
            options = TestRpc.set_options()
            rpc.init_rpc(worker_name_, rank=rank_id, world_size=world_size,
                         backend=rpc.backend_registry.BackendType.NPU_TENSORPIPE, rpc_backend_options=options)

            start = time.time()
            fut = rpc.rpc_async('worker1', torch.add, args=(inputs[0].npu(), inputs[1].npu()))
            rets = fut.wait()
            print('test_async_call_for_npu cost:', time.time() - start, 's')
            c2p.put((rets.cpu(), torch.add(inputs[0], inputs[1])))
        else:
            rpc.init_rpc(worker_name_, rank=rank_id, world_size=world_size,
                         backend=rpc.backend_registry.BackendType.NPU_TENSORPIPE)
        rpc.shutdown()

    @classmethod
    def _test_sync_call_for_npu(cls, npu_id, worker_id, rank_id, inputs, world_size, c2p):
        npu_id_, worker_name_ = TestRpc.init_worker_info(npu_id, worker_id)
        if rank_id == 0:
            options = TestRpc.set_options()
            rpc.init_rpc(worker_name_, rank=rank_id, world_size=world_size,
                         backend=rpc.backend_registry.BackendType.NPU_TENSORPIPE, rpc_backend_options=options)

            start = time.time()
            rets = rpc.rpc_sync('worker1', torch.add, args=(inputs[0].npu(), inputs[1].npu()))
            print('test_sync_call_for_npu cost:', time.time() - start, 's')
            c2p.put((rets.cpu(), torch.add(inputs[0], inputs[1])))
        else:
            rpc.init_rpc(worker_name_, rank=rank_id, world_size=world_size,
                         backend=rpc.backend_registry.BackendType.NPU_TENSORPIPE)
        rpc.shutdown()

    @classmethod
    def _test_remote_rref(cls, npu_id, worker_id, rank_id, inputs, world_size, c2p):
        npu_id_, worker_name_ = TestRpc.init_worker_info(npu_id, worker_id)
        if rank_id == 0:
            options = TestRpc.set_options()
            options.set_device_map('worker2', {'npu:0': 'npu:2'})
            rpc.init_rpc(worker_name_, rank=rank_id, world_size=world_size,
                         backend=rpc.backend_registry.BackendType.NPU_TENSORPIPE, rpc_backend_options=options)

            start = time.time()
            rref1 = rpc.remote('worker1', torch.add, args=(inputs[0].npu(), inputs[1]))
            rref2 = rpc.remote('worker2', torch.add, args=(inputs[0].npu(), inputs[2]))
            rref = rref1.to_here() + rref2.to_here()
            print('test_remote_rref cost:', time.time() - start, 's')
            c2p.put((rref.cpu(), torch.add(torch.add(inputs[0], inputs[1]), torch.add(inputs[0], inputs[2]))))
        else:
            rpc.init_rpc(worker_name_, rank=rank_id, world_size=world_size,
                         backend=rpc.backend_registry.BackendType.NPU_TENSORPIPE)
        rpc.shutdown()

    @classmethod
    def _test_async_execution(cls, npu_id, worker_id, rank_id, inputs, world_size, c2p):
        npu_id_, worker_name_ = TestRpc.init_worker_info(npu_id, worker_id)
        if rank_id == 0:
            options = TestRpc.set_options()
            options.set_device_map('worker2', {'npu:0': 'npu:2'})
            rpc.init_rpc(worker_name_, rank=rank_id, world_size=world_size,
                         backend=rpc.backend_registry.BackendType.NPU_TENSORPIPE, rpc_backend_options=options)

            start = time.time()
            ret = rpc.rpc_sync('worker1', TestRpc.async_add_chained,
                               args=('worker2', inputs[0].npu(), inputs[1], inputs[2]))
            print('test_async_execution cost:', time.time() - start, 's')
            c2p.put((ret.cpu(), torch.add(inputs[0], torch.add(inputs[1], inputs[2]))))
        elif rank_id == 1:
            options = NPUTensorPipeRpcBackendOptions(num_worker_threads=8, device_maps={'worker2': {'npu:1': 'npu:2'}})
            rpc.init_rpc(worker_name_, rank=rank_id, world_size=world_size,
                         backend=rpc.backend_registry.BackendType.NPU_TENSORPIPE, rpc_backend_options=options)
        else:
            rpc.init_rpc(worker_name_, rank=rank_id, world_size=world_size,
                         backend=rpc.backend_registry.BackendType.NPU_TENSORPIPE)
        rpc.shutdown()

    @classmethod
    def _test_get_worker_info(cls, npu_id, worker_id, rank_id, inputs, world_size, c2p):
        npu_id_, worker_name_ = TestRpc.init_worker_info(npu_id, worker_id)
        if rank_id == 0:
            options = TestRpc.set_options()
            rpc.init_rpc(worker_name_, rank=rank_id, world_size=world_size,
                         backend=rpc.backend_registry.BackendType.NPU_TENSORPIPE, rpc_backend_options=options)

            start = time.time()
            worker_info = rpc.get_worker_info(worker_name_)
            print('test_get_worker_info cost:', time.time() - start, 's')
        else:
            rpc.init_rpc(worker_name_, rank=rank_id, world_size=world_size,
                         backend=rpc.backend_registry.BackendType.NPU_TENSORPIPE)
        rpc.shutdown()

    def _test_multiprocess(self, f, inputs, world_size):
        ctx = mp.get_context('spawn')
        ps = []
        c2p = ctx.Queue(1)
        for i in range(world_size):
            p = ctx.Process(target=f, args=(i, i, i, inputs, world_size, c2p))
            p.start()
            ps.append(p)

        if len(inputs) != 0:
            result, expect = c2p.get()
            msg = f'Expect:{expect},but actual is {result}'
            self.assertEqual(expect, result, message=msg)

        for p in ps:
            p.join()

    @skipIfUnsupportMultiNPU(2)
    def test_async_call_for_cpu(self):
        inputs = [torch.rand(128).cpu(), torch.rand(128).cpu()]
        self._test_multiprocess(TestRpc._test_async_call_for_cpu, inputs, self.world_size_2p)

    @skipIfUnsupportMultiNPU(2)
    def test_sync_call_for_cpu(self):
        inputs = [torch.rand(128).cpu(), torch.rand(128).cpu()]
        self._test_multiprocess(TestRpc._test_sync_call_for_cpu, inputs, self.world_size_2p)

    @skipIfUnsupportMultiNPU(2)
    def test_async_call_for_npu(self):
        inputs = [torch.rand(128), torch.rand(128)]
        self._test_multiprocess(TestRpc._test_async_call_for_npu, inputs, self.world_size_2p)

    @skipIfUnsupportMultiNPU(2)
    def test_sync_call_for_npu(self):
        inputs = [torch.rand(128), torch.rand(128)]
        self._test_multiprocess(TestRpc._test_sync_call_for_npu, inputs, self.world_size_2p)

    @skipIfUnsupportMultiNPU(3)
    def test_remote_rref(self):
        inputs = [torch.rand(2), 3, 1]
        self._test_multiprocess(TestRpc._test_remote_rref, inputs, self.world_size_3p)

    @skipIfUnsupportMultiNPU(3)
    def test_async_execution(self):
        inputs = [torch.tensor([1, 2, 3]), 1, 1]
        self._test_multiprocess(TestRpc._test_async_execution, inputs, self.world_size_3p)

    @skipIfUnsupportMultiNPU(3)
    def test_sync_call_for_npu(self):
        self._test_multiprocess(TestRpc._test_get_worker_info, [], self.world_size_3p)


if __name__ == '__main__':
    run_tests()
