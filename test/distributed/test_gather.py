import os
import tempfile
import socket
from random import randint
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU
from torch.testing._internal.common_utils import find_free_port


class HcclGatherTest(TestCase):
    _UINT_DTYPES = (torch.uint16, torch.uint32, torch.uint64)

    @staticmethod
    def _ports_available(base_port, count):
        sockets = []
        try:
            for port in range(base_port, base_port + count):
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("0.0.0.0", port))
                sockets.append(sock)
            return True
        except OSError:
            return False
        finally:
            for sock in sockets:
                sock.close()

    @classmethod
    def _find_free_port_range(cls, count=16, start=20000, end=60000, attempts=100):
        upper = end - count
        if upper <= start:
            return int(find_free_port())
        for _ in range(attempts):
            base_port = randint(start, upper)
            if cls._ports_available(base_port, count):
                return base_port
        return int(find_free_port())

    @staticmethod
    def _set_spawn_env():
        cleanup = {}
        def set_if_absent(key, value):
            if key not in os.environ:
                cleanup[key] = None
                os.environ[key] = value

        init_method = os.environ.get("INIT_METHOD", "env://")
        if init_method == "env://":
            set_if_absent('MASTER_ADDR', '127.0.0.1')
            set_if_absent('MASTER_PORT', str(find_free_port()))
        elif init_method.startswith("file://"):
            cleanup["INIT_METHOD"] = init_method
            init_path = init_method[len("file://"):]
            init_dir = os.path.dirname(init_path) if init_path else None
            with tempfile.NamedTemporaryFile(prefix="shared_init_file_", dir=init_dir, delete=False) as tmp_file:
                os.environ["INIT_METHOD"] = f"file://{tmp_file.name}"

        if "HCCL_IF_BASE_PORT" not in os.environ:
            cleanup["HCCL_IF_BASE_PORT"] = None
            os.environ["HCCL_IF_BASE_PORT"] = str(
                HcclGatherTest._find_free_port_range()
            )
        return cleanup

    @staticmethod
    def _restore_spawn_env(cleanup):
        for key, old_value in cleanup.items():
            if old_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_value

    @classmethod
    def _init_dist_hccl(cls, rank, world_size):
        os.environ['HCCL_WHITELIST_DISABLE'] = '1'
        init_method = os.environ.get("INIT_METHOD", "env://")
        torch_npu.npu.set_device(rank)
        if init_method == "env://":
            dist.init_process_group(backend='hccl', world_size=world_size, rank=rank)
        else:
            dist.init_process_group(
                backend='hccl',
                world_size=world_size,
                rank=rank,
                init_method=init_method,
            )
        return dist

    def _is_uint_tensor(self, value):
        if not isinstance(value, torch.Tensor):
            return False
        return value.dtype in self._UINT_DTYPES

    def _use_uint_compare(self, left, right):
        return self._is_uint_tensor(left) or self._is_uint_tensor(right)

    def _assert_tensor_equal(self, output, expected, message):
        if self._use_uint_compare(output, expected):
            self.assertTrue(torch.equal(output, expected), message)
            return
        self.assertEqual(output, expected, message)

    def _assert_tensor_list_equal(self, output, expected, message):
        self.assertEqual(len(output), len(expected), message)
        for out_item, exp_item in zip(output, expected):
            self._assert_tensor_equal(out_item, exp_item, message)

    @classmethod
    def _test_gather(cls, test_data, world_size, init_pg, c2p, p2c):
        rank, input1, output1 = test_data
        pg = init_pg(rank, world_size)
        dst = 0
        input1 = input1.npu()
        output1 = [i.npu() for i in output1]
        if rank == dst:
            pg.gather(input1, output1, dst=dst)
        else:
            pg.gather(input1, [], dst=dst)
        if rank == 0:
            c2p.put((rank, dst, [t.cpu() for t in output1]))
        else:
            c2p.put((rank, dst, []))
        p2c.get()

    @classmethod
    def _test_gather_object(cls, test_data, world_size, init_pg, c2p, p2c):
        rank, input1, output1 = test_data
        pg = init_pg(rank, world_size)
        dst = 0
        output1 = [i for i in output1]
        if rank == dst:
            pg.gather_object(input1, output1, dst=dst)
        else:
            pg.gather_object(input1, [], dst=dst)
        if rank == 0:
            c2p.put((rank, dst, [t.cpu() for t in output1]))
        else:
            c2p.put((rank, dst, []))
        p2c.get()


    def _test_multiprocess(self, f, init_pg, proc_data, world_size):
        cleanup = self._set_spawn_env()
        input1, output1, expected = proc_data
        ctx = mp.get_context('spawn')
        c2p = ctx.Queue(world_size)
        p2c = ctx.Queue(world_size)
        ps = []
        for i in range(world_size):
            p = ctx.Process(
                target=f,
                args=((i, input1, output1), world_size, init_pg, c2p, p2c))
            p.start()
            ps.append(p)

        for _ in range(world_size):
            rank, dst, output = c2p.get()
            if rank == 0:
                for i, j in zip(output, expected):
                    self.assertEqual(i, j,
                                     ("rank {} Expect receive tensor {} but got {}.").format(rank, expected, output))

        for _ in range(world_size):
            p2c.put(0)

        for p in ps:
            p.join()
        self._restore_spawn_env(cleanup)
        if old_init_method is not None:
            os.environ["INIT_METHOD"] = old_init_method

    @skipIfUnsupportMultiNPU(2)
    def test_gather_dist(self):
        ranks = [2]
        dtypes = [torch.float32, torch.float16, torch.int32, torch.uint8, torch.uint16, torch.uint32, torch.uint64]
        for rank in ranks:
            for _dtype in dtypes:
                _input = torch.tensor([rank], dtype=_dtype)
                _output = [torch.empty([1], dtype=_dtype) for _ in range(rank)]
                _expected = [torch.tensor([rank], dtype=_dtype) for _ in range(rank)]
                proc_data = (_input, _output, _expected)
                self._test_multiprocess(HcclGatherTest._test_gather,
                                        HcclGatherTest._init_dist_hccl, proc_data, rank)

    @skipIfUnsupportMultiNPU(2)
    def test_gather_object_dist(self):
        ranks = [2]
        dtypes = [torch.float32, torch.float16, torch.int32, torch.uint8, torch.uint16, torch.uint32, torch.uint64]
        for rank in ranks:
            for _dtype in dtypes:
                _input = torch.tensor([rank], dtype=_dtype)
                _output = [torch.empty([1], dtype=_dtype) for _ in range(rank)]
                _expected = [torch.tensor([rank], dtype=_dtype) for _ in range(rank)]
                proc_data = (_input, _output, _expected)
                self._test_multiprocess(HcclGatherTest._test_gather_object,
                                        HcclGatherTest._init_dist_hccl, proc_data, rank)


if __name__ == '__main__':
    run_tests()
