import os
import tempfile
import signal
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU


class HcclGatherTest(TestCase):
    _UINT_DTYPES = (torch.uint16, torch.uint32, torch.uint64)

    @staticmethod
    def _pid_alive(pid):
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    @staticmethod
    def _find_listen_inodes(port):
        inodes = set()
        for path in ("/proc/net/tcp", "/proc/net/tcp6"):
            try:
                with open(path, "r") as handle:
                    next(handle, None)
                    for line in handle:
                        parts = line.split()
                        if len(parts) < 10:
                            continue
                        local_addr = parts[1]
                        state = parts[3]
                        if state != "0A":
                            continue
                        port_hex = local_addr.split(":")[1]
                        if int(port_hex, 16) == port:
                            inodes.add(parts[9])
            except FileNotFoundError:
                continue
        return inodes

    @classmethod
    def _find_pids_by_inodes(cls, inodes):
        if not inodes:
            return set()
        pids = set()
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            fd_dir = os.path.join("/proc", pid, "fd")
            try:
                for fd in os.listdir(fd_dir):
                    try:
                        target = os.readlink(os.path.join(fd_dir, fd))
                    except FileNotFoundError:
                        continue
                    if target.startswith("socket:[") and target[8:-1] in inodes:
                        pids.add(int(pid))
                        break
            except (FileNotFoundError, PermissionError):
                continue
        return pids

    @classmethod
    def _ensure_port_free(cls, port, timeout=1.0):
        inodes = cls._find_listen_inodes(port)
        pids = cls._find_pids_by_inodes(inodes)
        pids.discard(os.getpid())
        if not pids:
            return
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                continue
        end_time = time.time() + timeout
        while time.time() < end_time:
            if not any(cls._pid_alive(pid) for pid in pids):
                return
            time.sleep(0.05)
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                continue

    @staticmethod
    def _set_spawn_env():
        cleanup = {}

        def set_env(key, value):
            cleanup[key] = os.environ.get(key)
            os.environ[key] = value

        set_env('MASTER_ADDR', '127.0.0.1')
        set_env('MASTER_PORT', '29500')
        HcclGatherTest._ensure_port_free(29500)

        init_method = os.environ.get("INIT_METHOD", "env://")
        if init_method.startswith("file://"):
            cleanup["INIT_METHOD"] = init_method
            init_path = init_method[len("file://"):]
            init_dir = os.path.dirname(init_path) if init_path else None
            with tempfile.NamedTemporaryFile(prefix="shared_init_file_", dir=init_dir, delete=False) as tmp_file:
                os.environ["INIT_METHOD"] = f"file://{tmp_file.name}"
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
        os.environ['MASTER_ADDR'] = '127.0.0.1'
        os.environ['MASTER_PORT'] = '29500'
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
