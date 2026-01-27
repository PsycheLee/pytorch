import unittest
import os
import tempfile
import signal
import time
from random import randint

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu

import torch_npu.distributed
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor
from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU


class HcclAllGatherTestBase(TestCase):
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
        HcclAllGatherTestBase._ensure_port_free(29500)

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

    def _assert_output_equal(self, output, expected, message):
        if isinstance(output, torch.Tensor) and isinstance(expected, torch.Tensor):
            self._assert_tensor_equal(output, expected, message)
            return

        if isinstance(output, list) and isinstance(expected, list):
            self.assertEqual(len(output), len(expected), message)
            for out_item, exp_item in zip(output, expected):
                self._assert_tensor_equal(out_item, exp_item, message)
            return

        self.assertEqual(output, expected, message)

    def _test_multiprocess(self, f, init_pg, expected, input1, world_size):
        cleanup = self._set_spawn_env()
        ctx = mp.get_context('spawn')
        c2p = ctx.Queue(world_size)
        p2c = ctx.Queue(world_size)
        ps = []

        for i in range(world_size):
            p = ctx.Process(
                target=f,
                args=(i, input1.cpu(), world_size, init_pg, c2p, p2c))
            p.start()
            ps.append(p)

        for _ in range(world_size):
            rank, output = c2p.get()
            self.assertEqual(output, expected,
                             ("rank {} Expect receive tensor {} but got {}.").format(rank, expected, output))

        for _ in range(world_size):
            p2c.put(0)

        for p in ps:
            p.join()
        self._restore_spawn_env(cleanup)

    def _test_multiprocess_with_error(self, f, init_pg, input1, world_size):
        cleanup = self._set_spawn_env()
        ctx = mp.get_context('spawn')
        ps = []

        for i in range(world_size):
            p = ctx.Process(
                target=f,
                args=(i, input1.cpu(), world_size, init_pg))
            p.start()
            ps.append(p)

        for p in ps:
            p.join()
            self.assertEqual(p.exitcode, 0, "subprocess exit with abnormal code.")
        self._restore_spawn_env(cleanup)

    def _test_multiprocess_with_inputlist(self, f, init_pg, cpu_expected, inputlist, world_size):
        cleanup = self._set_spawn_env()
        ctx = mp.get_context('spawn')
        c2p = ctx.Queue(world_size)
        p2c = ctx.Queue(world_size)
        ps = []

        gather_tensor = list()
        for input_tensor in inputlist:
            gather_tensor.append(torch.empty_like(input_tensor, device="cpu"))
        
        for i in range(world_size):
            p = ctx.Process(
                target=f,
                args=(i, inputlist[i].cpu(), gather_tensor, world_size, init_pg, c2p, p2c))
            p.start()
            ps.append(p)

        for _ in range(world_size):
            rank, output = c2p.get()
            self.assertEqual(output, cpu_expected,
                             ("rank {} Expect receive tensor {} but got {}.").format(rank, cpu_expected, output))

        for _ in range(world_size):
            p2c.put(0)

        for p in ps:
            p.join()
        self._restore_spawn_env(cleanup)

    def _construct_excepted_result(self, inputs, world_size, op=dist.all_gather):
        if op == dist.all_gather:
            return [inputs.cpu()] * world_size
        elif op == dist._all_gather_base:
            return torch.cat((inputs.cpu(), inputs.cpu()))
        elif op == dist.all_gather_into_tensor:
            return torch.cat((inputs.cpu(), inputs.cpu()))
        elif op == torch_npu.distributed.all_gather_into_tensor_uneven:
            return torch.cat((inputs.cpu(), inputs.cpu()))
        else:
            raise ValueError("Unsupported op `{}`" % (str(op)))


class HcclAllGatherTest(HcclAllGatherTestBase):

    @classmethod
    def _test_all_gather(cls, rank, input1, world_size, init_pg, c2p, p2c):
        pg = init_pg(rank, world_size)
        input1 = input1.npu()
        gather_tensor = [torch.empty_like(input1) for _ in range(world_size)]
        pg.all_gather(gather_tensor, input1)
        c2p.put((rank, [tensor.cpu() for tensor in gather_tensor]))
        pg.barrier()
        p2c.get()

    @classmethod
    def _test_all_gather_with_input_internal_format_and_offset(cls, rank, input1, world_size, init_pg):
        torch_npu.npu.config.allow_internal_format = True
        pg = init_pg(rank, world_size)
        first_dim = input1.shape[0]
        other_dims = input1.shape[1:]
        input1 = input1.repeat(2, *[1 for i in other_dims]).npu()
        input1 = torch_npu.npu_format_cast(input1, 29)[first_dim:]
        gather_tensor = [torch.empty_like(input1) for _ in range(world_size)]
        test_case = TestCase()
        error_expect = "For a tensor of internal format, it's storage_offset must be 0"
        with test_case.assertRaisesRegex(RuntimeError, error_expect):
            pg.all_gather(gather_tensor, input1)

    @classmethod
    def _test_all_gather_with_output_internal_format_and_offset(cls, rank, input1, world_size, init_pg):
        torch_npu.npu.config.allow_internal_format = True
        pg = init_pg(rank, world_size)
        first_dim = input1.shape[0]
        other_dims = input1.shape[1:]
        input1 = input1.npu()
        gather_tensor = [torch.empty(2 * first_dim, *other_dims).npu().to(input1.dtype) for _ in range(world_size)]
        gather_tensor = [torch_npu.npu_format_cast(i, 29)[first_dim:] for i in gather_tensor]
        test_case = TestCase()
        error_expect = "For a tensor of internal format, it's storage_offset must be 0"
        with test_case.assertRaisesRegex(RuntimeError, error_expect):
            pg.all_gather(gather_tensor, input1)

    @classmethod
    def _test_all_gather_different_shape(cls, rank, input1, gather_tensor, world_size, init_pg, c2p, p2c):
        pg = init_pg(rank, world_size)
        input1 = input1.npu()
        gather_tensor = [tensor.npu() for tensor in gather_tensor]
        pg.all_gather(gather_tensor, input1)
        c2p.put((rank, [tensor.cpu() for tensor in gather_tensor]))
        pg.barrier()
        p2c.get()

    @skipIfUnsupportMultiNPU(2)
    def test_all_gather_dist(self):
        ranks = [2]
        dtype_list = [np.float32, np.float16, np.int32, np.int8, np.bool_]
        format_list = [0, 2, 3, 29]
        shape_format = [
            [i, j, [4, 9]] for i in dtype_list for j in format_list] + \
            [[i, j, [8]] for i in dtype_list for j in format_list]
        for world_size in ranks:
            for shape in shape_format:
                if shape[0] == np.int8:
                    shape[1] = 0
                if shape[0] == np.bool_:
                    continue
                _, input1 = create_common_tensor(shape, -10, 10)
                expected = self._construct_excepted_result(input1, world_size)
                self._test_multiprocess(HcclAllGatherTest._test_all_gather,
                                        HcclAllGatherTest._init_dist_hccl, expected, input1, world_size)

    @skipIfUnsupportMultiNPU(2)
    def test_all_gather_uint_dist(self):
        ranks = [2]
        dtype_list = [np.uint16, np.uint32, np.uint64]
        shape_format = [
            [i, -1, [4, 9]] for i in dtype_list] + \
            [[i, -1, [8]] for i in dtype_list]
        for world_size in ranks:
            for shape in shape_format:
                _, input1 = create_common_tensor(shape, 0, 10)
                expected = self._construct_excepted_result(input1, world_size)
                self._test_multiprocess(HcclAllGatherTest._test_all_gather,
                                        HcclAllGatherTest._init_dist_hccl, expected, input1, world_size)

    @skipIfUnsupportMultiNPU(2)
    def test_all_gather_dist_different_shape(self):
        ranks = [2]
        format_list = [0, 2, 3, 29]

        def get_random_input(dim=1, max_value=20):
            shape_list = list()
            for _ in range(dim):
                shape_list.append(randint(1, max_value))
            return create_common_tensor([np.float32, format_list[randint(0, 3)], shape_list], -10, 10)
        
        for world_size in ranks:
            cpu_excepted_result = list()
            npu_excepted_result = list()
            for _ in range(world_size):
                cpu_input, npu_input = get_random_input(randint(1, 5))
                cpu_excepted_result.append(cpu_input)
                npu_excepted_result.append(npu_input)
            self._test_multiprocess_with_inputlist(HcclAllGatherTest._test_all_gather_different_shape,
                                                   HcclAllGatherTest._init_dist_hccl, cpu_excepted_result, npu_excepted_result, world_size)

    @skipIfUnsupportMultiNPU(2)
    def test_all_gather_with_input_internal_format_and_offset(self):
        ranks = [2]
        shape_format = [[np.float32, 2, [16, 16]]]
        for world_size in ranks:
            for shape in shape_format:
                _, input1 = create_common_tensor(shape, -10, 10)
                self._test_multiprocess_with_error(HcclAllGatherTest._test_all_gather_with_input_internal_format_and_offset,
                                                   HcclAllGatherTest._init_dist_hccl, input1, world_size)

    @skipIfUnsupportMultiNPU(2)
    def test_all_gather_with_output_internal_format_and_offset(self):
        ranks = [2]
        shape_format = [[np.float32, 2, [31, 31]]]
        for world_size in ranks:
            for shape in shape_format:
                _, input1 = create_common_tensor(shape, -10, 10)
                self._test_multiprocess_with_error(HcclAllGatherTest._test_all_gather_with_output_internal_format_and_offset,
                                                   HcclAllGatherTest._init_dist_hccl, input1, world_size)

if __name__ == '__main__':
    run_tests()
