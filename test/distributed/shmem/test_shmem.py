import os
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch.testing._internal.common_distributed import MultiProcContinousTest
from torch.testing._internal.common_utils import instantiate_parametrized_tests
import torch_npu
from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU


# So that tests are written in device-agnostic way
device_type = "npu"
device_module = torch.get_device_module(device_type)


@instantiate_parametrized_tests
class NPUSHMEMSymmetricMemoryTest(MultiProcContinuousTest):
    world_size = 2

    @classmethod
    def backend_str(cls) -> str:
        # Testing with HCCL backend
        return "hccl"

    @classmethod
    def setUpClass(cls):
        """
        Class-scope test fixture. Run once for entire test class, before any test starts.
        Set up the device.
        """
        super().setUpClass()
        dev_id = cls.rank % torch.npu.device_count()
        cls.device = torch.device(f"npu:{dev_id}")

    def _init_device(self) -> None:
        device_module.set_device(self.device)
        torch.empty(1, device=self.device)

    @property
    def device(self) -> torch.device:
        return torch.device(device_type, self.rank)

    @skipIfUnsupportMultiNPU(2)
    def test_alloc(self) -> None:
        self._init_device()

        group_name = dist.group.WORLD.group_name
        symm_mem.enable_symm_mem_for_group(group_name)

        dtype = torch.float
        numel = 1024

        def foo():
            inp = symm_mem.empty(numel, dtype=dtype, device=self.device)
            symm_mem.rendezvous(inp, group=group_name)

        foo()

        out = symm_mem.empty(numel, dtype=dtype, device=self.device)
        symm_mem.rendezvous(out, group=group_name)

    @skipIfUnsupportMultiNPU(2)
    def test_alloc_free(self) -> None:
        self._init_device()

        group_name = dist.group.WORLD.group_name
        symm_mem.enable_symm_mem_for_group(group_name)

        dtype = torch.float
        numel = 1024

        out = symm_mem.empty(numel, dtype=dtype, device=self.device)
        symm_mem.rendezvous(out, group=group_name)
        del out

    @skipIfUnsupportMultiNPU(2)
    def test_shmem_copy(self) -> None:
        self._init_device()

        group_name = dist.group.WORLD.group_name
        symm_mem.enable_symm_mem_for_group(group_name)

        dtype = torch.float
        shape = (512, 512)

        tensor = torch.randn(shape, dtype=dtype, device=self.device)

        shmem_tensor = symm_mem.empty(shape, dtype=dtype, device=self.device)
        shmem_tensor.copy_(tensor)
        self.assertEqual(shmem_tensor, tensor)

    @skipIfUnsupportMultiNPU(2)
    def test_shmem_matmul(self) -> None:
        self._init_device()

        group_name = dist.group.WORLD.group_name
        symm_mem.enable_symm_mem_for_group(group_name)

        dtype = torch.float
        shape = (512, 512)

        tensor = torch.randn(shape, dtype=dtype, device=self.device)
        tensor1 = torch.randn(shape, dtype=dtype, device=self.device)

        matmul = torch.matmul(tensor, tensor1)

        shmem_tensor = symm_mem.empty(shape, dtype=dtype, device=self.device)
        shmem_tensor.copy_(tensor)

        shmem_matmul = torch.matmul(shmem_tensor, tensor1)
        self.assertEqual(shmem_matmul, matmul)

    @skipIfUnsupportMultiNPU(2)
    def test_shmem_matmul1(self) -> None:
        self._init_device()

        group_name = dist.group.WORLD.group_name
        symm_mem.enable_symm_mem_for_group(group_name)

        dtype = torch.float
        shape = (512, 512)

        tensor = torch.randn(shape, dtype=dtype, device=self.device)
        tensor1 = torch.randn(shape, dtype=dtype, device=self.device)

        matmul = torch.matmul(tensor, tensor1)

        shmem_tensor = symm_mem.empty(shape, dtype=dtype, device=self.device)
        shmem_tensor.copy_(tensor)
        shmem_tensor1 = symm_mem.empty(shape, dtype=dtype, device=self.device)
        shmem_tensor1.copy_(tensor1)

        shmem_matmul = torch.matmul(shmem_tensor, shmem_tensor1)
        self.assertEqual(shmem_matmul, matmul)

    @skipIfUnsupportMultiNPU(2)
    def test_nvshmem_put_get(self) -> None:
        self._init_device()
        group_name = dist.group.WORLD.group_name
        symm_mem.enable_symm_mem_for_group(group_name)

        dtype = torch.float
        numel = 128
        tensor = symm_mem.empty(numel, dtype=dtype, device=self.device)
        tensor.fill_(self.rank)
        dist.barrier()

        world_size = self.world_size
        peer_next = (self.rank + 1) % world_size
        peer_prev = (self.rank - 1 + world_size) % world_size

        # put: write local payload into next peer's symmetric buffer
        torch.ops.symm_mem.nvshmem_put(tensor, peer_next)
        torch.npu.synchronize()
        dist.barrier()
        expected = torch.full((numel,), float(peer_prev), dtype=dtype, device=self.device)
        self.assertEqual(tensor, expected)

        # reset then get: pull from next peer's symmetric buffer
        tensor.fill_(self.rank)
        dist.barrier()
        torch.ops.symm_mem.nvshmem_get(tensor, peer_next)
        torch.npu.synchronize()
        dist.barrier()
        expected = torch.full((numel,), float(peer_next), dtype=dtype, device=self.device)
        self.assertEqual(tensor, expected)

    @skipIfUnsupportMultiNPU(2)
    def test_nvshmem_broadcast(self) -> None:
        self._init_device()
        group_name = dist.group.WORLD.group_name
        symm_mem.enable_symm_mem_for_group(group_name)

        dtype = torch.float
        numel = 128
        root = 0
        tensor = symm_mem.empty(numel, dtype=dtype, device=self.device)
        tensor.fill_(self.rank + 10)
        dist.barrier()

        torch.ops.symm_mem.nvshmem_broadcast(tensor, root, group_name)
        torch.npu.synchronize()
        dist.barrier()
        expected = torch.full((numel,), float(root + 10), dtype=dtype, device=self.device)
        self.assertEqual(tensor, expected)

    @skipIfUnsupportMultiNPU(2)
    def test_nvshmem_all_to_all(self) -> None:
        self._init_device()
        group_name = dist.group.WORLD.group_name
        symm_mem.enable_symm_mem_for_group(group_name)

        dtype = torch.float
        world_size = self.world_size
        numel_per_peer = 32
        input_chunks = [
            torch.full(
                (numel_per_peer,),
                float(self.rank * 10 + peer),
                dtype=dtype,
                device=self.device,
            )
            for peer in range(world_size)
        ]
        inp = torch.cat(input_chunks, dim=0).contiguous()
        out = symm_mem.empty(inp.numel(), dtype=dtype, device=self.device)
        dist.barrier()

        torch.ops.symm_mem.nvshmem_all_to_all(inp, out, group_name)
        torch.npu.synchronize()
        dist.barrier()

        expected_chunks = [
            torch.full(
                (numel_per_peer,),
                float(peer * 10 + self.rank),
                dtype=dtype,
                device=self.device,
            )
            for peer in range(world_size)
        ]
        expected = torch.cat(expected_chunks, dim=0)
        self.assertEqual(out, expected)


if __name__ == "__main__":
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'
    rank = int(os.getenv("RANK", -1))
    world_size = int(os.getenv("WORLD_SIZE", 2))

    if rank != -1:
        # Launched with torchrun or other multi-proc launchers. Directly run the test.
        NPUSHMEMSymmetricMemoryTest.run_rank(rank, world_size)
    else:
        # Launched as a single process. Spawn subprocess to run the tests.
        # Also need a rendezvous file for `init_process_group` purpose.
        torch.multiprocessing.spawn(
            NPUSHMEMSymmetricMemoryTest.run_rank,
            nprocs=world_size,
            args=(world_size,),
        )
