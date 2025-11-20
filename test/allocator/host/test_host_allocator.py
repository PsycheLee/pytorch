import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
import os


element_size = torch.tensor([]).element_size()
class TestHostCachingAllocator(TestCase):

    @classmethod
    def setUpClass(cls):
        os.environ['PYTORCH_NPU_ALLOC_CONF'] = 'host_expandable_segments:True'

    
    def test_allocate_with_block_cut(self):
        cpus = []
        for i in range(10):
            ones_cpu = torch.ones([1024, 1024, 10 + i]).pin_memory()
            ones_cpu = None

            ones_cpu1 = torch.ones([1024, 1024, 1]).pin_memory()
            cpus.append(ones_cpu1)

        self.assertEqual(torch_npu.npu.host_memory_reserved() / (element_size * 1024 * 1024 * 20) < 2, True)
        cpus = None

    
    def test_allocate_with_block_merge(self):
        cpus = []
        for i in range(10):
            ones_cpu = torch.ones([1024, 1024, 10 + i]).pin_memory()
            ones_cpu = None

        for i in range(5):
            ones_cpu1 = torch.ones([1024, 1024, 30 + i]).pin_memory()
            cpus.append(ones_cpu1)

        self.assertEqual(torch_npu.npu.host_memory_reserved() / torch_npu.npu.host_memory_allocated() < 2, True)
        cpus = None


if __name__ == '__main__':
    run_tests()