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
        # 申请一个64M的tensor, 会预选绑定80M物理内存
        memory_64m = torch.ones([1024, 1024, 16]).pin_memory()
        # 实际分配的内存是申请大小 = 512 * (size + 32 + 512 - 1) / 512
        self.assertEqual(torch_npu.npu.host_memory_allocated(), 64 * 1024 * 1024 + 512)
        self.assertEqual(torch_npu.npu.host_memory_reserved(), 80 * 1024 * 1024)
        # 释放64M内存，内存归还内存池，物理内存不变，使用量为0
        memory_64m = None
        self.assertEqual(torch_npu.npu.host_memory_reserved(), 80 * 1024 * 1024)
        self.assertEqual(torch_npu.npu.host_memory_allocated(), 0)
        # 再次申请4M/8M/16M大小的内存后，总的预留内存应该不变
        memory_4m = torch.ones([1024, 1024, 1]).pin_memory()
        memory_8m = torch.ones([1024, 1024, 2]).pin_memory()
        memory_16m = torch.ones([1024, 1024, 4]).pin_memory()
        self.assertEqual(torch_npu.npu.host_memory_reserved(), 80 * 1024 * 1024)
        # 内存块归还内存池, 病执行host_empty_cache释放所有物理内存
        memory_4m = None
        memory_8m = None
        memory_16m = None
        torch_npu.npu.host_empty_cache()
        self.assertEqual(torch_npu.npu.host_memory_allocated(), 0)
        self.assertEqual(torch_npu.npu.host_memory_reserved(), 0)


    def test_allocate_with_block_merge(self):
        # 先申请两个内存空间为40M的内存释放掉，实际分配的物理内存应该为100M
        memory_40m1 = torch.ones([1024, 1024, 10]).pin_memory()
        memory_40m2 = torch.ones([1024, 1024, 10]).pin_memory()
        memory_40m1 = None
        memory_40m2 = None
        self.assertEqual(torch_npu.npu.host_memory_reserved(), 100 * 1024 * 1024)
        # 再申请一个64M的tensor, 不会再申请物理内存
        memory_64m = torch.ones([1024, 1024, 16]).pin_memory()
        self.assertEqual(torch_npu.npu.host_memory_reserved(), 100 * 1024 * 1024)
        self.assertEqual(torch_npu.npu.host_memory_allocated(), 64 * 1024 * 1024 + 512)
        # 释放空闲block的物理内存, 应该只能释放20M，已分配内存不变
        torch_npu.npu.host_empty_cache()
        self.assertEqual(torch_npu.npu.host_memory_allocated(), 64 * 1024 * 1024 + 512)
        self.assertEqual(torch_npu.npu.host_memory_reserved(), 80 * 1024 * 1024)
        # 释放所有内存
        memory_64m = None
        torch_npu.npu.host_empty_cache()




if __name__ == '__main__':
    run_tests()