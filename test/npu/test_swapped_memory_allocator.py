"""
Test cases for NPUSwappedMemoryAllocator and svm_deleter functionality
including async stream synchronization scenarios

To run this test:
1. Build torch_npu: bash ci/build.sh --python=3.10
2. Install: pip install dist/torch_npu-*.whl
3. Run: python test/npu/test_swapped_memory_allocator.py
"""

import unittest
import sys
import gc
import weakref
import threading

import torch
import torch_npu


@unittest.skipIf(not torch.npu.is_available(), "NPU not available")
class TestNPUSwappedMemoryAllocator(unittest.TestCase):

    def setUp(self):
        super().setUp()
        torch.npu.empty_cache()

    def tearDown(self):
        torch.npu.empty_cache()
        super().tearDown()

    def test_01_multiple_allocations_deallocations(self):
        """Test 1: Multiple allocations and deallocations"""
        for iteration in range(5):
            tensors = [torch.randn(1024 * (i + 1), device='npu') for i in range(10)]
            del tensors
            gc.collect()
            torch.npu.empty_cache()

    def test_02_concurrent_allocations(self):
        """Test 2: Concurrent memory allocations from multiple threads"""
        tensors = []
        lock = threading.Lock()
        
        def allocate_and_release(thread_id):
            for i in range(5):
                tensor = torch.randn(512, device='npu')
                with lock:
                    tensors.append(tensor)
        
        threads = [threading.Thread(target=allocate_and_release, args=(tid,)) for tid in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        self.assertEqual(len(tensors), 20)
        
        del tensors
        gc.collect()
        torch.npu.empty_cache()

    def test_03_empty_with_swapped_memory(self):
        """Test 3: Test empty_with_swapped_memory interface"""
        swapped_tensor = torch_npu.empty_with_swapped_memory([12, 12], dtype=torch.float32, device=torch.device("npu:0"))
        
        self.assertEqual(swapped_tensor.shape, torch.Size([12, 12]))
        self.assertEqual(swapped_tensor.dtype, torch.float32)
        
        for i in range(10000):
            swapped_tensor += 1
        
        del swapped_tensor
        gc.collect()
        torch.npu.empty_cache()

    def test_04_async_deallocation_without_explicit_sync(self):
        tensor = torch_npu.empty_with_swapped_memory([1024, 1024], dtype=torch.float32, device='npu:0')
        tensor.fill_(1.0)
        
        for i in range(100):
            tensor = tensor + 1.0
        
        weak_ref = weakref.ref(tensor)
        del tensor
        gc.collect()
        
        self.assertIsNone(weak_ref())
        
        torch.npu.empty_cache()

    def test_05_stress_async_deallocation(self):
        for iteration in range(100):
            tensor = torch_npu.empty_with_swapped_memory([256, 256], dtype=torch.float32, device='npu:0')
            tensor.fill_(float(iteration))
            
            for _ in range(10):
                tensor = tensor * 1.01
            
            del tensor
            
            if iteration % 20 == 0:
                gc.collect()
        
        gc.collect()
        torch.npu.empty_cache()

    def test_06_rapid_allocation_deallocation(self):
        tensor = torch_npu.empty_with_swapped_memory([128, 128], dtype=torch.float32, device='npu:0')
        for _ in range(200):
            tensor.fill_(1.0)
            tensor = tensor + 1.0
        del tensor
        
        gc.collect()
        torch.npu.empty_cache()

    def test_07_async_operations_before_release(self):
        tensor = torch_npu.empty_with_swapped_memory([512, 512], dtype=torch.float32, device='npu:0')
        
        tensor.fill_(2.0)
        tensor = tensor * 3.0
        tensor = tensor + 5.0
        tensor = tensor.sqrt()
        tensor = tensor.exp()
        
        del tensor
        gc.collect()
        torch.npu.empty_cache()


if __name__ == '__main__':
    unittest.main(verbosity=2)
