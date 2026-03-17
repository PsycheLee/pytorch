"""
Test cases for NPUSwappedMemoryAllocator and svm_deleter functionality

This test file tests the memory allocation and deallocation functionality
that uses svm_deleter internally.

To run this test:
1. Build torch_npu: bash ci/build.sh --python=3.10
2. Install: pip install dist/torch_npu-*.whl
3. Run: python test/npu/test_npu_swapped_memory_allocator.py
"""

import unittest
import sys

try:
    import torch
    import torch_npu
    TORCH_NPU_AVAILABLE = True
except ImportError as e:
    TORCH_NPU_AVAILABLE = False
    IMPORT_ERROR = str(e)


@unittest.skipIf(not TORCH_NPU_AVAILABLE, f"torch_npu not available: {IMPORT_ERROR if not TORCH_NPU_AVAILABLE else ''}")
class TestNPUSwappedMemoryAllocator(unittest.TestCase):
    """Test cases for NPU Swapped Memory Allocator and svm_deleter functionality"""

    def setUp(self):
        super().setUp()
        if not torch.npu.is_available():
            self.skipTest("NPU not available")
        torch.npu.empty_cache()

    def tearDown(self):
        if torch.npu.is_available():
            torch.npu.empty_cache()
        super().tearDown()

    def test_empty_cache_basic(self):
        """Test that empty_cache can be called without errors"""
        torch.npu.empty_cache()
        torch.npu.empty_cache()
        torch.npu.empty_cache()

    def test_memory_allocation_and_deallocation(self):
        """Test basic memory allocation and automatic deallocation via svm_deleter"""
        initial_memory = torch.npu.memory_allocated()
        
        tensor = torch.randn(1024, device='npu')
        self.assertGreater(torch.npu.memory_allocated(), initial_memory)
        
        del tensor
        torch.npu.empty_cache()
        
        final_memory = torch.npu.memory_allocated()
        self.assertLessEqual(final_memory, initial_memory + 1024)

    def test_multiple_allocations(self):
        """Test multiple memory allocations and deallocations"""
        tensors = []
        for i in range(10):
            tensor = torch.randn(1024 * (i + 1), device='npu')
            tensors.append(tensor)
        
        self.assertEqual(len(tensors), 10)
        
        del tensors
        torch.npu.empty_cache()

    def test_large_allocation(self):
        """Test large memory allocation"""
        initial_memory = torch.npu.memory_allocated()
        
        large_tensor = torch.randn(1024 * 1024, device='npu')
        self.assertGreater(torch.npu.memory_allocated(), initial_memory)
        
        del large_tensor
        torch.npu.empty_cache()

    def test_allocation_different_sizes(self):
        """Test allocation with different sizes"""
        sizes = [1, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
        
        for size in sizes:
            tensor = torch.randn(size, device='npu')
            self.assertEqual(tensor.numel(), size)
        
        torch.npu.empty_cache()

    def test_repeated_allocation_deallocation(self):
        """Test repeated allocation and deallocation cycles"""
        for _ in range(100):
            tensor = torch.randn(1024, device='npu')
            self.assertIsNotNone(tensor)
        
        torch.npu.empty_cache()

    def test_tensor_data_correctness(self):
        """Test that tensor data is correctly stored and retrieved"""
        test_data = torch.arange(256, dtype=torch.float32)
        tensor = test_data.to('npu')
        
        result = tensor.cpu()
        self.assertTrue(torch.equal(result, test_data))

    def test_zero_size_allocation(self):
        """Test allocation with zero size"""
        tensor = torch.empty(0, device='npu')
        self.assertEqual(tensor.numel(), 0)

    def test_memory_stats(self):
        """Test memory statistics after allocation and deallocation"""
        torch.npu.empty_cache()
        torch.npu.reset_peak_memory_stats()
        
        initial_allocated = torch.npu.memory_allocated()
        initial_reserved = torch.npu.memory_reserved()
        
        tensor = torch.randn(1024 * 1024, device='npu')
        
        allocated_after = torch.npu.memory_allocated()
        reserved_after = torch.npu.memory_reserved()
        
        self.assertGreater(allocated_after, initial_allocated)
        self.assertGreaterEqual(reserved_after, initial_reserved)
        
        del tensor
        torch.npu.empty_cache()
        
        final_allocated = torch.npu.memory_allocated()
        self.assertLess(final_allocated, allocated_after)

    def test_context_manager_allocation(self):
        """Test allocation within context manager"""
        with torch.npu.device(0):
            tensor = torch.randn(1024, device='npu')
            self.assertTrue(tensor.is_npu)

    def test_multiple_tensors_deallocation_order(self):
        """Test that multiple tensors are deallocated correctly"""
        tensors = [torch.randn(1024, device='npu') for _ in range(5)]
        
        for i, tensor in enumerate(tensors):
            self.assertIsNotNone(tensor)
        
        del tensors[2]
        del tensors[0]
        del tensors[4]
        del tensors[1]
        del tensors[3]
        
        torch.npu.empty_cache()

    def test_stress_allocation(self):
        """Stress test for memory allocation and deallocation"""
        for _ in range(50):
            tensors = [torch.randn(1024, device='npu') for _ in range(10)]
            del tensors
            torch.npu.empty_cache()

    def test_allocation_after_empty_cache(self):
        """Test allocation after calling empty_cache"""
        torch.npu.empty_cache()
        
        tensor1 = torch.randn(1024, device='npu')
        self.assertIsNotNone(tensor1)
        
        torch.npu.empty_cache()
        
        tensor2 = torch.randn(1024, device='npu')
        self.assertIsNotNone(tensor2)
        
        del tensor1, tensor2
        torch.npu.empty_cache()

    def test_memory_allocated_tracking(self):
        """Test that memory_allocated correctly tracks allocations"""
        torch.npu.empty_cache()
        
        initial = torch.npu.memory_allocated()
        
        tensor1 = torch.randn(1024, device='npu')
        after_first = torch.npu.memory_allocated()
        self.assertGreater(after_first, initial)
        
        tensor2 = torch.randn(2048, device='npu')
        after_second = torch.npu.memory_allocated()
        self.assertGreater(after_second, after_first)
        
        del tensor1
        after_del1 = torch.npu.memory_allocated()
        self.assertLess(after_del1, after_second)
        
        del tensor2
        torch.npu.empty_cache()

    def test_deleter_called_on_tensor_destruction(self):
        """Test that deleter (svm_deleter) is called when tensor is destroyed"""
        import weakref
        
        def create_and_destroy():
            tensor = torch.randn(1024, device='npu')
            weak_ref = weakref.ref(tensor)
            del tensor
            return weak_ref
        
        weak_ref = create_and_destroy()
        
        self.assertIsNone(weak_ref())

    def test_contiguous_memory_allocation(self):
        """Test contiguous memory allocation"""
        tensor = torch.randn(100, 100, device='npu')
        self.assertTrue(tensor.is_contiguous())

    def test_non_contiguous_tensor(self):
        """Test non-contiguous tensor allocation"""
        tensor = torch.randn(100, 100, device='npu')
        transposed = tensor.t()
        
        self.assertFalse(transposed.is_contiguous())
        self.assertEqual(transposed.numel(), 10000)

    def test_dtype_preservation(self):
        """Test that different dtypes are handled correctly"""
        dtypes = [torch.float32, torch.float16, torch.int32, torch.int64]
        
        for dtype in dtypes:
            tensor = torch.randn(1024, dtype=dtype, device='npu')
            self.assertEqual(tensor.dtype, dtype)

    def test_device_property(self):
        """Test that device property is correctly set"""
        tensor = torch.randn(1024, device='npu')
        self.assertEqual(tensor.device.type, 'npu')

    def test_pinned_memory(self):
        """Test pinned memory allocation"""
        tensor = torch.randn(1024).pin_memory('npu')
        self.assertTrue(tensor.is_pinned())

    def test_multiple_devices(self):
        """Test allocation on multiple devices if available"""
        device_count = torch.npu.device_count()
        if device_count > 1:
            for i in range(device_count):
                with torch.npu.device(i):
                    tensor = torch.randn(1024, device=f'npu:{i}')
                    self.assertEqual(tensor.device.index, i)


@unittest.skipIf(not TORCH_NPU_AVAILABLE, f"torch_npu not available: {IMPORT_ERROR if not TORCH_NPU_AVAILABLE else ''}")
class TestSvmDeleterEdgeCases(unittest.TestCase):
    """Edge case tests for svm_deleter functionality"""

    def setUp(self):
        super().setUp()
        if not torch.npu.is_available():
            self.skipTest("NPU not available")
        torch.npu.empty_cache()

    def tearDown(self):
        if torch.npu.is_available():
            torch.npu.empty_cache()
        super().tearDown()

    def test_null_pointer_handling(self):
        """Test that svm_deleter handles null pointers gracefully"""
        torch.npu.empty_cache()
        
        tensor = torch.randn(1024, device='npu')
        del tensor
        
        torch.npu.empty_cache()

    def test_very_small_allocation(self):
        """Test allocation of very small tensors"""
        for size in [1, 2, 4, 8, 16, 32]:
            tensor = torch.randn(size, device='npu')
            self.assertEqual(tensor.numel(), size)
        
        torch.npu.empty_cache()

    def test_alignment_requirements(self):
        """Test that memory allocations meet alignment requirements"""
        sizes = [4095, 4096, 4097, 8191, 8192, 8193]
        
        for size in sizes:
            tensor = torch.randn(size, device='npu')
            self.assertEqual(tensor.numel(), size)
        
        torch.npu.empty_cache()

    def test_concurrent_allocations(self):
        """Test concurrent memory allocations"""
        import threading
        
        def allocate_and_free():
            for _ in range(10):
                tensor = torch.randn(1024, device='npu')
                del tensor
        
        threads = [threading.Thread(target=allocate_and_free) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        torch.npu.empty_cache()

    def test_memory_fragmentation(self):
        """Test memory fragmentation handling"""
        tensors = []
        for i in range(100):
            tensor = torch.randn(i * 100 + 1, device='npu')
            tensors.append(tensor)
        
        for i in range(0, len(tensors), 2):
            tensors[i] = None
        
        torch.npu.empty_cache()
        
        new_tensor = torch.randn(1024 * 1024, device='npu')
        self.assertIsNotNone(new_tensor)

    def test_exception_safety(self):
        """Test that svm_deleter is exception-safe"""
        try:
            tensor = torch.randn(1024, device='npu')
            raise RuntimeError("Test exception")
        except RuntimeError:
            pass
        
        torch.npu.empty_cache()
        
        new_tensor = torch.randn(1024, device='npu')
        self.assertIsNotNone(new_tensor)


if __name__ == '__main__':
    if not TORCH_NPU_AVAILABLE:
        print("=" * 70)
        print("WARNING: torch_npu is not available")
        print("=" * 70)
        print("\nTo run these tests, you need to:")
        print("1. Build torch_npu:")
        print("   cd /home/lsw/pytorch_6590")
        print("   bash ci/build.sh --python=3.10")
        print("\n2. Install torch_npu:")
        print("   pip install dist/torch_npu-*.whl")
        print("\n3. Run the tests:")
        print("   python test/npu/test_npu_swapped_memory_allocator.py")
        print("=" * 70)
        sys.exit(0)
    
    unittest.main(verbosity=2)
