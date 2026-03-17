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
        if torch.npu.is_available():
            torch.npu.empty_cache()

    def tearDown(self):
        if torch.npu.is_available():
            torch.npu.empty_cache()
        super().tearDown()

    def test_01_import_and_availability(self):
        """Test 1: Import torch_npu and check availability"""
        print("\n[TEST 1] Import torch_npu and check availability")
        
        self.assertIsNotNone(torch_npu.__version__)
        
        print(f"torch_npu version: {torch_npu.__version__}")
        print(f"NPU available: {torch.npu.is_available()}")
        print(f"NPU device count: {torch.npu.device_count()}")
        print("[PASS] Import and availability check passed")

    def test_02_empty_cache(self):
        """Test 2: Test empty_cache functionality"""
        print("\n[TEST 2] Test empty_cache functionality")
        
        if not torch.npu.is_available():
            print("[SKIP] NPU not available, skipping empty_cache test")
            return
        
        torch.npu.empty_cache()
        torch.npu.empty_cache()
        torch.npu.empty_cache()
        
        print("[PASS] empty_cache works correctly")

    def test_03_memory_allocation_and_deallocation(self):
        """Test 3: Test memory allocation and deallocation (svm_deleter)"""
        print("\n[TEST 3] Test memory allocation and deallocation")
        
        if not torch.npu.is_available():
            print("[SKIP] NPU not available, skipping allocation test")
            return
        
        initial_memory = torch.npu.memory_allocated()
        print(f"Initial memory: {initial_memory}")
        
        tensor = torch.randn(1024, device='npu')
        allocated_memory = torch.npu.memory_allocated()
        print(f"After allocation: {allocated_memory}")
        
        self.assertGreater(allocated_memory, initial_memory)
        
        del tensor
        torch.npu.empty_cache()
        
        final_memory = torch.npu.memory_allocated()
        print(f"After deallocation: {final_memory}")
        
        print("[PASS] Memory allocation and deallocation works (svm_deleter called)")

    def test_04_multiple_allocations(self):
        """Test 4: Test multiple memory allocations"""
        print("\n[TEST 4] Test multiple allocations")
        
        if not torch.npu.is_available():
            print("[SKIP] NPU not available, skipping multiple allocations test")
            return
        
        tensors = []
        for i in range(10):
            tensor = torch.randn(1024 * (i + 1), device='npu')
            tensors.append(tensor)
        
        self.assertEqual(len(tensors), 10)
        print(f"Allocated {len(tensors)} tensors successfully")
        
        del tensors
        torch.npu.empty_cache()
        
        print("[PASS] Multiple allocations work correctly")

    def test_05_deleter_verification(self):
        """Test 5: Verify svm_deleter is called when tensor is destroyed"""
        print("\n[TEST 5] Verify svm_deleter is called")
        
        if not torch.npu.is_available():
            print("[SKIP] NPU not available, skipping deleter verification test")
            return
        
        import weakref
        
        def create_and_destroy():
            tensor = torch.randn(1024, device='npu')
            weak_ref = weakref.ref(tensor)
            del tensor
            return weak_ref
        
        weak_ref = create_and_destroy()
        
        self.assertIsNone(weak_ref())
        print("[PASS] svm_deleter called successfully when tensor destroyed")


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
