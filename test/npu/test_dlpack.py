import torch
import torch_npu
from torch_npu.utils import to_dlpack, from_dlpack

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.decorator import Dtypes, instantiate_tests


@instantiate_tests
class TestDLPack(TestCase):

    @Dtypes(torch.float, torch.double, torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.bool)
    def test_dlpack_roundtrip_basic(self, dtype, device="npu"):
        """Test basic dlpack roundtrip: torch_npu tensor -> dlpack -> torch_npu tensor"""
        # Create original tensor
        if dtype == torch.bool:
            original = torch.randint(0, 2, (2, 3, 4), dtype=dtype, device=device)
        elif dtype in [torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8]:
            original = torch.randint(-10, 10, (2, 3, 4), dtype=dtype, device=device)
        else:
            original = torch.randn(2, 3, 4, dtype=dtype, device=device)
        
        # Convert to dlpack
        dlpack_tensor = to_dlpack(original)
        
        # Convert back to torch_npu tensor
        restored = from_dlpack(dlpack_tensor)
        
        # Verify the roundtrip
        self.assertEqual(original, restored)
        self.assertEqual(original.dtype, restored.dtype)
        self.assertEqual(original.device, restored.device)
        self.assertEqual(original.shape, restored.shape)
        self.assertEqual(original.stride(), restored.stride())

    @Dtypes(torch.half, torch.float, torch.double)
    def test_dlpack_roundtrip_different_shapes(self, dtype, device="npu"):
        """Test dlpack roundtrip with different tensor shapes"""
        shapes = [
            (1,),           # 1D tensor
            (5, 5),         # 2D tensor
            (2, 3, 4),      # 3D tensor
            (2, 2, 2, 2),   # 4D tensor
            (1, 1, 1, 1, 1) # 5D tensor
        ]
        
        for shape in shapes:
            with self.subTest(shape=shape):
                original = torch.randn(shape, dtype=dtype, device=device)
                dlpack_tensor = to_dlpack(original)
                restored = from_dlpack(dlpack_tensor)
                
                self.assertEqual(original, restored)
                self.assertEqual(original.shape, restored.shape)

    @Dtypes(torch.float)
    def test_dlpack_roundtrip_contiguous(self, dtype, device="npu"):
        """Test dlpack roundtrip with contiguous and non-contiguous tensors"""
        # Test contiguous tensor
        original_contiguous = torch.randn(4, 4, dtype=dtype, device=device)
        self.assertTrue(original_contiguous.is_contiguous())
        
        dlpack_tensor = to_dlpack(original_contiguous)
        restored = from_dlpack(dlpack_tensor)
        
        self.assertEqual(original_contiguous, restored)
        self.assertTrue(restored.is_contiguous())
        
        # Test non-contiguous tensor (transpose)
        original_non_contiguous = original_contiguous.t()
        self.assertFalse(original_non_contiguous.is_contiguous())
        
        dlpack_tensor = to_dlpack(original_non_contiguous)
        restored = from_dlpack(dlpack_tensor)
        
        self.assertEqual(original_non_contiguous, restored)
        self.assertEqual(original_non_contiguous.stride(), restored.stride())

    @Dtypes(torch.float)
    def test_dlpack_roundtrip_zero_size(self, dtype, device="npu"):
        """Test dlpack roundtrip with zero-size tensors"""
        zero_size_shapes = [
            (0,),
            (0, 5),
            (5, 0),
            (0, 0),
            (2, 0, 3)
        ]
        
        for shape in zero_size_shapes:
            with self.subTest(shape=shape):
                original = torch.empty(shape, dtype=dtype, device=device)
                dlpack_tensor = to_dlpack(original)
                restored = from_dlpack(dlpack_tensor)
                
                self.assertEqual(original.shape, restored.shape)
                self.assertEqual(original.dtype, restored.dtype)
                self.assertEqual(original.device, restored.device)

    @Dtypes(torch.float)
    def test_dlpack_memory_sharing(self, dtype, device="npu"):
        """Test that dlpack shares memory with original tensor"""
        original = torch.randn(3, 3, dtype=dtype, device=device)
        original_data_ptr = original.data_ptr()
        
        # Convert to dlpack and back
        dlpack_tensor = to_dlpack(original)
        restored = from_dlpack(dlpack_tensor)
        
        # Check if memory is shared (data_ptr should be the same)
        self.assertEqual(original_data_ptr, restored.data_ptr())
        
        # Modify original tensor and check if restored tensor is also modified
        original.fill_(42.0)
        self.assertEqual(original, restored)

    @Dtypes(torch.float)
    def test_dlpack_multiple_conversions(self, dtype, device="npu"):
        """Test multiple dlpack conversions in sequence"""
        original = torch.randn(2, 3, dtype=dtype, device=device)
        
        # Multiple roundtrips
        tensor = original
        for i in range(3):
            dlpack_tensor = to_dlpack(tensor)
            tensor = from_dlpack(dlpack_tensor)
        
        self.assertEqual(original, tensor)
        self.assertEqual(original.dtype, tensor.dtype)
        self.assertEqual(original.device, tensor.device)

    @Dtypes(torch.bfloat16)
    def test_dlpack_bfloat16_support(self, dtype, device="npu"):
        """Test dlpack with bfloat16 data type"""
        original = torch.randn(3, 4, dtype=dtype, device=device)
        dlpack_tensor = to_dlpack(original)
        restored = from_dlpack(dlpack_tensor)
        
        self.assertEqual(original, restored)
        self.assertEqual(original.dtype, restored.dtype)


    @Dtypes(torch.float)
    def test_dlpack_sliced_tensor(self, dtype, device="npu"):
        """Test dlpack with sliced tensors"""
        original = torch.randn(10, 10, dtype=dtype, device=device)
        
        # Test various slicing patterns
        slices = [
            original[::2, ::2],     # Strided slice
            original[1:5, 2:8],     # Regular slice
            original[:, 5],         # Single column
            original[3, :],         # Single row
        ]
        
        for i, sliced_tensor in enumerate(slices):
            with self.subTest(slice_index=i):
                dlpack_tensor = to_dlpack(sliced_tensor)
                restored = from_dlpack(dlpack_tensor)
                
                self.assertEqual(sliced_tensor, restored)
                self.assertEqual(sliced_tensor.shape, restored.shape)
                self.assertEqual(sliced_tensor.stride(), restored.stride())

    @Dtypes(torch.float)
    def test_dlpack_view_tensor(self, dtype, device="npu"):
        """Test dlpack with view tensors"""
        original = torch.randn(6, 4, dtype=dtype, device=device)
        
        # Create different views
        views = [
            original.view(24),          # Flatten
            original.view(2, 12),       # Reshape
            original.view(3, 2, 4),     # 3D view
            original.transpose(0, 1),   # Transpose
        ]
        
        for i, view_tensor in enumerate(views):
            with self.subTest(view_index=i):
                dlpack_tensor = to_dlpack(view_tensor)
                restored = from_dlpack(dlpack_tensor)
                
                self.assertEqual(view_tensor, restored)
                self.assertEqual(view_tensor.shape, restored.shape)


if __name__ == '__main__':
    run_tests()