import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests

try:
    import torch_test_cpp_extension.npu_from_blob as from_blob_ext
except ImportError as e:
    raise RuntimeError(
        "test_from_blob.py cannot be invoked directly. Run "
        "`python run_cpp_test.py` instead.") from e


class TestFromBlob(TestCase):
    """Tests for at_npu::native::from_blob interface"""

    def test_from_blob_basic(self):
        self.assertTrue(from_blob_ext.test_from_blob_basic())

    def test_from_blob_deleter(self):
        self.assertTrue(from_blob_ext.test_from_blob_deleter())

    def test_from_blob_strides(self):
        self.assertTrue(from_blob_ext.test_from_blob_strides())

    def test_from_blob_storage_offset(self):
        self.assertTrue(from_blob_ext.test_from_blob_storage_offset())

    def test_from_blob_storage_offset_2d(self):
        self.assertTrue(from_blob_ext.test_from_blob_storage_offset_2d())

    def test_from_blob_storage_offset_dtype(self):
        self.assertTrue(from_blob_ext.test_from_blob_storage_offset_dtype())

    def test_from_blob_storage_offset_contiguous(self):
        self.assertTrue(from_blob_ext.test_from_blob_storage_offset_contiguous())

    def test_from_blob_non_owning(self):
        self.assertTrue(from_blob_ext.test_from_blob_non_owning())

    def test_from_blob_clone(self):
        self.assertTrue(from_blob_ext.test_from_blob_clone())


if __name__ == "__main__":
    run_tests()
