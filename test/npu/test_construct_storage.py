import torch
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests


class TestConstructStorageFromDataPointer(TestCase):
    def setUp(self):
        super().setUp()
        if not torch.npu.is_available():
            self.skipTest("NPU is not available in the current environment.")
        self.device = torch.device('npu:0')
        self.size_bytes = 1024

    def tearDown(self):
        super().tearDown()

    def test_construct_storage_with_valid_data_ptr(self):
        """测试1: 使用有效的、已分配的数据指针构造存储"""
        # 在CPU上分配内存并获取指针，然后转移到NPU（模拟已有数据）
        cpu_tensor = torch.ones(256, dtype=torch.float32)
        data_ptr = cpu_tensor.data_ptr()
        
        storage = torch_npu._C._construct_storage_from_data_pointer(
            data_ptr, self.device, self.size_bytes
        )
        
        self.assertIsNotNone(storage)
        self.assertEqual(storage.nbytes(), self.size_bytes)  # 检查字节数
        self.assertEqual(storage.device.type, 'npu')  # 检查设备类型

    def test_construct_storage_with_null_data_ptr(self):
        """测试2: 使用空数据指针构造存储"""
        null_ptr = 0
        
        storage = torch_npu._C._construct_storage_from_data_pointer(
            null_ptr, self.device, self.size_bytes
        )
        
        self.assertIsNotNone(storage)
        self.assertEqual(storage.nbytes(), self.size_bytes)
        self.assertEqual(storage.device.type, 'npu')

    def test_construct_storage_zero_bytes(self):
        """测试3: 构造大小为0字节的存储（边界情况）"""
        zero_size = 0
        
        # 使用空指针和0字节是合理的组合
        storage = torch_npu._C._construct_storage_from_data_pointer(
            0, self.device, zero_size
        )
        
        self.assertIsNotNone(storage)
        self.assertEqual(storage.nbytes(), zero_size)
        self.assertEqual(storage.device.type, 'npu')

    def test_construct_storage_different_sizes(self):
        """测试4: 使用不同的有效大小构造存储"""
        test_sizes = [1, 128, 4096]
        
        for size in test_sizes:
            with self.subTest(size_bytes=size):
                num_elements = (size + 3) // 4  # 假设是float32，计算大致元素数量
                cpu_tensor = torch.ones(max(1, num_elements), dtype=torch.float32)
                adjusted_size = min(cpu_tensor.numel() * cpu_tensor.element_size(), size)
                data_ptr = cpu_tensor.data_ptr()
                
                storage = torch_npu._C._construct_storage_from_data_pointer(
                    data_ptr, self.device, adjusted_size
                )
                
                self.assertEqual(storage.nbytes(), adjusted_size)

    def test_construct_storage_different_dtypes_implied(self):
        """测试5: 测试不同数据类型对应的存储"""
        dtypes = [torch.float32, torch.int32, torch.int64]
        
        for dtype in dtypes:
            with self.subTest(dtype=dtype):
                cpu_tensor = torch.ones(256, dtype=dtype)
                element_size = cpu_tensor.element_size()
                size_bytes = cpu_tensor.numel() * element_size
                data_ptr = cpu_tensor.data_ptr()
                
                storage = torch_npu._C._construct_storage_from_data_pointer(
                    data_ptr, self.device, size_bytes
                )
                
                self.assertEqual(storage.nbytes(), size_bytes)


if __name__ == '__main__':
    run_tests()