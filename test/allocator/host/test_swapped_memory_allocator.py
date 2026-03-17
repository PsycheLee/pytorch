import gc
import os
import unittest
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.npu.utils import get_cann_version, _is_gte_cann_version

RESERVED_BYTES_CURRENT = "reserved_bytes.current"
ALLOCATED_BYTES_CURRENT = "allocated_bytes.current"


def get_skip():
    """检查是否需要跳过测试"""
    if not _is_gte_cann_version("8.5.0", "CANN"):
        return True
    try:
        driver_version = get_cann_version(module="DRIVER")
        parts = [int(x) for x in driver_version.split('.') if x.isdigit()]
        if len(parts) < 2:
            return True

        major = parts[0]
        minor = parts[1]
        if major < 25:
            return True
        if major > 25:
            return False
        return minor < 4
    except Exception:
        return True


skip = get_skip()


@unittest.skipIf(skip, "CANN or driver version not supported")
class TestNPUSwappedMemoryAllocator(TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ['PYTORCH_NPU_ALLOC_CONF'] = 'pin_memory_expandable_segments:True'

    def setUp(self):
        super().setUp()
        gc.collect()
        torch.npu.empty_cache()

    def tearDown(self):
        gc.collect()
        torch.npu.empty_cache()
        super().tearDown()

    def get_host_memory_stats(self):
        """获取主机内存统计信息"""
        try:
            stats = torch_npu.npu.host_memory_stats()
            return stats
        except Exception:
            return {}

    def test_svm_deleter_frees_memory(self):
        """测试 svm_deleter 是否正确释放内存"""
        stats_before = self.get_host_memory_stats()
        allocated_before = stats_before.get(ALLOCATED_BYTES_CURRENT, 0)

        tensor_size = 16 * 1024 * 1024  # 16MB
        tensors = []
        for i in range(5):
            t = torch.ones(tensor_size // 4).pin_memory()
            tensors.append(t)

        stats_after_alloc = self.get_host_memory_stats()
        allocated_after = stats_after_alloc.get(ALLOCATED_BYTES_CURRENT, 0)

        self.assertGreater(allocated_after, allocated_before,
            "分配后内存应该增加")

        del tensors
        gc.collect()
        torch.npu.empty_cache()

        stats_after_free = self.get_host_memory_stats()
        allocated_after_free = stats_after_free.get(ALLOCATED_BYTES_CURRENT, 0)

        self.assertEqual(allocated_after_free, 0,
            f"释放后allocated_bytes应该为0，实际为: {allocated_after_free}")

    def test_svm_deleter_multiple_tensors(self):
        """测试多个tensor连续创建和销毁"""
        tensor_size = 8 * 1024 * 1024  # 8MB

        for _ in range(3):
            tensors = []
            for i in range(10):
                t = torch.randn(tensor_size // 4).pin_memory()
                tensors.append(t)

            del tensors
            gc.collect()
            torch.npu.empty_cache()

        stats_final = self.get_host_memory_stats()
        allocated_final = stats_final.get(ALLOCATED_BYTES_CURRENT, 0)

        self.assertEqual(allocated_final, 0,
            f"多次循环后allocated_bytes应该为0，实际为: {allocated_final}")

    def test_svm_deleter_with_npu_transfer(self):
        """测试带NPU数据传输的pinned memory"""
        tensor_size = 4 * 1024 * 1024  # 4MB

        stats_before = self.get_host_memory_stats()
        allocated_before = stats_before.get(ALLOCATED_BYTES_CURRENT, 0)

        for _ in range(5):
            cpu_tensor = torch.randn(tensor_size // 4).pin_memory()
            npu_tensor = cpu_tensor.to('npu')

            del cpu_tensor
            del npu_tensor
            gc.collect()
            torch.npu.empty_cache()

        stats_after = self.get_host_memory_stats()
        allocated_after = stats_after.get(ALLOCATED_BYTES_CURRENT, 0)

        self.assertEqual(allocated_after, 0,
            f"NPU传输后内存应该释放，实际allocated_bytes: {allocated_after}")

    def test_svm_deleter_empty_tensor(self):
        """测试空tensor的处理"""
        t1 = torch.tensor([]).pin_memory()
        t2 = torch.ones(0).pin_memory()

        del t1
        del t2
        gc.collect()

        stats = self.get_host_memory_stats()
        allocated = stats.get(ALLOCATED_BYTES_CURRENT, 0)
        self.assertEqual(allocated, 0)

    def test_svm_deleter_partial_release(self):
        """测试部分释放内存"""
        tensor_size = 4 * 1024 * 1024  # 4MB

        t1 = torch.ones(tensor_size // 4).pin_memory()
        t2 = torch.ones(tensor_size // 4).pin_memory()

        stats_before_del = self.get_host_memory_stats()
        allocated_before = stats_before_del.get(ALLOCATED_BYTES_CURRENT, 0)

        del t1
        gc.collect()
        torch.npu.empty_cache()

        stats_after_first_del = self.get_host_memory_stats()
        allocated_after_first = stats_after_first_del.get(ALLOCATED_BYTES_CURRENT, 0)

        self.assertGreater(allocated_before, allocated_after_first,
            "释放一个tensor后内存应该减少")

        del t2
        gc.collect()
        torch.npu.empty_cache()

        stats_after_all = self.get_host_memory_stats()
        allocated_after_all = stats_after_all.get(ALLOCATED_BYTES_CURRENT, 0)

        self.assertEqual(allocated_after_all, 0,
            "释放所有tensor后内存应该为0")


if __name__ == '__main__':
    run_tests()
