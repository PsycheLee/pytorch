import torch
from torch.testing._internal.common_utils import (
    TestCase,
    run_tests,
)
import torch_npu


class TestAsyncCheckpointerType(TestCase):

    def test_enum_members_exist(self):
        """验证 AsyncCheckpointerType 枚举成员存在"""
        from torch.distributed.checkpoint.state_dict_saver import (
            AsyncCheckpointerType,
        )

        self.assertTrue(hasattr(AsyncCheckpointerType, "THREAD"))
        self.assertTrue(hasattr(AsyncCheckpointerType, "PROCESS"))

    def test_enum_values(self):
        """验证 AsyncCheckpointerType 枚举值正确"""
        from torch.distributed.checkpoint.state_dict_saver import (
            AsyncCheckpointerType,
        )

        self.assertEqual(AsyncCheckpointerType.THREAD.value, "thread")
        self.assertEqual(AsyncCheckpointerType.PROCESS.value, "process")

    def test_enum_is_enum_type(self):
        """验证 AsyncCheckpointerType 是 Enum 类型"""
        from enum import Enum

        from torch.distributed.checkpoint.state_dict_saver import (
            AsyncCheckpointerType,
        )

        self.assertTrue(issubclass(AsyncCheckpointerType, Enum))

    def test_enum_iteration(self):
        """验证可以遍历 AsyncCheckpointerType 的所有成员"""
        from torch.distributed.checkpoint.state_dict_saver import (
            AsyncCheckpointerType,
        )

        members = list(AsyncCheckpointerType)
        self.assertEqual(len(members), 2)
        self.assertIn(AsyncCheckpointerType.THREAD, members)
        self.assertIn(AsyncCheckpointerType.PROCESS, members)


if __name__ == "__main__":
    run_tests()
