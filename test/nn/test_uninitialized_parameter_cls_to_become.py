"""
测试文件：test_uninitialized_parameter_cls_to_become.py
测试目标API：torch.nn.parameter.UninitializedParameter.cls_to_become
测试目的：验证该API在昇腾CPU/NPU环境下的属性对齐性
核心对比维度：类名、所属模块、是否为nn.Parameter类、shape属性访问规则
"""
import torch
import torch.nn as nn
# 导入PyTorch官方测试相关依赖（匹配要求）
from torch.testing._internal.common_utils import TestCase, run_tests


# 测试类必须继承自 torch.testing 的 TestCase（而非原生unittest.TestCase）
class TestUninitializedParameterClsToBecome(TestCase):
    """测试UninitializedParameter.cls_to_become在CPU和NPU环境下的属性对齐性"""
    cpu_info = None
    npu_info = None

    @classmethod
    def get_cls_to_become_core_info(cls):
        """获取 UninitializedParameter.cls_to_become 的核心信息（用于跨环境对比）"""
        uninit_param = nn.parameter.UninitializedParameter()
        cls_to_become = uninit_param.cls_to_become

        core_info = {
            "cls_to_become_class_name": cls_to_become.__name__,
            "cls_to_become_module": cls_to_become.__module__,
            "cls_to_become_is_type": isinstance(cls_to_become, type),
            "uninit_has_shape": False,
            "target_cls_is_parameter": cls_to_become is torch.nn.Parameter
        }

        try:
            _ = uninit_param.shape
            core_info["uninit_has_shape"] = True
        except RuntimeError as e:
            if "Can't access the shape of an uninitialized parameter" in str(e):
                core_info["uninit_has_shape"] = False
            else:
                raise e

        dummy_tensor = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        target_param = cls_to_become(dummy_tensor)
        core_info["target_instance_is_parameter"] = isinstance(target_param, torch.nn.Parameter)
        core_info["target_instance_requires_grad"] = target_param.requires_grad

        return core_info

    def test_01_cpu_environment(self):
        """在CPU环境运行测试，存储核心结果"""
        torch.device("cpu")
        self.__class__.cpu_info = self.get_cls_to_become_core_info()

    def test_02_npu_environment(self):
        """在NPU环境运行测试，存储核心结果"""
        try:
            import torch_npu
            self.assertTrue(torch.npu.is_available(), "未检测到昇腾NPU设备")
            torch.npu.set_device(0)
        except ImportError:
            self.fail("未安装 torch_npu 依赖，无法执行NPU环境测试")
        
        self.__class__.npu_info = self.get_cls_to_become_core_info()

    def test_03_compare_cpu_npu_results(self):
        """用PyTorch TestCase断言对比CPU/NPU结果（兼容官方测试框架）"""
        self.assertIsNotNone(self.__class__.cpu_info, "CPU环境测试未执行")
        self.assertIsNotNone(self.__class__.npu_info, "NPU环境测试未执行")

        compare_fields = [
            "cls_to_become_class_name", "cls_to_become_module", "cls_to_become_is_type",
            "uninit_has_shape", "target_cls_is_parameter", "target_instance_is_parameter",
            "target_instance_requires_grad"
        ]

        for field in compare_fields:
            with self.subTest(field=field):  # 子测试：单个字段失败不中断整体
                cpu_val = self.__class__.cpu_info[field]
                npu_val = self.__class__.npu_info[field]
                # PyTorch TestCase继承自unittest.TestCase，断言方法完全兼容
                self.assertEqual(
                    cpu_val, npu_val,
                    msg=f"字段 [{field}] 对齐失败！CPU值：{cpu_val}，NPU值：{npu_val}"
                )


if __name__ == "__main__":
    # 调用PyTorch官方run_tests（自动发现测试类，适配CI流程）
    run_tests()