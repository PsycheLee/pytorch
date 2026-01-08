"""
测试文件：test_uninitialized_parameter_cls_to_become.py
测试目标API：torch.nn.parameter.UninitializedParameter.cls_to_become
测试目的：验证该API在昇腾NPU环境下的核心功能正确性
核心验证维度：类类型、指向类正确性、实例化行为、未初始化参数shape访问规则
"""
import torch
import torch.nn as nn
from torch.testing._internal.common_utils import TestCase, run_tests


class TestUninitializedParameterClsToBecome(TestCase):
    """验证UninitializedParameter.cls_to_become在昇腾NPU环境下的核心功能正确性"""

    def setUp(self):
        """前置初始化：创建基础测试对象"""
        self.dummy_tensor = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)

    def test_cls_to_become_basic_functionality(self):
        """验证CPU环境下cls_to_become的基础功能（基准验证）"""
        uninit_param = nn.parameter.UninitializedParameter()
        cls_to_become = uninit_param.cls_to_become

        # 验证类类型
        self.assertIsInstance(cls_to_become, type, msg="cls_to_become必须是合法的类类型")
        # 验证指向nn.Parameter
        self.assertIs(cls_to_become, torch.nn.Parameter, msg="cls_to_become必须指向torch.nn.Parameter")
        # 验证实例化行为
        target_param = cls_to_become(self.dummy_tensor)
        self.assertIsInstance(target_param, torch.nn.Parameter, msg="实例化结果必须是nn.Parameter类型")
        self.assertEqual(target_param.requires_grad, True, msg="实例化后的Parameter需开启梯度")

    def test_uninit_param_shape_access(self):
        """验证未初始化参数访问shape抛出指定异常"""
        uninit_param = nn.parameter.UninitializedParameter()
        with self.assertRaises(RuntimeError) as cm:
            _ = uninit_param.shape
        self.assertIn("Can't access the shape of an uninitialized parameter", str(cm.exception),
                      msg="异常信息需包含指定关键词")

    def test_cls_to_become_npu_functionality(self):
        """验证昇腾NPU环境下cls_to_become的功能（显式指定NPU设备）"""
        # 第一步：检查torch_npu依赖和NPU设备可用性
        try:
            import torch_npu
        except ImportError:
            self.skipTest("未安装torch_npu依赖，跳过NPU环境测试")

        # 第二步：检查NPU设备数量，避免设备不存在报错
        if not torch.npu.is_available():
            self.skipTest("未检测到可用的NPU设备，跳过NPU环境测试")
        if torch.npu.device_count() == 0:
            self.skipTest("NPU设备数量为0，跳过NPU环境测试")

        # 第三步：显式指定NPU设备（规范用法：优先使用设备0）
        torch.npu.set_device(0)
        current_device = torch.npu.current_device()
        self.assertEqual(current_device, 0, msg="未成功切换到NPU设备0")

        # 第四步：在NPU环境验证cls_to_become核心功能
        uninit_param = nn.parameter.UninitializedParameter()
        cls_to_become = uninit_param.cls_to_become

        # 核心功能验证
        self.assertIsInstance(cls_to_become, type, msg="NPU环境下cls_to_become必须是合法类类型")
        self.assertIs(cls_to_become, torch.nn.Parameter, msg="NPU环境下cls_to_become需指向nn.Parameter")
        
        # 验证NPU张量实例化Parameter的行为
        npu_tensor = self.dummy_tensor.npu()  # 张量移到NPU
        target_param = cls_to_become(npu_tensor)
        self.assertIsInstance(target_param, torch.nn.Parameter, msg="NPU张量实例化结果需为nn.Parameter")
        self.assertEqual(target_param.device.type, "npu", msg="实例化后的Parameter需在NPU设备上")


if __name__ == "__main__":
    run_tests()