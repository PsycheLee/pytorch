"""
测试文件：test_uninitialized_parameter_cls_to_become.py
测试目标API：torch.nn.parameter.UninitializedParameter.cls_to_become
测试目的：验证该API在昇腾CPU/NPU环境下的属性对齐性
核心对比维度：类名、所属模块、是否为nn.Parameter类、shape属性访问规则
"""
import unittest
import torch
import torch.nn as nn


class TestUninitializedParameterClsToBecome(unittest.TestCase):
    """测试UninitializedParameter.cls_to_become在CPU和NPU环境下的属性对齐性"""
    # 类变量：存储CPU和NPU的测试结果（所有测试方法共享）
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

    # 1. 先执行CPU测试（方法名加前缀01确保顺序）
    def test_01_cpu_environment(self):
        """在CPU环境运行测试"""
        print("\n" + "=" * 50)
        print("开始在昇腾CPU环境执行测试...")
        torch.device("cpu")
        # 存储到类变量（而非实例变量self）
        TestUninitializedParameterClsToBecome.cpu_info = self.get_cls_to_become_core_info()
        TestUninitializedParameterClsToBecome.cpu_info["device_type"] = "CPU"
        TestUninitializedParameterClsToBecome.cpu_info["torch_version"] = torch.__version__
        print(f"昇腾CPU环境测试完成！")
        print(f"CPU环境核心信息：{TestUninitializedParameterClsToBecome.cpu_info}")
        print("=" * 50)

    # 2. 再执行NPU测试（方法名加前缀02确保顺序）
    def test_02_npu_environment(self):
        """在NPU环境运行测试"""
        print("\n" + "=" * 50)
        print("开始在昇腾NPU环境执行测试...")
        try:
            import torch_npu
            if not torch.npu.is_available():
                raise RuntimeError("未检测到昇腾NPU设备，无法在NPU环境运行测试！")
            torch.npu.set_device(0)
            print(f"已启用昇腾NPU设备：{torch.npu.get_device_name(0)}")
        except ImportError:
            raise ImportError("未安装 torch_npu 依赖，无法在昇腾NPU环境运行测试！")

        # 存储到类变量
        TestUninitializedParameterClsToBecome.npu_info = self.get_cls_to_become_core_info()
        TestUninitializedParameterClsToBecome.npu_info["device_type"] = "NPU"
        TestUninitializedParameterClsToBecome.npu_info["torch_version"] = torch.__version__
        TestUninitializedParameterClsToBecome.npu_info["npu_device_name"] = torch.npu.get_device_name(0) if torch.npu.is_available() else "Unknown"
        print(f"昇腾NPU环境测试完成！")
        print(f"NPU环境核心信息：{TestUninitializedParameterClsToBecome.npu_info}")
        print("=" * 50)

    # 3. 最后执行对比测试（方法名加前缀03确保顺序）
    def test_03_compare_cpu_npu_results(self):
        """对比CPU和NPU环境的测试结果"""
        # 检查类变量是否已初始化
        if TestUninitializedParameterClsToBecome.cpu_info is None or TestUninitializedParameterClsToBecome.npu_info is None:
            self.fail("请先执行CPU和NPU环境测试")

        print("\n" + "=" * 60)
        print("开始对比昇腾CPU与NPU环境测试结果...")

        compare_fields = [
            "cls_to_become_class_name", "cls_to_become_module", "cls_to_become_is_type",
            "uninit_has_shape", "target_cls_is_parameter", "target_instance_is_parameter",
            "target_instance_requires_grad"
        ]

        mismatch_details = []
        for field in compare_fields:
            cpu_val = TestUninitializedParameterClsToBecome.cpu_info[field]
            npu_val = TestUninitializedParameterClsToBecome.npu_info[field]
            if cpu_val != npu_val:
                mismatch_details.append(f"字段 [{field}] 不一致！CPU值：{cpu_val}，NPU值：{npu_val}")

        if not mismatch_details:
            print("🎉 昇腾CPU与NPU环境 cls_to_become API 测试结果完全一致，测试通过！")
            print(f"CPU PyTorch版本：{TestUninitializedParameterClsToBecome.cpu_info['torch_version']}")
            print(f"NPU PyTorch版本：{TestUninitializedParameterClsToBecome.npu_info['torch_version']}")
        else:
            print("❌ 昇腾CPU与NPU环境 cls_to_become API 测试结果不一致，测试失败！")
            print("差异详情：")
            for detail in mismatch_details:
                print(f"  - {detail}")
            self.fail("CPU与NPU环境API核心信息不一致，测试不通过！")
        print("=" * 60)


def run_tests():
    """运行所有测试"""
    suite = unittest.TestSuite()
    # 显式指定测试顺序（按CPU→NPU→对比）
    suite.addTest(TestUninitializedParameterClsToBecome('test_01_cpu_environment'))
    suite.addTest(TestUninitializedParameterClsToBecome('test_02_npu_environment'))
    suite.addTest(TestUninitializedParameterClsToBecome('test_03_compare_cpu_npu_results'))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    run_tests()