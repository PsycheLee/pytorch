import os
import torch
from torch.testing._internal.common_utils import run_tests, TestCase
import torch_npu


class TestEnvironmentVariables(TestCase):
    def test_inductor_ascend_check_accuracy(self):
        # 测试默认情况（未设置环境变量）
        if "INDUCTOR_ASCEND_CHECK_ACCURACY" in os.environ:
            del os.environ["INDUCTOR_ASCEND_CHECK_ACCURACY"]
        if "INDUCTOR_ASCEND_CHECK_ACCURACY_RTOL_ATOL" in os.environ:
            del os.environ["INDUCTOR_ASCEND_CHECK_ACCURACY_RTOL_ATOL"]
        
        # 重新导入配置模块
        import importlib
        import torch_npu._inductor.config
        importlib.reload(torch_npu._inductor.config)
        
        # 验证默认值
        self.assertFalse(torch_npu._inductor.config.check_accuracy)
        self.assertEqual(torch_npu._inductor.config.acc_comp_tol[torch.float32]["rtol"], 1.3e-6)
        self.assertEqual(torch_npu._inductor.config.acc_comp_tol[torch.float32]["atol"], 1e-5)
        
        # 测试启用精度校验
        os.environ["INDUCTOR_ASCEND_CHECK_ACCURACY"] = "1"
        importlib.reload(torch_npu._inductor.config)
        
        self.assertTrue(torch_npu._inductor.config.check_accuracy)
        self.assertTrue(torch_npu._inductor.config.dump_fx_graph)
        
        # 测试设置自定义阈值
        os.environ["INDUCTOR_ASCEND_CHECK_ACCURACY_RTOL_ATOL"] = "rtol=1e-6,atol=1e-7"
        importlib.reload(torch_npu._inductor.config)
        
        self.assertEqual(torch_npu._inductor.config.acc_comp_tol[torch.float32]["rtol"], 1e-6)
        self.assertEqual(torch_npu._inductor.config.acc_comp_tol[torch.float32]["atol"], 1e-7)
        self.assertEqual(torch_npu._inductor.config.acc_comp_tol[torch.float16]["rtol"], 1e-6)
        self.assertEqual(torch_npu._inductor.config.acc_comp_tol[torch.bfloat16]["rtol"], 1e-6)
        self.assertEqual(torch_npu._inductor.config.acc_comp_tol["default"]["rtol"], 1e-6)
        self.assertEqual(torch_npu._inductor.config.acc_comp_tol["default"]["atol"], 1e-7)
        
        # 测试禁用精度校验
        os.environ["INDUCTOR_ASCEND_CHECK_ACCURACY"] = "0"
        importlib.reload(torch_npu._inductor.config)
        
        self.assertFalse(torch_npu._inductor.config.check_accuracy)
        
        # 清理环境变量
        if "INDUCTOR_ASCEND_CHECK_ACCURACY" in os.environ:
            del os.environ["INDUCTOR_ASCEND_CHECK_ACCURACY"]
        if "INDUCTOR_ASCEND_CHECK_ACCURACY_RTOL_ATOL" in os.environ:
            del os.environ["INDUCTOR_ASCEND_CHECK_ACCURACY_RTOL_ATOL"]
        importlib.reload(torch_npu._inductor.config)


if __name__ == "__main__":
    run_tests()
