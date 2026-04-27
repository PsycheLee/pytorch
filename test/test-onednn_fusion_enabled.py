import torch
from torch.testing._internal.common_utils import TestCase, run_tests
import torch_npu


class TestOneDNNJitAPI(TestCase):
    
    def test_onednn_fusion_enabled_api_exists(self):
        """验证 onednn_fusion_enabled API 存在且可调用"""
        result = torch.jit.onednn_fusion_enabled()
        self.assertTrue(isinstance(result, bool))
    
    def test_onednn_fusion_enable_disable_roundtrip(self):
        """验证 enable 和 enabled 配套使用"""
        original_state = torch.jit.onednn_fusion_enabled()
        
        torch.jit.enable_onednn_fusion(True)
        self.assertTrue(torch.jit.onednn_fusion_enabled())
        
        torch.jit.enable_onednn_fusion(False)
        self.assertFalse(torch.jit.onednn_fusion_enabled())
        
        torch.jit.enable_onednn_fusion(original_state)


if __name__ == '__main__':
    run_tests()
