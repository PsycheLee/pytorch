"""
测试脚本 - 验证扩展类模式是否正常工作

使用方式：
    # 方式1：使用扩展类模式（默认）
    python test_ir_extensions.py

    # 方式2：使用传统monkey patch模式
    ANIR_USE_EXTENDED_IR=0 python test_ir_extensions.py
"""
import os
import sys

# 设置测试环境
os.environ['ANIR_USE_EXTENDED_IR'] = os.getenv('ANIR_USE_EXTENDED_IR', '1')
os.environ['TORCHINDUCTOR_NPU_BACKEND'] = 'mlir'

print(f"Testing with ANIR_USE_EXTENDED_IR={os.environ['ANIR_USE_EXTENDED_IR']}")
print(f"Testing with TORCHINDUCTOR_NPU_BACKEND={os.environ['TORCHINDUCTOR_NPU_BACKEND']}")

import torch
import torch_npu
from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.ir_extensions import (
    TracedGraphMixin,
    ExtendedPointwise,
    ExtendedReduction,
    ExtendedBaseView,
    ExtendedExpandView,
    ExtendedPermuteView,
    ExtendedView,
    ExtendedSliceView,
    ExtendedBuffer,
    ExtendedConcatKernel,
    ExtendedExternKernel,
    ExtendedDeviceCopy,
    ExtendedMultiOutput,
    ExtendedMutableBox,
    IRExtendedFactory,
    try_get_buffer,
    create_fake_input,
)

from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.inductor_patch.lowering_extended import (
    TracedGraph,
    fetch_graphs,
    merge_traced_graphs,
    node_id,
    clone,
    subtract_graph,
    map_operators_to_strings,
    map_strings_to_operators,
)

def test_traced_graph_mixin():
    """测试TracedGraphMixin"""
    print("\n=== Testing TracedGraphMixin ===")
    
    # 测试基本属性
    assert hasattr(TracedGraphMixin, 'traced_graph')
    assert hasattr(TracedGraphMixin, 'node_name')
    assert hasattr(TracedGraphMixin, 'get_traced_graph')
    assert hasattr(TracedGraphMixin, 'get_name')
    
    print("✓ TracedGraphMixin attributes OK")

def test_extended_classes():
    """测试扩展类"""
    print("\n=== Testing Extended Classes ===")
    
    # 测试所有扩展类都存在
    classes = [
        ExtendedPointwise,
        ExtendedReduction,
        ExtendedBaseView,
        ExtendedExpandView,
        ExtendedPermuteView,
        ExtendedView,
        ExtendedSliceView,
        ExtendedBuffer,
        ExtendedConcatKernel,
        ExtendedDeviceCopy,
        ExtendedMultiOutput,
        ExtendedMutableBox,
    ]
    
    for cls in classes:
        assert hasattr(cls, 'traced_graph')
        assert hasattr(cls, 'get_traced_graph')
        print(f"✓ {cls.__name__} OK")

def test_traced_graph_class():
    """测试TracedGraph类"""
    print("\n=== Testing TracedGraph Class ===")
    
    tg = TracedGraph()
    assert hasattr(tg, 'graph')
    assert hasattr(tg, 'last_node')
    assert hasattr(tg, 'sym_nodes')
    assert hasattr(tg, 'get_placeholder_names')
    
    print("✓ TracedGraph OK")

def test_factory():
    """测试IR工厂"""
    print("\n=== Testing IR Factory ===")
    
    assert hasattr(IRExtendedFactory, 'create_pointwise')
    assert hasattr(IRExtendedFactory, 'create_reduction')
    assert hasattr(IRExtendedFactory, 'create_expand_view')
    assert hasattr(IRExtendedFactory, 'create_permute_view')
    assert hasattr(IRExtendedFactory, 'create_view')
    assert hasattr(IRExtendedFactory, 'create_slice_view')
    assert hasattr(IRExtendedFactory, 'create_device_copy')
    
    print("✓ IRExtendedFactory methods OK")

def test_helper_functions():
    """测试辅助函数"""
    print("\n=== Testing Helper Functions ===")
    
    assert callable(try_get_buffer)
    assert callable(create_fake_input)
    assert callable(fetch_graphs)
    assert callable(merge_traced_graphs)
    assert callable(subtract_graph)
    assert callable(map_operators_to_strings)
    assert callable(map_strings_to_operators)
    
    print("✓ Helper functions OK")

def test_simple_compile():
    """测试简单编译"""
    print("\n=== Testing Simple Compile ===")
    
    try:
        # 创建简单的计算图
        def simple_model(x, y):
            return x + y * 2
        
        # 编译模型
        compiled_fn = torch.compile(simple_model, options={"npu_backend": "mlir"})
        
        # 创建测试数据
        x = torch.randn(10, 10, device='npu', dtype=torch.float32)
        y = torch.randn(10, 10, device='npu', dtype=torch.float32)
        
        # 执行编译后的函数
        result = compiled_fn(x, y)
        
        # 验证结果
        expected = x + y * 2
        assert torch.allclose(result.cpu(), expected.cpu(), rtol=1e-3, atol=1e-3)
        
        print("✓ Simple compile OK")
        return True
    except Exception as e:
        print(f"✗ Simple compile failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("=" * 60)
    print("IR Extensions Test Suite")
    print("=" * 60)
    
    try:
        # 基础测试
        test_traced_graph_mixin()
        test_extended_classes()
        test_traced_graph_class()
        test_factory()
        test_helper_functions()
        
        # 编译测试
        compile_ok = test_simple_compile()
        
        print("\n" + "=" * 60)
        if compile_ok:
            print("✓ All tests PASSED")
        else:
            print("✗ Some tests FAILED")
        print("=" * 60)
        
        return 0 if compile_ok else 1
        
    except Exception as e:
        print(f"\n✗ Test suite failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == '__main__':
    sys.exit(main())
