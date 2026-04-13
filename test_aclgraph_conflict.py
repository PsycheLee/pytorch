#!/usr/bin/env python
"""
测试精度工具与aclgraph（cudagraph_trees）冲突检测

验证场景：
1. 只启用精度工具 - 应该正常工作
2. 只启用aclgraph（cudagraph_trees=True）- 应该正常工作
3. 同时启用两者 - 应该抛出RuntimeError
"""

import os
import sys
import torch
from torch._inductor import config as inductor_config

def test_only_check_accuracy():
    """测试：只启用精度工具"""
    print("=" * 60)
    print("测试 1: 只启用精度工具 (INDUCTOR_ASCEND_CHECK_ACCURACY=1)")
    print("=" * 60)

    # 设置环境变量
    original_value = os.environ.get('INDUCTOR_ASCEND_CHECK_ACCURACY')
    os.environ['INDUCTOR_ASCEND_CHECK_ACCURACY'] = '1'

    # 关闭cudagraph_trees
    original_cudagraph = inductor_config.triton.cudagraph_trees
    inductor_config.triton.cudagraph_trees = False

    try:
        # 清除已导入的模块
        if 'torch_npu._inductor.config' in sys.modules:
            del sys.modules['torch_npu._inductor.config']

        # 重新导入配置
        sys.path.insert(0, '/home/l30073763/pr_workspace/pytorch')
        from torch_npu._inductor import config as npu_config

        print(f"✅ 配置加载成功！")
        print(f"   check_accuracy = {npu_config.check_accuracy}")
        print(f"   cudagraph_trees = {inductor_config.triton.cudagraph_trees}")
        return True

    except RuntimeError as e:
        print(f"❌ 不应该抛出错误: {e}")
        return False
    except Exception as e:
        print(f"⚠️  其他错误: {e}")
        return False
    finally:
        # 恢复原始值
        if original_value is None:
            os.environ.pop('INDUCTOR_ASCEND_CHECK_ACCURACY', None)
        else:
            os.environ['INDUCTOR_ASCEND_CHECK_ACCURACY'] = original_value
        inductor_config.triton.cudagraph_trees = original_cudagraph


def test_only_aclgraph():
    """测试：只启用aclgraph"""
    print("\n" + "=" * 60)
    print("测试 2: 只启用aclgraph (cudagraph_trees=True)")
    print("=" * 60)

    # 确保精度工具未启用
    original_value = os.environ.get('INDUCTOR_ASCEND_CHECK_ACCURACY')
    if 'INDUCTOR_ASCEND_CHECK_ACCURACY' in os.environ:
        del os.environ['INDUCTOR_ASCEND_CHECK_ACCURACY']

    # 启用cudagraph_trees
    original_cudagraph = inductor_config.triton.cudagraph_trees
    inductor_config.triton.cudagraph_trees = True

    try:
        # 清除已导入的模块
        if 'torch_npu._inductor.config' in sys.modules:
            del sys.modules['torch_npu._inductor.config']

        # 重新导入配置
        sys.path.insert(0, '/home/l30073763/pr_workspace/pytorch')
        from torch_npu._inductor import config as npu_config

        print(f"✅ 配置加载成功！")
        print(f"   check_accuracy = {npu_config.check_accuracy}")
        print(f"   cudagraph_trees = {inductor_config.triton.cudagraph_trees}")
        return True

    except RuntimeError as e:
        print(f"❌ 不应该抛出错误: {e}")
        return False
    except Exception as e:
        print(f"⚠️  其他错误: {e}")
        return False
    finally:
        # 恢复原始值
        if original_value is not None:
            os.environ['INDUCTOR_ASCEND_CHECK_ACCURACY'] = original_value
        inductor_config.triton.cudagraph_trees = original_cudagraph


def test_both_enabled():
    """测试：同时启用精度工具和aclgraph"""
    print("\n" + "=" * 60)
    print("测试 3: 同时启用精度工具和aclgraph (应该抛出错误)")
    print("=" * 60)

    # 设置环境变量
    original_value = os.environ.get('INDUCTOR_ASCEND_CHECK_ACCURACY')
    os.environ['INDUCTOR_ASCEND_CHECK_ACCURACY'] = '1'

    # 启用cudagraph_trees
    original_cudagraph = inductor_config.triton.cudagraph_trees
    inductor_config.triton.cudagraph_trees = True

    try:
        # 清除已导入的模块
        if 'torch_npu._inductor.config' in sys.modules:
            del sys.modules['torch_npu._inductor.config']

        sys.path.insert(0, '/home/l30073763/pr_workspace/pytorch')

        # 这里应该抛出RuntimeError
        from torch_npu._inductor import config as npu_config

        print(f"❌ 测试失败：没有抛出预期的RuntimeError")
        print(f"   check_accuracy = {npu_config.check_accuracy}")
        print(f"   cudagraph_trees = {inductor_config.triton.cudagraph_trees}")
        return False

    except RuntimeError as e:
        error_msg = str(e)
        if "aclgraph" in error_msg and "精度工具" in error_msg:
            print(f"✅ 测试通过！成功拦截并给出友好提示")
            print(f"\n错误信息：")
            print(f"{'-' * 60}")
            print(error_msg)
            print(f"{'-' * 60}")
            return True
        else:
            print(f"❌ 抛出了RuntimeError，但消息不符合预期: {e}")
            return False
    except Exception as e:
        print(f"❌ 抛出了意外的错误类型: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # 恢复原始值
        if original_value is None:
            os.environ.pop('INDUCTOR_ASCEND_CHECK_ACCURACY', None)
        else:
            os.environ['INDUCTOR_ASCEND_CHECK_ACCURACY'] = original_value
        inductor_config.triton.cudagraph_trees = original_cudagraph


def main():
    """运行所有测试"""
    print("精度工具与aclgraph（cudagraph_trees）冲突检测测试\n")
    print(f"初始状态: cudagraph_trees = {inductor_config.triton.cudagraph_trees}\n")

    results = []

    # 运行所有测试
    results.append(("只启用精度工具", test_only_check_accuracy()))
    results.append(("只启用aclgraph", test_only_aclgraph()))
    results.append(("同时启用两者", test_both_enabled()))

    # 汇总结果
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)

    for test_name, passed in results:
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"{test_name}: {status}")

    all_passed = all(passed for _, passed in results)

    print("\n" + "=" * 60)
    if all_passed:
        print("🎉 所有测试通过！")
        return 0
    else:
        print("⚠️  部分测试失败，请检查实现")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
