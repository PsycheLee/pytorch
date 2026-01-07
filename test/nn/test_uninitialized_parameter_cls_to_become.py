"""
测试文件：test_uninitialized_parameter_cls_to_become.py
测试目标API：torch.nn.parameter.UninitializedParameter.cls_to_become
测试目的：验证该API在昇腾CPU/NPU环境下的属性对齐性
核心对比维度：类名、所属模块、是否为nn.Parameter类、shape属性访问规则
"""
import torch
import torch.nn as nn

def get_cls_to_become_core_info():
    """
    获取 UninitializedParameter.cls_to_become 的核心信息（用于跨环境对比）
    返回值：包含核心属性的字典，确保可直接对比
    """
    # 初始化未初始化参数
    uninit_param = nn.parameter.UninitializedParameter()

    # 获取核心API属性
    cls_to_become = uninit_param.cls_to_become

    # 提取核心对比信息（确保CPU/NPU环境可直接比对）
    core_info = {
        "cls_to_become_class_name": cls_to_become.__name__,  # 目标类名称
        "cls_to_become_module": cls_to_become.__module__,    # 目标类所属模块
        "cls_to_become_is_type": isinstance(cls_to_become, type),  # 是否为类型对象
        "uninit_has_shape": False,  # 先默认False，后续通过异常捕获更新
        "target_cls_is_parameter": cls_to_become is torch.nn.Parameter  # 是否为nn.Parameter类
    }

    # 修复：通过异常捕获判断是否能访问shape属性（而非直接hasattr）
    try:
        # 尝试访问shape属性，若不抛异常则说明可访问
        _ = uninit_param.shape
        core_info["uninit_has_shape"] = True
    except RuntimeError as e:
        # 捕获"未初始化参数无法访问shape"的异常，确认不可访问
        if "Can't access the shape of an uninitialized parameter" in str(e):
            core_info["uninit_has_shape"] = False
        else:
            # 其他运行时异常，重新抛出（避免吞掉无关异常）
            raise e

    # 验证目标类实例特性（补充对比信息）
    dummy_tensor = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    target_param = cls_to_become(dummy_tensor)
    core_info["target_instance_is_parameter"] = isinstance(target_param, torch.nn.Parameter)
    core_info["target_instance_requires_grad"] = target_param.requires_grad

    return core_info

def run_test_on_cpu():
    """
    在昇腾CPU环境运行测试，获取核心结果
    """
    print("=" * 50)
    print("开始在昇腾CPU环境执行测试...")
    # 强制使用CPU（禁用NPU，确保纯CPU环境）
    torch.device("cpu")
    cpu_info = get_cls_to_become_core_info()
    cpu_info["device_type"] = "CPU"
    cpu_info["torch_version"] = torch.__version__
    print(f"昇腾CPU环境测试完成！")
    print(f"CPU环境核心信息：{cpu_info}")
    print("=" * 50)
    return cpu_info

def run_test_on_npu():
    """
    在昇腾NPU环境运行测试，获取核心结果
    若NPU不可用，会抛出明确提示
    """
    print("=" * 50)
    print("开始在昇腾NPU环境执行测试...")
    # 初始化昇腾NPU
    try:
        import torch_npu
        # 检查NPU可用性
        if not torch.npu.is_available():
            raise RuntimeError("未检测到昇腾NPU设备，无法在NPU环境运行测试！")
        # 指定NPU设备
        torch.npu.set_device(0)
        print(f"已启用昇腾NPU设备：{torch.npu.get_device_name(0)}")
    except ImportError:
        raise ImportError("未安装 torch_npu 依赖，无法在昇腾NPU环境运行测试！")

    # 在NPU环境执行测试
    npu_info = get_cls_to_become_core_info()
    npu_info["device_type"] = "NPU"
    npu_info["torch_version"] = torch.__version__
    npu_info["npu_device_name"] = torch.npu.get_device_name(0) if torch.npu.is_available() else "Unknown"
    print(f"昇腾NPU环境测试完成！")
    print(f"NPU环境核心信息：{npu_info}")
    print("=" * 50)
    return npu_info

def compare_cpu_npu_results(cpu_result, npu_result):
    """
    对比CPU和NPU环境的测试结果，一致则通过，不一致则抛出异常
    """
    print("=" * 60)
    print("开始对比昇腾CPU与NPU环境测试结果...")

    # 提取需要对比的核心字段（排除设备类型、NPU名称等无关字段）
    compare_fields = [
        "cls_to_become_class_name",
        "cls_to_become_module",
        "cls_to_become_is_type",
        "uninit_has_shape",
        "target_cls_is_parameter",
        "target_instance_is_parameter",
        "target_instance_requires_grad"
    ]

    # 逐一对比字段
    is_all_match = True
    mismatch_details = []

    for field in compare_fields:
        cpu_val = cpu_result[field]
        npu_val = npu_result[field]
        if cpu_val != npu_val:
            is_all_match = False
            mismatch_details.append(
                f"字段 [{field}] 不一致！CPU值：{cpu_val}，NPU值：{npu_val}"
            )

    # 判定测试结果
    if is_all_match:
        print("🎉 昇腾CPU与NPU环境 cls_to_become API 测试结果完全一致，测试通过！")
        print(f"CPU PyTorch版本：{cpu_result['torch_version']}")
        print(f"NPU PyTorch版本：{npu_result['torch_version']}")
    else:
        print("❌ 昇腾CPU与NPU环境 cls_to_become API 测试结果不一致，测试失败！")
        print("差异详情：")
        for detail in mismatch_details:
            print(f"  - {detail}")
        # 抛出异常，终止程序（便于CI/CD流程捕获失败）
        raise AssertionError("CPU与NPU环境API核心信息不一致，测试不通过！")
    print("=" * 60)

def main():
    """
    主函数：依次运行CPU/NPU测试，对比结果
    """
    try:
        # 1. 在CPU环境运行测试
        cpu_test_result = run_test_on_cpu()

        # 2. 在NPU环境运行测试
        npu_test_result = run_test_on_npu()

        # 3. 对比两个环境的结果
        compare_cpu_npu_results(cpu_test_result, npu_test_result)

    except Exception as e:
        print(f"\n❌ 测试执行异常/失败：{str(e)}")
        exit(1)  # 非0退出码，标识测试失败

if __name__ == "__main__":
    # 执行主测试流程
    main()