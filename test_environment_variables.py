import os
import re

# 复制配置文件中的解析函数
def parse_rtol_atol(env_str: str):
    rtol, atol = None, None
    if not env_str.strip():
        return rtol, atol
    
    parts = [p.strip() for p in env_str.split(",") if p.strip()]
    for part in parts:
        match = re.match(r"^(rtol|atol)\s*=\s*([0-9.eE+-]+)$", part, re.IGNORECASE)
        if not match:
            continue
        
        key, value_str = match.groups()
        try:
            value = float(value_str)
            if key.lower() == "rtol":
                rtol = value
            elif key.lower() == "atol":
                atol = value
        except ValueError:
            continue
    
    return rtol, atol

# 测试函数
def test_environment_variables():
    print("测试环境变量解析")
    
    # 测试默认情况
    print("\n1. 测试默认情况（未设置环境变量）")
    if "INDUCTOR_ASCEND_CHECK_ACCURACY" in os.environ:
        del os.environ["INDUCTOR_ASCEND_CHECK_ACCURACY"]
    if "INDUCTOR_ASCEND_CHECK_ACCURACY_RTOL_ATOL" in os.environ:
        del os.environ["INDUCTOR_ASCEND_CHECK_ACCURACY_RTOL_ATOL"]
    
    check_accuracy = os.environ.get("INDUCTOR_ASCEND_CHECK_ACCURACY", False)
    print(f"   check_accuracy: {check_accuracy}")
    
    # 测试启用精度校验
    print("\n2. 测试启用精度校验")
    os.environ["INDUCTOR_ASCEND_CHECK_ACCURACY"] = "1"
    check_accuracy = os.environ.get("INDUCTOR_ASCEND_CHECK_ACCURACY", False)
    print(f"   check_accuracy: {check_accuracy}")
    
    # 测试设置自定义阈值
    print("\n3. 测试设置自定义阈值")
    os.environ["INDUCTOR_ASCEND_CHECK_ACCURACY_RTOL_ATOL"] = "rtol=1e-6,atol=1e-7"
    env_tol_str = os.environ.get("INDUCTOR_ASCEND_CHECK_ACCURACY_RTOL_ATOL", "")
    rtol, atol = parse_rtol_atol(env_tol_str)
    print(f"   rtol: {rtol}")
    print(f"   atol: {atol}")
    
    # 测试禁用精度校验
    print("\n4. 测试禁用精度校验")
    os.environ["INDUCTOR_ASCEND_CHECK_ACCURACY"] = "0"
    check_accuracy = os.environ.get("INDUCTOR_ASCEND_CHECK_ACCURACY", False)
    print(f"   check_accuracy: {check_accuracy}")
    
    # 清理环境变量
    if "INDUCTOR_ASCEND_CHECK_ACCURACY" in os.environ:
        del os.environ["INDUCTOR_ASCEND_CHECK_ACCURACY"]
    if "INDUCTOR_ASCEND_CHECK_ACCURACY_RTOL_ATOL" in os.environ:
        del os.environ["INDUCTOR_ASCEND_CHECK_ACCURACY_RTOL_ATOL"]
    print("\n5. 清理环境变量完成")

if __name__ == "__main__":
    test_environment_variables()
