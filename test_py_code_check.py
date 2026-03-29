#!/usr/bin/env python3
"""
自动生成 C++ 文件并执行 clang-format + clang-tidy 检查
同时对本脚本执行 flake8 + mypy 代码规范检查
"""
import subprocess
import sys
from pathlib import Path

# 配置项
CPP_FILE_NAME = "test_code.cpp"
# Clang 工具命令（根据你的环境调整版本，如 clang-format-18）
CLANG_FORMAT_CMD = "clang-format"
CLANG_TIDY_CMD = "clang-tidy"

def create_cpp_file() -> None:
    """创建一个包含常见代码问题的 C++ 测试文件，用于触发检查工具"""
    cpp_code = """#include <iostream>
int main(){int a=10;std::cout<<a<<std::endl;return 0;}
"""
    # 写入文件
    Path(CPP_FILE_NAME).write_text(cpp_code, encoding="utf-8")
    print(f"✅ 已创建 C++ 测试文件：{CPP_FILE_NAME}\n")

def run_clang_format() -> bool:
    """运行 clang-format 检查代码格式，返回是否通过"""
    print("=" * 50)
    print("🔍 开始执行 clang-format 代码格式化检查...")
    try:
        # --dry-run：只检查不修改；-Werror：将警告转为错误
        result = subprocess.run(
            [CLANG_FORMAT_CMD, "--dry-run", "-Werror", CPP_FILE_NAME],
            capture_output=True,
            text=True,
            encoding="utf-8"
        )
        if result.returncode == 0:
            print("✅ clang-format 检查通过！")
            return True
        else:
            print("❌ clang-format 发现格式问题：")
            print(result.stderr or result.stdout)
            return False
    except FileNotFoundError:
        print("❌ 错误：未找到 clang-format，请先安装 LLVM 工具链")
        return False

def run_clang_tidy() -> bool:
    """运行 clang-tidy 代码静态检查，返回是否通过"""
    print("\n" + "=" * 50)
    print("🔍 开始执行 clang-tidy 代码静态检查...")
    try:
        # --warnings-as-errors：警告=错误；检查所有警告
        result = subprocess.run(
            [CLANG_TIDY_CMD, CPP_FILE_NAME, "--warnings-as-errors=*"],
            capture_output=True,
            text=True,
            encoding="utf-8"
        )
        # clang-tidy 无错误时 returncode=0
        if result.returncode == 0:
            print("✅ clang-tidy 检查通过！")
            return True
        else:
            print("❌ clang-tidy 发现代码问题：")
            print(result.stderr or result.stdout)
            return False
    except FileNotFoundError:
        print("❌ 错误：未找到 clang-tidy，请先安装 LLVM 工具链")
        return False

def run_python_checks() -> bool:
    """对当前脚本执行 flake8 + mypy 检查"""
    script_path = Path(__file__).resolve()
    print("\n" + "=" * 50)
    print("🐍 开始检查 Python 代码规范（flake8 + mypy）...")

    # 检查 flake8
    flake8_ok = True
    try:
        subprocess.run([sys.executable, "-m", "flake8", str(script_path)], check=True, capture_output=True)
        print("✅ flake8 检查通过")
    except subprocess.CalledProcessError:
        print("❌ flake8 发现代码规范问题")
        flake8_ok = False
    except FileNotFoundError:
        print("⚠️  未安装 flake8，跳过检查")

    # 检查 mypy
    mypy_ok = True
    try:
        subprocess.run([sys.executable, "-m", "mypy", str(script_path)], check=True, capture_output=True)
        print("✅ mypy 类型检查通过")
    except subprocess.CalledProcessError:
        print("❌ mypy 发现类型错误")
        mypy_ok = False
    except FileNotFoundError:
        print("⚠️  未安装 mypy，跳过检查")

    return flake8_ok and mypy_ok

def main() -> None:
    """主流程：创建文件 → 检查 C++ → 检查 Python"""
    # 1. 创建 C++ 文件
    create_cpp_file()

    # 2. 执行 C++ 检查
    cpp_checks_pass = run_clang_format() and run_clang_tidy()

    # 3. 执行 Python 检查
    python_checks_pass = run_python_checks()

    # 4. 最终结果
    print("\n" + "=" * 50)
    if cpp_checks_pass and python_checks_pass:
        print("🎉 所有检查全部通过！")
        sys.exit(0)
    else:
        print("⚠️  部分检查未通过，请修复后重试")
        sys.exit(1)

if __name__ == "__main__":
    main()
