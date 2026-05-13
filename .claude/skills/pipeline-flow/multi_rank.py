"""
NPU 用例占卡数量判断工具

给定测试用例 ID，返回所需 NPU 卡数：
  0  → 不需要 NPU 卡（纯 mock/Python 测试）
  1  → 需要 1 张 NPU 卡（单卡计算测试）
  N  → 需要 N 张 NPU 卡（N ≥ 2，分布式/多卡测试）

用例 ID 格式支持：
  path/to/test_file.py                          → 文件级（返回文件内最大卡数）
  path/to/test_file.py::ClassName::test_method  → 方法级（精确返回该方法卡数）
  path/to/test_file.py::test_method             → 方法级（无 class 名）
"""

import re
import os
from pathlib import Path
from typing import Optional, Tuple


# ─────────────────────────── 正则模式 ───────────────────────────

# @skipIfUnsupportMultiNPU(N) 装饰器
_RE_SKIP_MULTI_NPU = re.compile(r'@skipIfUnsupportMultiNPU\((\d+)\)')

# 类定义行（支持多重继承）
_RE_CLASS_DEF = re.compile(r'^class\s+(\w+)\s*\(([^)]*)\)\s*:')

# setUp 中 device_count() < N 的检查
_RE_SETUP_DEVICE_CHECK = re.compile(r'device_count\(\)\s*<\s*(\d+)')

# 真实 NPU 硬件调用特征
_NPU_HARDWARE_PATTERNS = [
    re.compile(r'\.npu\(\)'),
    re.compile(r'''device\s*=\s*['"]npu'''),
    re.compile(r'torch\.npu\.set_device\('),
    re.compile(r'torch_npu\.npu\.set_device\('),
    re.compile(r'torch\.npu\.Stream\('),
    re.compile(r'torch\.npu\.Event\('),
    re.compile(r'torch\.npu\.synchronize\('),
    re.compile(r'torch\.npu\.set_option\('),
    re.compile(r'torch\.npu\.set_compile_mode\('),
    re.compile(r'pin_memory\s*=\s*True'),
    re.compile(r'create_common_tensor\('),
    re.compile(r'get_soc_version\('),
    re.compile(r'torch\.device\([\'"]npu'),
]

# mock 拦截迹象
_MOCK_PATTERNS = [
    re.compile(r'from unittest\.mock import'),
    re.compile(r'import unittest\.mock'),
    re.compile(r'MagicMock\(\)'),
    re.compile(r'mock\.patch\('),
    re.compile(r'@patch\('),
]


# ─────────────────────────── 主函数 ───────────────────────────

def get_test_card_count(test_id: str, test_root: Optional[str] = None) -> int:
    """
    给定测试用例 ID，返回所需 NPU 卡数量。

    Args:
        test_id:   测试用例 ID
                   格式1: "path/to/test_file.py"
                   格式2: "path/to/test_file.py::ClassName::test_method"
                   格式3: "path/to/test_file.py::test_method"
        test_root: 测试根目录（可选，未指定时相对于当前工作目录解析）

    Returns:
        0  不需要 NPU 卡
        1  需要 1 张 NPU 卡
        N  需要 N 张 NPU 卡（N ≥ 2）
    """
    file_path, class_name, method_name = _parse_test_id(test_id, test_root)

    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            source = f.read()
    except OSError as e:
        raise FileNotFoundError(f"无法读取测试文件: {file_path}") from e

    lines = source.splitlines()

    # ── 规则1：方法级 @skipIfUnsupportMultiNPU(N) ──
    if method_name:
        n = _get_method_skip_card(lines, method_name)
        if n is not None:
            return n

    # ── 规则2：类级 MultiProcessTestCase + world_size ──
    if class_name or method_name:
        target_class = class_name or _find_class_of_method(lines, method_name)
        if target_class:
            n = _get_multiprocess_world_size(lines, target_class)
            if n is not None:
                return n

    # ── 规则3：setUp 中 device_count() < N 检查 ──
    n = _get_setup_device_card(source)
    if n is not None:
        return n

    # ── 文件级：扫描所有方法的 @skipIfUnsupportMultiNPU，返回最大值 ──
    # （仅在未指定具体方法时使用）
    if not method_name:
        max_n = _get_file_max_card(lines)
        if max_n and max_n >= 2:
            return max_n

    # ── 文件级：扫描 MultiProcessTestCase 继承（未指定方法时）──
    if not method_name:
        n = _get_file_multiprocess_card(lines)
        if n is not None:
            return n

    # ── 文件级：mp.spawn(nprocs=N) 多进程多卡模式 ──
    if not method_name:
        n = _get_mpspawn_card(source)
        if n is not None and n >= 2:
            return n

    # ── 规则4：文件有真实 NPU 硬件调用 → 1 卡 ──
    if _has_real_npu_ops(source):
        return 1

    # ── 规则4b：本地 import 的模块有 NPU 硬件调用 → 1 卡 ──
    if _local_imports_have_npu(file_path):
        return 1

    # ── 默认：0 卡 ──
    return 0


# ─────────────────────────── 解析工具 ───────────────────────────

def _parse_test_id(
    test_id: str, test_root: Optional[str]
) -> Tuple[Path, Optional[str], Optional[str]]:
    """解析测试 ID，返回 (文件路径, 类名, 方法名)"""
    parts = test_id.split("::")
    file_part = parts[0].strip()
    class_name: Optional[str] = None
    method_name: Optional[str] = None

    if len(parts) == 3:
        class_name = parts[1].strip() or None
        method_name = parts[2].strip() or None
    elif len(parts) == 2:
        token = parts[1].strip()
        # 大写开头视为类名，test_ 开头视为方法名
        if token and token[0].isupper():
            class_name = token
        else:
            method_name = token

    if file_part and not file_part.endswith(".py"):
        file_part += ".py"

    candidate = Path(file_part)
    if candidate.is_absolute() and candidate.exists():
        return candidate, class_name, method_name

    if test_root:
        p = Path(test_root) / file_part
        if p.exists():
            return p, class_name, method_name

    p = Path.cwd() / file_part
    if p.exists():
        return p, class_name, method_name

    return candidate, class_name, method_name


# ─────────────────── 规则1：方法级装饰器 ────────────────────────

def _get_method_skip_card(lines: list, method_name: str) -> Optional[int]:
    """
    在文件中找到指定方法，返回其 @skipIfUnsupportMultiNPU(N) 的 N 值。
    向上最多扫描 10 行（装饰器堆叠区）。
    """
    target_pattern = re.compile(
        r'^\s{0,8}def\s+' + re.escape(method_name) + r'\s*\('
    )

    for i, line in enumerate(lines):
        if target_pattern.match(line):
            start = max(0, i - 10)
            for dec_line in reversed(lines[start:i]):
                stripped = dec_line.strip()
                if not stripped:
                    continue
                if not stripped.startswith('@') and not stripped.startswith('#'):
                    break  # 遇到非装饰器行则停止
                m = _RE_SKIP_MULTI_NPU.search(stripped)
                if m:
                    return int(m.group(1))
    return None


def _get_file_max_card(lines: list) -> Optional[int]:
    """扫描文件内所有 @skipIfUnsupportMultiNPU(N)，返回最大的 N；无则返回 None。"""
    max_n = None
    for line in lines:
        m = _RE_SKIP_MULTI_NPU.search(line)
        if m:
            n = int(m.group(1))
            if max_n is None or n > max_n:
                max_n = n
    return max_n


# ─────────────────── 规则2：MultiProcessTestCase ─────────────────

def _find_class_of_method(lines: list, method_name: str) -> Optional[str]:
    """找到包含指定方法的类名"""
    target_pattern = re.compile(
        r'^\s{4,8}def\s+' + re.escape(method_name) + r'\s*\('
    )
    current_class = None
    for line in lines:
        m = _RE_CLASS_DEF.match(line)
        if m:
            current_class = m.group(1)
        if target_pattern.match(line):
            return current_class
    return None


def _get_multiprocess_world_size(lines: list, class_name: str) -> Optional[int]:
    """
    若 class_name 的继承链含 MultiProcessTestCase，
    返回该类（或其父类）定义的 world_size 值。
    """
    # 找到类定义
    class_start = None
    class_bases = ""
    for i, line in enumerate(lines):
        m = _RE_CLASS_DEF.match(line)
        if m and m.group(1) == class_name:
            class_start = i
            class_bases = m.group(2)
            break

    if class_start is None:
        return None

    # 判断是否直接或间接继承 MultiProcessTestCase
    direct_inherits = "MultiProcessTestCase" in class_bases
    parent_inherits = False
    if not direct_inherits:
        parent_names = [b.strip().split(".")[-1] for b in class_bases.split(",")]
        for parent in parent_names:
            if parent and _class_inherits_multiprocess(lines, parent):
                parent_inherits = True
                break

    if not direct_inherits and not parent_inherits:
        return None

    # 在类体内找 world_size
    ws = _find_class_world_size_in_file(lines, class_name)
    if ws is not None:
        return ws

    # 在父类中找 world_size
    parent_names = [b.strip().split(".")[-1] for b in class_bases.split(",")]
    for parent in parent_names:
        if parent and parent != "MultiProcessTestCase":
            ws = _find_class_world_size_in_file(lines, parent)
            if ws is not None:
                return ws

    # MultiProcessTestCase 默认 world_size = 4
    return 4


def _class_inherits_multiprocess(lines: list, class_name: str) -> bool:
    """判断 class_name 是否直接继承 MultiProcessTestCase"""
    for line in lines:
        m = _RE_CLASS_DEF.match(line)
        if m and m.group(1) == class_name:
            return "MultiProcessTestCase" in m.group(2)
    return False


def _find_class_world_size_in_file(lines: list, class_name: str) -> Optional[int]:
    """
    在文件中找到 class_name，在其类体内提取 world_size 的数值。
    支持：
      world_size = 2        # 类属性
      @property
      def world_size(self):
          return 2          # property 返回值
    """
    in_class = False
    in_world_size_prop = False

    for line in lines:
        m = _RE_CLASS_DEF.match(line)
        if m:
            if m.group(1) == class_name:
                in_class = True
                in_world_size_prop = False
                continue
            elif in_class:
                break  # 遇到下一个类定义，退出

        if not in_class:
            continue

        stripped = line.strip()

        # 类属性：world_size = N
        m2 = re.match(r'world_size\s*=\s*(\d+)', stripped)
        if m2:
            return int(m2.group(1))

        # property 定义
        if re.match(r'def\s+world_size\b', stripped):
            in_world_size_prop = True
            continue

        if in_world_size_prop:
            m2 = re.match(r'return\s+(\d+)', stripped)
            if m2:
                return int(m2.group(1))
            if stripped.startswith('def '):
                in_world_size_prop = False

    return None


def _get_file_multiprocess_card(lines: list) -> Optional[int]:
    """
    文件级扫描：找到所有继承 MultiProcessTestCase 的类，
    返回其中 world_size 的最大值。
    """
    max_n = None
    for line in lines:
        m = _RE_CLASS_DEF.match(line)
        if m:
            class_name = m.group(1)
            bases = m.group(2)
            # 直接继承 MultiProcessTestCase
            if "MultiProcessTestCase" in bases:
                ws = _find_class_world_size_in_file(lines, class_name)
                n = ws if ws is not None else 4  # 默认 world_size=4
                if max_n is None or n > max_n:
                    max_n = n
    return max_n


def _get_mpspawn_card(source: str) -> Optional[int]:
    """
    检测 mp.spawn(nprocs=N) 多进程启动模式，N > 1 时返回 N。
    支持两种写法：
      mp.spawn(fn, nprocs=2, ...)            # 字面值
      world_size = 2; mp.spawn(fn, nprocs=world_size, ...)  # 变量引用
    """
    if not re.search(r'mp\.spawn\(', source):
        return None

    # 字面值：nprocs=N
    m = re.search(r'mp\.spawn\([^)]*nprocs\s*=\s*(\d+)', source)
    if m:
        n = int(m.group(1))
        return n if n > 1 else None

    # 变量引用：nprocs=world_size，且文件中有 world_size = N
    if re.search(r'nprocs\s*=\s*world_size', source):
        m2 = re.search(r'(?:^|\n)\s*world_size\s*=\s*(\d+)', source)
        if m2:
            n = int(m2.group(1))
            return n if n > 1 else None

    return None


def _local_imports_have_npu(file_path: Path) -> bool:
    """
    检查当前文件所在目录中被本地 import 的模块，
    若其中有 NPU 硬件调用特征则返回 True（一层深度）。
    """
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            source = f.read()
    except OSError:
        return False

    parent_dir = file_path.parent
    # 找到 "from xxx import" 或 "import xxx" 中的纯本地模块名（不含 '.'）
    local_names = set()
    for m in re.finditer(r'^from\s+(\w+)\s+import', source, re.MULTILINE):
        local_names.add(m.group(1))
    for m in re.finditer(r'^import\s+(\w+)\s*$', source, re.MULTILINE):
        local_names.add(m.group(1))

    for name in local_names:
        local_file = parent_dir / f"{name}.py"
        if not local_file.exists():
            continue
        try:
            with open(local_file, 'r', encoding='utf-8', errors='ignore') as f:
                local_src = f.read()
        except OSError:
            continue
        npu_hits = sum(len(p.findall(local_src)) for p in _NPU_HARDWARE_PATTERNS)
        if npu_hits > 0:
            return True

    return False


# ─────────────────── 规则3：setUp device_count 检查 ──────────────

def _get_setup_device_card(source: str) -> Optional[int]:
    """
    在文件中找到 setUp 方法，若其内有 device_count() < N 的 raise/SkipTest，
    返回 N（即所需最小卡数）。
    """
    in_setup = False
    setup_pattern = re.compile(r'^\s{4,8}def\s+setUp\s*\(')
    next_method_pattern = re.compile(r'^\s{4,8}def\s+\w')

    max_n = None
    for line in source.splitlines():
        if setup_pattern.match(line):
            in_setup = True
            continue
        if in_setup:
            if next_method_pattern.match(line) and 'setUp' not in line:
                in_setup = False
                break
            m = _RE_SETUP_DEVICE_CHECK.search(line)
            if m:
                n = int(m.group(1))
                if max_n is None or n > max_n:
                    max_n = n
    return max_n


# ─────────────────── 规则4：NPU 硬件调用检测 ─────────────────────

def _has_real_npu_ops(source: str) -> bool:
    """
    判断文件是否包含未被 mock 拦截的真实 NPU 硬件调用。

    策略：
    1. 统计 NPU 硬件调用特征出现次数
    2. 统计 mock 拦截特征出现次数
    3. NPU 次数 > 0 且 NPU 次数 > mock 次数 → 认为有真实 NPU 调用
       （此启发式在边界情况可能不精确，但覆盖 99% 实际情况）
    """
    npu_hits = sum(len(p.findall(source)) for p in _NPU_HARDWARE_PATTERNS)
    if npu_hits == 0:
        return False

    mock_hits = sum(len(p.findall(source)) for p in _MOCK_PATTERNS)
    if mock_hits == 0:
        return True

    # NPU 调用远多于 mock 特征：有真实 NPU 调用
    if npu_hits > mock_hits * 2:
        return True

    # 逐行精确检查：关键 NPU 操作（.npu() / device="npu" / set_device）
    # 若在非 mock/stub 行出现，则认为是真实调用
    core_patterns = [
        _NPU_HARDWARE_PATTERNS[0],  # .npu()
        _NPU_HARDWARE_PATTERNS[1],  # device="npu"
        _NPU_HARDWARE_PATTERNS[2],  # torch.npu.set_device
        _NPU_HARDWARE_PATTERNS[3],  # torch_npu.npu.set_device
    ]
    for line in source.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        # 跳过 mock/stub 赋值行
        if re.match(r'(torch_npu\._C\.|stub_|mock_)', stripped):
            continue
        if 'mock' in stripped.lower() or 'patch' in stripped.lower():
            continue
        for p in core_patterns:
            if p.search(stripped):
                return True

    return npu_hits > mock_hits


# ─────────────────────────── 命令行入口 ───────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法: python multi_rank.py <test_id> [test_root]")
        print()
        print("示例:")
        print("  python multi_rank.py test/npu/test_c10d.py")
        print("  python multi_rank.py test/npu/test_sanitizer.py")
        print("  python multi_rank.py test/distributed/test_device_mesh.py::DeviceMeshTestFourGPU::test_get_local_rank")
        print("  python multi_rank.py test/distributed/test_allreduce.py::HcomAllReduceTest::test_dist_all_reduce")
        sys.exit(1)

    test_id = sys.argv[1]
    test_root = sys.argv[2] if len(sys.argv) > 2 else None

    try:
        count = get_test_card_count(test_id, test_root)
        print(f"测试用例: {test_id}")
        print(f"所需 NPU 卡数: {count}")
    except FileNotFoundError as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)
