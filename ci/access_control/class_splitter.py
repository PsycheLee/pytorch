# -*- coding: UTF-8 -*-
"""
测试类级别粒度拆分工具（方案B）

对估算耗时超过阈值的"慢文件"，通过 AST 解析提取其测试类列表，
将每个类作为独立调度单元参与 Bin-Packing，从而打破单文件耗时瓶颈。

调度单元格式（字符串）：
  文件级："/path/to/test_xxx.py"
  类级：  "/path/to/test_xxx.py::TestClassName"

命令生成时，类级单元会附加 "--" "-k" "TestClassName" 参数实现精准过滤。
"""

import ast
import logging
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

# 慢文件阈值（秒）：估算耗时超过此值的文件才做类级拆分
SLOW_FILE_THRESHOLD = 300.0

# 文件行数上限：超出则跳过 AST 解析，避免长时间阻塞调度阶段
_MAX_LINES_FOR_AST = 50000

# 类级单元分隔符（与 pytest node ID 格式保持一致）
CLASS_SEPARATOR = "::"


def split_slow_file_by_class(
    file_path: str,
    estimated_time: float,
    threshold: float = SLOW_FILE_THRESHOLD
) -> List[str]:
    """
    对单个测试文件尝试类级拆分。

    若文件估算耗时低于 threshold，或 AST 解析失败，或文件内无可识别的测试类，
    则返回原文件路径的单元素列表（降级为文件级调度）。

    Args:
        file_path:      测试文件绝对路径
        estimated_time: 该文件的预估执行时间（秒）
        threshold:      触发类级拆分的耗时阈值（秒）

    Returns:
        调度单元列表，每个元素为 "file_path" 或 "file_path::ClassName"
    """
    # 耗时未超过阈值，不做拆分
    if estimated_time < threshold:
        return [file_path]

    class_names = _extract_test_classes(file_path)

    # 解析失败或无测试类，降级为文件级
    if not class_names:
        logger.info("文件 %s 解析无测试类，保持文件级调度（估算耗时 %.1f s）", file_path, estimated_time)
        return [file_path]

    units = ["{}{}{}" .format(file_path, CLASS_SEPARATOR, cls) for cls in class_names]
    logger.info(
        "慢文件 %s（估算 %.1f s）拆分为 %d 个类级单元",
        file_path, estimated_time, len(units)
    )
    return units


def parse_unit(unit: str):
    """
    解析调度单元字符串，返回 (file_path, class_name_or_None)。

    Args:
        unit: 调度单元字符串

    Returns:
        (file_path: str, class_name: str or None)
    """
    if CLASS_SEPARATOR in unit:
        idx = unit.index(CLASS_SEPARATOR)
        return unit[:idx], unit[idx + len(CLASS_SEPARATOR):]
    return unit, None


def get_file_path(unit: str) -> str:
    """从调度单元字符串中提取文件路径部分。"""
    file_path, _ = parse_unit(unit)
    return file_path


# ────────────────────── 内部实现 ──────────────────────────────────

def _extract_test_classes(file_path: str) -> Optional[List[str]]:
    """
    通过 AST 解析提取测试文件中所有测试类的名称。

    测试类判断标准（满足其一即可）：
    1. 类名以 "Test" 开头
    2. 基类含 "TestCase"、"TestBase" 或 "MultiProcess" 关键字

    Args:
        file_path: 测试文件路径

    Returns:
        测试类名列表；文件不存在、解析失败或无测试类时返回 None
    """
    p = Path(file_path)
    if not p.exists():
        logger.warning("文件不存在，跳过类解析: %s", file_path)
        return None

    try:
        source = p.read_text(encoding='utf-8', errors='ignore')
    except OSError as exc:
        logger.warning("读取文件失败（%s）: %s", file_path, exc)
        return None

    # 超大文件跳过 AST 解析，避免阻塞调度阶段
    if source.count('\n') > _MAX_LINES_FOR_AST:
        logger.info("文件行数超过上限 %d，跳过 AST 解析: %s", _MAX_LINES_FOR_AST, file_path)
        return None

    try:
        tree = ast.parse(source, filename=str(p))
    except SyntaxError as exc:
        logger.warning("AST 解析失败（%s）: %s", file_path, exc)
        return None

    test_classes = [
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and _is_test_class(node)
    ]

    return test_classes if test_classes else None


def _is_test_class(class_node: ast.ClassDef) -> bool:
    """
    判断 AST 类节点是否为测试类。

    判断标准（满足其一）：
    1. 类名以 "Test" 开头
    2. 基类名含 TestCase / TestBase / MultiProcess 关键字
    """
    if class_node.name.startswith("Test"):
        return True

    _TEST_BASE_KEYWORDS = ("TestCase", "TestBase", "MultiProcess")
    for base in class_node.bases:
        base_name = _get_base_name(base)
        if base_name and any(kw in base_name for kw in _TEST_BASE_KEYWORDS):
            return True

    return False


def _get_base_name(node: ast.expr) -> Optional[str]:
    """从 AST 基类节点提取类名字符串（支持 Name 和 Attribute 两种形式）。"""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None
