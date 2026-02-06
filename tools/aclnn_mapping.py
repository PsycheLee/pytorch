#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parse mapping: Torch (Python API) -> ATen op/schema -> ACLNN operator.

用法示例：
    python tools/aclnn_mapping.py \
        --src-root /home/marui/code/pytorch \
        --format json > aclnn_mapping.json
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import yaml  # type: ignore[import]
except ImportError:
    yaml = None


# ---------- 解析 ATen schema 层 ----------

def _add_schema_entry(
    result: Dict[str, Dict[str, Any]],
    name: str,
    schema: str,
    tag: Optional[str] = None,
) -> None:
    entry = result.setdefault(name, {"schemas": [], "tags": set()})
    if schema not in entry["schemas"]:
        entry["schemas"].append(schema)
    if tag is not None:
        entry["tags"].add(tag)


def parse_npu_native_functions(yaml_path: Path):
    """
    解析 NPU 自己的 npu_native_functions.yaml。

    返回:
        {
          "copy_": {
              "schemas": [
                  "copy_(Tensor(a!) self, Tensor src, bool non_blocking=False) -> Tensor(a!)"
              ],
              "tags": ["npu:supported", "npu:custom"]
          },
          ...
        }
    """
    if not yaml_path.is_file():
        return {}

    if yaml is None:
        print(f"WARNING: PyYAML 未安装，跳过 {yaml_path}")
        return {}

    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    result: dict = {}

    # 这两个 key 的结构：列表元素可以是 string 或 dict
    for section in ("supported", "custom"):
        items = data.get(section) or []
        for item in items:
            if isinstance(item, str):
                # 仅有 func 名（无参数信息），当作 "name" schema
                func_name = item
                _add_schema_entry(result, func_name, func_name, f"npu:{section}")
            elif isinstance(item, dict):
                func = item.get("func")
                if not func:
                    continue
                # func 一般是 "name" 或 "name.overload" 或带参数的完整 schema
                # 取 name 部分（以 '(' 或 '.' 之前为 name）
                m = re.match(r"([^\(\.]+)", func)
                if not m:
                    continue
                name = m.group(1)
                _add_schema_entry(result, name, func, f"npu:{section}")

    # 把 tags 里的 set 转为 list，便于 JSON 序列化
    for v in result.values():
        v["tags"] = sorted(v["tags"])

    return result


def parse_aten_native_functions(aten_yaml_path: Path) -> Dict[str, Dict[str, Any]]:
    """
    解析 PyTorch 主仓库的 aten/native/native_functions.yaml（全量 ATen IR）。

    这里不关心 dispatch / backend，只关心 func 字段的 schema。

    返回格式与 parse_npu_native_functions 类似：
        {
          "add": {
              "schemas": [
                  "add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor",
                  "add.Scalar(Tensor self, Scalar other, Scalar alpha=1) -> Tensor",
              ],
              "tags": ["aten:native"]
          },
          ...
        }
    """
    if not aten_yaml_path.is_file():
        return {}

    if yaml is None:
        print(f"WARNING: PyYAML 未安装，跳过 {aten_yaml_path}")
        return {}

    with aten_yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, list):
        # 老版本 / 特殊版本格式不匹配时直接跳过
        return {}

    result: Dict[str, Dict[str, Any]] = {}

    for item in data:
        if not isinstance(item, dict):
            continue
        func = item.get("func")
        if not func:
            continue
        m = re.match(r"([^\(\.]+)", func)
        if not m:
            continue
        name = m.group(1)
        _add_schema_entry(result, name, func, "aten:native")

    # 把 tags 的 set 转成 list
    for v in result.values():
        v["tags"] = sorted(v["tags"])

    return result


# ---------- 解析 C++ 中 ACLNN 使用 ----------

# 专门用于 op_api：NPUNativeOpApiFunctions::<op>，用于构建 ATen->ACLNN 映射
FUNC_SIG_RE = re.compile(
    r"""
    NPUNativeOpApiFunctions::      # 命名空间 + 类
    (?P<name>\w+)                  # 函数名（基本等于 ATen op 名）
    \s*\(                          # 左括号
    """,
    re.VERBOSE,
)

# 宏中使用的 ACLNN 名称，如：
#   EXEC_NPU_CMD(aclnnInplaceCopy, dst, src);
#   EXEC_NPU_CMD_V1(aclnnInplaceCopy, ...);
#   EXEC_NPU_CMD_V2(aclnnInplaceCopy, ...);
#   DO_COMPATIBILITY(aclnnInplaceCopy, NPUNativeFunctions::copy_(...));
ACLNN_IN_MACRO_RE = re.compile(
    r"""
    (EXEC_NPU_CMD(?:_V1|_V2)?|DO_COMPATIBILITY)   # 宏名
    \s*\(\s*
    (?P<aclnn>aclnn\w+)               # 第一个参数是 aclnnXXX
    """,
    re.VERBOSE,
)

# 更通用的 ACLNN 使用匹配，用于“全仓库级别统计 ACLNN 使用”
ACLNN_EXEC_RE = re.compile(
    r"""
    (EXEC_NPU_CMD(?:_V1|_V2)?|DO_COMPATIBILITY)   # 宏名
    \s*\(\s*
    (?P<aclnn>aclnn\w+)               # 第一个参数是 aclnnXXX
    """,
    re.VERBOSE,
)

ACLNN_GETOPAPI_RE = re.compile(
    r"""
    GetOpApiFuncAddr
    \(\s*"
    (?P<aclnn>aclnn\w+)"
    """,
    re.VERBOSE,
)

ACLNN_GETFUNC_RE = re.compile(
    r"""
    GET_FUNC
    \(\s*
    (?P<aclnn>aclnn\w+)
    \s*\)
    """,
    re.VERBOSE,
)


def extract_functions_and_aclnn_from_cpp(content: str):
    """
    从单个 C++ 源文件内容中提取：
    {
      "copy_": {"aclnn_ops": ["aclnnInplaceCopy", "aclnnComplex"]},
      ...
    }
    通过非常简单的 brace 匹配来界定函数体范围。
    """
    result = {}

    for m in FUNC_SIG_RE.finditer(content):
        func_name = m.group("name")
        start = m.start()

        # 简单的 brace 匹配从函数起点往后找到对应 '}'，作为函数体范围。
        brace_level = 0
        body_start = content.find("{", start)
        if body_start == -1:
            continue
        i = body_start
        body_end = None
        while i < len(content):
            if content[i] == "{":
                brace_level += 1
            elif content[i] == "}":
                brace_level -= 1
                if brace_level == 0:
                    body_end = i
                    break
            i += 1
        if body_end is None:
            # 未正确匹配到，跳过
            continue

        body = content[body_start:body_end]

        aclnn_ops = set()
        for mm in ACLNN_IN_MACRO_RE.finditer(body):
            aclnn_ops.add(mm.group("aclnn"))

        if aclnn_ops:
            entry = result.setdefault(func_name, {"aclnn_ops": set()})
            entry["aclnn_ops"].update(aclnn_ops)

    # 把 set 转 list
    for v in result.values():
        v["aclnn_ops"] = sorted(v["aclnn_ops"])

    return result


def scan_op_api_cpp(root: Path):
    """
    扫描 torch_npu/csrc/aten/ops/op_api 下的所有 .cpp。
    返回:
      {
        "copy_": {
            "aclnn_ops": [...],
            "cpp_locations": ["/abs/path/CopyKernelOpApi.cpp", ...]
        },
        ...
      }
    """
    op_api_dir = root / "torch_npu" / "csrc" / "aten" / "ops" / "op_api"
    mapping = {}

    if not op_api_dir.is_dir():
        return mapping

    for cpp_path in op_api_dir.rglob("*.cpp"):
        try:
            content = cpp_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        func_map = extract_functions_and_aclnn_from_cpp(content)
        for func_name, info in func_map.items():
            entry = mapping.setdefault(
                func_name,
                {"aclnn_ops": set(), "cpp_locations": set()},
            )
            entry["aclnn_ops"].update(info["aclnn_ops"])
            entry["cpp_locations"].add(str(cpp_path.resolve()))

    # set -> list
    for v in mapping.values():
        v["aclnn_ops"] = sorted(v["aclnn_ops"])
        v["cpp_locations"] = sorted(v["cpp_locations"])

    return mapping


def scan_opplugin_opapi(root: Path) -> Dict[str, Dict[str, Any]]:
    """
    扫描 third_party/op-plugin/op_plugin/ops/opapi 下的所有 .cpp，
    提取 namespace op_api 内的函数与其使用的 ACLNN。

    返回:
      {
        "adaptive_avg_pool2d": {
            "aclnn_ops": [...],
            "cpp_locations": ["/abs/path/AdaptiveAvgPool2dKernelNpuOpApi.cpp", ...]
        },
        ...
      }
    """
    opapi_dir = (
        root
        / "third_party"
        / "op-plugin"
        / "op_plugin"
        / "ops"
        / "opapi"
    )
    mapping: Dict[str, Dict[str, Any]] = {}

    if not opapi_dir.is_dir():
        return mapping

    for cpp_path in opapi_dir.rglob("*.cpp"):
        try:
            content = cpp_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        func_map = extract_opplugin_opapi_aclnn_from_cpp(content)
        for func_name, info in func_map.items():
            entry = mapping.setdefault(
                func_name,
                {"aclnn_ops": set(), "cpp_locations": set()},
            )
            entry["aclnn_ops"].update(info["aclnn_ops"])
            entry["cpp_locations"].add(str(cpp_path.resolve()))

    for v in mapping.values():
        v["aclnn_ops"] = sorted(v["aclnn_ops"])
        v["cpp_locations"] = sorted(v["cpp_locations"])

    return mapping


def extract_opplugin_opapi_aclnn_from_cpp(content: str):
    """
    在 third_party/op-plugin 的 opapi 源文件中提取
    namespace op_api { ... } 里的函数与其使用的 ACLNN。

    我们假设函数定义形如：
        namespace op_api {
        at::Tensor foo(...){
            EXEC_NPU_CMD(aclnnXXX, ...);
        }
        }

    返回:
      {
        "foo": {"aclnn_ops": ["aclnnXXX", ...]},
        ...
      }
    """
    result: Dict[str, Dict[str, Any]] = {}

    # 先粗略定位 namespace op_api 块，减少误匹配
    ns_iter = re.finditer(r"namespace\s+op_api\s*\{", content)
    for ns in ns_iter:
        start = ns.end()
        # 从 namespace 起点做大括号匹配，找到 namespace 结束位置
        brace_level = 1
        i = start
        end = len(content)
        while i < len(content):
            if content[i] == "{":
                brace_level += 1
            elif content[i] == "}":
                brace_level -= 1
                if brace_level == 0:
                    end = i
                    break
            i += 1

        ns_body = content[start:end]

        # 在 namespace body 内匹配函数定义（避免匹配 if/for 等）
        func_def_re = re.compile(
            r"""
            ^\s*
            (?:at::\w+|void|bool|int|double|float|auto)   # 返回类型
            (?:\s*[\&\*])?\s+                             # 可选引用/指针
            (?P<name>\w+)                                 # 函数名
            \s*\(                                         # 左括号
            """,
            re.MULTILINE | re.VERBOSE,
        )

        for fm in func_def_re.finditer(ns_body):
            func_name = fm.group("name")
            fstart = fm.start()

            brace_level = 0
            body_start = ns_body.find("{", fstart)
            if body_start == -1:
                continue
            j = body_start
            body_end = None
            while j < len(ns_body):
                if ns_body[j] == "{":
                    brace_level += 1
                elif ns_body[j] == "}":
                    brace_level -= 1
                    if brace_level == 0:
                        body_end = j
                        break
                j += 1
            if body_end is None:
                continue

            body = ns_body[body_start:body_end]

            aclnn_ops: set[str] = set()
            for mm in ACLNN_IN_MACRO_RE.finditer(body):
                aclnn_ops.add(mm.group("aclnn"))

            if aclnn_ops:
                entry = result.setdefault(func_name, {"aclnn_ops": set()})
                entry["aclnn_ops"].update(aclnn_ops)

    for v in result.values():
        v["aclnn_ops"] = sorted(v["aclnn_ops"])

    return result


# ---------- 全仓库级别：扫描 ACLNN 使用 ----------

def scan_all_aclnn_usages(src_root: Path):
    """
    在整个 NPU 相关目录中统计 ACLNN 使用，返回:
      {
        "aclnnInplaceCopy": {
            "count": 10,
            "usages": [
                {
                    "file": "/abs/path/xxx.cpp",
                    "line": 123,
                    "kind": "EXEC_NPU_CMD/DO_COMPATIBILITY",
                    "snippet": "        EXEC_NPU_CMD(aclnnInplaceCopy, dst, src);"
                },
                ...
            ]
        },
        ...
      }

    目前扫描以下目录（若存在）：
      - torch_npu
      - third_party/op-plugin
    """
    roots = []
    npu_root = src_root / "torch_npu"
    if npu_root.is_dir():
        roots.append(npu_root)
    op_plugin_root = src_root / "third_party" / "op-plugin"
    if op_plugin_root.is_dir():
        roots.append(op_plugin_root)

    if not roots:
        return {}

    result = {}
    exts = {".cpp", ".cc", ".cxx", ".c", ".h", ".hpp"}

    for base in roots:
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix not in exts:
                continue
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            lines = content.splitlines()

            def _record(aclnn_name: str, kind: str, match_start: int):
                # 计算行号 & snippet
                # 行号从 1 开始
                line_no = content.count("\n", 0, match_start) + 1
                snippet = ""
                if 1 <= line_no <= len(lines):
                    snippet = lines[line_no - 1].strip()

                entry = result.setdefault(
                    aclnn_name,
                    {"count": 0, "usages": []},
                )
                entry["count"] += 1
                # 为了避免 JSON 过大，每个算子只保留前若干条详细记录
                if len(entry["usages"]) < 50:
                    entry["usages"].append(
                        {
                            "file": str(path.resolve()),
                            "line": line_no,
                            "kind": kind,
                            "snippet": snippet,
                        }
                    )

            # 宏 EXEC_NPU_CMD/DO_COMPATIBILITY
            for m in ACLNN_EXEC_RE.finditer(content):
                _record(m.group("aclnn"), "EXEC_NPU_CMD/DO_COMPATIBILITY", m.start())

            # GetOpApiFuncAddr("aclnnXXX")
            for m in ACLNN_GETOPAPI_RE.finditer(content):
                _record(m.group("aclnn"), "GetOpApiFuncAddr", m.start())

            # GET_FUNC(aclnnXXX)
            for m in ACLNN_GETFUNC_RE.finditer(content):
                _record(m.group("aclnn"), "GET_FUNC", m.start())

    return result


# ---------- 汇总：ATen -> ACLNN，并附带 Torch Python 推断 ----------

def build_full_mapping(src_root: Path, aten_native_yaml: Optional[Path]):
    """
    汇总 ATen -> ACLNN 映射，返回列表：
    [
      {
        "aten_op": "copy_",
        "schemas": [...],           # 可能为空
        "aclnn_ops": [...],         # 可能为空
        "cpp_locations": [...],     # 可能为空
        "python_api_hint": [
            "torch.Tensor.copy_",
            "torch.copy_ (若存在)"
        ]
      },
      ...
    ]
    """
    npu_yaml_path = src_root / "torch_npu" / "csrc" / "aten" / "npu_native_functions.yaml"
    npu_yaml_info = parse_npu_native_functions(npu_yaml_path)

    aten_yaml_info: Dict[str, Dict[str, Any]] = {}
    if aten_native_yaml is not None:
        aten_yaml_info = parse_aten_native_functions(aten_native_yaml)

    cpp_info_npu = scan_op_api_cpp(src_root)
    cpp_info_opplugin = scan_opplugin_opapi(src_root)

    # all_op_names：全量 ATen op 名（包含只在主仓库、只在 NPU yaml、
    # 只在 NPU op_api、只在 op-plugin opapi 出现的）
    all_op_names = (
        set(npu_yaml_info.keys())
        | set(cpp_info_npu.keys())
        | set(cpp_info_opplugin.keys())
        | set(aten_yaml_info.keys())
    )
    result = []

    for name in sorted(all_op_names):
        npu_y = npu_yaml_info.get(name, {})
        aten_y = aten_yaml_info.get(name, {})
        c_npu = cpp_info_npu.get(name, {})
        c_opplugin = cpp_info_opplugin.get(name, {})

        # 合并来自 ATen 主仓库和 NPU yaml 的 schema
        schemas: List[str] = []
        if aten_y:
            for s in aten_y.get("schemas", []):
                if s not in schemas:
                    schemas.append(s)
        if npu_y:
            for s in npu_y.get("schemas", []):
                if s not in schemas:
                    schemas.append(s)

        # 合并来自 torch_npu op_api 和 op-plugin opapi 的 ACLNN&位置
        aclnn_ops: List[str] = []
        cpp_locations: List[str] = []
        for src in (c_npu, c_opplugin):
            for a in src.get("aclnn_ops", []):
                if a not in aclnn_ops:
                    aclnn_ops.append(a)
            for p in src.get("cpp_locations", []):
                if p not in cpp_locations:
                    cpp_locations.append(p)

        # 非精确：基于名字给一个 Python API 的提示
        python_hints = []
        # 大部分 ATen 算子会有 tensor 方法
        python_hints.append(f"torch.Tensor.{name}")
        # 某些也会有 torch.<name> 函数
        python_hints.append("torch." + name + "  (若存在)")

        result.append(
            {
                "aten_op": name,
                "schemas": schemas,
                "aclnn_ops": aclnn_ops,
                "cpp_locations": cpp_locations,
                "python_api_hint": python_hints,
            }
        )

    return result


# ---------- CLI ----------

def main():
    parser = argparse.ArgumentParser(
        description="Dump mapping: Torch API -> ATen op/schema -> ACLNN operators."
    )
    parser.add_argument(
        "--src-root",
        type=str,
        default=".",
        help="PyTorch NPU 源码根目录（例如 /home/marui/code/pytorch）",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["json", "text"],
        default="json",
        help="输出格式（json 或 text）",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["mapping", "usages"],
        default="mapping",
        help="mapping: ATen->ACLNN 映射; usages: 全仓库级别统计 ACLNN 使用",
    )
    parser.add_argument(
        "--aten-native-functions",
        type=str,
        default=None,
        help=(
            "可选：PyTorch 主仓库 aten/native/native_functions.yaml 的路径；"
            "若不指定则尝试从 --src-root/aten/src/ATen/native/native_functions.yaml 推断"
        ),
    )
    parser.add_argument(
        "--filter-op",
        type=str,
        default=None,
        help="mapping 模式：过滤 aten_op；usages 模式：过滤 aclnn 名称（子串匹配）",
    )

    args = parser.parse_args()
    src_root = Path(args.src_root).resolve()

    aten_native_yaml: Optional[Path] = None
    if args.aten_native_functions:
        cand = Path(args.aten_native_functions).resolve()
        if cand.is_file():
            aten_native_yaml = cand
    else:
        # 尝试使用标准路径（完整 PyTorch 仓库）
        cand = src_root / "aten" / "src" / "ATen" / "native" / "native_functions.yaml"
        if cand.is_file():
            aten_native_yaml = cand

    if args.mode == "mapping":
        mapping = build_full_mapping(src_root, aten_native_yaml)

        if args.filter_op:
            key = args.filter_op
            mapping = [m for m in mapping if key in m["aten_op"]]

        if args.format == "json":
            print(json.dumps(mapping, ensure_ascii=False, indent=2))
        else:
            # 简单文本输出
            for m in mapping:
                print(f"ATen op: {m['aten_op']}")
                if m["schemas"]:
                    print("  Schemas:")
                    for s in m["schemas"]:
                        print(f"    - {s}")
                if m["aclnn_ops"]:
                    print("  ACLNN ops:")
                    for a in m["aclnn_ops"]:
                        print(f"    - {a}")
                if m["cpp_locations"]:
                    print("  C++ locations:")
                    for p in m["cpp_locations"]:
                        print(f"    - {p}")
                print("  Python API (推断):")
                for h in m["python_api_hint"]:
                    print(f"    - {h}")
                print("-" * 60)
    else:
        # usages 模式：全仓库级别统计 ACLNN 使用
        usages = scan_all_aclnn_usages(src_root)

        # 将 dict 转换为 list 方便排序与过滤
        items = []
        for name, info in usages.items():
            items.append(
                {
                    "aclnn_op": name,
                    "count": info["count"],
                    "usages": info["usages"],
                }
            )

        # 按名称排序
        items.sort(key=lambda x: x["aclnn_op"])

        if args.filter_op:
            key = args.filter_op
            items = [m for m in items if key in m["aclnn_op"]]

        if args.format == "json":
            print(json.dumps(items, ensure_ascii=False, indent=2))
        else:
            for m in items:
                print(f"ACLNN op: {m['aclnn_op']}")
                print(f"  Total count: {m['count']}")
                if m["usages"]:
                    print("  Sample usages (最多 50 条):")
                    for u in m["usages"]:
                        print(
                            f"    - {u['file']}:{u['line']} "
                            f"[{u['kind']}] {u['snippet']}"
                        )
                print("-" * 60)


if __name__ == "__main__":
    main()

