#!/usr/bin/env python3
"""
算子解析脚本（构建阶段工具，需要 PyTorch 源码环境）。

从 op_plugin_functions.yaml + derivatives.yaml 提取算子列表，
利用 OpInfo 提取合法输入 shape，应用过滤规则，
生成自包含的 aclgraph_ops.yaml（上库后运行时只需读取此文件）。

用法:
    # 从源码解析生成（在开发环境中运行）
    python parse_ops.py --output aclgraph_ops.yaml

    # 从外部名字列表生成
    python parse_ops.py --from-names names_list.txt --output aclgraph_ops.yaml
"""

import argparse
import os
import re
import sys
import yaml


# ============================================================
# 路径常量
# ============================================================
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# aclgraph_test_framework -> npu -> test -> torch_npu
_TORCH_NPU_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", "..", ".."))
# torch_npu/../pytorch
_PYTORCH_ROOT = os.path.abspath(os.path.join(_TORCH_NPU_ROOT, "..", "pytorch"))

_OP_PLUGIN_YAML = os.path.join(
    _TORCH_NPU_ROOT, "third_party", "op-plugin", "op_plugin", "config", "op_plugin_functions.yaml"
)
_DERIVATIVES_YAML = os.path.join(
    _TORCH_NPU_ROOT, "third_party", "op-plugin", "op_plugin", "config", "v2r8", "derivatives.yaml"
)
_FILTER_RULES_YAML = os.path.join(_SCRIPT_DIR, "filter_rules.yaml")
_PYTORCH_DERIVATIVES_YAML = os.path.join(_PYTORCH_ROOT, "tools", "autograd", "derivatives.yaml")

# PyTorch 原生算子定义文件（torchgen 包内打包）
def _find_native_functions_yaml():
    try:
        import torchgen
        path = os.path.join(os.path.dirname(torchgen.__file__),
                            "packaged", "ATen", "native", "native_functions.yaml")
        return path if os.path.exists(path) else None
    except ImportError:
        return None

_NATIVE_FUNCTIONS_YAML = _find_native_functions_yaml()


# ============================================================
# YAML 解析
# ============================================================
def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_op_plugin_functions(yaml_path):
    """解析 op_plugin_functions.yaml，提取 official 和 custom 段的算子签名。"""
    data = load_yaml(yaml_path)
    ops = []
    for entry in data.get("official", []):
        if "func" in entry:
            ops.append({"func": entry["func"], "source": "official"})
    for entry in data.get("custom", []):
        if "func" in entry:
            ops.append({"func": entry["func"], "source": "custom"})
    return ops


def collect_composite_aten_ops(plugin_names_set):
    """
    从 native_functions.yaml 收集 CompositeImplicitAutograd 或
    CompositeExplicitAutograd 算子中，不在 op-plugin 已覆盖范围内的 aten 原生算子。

    这类算子没有专用的 NPU kernel，在 NPU 上通过分解为小算子执行。

    Args:
        plugin_names_set: op-plugin 已覆盖的算子名集合（含 name 和 base_name 两种形式）

    Returns:
        list of {"func": str, "source": "aten_composite"}
    """
    if _NATIVE_FUNCTIONS_YAML is None:
        return []

    try:
        data = load_yaml(_NATIVE_FUNCTIONS_YAML)
    except Exception:
        return []

    composite_keys = {"CompositeImplicitAutograd", "CompositeExplicitAutograd"}

    ops = []
    seen = set()  # 去重：同一 func 签名只收录一次

    for entry in data:
        func = entry.get("func", "")
        if not func:
            continue

        dispatch = entry.get("dispatch") or {}

        # 展开逗号分隔的 dispatch key，判断是否含 CIA 或 CEA
        flat_keys = set()
        for k in dispatch.keys():
            for part in k.split(","):
                flat_keys.add(part.strip())

        if not (flat_keys & composite_keys):
            continue

        # 解析算子名，跳过已在 op-plugin 中的
        name_part = func.split("(")[0].strip()   # e.g. "chunk" 或 "add.Tensor"
        base_name = name_part.split(".")[0]
        if name_part in plugin_names_set or base_name in plugin_names_set:
            continue

        if func in seen:
            continue
        seen.add(func)

        # 保留 CIA/CEA 区分：CIA 算子 autograd 自动穿透分解链，天然支持 backward
        is_cia = "CompositeImplicitAutograd" in flat_keys
        ops.append({"func": func, "source": "aten_composite", "is_cia": is_cia})

    return ops


def _has_real_gradient(entry):
    """
    判断 derivatives.yaml 中的一个条目是否有真实的梯度公式。
    排除以下情况：
      - 所有参数值为 "non_differentiable"
      - output_differentiability 全为 False
      - 空条目（除 name 外无其他字段）
    支持 dispatch 格式的梯度公式（如 mean、chunk）。
    """
    SKIP_KEYS = {"name", "output_differentiability"}

    # output_differentiability 全 False → 不可微
    out_diff = entry.get("output_differentiability", None)
    if out_diff is not None:
        if not any(out_diff):
            return False
        return True  # 至少一个 output 可微

    # 收集梯度相关字段（排除元数据 key）
    grad_items = {k: v for k, v in entry.items() if k not in SKIP_KEYS}
    if not grad_items:
        return False  # 空条目，无梯度公式

    def _value_is_real_grad(v):
        """递归检查一个值是否包含真实梯度公式（非 non_differentiable）。"""
        if isinstance(v, str):
            s = v.strip()
            return s not in ("non_differentiable", "")
        if isinstance(v, dict):
            # dispatch 格式：{BackendName: {param: formula, ...}, ...}
            return any(_value_is_real_grad(inner) for inner in v.values())
        if isinstance(v, list):
            return any(_value_is_real_grad(item) for item in v)
        return False

    return any(_value_is_real_grad(v) for v in grad_items.values())


def parse_derivatives(yaml_path):
    """解析 derivatives.yaml，提取真正可求导的算子名集合。
    排除显式标注 non_differentiable / 全 False output_differentiability 的条目。"""
    if not os.path.exists(yaml_path):
        return set()
    data = load_yaml(yaml_path)
    names = set()
    for entry in data:
        if "name" in entry and _has_real_gradient(entry):
            func_name = entry["name"].split("(")[0].strip()
            names.add(func_name)
    return names


# ============================================================
# 签名解析
# ============================================================
def _find_matching_close_paren(s, open_idx):
    """找到 s[open_idx]='(' 对应的闭合 ')' 的位置。"""
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "(":
            depth += 1
        elif s[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return len(s) - 1


def parse_func_signature(func_str):
    """解析函数签名，提取算子名、overload名、参数列表、返回类型。"""
    paren_idx = func_str.index("(")
    name_part = func_str[:paren_idx].strip()

    if "." in name_part:
        name, overload = name_part.split(".", 1)
    else:
        name, overload = name_part, ""

    # 用括号深度匹配找到参数列表的真正闭合括号
    # （不能用 rfind，因为返回类型中可能含括号，如 -> Tensor(a)）
    close_paren_idx = _find_matching_close_paren(func_str, paren_idx)
    params_str = func_str[paren_idx + 1:close_paren_idx] if close_paren_idx > paren_idx else ""

    arrow_idx = func_str.find("->", close_paren_idx)
    return_type = func_str[arrow_idx + 2:].strip() if arrow_idx >= 0 else ""

    # 检查是否有 kwargs 分隔符 *
    has_star_kwargs = "*, " in params_str or ",*," in params_str.replace(" ", "")

    # 解析参数
    params = []
    if params_str.strip():
        in_kwargs = False
        for p in _split_params(params_str):
            p = p.strip()
            if p == "*":
                in_kwargs = True
                continue
            if not p:
                continue
            param_info = _parse_single_param(p, is_kwarg=in_kwargs)
            if param_info:
                params.append(param_info)

    # 非 Tensor 位置参数也视为需要 kwargs 传入
    non_tensor_positional = [
        p for p in params
        if not p["is_kwarg"] and "Tensor" not in p["type"]
    ]

    return {
        "name": name,
        "overload": overload,
        "full_name": name_part,
        "func": func_str,
        "params": params,
        "has_kwargs": has_star_kwargs or bool(non_tensor_positional),
        "return_type": return_type,
    }


def _split_params(params_str):
    """按逗号分割参数，处理嵌套括号。"""
    depth = 0
    current = []
    for ch in params_str:
        if ch in ("(", "["):
            depth += 1
            current.append(ch)
        elif ch in (")", "]"):
            depth -= 1
            current.append(ch)
        elif ch == "," and depth == 0:
            yield "".join(current)
            current = []
        else:
            current.append(ch)
    if current:
        yield "".join(current)


def _parse_single_param(param_str, is_kwarg=False):
    """解析单个参数。"""
    param_str = param_str.strip()
    if not param_str:
        return None
    if "=" in param_str:
        param_str = param_str[:param_str.index("=")].strip()
    parts = param_str.rsplit(" ", 1)
    ptype = parts[0].strip() if len(parts) == 2 else param_str
    pname = parts[1].strip() if len(parts) == 2 else ""
    return {"type": ptype, "name": pname, "is_kwarg": is_kwarg}


def has_tensor_input(params):
    return any("Tensor" in p["type"] for p in params)


def has_tensor_output(return_type):
    return "Tensor" in return_type


# ============================================================
# 过滤规则
# ============================================================
def load_filter_rules(yaml_path):
    if not os.path.exists(yaml_path):
        return []
    data = load_yaml(yaml_path)
    return data.get("rules", [])


def apply_filter_rules(op_info, rules):
    """应用过滤规则，返回匹配的 reason 或 None。"""
    full_name = op_info["full_name"]
    name = op_info["name"]
    func = op_info["func"]
    params = op_info["params"]
    return_type = op_info["return_type"]

    for rule in rules:
        rule_type = rule.get("type", "")
        reason = rule.get("reason", "unknown reason")

        if rule_type == "name_regex":
            # 用 name（不含 overload，如 lerp_）匹配，而非 full_name（lerp_.Tensor）
            if re.search(rule.get("pattern", ""), name):
                return reason
        elif rule_type == "name_contains":
            if rule.get("pattern", "") in full_name:
                return reason
        elif rule_type == "name_exact_list":
            if name in rule.get("names", []) or full_name in rule.get("names", []):
                return reason
        elif rule_type == "signature_pattern":
            if rule.get("pattern", "") in func:
                return reason

    if not has_tensor_input(params):
        return "无 Tensor 类型输入参数"
    if not has_tensor_output(return_type):
        return "返回类型不含 Tensor"

    return None


# ============================================================
# OpInfo shape 提取（构建阶段）
# ============================================================
def _import_opinfo_bridge():
    """
    导入 opinfo_bridge 模块。

    支持两种场景：
    1. 直接运行 parse_ops.py（将 _SCRIPT_DIR 加入 sys.path，直接 import opinfo_bridge）
    2. 作为包成员运行（from aclgraph_test_framework.opinfo_bridge import ...）
    """
    # 优先：直接从同目录导入（最可靠，不依赖包结构）
    if _SCRIPT_DIR not in sys.path:
        sys.path.insert(0, _SCRIPT_DIR)
    import importlib
    return importlib.import_module("opinfo_bridge")


def _try_extract_opinfo_shape(op_name):
    """
    尝试从 OpInfo 提取算子的样例输入 shape。

    返回 dict 或 None。开发环境专用。
    """
    try:
        bridge = _import_opinfo_bridge()
        return bridge.extract_sample_shape(op_name)
    except Exception:
        return None


def _try_get_opinfo_metadata():
    """
    获取 OpInfo 名称集合和 autograd 信息。

    返回 (name_set, autograd_map) 或 (set(), {})。
    """
    try:
        bridge = _import_opinfo_bridge()
        return bridge.get_opinfo_names_and_autograd()
    except Exception:
        return _extract_opinfo_names_from_source(), {}


def _extract_opinfo_names_from_source():
    """从源码静态提取 OpInfo 名字。"""
    names = set()
    src_file = os.path.join(
        _PYTORCH_ROOT, "torch", "testing", "_internal",
        "common_methods_invocations.py"
    )
    if not os.path.exists(src_file):
        return names

    pattern = re.compile(
        r"""(?:OpInfo|UnaryUfuncInfo|BinaryUfuncInfo|ReductionOpInfo|SpectralFuncInfo)\(\s*['"]([^'"]+)['"]"""
    )
    with open(src_file, "r", encoding="utf-8") as f:
        for line in f:
            for m in pattern.finditer(line):
                names.add(m.group(1))

    definitions_dir = os.path.join(
        _PYTORCH_ROOT, "torch", "testing", "_internal", "opinfo", "definitions"
    )
    if os.path.isdir(definitions_dir):
        for fname in os.listdir(definitions_dir):
            if fname.endswith(".py"):
                with open(os.path.join(definitions_dir, fname), "r", encoding="utf-8") as f:
                    for line in f:
                        for m in pattern.finditer(line):
                            names.add(m.group(1))
    return names


def _get_npu_shape(op_name):
    """从 npu_shape_registry 获取 NPU 自定义算子的 shape。"""
    try:
        if _SCRIPT_DIR not in sys.path:
            sys.path.insert(0, _SCRIPT_DIR)
        import importlib
        reg = importlib.import_module("npu_shape_registry")
        return reg.get_npu_shape(op_name)
    except Exception:
        return None


def check_opinfo(op_name, opinfo_names):
    if op_name in opinfo_names:
        return True
    base = op_name.split(".")[0]
    return base in opinfo_names


# ============================================================
# test_mode 决策
# ============================================================
def decide_test_mode(has_backward, has_kwargs):
    if has_backward and not has_kwargs:
        return "make_graphed"
    elif has_backward and has_kwargs:
        return "graph_capture_bwd"
    else:
        return "graph_capture"


# ============================================================
# 为 enabled 的算子提取/生成 input_gen
# ============================================================
def populate_input_gen(entry, sig):
    """
    为一个 enabled 的算子填充 input_gen 和 kwargs 字段。

    优先级:
    1. OpInfo (aten 算子) - 需要 torch 可 import
    2. npu_shape_registry (NPU 自定义算子)
    3. 签名智能推导
    """
    op_name = sig["name"]
    full_name = sig["full_name"]
    source = entry["source"]

    # 1. 尝试 OpInfo（提取 shape 并映射到参数名）
    if entry.get("has_opinfo"):
        shape_info = _try_extract_opinfo_shape(op_name)
        if shape_info is None:
            shape_info = _try_extract_opinfo_shape(full_name)
        if shape_info and shape_info.get("input_gen"):
            # 将 OpInfo 输出 (input, arg0, arg1...) 映射到签名参数名
            mapped = _map_opinfo_to_params(shape_info, sig)
            entry["input_gen"] = mapped
            if shape_info.get("kwargs"):
                entry["kwargs"] = shape_info["kwargs"]
            if shape_info.get("non_tensor_args"):
                entry["non_tensor_args"] = shape_info["non_tensor_args"]
            if shape_info.get("op_func"):
                entry["op_func"] = shape_info["op_func"]
            return

    # 2. 尝试 NPU shape registry
    if source == "custom":
        npu_shape = _get_npu_shape(op_name)
        if npu_shape:
            entry["input_gen"] = npu_shape.get("input_gen", {})
            if npu_shape.get("kwargs"):
                entry["kwargs"] = npu_shape["kwargs"]
            if npu_shape.get("requires_grad_params"):
                entry["requires_grad_params"] = npu_shape["requires_grad_params"]
            return

    # 3. 根据签名智能推导
    _infer_shape_from_signature(entry, sig)


def _map_opinfo_to_params(shape_info, sig):
    """将 OpInfo 输出的 {input, arg0, arg1...} 映射到签名的参数名。"""
    opinfo_gen = shape_info.get("input_gen", {})
    params = sig["params"]
    tensor_params = [p for p in params if "Tensor" in p["type"] and "?" not in p["type"]]

    mapped = {}
    # input -> 第一个 Tensor 参数
    if "input" in opinfo_gen and tensor_params:
        pname = tensor_params[0]["name"] or "self"
        mapped[pname] = opinfo_gen["input"]

    # arg0, arg1... -> 后续 Tensor 参数
    # 按数字排序收集所有 argN key，然后顺序映射到签名中剩余的 Tensor 参数
    # （opinfo_bridge 已改为按 tensor-only 计数，所以 arg0=第二个tensor, arg1=第三个tensor...）
    arg_keys = sorted(
        [k for k in opinfo_gen if k.startswith("arg")],
        key=lambda x: int(x[3:])
    )
    for arg_key, tp in zip(arg_keys, tensor_params[1:]):
        pname = tp["name"] or arg_key
        mapped[pname] = opinfo_gen[arg_key]

    # 其他 kwargs 中的 Tensor
    for k, v in opinfo_gen.items():
        if k not in ("input",) and not k.startswith("arg") and k not in mapped:
            mapped[k] = v

    return mapped if mapped else opinfo_gen


# ============================================================
# 签名智能推导（不依赖 OpInfo，基于算子名和参数模式）
# ============================================================

# 矩阵乘法类: self=[M,K] x mat2=[K,N]
_MATMUL_OPS = {
    "mm": {"self": [16, 32], "mat2": [32, 64]},
    "bmm": {"self": [4, 16, 32], "mat2": [4, 32, 64]},
    "addmm": {"self": [16, 64], "mat1": [16, 32], "mat2": [32, 64]},
    "baddbmm": {"self": [4, 16, 64], "batch1": [4, 16, 32], "batch2": [4, 32, 64]},
    "addbmm": {"self": [16, 64], "batch1": [4, 16, 32], "batch2": [4, 32, 64]},
    "matmul": {"self": [16, 32], "other": [32, 64]},
    "linear": {"input": [4, 32], "weight": [64, 32]},
    "_grouped_mm": {"self": [4, 16, 32], "mat2": [4, 32, 64]},
}

# 卷积类
_CONV_OPS = {
    "conv1d": {"input": [1, 3, 32], "weight": [16, 3, 3]},
    "conv2d": {"input": [1, 3, 32, 32], "weight": [16, 3, 3, 3]},
    "conv3d": {"input": [1, 3, 8, 8, 8], "weight": [16, 3, 3, 3, 3]},
    "conv_transpose1d": {"input": [1, 16, 32], "weight": [16, 3, 3]},
    "conv_transpose2d": {"input": [1, 16, 32, 32], "weight": [16, 3, 3, 3]},
    "conv_transpose3d": {"input": [1, 16, 8, 8, 8], "weight": [16, 3, 3, 3, 3]},
}

# 归一化类
_NORM_OPS = {
    "layer_norm": {"input": [4, 16, 64]},
    "native_layer_norm": {"input": [4, 16, 64]},
    "batch_norm": {"input": [4, 16, 8, 8]},
    "native_batch_norm": {"input": [4, 16, 8, 8]},
    "instance_norm": {"input": [4, 16, 8, 8]},
    "group_norm": {"input": [4, 16, 8, 8]},
}

# Pool 类
_POOL_OPS = {
    "avg_pool1d": {"self": [1, 3, 32]},
    "avg_pool2d": {"self": [1, 3, 32, 32]},
    "avg_pool3d": {"self": [1, 3, 8, 8, 8]},
    "max_pool1d": {"self": [1, 3, 32]},
    "max_pool2d": {"self": [1, 3, 32, 32]},
    "max_pool3d": {"self": [1, 3, 8, 8, 8]},
    "adaptive_avg_pool1d": {"self": [1, 3, 32]},
    "adaptive_avg_pool2d": {"self": [1, 3, 32, 32]},
    "adaptive_avg_pool3d": {"self": [1, 3, 8, 8, 8]},
    "adaptive_max_pool1d": {"self": [1, 3, 32]},
    "adaptive_max_pool2d": {"self": [1, 3, 32, 32]},
    "adaptive_max_pool3d": {"self": [1, 3, 8, 8, 8]},
    "_adaptive_avg_pool2d": {"self": [1, 3, 32, 32]},
    "_adaptive_avg_pool2d_backward": {"grad_output": [1, 3, 8, 8], "self": [1, 3, 32, 32]},
    "_adaptive_avg_pool3d": {"self": [1, 3, 8, 8, 8]},
}

# Softmax / LogSoftmax 类
_SOFTMAX_OPS = {
    "softmax": {"self": [4, 16, 32]},
    "_softmax": {"self": [4, 16, 32]},
    "_log_softmax": {"self": [4, 16, 32]},
    "log_softmax": {"self": [4, 16, 32]},
    "_softmax_backward_data": {"grad_output": [4, 16, 32], "output": [4, 16, 32]},
}

# 合并所有已知 shape
_KNOWN_SHAPES = {}
_KNOWN_SHAPES.update(_MATMUL_OPS)
_KNOWN_SHAPES.update(_CONV_OPS)
_KNOWN_SHAPES.update(_NORM_OPS)
_KNOWN_SHAPES.update(_POOL_OPS)
_KNOWN_SHAPES.update(_SOFTMAX_OPS)


def _infer_shape_from_signature(entry, sig):
    """根据算子名和签名智能推导输入 shape。"""
    name = sig["name"]
    full_name = sig["full_name"]
    params = sig["params"]

    # 1. 查已知 shape 表
    if name in _KNOWN_SHAPES:
        known = _KNOWN_SHAPES[name]
        input_gen = {}
        tensor_params = [p for p in params if "Tensor" in p["type"] and "?" not in p["type"]]
        for p in tensor_params:
            pname = p["name"] or "self"
            if pname in known:
                input_gen[pname] = {"shape": known[pname]}
            else:
                input_gen[pname] = {"shape": [4, 16]}
        entry["input_gen"] = input_gen
        return

    # 2. 根据参数名模式推导
    tensor_params = [p for p in params if "Tensor" in p["type"]]
    input_gen = {}
    for p in tensor_params:
        pname = p["name"] or "self"
        ptype = p["type"]

        if "?" in ptype:
            # Optional tensor，跳过
            continue
        if "[]" in ptype:
            # TensorList
            input_gen[pname] = {"tensor_list": [[4, 16], [4, 16]]}
            continue
        if "!" in ptype:
            # Tensor(a!) inplace
            pass

        # 根据参数名推导维度
        if pname in ("mat1", "mat2"):
            input_gen[pname] = {"shape": [16, 32]}
        elif pname in ("batch1", "batch2"):
            input_gen[pname] = {"shape": [4, 16, 32]}
        elif pname in ("weight",):
            # 可能是线性层或卷积
            input_gen[pname] = {"shape": [32, 16]}
        elif pname in ("bias",):
            input_gen[pname] = {"shape": [32]}
        elif pname in ("grad_output", "grad"):
            input_gen[pname] = {"shape": [4, 16]}
        elif pname in ("input",):
            input_gen[pname] = {"shape": [4, 16]}
        else:
            # 默认 2D
            input_gen[pname] = {"shape": [4, 16]}

    entry["input_gen"] = input_gen
    entry["_shape_inferred"] = True


# ============================================================
# YAML 生成
# ============================================================
def generate_ops_yaml(ops_list, output_path):
    """生成 aclgraph_ops.yaml。"""
    yaml_data = {"ops": ops_list}

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# ACLGraph 算子测试配置（自包含，运行时只需此文件）\n")
        f.write("# 由 parse_ops.py 在开发环境中生成，包含所有算子的输入 shape\n")
        f.write("# 上库后可直接使用，不依赖 PyTorch 源码\n")
        f.write("#\n")
        f.write("# test_mode: make_graphed / graph_capture / graph_capture_bwd\n")
        f.write("# status: enabled / skip: <reason>\n")
        f.write("# input_gen: 输入 tensor 的 shape 定义\n")
        f.write("# kwargs: 关键字参数\n\n")
        yaml.dump(yaml_data, f, default_flow_style=False, allow_unicode=True,
                  sort_keys=False, width=120)

    print(f"[parse_ops] Generated {output_path} with {len(ops_list)} ops")
    enabled = sum(1 for op in ops_list if op.get("status") == "enabled")
    skipped = sum(1 for op in ops_list if isinstance(op.get("status"), str) and op["status"].startswith("skip"))
    has_shape = sum(1 for op in ops_list if op.get("input_gen") and not op.get("_shape_inferred"))
    inferred = sum(1 for op in ops_list if op.get("_shape_inferred"))
    print(f"  enabled: {enabled}, skipped: {skipped}")
    print(f"  shape from OpInfo/registry: {has_shape}, inferred default: {inferred}")


# ============================================================
# 主流程：从源码解析
# ============================================================
def parse_from_source(output_path, filter_rules_path=None):
    """从 op_plugin_functions.yaml + native_functions.yaml 解析算子，生成测试配置。"""
    print(f"[parse_ops] Parsing {_OP_PLUGIN_YAML}")

    # 1. 解析 op-plugin 算子签名
    raw_ops = parse_op_plugin_functions(_OP_PLUGIN_YAML)
    print(f"  Found {len(raw_ops)} raw ops (official + custom)")

    # 2. 收集 native_functions.yaml 中的 CIA/CEA 原生 aten 算子
    #    构建 op-plugin 已覆盖名集合（name + base_name 两种形式）
    plugin_names_set = set()
    for raw in raw_ops:
        name_part = raw["func"].split("(")[0].strip()
        plugin_names_set.add(name_part)
        plugin_names_set.add(name_part.split(".")[0])

    composite_ops = collect_composite_aten_ops(plugin_names_set)
    print(f"  Found {len(composite_ops)} composite aten ops (CIA/CEA, not in op-plugin)")
    raw_ops = raw_ops + composite_ops

    # 3. 解析可求导信息
    npu_derivatives = parse_derivatives(_DERIVATIVES_YAML)
    pytorch_derivatives = parse_derivatives(_PYTORCH_DERIVATIVES_YAML)
    derivatives = npu_derivatives | pytorch_derivatives
    print(f"  Found {len(derivatives)} differentiable ops "
          f"(NPU: {len(npu_derivatives)}, PyTorch: {len(pytorch_derivatives)})")

    # 4. 加载过滤规则
    rules_path = filter_rules_path or _FILTER_RULES_YAML
    rules = load_filter_rules(rules_path)
    print(f"  Loaded {len(rules)} filter rules")

    # 5. 构建 OpInfo 元数据
    opinfo_names, autograd_map = _try_get_opinfo_metadata()
    print(f"  Found {len(opinfo_names)} OpInfo entries")

    # 6. 处理每个算子
    ops_list = []
    extract_count = 0
    for i, raw in enumerate(raw_ops):
        sig = parse_func_signature(raw["func"])

        # CIA（CompositeImplicitAutograd）算子天然可微：autograd 穿透分解链自动求导，
        # 不需要也不会在 derivatives.yaml 里注册，因此必须单独判断。
        # CEA（CompositeExplicitAutograd）及 official 算子则继续查 derivatives.yaml。
        if raw.get("is_cia"):
            has_backward = True
        else:
            has_backward = (
                sig["name"] in derivatives
                or sig["full_name"] in derivatives
                or autograd_map.get(sig["name"], False)
                or autograd_map.get(sig["full_name"].split(".")[0], False)
            )

        has_oi = check_opinfo(sig["full_name"], opinfo_names) or check_opinfo(sig["name"], opinfo_names)
        skip_reason = apply_filter_rules(sig, rules)
        test_mode = decide_test_mode(has_backward, sig["has_kwargs"])

        # aten_composite 算子归属 aten:: 命名空间
        prefix = "aten" if raw["source"] in ("official", "aten_composite") else "npu"
        entry = {
            "name": f"{prefix}::{sig['full_name']}",
            "func": raw["func"],
            "source": raw["source"],
            "has_opinfo": has_oi,
            "has_backward": has_backward,
            "has_kwargs": sig["has_kwargs"],
            "test_mode": test_mode,
            "dtype": ["float16"],
        }

        if skip_reason:
            entry["status"] = f"skip: {skip_reason}"
        else:
            entry["status"] = "enabled"
            # 为 enabled 的算子提取输入 shape
            populate_input_gen(entry, sig)
            if entry.get("input_gen") and not entry.get("_shape_inferred"):
                extract_count += 1

        ops_list.append(entry)

        # 进度显示
        if (i + 1) % 200 == 0:
            print(f"  Processed {i + 1}/{len(raw_ops)} ops...")

    # 清理内部标记
    for op in ops_list:
        op.pop("_shape_inferred", None)

    print(f"  Extracted shape from OpInfo/registry for {extract_count} ops")
    generate_ops_yaml(ops_list, output_path)


# ============================================================
# 主流程：从名字列表生成
# ============================================================
def parse_from_names(names_file, output_path, filter_rules_path=None):
    """从外部名字列表反查签名，生成测试配置。"""
    print(f"[parse_ops] Parsing names from {names_file}")

    with open(names_file, "r", encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    print(f"  Found {len(names)} op names")

    raw_ops = parse_op_plugin_functions(_OP_PLUGIN_YAML)
    sig_index = {}
    for raw in raw_ops:
        sig = parse_func_signature(raw["func"])
        sig_index[sig["full_name"]] = (raw, sig)
        sig_index[sig["name"]] = (raw, sig)
        prefix = "aten" if raw["source"] == "official" else "npu"
        sig_index[f"{prefix}::{sig['full_name']}"] = (raw, sig)
        sig_index[f"{prefix}::{sig['name']}"] = (raw, sig)

    npu_derivatives = parse_derivatives(_DERIVATIVES_YAML)
    pytorch_derivatives = parse_derivatives(_PYTORCH_DERIVATIVES_YAML)
    derivatives = npu_derivatives | pytorch_derivatives

    rules_path = filter_rules_path or _FILTER_RULES_YAML
    rules = load_filter_rules(rules_path)

    opinfo_names, autograd_map = _try_get_opinfo_metadata()

    ops_list = []
    not_found = []
    for name in names:
        clean = name.replace("aten::", "").replace("npu::", "").replace("torch.", "")
        lookup_keys = [name, clean, clean.split(".")[0]]

        found = None
        for key in lookup_keys:
            if key in sig_index:
                found = sig_index[key]
                break

        if found is None:
            not_found.append(name)
            continue

        raw, sig = found
        if raw.get("is_cia"):
            has_backward = True
        else:
            has_backward = (
                sig["name"] in derivatives
                or sig["full_name"] in derivatives
                or autograd_map.get(sig["name"], False)
                or autograd_map.get(sig["full_name"].split(".")[0], False)
            )
        has_oi = check_opinfo(sig["full_name"], opinfo_names) or check_opinfo(sig["name"], opinfo_names)
        skip_reason = apply_filter_rules(sig, rules)
        test_mode = decide_test_mode(has_backward, sig["has_kwargs"])

        prefix = "aten" if raw["source"] == "official" else "npu"
        entry = {
            "name": f"{prefix}::{sig['full_name']}",
            "func": raw["func"],
            "source": raw["source"],
            "has_opinfo": has_oi,
            "has_backward": has_backward,
            "has_kwargs": sig["has_kwargs"],
            "test_mode": test_mode,
            "dtype": ["float16"],
            "status": f"skip: {skip_reason}" if skip_reason else "enabled",
        }

        if not skip_reason:
            populate_input_gen(entry, sig)

        ops_list.append(entry)

    # 清理内部标记
    for op in ops_list:
        op.pop("_shape_inferred", None)

    if not_found:
        print(f"  WARNING: {len(not_found)} ops not found:")
        for n in not_found[:20]:
            print(f"    - {n}")
        if len(not_found) > 20:
            print(f"    ... and {len(not_found) - 20} more")

    generate_ops_yaml(ops_list, output_path)


# ============================================================
# CLI
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Parse ops and generate aclgraph_ops.yaml (dev environment only)"
    )
    parser.add_argument("--output", "-o", default=os.path.join(_SCRIPT_DIR, "aclgraph_ops.yaml"),
                        help="Output YAML path")
    parser.add_argument("--from-names", default=None,
                        help="Path to a file with op names (one per line)")
    parser.add_argument("--filter-rules", default=None,
                        help="Path to filter_rules.yaml")
    args = parser.parse_args()

    if args.from_names:
        parse_from_names(args.from_names, args.output, args.filter_rules)
    else:
        parse_from_source(args.output, args.filter_rules)


if __name__ == "__main__":
    main()
