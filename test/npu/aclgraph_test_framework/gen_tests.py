#!/usr/bin/env python3
"""
测试代码生成器：读取 aclgraph_ops.yaml，生成自包含的测试文件。

生成的测试代码只依赖 torch 和 torch_npu，不依赖 torch.testing._internal（除 TestCase/run_tests）。
所有输入 shape 从 YAML 中读取。

用法:
    python gen_tests.py --input aclgraph_ops.yaml \
        --output test_aclgraph_ops_auto.py \
        --cuda-mirror test_cudagraph_ops_mirror.py
"""

import argparse
import os
import re
import yaml


_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sanitize_test_name(op_name):
    """算子名 -> 合法 Python 测试方法名。"""
    name = op_name.replace("::", "_").replace(".", "_")
    name = re.sub(r"[^a-zA-Z0-9_]", "_", name)
    return name


def safe_var_name(param_name):
    """确保变量名不与 Python 关键字/self 冲突。"""
    if param_name in ("self", "cls", "input"):
        return f"t_{param_name}"
    return param_name


def resolve_op_call(func_str):
    """从签名提取算子基本名。"""
    paren_idx = func_str.index("(")
    name_part = func_str[:paren_idx].strip()
    return name_part.split(".")[0]


def get_tensor_param_names(func_str):
    """从签名提取 Tensor 类型参数名列表（跳过 Optional 和 TensorList）。"""
    paren_idx = func_str.index("(")
    close_paren = _find_matching_paren(func_str, paren_idx)
    params_str = func_str[paren_idx + 1:close_paren]

    names = []
    for part in _split_params(params_str):
        part = part.strip()
        if part == "*":
            continue
        if not part:
            continue
        if "=" in part:
            part = part[:part.index("=")].strip()
        pieces = part.rsplit(" ", 1)
        if len(pieces) != 2:
            continue
        ptype, pname = pieces[0].strip(), pieces[1].strip()
        if "Tensor" in ptype and "?" not in ptype and "[]" not in ptype:
            names.append(pname)
    return names


def get_tensor_list_param_names(func_str):
    """从签名提取 Tensor[] 类型参数名列表（跳过 Optional Tensor[]?）。"""
    paren_idx = func_str.index("(")
    close_paren = _find_matching_paren(func_str, paren_idx)
    params_str = func_str[paren_idx + 1:close_paren]

    names = []
    for part in _split_params(params_str):
        part = part.strip()
        if part == "*":
            continue
        if not part:
            continue
        if "=" in part:
            part = part[:part.index("=")].strip()
        pieces = part.rsplit(" ", 1)
        if len(pieces) != 2:
            continue
        ptype, pname = pieces[0].strip(), pieces[1].strip()
        if "Tensor" in ptype and "[]" in ptype and "?" not in ptype:
            names.append(pname)
    return names


def get_all_tensor_params_ordered(func_str, input_gen=None):
    """
    按签名中的出现顺序提取所有必选 Tensor 类参数。

    返回 [(name, kind), ...], kind 为:
      - "tensor": * 之前的必选 Tensor
      - "tensor_list": * 之前的必选 Tensor[]
      - "keyword_tensor": * 之后的必选 Tensor (keyword-only)
      - "keyword_tensor_list": * 之后的必选 Tensor[] (keyword-only)
    默认跳过 Optional (Tensor?) 和 Optional TensorList (Tensor[]?)。
    但如果 input_gen 中提供了 keyword Optional Tensor 的 shape，则包含它（作为 keyword_tensor）。
    """
    paren_idx = func_str.index("(")
    close_paren = _find_matching_paren(func_str, paren_idx)
    params_str = func_str[paren_idx + 1:close_paren]

    result = []
    in_kwargs = False
    for part in _split_params(params_str):
        part = part.strip()
        if part == "*":
            in_kwargs = True
            continue
        if not part:
            continue
        if "=" in part:
            part = part[:part.index("=")].strip()
        pieces = part.rsplit(" ", 1)
        if len(pieces) != 2:
            continue
        ptype, pname = pieces[0].strip(), pieces[1].strip()
        if "Tensor" not in ptype:
            continue
        is_optional = "?" in ptype
        if is_optional:
            # Include Optional Tensor if input_gen has shape for it:
            # - keyword (after *): always include (backward compatible)
            # - positional (before *): only include if "pass_tensor": true
            if input_gen and pname in input_gen and "shape" in input_gen.get(pname, {}):
                pinfo = input_gen.get(pname, {})
                if in_kwargs or pinfo.get("pass_tensor", False):
                    if "[]" in ptype:
                        kind = "keyword_tensor_list" if in_kwargs else "tensor_list"
                    else:
                        kind = "keyword_tensor" if in_kwargs else "tensor"
                    result.append((pname, kind))
            continue
        if "[]" in ptype:
            kind = "keyword_tensor_list" if in_kwargs else "tensor_list"
        else:
            kind = "keyword_tensor" if in_kwargs else "tensor"
        result.append((pname, kind))
    return result


def _get_all_param_names(func_str):
    """从函数签名提取所有参数名（包括 Tensor 和非 Tensor、* 前和 * 后）。"""
    paren_idx = func_str.index("(")
    close_paren = _find_matching_paren(func_str, paren_idx)
    params_str = func_str[paren_idx + 1:close_paren]

    names = set()
    for part in _split_params(params_str):
        part = part.strip()
        if part == "*" or not part:
            continue
        if "=" in part:
            part = part[:part.index("=")].strip()
        pieces = part.rsplit(" ", 1)
        if len(pieces) == 2:
            names.add(pieces[1].strip())
    return names


def _find_matching_paren(s, open_idx):
    """找到 s[open_idx] 对应的匹配右括号位置。"""
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "(":
            depth += 1
        elif s[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return len(s) - 1


def _split_params(params_str):
    depth = 0
    current = []
    for ch in params_str:
        if ch in ("(", "["):
            depth += 1
        elif ch in (")", "]"):
            depth -= 1
        if ch == "," and depth == 0:
            yield "".join(current)
            current = []
        else:
            current.append(ch)
    if current:
        yield "".join(current)


# ============================================================
# 代码生成辅助
# ============================================================

def _indent(code, level):
    """为代码块添加缩进。"""
    prefix = "    " * level
    lines = code.split("\n")
    return "\n".join(prefix + line if line.strip() else line for line in lines)


# 需要整数 dtype 的算子名模式
_INT_DTYPE_OPS = {
    "__ilshift__", "__irshift__", "__ior__", "__ixor__", "__iand__",
    "__lshift__", "__rshift__",
    "bitwise_and", "bitwise_and_", "bitwise_or", "bitwise_or_",
    "bitwise_xor", "bitwise_xor_", "bitwise_not",
    "bitwise_left_shift", "bitwise_right_shift",
    "gcd", "lcm",
}

# 需要 complex dtype 的算子名模式
_COMPLEX_DTYPE_OPS = {
    "_fft_c2c", "_fft_c2r",
}


def _infer_tensor_dtype(op_name, yaml_dtype_str):
    """
    根据算子名推导合适的 tensor dtype。

    返回 (dtype_str, create_func):
      - dtype_str: 如 "int32", "complex64", "float16"
      - create_func: "randint" 或 "randn"
    """
    # 提取基本名（去掉 aten:: / npu:: 前缀和 overload 后缀）
    base = op_name.split("::")[-1].split(".")[0]
    if base in _INT_DTYPE_OPS:
        return "int32", "randint"
    if base in _COMPLEX_DTYPE_OPS:
        return "complex64", "randn"
    return yaml_dtype_str, "randn"


_FLOAT_DTYPES = {"float16", "float32", "float64", "bfloat16", "complex64", "complex128"}
_INT_DTYPES = {"int8", "int16", "int32", "int64", "uint8"}

# 方案二：参数名启发式规则
# 参数名暗示 int64 index（无 OpInfo 数据时的兜底）
_INDEX_PARAM_NAMES = {"index", "indices", "idx", "src_index", "dst_index"}
# 参数名暗示 bool mask
_MASK_PARAM_NAMES = {"mask", "condition", "bool_mask"}


def _resolve_tensor_dtype(pname, input_gen, op_dtype_str, op_create_func, is_custom=False):
    """
    解析单个 Tensor 参数的 dtype 和创建函数。

    规则（优先级从高到低）：
    1. OpInfo 给出 bool dtype → 强制 bool
    2. OpInfo 给出 int dtype  → 强制 int（int64 等）
    3a. Custom 算子 + input_gen 有浮点 dtype → 直接使用 input_gen 的 dtype（尊重显式配置）
    3b. Native 算子 + input_gen 有浮点 dtype → 使用算子级 dtype（允许测 float16/float32 等）
    4. OpInfo 无信息，但参数名暗示 index → int64（方案二启发式）
    5. OpInfo 无信息，但参数名暗示 mask  → bool（方案二启发式）
    6. 其他：使用算子级 dtype
    7. input_gen 中显式指定 create_func → 覆盖创建函数（仅对浮点 tensor 有效）
       例如 create_func: rand 确保输入恒为正数，用于定义域有约束的算子（pow、xlogy 等）
    """
    pinfo = input_gen.get(pname, {})
    oi_dtype = pinfo.get("dtype", "")
    value_range = pinfo.get("value_range", None)
    if oi_dtype == "bool":
        return "bool", "rand_bool", None
    if oi_dtype in _INT_DTYPES:
        int_create = pinfo.get("create_func", "randint")
        return oi_dtype, int_create, value_range
    if oi_dtype in _FLOAT_DTYPES:
        if is_custom:
            resolved_dtype, resolved_create = oi_dtype, op_create_func
        else:
            resolved_dtype, resolved_create = op_dtype_str, op_create_func
    elif pname in _INDEX_PARAM_NAMES:
        return "int64", "randint", value_range
    elif pname in _MASK_PARAM_NAMES:
        return "bool", "rand_bool", None
    else:
        resolved_dtype, resolved_create = op_dtype_str, op_create_func

    oi_create = pinfo.get("create_func", None)
    if oi_create is not None:
        resolved_create = oi_create
    return resolved_dtype, resolved_create, value_range


def _gen_tensor_create(var_name, shape, dtype_str, device, requires_grad=False,
                       create_func="randn", value_range=None):
    """生成 tensor 创建语句。

    create_func 取值：
      "randn"    → torch.randn（正负混合，标准正态）
      "rand"     → torch.rand（均匀分布 (0,1)，恒正）
      "randint"  → torch.randint(low, high+1)
      "rand_bool"→ torch.randint(0, 2).bool()
      "randperm" → torch.randperm（无重复排列，用于 index/permutation）
      "full"     → torch.full（固定值填充，value_range=[val] 或 [val, _]）
    value_range: [low, high] 用于 randint/randperm，默认 [0, 9]
    """
    if create_func in ("rand_bool", "randint", "randperm", "full"):
        requires_grad = False
    rg = ", requires_grad=True" if requires_grad else ""
    if create_func == "rand_bool":
        return f'{var_name} = torch.randint(0, 2, {shape}, device="{device}").bool()'
    if create_func == "randperm":
        # shape 应为 [N]，生成 0..N-1 的随机排列
        n = shape[0] if isinstance(shape, list) else shape
        return f'{var_name} = torch.randperm({n}, dtype=torch.{dtype_str}, device="{device}")'
    if create_func == "full":
        val = value_range[0] if value_range else 0
        return f'{var_name} = torch.full({shape}, {val}, dtype=torch.{dtype_str}, device="{device}")'
    if create_func == "randint":
        low, high = (value_range[0], value_range[1] + 1) if value_range else (0, 10)
        return f'{var_name} = torch.randint({low}, {high}, {shape}, dtype=torch.{dtype_str}, device="{device}"{rg})'
    if create_func == "rand":
        return f'{var_name} = torch.rand({shape}, dtype=torch.{dtype_str}, device="{device}"{rg})'
    return f'{var_name} = torch.randn({shape}, dtype=torch.{dtype_str}, device="{device}"{rg})'


def _gen_tensor_list_create(var_name, shapes, dtype_str, device, requires_grad=False,
                            create_func="randn"):
    """生成 tensor list 创建语句，如 tensors = [torch.randn(...), torch.randn(...)]。"""
    if create_func in ("rand_bool", "randint"):
        requires_grad = False
    rg = ", requires_grad=True" if requires_grad else ""
    elems = []
    for s in shapes:
        if create_func == "rand_bool":
            elems.append(f'torch.randint(0, 2, {s}, device="{device}").bool()')
        elif create_func == "randint":
            elems.append(f'torch.randint(0, 10, {s}, dtype=torch.{dtype_str}, device="{device}"{rg})')
        elif create_func == "rand":
            elems.append(f'torch.rand({s}, dtype=torch.{dtype_str}, device="{device}"{rg})')
        else:
            elems.append(f'torch.randn({s}, dtype=torch.{dtype_str}, device="{device}"{rg})')
    return f'{var_name} = [{", ".join(elems)}]'


def _get_tensor_opt_positional_names(func_str):
    """返回函数签名中 * 之前的 Optional Tensor 参数名集合。
    用于 yaml_nta 索引时跳过 Tensor? 参数，保持与 YAML 的正确对应关系。"""
    paren_idx = func_str.index("(")
    close_paren = _find_matching_paren(func_str, paren_idx)
    params_str = func_str[paren_idx + 1:close_paren]
    names = set()
    for part in _split_params(params_str):
        part = part.strip()
        if part == "*":
            break
        if "=" in part:
            part = part[:part.index("=")].strip()
        pieces = part.rsplit(" ", 1)
        if len(pieces) != 2:
            continue
        ptype, pname = pieces[0].strip(), pieces[1].strip()
        if "Tensor" in ptype and "?" in ptype:
            names.add(pname)
    return names


def _parse_non_tensor_args(func_str):
    """
    从函数签名解析非 Tensor 参数，返回 (positional_args, keyword_args)。

    positional_args: [(name, value_str), ...] — * 之前的非 Tensor 参数
    keyword_args: [(name, value_str), ...] — * 之后的非 Tensor 参数
    """
    paren_idx = func_str.index("(")
    close_paren = _find_matching_paren(func_str, paren_idx)
    params_str = func_str[paren_idx + 1:close_paren]

    positional = []
    keyword = []
    in_kwargs = False

    for part in _split_params(params_str):
        part = part.strip()
        if part == "*":
            in_kwargs = True
            continue
        if not part:
            continue

        # 提取默认值
        default_val = None
        if "=" in part:
            eq_idx = part.index("=")
            default_val = part[eq_idx + 1:].strip()
            part = part[:eq_idx].strip()

        pieces = part.rsplit(" ", 1)
        if len(pieces) != 2:
            continue
        ptype, pname = pieces[0].strip(), pieces[1].strip()

        # 跳过必选 Tensor 参数（由 get_tensor_param_names 处理）
        if "Tensor" in ptype and "?" not in ptype and "[]" not in ptype:
            continue
        # Optional Tensor (Tensor?) → 传 None
        if "Tensor" in ptype and "?" in ptype:
            if default_val is not None:
                value_str = default_val
            else:
                value_str = "None"
            if in_kwargs:
                keyword.append((pname, value_str))
            else:
                positional.append((pname, value_str))
            continue
        # TensorList (Tensor[]) → 跳过，由 Tensor 参数处理
        if "Tensor" in ptype and "[]" in ptype:
            continue

        # 生成默认值
        value_str = _default_for_type(ptype, default_val)
        if value_str is None:
            continue

        if in_kwargs:
            keyword.append((pname, value_str))
        else:
            positional.append((pname, value_str))

    return positional, keyword


def _default_for_type(ptype, explicit_default):
    """为非 Tensor 参数类型生成默认值字符串。"""
    import re as _re
    # Reduction 枚举映射（aten schema 中用名称，Python API 用整数）
    _REDUCTION_ENUM = {"Mean": "1", "Sum": "2"}
    if explicit_default is not None:
        # 处理已有的默认值
        d = explicit_default.strip()
        # Reduction 枚举 → 整数
        if d in _REDUCTION_ENUM:
            return _REDUCTION_ENUM[d]
        if d in ("True", "False", "None"):
            return d
        if d.startswith("'") or d.startswith('"'):
            return d
        # 数值或列表等直接返回
        return d

    # 没有显式默认值，根据类型推导
    ptype_clean = ptype.replace("(", "").replace(")", "").strip()
    # 可选 int/SymInt 数组 (int[N]?, SymInt[N]?)：无默认时用 [0]*N（dim=0 对任意维度都安全）
    import re as _re
    m_opt_arr = _re.match(r'^(?:SymInt|int)\[(\d+)\]\?$', ptype_clean)
    if m_opt_arr:
        n = int(m_opt_arr.group(1))
        return "[0] * " + str(n)
    if ptype_clean == "Scalar":
        return "1"
    if ptype_clean == "ScalarType":
        return "torch.float16"
    if ptype_clean in ("int", "SymInt"):
        return "0"
    if ptype_clean == "bool":
        return "False"
    if ptype_clean == "float":
        return "0.0"
    if ptype_clean == "str":
        return "'none'"
    if ptype_clean in ("int[]", "SymInt[]"):
        return "[0]"
    if ptype_clean == "float[]":
        return "[0.0]"
    # SymInt[N] 或 int[N] 形式 (如 SymInt[2], SymInt[3], int[2], int[3])
    m = _re.match(r'^(?:SymInt|int)\[(\d+)\]$', ptype_clean)
    if m:
        n = int(m.group(1))
        return "[4] * " + str(n)
    # bool[N] 形式 (如 bool[2])
    m_bool = _re.match(r'^bool\[(\d+)\]$', ptype_clean)
    if m_bool:
        n = int(m_bool.group(1))
        return "[True] * " + str(n)
    # 未知类型跳过
    return None


def _build_call_args(vars_list, positional_args, keyword_args, static_suffix=""):
    """
    构建算子调用参数字符串（旧版，Tensor 全部前置）。
    仅供 make_graphed 等不需要严格参数顺序的场合使用。
    """
    parts = []
    for v in vars_list:
        parts.append(f"{v}{static_suffix}")
    for _, val in positional_args:
        parts.append(val)
    for name, val in keyword_args:
        parts.append(f"{name}={val}")
    return ", ".join(parts)


def _build_interleaved_call(func_str, tensor_var_map, positional_args, keyword_args,
                            var_suffix=""):
    """
    按签名顺序构建调用参数字符串，正确交织 Tensor 和非 Tensor 参数。

    例如 gather(Tensor self, int dim, Tensor index, *, bool sparse_grad=False)
    会生成 "t_self, 0, index, sparse_grad=False" 而非错误的 "t_self, index, 0, sparse_grad=False"。

    支持 * 后的必选 Tensor 参数（keyword_tensor），以 name=var 形式传入。

    tensor_var_map: {param_name -> var_name}，Tensor 参数名到变量名的映射
    positional_args: [(name, value_str), ...] * 之前的非 Tensor 参数
    keyword_args: [(name, value_str), ...] * 之后的非 Tensor 参数
    var_suffix: 变量名后缀，如 "_st" 用于 static 变量
    """
    paren_idx = func_str.index("(")
    close_paren = _find_matching_paren(func_str, paren_idx)
    params_str = func_str[paren_idx + 1:close_paren]

    positional_dict = {name: val for name, val in positional_args}
    # 已在 keyword_args 中的参数名：签名遍历时不再位置化，避免"多个值"错误
    keyword_names = {name for name, _ in keyword_args}
    parts = []
    kw_parts = []  # * 之后的参数（keyword-only）
    # 当 Tensor? 被跳过（在 keyword_names 中）时，后续所有参数必须用关键字方式传递，
    # 否则 C++ dispatch 会按位置映射导致参数错位
    force_kwargs = False
    extra_kwargs = []  # 收集被强制转为关键字的参数
    in_kwargs = False

    for part in _split_params(params_str):
        part = part.strip()
        if part == "*":
            in_kwargs = True
            continue
        if not part:
            continue

        # 去掉默认值
        if "=" in part:
            part = part[:part.index("=")].strip()
        pieces = part.rsplit(" ", 1)
        if len(pieces) != 2:
            continue
        ptype, pname = pieces[0].strip(), pieces[1].strip()

        if in_kwargs:
            # * 之后的参数全部用 keyword 方式
            if "Tensor" in ptype and "?" not in ptype:
                # keyword-only 必选 Tensor
                if pname in tensor_var_map:
                    kw_parts.append(f"{pname}={tensor_var_map[pname]}{var_suffix}")
            elif "Tensor" in ptype and "?" in ptype:
                # keyword-only Optional Tensor → pass as keyword arg if in tensor_var_map
                if pname in tensor_var_map:
                    kw_parts.append(f"{pname}={tensor_var_map[pname]}{var_suffix}")
            # 其他 keyword args 由 keyword_args 列表处理
            continue

        if "Tensor" in ptype and "?" not in ptype and "[]" not in ptype:
            # 必选 Tensor 参数
            if pname in tensor_var_map:
                if force_kwargs:
                    extra_kwargs.append(f"{pname}={tensor_var_map[pname]}{var_suffix}")
                else:
                    parts.append(f"{tensor_var_map[pname]}{var_suffix}")
        elif "Tensor" in ptype and "[]" in ptype and "?" not in ptype:
            # TensorList (Tensor[])
            if pname in tensor_var_map:
                if force_kwargs:
                    extra_kwargs.append(f"{pname}={tensor_var_map[pname]}{var_suffix}")
                else:
                    parts.append(f"{tensor_var_map[pname]}{var_suffix}")
        elif "Tensor" in ptype and "?" in ptype:
            # Optional Tensor → 优先使用 tensor_var_map（pass_tensor=true），否则取 None
            if pname in tensor_var_map:
                if force_kwargs:
                    extra_kwargs.append(f"{pname}={tensor_var_map[pname]}{var_suffix}")
                else:
                    parts.append(f"{tensor_var_map[pname]}{var_suffix}")
            elif pname not in keyword_names:
                parts.append(positional_dict.get(pname, "None"))
            else:
                force_kwargs = True
        elif "?" in ptype and pname not in keyword_names:
            # Optional non-Tensor 位置参数 (bool?, int?, float?, Scalar? 等)
            if force_kwargs:
                extra_kwargs.append(f"{pname}={positional_dict.get(pname, 'None')}")
            else:
                parts.append(positional_dict.get(pname, "None"))
        elif pname in positional_dict:
            # 非 Tensor 位置参数（int, bool, Scalar 等）
            if force_kwargs:
                extra_kwargs.append(f"{pname}={positional_dict[pname]}")
            else:
                parts.append(positional_dict[pname])
        elif pname in keyword_names:
            # 非 Tensor 参数被移到 keyword_args 中传递，
            # 后续 Tensor 参数必须也用 keyword 方式，否则位置会错位
            force_kwargs = True

    # 被强制转为关键字的参数
    for kw in extra_kwargs:
        parts.append(kw)
    # * 之后的必选 Tensor 参数
    for kw in kw_parts:
        parts.append(kw)
    # * 之后的关键字参数
    for name, val in keyword_args:
        parts.append(f"{name}={val}")

    return ", ".join(parts)


def _gen_kwargs_str(kwargs):
    """生成 kwargs 调用字符串（兼容旧 YAML kwargs 字段）。"""
    items = []
    for k, v in kwargs.items():
        if isinstance(v, str):
            # torch.* / True / False / None 等 Python 表达式，不加引号
            if v.startswith("torch.") or v in ("True", "False", "None"):
                items.append(f'{k}={v}')
            else:
                items.append(f'{k}="{v}"')
        elif v is None:
            items.append(f"{k}=None")
        else:
            items.append(f"{k}={v}")
    return ", ".join(items)


# ============================================================
# NPU ACLGraph 测试生成
# ============================================================

def gen_npu_make_graphed(op):
    """生成 make_graphed_callables 测试方法。"""
    test_name = sanitize_test_name(op["name"])
    op_base = resolve_op_call(op["func"])
    input_gen = op.get("input_gen", {})
    raw_params = get_tensor_param_names(op["func"])
    yaml_dtype = op.get("dtype", ["float16"])[0]
    source = op.get("source", "official")
    # Custom 算子在 NPU 上多数不支持 float16，改用 float32 作为默认
    if source == "custom" and yaml_dtype == "float16":
        yaml_dtype = "float32"

    if not raw_params:
        return None

    # 安全变量名映射: param_name -> var_name
    var_map = {p: safe_var_name(p) for p in raw_params}
    vars_list = [var_map[p] for p in raw_params]

    # Shape 查找
    def get_shape(pname):
        if pname in input_gen and "shape" in input_gen[pname]:
            return input_gen[pname]["shape"]
        return [4, 16]

    # 智能 dtype 推导（算子级）
    dtype_str, create_func = _infer_tensor_dtype(op["name"], yaml_dtype)

    # per-tensor dtype（int/bool 参数保持原 dtype，浮点用算子级）
    is_custom = (source == "custom")
    param_dtype_map = {p: _resolve_tensor_dtype(p, input_gen, dtype_str, create_func, is_custom)
                       for p in raw_params}
    float_params = {p for p, v in param_dtype_map.items() if v[1] not in ("rand_bool", "randint", "randperm", "full")}

    fn_params = ", ".join(vars_list)
    static_vars = [f"{v}_s" for v in vars_list]

    op_lookup_fn = "_custom_npu_op" if source == "custom" else "_npu_op"

    lines = []
    lines.append(f'def test_aclgraph_{test_name}_fwd_bwd(self):')
    lines.append(f'    """[make_graphed] {op["name"]}"""')
    lines.append(f'    op_name = "{op["name"]}"')
    lines.append(f'    graphed_fn = None')
    lines.append(f'    try:')
    lines.append(f'        torch.npu.set_device(0)')
    lines.append(f'        op_fn = {op_lookup_fn}("{op_base}")')
    lines.append(f'')
    lines.append(f'        def fn({fn_params}):')
    lines.append(f'            return op_fn({fn_params})')
    lines.append(f'')

    # Static tensors for make_graphed_callables（仅浮点 tensor 需要 requires_grad）
    for p, v in zip(raw_params, vars_list):
        shape = get_shape(p)
        t_dtype, t_create, t_vrange = param_dtype_map[p]
        can_rg = p in float_params
        lines.append(f'        {_gen_tensor_create(f"{v}_s", shape, t_dtype, "npu", can_rg, t_create, t_vrange)}')
    lines.append(f'        graphed_fn = torch_npu.npu.make_graphed_callables(fn, ({", ".join(static_vars)},))')
    lines.append(f'')
    lines.append(f'        for _ in range(3):')

    # Create fresh data
    for p, v in zip(raw_params, vars_list):
        shape = get_shape(p)
        t_dtype, t_create, t_vrange = param_dtype_map[p]
        lines.append(f'            {_gen_tensor_create(f"{v}_data", shape, t_dtype, "npu", False, t_create, t_vrange)}')

    # Eager（仅浮点 tensor 设 requires_grad）
    for p, v in zip(raw_params, vars_list):
        rg_suffix = ".requires_grad_(True)" if p in float_params else ""
        lines.append(f'            {v}_e = {v}_data.clone(){rg_suffix}')
    lines.append(f'            out_e = op_fn({", ".join(f"{v}_e" for v in vars_list)})')
    lines.append(f'            out_e_0 = _npu_first_float_tensor(out_e)')
    lines.append(f'            grad_out = torch.ones_like(out_e_0, device="npu")')
    lines.append(f'            out_e_0.backward(grad_out)')

    # Graphed（同上）
    for p, v in zip(raw_params, vars_list):
        rg_suffix = ".requires_grad_(True)" if p in float_params else ""
        lines.append(f'            {v}_g = {v}_data.clone(){rg_suffix}')
    lines.append(f'            out_g = graphed_fn({", ".join(f"{v}_g" for v in vars_list)})')
    lines.append(f'            _npu_first_float_tensor(out_g).backward(grad_out)')

    # Compare
    check_output = op.get("check_output", True)
    skip_oi = op.get("skip_output_indices", None)
    if check_output:
        if skip_oi:
            lines.append(f'            _npu_assert_outputs_equal(self, out_g, out_e, skip_indices={{{", ".join(str(x) for x in skip_oi)}}})')
        else:
            lines.append(f'            _npu_assert_outputs_equal(self, out_g, out_e)')
        for v in vars_list:
            lines.append(f'            if {v}_e.grad is not None and {v}_g.grad is not None:')
            lines.append(f'                self.assertEqual({v}_g.grad.cpu(), {v}_e.grad.cpu(), atol=1e-3, rtol=1e-3)')
    # 每轮结束：sync 并清理中间变量，防止 graphed_fn 静态输出内存在多轮/多 test 间污染
    lines.append(f'            torch.npu.synchronize()')
    lines.append(f'            del out_e, out_e_0, out_g, grad_out')

    lines.append(f'')
    lines.append(f'        _report.record(op_name, "{source}", "make_graphed", "PASS")')
    lines.append(f'    except Exception as e:')
    lines.append(f'        _report.record(op_name, "{source}", "make_graphed", "FAIL", traceback.format_exc())')
    lines.append(f'        raise')
    lines.append(f'    finally:')
    lines.append(f'        # 异常时兜底：将所有 NPU tensor 引用置 None，防止污染后续测试')
    # 循环内的中间变量
    lines.append(f'        out_e = out_e_0 = out_g = grad_out = None')
    for v in vars_list:
        lines.append(f'        {v}_data = {v}_e = {v}_g = None')
    # 静态 tensor 和 graphed_fn（置 None 而非 del，避免未赋值时 NameError）
    for v in vars_list:
        lines.append(f'        {v}_s = None')
    lines.append(f'        graphed_fn = None')
    lines.append(f'        torch.npu.synchronize()')
    lines.append(f'        gc.collect()')
    lines.append(f'        torch.npu.empty_cache()')

    return _indent("\n".join(lines), 1)


def gen_npu_graph_capture(op, with_backward=False):
    """生成 graph_capture / graph_capture_bwd 测试方法。"""
    test_name = sanitize_test_name(op["name"])
    op_base = resolve_op_call(op["func"])
    input_gen = op.get("input_gen", {})
    all_tensor_params = get_all_tensor_params_ordered(op["func"], input_gen)
    yaml_dtype = op.get("dtype", ["float16"])[0]
    source = op.get("source", "official")
    # Custom 算子在 NPU 上多数不支持 float16，改用 float32 作为默认
    if source == "custom" and yaml_dtype == "float16":
        yaml_dtype = "float32"
    suffix = "_fwd_bwd" if with_backward else "_fwd"
    mode = "graph_capture_bwd" if with_backward else "graph_capture"

    if not all_tensor_params:
        return None

    # 按签名顺序构建变量名列表，保留类型信息
    ordered_vars = [(safe_var_name(p), kind) for p, kind in all_tensor_params]
    # 仅 plain tensor 的变量（用于 backward grad 比较）
    plain_vars = [v for v, k in ordered_vars if k in ("tensor", "keyword_tensor")]
    # tensor 参数名 -> 变量名映射（用于 _build_interleaved_call）
    tensor_var_map = {pname: safe_var_name(pname) for pname, _ in all_tensor_params}

    def get_shape(pname):
        if pname in input_gen and "shape" in input_gen[pname]:
            return input_gen[pname]["shape"]
        return [4, 16]

    def get_tensor_list_shapes(pname):
        if pname in input_gen and "tensor_list" in input_gen[pname]:
            return input_gen[pname]["tensor_list"]
        return [[4, 16], [4, 16]]

    # 智能 dtype 推导（算子级，作为浮点 tensor 的默认值）
    dtype_str, create_func = _infer_tensor_dtype(op["name"], yaml_dtype)

    # 预计算每个 tensor 参数的 per-tensor dtype（int/bool 优先，浮点用算子级）
    is_custom = (source == "custom")
    param_dtype_map = {}  # pname -> (dtype_str, create_func, value_range)
    for pname, kind in all_tensor_params:
        if kind in ("tensor", "keyword_tensor"):
            param_dtype_map[pname] = _resolve_tensor_dtype(pname, input_gen, dtype_str, create_func, is_custom)
        else:
            param_dtype_map[pname] = (dtype_str, create_func, None)
    # 可以 requires_grad 的参数（浮点型）
    float_params = {p for p, v in param_dtype_map.items() if v[1] not in ("rand_bool", "randint", "randperm", "full")}

    # 从签名解析非 Tensor 参数
    positional_args, keyword_args = _parse_non_tensor_args(op["func"])
    # 移除已作为 tensor 参数生成的 Optional Tensor（避免同时传 tensor 和 None）
    _tensor_param_names = {pname for pname, _ in all_tensor_params}
    positional_args = [(n, v) for n, v in positional_args if n not in _tensor_param_names]
    keyword_args = [(n, v) for n, v in keyword_args if n not in _tensor_param_names]
    # 用 YAML non_tensor_args 覆盖签名推导的默认位置参数值（跳过 Tensor? 和 bool 值）
    yaml_nta = op.get("non_tensor_args") or []
    if yaml_nta:
        _tensor_opt_names = _get_tensor_opt_positional_names(op["func"])
        _non_tensor_pos = [(n, v) for n, v in positional_args if n not in _tensor_opt_names]
        for _i, _v in enumerate(yaml_nta):
            if _i >= len(_non_tensor_pos) or isinstance(_v, bool):
                continue
            _pname = _non_tensor_pos[_i][0]
            for _j, (_n, _) in enumerate(positional_args):
                if _n == _pname:
                    positional_args[_j] = (_n, repr(_v))
                    break
    # 兼容旧 YAML kwargs 字段
    yaml_kwargs = op.get("kwargs", {})
    # 获取签名中所有参数名，用于过滤 yaml_kwargs 中不存在的键
    _sig_param_names = _get_all_param_names(op["func"])
    def _format_kwarg_value(v):
        if isinstance(v, str):
            if v.startswith("torch."):
                return v  # 代码引用，不加引号
            return f"'{v}'"
        elif v is None:
            return "None"
        else:
            return str(v)

    if yaml_kwargs and not keyword_args:
        for k, v in yaml_kwargs.items():
            # 跳过签名中不存在的参数名（避免传入多余参数导致 argument count mismatch）
            if k not in _sig_param_names:
                continue
            # 跳过已作为 tensor 参数生成的 keyword Optional Tensor
            if k in _tensor_param_names:
                continue
            keyword_args.append((k, _format_kwarg_value(v)))
        # 将不在 yaml_kwargs 中的 positional_args 也转为 keyword args，避免位置偏移
        for _n, _val in positional_args:
            if _n not in yaml_kwargs:
                keyword_args.append((_n, _val))
        positional_args = []

    # yaml_kwargs 中与 positional_args 或 keyword_args 同名的项强制覆盖
    # 处理 keyword_args 非空（有 * 分隔符）但 yaml_kwargs 仍需覆盖 positional/keyword 值的情况
    # 例如 npu_ffn: activation 是 positional arg，但 registry 在 kwargs 中指定 "silu"
    if yaml_kwargs:
        for _i, (_n, _) in enumerate(positional_args):
            if _n in yaml_kwargs:
                positional_args[_i] = (_n, _format_kwarg_value(yaml_kwargs[_n]))
        for _i, (_n, _) in enumerate(keyword_args):
            if _n in yaml_kwargs:
                keyword_args[_i] = (_n, _format_kwarg_value(yaml_kwargs[_n]))

    # 按签名顺序交织 Tensor 与非 Tensor 参数（修复 gather 类算子调用顺序）
    call_full = _build_interleaved_call(op["func"], tensor_var_map, positional_args, keyword_args)
    call_static_full = _build_interleaved_call(op["func"], tensor_var_map, positional_args,
                                               keyword_args, "_st")

    rg = with_backward
    op_lookup_fn = "_custom_npu_op" if source == "custom" else "_npu_op"

    lines = []
    lines.append(f'def test_aclgraph_{test_name}{suffix}(self):')
    lines.append(f'    """[{mode}] {op["name"]}"""')
    lines.append(f'    op_name = "{op["name"]}"')
    lines.append(f'    g = None')
    lines.append(f'    try:')
    lines.append(f'        torch.npu.set_device(0)')
    lines.append(f'        op_fn = {op_lookup_fn}("{op_base}")')
    lines.append(f'')
    lines.append(f'        for trial in range(3):')

    # Create tensors（per-tensor dtype；bool/int 自动不设 requires_grad）
    for (pname, _), (var, kind) in zip(all_tensor_params, ordered_vars):
        if kind in ("tensor", "keyword_tensor"):
            shape = get_shape(pname)
            t_dtype, t_create, t_vrange = param_dtype_map[pname]
            can_rg = rg and pname in float_params
            lines.append(f'            {_gen_tensor_create(var, shape, t_dtype, "npu", can_rg, t_create, t_vrange)}')
        else:
            shapes = get_tensor_list_shapes(pname)
            lines.append(f'            {_gen_tensor_list_create(var, shapes, dtype_str, "npu", rg, create_func)}')

    # Eager reference
    lines.append(f'            out_e = op_fn({call_full})')

    # Warmup
    lines.append(f'            s = torch.npu.Stream()')
    lines.append(f'            with torch.npu.stream(s):')
    lines.append(f'                for _ in range(3):')
    lines.append(f'                    _ = op_fn({call_full})')
    lines.append(f'            torch.npu.synchronize()')

    # Graph capture with static copies（仅对浮点 tensor 设 requires_grad）
    for (pname, _), (var, kind) in zip(all_tensor_params, ordered_vars):
        can_rg = rg and pname in float_params
        clone_extra = ".requires_grad_(True)" if can_rg else ""
        if kind in ("tensor", "keyword_tensor"):
            lines.append(f'            {var}_st = {var}.clone(){clone_extra}')
        else:
            lines.append(f'            {var}_st = [t.clone(){clone_extra} for t in {var}]')

    lines.append(f'            g = torch.npu.NPUGraph()')
    lines.append(f'            with torch.npu.graph(g):')
    lines.append(f'                out_st = op_fn({call_static_full})')

    # Replay and compare
    check_output = op.get("check_output", True)
    skip_oi = op.get("skip_output_indices", None)
    lines.append(f'            g.replay()')
    lines.append(f'            torch.npu.synchronize()  # graph replay 是异步的，sync 后才能读结果')
    if check_output:
        if skip_oi:
            lines.append(f'            _npu_assert_outputs_equal(self, out_st, out_e, skip_indices={{{", ".join(str(x) for x in skip_oi)}}})')
        else:
            lines.append(f'            _npu_assert_outputs_equal(self, out_st, out_e)')

    if with_backward:
        lines.append(f'')
        lines.append(f'            # Backward comparison')
        lines.append(f'            out_e_0 = _npu_first_float_tensor(out_e)')
        lines.append(f'            grad_out = torch.ones_like(out_e_0, device="npu")')
        lines.append(f'            out_e_0.backward(grad_out.clone())')
        lines.append(f'            _npu_first_float_tensor(out_st).backward(grad_out.clone())')
        lines.append(f'            torch.npu.synchronize()')
        if check_output:
            for v in plain_vars:
                lines.append(f'            if {v}.grad is not None and {v}_st.grad is not None:')
                lines.append(f'                self.assertEqual({v}_st.grad.cpu(), {v}.grad.cpu(), atol=1e-3, rtol=1e-3)')
        lines.append(f'            del out_e_0, grad_out')

    # 每轮结束：等 AclmdlRIDestroy 在 NPU 侧的异步 free 命令完成，再释放缓存
    lines.append(f'            del out_e, out_st')
    lines.append(f'            del g; g = None')
    lines.append(f'            torch.npu.synchronize()  # 等 del g 触发的 NPU 侧 destroy 完成')
    lines.append(f'            gc.collect()')
    lines.append(f'            torch.npu.empty_cache()')
    lines.append(f'')
    lines.append(f'        _report.record(op_name, "{source}", "{mode}", "PASS")')
    lines.append(f'    except Exception as e:')
    lines.append(f'        _report.record(op_name, "{source}", "{mode}", "FAIL", traceback.format_exc())')
    lines.append(f'        raise')
    lines.append(f'    finally:')
    lines.append(f'        # 异常时兜底：将所有 NPU tensor 引用置 None，防止污染后续测试')
    # 输出 tensor（赋值而非 del，避免异常发生在赋值前时的 NameError）
    lines.append(f'        out_e = out_st = None')
    if with_backward:
        lines.append(f'        out_e_0 = grad_out = None')
    # 输入 tensor 及其静态拷贝
    for (pname, _), (var, kind) in zip(all_tensor_params, ordered_vars):
        lines.append(f'        {var} = {var}_st = None')
    lines.append(f'        if g is not None:')
    lines.append(f'            del g')
    lines.append(f'        torch.npu.synchronize()')
    lines.append(f'        gc.collect()')
    lines.append(f'        torch.npu.empty_cache()')

    return _indent("\n".join(lines), 1)


_NPU_IMPORTS = '''\
#!/usr/bin/env python3
"""
ACLGraph 算子测试（自动生成，不要手动编辑）。
由 gen_tests.py 从 aclgraph_ops.yaml 生成。
包含两个测试类：
  TestAclgraphNativeOps — aten:: 原生算子（official + aten_composite）
  TestAclgraphCustomOps — npu:: 自定义算子（custom）
"""

import gc
import os
import sys
import traceback
import torch
import torch_npu
from torch.testing._internal.common_utils import run_tests, TestCase

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_report import AclgraphTestReport

_report = AclgraphTestReport()


def _resolve_overload(op):
    """如果 op 是 OpOverloadPacket，解析为可调用的 overload。"""
    if type(op).__name__ == "OpOverloadPacket":
        if hasattr(op, "default"):
            return op.default
        # 尝试第一个可用的 overload
        overloads = list(op.overloads()) if hasattr(op, "overloads") else []
        if overloads:
            return getattr(op, overloads[0])
    return op


def _npu_op(name):
    """根据算子名获取 aten:: 原生算子可调用函数（torch 命名空间优先）。"""
    if hasattr(torch, name):
        return _resolve_overload(getattr(torch, name))
    if hasattr(torch.nn.functional, name):
        return getattr(torch.nn.functional, name)
    if hasattr(torch_npu, name):
        return _resolve_overload(getattr(torch_npu, name))
    if hasattr(torch.ops.aten, name):
        return _resolve_overload(getattr(torch.ops.aten, name))
    if hasattr(torch.ops.npu, name):
        return _resolve_overload(getattr(torch.ops.npu, name))
    raise RuntimeError(f"Cannot find op: {name}")


def _custom_npu_op(name):
    """根据算子名获取 npu:: 自定义算子可调用函数（torch_npu 命名空间优先）。"""
    if hasattr(torch_npu, name):
        return _resolve_overload(getattr(torch_npu, name))
    if hasattr(torch.ops.npu, name):
        return _resolve_overload(getattr(torch.ops.npu, name))
    if hasattr(torch, name):
        return _resolve_overload(getattr(torch, name))
    if hasattr(torch.nn.functional, name):
        return getattr(torch.nn.functional, name)
    raise RuntimeError(f"Cannot find custom npu op: {name}")


def _npu_first_float_tensor(out):
    """从输出中获取第一个浮点 Tensor（兼容单 Tensor 和 tuple/list 返回值）。"""
    if isinstance(out, (tuple, list)):
        for t in out:
            if isinstance(t, torch.Tensor) and t.is_floating_point():
                return t
        # 兜底：返回第一个 Tensor
        for t in out:
            if isinstance(t, torch.Tensor):
                return t
        return out[0]
    return out


def _npu_assert_outputs_equal(tc, out1, out2, atol=1e-3, rtol=1e-3, skip_indices=None):
    """比较算子输出，兼容单 Tensor 和 tuple/list 返回值。
    skip_indices: set of int，跳过非确定性输出（如 seed/offset 或未初始化 buffer）。
    """
    if isinstance(out1, (tuple, list)):
        for i, (t1, t2) in enumerate(zip(out1, out2)):
            if skip_indices and i in skip_indices:
                continue
            if isinstance(t1, torch.Tensor) and isinstance(t2, torch.Tensor):
                tc.assertEqual(t1.detach().cpu(), t2.detach().cpu(), atol=atol, rtol=rtol)
    else:
        tc.assertEqual(out1.detach().cpu(), out2.detach().cpu(), atol=atol, rtol=rtol)

'''

_NPU_CLASS_HEADER = '''\

# ============================================================
# {class_doc}
# ============================================================
class {class_name}(TestCase):
    """{class_doc}"""

    def setUp(self):
        torch.npu.set_device(0)
        torch.npu.synchronize()
        torch.npu.empty_cache()

    def tearDown(self):
        # unittest 保证无论测试成功还是失败都会调用此方法。
        # 多次 gc.collect() 确保 finalizer 队列中的 NPU 对象（如 NPUGraph）
        # 被彻底析构，避免其延迟释放的静态缓冲区污染下一个测试。
        torch.npu.synchronize()
        gc.collect()
        gc.collect()  # 第二次：收集第一次 finalizer 触发的新循环
        torch.npu.empty_cache()

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        _report.print_summary()
        _report.export_all()

'''


def _write_npu_class(f, ops, sources, class_name, class_doc, skip_cpu_rules=False):
    """向已打开的文件对象写入一个测试类（class 声明 + 所有测试方法）。

    返回 (count, skipped) 用于日志打印。
    """
    enabled_ops = [op for op in ops
                   if op.get("status") == "enabled"
                   and op.get("source") in sources]

    f.write(_NPU_CLASS_HEADER.format(class_name=class_name, class_doc=class_doc))

    count = 0
    skipped = 0
    for op in enabled_ops:
        if skip_cpu_rules and _should_skip_cpu(op["name"]):
            skipped += 1
            continue
        test_mode = op.get("test_mode", "graph_capture")
        try:
            if test_mode == "make_graphed":
                code = gen_npu_make_graphed(op)
            elif test_mode == "graph_capture_bwd":
                code = gen_npu_graph_capture(op, with_backward=True)
            else:
                code = gen_npu_graph_capture(op, with_backward=False)

            if code:
                f.write(code)
                f.write("\n\n")
                count += 1
        except Exception as e:
            f.write(f"    # SKIP: Failed to generate for {op['name']}: {e}\n\n")

    return count, skipped


def generate_npu_test_file(ops, output_path):
    """生成 NPU ACLGraph 测试文件，包含两个测试类：
      - TestAclgraphNativeOps: aten:: 原生算子（official + aten_composite）
      - TestAclgraphCustomOps: npu:: 自定义算子（custom）
    """
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(_NPU_IMPORTS)

        # 原生算子类（与 CPU skip 规则对齐）
        native_count, native_skipped = _write_npu_class(
            f, ops,
            sources=["official", "aten_composite"],
            class_name="TestAclgraphNativeOps",
            class_doc="ACLGraph 原生算子测试（official + aten_composite）",
            skip_cpu_rules=True,
        )

        # NPU 自定义算子类（npu:: ops，无需对齐 CPU skip 规则）
        custom_count, _ = _write_npu_class(
            f, ops,
            sources=["custom"],
            class_name="TestAclgraphCustomOps",
            class_doc="ACLGraph NPU 自定义算子测试（npu:: ops）",
            skip_cpu_rules=False,
        )

        f.write('\nif __name__ == "__main__":\n    run_tests()\n')

    print(f"[gen_tests] Generated {output_path}:")
    print(f"  TestAclgraphNativeOps: {native_count} tests"
          f" (skipped {native_skipped} ops aligned with CPU skip rules)")
    print(f"  TestAclgraphCustomOps: {custom_count} tests")


# ============================================================
# CUDA Graph 镜像测试生成
# ============================================================

def gen_cuda_make_graphed(op):
    """CUDA 版 make_graphed_callables 测试。"""
    test_name = sanitize_test_name(op["name"])
    op_base = resolve_op_call(op["func"])
    input_gen = op.get("input_gen", {})
    raw_params = get_tensor_param_names(op["func"])
    yaml_dtype = op.get("dtype", ["float16"])[0]

    if not raw_params:
        return None

    var_map = {p: safe_var_name(p) for p in raw_params}
    vars_list = [var_map[p] for p in raw_params]

    def get_shape(pname):
        if pname in input_gen and "shape" in input_gen[pname]:
            return input_gen[pname]["shape"]
        return [4, 16]

    # 智能 dtype 推导（算子级）
    dtype_str, create_func = _infer_tensor_dtype(op["name"], yaml_dtype)

    # per-tensor dtype
    param_dtype_map = {p: _resolve_tensor_dtype(p, input_gen, dtype_str, create_func)
                       for p in raw_params}
    float_params = {p for p, v in param_dtype_map.items() if v[1] not in ("rand_bool", "randint", "randperm", "full")}

    fn_params = ", ".join(vars_list)
    static_vars = [f"{v}_s" for v in vars_list]

    lines = []
    lines.append(f'def test_cudagraph_{test_name}_fwd_bwd(self):')
    lines.append(f'    """[make_graphed CUDA] {op["name"]}"""')
    lines.append(f'    op_name = "{op["name"]}"')
    lines.append(f'    graphed_fn = None')
    lines.append(f'    try:')
    lines.append(f'        torch.cuda.set_device(0)')
    lines.append(f'        op_fn = _cuda_op("{op_base}")')
    lines.append(f'')
    lines.append(f'        def fn({fn_params}):')
    lines.append(f'            return op_fn({fn_params})')
    lines.append(f'')

    for p, v in zip(raw_params, vars_list):
        shape = get_shape(p)
        t_dtype, t_create, t_vrange = param_dtype_map[p]
        can_rg = p in float_params
        lines.append(f'        {_gen_tensor_create(f"{v}_s", shape, t_dtype, "cuda", can_rg, t_create, t_vrange)}')
    lines.append(f'        graphed_fn = torch.cuda.make_graphed_callables(fn, ({", ".join(static_vars)},))')
    lines.append(f'')
    lines.append(f'        for _ in range(3):')

    for p, v in zip(raw_params, vars_list):
        shape = get_shape(p)
        t_dtype, t_create, t_vrange = param_dtype_map[p]
        lines.append(f'            {_gen_tensor_create(f"{v}_d", shape, t_dtype, "cuda", False, t_create, t_vrange)}')

    for p, v in zip(raw_params, vars_list):
        rg_suffix = ".requires_grad_(True)" if p in float_params else ""
        lines.append(f'            {v}_e = {v}_d.clone(){rg_suffix}')
    lines.append(f'            out_e = op_fn({", ".join(f"{v}_e" for v in vars_list)})')
    lines.append(f'            grad_out = torch.ones_like(out_e, device="cuda")')
    lines.append(f'            out_e.backward(grad_out)')

    for p, v in zip(raw_params, vars_list):
        rg_suffix = ".requires_grad_(True)" if p in float_params else ""
        lines.append(f'            {v}_g = {v}_d.clone(){rg_suffix}')
    lines.append(f'            out_g = graphed_fn({", ".join(f"{v}_g" for v in vars_list)})')
    lines.append(f'            out_g.backward(grad_out)')

    lines.append(f'            self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)')

    lines.append(f'')
    lines.append(f'        _report.record(op_name, "official", "make_graphed_cuda", "PASS")')
    lines.append(f'    except Exception as e:')
    lines.append(f'        _report.record(op_name, "official", "make_graphed_cuda", "FAIL", traceback.format_exc())')
    lines.append(f'        raise')
    lines.append(f'    finally:')
    lines.append(f'        # 资源清理：释放 graph 和缓存，防止显存泄漏')
    lines.append(f'        del graphed_fn')
    for v in vars_list:
        lines.append(f'        {v}_s = None')
    lines.append(f'        gc.collect()')
    lines.append(f'        torch.cuda.empty_cache()')

    return _indent("\n".join(lines), 1)


def gen_cuda_graph_capture(op, with_backward=False):
    """CUDA 版 graph_capture 测试。"""
    test_name = sanitize_test_name(op["name"])
    op_base = resolve_op_call(op["func"])
    input_gen = op.get("input_gen", {})
    all_tensor_params = get_all_tensor_params_ordered(op["func"], input_gen)
    yaml_dtype = op.get("dtype", ["float16"])[0]
    suffix = "_fwd_bwd" if with_backward else "_fwd"
    mode = "graph_capture_bwd_cuda" if with_backward else "graph_capture_cuda"

    if not all_tensor_params:
        return None

    ordered_vars = [(safe_var_name(p), kind) for p, kind in all_tensor_params]
    plain_vars = [v for v, k in ordered_vars if k in ("tensor", "keyword_tensor")]
    tensor_var_map = {pname: safe_var_name(pname) for pname, _ in all_tensor_params}
    rg = with_backward

    def get_shape(pname):
        if pname in input_gen and "shape" in input_gen[pname]:
            return input_gen[pname]["shape"]
        return [4, 16]

    def get_tensor_list_shapes(pname):
        if pname in input_gen and "tensor_list" in input_gen[pname]:
            return input_gen[pname]["tensor_list"]
        return [[4, 16], [4, 16]]

    # 智能 dtype 推导（算子级）
    dtype_str, create_func = _infer_tensor_dtype(op["name"], yaml_dtype)

    # per-tensor dtype
    param_dtype_map = {pname: _resolve_tensor_dtype(pname, input_gen, dtype_str, create_func)
                       for pname, _ in all_tensor_params}
    float_params = {p for p, v in param_dtype_map.items() if v[1] not in ("rand_bool", "randint", "randperm", "full")}

    # 从签名解析非 Tensor 参数
    positional_args, keyword_args = _parse_non_tensor_args(op["func"])
    # 移除已作为 tensor 参数生成的 Optional Tensor
    _tensor_param_names = {pname for pname, _ in all_tensor_params}
    positional_args = [(n, v) for n, v in positional_args if n not in _tensor_param_names]
    keyword_args = [(n, v) for n, v in keyword_args if n not in _tensor_param_names]
    # 用 YAML non_tensor_args 覆盖签名推导的默认位置参数值（跳过 Tensor? 和 bool 值）
    yaml_nta = op.get("non_tensor_args") or []
    if yaml_nta:
        _tensor_opt_names = _get_tensor_opt_positional_names(op["func"])
        _non_tensor_pos = [(n, v) for n, v in positional_args if n not in _tensor_opt_names]
        for _i, _v in enumerate(yaml_nta):
            if _i >= len(_non_tensor_pos) or isinstance(_v, bool):
                continue
            _pname = _non_tensor_pos[_i][0]
            for _j, (_n, _) in enumerate(positional_args):
                if _n == _pname:
                    positional_args[_j] = (_n, repr(_v))
                    break
    # 兼容旧 YAML kwargs 字段
    yaml_kwargs = op.get("kwargs", {})
    _sig_param_names = _get_all_param_names(op["func"])
    def _format_kwarg_value(v):
        if isinstance(v, str):
            if v.startswith("torch."):
                return v
            return f"'{v}'"
        elif v is None:
            return "None"
        else:
            return str(v)

    if yaml_kwargs and not keyword_args:
        for k, v in yaml_kwargs.items():
            if k not in _sig_param_names:
                continue
            keyword_args.append((k, _format_kwarg_value(v)))
        # 将不在 yaml_kwargs 中的 positional_args 也转为 keyword args，避免位置偏移
        for _n, _val in positional_args:
            if _n not in yaml_kwargs:
                keyword_args.append((_n, _val))
        positional_args = []

    # yaml_kwargs 中与 positional_args 或 keyword_args 同名的项强制覆盖
    if yaml_kwargs:
        for _i, (_n, _) in enumerate(positional_args):
            if _n in yaml_kwargs:
                positional_args[_i] = (_n, _format_kwarg_value(yaml_kwargs[_n]))
        for _i, (_n, _) in enumerate(keyword_args):
            if _n in yaml_kwargs:
                keyword_args[_i] = (_n, _format_kwarg_value(yaml_kwargs[_n]))

    # 按签名顺序交织 Tensor 与非 Tensor 参数（修复 gather 类算子调用顺序）
    call_full = _build_interleaved_call(op["func"], tensor_var_map, positional_args, keyword_args)
    call_static_full = _build_interleaved_call(op["func"], tensor_var_map, positional_args,
                                               keyword_args, "_st")

    lines = []
    lines.append(f'def test_cudagraph_{test_name}{suffix}(self):')
    lines.append(f'    """[{mode}] {op["name"]}"""')
    lines.append(f'    op_name = "{op["name"]}"')
    lines.append(f'    g = None')
    lines.append(f'    try:')
    lines.append(f'        torch.cuda.set_device(0)')
    lines.append(f'        op_fn = _cuda_op("{op_base}")')
    lines.append(f'')
    lines.append(f'        for trial in range(3):')

    # Create tensors（per-tensor dtype，bool/int 不设 requires_grad）
    for (pname, _), (var, kind) in zip(all_tensor_params, ordered_vars):
        if kind in ("tensor", "keyword_tensor"):
            shape = get_shape(pname)
            t_dtype, t_create, t_vrange = param_dtype_map[pname]
            can_rg = rg and pname in float_params
            lines.append(f'            {_gen_tensor_create(var, shape, t_dtype, "cuda", can_rg, t_create, t_vrange)}')
        else:
            shapes = get_tensor_list_shapes(pname)
            lines.append(f'            {_gen_tensor_list_create(var, shapes, dtype_str, "cuda", rg, create_func)}')

    lines.append(f'            out_e = op_fn({call_full})')
    lines.append(f'            s = torch.cuda.Stream()')
    lines.append(f'            with torch.cuda.stream(s):')
    lines.append(f'                for _ in range(3):')
    lines.append(f'                    _ = op_fn({call_full})')
    lines.append(f'            torch.cuda.synchronize()')

    # Static copies（仅对浮点 tensor 设 requires_grad）
    for (pname, _), (var, kind) in zip(all_tensor_params, ordered_vars):
        can_rg = rg and pname in float_params
        clone_extra = ".requires_grad_(True)" if can_rg else ""
        if kind in ("tensor", "keyword_tensor"):
            lines.append(f'            {var}_st = {var}.clone(){clone_extra}')
        else:
            lines.append(f'            {var}_st = [t.clone(){clone_extra} for t in {var}]')

    lines.append(f'            g = torch.cuda.CUDAGraph()')
    lines.append(f'            with torch.cuda.graph(g):')
    lines.append(f'                out_st = op_fn({call_static_full})')

    lines.append(f'            g.replay()')
    lines.append(f'            self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)')

    if with_backward:
        lines.append(f'')
        lines.append(f'            # Backward comparison')
        lines.append(f'            grad_out = torch.ones_like(out_e, device="cuda")')
        lines.append(f'            out_e.backward(grad_out.clone())')
        lines.append(f'            out_st.backward(grad_out.clone())')
        for v in plain_vars:
            lines.append(f'            if {v}.grad is not None and {v}_st.grad is not None:')
            lines.append(f'                self.assertEqual({v}_st.grad.cpu(), {v}.grad.cpu(), atol=1e-3, rtol=1e-3)')

    lines.append(f'')
    lines.append(f'        _report.record(op_name, "official", "{mode}", "PASS")')
    lines.append(f'    except Exception as e:')
    lines.append(f'        _report.record(op_name, "official", "{mode}", "FAIL", traceback.format_exc())')
    lines.append(f'        raise')
    lines.append(f'    finally:')
    lines.append(f'        # 资源清理：释放 graph 对象和缓存，防止显存泄漏')
    lines.append(f'        if g is not None:')
    lines.append(f'            del g')
    lines.append(f'        gc.collect()')
    lines.append(f'        torch.cuda.empty_cache()')

    return _indent("\n".join(lines), 1)


_CUDA_HEADER = '''\
#!/usr/bin/env python3
"""
CUDA Graph 镜像测试（自动生成，默认 skip）。
由 gen_tests.py 生成，与 ACLGraph 测试逻辑等价。
仅包含 aten 算子，不包含 NPU 自定义算子。
去掉 @unittest.skip 即可在 GPU 上运行。
"""

import gc
import os
import sys
import traceback
import unittest
import torch
from torch.testing._internal.common_utils import run_tests, TestCase

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_report import AclgraphTestReport

_report = AclgraphTestReport()


def _cuda_op(name):
    """根据算子名获取可调用函数。"""
    if hasattr(torch, name):
        return getattr(torch, name)
    if hasattr(torch.nn.functional, name):
        return getattr(torch.nn.functional, name)
    if hasattr(torch.ops.aten, name):
        return getattr(torch.ops.aten, name)
    raise RuntimeError(f"Cannot find op: {name}")


@unittest.skip("CUDA mirror tests disabled by default. Remove skip to run on GPU.")
class TestCudagraphOpsMirror(TestCase):
    """CUDA Graph 镜像测试。"""

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        _report.print_summary()
        _report.export_all()

'''


def generate_cuda_mirror_file(ops, output_path):
    """生成 CUDA Graph 镜像测试文件（aten 算子：official + aten_composite）。
    与 NPU TestAclgraphNativeOps 应用相同的 skip 规则，确保测试用例一致。
    """
    cuda_ops = [op for op in ops
                if op.get("status") == "enabled"
                and op.get("source") in ("official", "aten_composite")]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(_CUDA_HEADER)

        count = 0
        skipped = 0
        for op in cuda_ops:
            if _should_skip_cpu(op["name"]):
                skipped += 1
                continue
            test_mode = op.get("test_mode", "graph_capture")
            try:
                if test_mode == "make_graphed":
                    code = gen_cuda_make_graphed(op)
                elif test_mode == "graph_capture_bwd":
                    code = gen_cuda_graph_capture(op, with_backward=True)
                else:
                    code = gen_cuda_graph_capture(op, with_backward=False)

                if code:
                    f.write(code)
                    f.write("\n\n")
                    count += 1
            except Exception as e:
                f.write(f"    # SKIP: {op['name']}: {e}\n\n")

        f.write('\nif __name__ == "__main__":\n    run_tests()\n')

    print(f"[gen_tests] Generated CUDA mirror {output_path} with {count} test methods"
          f" (skipped {skipped} ops aligned with NPU skip rules)")


# ============================================================
# CPU Eager 验证测试生成
# ============================================================

_CPU_HEADER = '''\
#!/usr/bin/env python3
"""
CPU Eager 验证测试（自动生成，不要手动编辑）。
纯 CPU 前向，用于离线验证生成代码结构是否正确。
不涉及 graph capture，不需要 NPU/CUDA。
"""

import gc
import os
import sys
import traceback
import torch
from torch.testing._internal.common_utils import run_tests, TestCase

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _cpu_op(name):
    """根据算子名获取可调用函数。"""
    if hasattr(torch, name):
        return getattr(torch, name)
    if hasattr(torch.nn.functional, name):
        return getattr(torch.nn.functional, name)
    if hasattr(torch.ops.aten, name):
        return getattr(torch.ops.aten, name)
    raise RuntimeError(f"Cannot find op: {name}")


class TestCpuEagerVerify(TestCase):
    """CPU Eager 验证。"""

'''


def _infer_cpu_dtype(op_name, yaml_dtype_str):
    """CPU 测试的 dtype 推导：默认 float32，特殊算子用 int32/complex64。"""
    base = op_name.split("::")[-1].split(".")[0]
    if base in _INT_DTYPE_OPS:
        return "int32", "randint"
    if base in _COMPLEX_DTYPE_OPS:
        return "complex64", "randn"
    return "float32", "randn"


def gen_cpu_eager_test(op):
    """生成 CPU eager 前向（+ 可选反向）验证测试方法。"""
    test_name = sanitize_test_name(op["name"])
    op_base = resolve_op_call(op["func"])
    input_gen = op.get("input_gen", {})
    all_tensor_params = get_all_tensor_params_ordered(op["func"], input_gen)
    yaml_dtype = op.get("dtype", ["float16"])[0]
    with_backward = bool(op.get("has_backward"))

    if not all_tensor_params:
        return None

    ordered_vars = [(safe_var_name(p), kind) for p, kind in all_tensor_params]
    plain_vars = [v for v, k in ordered_vars if k in ("tensor", "keyword_tensor")]
    tensor_var_map = {pname: safe_var_name(pname) for pname, _ in all_tensor_params}
    _op_base = op["name"].split("::")[-1].split(".")[0]

    def get_shape(pname):
        if _op_base in _SHAPE_OVERRIDE and pname in _SHAPE_OVERRIDE[_op_base]:
            return _SHAPE_OVERRIDE[_op_base][pname]
        if pname in input_gen and "shape" in input_gen[pname]:
            return input_gen[pname]["shape"]
        return [4, 16]

    def get_tensor_list_shapes(pname):
        if pname in input_gen and "tensor_list" in input_gen[pname]:
            return input_gen[pname]["tensor_list"]
        return [[4, 16], [4, 16]]

    # CPU dtype 推导（算子级）
    dtype_str, create_func = _infer_cpu_dtype(op["name"], yaml_dtype)

    # per-tensor dtype（int/bool 参数保持 OpInfo 给的 dtype）
    param_dtype_map = {pname: _resolve_tensor_dtype(pname, input_gen, dtype_str, create_func)
                       for pname, _ in all_tensor_params}
    # 可 requires_grad 的参数（浮点型）
    float_params = {p for p, v in param_dtype_map.items() if v[1] not in ("rand_bool", "randint", "randperm", "full")}

    # 从签名解析非 Tensor 参数
    positional_args, keyword_args = _parse_non_tensor_args(op["func"])
    # 移除已作为 tensor 参数生成的 Optional Tensor
    _tensor_param_names = {pname for pname, _ in all_tensor_params}
    positional_args = [(n, v) for n, v in positional_args if n not in _tensor_param_names]
    keyword_args = [(n, v) for n, v in keyword_args if n not in _tensor_param_names]
    yaml_nta = op.get("non_tensor_args") or []
    if yaml_nta:
        _tensor_opt_names = _get_tensor_opt_positional_names(op["func"])
        _non_tensor_pos = [(n, v) for n, v in positional_args if n not in _tensor_opt_names]
        for _i, _v in enumerate(yaml_nta):
            if _i >= len(_non_tensor_pos) or isinstance(_v, bool):
                continue
            _pname = _non_tensor_pos[_i][0]
            for _j, (_n, _) in enumerate(positional_args):
                if _n == _pname:
                    positional_args[_j] = (_n, repr(_v))
                    break
    yaml_kwargs = op.get("kwargs", {})
    _sig_param_names = _get_all_param_names(op["func"])
    def _format_kwarg_value(v):
        if isinstance(v, str):
            if v.startswith("torch."):
                return v
            return f"'{v}'"
        elif v is None:
            return "None"
        else:
            return str(v)

    if yaml_kwargs and not keyword_args:
        for k, v in yaml_kwargs.items():
            if k not in _sig_param_names:
                continue
            keyword_args.append((k, _format_kwarg_value(v)))
        for _n, _val in positional_args:
            if _n not in yaml_kwargs:
                keyword_args.append((_n, _val))
        positional_args = []

    # yaml_kwargs 中与 positional_args 或 keyword_args 同名的项强制覆盖
    if yaml_kwargs:
        for _i, (_n, _) in enumerate(positional_args):
            if _n in yaml_kwargs:
                positional_args[_i] = (_n, _format_kwarg_value(yaml_kwargs[_n]))
        for _i, (_n, _) in enumerate(keyword_args):
            if _n in yaml_kwargs:
                keyword_args[_i] = (_n, _format_kwarg_value(yaml_kwargs[_n]))

    call_args = _build_interleaved_call(op["func"], tensor_var_map, positional_args, keyword_args)

    lines = []
    lines.append(f'def test_cpu_{test_name}(self):')
    lines.append(f'    """[cpu_eager] {op["name"]}"""')
    lines.append(f'    op_fn = _cpu_op("{op_base}")')
    lines.append(f'    # 创建输入')

    # 创建 tensors（反向时浮点 tensor 需要 requires_grad=True）
    for (pname, _), (var, kind) in zip(all_tensor_params, ordered_vars):
        if kind in ("tensor", "keyword_tensor"):
            shape = get_shape(pname)
            t_dtype, t_create, t_vrange = param_dtype_map[pname]
            can_rg = with_backward and pname in float_params
            lines.append(f'    {_gen_tensor_create(var, shape, t_dtype, "cpu", can_rg, t_create, t_vrange)}')
        else:
            shapes = get_tensor_list_shapes(pname)
            lines.append(f'    {_gen_tensor_list_create(var, shapes, dtype_str, "cpu", with_backward, create_func)}')

    lines.append(f'')
    lines.append(f'    # 前向')
    lines.append(f'    out = op_fn({call_args})')
    lines.append(f'')
    lines.append(f'    # 输出合法性检查（跳过非 float tensor）')
    lines.append(f'    if isinstance(out, (tuple, list)):')
    lines.append(f'        for _i, _t in enumerate(out):')
    lines.append(f'            if isinstance(_t, torch.Tensor) and _t.is_floating_point() and _t.numel() > 0:')
    lines.append(f'                self.assertFalse(_t.isnan().all(), f"output[{{_i}}] is all NaN")')
    lines.append(f'    elif isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() > 0:')
    lines.append(f'        self.assertFalse(out.isnan().all(), "output is all NaN")')

    if with_backward:
        lines.append(f'')
        lines.append(f'    # 反向')
        lines.append(f'    _out = out[0] if isinstance(out, (tuple, list)) else out')
        lines.append(f'    if isinstance(_out, torch.Tensor) and _out.is_floating_point() and _out.requires_grad:')
        lines.append(f'        grad_out = torch.ones_like(_out)')
        lines.append(f'        _out.backward(grad_out)')
        lines.append(f'        # 检查反向梯度合法性')
        for v in plain_vars:
            lines.append(f'        if {v}.grad is not None:')
            lines.append(f'            self.assertFalse({v}.grad.isnan().all(), "{v}.grad is all NaN")')

    return _indent("\n".join(lines), 1)


# 形状覆盖：需要特定输入维度的算子（YAML 中可能有错误的 shape）
# key = base op name（不含 aten:: 前缀和 overload 后缀）
_SHAPE_OVERRIDE = {
    # upsample 系列需要 4D (N,C,H,W) 输入
    "upsample_bilinear2d": {"self": [1, 2, 8, 8]},
    "upsample_nearest2d": {"self": [1, 2, 8, 8]},
    "upsample_bicubic2d": {"self": [1, 2, 8, 8]},
    "_upsample_bilinear2d_aa": {"self": [1, 2, 8, 8]},
    "_upsample_bicubic2d_aa": {"self": [1, 2, 8, 8]},
    "_upsample_nearest_exact2d": {"self": [1, 2, 8, 8]},
    # upsample 系列需要 3D (N,C,L) 输入
    "upsample_linear1d": {"self": [1, 2, 8]},
    "upsample_nearest1d": {"self": [1, 2, 8]},
    "_upsample_nearest_exact1d": {"self": [1, 2, 8]},
    # upsample 系列需要 5D (N,C,D,H,W) 输入
    "upsample_nearest3d": {"self": [1, 2, 4, 4, 4]},
    "upsample_trilinear3d": {"self": [1, 2, 4, 4, 4]},
    "_upsample_nearest_exact3d": {"self": [1, 2, 4, 4, 4]},
    # padding 系列需要 4D 输入（padding 值需小于对应维度大小）
    "reflection_pad2d": {"self": [1, 2, 8, 8]},
    "replication_pad2d": {"self": [1, 2, 8, 8]},
    # padding 系列需要 5D 输入
    "reflection_pad3d": {"self": [1, 2, 8, 8, 8]},
    "replication_pad3d": {"self": [1, 2, 8, 8, 8]},
    # pool 系列需要 4D 输入
    "max_pool2d": {"self": [1, 2, 8, 8]},
    "max_pool2d_with_indices": {"self": [1, 2, 8, 8]},
    # pool 系列需要 5D 输入
    "max_pool3d_with_indices": {"self": [1, 2, 4, 4, 4]},
    # channel_shuffle / native_channel_shuffle 需要 4D 输入
    "channel_shuffle": {"self": [1, 4, 4, 4]},
    "native_channel_shuffle": {"self": [1, 4, 4, 4]},
}


# CPU 测试中跳过的算子（无法在 CPU 上做自动化参数推导验证）
# 主要是反向传播算子（需要 forward 输出作为输入）、内部 backward kernel、
# 无 CPU 实现的算子、以及需要 sparse/特殊 storage 的算子
def _should_skip_cpu(op_name):
    """判断算子是否应跳过 CPU eager 验证。"""
    base = op_name.split("::")[-1].split(".")[0]
    overload = op_name.split(".")[-1] if "." in op_name.split("::")[-1] else ""

    # Named tensor overload：需要命名维度，签名含 Dimname/DimnameList，跳过
    # 大小写不敏感匹配，兼容 "dimname"/"Dimname"/"dim_DimnameList" 等变体
    if "dimname" in overload.lower() or overload.startswith("names_"):
        return True

    # 特定完整算子名：该 base 已解封，但此 overload 仍有问题
    _skip_specific = {
        # norm 系列需要 inf 常量（p='inf'），无法通过默认值生成
        "aten::norm.Scalar",
        "aten::norm.ScalarOpt_dim",
        "aten::norm.ScalarOpt_dim_dtype",
        # randint_like.Tensor 变体需要 CPU scalar tensor 作为 high
        "aten::randint_like.Tensor",
        "aten::randint_like.Tensor_generator",
        "aten::randint_like.low_dtype",
        "aten::randint_like.low_generator_dtype",
        # clamp.Tensor min/max 均为 Tensor? 时默认 None（无法自动推导），暂 skip
        "aten::clamp.Tensor",
        # normal 系列：std 可能为负（randint/randn 无范围保证）
        "aten::normal.Tensor_Tensor",
        "aten::normal.float_Tensor",
        # elu aten schema 有 scale/input_scale，但 Python API 位置参数数量不同
        "aten::elu",
        # view_as_real 需要 complex dtype 输入
        "aten::view_as_real",
        # repeat repeats=[0] 产生空 tensor，触发 NaN 全为 True 检查
        "aten::repeat",
        # special_zeta.other_scalar 随机 float 输入大概率 NaN（需要 s>1, z>0）
        "aten::special_zeta.other_scalar",
        # repeat_interleave：两个同名 entry（SymInt?/int? output_size）导致测试方法名冲突
        "aten::repeat_interleave.self_int",
        "aten::repeat_interleave.self_Tensor",
        # block_diag TensorList 需要 *args 展开，当前生成器传的是 list
        "aten::block_diag",
        # softmax.int 的 YAML kwargs 有 dtype=float64（字符串），传参格式不对
        "aten::softmax.int",
        # _upsample_bilinear2d_aa: YAML kwargs 含 scale_factors（不在签名中）
        "aten::_upsample_bilinear2d_aa",
        # _upsample_nearest_exact1d/2d: YAML func 中 SymInt[3] output_size 与实际 op 不符
        "aten::_upsample_nearest_exact1d",
        "aten::_upsample_nearest_exact2d",
    }
    if op_name in _skip_specific:
        return True

    # 反向算子：输入依赖 forward 输出，无法自动推导
    if "backward" in base or "_bwd" in base:
        return True
    # 内部 forward kernel（_backward、_kernel 等后缀）
    _internal_suffixes = (
        "_backward_data", "_per_sample_weights_backward",
        "_batchnorm_backward", "_batch_norm_backward",
    )
    if any(base.endswith(s) for s in _internal_suffixes):
        return True
    # 特定算子：需要 sparse tensor / non-standard storage
    _hard_skip = {
        "_coalesce", "coalesce", "_sparse_csr_tensor", "_sparse_coo_tensor",
        "sparse_coo_tensor", "sparse_csr_tensor", "sparse_bsr_tensor",
        "sparse_bsc_tensor", "sparse_compressed_tensor",
        "_indices", "_values", "_nnz", "sparse_mask",
        # 需要 graph capture 专用 warm-up 的算子（复数输入暂不支持）
        "_fft_c2c", "_fft_c2r",
        # schema 复杂、CPU 实现受限
        "_conv_depthwise2d", "_cdist_forward", "_cdist_backward",
        # 需要量化 storage
        "_fake_quantize_per_tensor_affine_cachemask_tensor_qparams",
        "_fake_quantize_learnable_per_channel_affine",
        "_fake_quantize_per_channel_affine_cachemask",
        # 需要特殊格式输入的 LSTM/GRU cell
        "_thnn_fused_lstm_cell", "_thnn_fused_gru_cell",
        "_lstm_mps", "_thnn_fused_lstm_cell_backward_impl",
        # rms_norm: PyTorch 版本兼容性不确定（部分版本无此 op）
        "rms_norm",
        # _batch_norm_no_update: running_mean/var 为 None 时 C++ 段错误
        "_batch_norm_no_update",
        # _native_batch_norm_legit: C++ 函数不接受 keyword args，training bool 无法自动注入
        "_native_batch_norm_legit",
        # 需要特殊 schema 的内部算子
        "_embedding_bag", "_embedding_bag_forward_only",
        "_ctc_loss", "_convolution",
        # 需要 4D/5D 输入的卷积（CPU 内部实现，接口与 Python API 不同）
        "_slow_conv2d_forward", "_nnpack_spatial_convolution",
        "slow_conv3d_forward", "slow_conv_dilated2d", "slow_conv_transpose2d",
        "conv_tbc", "convolution", "convolution_overrideable",
        "_convolution_mode", "mkldnn_convolution",
        # col2im/affine_grid 参数约束复杂
        "col2im", "affine_grid_generator",
        # max_pool2d: YAML kwargs 含 return_indices=True（对本 op 无效），暂时 skip
        "max_pool2d",
        # index 值域约束（复杂 indices / inplace 变体）
        "index", "index_fill_", "index_put",
        "scatter", "scatter_",
        # 需要量化输入/输出
        "quantize_per_channel", "quantize_per_tensor",
        "fake_quantize_per_channel_affine_cachemask",
        # 损失函数：input 需要在 [0,1] 范围（sigmoid 输出）
        "binary_cross_entropy",
        # kl_div: target 含负值时 log(target) = NaN
        "kl_div",
        # 复杂 target 要求
        "multilabel_margin_loss", "multilabel_margin_loss_forward",
        # nll_loss 系列内部 forward 函数（返回 tuple (output, total_weight)，需要特殊处理）
        "nll_loss_forward", "nll_loss2d_forward",
        # 需要方阵正定输入的线性代数（cholesky）
        "linalg_cholesky",
        # RNN 复杂接口
        "lstm", "gru",
        # 其他特殊 schema
        "_masked_scale", "_masked_softmax", "_native_multi_head_attention",
        "_pack_padded_sequence", "_pad_packed_sequence",
        "_transform_bias_rescale_qkv", "_unsafe_index",
        "batch_norm_elemt", "batch_norm_gather_stats_with_counts", "batch_norm_stats",
        "clamp_",
        # 稀疏 tensor 相关
        "_sparse_addmm", "_sparse_compressed_tensor_unsafe", "_sparse_coo_tensor_unsafe",
        "_sparse_sum", "ccol_indices", "col_indices", "crow_indices",
        "row_indices", "indices", "values",
        # index/unsafe 内部算子
        "_unsafe_index_put", "_unsafe_masked_index", "_unsafe_masked_index_put_accumulate",
        # 无法用默认 shape 覆盖的算子
        "_grid_sampler_2d_cpu_fallback", "pad",
        "unsafe_split_with_sizes",
        "log_softmax",  # out 变体 dtype 参数类型冲突
        # 内部/特殊用途算子
        "_is_all_true", "_is_any_true",
        "_nested_tensor_from_tensor_list", "_pad_enum", "_pin_memory",
        "_reshape_copy", "_scaled_dot_product_fused_attention_overrideable",
    }
    if base in _hard_skip:
        return True
    return False


def generate_cpu_test_file(ops, output_path):
    """生成 CPU Eager 验证测试文件（aten 算子：official + aten_composite）。"""
    cpu_ops = [op for op in ops
               if op.get("status") == "enabled"
               and op.get("source") in ("official", "aten_composite")]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(_CPU_HEADER)

        count = 0
        skipped_cpu = 0
        for op in cpu_ops:
            if _should_skip_cpu(op["name"]):
                skipped_cpu += 1
                continue
            try:
                code = gen_cpu_eager_test(op)
                if code:
                    f.write(code)
                    f.write("\n\n")
                    count += 1
            except Exception as e:
                f.write(f"    # SKIP: {op['name']}: {e}\n\n")

        f.write('\nif __name__ == "__main__":\n    run_tests()\n')

    print(f"[gen_tests] Generated CPU eager {output_path} with {count} test methods "
          f"(skipped {skipped_cpu} backward/complex ops)")


# ============================================================
# CLI
# ============================================================
def _load_ops_with_patch(yaml_path):
    """
    加载主 yaml，并用 patch 文件覆盖修改的条目。

    patch 文件路径：与 yaml_path 同目录下的 aclgraph_ops_patch.yaml。
    patch 中的每个 entry 以 name 字段为 key，完全替换主 yaml 中的同名条目。
    parse_ops.py 重新生成主 yaml 后，patch 中的修正仍有效。
    """
    data = load_yaml(yaml_path)
    ops = data if isinstance(data, list) else data.get("ops", [])

    patch_path = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), "aclgraph_ops_patch.yaml")
    if not os.path.exists(patch_path):
        return ops

    patch_data = load_yaml(patch_path)
    patch_ops = patch_data.get("ops", []) if isinstance(patch_data, dict) else patch_data
    patch_index = {op["name"]: op for op in patch_ops if "name" in op}

    if patch_index:
        print(f"[gen_tests] Applying patch from {patch_path} ({len(patch_index)} entries)")
        merged = []
        for op in ops:
            name = op.get("name", "")
            if name in patch_index:
                # 合并：base 字段为底，patch 字段覆盖
                m = {**op, **patch_index[name]}
                merged.append(m)
            else:
                merged.append(op)
        ops = merged

    return ops


def main():
    parser = argparse.ArgumentParser(description="Generate aclgraph test files from YAML")
    parser.add_argument("--input", "-i",
                        default=os.path.join(_SCRIPT_DIR, "aclgraph_ops.yaml"),
                        help="Input YAML path")
    parser.add_argument("--output", "-o",
                        default=os.path.join(_SCRIPT_DIR, "test_aclgraph_ops_auto.py"),
                        help="Output NPU test file (含 TestAclgraphNativeOps + TestAclgraphCustomOps 两个类)")
    parser.add_argument("--cuda-mirror",
                        default=os.path.join(_SCRIPT_DIR, "test_cudagraph_ops_mirror.py"),
                        help="Output CUDA mirror test file path")
    parser.add_argument("--cpu-eager",
                        default=os.path.join(_SCRIPT_DIR, "test_cpu_eager_verify.py"),
                        help="Output CPU eager test file path")
    parser.add_argument("--no-cuda-mirror", action="store_true",
                        help="Skip CUDA mirror generation")
    parser.add_argument("--no-cpu-eager", action="store_true",
                        help="Skip CPU eager generation")
    args = parser.parse_args()

    ops = _load_ops_with_patch(args.input)
    print(f"[gen_tests] Loaded {len(ops)} ops from {args.input}")

    generate_npu_test_file(ops, args.output)

    if not args.no_cuda_mirror:
        generate_cuda_mirror_file(ops, args.cuda_mirror)

    if not args.no_cpu_eager:
        generate_cpu_test_file(ops, args.cpu_eager)


if __name__ == "__main__":
    main()
