"""
OpInfo 桥接层（构建阶段专用）。

在开发环境中（有 PyTorch 源码和完整 torch 包），通过 OpInfo 的
sample_inputs_func 提取每个算子的合法输入 shape、args 和 kwargs，
供 parse_ops.py 写入 YAML。

上库后不会被运行时代码使用。
"""

import torch


def _build_opinfo_map():
    """从 PyTorch op_db 构建 name -> OpInfo 索引。"""
    from torch.testing._internal.common_methods_invocations import op_db

    opinfo_map = {}
    for op in op_db:
        opinfo_map[op.name] = op
        if hasattr(op, 'aten_name') and op.aten_name and op.aten_name != op.name:
            if op.aten_name not in opinfo_map:
                opinfo_map[op.aten_name] = op
    return opinfo_map


_opinfo_map = None


def _get_opinfo_map():
    global _opinfo_map
    if _opinfo_map is None:
        _opinfo_map = _build_opinfo_map()
    return _opinfo_map


def get_opinfo(op_name):
    """查找算子对应的 OpInfo。"""
    m = _get_opinfo_map()
    if op_name in m:
        return m[op_name]
    base_name = op_name.split(".")[0]
    if base_name in m:
        return m[base_name]
    return None


def extract_sample_shape(op_name, dtype=None):
    """
    从 OpInfo 提取算子的第一个样例输入的 shape 信息。

    Args:
        op_name: 算子名 (如 "mm", "add.Tensor", "add")
        dtype: 指定 dtype，默认 torch.float32 (用于提取 shape)

    Returns:
        dict or None: 提取的 shape 信息
        {
            "input_gen": {"self": {"shape": [16, 32]}, "mat2": {"shape": [32, 64]}},
            "kwargs": {"alpha": 1.0},
            "op_func": "torch.mm",  # 调用路径
        }
    """
    opinfo = get_opinfo(op_name)
    if opinfo is None:
        return None

    if dtype is None:
        dtype = torch.float32

    try:
        samples = list(opinfo.sample_inputs("cpu", dtype, requires_grad=False))
        if not samples:
            return None
    except Exception:
        return None

    # 跳过含零大小维度或标量(0-dim)的样本
    def _has_zero_dim(t):
        return isinstance(t, torch.Tensor) and (t.ndim == 0 or 0 in t.shape)

    sample = None
    for s in samples:
        if _has_zero_dim(s.input):
            continue
        if any(_has_zero_dim(a) for a in s.args if isinstance(a, torch.Tensor)):
            continue
        sample = s
        break
    if sample is None:
        return None
    result = {"input_gen": {}, "kwargs": {}, "op_func": ""}

    # 提取 op 调用路径
    op = opinfo.op
    if hasattr(op, '__module__') and hasattr(op, '__name__'):
        result["op_func"] = f"{op.__module__}.{op.__name__}"
    elif hasattr(op, '__name__'):
        result["op_func"] = op.__name__

    def _dtype_str(t):
        return str(t.dtype).replace("torch.", "")

    # 提取 input (第一个参数) 的 shape + dtype
    if isinstance(sample.input, torch.Tensor):
        result["input_gen"]["input"] = {
            "shape": list(sample.input.shape),
            "dtype": _dtype_str(sample.input),
        }
    elif isinstance(sample.input, (list, tuple)):
        # TensorList
        shapes = [list(t.shape) for t in sample.input if isinstance(t, torch.Tensor)]
        if shapes:
            result["input_gen"]["input"] = {"tensor_list": shapes}

    # 提取 args 中的 Tensor shape + dtype
    # 注意：用 tensor-only 计数（跳过非 Tensor args），保证与签名中 Tensor 参数顺序对齐
    tensor_arg_idx = 0
    for arg in sample.args:
        if isinstance(arg, torch.Tensor):
            result["input_gen"][f"arg{tensor_arg_idx}"] = {
                "shape": list(arg.shape),
                "dtype": _dtype_str(arg),
            }
            tensor_arg_idx += 1

    def _safe_scalar(v):
        """将值转为 YAML safe_load 可读的基本类型；遇到 Tensor 返回 (None, True)。"""
        if isinstance(v, torch.Tensor):
            return None, True
        elif isinstance(v, torch.dtype):
            return str(v).replace("torch.", ""), False
        elif isinstance(v, (int, float, bool, str)):
            return v, False
        elif isinstance(v, (list, tuple)):
            elems = []
            for e in v:
                ev, bad = _safe_scalar(e)
                if bad:
                    return None, True
                elems.append(ev)
            return elems, False
        elif v is None:
            return None, False
        return None, True  # 未知类型，跳过

    # 提取 kwargs（tuple/list 统一转换，确保 yaml.safe_load 可读）
    for k, v in sample.kwargs.items():
        if isinstance(v, torch.Tensor):
            result["input_gen"][k] = {"shape": list(v.shape), "dtype": _dtype_str(v)}
        else:
            sv, bad = _safe_scalar(v)
            if not bad:
                result["kwargs"][k] = sv

    # 收集 args 中的非 Tensor 参数为 positional_args
    positional_non_tensor = []
    for arg in sample.args:
        if isinstance(arg, torch.Tensor):
            continue
        val, has_tensor = _safe_scalar(arg)
        if not has_tensor:
            positional_non_tensor.append(val)
    if positional_non_tensor:
        result["non_tensor_args"] = positional_non_tensor

    return result


def get_opinfo_names_and_autograd():
    """
    获取所有 OpInfo 名称集合和 supports_autograd 映射。

    Returns:
        tuple: (name_set, autograd_map)
    """
    m = _get_opinfo_map()
    names = set(m.keys())
    autograd_map = {}
    for name, op in m.items():
        autograd_map[name] = getattr(op, "supports_autograd", True)
    return names, autograd_map


