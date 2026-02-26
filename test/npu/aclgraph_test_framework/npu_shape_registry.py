"""
NPU 自定义算子 Shape 注册表。

仅为 PyTorch op_db 中不存在 OpInfo 的 NPU 自定义算子维护输入 shape 和 kwargs。
数据从 torch_npu/test/custom_ops/test_*.py 现有测试文件中提取。

格式说明:
    每个条目包含:
    - input_gen: dict，key 为参数名，value 为 {"shape": [...], "dtype": "float16/float32"}
    - kwargs: dict，关键字参数及其默认值
    - requires_grad_params: list，需要 requires_grad=True 的参数名列表
"""

# NPU 自定义算子 Shape 注册表
# 来源: torch_npu/test/custom_ops/test_*.py 中已验证的 shape
NPU_SHAPE_REGISTRY = {
    # ===== 激活函数 =====
    "fast_gelu": {
        "input_gen": {"self": {"shape": [3, 16, 32]}},
        "kwargs": {},
        "requires_grad_params": ["self"],
    },
    "npu_fast_gelu": {
        "input_gen": {"self": {"shape": [3, 16, 32]}},
        "kwargs": {},
        "requires_grad_params": ["self"],
    },
    "npu_gelu": {
        "input_gen": {"self": {"shape": [4, 64]}},
        "kwargs": {"approximate": "none"},
        "requires_grad_params": ["self"],
    },
    "npu_mish": {
        "input_gen": {"self": {"shape": [5, 5]}},
        "kwargs": {},
        "requires_grad_params": ["self"],
    },
    "npu_geglu": {
        "input_gen": {"self": {"shape": [2, 10, 1024]}},
        "kwargs": {"dim": -1, "approximate": 1},
        "requires_grad_params": ["self"],
    },

    # ===== 矩阵运算 =====
    "npu_bmmV2": {
        "input_gen": {
            "self": {"shape": [10, 3, 4]},
            "mat2": {"shape": [10, 4, 5]},
        },
        "kwargs": {"output_sizes": []},
        "requires_grad_params": ["self", "mat2"],
    },

    # ===== 卷积 =====
    "npu_conv2d": {
        "input_gen": {
            "input": {"shape": [4, 8, 32, 32]},
            "weight": {"shape": [16, 8, 3, 3]},
            "bias": {"shape": [16]},
        },
        "kwargs": {"stride": [1, 1], "padding": [1, 1], "dilation": [1, 1], "groups": 1},
        "requires_grad_params": ["input", "weight"],
    },
    "npu_conv3d": {
        "input_gen": {
            "input": {"shape": [1, 64, 4, 14, 14]},
            "weight": {"shape": [1, 64, 3, 3, 3]},
        },
        "kwargs": {"stride": [1, 1, 1], "padding": [1, 1, 1], "dilation": [1, 1, 1], "groups": 1},
        "requires_grad_params": ["input", "weight"],
    },
    "npu_convolution": {
        "input_gen": {
            "input": {"shape": [4, 8, 32, 32]},
            "weight": {"shape": [16, 8, 3, 3]},
            "bias": {"shape": [16]},
        },
        "kwargs": {"stride": [1, 1], "padding": [1, 1], "dilation": [1, 1], "groups": 1},
        "requires_grad_params": ["input", "weight"],
    },
    "npu_convolution_transpose": {
        "input_gen": {
            "input": {"shape": [1, 3, 3, 3]},
            "weight": {"shape": [3, 2, 3, 3]},
            "bias": {"shape": [2]},
        },
        "kwargs": {
            "padding": [0, 0], "output_padding": [0, 0],
            "stride": [1, 1], "dilation": [1, 1], "groups": 1,
        },
        "requires_grad_params": ["input", "weight"],
    },
    "npu_conv_transpose2d": {
        "input_gen": {
            "input": {"shape": [1, 3, 3, 3]},
            "weight": {"shape": [3, 2, 3, 3]},
            "bias": {"shape": [2]},
        },
        "kwargs": {
            "padding": [0, 0], "output_padding": [0, 0],
            "stride": [1, 1], "dilation": [1, 1], "groups": 1,
        },
        "requires_grad_params": ["input", "weight"],
    },

    # ===== 归一化 =====
    "npu_layer_norm_eval": {
        "input_gen": {"self": {"shape": [6, 4]}},
        "kwargs": {"normalized_shape": [4], "weight": {"shape": [4]}, "bias": {"shape": [4]}, "eps": 1e-5},
        "requires_grad_params": [],
    },
    "npu_add_layer_norm": {
        "input_gen": {
            "x1": {"shape": [4, 64]},
            "x2": {"shape": [4, 64]},
            "gamma": {"shape": [64]},
            "beta": {"shape": [64]},
        },
        "kwargs": {"epsilon": 1e-5, "additional_output": False},
        "requires_grad_params": ["x1", "x2", "gamma", "beta"],
    },

    # ===== 变形/转置 =====
    "npu_confusion_transpose": {
        "input_gen": {"self": {"shape": [1, 576, 2560]}},
        "kwargs": {"perm": [0, 2, 1, 3], "shape": [1, 576, 32, 80], "transpose_first": False},
        "requires_grad_params": ["self"],
    },
    "npu_transpose": {
        "input_gen": {"self": {"shape": [5, 3, 6, 4]}},
        "kwargs": {"perm": [1, 0, 2, 3]},
        "requires_grad_params": ["self"],
    },
    "npu_reshape": {
        "input_gen": {"self": {"shape": [8, 8]}},
        "kwargs": {"shape": [4, 16]},
        "requires_grad_params": [],
    },
    "npu_stride_copy": {
        "input_gen": {"self": {"shape": [3, 3]}},
        "kwargs": {"shape": [2, 2], "strides": [1, 2], "storage_offset": 0},
        "requires_grad_params": [],
    },

    # ===== Softmax / Loss =====
    "npu_softmax_cross_entropy_with_logits": {
        "input_gen": {
            "self": {"shape": [64, 10]},
            "labels": {"shape": [64, 10]},
        },
        "kwargs": {},
        "requires_grad_params": ["self"],
    },
    "npu_scaled_masked_softmax": {
        "input_gen": {
            "x": {"shape": [16, 6, 128, 128]},
            "mask": {"shape": [16, 6, 128, 128], "dtype": "bool"},
        },
        "kwargs": {"scale": 0.334, "fixed_triu_mask": False},
        "requires_grad_params": ["x"],
    },

    # ===== RNN =====
    "npu_lstm": {
        "input_gen": {
            "input": {"shape": [5, 3, 10], "dtype": "float16"},
            "h0": {"shape": [1, 3, 5], "dtype": "float16"},
            "c0": {"shape": [1, 3, 5], "dtype": "float16"},
            "weight_ih": {"shape": [10, 20], "dtype": "float16"},
            "weight_hh": {"shape": [5, 20], "dtype": "float16"},
            "bias_ih": {"shape": [20], "dtype": "float16"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # ===== Attention =====
    "npu_prompt_flash_attention": {
        "input_gen": {
            "query": {"shape": [1, 32, 2048, 128], "dtype": "float16"},
            "key": {"shape": [1, 32, 2048, 128], "dtype": "float16"},
            "value": {"shape": [1, 32, 2048, 128], "dtype": "float16"},
        },
        "kwargs": {
            "num_heads": 32, "input_layout": "BNSD",
            "scale_value": 0.0884,  # 1/sqrt(128)
            "pre_tokens": 65535, "next_tokens": 65535,
        },
        "requires_grad_params": [],
    },
    "npu_incre_flash_attention": {
        "input_gen": {
            "query": {"shape": [1, 32, 1, 128], "dtype": "float16"},
            "key": {"shape": [1, 32, 2048, 128], "dtype": "float16"},
            "value": {"shape": [1, 32, 2048, 128], "dtype": "float16"},
        },
        "kwargs": {
            "num_heads": 32, "input_layout": "BNSD",
            "scale_value": 0.0884,
        },
        "requires_grad_params": [],
    },
    "npu_multi_head_attention": {
        "input_gen": {
            "query": {"shape": [512, 1024], "dtype": "float16"},
            "key": {"shape": [512, 1024], "dtype": "float16"},
            "value": {"shape": [512, 1024], "dtype": "float16"},
            "query_weight": {"shape": [1024, 1024], "dtype": "float16"},
            "key_weight": {"shape": [1024, 1024], "dtype": "float16"},
            "value_weight": {"shape": [1024, 1024], "dtype": "float16"},
            "attn_mask": {"shape": [8, 16, 64, 64], "dtype": "float16"},
            "out_proj_weight": {"shape": [1024, 1024], "dtype": "float16"},
        },
        "kwargs": {
            "attn_head_num": 16, "attn_dim_per_head": 64,
            "src_len": 64, "tgt_len": 64,
        },
        "requires_grad_params": [],
    },

    # ===== Rotary Embedding =====
    "npu_rotary_mul": {
        "input_gen": {
            "x": {"shape": [2, 2048, 5, 128]},
            "r1": {"shape": [1, 2048, 1, 128]},
            "r2": {"shape": [1, 2048, 1, 128]},
        },
        "kwargs": {},
        "requires_grad_params": ["x"],
    },

    # ===== 格式转换 =====
    "npu_format_cast": {
        "input_gen": {"self": {"shape": [2, 2, 4, 4]}},
        "kwargs": {"acl_format": 3},
        "requires_grad_params": [],
    },
    "npu_dtype_cast": {
        "input_gen": {"self": {"shape": [64, 10]}},
        "kwargs": {},  # dst_dtype 需要特殊处理
        "requires_grad_params": [],
    },

    # ===== 归约/比较 =====
    "npu_max": {
        "input_gen": {"self": {"shape": [2, 2, 2, 2]}},
        "kwargs": {"dim": 2, "keepdim": False},
        "requires_grad_params": [],
    },
    "npu_min": {
        "input_gen": {"self": {"shape": [2, 3, 4, 5]}},
        "kwargs": {"dim": 2, "keepdim": False},
        "requires_grad_params": [],
    },

    # ===== 检测/目标检测相关 =====
    "npu_bounding_box_encode": {
        "input_gen": {
            "anchor_box": {"shape": [2, 4]},
            "ground_truth_box": {"shape": [2, 4]},
        },
        "kwargs": {
            "means0": 0, "means1": 0, "means2": 0, "means3": 0,
            "stds0": 0.1, "stds1": 0.1, "stds2": 0.2, "stds3": 0.2,
        },
        "requires_grad_params": [],
    },
    "npu_bounding_box_decode": {
        "input_gen": {
            "rois": {"shape": [2, 4]},
            "deltas": {"shape": [2, 4]},
        },
        "kwargs": {
            "means0": 0, "means1": 0, "means2": 0, "means3": 0,
            "stds0": 0.1, "stds1": 0.1, "stds2": 0.2, "stds3": 0.2,
            "max_shape": [10, 10], "wh_ratio_clip": 0.1,
        },
        "requires_grad_params": [],
    },
    "npu_iou": {
        "input_gen": {
            "bboxes": {"shape": [3, 4]},
            "gtboxes": {"shape": [3, 4]},
        },
        "kwargs": {"mode": 0},
        "requires_grad_params": [],
    },
    "npu_diou": {
        "input_gen": {
            "self": {"shape": [4, 32]},
            "gtboxes": {"shape": [4, 32]},
        },
        "kwargs": {"trans": False, "is_cross": True, "mode": 0},
        "requires_grad_params": [],
    },
    "npu_ptiou": {
        "input_gen": {
            "bboxes": {"shape": [3, 4]},
            "gtboxes": {"shape": [3, 4]},
        },
        "kwargs": {"mode": 0},
        "requires_grad_params": [],
    },

    # ===== Dropout =====
    "npu_dropout_with_add_softmax": {
        "input_gen": {
            "self": {"shape": [4, 12, 64, 64]},
            "x1": {"shape": [4, 12, 64, 64]},
        },
        "kwargs": {"alpha": 0.1, "prob": 0.0, "axis": -1},
        "requires_grad_params": [],
    },

    # ===== Scatter =====
    "scatter_update": {
        "input_gen": {
            "self": {"shape": [4, 8, 16, 64]},
            "indices": {"shape": [4], "dtype": "int32"},
            "updates": {"shape": [4, 8, 4, 64]},
        },
        "kwargs": {"axis": -2},
        "requires_grad_params": [],
    },

    # ===== Slice =====
    "npu_slice": {
        "input_gen": {"self": {"shape": [2, 5]}},
        "kwargs": {"offsets": [0, 0], "size": [2, 2]},
        "requires_grad_params": [],
    },

    # ===== Gather =====
    "npu_gather_sparse_index": {
        "input_gen": {
            "input": {"shape": [4, 64]},
            "index": {"shape": [4, 16], "dtype": "int64"},
        },
        "kwargs": {},
        "requires_grad_params": ["input"],
    },

    # ===== 量化 =====
    "npu_anti_quant": {
        "input_gen": {
            "x": {"shape": [10, 100], "dtype": "int8"},
            "scale": {"shape": [100]},
            "offset": {"shape": [100]},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },
}


def get_npu_shape(op_name):
    """
    获取 NPU 自定义算子的 shape 配置。

    Args:
        op_name: 算子名，如 "npu_gelu" 或 "npu::npu_gelu"

    Returns:
        shape 配置字典，未找到返回 None
    """
    # 去掉命名空间前缀
    if "::" in op_name:
        op_name = op_name.split("::")[-1]
    return NPU_SHAPE_REGISTRY.get(op_name)


def list_registered_npu_ops():
    """列出所有已注册的 NPU 自定义算子名。"""
    return sorted(NPU_SHAPE_REGISTRY.keys())
