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

    # ===== 激活函数（扩充）=====
    "npu_silu": {
        "input_gen": {"self": {"shape": [5, 5]}},
        "kwargs": {},
        "requires_grad_params": ["self"],
    },

    # ===== RNN（扩充）=====
    "npu_lstm_cell": {
        # input_size=8, hidden_size=7, batch=3
        "input_gen": {
            "input": {"shape": [3, 8],  "dtype": "float16"},
            "w_ih":  {"shape": [8, 28], "dtype": "float16"},
            "w_hh":  {"shape": [7, 28], "dtype": "float16"},
            "h":     {"shape": [3, 7],  "dtype": "float16"},
            "c":     {"shape": [3, 7],  "dtype": "float16"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },
    "npu_gru": {
        # seq_len=6, batch=3, input_size=10, hidden_size=6
        "input_gen": {
            "input":         {"shape": [6, 3, 10], "dtype": "float16"},
            "hx":            {"shape": [1, 3, 6],  "dtype": "float16"},
            "weight_input":  {"shape": [10, 18],   "dtype": "float16"},
            "weight_hidden": {"shape": [6, 18],    "dtype": "float16"},
            "bias_input":    {"shape": [18],       "dtype": "float16"},
            "bias_hidden":   {"shape": [18],       "dtype": "float16"},
            "seq_length":    {"shape": [1],        "dtype": "int32"},
        },
        "kwargs": {
            "has_biases": True, "num_layers": 1, "dropout": 0.0,
            "train": False, "bidirectional": False, "batch_first": False,
        },
        "requires_grad_params": [],
    },

    # ===== 归一化（扩充）=====
    "npu_rms_norm": {
        "input_gen": {
            "self":  {"shape": [4, 64]},
            "gamma": {"shape": [64]},
        },
        "kwargs": {"epsilon": 1e-6},
        "requires_grad_params": ["self"],
    },
    "npu_add_rms_norm": {
        "input_gen": {
            "x1":    {"shape": [4, 64]},
            "x2":    {"shape": [4, 64]},
            "gamma": {"shape": [64]},
        },
        "kwargs": {"epsilon": 1e-6},
        "requires_grad_params": ["x1", "x2"],
    },

    # ===== BatchNorm 统计类 =====
    "batch_norm_reduce": {
        "input_gen": {
            "input": {"shape": [4, 16, 32, 32]},
        },
        "kwargs": {"eps": 1e-5},
        "requires_grad_params": [],
    },
    "batch_norm_gather_stats_update": {
        # running_mean/running_var 传 None，通过 kwargs 处理
        "input_gen": {
            "input":  {"shape": [4, 16, 32, 32]},
            "mean":   {"shape": [16]},
            "invstd": {"shape": [16]},
            "counts": {"shape": [4], "dtype": "float32"},
        },
        "kwargs": {
            "running_mean": None, "running_var": None,
            "momentum": 0.1, "eps": 1e-5,
        },
        "requires_grad_params": [],
    },

    # ===== 目标检测（扩充）=====
    "npu_anchor_response_flags": {
        "input_gen": {
            "self": {"shape": [100, 4], "dtype": "float32"},
        },
        "kwargs": {
            "featmap_size": [60, 60],
            "stride": [2, 2],
            "num_base_anchors": 9,
        },
        "requires_grad_params": [],
    },
    "npu_ciou": {
        # shape [4, N]，每列为一个 box 的 (cx, cy, w, h)
        "input_gen": {
            "self":    {"shape": [4, 32], "dtype": "float32"},
            "gtboxes": {"shape": [4, 32], "dtype": "float32"},
        },
        "kwargs": {"trans": True, "is_cross": False, "mode": 0, "atan_sub_flag": False},
        "requires_grad_params": [],
    },
    "npu_giou": {
        "input_gen": {
            "self":    {"shape": [4, 32], "dtype": "float32"},
            "gtboxes": {"shape": [4, 32], "dtype": "float32"},
        },
        "kwargs": {"trans": True, "is_cross": False, "mode": 0},
        "requires_grad_params": [],
    },
    "npu_grid_assign_positive": {
        "input_gen": {
            "self":                 {"shape": [4],    "dtype": "float32"},
            "overlaps":             {"shape": [2, 4], "dtype": "float32"},
            "box_responsible_flags":{"shape": [4],    "dtype": "uint8"},
            "max_overlaps":         {"shape": [4],    "dtype": "float32"},
            "argmax_overlaps":      {"shape": [4],    "dtype": "int32"},
            "gt_max_overlaps":      {"shape": [2],    "dtype": "float32"},
            "gt_argmax_overlaps":   {"shape": [2],    "dtype": "int32"},
        },
        "kwargs": {
            "num_gts": 2, "pos_iou_thr": 0.5,
            "min_pos_iou": 0.0, "gt_max_assign_all": True,
        },
        "requires_grad_params": [],
    },
    "npu_nms_rotated": {
        # dets: [N, 5] (cx, cy, w, h, angle); scores: [N]
        "input_gen": {
            "self":   {"shape": [20, 5], "dtype": "float32"},
            "scores": {"shape": [20],    "dtype": "float32"},
        },
        "kwargs": {
            "iou_threshold": 0.2, "scores_threshold": 0.0,
            "max_output_size": -1, "mode": 1,
        },
        "requires_grad_params": [],
    },
    "npu_ps_roi_pooling": {
        # C = output_dim * group_size^2 = 1 * 31^2 = 961
        "input_gen": {
            "self": {"shape": [2, 961, 127, 127], "dtype": "float32"},
            "rois": {"shape": [2, 5],             "dtype": "float32"},
        },
        "kwargs": {"spatial_scale": 0.25, "group_size": 31, "output_dim": 1},
        "requires_grad_params": [],
    },
    "npu_roi_align": {
        # rois: [num_rois, 5] (batch_idx, x1, y1, x2, y2)
        "input_gen": {
            "self": {"shape": [1, 1, 6, 6], "dtype": "float32"},
            "rois": {"shape": [1, 5],        "dtype": "float32"},
        },
        "kwargs": {
            "spatial_scale": 0.25, "pooled_height": 3, "pooled_width": 3,
            "sample_num": 2, "roi_end_mode": 0,
        },
        "requires_grad_params": [],
    },

    # ===== Softmax（扩充）=====
    "npu_masked_softmax_with_rel_pos_bias": {
        "input_gen": {
            "x":                {"shape": [1, 2, 3, 4, 4], "dtype": "float32"},
            "relative_pos_bias":{"shape": [1, 1, 3, 4, 4], "dtype": "float32"},
        },
        "kwargs": {"atten_mask": None, "scale_value": 1.0, "inner_precision_mode": 0},
        "requires_grad_params": [],
    },

    # ===== 索引/切片（扩充）=====
    "npu_indexing": {
        "input_gen": {"self": {"shape": [4, 8]}},
        "kwargs": {
            "begin": [0, 0], "end": [2, 4], "strides": [1, 1],
        },
        "requires_grad_params": [],
    },
    "npu_pad": {
        "input_gen": {"input": {"shape": [2, 3]}},
        "kwargs": {"paddings": [1, 1, 1, 1]},
        "requires_grad_params": [],
    },
    "npu_broadcast": {
        "input_gen": {"self": {"shape": [4, 1]}},
        "kwargs": {"size": [4, 64]},
        "requires_grad_params": [],
    },
    "npu_sort_v2": {
        "input_gen": {"self": {"shape": [4, 16], "dtype": "float16"}},
        "kwargs": {"dim": 0, "descending": True},
        "requires_grad_params": [],
    },
    "npu_one_hot": {
        "input_gen": {"self": {"shape": [16], "dtype": "int64"}},
        "kwargs": {"num_classes": 10, "depth": 1, "on_value": 1, "off_value": 0},
        "requires_grad_params": [],
    },

    # ===== 算术（扩充）=====
    "npu_stride_add": {
        # 5D tensor: [N, C1, H, W, C0]
        "input_gen": {
            "self":  {"shape": [1, 2, 4, 4, 16]},
            "other": {"shape": [1, 2, 4, 4, 16]},
        },
        "kwargs": {"offset1": 0, "offset2": 0, "c1_len": 2},
        "requires_grad_params": [],
    },

    # ===== 量化（扩充）=====
    "npu_ifmr": {
        "input_gen": {
            "data":     {"shape": [2, 2, 4, 4], "dtype": "float32"},
            "data_min": {"shape": [1],           "dtype": "float32"},
            "data_max": {"shape": [1],           "dtype": "float32"},
            "cumsum":   {"shape": [128],         "dtype": "int32"},
        },
        "kwargs": {
            "min_percentile": 0.999999, "max_percentile": 0.999999,
            "search_start": 0.7, "search_end": 1.3,
            "search_step": 0.01, "with_offset": False,
        },
        "requires_grad_params": [],
    },
    "npu_quant_scatter": {
        "input_gen": {
            "self":         {"shape": [8, 16, 64]},
            "indices":      {"shape": [4], "dtype": "int32"},
            "updates":      {"shape": [8, 4, 64]},
            "quant_scales": {"shape": [64]},
        },
        "kwargs": {"axis": -2, "quant_axis": -1, "reduce": "update"},
        "requires_grad_params": [],
    },
    "npu_scatter_nd_update": {
        "input_gen": {
            "self":    {"shape": [8, 16, 64]},
            "indices": {"shape": [4, 2], "dtype": "int64"},
            "updates": {"shape": [4, 64]},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # ===== Backward：卷积类 =====
    "npu_conv2d_backward": {
        # 对应前向：input[4,8,32,32] weight[16,8,3,3] output[4,16,32,32]
        "input_gen": {
            "input":       {"shape": [4, 8, 32, 32]},
            "grad_output": {"shape": [4, 16, 32, 32]},
            "weight":      {"shape": [16, 8, 3, 3]},
        },
        "kwargs": {
            "stride": [1, 1], "padding": [1, 1], "dilation": [1, 1],
            "groups": 1, "output_mask": [True, True, True],
        },
        "requires_grad_params": [],
    },
    "npu_conv3d_backward": {
        # 对应前向：input[1,64,4,14,14] weight[1,64,3,3,3] output[1,1,4,14,14]
        "input_gen": {
            "input":       {"shape": [1, 64, 4, 14, 14]},
            "grad_output": {"shape": [1, 1, 4, 14, 14]},
            "weight":      {"shape": [1, 64, 3, 3, 3]},
        },
        "kwargs": {
            "stride": [1, 1, 1], "padding": [1, 1, 1], "dilation": [1, 1, 1],
            "groups": 1, "output_mask": [True, True, True],
        },
        "requires_grad_params": [],
    },
    "npu_convolution_backward": {
        "input_gen": {
            "input":       {"shape": [4, 8, 32, 32]},
            "grad_output": {"shape": [4, 16, 32, 32]},
            "weight":      {"shape": [16, 8, 3, 3]},
        },
        "kwargs": {
            "stride": [1, 1], "padding": [1, 1], "dilation": [1, 1],
            "groups": 1, "output_mask": [True, True, True],
        },
        "requires_grad_params": [],
    },
    "npu_convolution_transpose_backward": {
        # 对应前向：input[1,3,3,3] weight[3,2,3,3] → output[1,2,5,5]
        "input_gen": {
            "input":       {"shape": [1, 3, 3, 3]},
            "grad_output": {"shape": [1, 2, 5, 5]},
            "weight":      {"shape": [3, 2, 3, 3]},
        },
        "kwargs": {
            "padding": [0, 0], "output_padding": [0, 0],
            "stride": [1, 1], "dilation": [1, 1],
            "groups": 1, "output_mask": [True, True, True],
        },
        "requires_grad_params": [],
    },
    "npu_conv_transpose2d_backward": {
        "input_gen": {
            "input":       {"shape": [1, 3, 3, 3]},
            "grad_output": {"shape": [1, 2, 5, 5]},
            "weight":      {"shape": [3, 2, 3, 3]},
        },
        "kwargs": {
            "padding": [0, 0], "output_padding": [0, 0],
            "stride": [1, 1], "dilation": [1, 1],
            "groups": 1, "output_mask": [True, True, True],
        },
        "requires_grad_params": [],
    },

    # ===== Backward：矩阵乘 =====
    "npu_bmm_v2_mat1_backward": {
        # 前向：[10,3,4] x [10,4,5] → output[10,3,5]
        "input_gen": {
            "grad": {"shape": [10, 3, 5]},
            "mat1": {"shape": [10, 3, 4]},
            "mat2": {"shape": [10, 4, 5]},
        },
        "kwargs": {"size": [10, 3, 4]},
        "requires_grad_params": [],
    },
    "npu_bmm_v2_mat2_backward": {
        "input_gen": {
            "grad": {"shape": [10, 3, 5]},
            "mat1": {"shape": [10, 3, 4]},
            "mat2": {"shape": [10, 4, 5]},
        },
        "kwargs": {"size": [10, 4, 5]},
        "requires_grad_params": [],
    },

    # ===== Backward：归一化 =====
    "npu_add_layer_norm_backward": {
        # 前向：x1/x2[4,64] gamma[64] → mean/rstd[4]
        "input_gen": {
            "dy_opt": {"shape": [4, 64]},
            "x1":     {"shape": [4, 64]},
            "x2":     {"shape": [4, 64]},
            "rstd":   {"shape": [4]},
            "mean":   {"shape": [4]},
            "gamma":  {"shape": [64]},
        },
        "kwargs": {"dsum_opt": None},
        "requires_grad_params": [],
    },

    # ===== Backward：GLU =====
    "npu_geglu_grad": {
        # 前向：self[2,10,1024] dim=-1 → gelu/gate 各[2,10,512]
        "input_gen": {
            "grad_output": {"shape": [2, 10, 512]},
            "self":        {"shape": [2, 10, 1024]},
            "gelu":        {"shape": [2, 10, 512]},
        },
        "kwargs": {"dim": -1, "approximate": 1, "activate_left": False},
        "requires_grad_params": [],
    },

    # ===== Backward：repeat_interleave =====
    "repeat_interleave_backward_int": {
        # 前向：self[4,16] repeats=3 dim=0 → output[12,16]
        "input_gen": {
            "grad": {"shape": [12, 16]},
            "self": {"shape": [4, 16]},
        },
        "kwargs": {"repeats": 3, "dim": 0},
        "requires_grad_params": [],
    },

    # ===== 激活函数（来自 op-plugin 测试）=====
    "npu_gelu_backward": {
        "input_gen": {
            "grad_output": {"shape": [100, 400], "dtype": "float16"},
            "self":        {"shape": [100, 400], "dtype": "float16"},
        },
        "kwargs": {"approximate": "tanh"},
        "requires_grad_params": [],
    },
    "npu_gelu_mul": {
        "input_gen": {
            "input": {"shape": [100, 400], "dtype": "float16"},
        },
        "kwargs": {"approximate": "none"},
        "requires_grad_params": [],
    },
    "npu_gelu_quant": {
        "input_gen": {
            "self":         {"shape": [100, 400], "dtype": "float16"},
            "input_scale":  {"shape": [400],      "dtype": "float16"},
            "input_offset": {"shape": [400],      "dtype": "float16"},
        },
        "kwargs": {"approximate": "tanh", "quant_mode": "static"},
        "requires_grad_params": [],
    },
    "npu_swiglu": {
        "input_gen": {
            "self": {"shape": [128, 1024], "dtype": "float16"},
        },
        "kwargs": {"dim": -1},
        "requires_grad_params": ["self"],
    },
    "npu_swiglu_quant": {
        "input_gen": {
            "x":             {"shape": [128, 512], "dtype": "float16"},
            "smooth_scales": {"shape": [2, 256],   "dtype": "float32"},
            "offsets":       {"shape": [2, 256],   "dtype": "float32"},
            "group_index":   {"shape": [2],        "dtype": "int32"},
        },
        "kwargs": {"activate_left": False, "quant_mode": 1, "group_list_type": 0},
        "requires_grad_params": [],
    },

    # ===== 归一化（来自 op-plugin 测试）=====
    "npu_deep_norm": {
        "input_gen": {
            "x":     {"shape": [128, 2, 256], "dtype": "float32"},
            "gx":    {"shape": [128, 2, 256], "dtype": "float32"},
            "beta":  {"shape": [2, 256],      "dtype": "float32"},
            "gamma": {"shape": [2, 256],      "dtype": "float32"},
        },
        "kwargs": {"alpha": 0.3, "epsilon": 1e-6},
        "requires_grad_params": [],
    },
    "npu_gemma_rms_norm": {
        "input_gen": {
            "self":  {"shape": [256, 512], "dtype": "float32"},
            "gamma": {"shape": [512],      "dtype": "float32"},
        },
        "kwargs": {},
        "requires_grad_params": ["self", "gamma"],
    },
    "npu_group_norm_silu": {
        "input_gen": {
            "input": {"shape": [4, 32, 8, 8], "dtype": "float32"},
        },
        "kwargs": {"group": 32, "eps": 1e-5},
        "requires_grad_params": [],
    },
    "npu_add_rms_norm_v2_functional": {
        "input_gen": {
            "x1":    {"shape": [4, 64]},
            "x2":    {"shape": [4, 64]},
            "gamma": {"shape": [64]},
        },
        "kwargs": {"epsilon": 1e-6},
        "requires_grad_params": ["x1", "x2"],
    },

    # ===== Backward：归一化 =====
    "npu_rms_norm_backward": {
        # 前向：self[4,64] gamma[64] → rstd[4]
        "input_gen": {
            "dy":    {"shape": [4, 64]},
            "self":  {"shape": [4, 64]},
            "gamma": {"shape": [64]},
            "rstd":  {"shape": [4]},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },
    "npu_deep_norm_backward": {
        "input_gen": {
            "dy":    {"shape": [128, 2, 256]},
            "x":     {"shape": [128, 2, 256]},
            "gx":    {"shape": [128, 2, 256]},
            "gamma": {"shape": [2, 256]},
            "mean":  {"shape": [128, 2]},
            "rstd":  {"shape": [128, 2]},
        },
        "kwargs": {"alpha": 0.3},
        "requires_grad_params": [],
    },
    "npu_rotary_mul_backward": {
        "input_gen": {
            "grad": {"shape": [2, 2048, 5, 128], "dtype": "float16"},
            "self": {"shape": [2, 2048, 5, 128], "dtype": "float16"},
            "r1":   {"shape": [1, 2048, 1, 128], "dtype": "float16"},
            "r2":   {"shape": [1, 2048, 1, 128], "dtype": "float16"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # ===== Attention（来自 op-plugin 测试）=====
    "npu_fusion_attention": {
        # query/key/value 为必填，其余为 optional Tensor?
        "input_gen": {
            "query": {"shape": [1, 128, 4096], "dtype": "float16"},
            "key":   {"shape": [1, 128, 4096], "dtype": "float16"},
            "value": {"shape": [1, 128, 4096], "dtype": "float16"},
        },
        "kwargs": {
            "head_num": 32,
            "input_layout": "BSH",
            "scale": 0.08838,
            "pse": None, "padding_mask": None, "atten_mask": None, "sink": None,
        },
        "requires_grad_params": ["query", "key", "value"],
    },
    "npu_fusion_attention_grad": {
        "input_gen": {
            "query":        {"shape": [1, 128, 4096], "dtype": "float16"},
            "key":          {"shape": [1, 128, 4096], "dtype": "float16"},
            "value":        {"shape": [1, 128, 4096], "dtype": "float16"},
            "dy":           {"shape": [1, 128, 4096], "dtype": "float16"},
            "softmax_max":  {"shape": [1, 32, 128, 8], "dtype": "float32"},
            "softmax_sum":  {"shape": [1, 32, 128, 8], "dtype": "float32"},
            "softmax_in":   {"shape": [1, 128, 4096], "dtype": "float16"},
            "attention_in": {"shape": [1, 128, 4096], "dtype": "float16"},
        },
        "kwargs": {
            "head_num": 32,
            "input_layout": "BSH",
            "scale_value": 0.08838,
            "pse": None, "padding_mask": None, "atten_mask": None, "sink": None,
        },
        "requires_grad_params": [],
    },

    # ===== FFN（来自 op-plugin 测试）=====
    "npu_ffn": {
        # 最小调用：x, weight1, weight2 必填，其余 optional
        "input_gen": {
            "x":       {"shape": [128, 320],  "dtype": "float16"},
            "weight1": {"shape": [320, 2560], "dtype": "float16"},
            "weight2": {"shape": [2560, 320], "dtype": "float16"},
        },
        "kwargs": {
            "activation": "silu",
            "inner_precise": 1,
            "bias1": None, "bias2": None, "scale": None, "offset": None,
            "deq_scale1": None, "deq_scale2": None,
            "antiquant_scale1": None, "antiquant_scale2": None,
            "antiquant_offset1": None, "antiquant_offset2": None,
        },
        "requires_grad_params": [],
    },

    # ===== MoE（来自 op-plugin 测试）=====
    "npu_moe_init_routing": {
        "input_gen": {
            "x":          {"shape": [10, 200], "dtype": "float16"},
            "row_idx":    {"shape": [10, 2],   "dtype": "int32"},
            "expert_idx": {"shape": [10, 2],   "dtype": "int32"},
        },
        "kwargs": {"active_num": 10},
        "requires_grad_params": [],
    },
    "npu_moe_init_routing_v2": {
        "input_gen": {
            "x":          {"shape": [32, 14], "dtype": "float16"},
            "expert_idx": {"shape": [32, 5],  "dtype": "int32"},
        },
        "kwargs": {
            "active_num": 160, "expert_capacity": -1, "expert_num": 32,
            "drop_pad_mode": 0, "expert_tokens_num_type": 1,
            "expert_tokens_num_flag": True, "active_expert_range": [0, 16],
            "quant_mode": -1, "row_idx_type": 0,
            "scale": None, "offset": None,
        },
        "requires_grad_params": [],
    },
    "npu_moe_gating_top_k_softmax": {
        "input_gen": {
            "x":        {"shape": [10, 64], "dtype": "float16"},
            "finished": {"shape": [10],     "dtype": "bool"},
        },
        "kwargs": {"k": 2},
        "requires_grad_params": [],
    },
    "npu_moe_gating_top_k": {
        "input_gen": {
            "x":    {"shape": [8, 64], "dtype": "float32"},
            "bias": {"shape": [64],    "dtype": "float32"},
        },
        "kwargs": {
            "k": 4, "k_group": 4, "group_count": 8,
            "group_select_mode": 1, "renorm": 0, "norm_type": 1,
            "out_flag": False, "routed_scaling_factor": 1.0, "eps": 1e-20,
        },
        "requires_grad_params": [],
    },
    "npu_moe_gating_top_k_softmax_v2": {
        "input_gen": {
            "x": {"shape": [10, 64], "dtype": "float16"},
        },
        "kwargs": {"k": 2, "finished": None, "renorm": 0, "output_softmax": False},
        "requires_grad_params": [],
    },
    "npu_moe_token_permute": {
        "input_gen": {
            "tokens":  {"shape": [128, 256], "dtype": "float16"},
            "indices": {"shape": [128, 4],   "dtype": "int64"},
        },
        "kwargs": {},
        "requires_grad_params": ["tokens"],
    },
    "npu_moe_token_unpermute": {
        "input_gen": {
            "permuted_tokens": {"shape": [512, 256], "dtype": "float16"},
            "sorted_indices":  {"shape": [512],      "dtype": "int32"},
            "probs":           {"shape": [128, 4],   "dtype": "float16"},
        },
        "kwargs": {},
        "requires_grad_params": ["permuted_tokens", "probs"],
    },
    "npu_moe_token_permute_with_routing_map": {
        "input_gen": {
            "tokens":      {"shape": [8, 64], "dtype": "float32"},
            "routing_map": {"shape": [8, 4],  "dtype": "bool"},
        },
        "kwargs": {"num_out_tokens": 32, "drop_and_pad": False, "probs": None},
        "requires_grad_params": ["tokens"],
    },
    "npu_moe_finalize_routing": {
        # expanded: [num_rows*top_k, H]; skip: [num_rows, H]; scales: [num_rows, top_k]
        "input_gen": {
            "expanded_permuted_rows":  {"shape": [20, 64], "dtype": "float32"},
            "skip1":                   {"shape": [5, 64],  "dtype": "float32"},
            "skip2":                   {"shape": [5, 64],  "dtype": "float32"},
            "bias":                    {"shape": [4, 64],  "dtype": "float32"},
            "scales":                  {"shape": [5, 4],   "dtype": "float32"},
            "expanded_src_to_dst_row": {"shape": [20],     "dtype": "int32"},
            "export_for_source_row":   {"shape": [5, 4],   "dtype": "int32"},
        },
        "kwargs": {"drop_pad_mode": 0},
        "requires_grad_params": [],
    },

    # ===== 量化（来自 op-plugin 测试）=====
    "npu_dynamic_quant": {
        "input_gen": {
            "input": {"shape": [4, 64], "dtype": "float16"},
        },
        "kwargs": {"smooth_scales": None, "group_index": None},
        "requires_grad_params": [],
    },
    "npu_dynamic_quant_asymmetric": {
        "input_gen": {
            "input": {"shape": [4, 64], "dtype": "float16"},
        },
        "kwargs": {"smooth_scales": None, "group_index": None},
        "requires_grad_params": [],
    },
    "npu_dynamic_mx_quant": {
        "input_gen": {
            "input": {"shape": [4, 128], "dtype": "float16"},
        },
        "kwargs": {"axis": -1, "round_mode": "rint", "block_size": 32},
        "requires_grad_params": [],
    },
    "npu_dynamic_dual_level_mx_quant": {
        "input_gen": {
            "input": {"shape": [4, 128], "dtype": "float16"},
        },
        "kwargs": {"round_mode": "rint", "smooth_scale": None},
        "requires_grad_params": [],
    },
    "npu_quant_matmul": {
        "input_gen": {
            "x1":    {"shape": [128, 64],  "dtype": "int8"},
            "x2":    {"shape": [64, 256],  "dtype": "int8"},
            "scale": {"shape": [1],        "dtype": "float32"},
        },
        "kwargs": {
            "offset": None, "pertoken_scale": None,
            "bias": None, "y_scale": None,
        },
        "requires_grad_params": [],
    },
    "npu_quant_conv2d": {
        "input_gen": {
            "input":  {"shape": [1, 1, 4, 4], "dtype": "int8"},
            "weight": {"shape": [1, 1, 3, 3], "dtype": "int8"},
            "scale":  {"shape": [1, 1, 1, 1], "dtype": "float32"},
        },
        "kwargs": {
            "stride": [1, 1], "padding": [0, 0], "dilation": [1, 1],
            "groups": 1, "offset_x": 0, "round_mode": "rint",
            "output_dtype": "torch.float16",
            "bias": None, "offset": None,
        },
        "requires_grad_params": [],
    },
    "npu_trans_quant_param": {
        "input_gen": {
            "scale":  {"shape": [1], "dtype": "float32"},
            "offset": {"shape": [4], "dtype": "float32"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },
    "npu_group_quant": {
        "input_gen": {
            "x":           {"shape": [16, 64], "dtype": "float32"},
            "scale":       {"shape": [4, 64],  "dtype": "float32"},
            "group_index": {"shape": [4],      "dtype": "int32"},
        },
        "kwargs": {"offset": None},
        "requires_grad_params": [],
    },
    "npu_weight_quant_batchmatmul": {
        "input_gen": {
            "x":                {"shape": [2, 4, 64, 32],  "dtype": "float16"},
            "weight":           {"shape": [2, 4, 32, 128], "dtype": "int8"},
            "antiquant_scale":  {"shape": [1, 128],        "dtype": "float16"},
            "antiquant_offset": {"shape": [1, 128],        "dtype": "float16"},
        },
        "kwargs": {
            "quant_scale": None, "quant_offset": None, "bias": None,
        },
        "requires_grad_params": [],
    },

    # ===== RoPE / KV Cache（来自 op-plugin 测试）=====
    "npu_apply_rotary_pos_emb": {
        "input_gen": {
            "query": {"shape": [4, 128, 16, 64], "dtype": "float16"},
            "key":   {"shape": [4, 128, 16, 64], "dtype": "float16"},
            "cos":   {"shape": [4, 128, 1, 64],  "dtype": "float16"},
            "sin":   {"shape": [4, 128, 1, 64],  "dtype": "float16"},
        },
        "kwargs": {"layout": "BSND"},
        "requires_grad_params": [],
    },
    "npu_scatter_pa_kv_cache_functional": {
        # functional (非 inplace) 版本
        "input_gen": {
            "key":          {"shape": [16, 4, 32],    "dtype": "float16"},
            "value":        {"shape": [16, 4, 32],    "dtype": "float16"},
            "key_cache":    {"shape": [4, 8, 32, 8],  "dtype": "float16"},
            "value_cache":  {"shape": [4, 8, 32, 8],  "dtype": "float16"},
            "slot_mapping": {"shape": [16],           "dtype": "int32"},
        },
        "kwargs": {"compress_lens": None, "compress_seq_offsets": None, "seq_lens": None},
        "requires_grad_params": [],
    },
    "npu_gather_pa_kv_cache_functional": {
        # functional (非 inplace) 版本
        "input_gen": {
            "key_cache":   {"shape": [8, 16, 4, 32],  "dtype": "float16"},
            "value_cache": {"shape": [8, 16, 4, 32],  "dtype": "float16"},
            "block_tables":{"shape": [2, 5],           "dtype": "int32"},
            "seq_lens":    {"shape": [2],              "dtype": "int32"},
            "key":         {"shape": [10, 4, 32],      "dtype": "float16"},
            "value":       {"shape": [10, 4, 32],      "dtype": "float16"},
        },
        "kwargs": {"seq_offset": None, "is_seq_lens_cumsum": False},
        "requires_grad_params": [],
    },

    # ===== 量化变体（来自 op-plugin 测试，包含 @skip 算子）=====
    "npu_rms_norm_quant": {
        "input_gen": {
            "x":      {"shape": [1, 16], "dtype": "float16"},
            "gamma":  {"shape": [16],    "dtype": "float16"},
            "beta":   {"shape": [16],    "dtype": "float16"},
            "scale":  {"shape": [16],    "dtype": "float16"},
            "offset": {"shape": [1],     "dtype": "int8"},
        },
        "kwargs": {"epsilon": 1e-6},
        "requires_grad_params": [],
    },
    "npu_add_rms_norm_quant": {
        "input_gen": {
            "x1":           {"shape": [2, 16], "dtype": "float32"},
            "x2":           {"shape": [2, 16], "dtype": "float32"},
            "gamma":        {"shape": [16],    "dtype": "float32"},
            "scales1":      {"shape": [16],    "dtype": "float32"},
            "zero_points1": {"shape": [16],    "dtype": "float32"},
        },
        "kwargs": {"dst_type": 291, "beta": None, "scales2": None, "zero_points2": None},
        "requires_grad_params": [],
    },
    "npu_add_rms_norm_dynamic_quant": {
        "input_gen": {
            "x1":            {"shape": [2, 3, 32], "dtype": "float16"},
            "x2":            {"shape": [2, 3, 32], "dtype": "float16"},
            "gamma":         {"shape": [32],       "dtype": "float16"},
            "smooth_scale1": {"shape": [32],       "dtype": "float16"},
        },
        "kwargs": {
            "smooth_scale2": None, "beta": None,
            "output_mask": [True, False], "epsilon": 1e-6,
        },
        "requires_grad_params": [],
    },
    "npu_dynamic_block_quant": {
        "input_gen": {
            "x": {"shape": [4, 3], "dtype": "float16"},
        },
        "kwargs": {"dst_type": 1},
        "requires_grad_params": [],
    },
    "npu_dynamic_mx_quant_with_dual_axis": {
        "input_gen": {
            "input": {"shape": [1, 2, 2], "dtype": "bfloat16"},
        },
        "kwargs": {"round_mode": "rint"},
        "requires_grad_params": [],
    },
    "npu_grouped_dynamic_block_quant": {
        "input_gen": {
            "x":          {"shape": [4, 128], "dtype": "float16"},
            "group_list": {"shape": [1],      "dtype": "int32"},
        },
        "kwargs": {
            "round_mode": "rint", "dst_type": 291,
            "row_block_size": 1, "col_block_size": 128, "group_list_type": 0,
        },
        "requires_grad_params": [],
    },
    "npu_quant_matmul_reduce_sum": {
        # B=8, M=2048, K=1024, N=7168
        "input_gen": {
            "x1":       {"shape": [8, 128, 64],  "dtype": "int8"},
            "x2":       {"shape": [8, 64, 256],  "dtype": "int8"},
            "x2_scale": {"shape": [256],         "dtype": "bfloat16"},
            "x1_scale": {"shape": [8, 128],      "dtype": "float32"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },
    "npu_dual_level_quant_matmul": {
        # m=256, k=1024, n=2048, l0=512, l1=32; x packed float4→int8 k/2
        "input_gen": {
            "x1":               {"shape": [64, 512],    "dtype": "int8"},
            "x2":               {"shape": [128, 512],   "dtype": "int8"},
            "x1_level0_scale":  {"shape": [64, 1],      "dtype": "float32"},
            "x2_level0_scale":  {"shape": [1, 128],     "dtype": "float32"},
            "x1_level1_scale":  {"shape": [64, 16, 2],  "dtype": "uint8"},
            "x2_level1_scale":  {"shape": [128, 16, 2], "dtype": "uint8"},
        },
        "kwargs": {"bias": None},
        "requires_grad_params": [],
    },
    "npu_kronecker_quant": {
        # x[K, M, N], p1[M, M], p2[N, N]
        "input_gen": {
            "x":             {"shape": [16, 7, 16], "dtype": "float16"},
            "kronecker_p1":  {"shape": [7, 7],      "dtype": "float16"},
            "kronecker_p2":  {"shape": [16, 16],    "dtype": "float16"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },
    "npu_dequant_swiglu_quant": {
        # x[M, 2N] int32 (int8 packed), weight_scale per-column [N]
        "input_gen": {
            "x":            {"shape": [8, 4], "dtype": "int32"},
            "weight_scale": {"shape": [4],    "dtype": "float32"},
        },
        "kwargs": {
            "activation_scale": None, "bias": None,
            "quant_scale": None, "quant_offset": None, "group_index": None,
            "activate_left": False, "quant_mode": 1,
            "swiglu_mode": 0, "clamp_limit": 7.0,
        },
        "requires_grad_params": [],
    },
    "npu_transpose_quant_batchmatmul": {
        # x1[M, Batch, K], x2[Batch, K, N]
        "input_gen": {
            "x1":      {"shape": [32, 32, 128], "dtype": "float8_e5m2"},
            "x2":      {"shape": [32, 128, 32], "dtype": "float8_e5m2"},
            "x1_scale": {"shape": [32],         "dtype": "float32"},
            "x2_scale": {"shape": [32],         "dtype": "float32"},
        },
        "kwargs": {
            "bias": None,
            "perm_x1": [1, 0, 2], "perm_x2": [0, 1, 2], "perm_y": [1, 0, 2],
        },
        "requires_grad_params": [],
    },
    "npu_grouped_matmul_swiglu_quant_v2": {
        # x[M, K] int8, weight[E, K, 2N] int8, group_list[E] cumsum
        "input_gen": {
            "x":          {"shape": [128, 128], "dtype": "int8"},
            "x_scale":    {"shape": [128],      "dtype": "float32"},
            "group_list": {"shape": [2],        "dtype": "int64"},
        },
        "kwargs": {"smooth_scale": None, "bias": None},
        "requires_grad_params": [],
    },

    # ===== Attention 变体（来自 op-plugin 测试）=====
    "npu_fusion_attention_v2": {
        # BSH layout, q/k/v [B, S, H=head_num*head_dim]
        "input_gen": {
            "query": {"shape": [1, 128, 4096], "dtype": "float16"},
            "key":   {"shape": [1, 128, 4096], "dtype": "float16"},
            "value": {"shape": [1, 128, 4096], "dtype": "float16"},
        },
        "kwargs": {
            "head_num": 32, "input_layout": "BSH", "scale": 0.08838,
            "pse": None, "padding_mask": None, "atten_mask": None,
            "query_rope": None, "key_rope": None, "sink": None,
        },
        "requires_grad_params": ["query", "key", "value"],
    },
    "npu_fusion_attention_v3": {
        # BSH layout，与 v1/v2 参数基本相同，extra: softmax_layout
        "input_gen": {
            "query": {"shape": [1, 128, 4096], "dtype": "float16"},
            "key":   {"shape": [1, 128, 4096], "dtype": "float16"},
            "value": {"shape": [1, 128, 4096], "dtype": "float16"},
        },
        "kwargs": {
            "head_num": 32, "input_layout": "BSH", "scale": 0.08838,
            "pse": None, "padding_mask": None, "atten_mask": None,
            "query_rope": None, "key_rope": None, "sink": None,
            "softmax_layout": "",
        },
        "requires_grad_params": ["query", "key", "value"],
    },
    "npu_fusion_attention_grad_v3": {
        "input_gen": {
            "query":        {"shape": [1, 128, 4096], "dtype": "float16"},
            "key":          {"shape": [1, 128, 4096], "dtype": "float16"},
            "value":        {"shape": [1, 128, 4096], "dtype": "float16"},
            "dy":           {"shape": [1, 128, 4096], "dtype": "float16"},
            "softmax_max":  {"shape": [1, 32, 128, 8], "dtype": "float32"},
            "softmax_sum":  {"shape": [1, 32, 128, 8], "dtype": "float32"},
            "softmax_in":   {"shape": [1, 128, 4096], "dtype": "float16"},
            "attention_in": {"shape": [1, 128, 4096], "dtype": "float16"},
        },
        "kwargs": {
            "head_num": 32, "input_layout": "BSH", "scale_value": 0.08838, "keep_prob": 1.0,
            "pse": None, "padding_mask": None, "atten_mask": None,
            "query_rope": None, "key_rope": None, "sink": None,
            "softmax_layout": "",
        },
        "requires_grad_params": [],
    },
    "npu_fusion_attention_grad_v2": {
        "input_gen": {
            "query":        {"shape": [1, 128, 4096], "dtype": "float16"},
            "key":          {"shape": [1, 128, 4096], "dtype": "float16"},
            "value":        {"shape": [1, 128, 4096], "dtype": "float16"},
            "dy":           {"shape": [1, 128, 4096], "dtype": "float16"},
            "softmax_max":  {"shape": [1, 32, 128, 8], "dtype": "float32"},
            "softmax_sum":  {"shape": [1, 32, 128, 8], "dtype": "float32"},
            "softmax_in":   {"shape": [1, 128, 4096], "dtype": "float16"},
            "attention_in": {"shape": [1, 128, 4096], "dtype": "float16"},
        },
        "kwargs": {
            "head_num": 32, "input_layout": "BSH", "scale_value": 0.08838, "keep_prob": 1.0,
            "pse": None, "padding_mask": None, "atten_mask": None,
            "query_rope": None, "key_rope": None, "sink": None,
        },
        "requires_grad_params": [],
    },
    "npu_fused_attention_score": {
        # query_layer [B, S, H], key_layer [B, S, H], value_layer [B, S, H]
        "input_gen": {
            "query_layer":   {"shape": [1, 128, 4096], "dtype": "float16"},
            "key_layer":     {"shape": [1, 128, 4096], "dtype": "float16"},
            "value_layer":   {"shape": [1, 128, 4096], "dtype": "float16"},
            "attention_mask":{"shape": [1, 1, 128, 128], "dtype": "float16"},
        },
        "kwargs": {"head_num": 32, "scale": 0.08838},
        "requires_grad_params": [],
    },
    "npu_fused_attention_score_fwd": {
        "input_gen": {
            "query_layer":   {"shape": [1, 128, 4096], "dtype": "float16"},
            "key_layer":     {"shape": [1, 128, 4096], "dtype": "float16"},
            "value_layer":   {"shape": [1, 128, 4096], "dtype": "float16"},
            "attention_mask":{"shape": [1, 1, 128, 128], "dtype": "float16"},
        },
        "kwargs": {"head_num": 32, "scale": 0.08838},
        "requires_grad_params": [],
    },
    "npu_fused_infer_attention_score": {
        # BNSD layout: [B, N, S, D]
        "input_gen": {
            "query": {"shape": [1, 32, 2048, 128], "dtype": "float16"},
            "key":   {"shape": [1, 32, 2048, 128], "dtype": "float16"},
            "value": {"shape": [1, 32, 2048, 128], "dtype": "float16"},
        },
        "kwargs": {
            "num_heads": 32, "input_layout": "BNSD",
            "scale": 0.08838, "pre_tokens": 65535, "next_tokens": 65535,
            "softmax_lse_flag": False,
            "pse_shift": None, "atten_mask": None,
        },
        "requires_grad_params": [],
    },
    "npu_fused_infer_attention_score_v2": {
        # BNSD layout
        "input_gen": {
            "query": {"shape": [1, 32, 2048, 128], "dtype": "float16"},
            "key":   {"shape": [1, 32, 2048, 128], "dtype": "float16"},
            "value": {"shape": [1, 32, 2048, 128], "dtype": "float16"},
        },
        "kwargs": {
            "num_query_heads": 32, "input_layout": "BNSD",
            "softmax_scale": 0.08838, "pre_tokens": 65535, "next_tokens": 65535,
            "return_softmax_lse": False,
        },
        "requires_grad_params": [],
    },
    "npu_quant_fusion_attention": {
        # BNSD float8, d_scale 形状 [B, N, S//block, 1]
        "input_gen": {
            "query":     {"shape": [1, 8, 256, 128], "dtype": "float8_e4m3fn"},
            "key":       {"shape": [1, 8, 256, 128], "dtype": "float8_e4m3fn"},
            "value":     {"shape": [1, 8, 256, 128], "dtype": "float8_e4m3fn"},
            "d_scale_q": {"shape": [1, 8, 2, 1],    "dtype": "float32"},
            "d_scale_k": {"shape": [1, 8, 1, 1],    "dtype": "float32"},
            "d_scale_v": {"shape": [1, 8, 1, 1],    "dtype": "float32"},
        },
        "kwargs": {
            "head_num": 8, "input_layout": "BNSD", "scale": 0.08838,
            "pse": None, "padding_mask": None, "atten_mask": None,
            "query_rope": None, "key_rope": None, "sink": None,
        },
        "requires_grad_params": [],
    },
    "npu_fused_floyd_attention": {
        # B=1, N=1, S1=16, S2=256, S3=256, D=64
        "input_gen": {
            "query_ik": {"shape": [1, 1, 16, 256, 64], "dtype": "bfloat16"},
            "key_ij":   {"shape": [1, 1, 16, 256, 64], "dtype": "bfloat16"},
            "value_ij": {"shape": [1, 1, 16, 256, 64], "dtype": "bfloat16"},
            "key_jk":   {"shape": [1, 1, 256, 256, 64],"dtype": "bfloat16"},
            "value_jk": {"shape": [1, 1, 256, 256, 64],"dtype": "bfloat16"},
        },
        "kwargs": {
            "scale_value": 0.125,
            "atten_mask": None,
        },
        "requires_grad_params": [],
    },
    "npu_kv_quant_sparse_flash_attention": {
        # BSND layout; key 是 PA packed int8 with rope and antiquant scale merged
        "input_gen": {
            "query":        {"shape": [4, 1, 128, 576], "dtype": "bfloat16"},
            "key":          {"shape": [64, 256, 1, 576], "dtype": "int8"},
            "value":        {"shape": [64, 256, 1, 576], "dtype": "int8"},
            "sparse_indices":{"shape": [4, 1, 1, 2048], "dtype": "int32"},
        },
        "kwargs": {
            "scale_value": 0.0417, "sparse_block_size": 1,
            "layout_query": "BSND", "layout_kv": "PA_BSND",
            "sparse_mode": 3, "attention_mode": 2,
            "actual_seq_lengths_query": None, "actual_seq_lengths_kv": None,
            "block_table": None, "key_dequant_scale": None, "value_dequant_scale": None,
        },
        "requires_grad_params": [],
    },
    "npu_sparse_flash_attention": {
        # BSND layout; query_rope 合并到 query (dim=dn+dr)
        "input_gen": {
            "query":          {"shape": [4, 1, 128, 576], "dtype": "float16"},
            "key":            {"shape": [4, 256, 1, 576], "dtype": "float16"},
            "value":          {"shape": [4, 256, 1, 576], "dtype": "float16"},
            "sparse_indices": {"shape": [4, 1, 1, 64],   "dtype": "int32"},
        },
        "kwargs": {
            "scale_value": 0.0417, "sparse_block_size": 1,
            "layout_query": "BSND", "layout_kv": "BSND", "sparse_mode": 3,
            "block_table": None,
            "actual_seq_lengths_query": None, "actual_seq_lengths_kv": None,
            "query_rope": None, "key_rope": None,
        },
        "requires_grad_params": [],
    },
    "npu_nsa_select_attention": {
        # TND layout: T=token_count, N=head_num, D=head_dim
        "input_gen": {
            "query":        {"shape": [1, 115, 192],  "dtype": "float16"},
            "key":          {"shape": [1088, 115, 192],"dtype": "float16"},
            "value":        {"shape": [1088, 115, 128],"dtype": "float16"},
            "topk_indices": {"shape": [1, 115, 16],   "dtype": "int32"},
        },
        "kwargs": {
            "scale_value": 1.0, "head_num": 115,
            "select_block_size": 64, "select_block_count": 16,
            "atten_mask": None,
            "actual_seq_qlen": [1], "actual_seq_kvlen": [1088],
        },
        "requires_grad_params": [],
    },
    "npu_nsa_select_attention_infer": {
        # BSH layout
        "input_gen": {
            "query":        {"shape": [123, 1, 768],   "dtype": "float16"},
            "key":          {"shape": [246, 64, 384],  "dtype": "float16"},
            "value":        {"shape": [246, 64, 256],  "dtype": "float16"},
            "topk_indices": {"shape": [123, 4, 2],     "dtype": "int32"},
            "block_table":  {"shape": [123, 4],        "dtype": "int32"},
        },
        "kwargs": {
            "scale_value": 2.0, "head_num": 4, "key_value_head_num": 2,
            "select_block_size": 64, "select_block_count": 2,
            "page_block_size": 64, "layout": "BSH",
            "atten_mask": None,
            "actual_seq_kvlen": [82],
        },
        "requires_grad_params": [],
    },
    "npu_fused_attention_score_backward": {
        # 反向，形状与 npu_fused_attention_score 一致
        "input_gen": {
            "query_layer":   {"shape": [1, 128, 4096], "dtype": "float16"},
            "key_layer":     {"shape": [1, 128, 4096], "dtype": "float16"},
            "value_layer":   {"shape": [1, 128, 4096], "dtype": "float16"},
            "attention_mask":{"shape": [1, 1, 128, 128], "dtype": "float16"},
            "dy":            {"shape": [1, 128, 4096], "dtype": "float16"},
        },
        "kwargs": {"head_num": 32, "scale": 0.08838},
        "requires_grad_params": [],
    },

    # ===== 采样（来自 op-plugin 测试）=====
    "npu_top_k_top_p": {
        "input_gen": {
            "logits": {"shape": [4, 512], "dtype": "float32"},
            "p":      {"shape": [4],      "dtype": "float32"},
            "k":      {"shape": [4],      "dtype": "int32"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },
    "npu_top_k_top_p_sample": {
        "input_gen": {
            "logits":  {"shape": [4, 512], "dtype": "float32"},
            "top_k":   {"shape": [4],      "dtype": "int32"},
            "top_p":   {"shape": [4],      "dtype": "float32"},
            "q":       {"shape": [4],      "dtype": "float32"},
            "min_ps":  {"shape": [4],      "dtype": "float32"},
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
