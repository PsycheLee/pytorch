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
    # npu_conv3d: standard 3D conv, weight=[out_ch, in_ch, kD, kH, kW]
    "npu_conv3d": {
        # NPU Conv3D requires float16
        "input_gen": {
            "input": {"shape": [1, 16, 4, 8, 8], "dtype": "float16"},
            "weight": {"shape": [32, 16, 3, 3, 3], "dtype": "float16"},
        },
        "kwargs": {"stride": [1, 1, 1], "padding": [1, 1, 1], "dilation": [1, 1, 1], "groups": 1, "bias": None},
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
    # func: npu_layer_norm_eval(Tensor input, int[] normalized_shape, Tensor? weight=None, Tensor? bias=None, float eps=1e-05)
    "npu_layer_norm_eval": {
        "input_gen": {"input": {"shape": [6, 4]}},
        "kwargs": {"normalized_shape": [4], "eps": 1e-5},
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
        # stride dim count must match shape dim count
        "input_gen": {"self": {"shape": [3, 3]}},
        "kwargs": {"shape": [2, 2], "stride": [3, 1], "storage_offset": 0},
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
    # npu_lstm: DynamicRNN op, weight=[input_size+hidden_size, 4*hidden_size]
    "npu_lstm": {
        "input_gen": {
            "input":    {"shape": [5, 3, 10], "dtype": "float16"},
            "weight":   {"shape": [15, 20],   "dtype": "float16"},
            "bias":     {"shape": [20],        "dtype": "float16"},
            "seq_mask": {"shape": [5, 3],      "dtype": "float16", "create_func": "full", "value_range": [1]},
            "h":        {"shape": [1, 3, 5],   "dtype": "float16"},
            "c":        {"shape": [1, 3, 5],   "dtype": "float16"},
        },
        "kwargs": {
            "has_biases": True, "num_layers": 1, "dropout": 0.0,
            "train": False, "bidirectional": False, "batch_first": False,
            "flag_seq": False, "direction": False,
        },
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
        # batch=8, heads=16, dim_per_head=64, src_len=tgt_len=64, weight_col=1024
        "input_gen": {
            "query": {"shape": [512, 1024], "dtype": "float16"},
            "key": {"shape": [512, 1024], "dtype": "float16"},
            "value": {"shape": [512, 1024], "dtype": "float16"},
            "query_weight": {"shape": [1024, 1024], "dtype": "float16"},
            "key_weight": {"shape": [1024, 1024], "dtype": "float16"},
            "value_weight": {"shape": [1024, 1024], "dtype": "float16"},
            "attn_mask": {"shape": [8, 16, 64, 64], "dtype": "float16"},
            "out_proj_weight": {"shape": [1024, 1024], "dtype": "float16"},
            "query_bias": {"shape": [1024], "dtype": "float16"},
            "key_bias": {"shape": [1024], "dtype": "float16"},
            "value_bias": {"shape": [1024], "dtype": "float16"},
            "out_proj_bias": {"shape": [1024], "dtype": "float16"},
        },
        "kwargs": {
            "attn_head_num": 16, "attn_dim_per_head": 64,
            "src_len": 64, "tgt_len": 64,
            "dropout_prob": 0.0, "softmax_use_float": True,
        },
        "requires_grad_params": [],
    },

    # ===== Rotary Embedding =====
    "npu_rotary_mul": {
        "input_gen": {
            "self": {"shape": [2, 2048, 5, 128]},
            "r1": {"shape": [1, 2048, 1, 128]},
            "r2": {"shape": [1, 2048, 1, 128]},
        },
        "kwargs": {},
        "requires_grad_params": ["self"],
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
            "self": {"shape": [4, 32], "dtype": "float32", "create_func": "rand", "value_range": [0, 10]},
            "gtboxes": {"shape": [4, 32], "dtype": "float32", "create_func": "rand", "value_range": [0, 10]},
        },
        "kwargs": {"trans": True, "is_cross": False, "mode": 0},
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
            "scale": {"shape": [100], "create_func": "rand"},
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
            "self":                 {"shape": [4],    "dtype": "float32", "create_func": "rand"},
            "overlaps":             {"shape": [2, 4], "dtype": "float32", "create_func": "rand"},
            "box_responsible_flags":{"shape": [4],    "dtype": "uint8", "value_range": [0, 1]},
            "max_overlaps":         {"shape": [4],    "dtype": "float32", "create_func": "rand"},
            "argmax_overlaps":      {"shape": [4],    "dtype": "int32", "value_range": [0, 1]},
            "gt_max_overlaps":      {"shape": [2],    "dtype": "float32", "create_func": "rand"},
            "gt_argmax_overlaps":   {"shape": [2],    "dtype": "int32", "value_range": [0, 3]},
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
        # C = output_dim * group_size^2 = 2 * 4 = 8
        # rois must be at least 3D: [batch, num_rois, 5]
        "input_gen": {
            "self": {"shape": [2, 8, 7, 7], "dtype": "float16"},
            "rois": {"shape": [2, 1, 5],    "dtype": "float16", "create_func": "full", "value_range": [1]},
        },
        "kwargs": {"spatial_scale": 1.0, "group_size": 2, "output_dim": 2},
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
        "input_gen": {"self": {"shape": [2, 3], "dtype": "int32", "value_range": [1, 4]}},
        "kwargs": {"num_classes": -1, "depth": 10, "on_value": 1, "off_value": 0},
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
    # npu_ifmr: cumsum should be monotonically increasing; use full(48) as workaround
    "npu_ifmr": {
        # data_min/data_max should be 1D [1], cumsum is histogram cumulative sum
        "input_gen": {
            "data":     {"shape": [2, 2, 3, 4], "dtype": "float32", "value_range": [-1, 1]},
            "data_min": {"shape": [1],          "dtype": "float32", "create_func": "full", "value_range": [-1]},
            "data_max": {"shape": [1],          "dtype": "float32", "create_func": "full", "value_range": [1]},
            "cumsum":   {"shape": [128],         "dtype": "int32", "create_func": "full", "value_range": [48]},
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
            "self":         {"shape": [1, 1, 32], "dtype": "int8", "create_func": "rand"},
            "indices":      {"shape": [1], "dtype": "int32", "value_range": [0, 1]},
            "updates":      {"shape": [1, 1, 32], "dtype": "bfloat16", "create_func": "rand", "value_range": [1, 2]},
            "quant_scales": {"shape": [1, 1, 32], "dtype": "bfloat16", "create_func": "rand"},
        },
        "kwargs": {"axis": -2, "quant_axis": -1, "reduce": "update"},
        "requires_grad_params": [],
    },
    "npu_scatter_nd_update": {
        "input_gen": {
            "self":    {"shape": [8, 16, 64]},
            "indices": {"shape": [4, 2], "dtype": "int64", "value_range": [0, 7]},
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
        # func uses "grad" not "grad_output"! NPU Conv3D requires float16
        # 对应前向：input[1,16,4,8,8] weight[32,16,3,3,3] output[1,32,4,8,8]
        "input_gen": {
            "input":  {"shape": [1, 16, 4, 8, 8], "dtype": "float16"},
            "grad":   {"shape": [1, 32, 4, 8, 8], "dtype": "float16"},
            "weight": {"shape": [32, 16, 3, 3, 3], "dtype": "float16"},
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
        # func uses "grad" not "grad_output"!
        # 对应前向：input[1,3,3,3] weight[3,2,3,3] → output[1,2,5,5]
        "input_gen": {
            "input":  {"shape": [1, 3, 3, 3]},
            "grad":   {"shape": [1, 2, 5, 5]},
            "weight": {"shape": [3, 2, 3, 3]},
        },
        "kwargs": {
            "padding": [0, 0], "output_padding": [0, 0],
            "stride": [1, 1], "dilation": [1, 1],
            "groups": 1, "grad_input_mask": [True, True, True],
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
        # From test: x1/x2[10,2,128] gamma[128] mean/rstd[10,2]
        "input_gen": {
            "dy_opt": {"shape": [10, 2, 128], "dtype": "float32"},
            "x1":     {"shape": [10, 2, 128], "dtype": "float32"},
            "x2":     {"shape": [10, 2, 128], "dtype": "float32"},
            "rstd":   {"shape": [10, 2, 1],    "dtype": "float32"},
            "mean":   {"shape": [10, 2, 1],    "dtype": "float32"},
            "gamma":  {"shape": [128],        "dtype": "float32"},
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
            "input_scale":  {"shape": [400],      "dtype": "float16", "create_func": "rand"},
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
            "smooth_scales": {"shape": [2, 256],   "dtype": "float32", "create_func": "rand"},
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
        # gamma shape must match last dim of x, mean/rstd shape [B, S]
        "input_gen": {
            "dy":    {"shape": [10, 2, 128], "dtype": "float32"},
            "x":     {"shape": [10, 2, 128], "dtype": "float32"},
            "gx":    {"shape": [10, 2, 128], "dtype": "float32"},
            "gamma": {"shape": [128],        "dtype": "float32"},
            "mean":  {"shape": [10, 2, 1],    "dtype": "float32"},
            "rstd":  {"shape": [10, 2, 1],    "dtype": "float32"},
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
            "sorted_indices":  {"shape": [512],      "dtype": "int32", "create_func": "randperm"},
            "probs":           {"shape": [128, 4],   "dtype": "float16"},
        },
        "kwargs": {},
        "requires_grad_params": ["permuted_tokens", "probs"],
    },
    "npu_moe_token_permute_with_routing_map": {
        "input_gen": {
            "tokens":      {"shape": [8, 64], "dtype": "float32"},
            "routing_map": {"shape": [8, 4],  "dtype": "bool", "pass_tensor": True},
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
            "expanded_src_to_dst_row": {"shape": [20],     "dtype": "int32", "value_range": [0, 4]},
            "export_for_source_row":   {"shape": [5, 4],   "dtype": "int32", "value_range": [0, 3]},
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
            "scale": {"shape": [1],        "dtype": "float32", "create_func": "rand"},
        },
        "kwargs": {
            "offset": None, "pertoken_scale": None,
            "bias": None, "y_scale": None,
        },
        "requires_grad_params": [],
    },
    # func: npu_quant_conv2d(Tensor input, Tensor weight, Tensor scale,
    #   int[2] strides=1, int[2] pads=0, int[2] dilations=1, int groups=1,
    #   int offset_x=0, str round_mode='rint', int? output_dtype=None, ...)
    "npu_quant_conv2d": {
        "input_gen": {
            "input":  {"shape": [1, 1, 4, 4], "dtype": "int8"},
            "weight": {"shape": [1, 1, 3, 3], "dtype": "int8"},
            "scale":  {"shape": [1], "dtype": "int64"},
        },
        "kwargs": {
            "strides": [1, 1], "pads": [0, 0], "dilations": [1, 1],
            "groups": 1, "offset_x": 0, "round_mode": "rint",
            "output_dtype": 5,
        },
        "requires_grad_params": [],
    },
    "npu_trans_quant_param": {
        "input_gen": {
            "scale":  {"shape": [1], "dtype": "float32", "create_func": "rand"},
            "offset": {"shape": [4], "dtype": "float32"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },
    "npu_group_quant": {
        "input_gen": {
            "x":           {"shape": [16, 128], "dtype": "float32", "create_func": "rand", "value_range": [-1, 1]},
            "scale":       {"shape": [5, 128],  "dtype": "float32", "create_func": "rand"},
            "group_index": {"shape": [5],       "dtype": "int32", "create_func": "full", "value_range": [16]},
        },
        "kwargs": {"offset": None, "dst_dtype": "torch.qint8"},
        "requires_grad_params": [],
    },
    "npu_weight_quant_batchmatmul": {
        "input_gen": {
            "x":                {"shape": [64, 32],   "dtype": "float16"},
            "weight":           {"shape": [32, 128],  "dtype": "int8"},
            "antiquant_scale":  {"shape": [1, 128],   "dtype": "float16", "create_func": "rand"},
            "antiquant_offset": {"shape": [1, 128],   "dtype": "float16"},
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
            "cos":   {"shape": [4, 128, 1, 64],  "dtype": "float16", "create_func": "rand"},
            "sin":   {"shape": [4, 128, 1, 64],  "dtype": "float16", "create_func": "rand"},
        },
        "kwargs": {"layout": "BSND"},
        "requires_grad_params": [],
    },
    "npu_scatter_pa_kv_cache_functional": {
        # key/value [num_tokens, num_heads, head_dim], cache [num_blocks, block_size, num_heads, head_dim]
        "input_gen": {
            "key":          {"shape": [4, 8, 128],       "dtype": "float16"},
            "value":        {"shape": [4, 8, 128],       "dtype": "float16"},
            "key_cache":    {"shape": [16, 16, 8, 128],  "dtype": "float16"},
            "value_cache":  {"shape": [16, 16, 8, 128],  "dtype": "float16"},
            "slot_mapping": {"shape": [4],               "dtype": "int32"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },
    "npu_gather_pa_kv_cache_functional": {
        # functional (非 inplace) 版本
        "input_gen": {
            "key_cache":   {"shape": [8, 16, 4, 32],  "dtype": "float16"},
            "value_cache": {"shape": [8, 16, 4, 32],  "dtype": "float16"},
            "block_tables":{"shape": [2, 5],           "dtype": "int32", "value_range": [0, 7]},
            "seq_lens":    {"shape": [2],              "dtype": "int32", "value_range": [1, 5]},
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
            "scale":  {"shape": [16],    "dtype": "float16", "create_func": "rand"},
            "offset": {"shape": [16],    "dtype": "int8"},
        },
        "kwargs": {"epsilon": 1e-6},
        "requires_grad_params": [],
    },
    "npu_add_rms_norm_quant": {
        "input_gen": {
            "x1":           {"shape": [2, 16], "dtype": "float16"},
            "x2":           {"shape": [2, 16], "dtype": "float16"},
            "gamma":        {"shape": [16],    "dtype": "float16"},
            "scales1":      {"shape": [16],    "dtype": "float32", "create_func": "rand"},
            "zero_points1": {"shape": [16],    "dtype": "float32"},
        },
        "kwargs": {"dst_type": 1, "beta": None, "scales2": None, "zero_points2": None},
        "requires_grad_params": [],
    },
    "npu_add_rms_norm_dynamic_quant": {
        "input_gen": {
            "x1":            {"shape": [2, 3, 32], "dtype": "float16"},
            "x2":            {"shape": [2, 3, 32], "dtype": "float16"},
            "gamma":         {"shape": [32],       "dtype": "float16"},
            "smooth_scale1": {"shape": [32],       "dtype": "float16", "create_func": "rand"},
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
        # x[M, 2N] int32, weight_scale[2N], activation_scale[M,1]
        # From test: x(4608,2048), weight_scale(2048,), activation_scale(4608,1)
        "input_gen": {
            "x":                {"shape": [4608, 2048], "dtype": "int32"},
            "weight_scale":     {"shape": [2048],       "dtype": "float32", "create_func": "rand"},
            "activation_scale": {"shape": [4608, 1],    "dtype": "float32", "create_func": "rand"},
        },
        "kwargs": {
            "bias": None,
            "quant_scale": None, "quant_offset": None, "group_index": None,
            "activate_left": True, "quant_mode": 0,
            "swiglu_mode": 0, "clamp_limit": 7.0, "glu_alpha": 1.702, "glu_bias": 1.0,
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
        # query_layer [B, N, S, D] (4D required), N=num_heads, D=head_dim
        "input_gen": {
            "query_layer":   {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "key_layer":     {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "value_layer":   {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "attention_mask":{"shape": [1, 1, 128, 128], "dtype": "float16"},
        },
        "kwargs": {"head_num": 32, "scale": 0.08838},
        "requires_grad_params": [],
    },
    "npu_fused_attention_score_fwd": {
        # func: (query_layer, key_layer, value_layer, attention_mask, scale, keep_prob, ...)
        # 4D input [B, head_num, S, head_dim], scale/keep_prob are non-tensor args
        "input_gen": {
            "query_layer":   {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "key_layer":     {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "value_layer":   {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "attention_mask":{"shape": [1, 1, 128, 128], "dtype": "float16"},
        },
        "kwargs": {"scale": 0.08838, "keep_prob": 1.0},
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
        # func: (grad_output, softmax_output, query_layer, key_layer, value_layer, mask, scale, keep_prob, ...)
        "input_gen": {
            "grad_output":    {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "softmax_output": {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "query_layer":    {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "key_layer":      {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "value_layer":    {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "mask":           {"shape": [1, 1, 128, 128],  "dtype": "float16"},
        },
        "kwargs": {"scale": 0.08838, "keep_prob": 1.0},
        "requires_grad_params": [],
    },

    # ===== 采样（来自 op-plugin 测试）=====
    "npu_top_k_top_p": {
        "input_gen": {
            "logits": {"shape": [4, 15206], "dtype": "float32", "value_range": [-5, 5]},
            "p":      {"shape": [4],        "dtype": "float32", "create_func": "rand", "pass_tensor": True},
            "k":      {"shape": [4],        "dtype": "int32",   "value_range": [10, 1024], "pass_tensor": True},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },
    "npu_top_k_top_p_sample": {
        # SupportInfo: logits(FLOAT16) topK(INT32) topP(FLOAT16) q(FLOAT) minPs(FLOAT16)
        "input_gen": {
            "logits":  {"shape": [4, 512], "dtype": "float16"},
            "top_k":   {"shape": [4],      "dtype": "int32", "create_func": "full", "value_range": [10]},
            "top_p":   {"shape": [4],      "dtype": "float16", "create_func": "full", "value_range": [0.9]},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # ===== 以下为从 op-plugin test 提取的新增条目 =====

    # ===== Dequant / Quant 类 =====
    "npu_dequant_bias": {
        # func: npu_dequant_bias(Tensor x, Tensor weight_scale, Tensor? activation_scale, Tensor? bias, *, ScalarType? output_dtype=None)
        "input_gen": {
            "x": {"shape": [2, 3], "dtype": "int32"},
            "weight_scale": {"shape": [3], "dtype": "float32", "create_func": "rand"},
            "activation_scale": {"shape": [2], "dtype": "float32", "create_func": "rand"},
            "bias": {"shape": [3], "dtype": "float32"},
        },
        "kwargs": {"output_dtype": None},
        "requires_grad_params": [],
    },

    # ===== Scatter 类 =====
    "npu_scatter_list": {
        # func: npu_scatter_list(Tensor[] self, Tensor indices, Tensor updates, Tensor? mask=None, str reduce='update', int axis=-2)
        "input_gen": {
            "self": {"tensor_list": [[4, 4096, 256]] * 8, "dtype": "float32"},
            "indices": {"shape": [8], "dtype": "int32", "create_func": "randint", "value_range": [0, 8]},
            "updates": {"shape": [8, 4, 1, 256], "dtype": "float32"},
        },
        "kwargs": {"reduce": "update", "axis": -2},
        "requires_grad_params": [],
    },

    # ===== Matmul 类 =====
    "npu_batch_gather_matmul": {
        # func: npu_batch_gather_matmul(Tensor self, Tensor x, Tensor weight_b, Tensor indices, Tensor? weight_a=None, ...)
        "input_gen": {
            "self": {"shape": [1, 128], "dtype": "float16"},
            "x": {"shape": [1, 16], "dtype": "float16"},
            "weight_b": {"shape": [2, 1, 128, 16], "dtype": "float16"},
            "indices": {"shape": [1], "dtype": "int32", "value_range": [0, 1]},
        },
        "kwargs": {"y_offset": 0, "y_slice_size": 128, "layer_idx": 0, "scale": 0.002},
        "requires_grad_params": [],
    },
    "npu_fused_matmul": {
        # func: npu_fused_matmul(Tensor x1, Tensor x2, *, Tensor? bias=None, Tensor? x3=None, str fused_op_type='')
        # x3 must not be null when fused_op_type is "add" or "mul"
        "input_gen": {
            "x1": {"shape": [16, 48], "dtype": "float16"},
            "x2": {"shape": [48, 16], "dtype": "float16"},
            "x3": {"shape": [16, 16], "dtype": "float16"},
        },
        "kwargs": {"bias": None, "fused_op_type": "add"},
        "requires_grad_params": [],
    },
    "npu_grouped_matmul_add": {
        # func: npu_grouped_matmul_add(Tensor self, Tensor x, Tensor weight, Tensor group_list, *, ...)
        "input_gen": {
            "self": {"shape": [512, 256], "dtype": "float32"},
            "x": {"shape": [512, 256], "dtype": "float16"},
            "weight": {"shape": [512, 256], "dtype": "float16"},
            "group_list": {"shape": [2], "dtype": "int64"},
        },
        "kwargs": {"transpose_x": True, "transpose_weight": False, "group_type": 2},
        "requires_grad_params": [],
    },

    # ===== Norm 类 =====
    "npu_group_norm_swish": {
        # func: npu_group_norm_swish(Tensor input, int num_groups, Tensor weight, Tensor bias, float? eps=1e-5, float? swish_scale=1.0)
        "input_gen": {
            "input": {"shape": [3, 3], "dtype": "float32"},
            "weight": {"shape": [3], "dtype": "float32"},
            "bias": {"shape": [3], "dtype": "float32"},
        },
        "kwargs": {"num_groups": 3, "eps": 1e-5, "swish_scale": 1.0},
        "requires_grad_params": ["input", "weight", "bias"],
    },
    "npu_normalize_batch": {
        # func: npu_normalize_batch(Tensor self, Tensor seq_len, int normalize_type=0)
        # NPU kernel may require float16; seq_len should be sorted descending
        "input_gen": {
            "self": {"shape": [4, 3, 8], "dtype": "float16"},
            "seq_len": {"shape": [4], "dtype": "int32", "create_func": "full", "value_range": [8]},
        },
        "kwargs": {"normalize_type": 0},
        "requires_grad_params": [],
    },
    "npu_add_rms_norm_v2": {
        # func: npu_add_rms_norm_v2(Tensor(a!) x1, Tensor(b!) x2, Tensor gamma, float epsilon=1e-06)
        "input_gen": {
            "x1": {"shape": [1024, 12288], "dtype": "float32"},
            "x2": {"shape": [1024, 12288], "dtype": "float32"},
            "gamma": {"shape": [12288], "dtype": "float32"},
        },
        "kwargs": {"epsilon": 1e-6},
        "requires_grad_params": [],
    },

    # ===== Conv 类 =====
    "_conv_depthwise2d_backward": {
        # Depthwise conv backward: smaller shapes, float16 for NPU
        "input_gen": {
            "grad_output": {"shape": [4, 32, 16, 16], "dtype": "float16"},
            "self": {"shape": [4, 32, 16, 16], "dtype": "float16"},
            "weight": {"shape": [32, 1, 3, 3], "dtype": "float16"},
        },
        "kwargs": {
            "kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1],
            "dilation": [1, 1], "output_mask": [True, True],
        },
        "requires_grad_params": [],
    },
    "npu_conv_transpose3d_backward": {
        # func param is "input" not "self"!
        # 3D transposed conv backward: input[1,2,4,4,4] weight[2,4,3,3,3] → grad_output[1,4,6,6,6]
        "input_gen": {
            "input": {"shape": [1, 2, 4, 4, 4], "dtype": "float16"},
            "grad_output": {"shape": [1, 4, 6, 6, 6], "dtype": "float16"},
            "weight": {"shape": [2, 4, 3, 3, 3], "dtype": "float16"},
        },
        "kwargs": {
            "padding": [0, 0, 0], "output_padding": [0, 0, 0],
            "stride": [1, 1, 1], "dilation": [1, 1, 1], "groups": 1,
        },
        "requires_grad_params": [],
    },
    "slow_conv_dilated2d_backward": {
        # func: slow_conv_dilated2d_backward(Tensor grad_output, Tensor self, Tensor weight, int[2] kernel_size, ...)
        # Use C_in=C_out=3 to avoid channel mismatch in transposed conv inside backward
        # Forward: input[4,3,8,8] weight[3,3,3,3] stride=1 pad=1 dilation=1 → output[4,3,8,8]
        "input_gen": {
            "grad_output": {"shape": [4, 3, 8, 8], "dtype": "float32"},
            "self": {"shape": [4, 3, 8, 8], "dtype": "float32"},
            "weight": {"shape": [3, 3, 3, 3], "dtype": "float32"},
        },
        "kwargs": {"kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1], "dilation": [1, 1]},
        "requires_grad_params": ["self", "weight"],
    },
    "slow_conv_transpose2d_backward": {
        # func: slow_conv_transpose2d_backward(Tensor grad_output, Tensor self, Tensor weight, int[2] kernel_size, ...)
        "input_gen": {
            "grad_output": {"shape": [1, 4, 7, 7], "dtype": "float32"},
            "self": {"shape": [1, 4, 5, 5], "dtype": "float32"},
            "weight": {"shape": [4, 4, 3, 3], "dtype": "float32"},
        },
        "kwargs": {"kernel_size": [3, 3], "stride": [1, 1], "padding": [0, 0], "output_padding": [0, 0], "dilation": [1, 1]},
        "requires_grad_params": ["self", "weight"],
    },
    "npu_deformable_conv2dbk": {
        # func: npu_deformable_conv2dbk(Tensor input, Tensor grad_output, Tensor offset_out, Tensor weight, Tensor offset, ...)
        # Use float16 for NPU; offset channels = deformable_groups * 3 * kH * kW (with modulated=True)
        "input_gen": {
            "input": {"shape": [1, 32, 32, 32], "dtype": "float16"},
            "grad_output": {"shape": [1, 32, 32, 32], "dtype": "float16"},
            "offset_out": {"shape": [1, 75, 32, 32], "dtype": "float16"},
            "weight": {"shape": [32, 32, 5, 5], "dtype": "float16"},
            "offset": {"shape": [1, 75, 32, 32], "dtype": "float16"},
        },
        "kwargs": {"kernel_size": [5, 5], "stride": [1, 1, 1, 1], "padding": [2, 2, 2, 2]},
        "requires_grad_params": [],
    },

    # ===== MoE 类 =====
    "npu_moe_init_routing_quant": {
        # From test: x[4,1024], expert_idx[4,8], expert_num=32
        # scale and offset are required for MoeInitRoutingQuantV2 kernel
        "input_gen": {
            "x": {"shape": [4, 1024], "dtype": "float16"},
            "expert_idx": {"shape": [4, 8], "dtype": "int32"},
            "scale": {"shape": [1], "dtype": "float32", "create_func": "full", "value_range": [1.0]},
            "offset": {"shape": [1], "dtype": "float32", "create_func": "full", "value_range": [0.0]},
        },
        "kwargs": {
            "active_num": 0, "expert_capacity": 0, "expert_num": 32,
            "drop_pad_mode": 0, "expert_tokens_num_mode": 2,
            "expert_tokens_before_capacity_flag": False, "quant_mode": 0,
        },
        "requires_grad_params": [],
    },
    "npu_moe_update_expert": {
        # func: npu_moe_update_expert(Tensor expert_ids, Tensor eplb_table, *, ...)
        "input_gen": {
            "expert_ids": {"shape": [128, 8], "dtype": "int32"},
            "eplb_table": {"shape": [256, 5], "dtype": "int32"},
        },
        "kwargs": {"local_rank_id": 0, "world_size": 1, "balance_mode": 0},
        "requires_grad_params": [],
    },

    # ===== Attention 类 =====
    "npu_attention_worker_combine": {
        # func: npu_attention_worker_combine(Tensor schedule_context, Tensor expert_scales, Tensor layer_id, int hidden_size, *, ...)
        "input_gen": {
            "schedule_context": {"shape": [1024], "dtype": "int8"},
            "expert_scales": {"shape": [54, 8], "dtype": "float32"},
            "layer_id": {"shape": [1], "dtype": "int32"},
        },
        "kwargs": {"hidden_size": 4096, "token_dtype": 0, "need_schedule": 0},
        "requires_grad_params": [],
    },
    "npu_lightning_indexer": {
        # From test: query[1,1,64,128] BSND, key[32,256,1,128] PA_BSND, weights[1,1,64]
        "input_gen": {
            "query":   {"shape": [1, 1, 64, 128], "dtype": "bfloat16"},
            "key":     {"shape": [32, 256, 1, 128], "dtype": "bfloat16"},
            "weights": {"shape": [1, 1, 64], "dtype": "bfloat16", "create_func": "rand"},
            "actual_seq_lengths_query": {"shape": [1], "dtype": "int32", "value_range": [1, 1]},
            "actual_seq_lengths_key":   {"shape": [1], "dtype": "int32", "value_range": [1, 128]},
            "block_table":              {"shape": [1, 32], "dtype": "int32", "value_range": [0, 31]},
        },
        "kwargs": {
            "layout_query": "BSND", "layout_key": "PA_BSND",
            "sparse_count": 2048, "sparse_mode": 3,
        },
        "requires_grad_params": [],
    },
    "npu_mla_prolog": {
        # func: npu_mla_prolog(Tensor token_x, Tensor weight_dq, Tensor weight_uq_qr, Tensor weight_uk, ...)
        # B=8, He=7168, Hcq=1536, N=32, D=128, Dr=64, Hckv=512, BlockNum=64, BlockSize=128, Nkv=1
        "input_gen": {
            "token_x": {"shape": [8, 1, 7168], "dtype": "bfloat16"},
            "weight_dq": {"shape": [7168, 1536], "dtype": "bfloat16"},
            "weight_uq_qr": {"shape": [1536, 4096], "dtype": "bfloat16"},
            "weight_uk": {"shape": [32, 128, 512], "dtype": "bfloat16"},
            "weight_dkv_kr": {"shape": [7168, 576], "dtype": "bfloat16"},
            "rmsnorm_gamma_cq": {"shape": [1536], "dtype": "bfloat16", "create_func": "rand"},
            "rmsnorm_gamma_ckv": {"shape": [512], "dtype": "bfloat16", "create_func": "rand"},
            "rope_sin": {"shape": [8, 1, 64], "dtype": "bfloat16", "create_func": "rand"},
            "rope_cos": {"shape": [8, 1, 64], "dtype": "bfloat16", "create_func": "rand"},
            "cache_index": {"shape": [8, 1], "dtype": "int64", "value_range": [0, 63]},
            "kv_cache": {"shape": [64, 128, 1, 512], "dtype": "bfloat16"},
            "kr_cache": {"shape": [64, 128, 1, 64], "dtype": "bfloat16"},
        },
        "kwargs": {"cache_mode": "PA_BSND", "rmsnorm_epsilon_cq": 1e-5, "rmsnorm_epsilon_ckv": 1e-5},
        "requires_grad_params": [],
    },

    # ===== Loss / Backward 类 =====
    "npu_cross_entropy_loss_backward": {
        # func: npu_cross_entropy_loss_backward(Tensor grad_loss, Tensor log_prob, Tensor target, ...)
        "input_gen": {
            "grad_loss": {"shape": [], "dtype": "float32"},
            "log_prob": {"shape": [4096, 8080], "dtype": "float32"},
            "target": {"shape": [4096], "dtype": "int64"},
        },
        "kwargs": {"reduction": "mean", "ignore_index": -100, "label_smoothing": 0.0},
        "requires_grad_params": [],
    },
    "npu_gather_sparse_index_backward": {
        # func: npu_gather_sparse_index_backward(Tensor grad, SymInt[] self_sizes, Tensor index)
        "input_gen": {
            "grad": {"shape": [961, 64], "dtype": "float32"},
            "index": {"shape": [961], "dtype": "int64"},
        },
        "kwargs": {"self_sizes": [1024, 64]},
        "requires_grad_params": [],
    },
    # ===== 其他 =====
    "obfuscation_calculate": {
        # func: obfuscation_calculate(Tensor fd, Tensor x, Tensor param, *, float obf_coefficient=1.0)
        # From op-plugin: fd=[35] int32, x=[1024,3584] bfloat16, param=[3584] int32
        "input_gen": {
            "fd": {"shape": [1], "dtype": "int32", "create_func": "full", "value_range": [35]},
            "x": {"shape": [64, 128], "dtype": "bfloat16"},
            "param": {"shape": [1], "dtype": "int32", "create_func": "full", "value_range": [128]},
        },
        "kwargs": {"obf_coefficient": 1.0},
        "requires_grad_params": [],
    },
    "obfuscation_finalize": {
        # func: obfuscation_finalize(Tensor fd_to_close) -> Tensor
        # fd_to_close needs at least 1D (select() cannot apply to 0-dim)
        "input_gen": {
            "fd_to_close": {"shape": [1], "dtype": "int32", "create_func": "full", "value_range": [35]},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # ===== 新增：从 op-plugin/test 提取的算子数据 =====

    # npu_batch_nms
    "npu_batch_nms": {
        "input_gen": {
            "self": {"shape": [8, 4, 1, 4], "dtype": "float32"},
            "scores": {"shape": [8, 4, 1], "dtype": "float32"},
        },
        "kwargs": {
            "score_threshold": 0.3,
            "iou_threshold": 0.5,
            "max_size_per_class": 4,
            "max_total_size": 4,
        },
        "requires_grad_params": [],
    },

    # npu_ciou_backward: atan_sub must be provided (from forward pass), trans=True means [4,N] layout
    "npu_ciou_backward": {
        # schema: (grad, bboxes, gtboxes, atan_sub?, trans, is_cross, mode)
        "input_gen": {
            "grad": {"shape": [6], "dtype": "float32", "create_func": "rand"},
            "bboxes": {"shape": [4, 6], "dtype": "float32", "create_func": "rand", "value_range": [0, 20]},
            "gtboxes": {"shape": [4, 6], "dtype": "float32", "create_func": "rand", "value_range": [0, 20]},
            "atan_sub": {"shape": [6], "dtype": "float32", "create_func": "rand", "value_range": [-1, 1], "pass_tensor": True},
        },
        "kwargs": {"trans": True, "is_cross": False, "mode": 0},
        "requires_grad_params": [],
    },

    # npu_lstm_cell_backward
    # npu_lstm_cell_backward: func(grady?, gradh?, gradc?, input, w_ih, w_hh, h, c,
    #   y_output, h_output, c_output, i, j, f, o, tanhc)
    # input_size=64, hidden_size=32, batch=32
    "npu_lstm_cell_backward": {
        "input_gen": {
            "grady":     {"shape": [32, 32], "dtype": "float16", "pass_tensor": True},
            "gradh":     {"shape": [32, 32], "dtype": "float16", "pass_tensor": True},
            "gradc":     {"shape": [32, 32], "dtype": "float16", "pass_tensor": True},
            "input":     {"shape": [32, 64], "dtype": "float16"},
            "w_ih":      {"shape": [128, 64], "dtype": "float16"},
            "w_hh":      {"shape": [128, 32], "dtype": "float16"},
            "h":         {"shape": [32, 32], "dtype": "float16"},
            "c":         {"shape": [32, 32], "dtype": "float16"},
            "y_output":  {"shape": [32, 32], "dtype": "float16"},
            "h_output":  {"shape": [32, 32], "dtype": "float16"},
            "c_output":  {"shape": [32, 32], "dtype": "float16"},
            "i":         {"shape": [32, 32], "dtype": "float16", "create_func": "rand"},
            "j":         {"shape": [32, 32], "dtype": "float16", "create_func": "rand"},
            "f":         {"shape": [32, 32], "dtype": "float16", "create_func": "rand"},
            "o":         {"shape": [32, 32], "dtype": "float16", "create_func": "rand"},
            "tanhc":     {"shape": [32, 32], "dtype": "float16", "create_func": "rand"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # npu_sign_bits_unpack
    # func: npu_sign_bits_unpack(Tensor input, int size, ScalarType dtype)
    # dtype must be torch.float32(6) or torch.float16(5)
    "npu_sign_bits_unpack": {
        "input_gen": {
            "input": {"shape": [32], "dtype": "uint8"},
        },
        "kwargs": {"size": 8, "dtype": 6},
        "requires_grad_params": [],
    },

    # npu_scaled_masked_softmax_backward
    "npu_scaled_masked_softmax_backward": {
        "input_gen": {
            "y_grad": {"shape": [16, 6, 128, 128], "dtype": "float16"},
            "y": {"shape": [16, 6, 128, 128], "dtype": "float16"},
            "x": {"shape": [16, 6, 128, 128], "dtype": "float16"},
            "mask": {"shape": [16, 6, 128, 128], "dtype": "bool"},
        },
        "kwargs": {"scale": 0.5, "fixed_triu_mask": False},
        "requires_grad_params": [],
    },

    # npu_ps_roi_pooling_backward
    # func: npu_ps_roi_pooling_backward(Tensor output_grad, Tensor rois, float spatial_scale,
    #   int group_size, int output_dim, SymInt[] input_size)
    "npu_ps_roi_pooling_backward": {
        # rois must be at least 3D: [batch, num_rois, 5]
        "input_gen": {
            "output_grad": {"shape": [2, 2, 2, 2], "dtype": "float16"},
            "rois": {"shape": [2, 1, 5], "dtype": "float16", "create_func": "full", "value_range": [1]},
        },
        "kwargs": {"spatial_scale": 1.0, "group_size": 2, "output_dim": 2, "input_size": [2, 8, 7, 7]},
        "requires_grad_params": [],
    },

    # npu_yolo_boxes_encode
    # func: npu_yolo_boxes_encode(Tensor self, Tensor gt_bboxes, Tensor stride, bool performance_mode=False) -> Tensor
    "npu_yolo_boxes_encode": {
        "input_gen": {
            "self": {"shape": [2, 4], "dtype": "float32"},
            "gt_bboxes": {"shape": [2, 4], "dtype": "float32"},
            "stride": {"shape": [2], "dtype": "int32"},
        },
        "kwargs": {"performance_mode": False},
        "requires_grad_params": [],
    },

    # npu_rotated_iou
    "npu_rotated_iou": {
        "input_gen": {
            "self": {"shape": [4, 2, 5], "dtype": "float32"},
            "query_boxes": {"shape": [4, 3, 5], "dtype": "float32"},
        },
        "kwargs": {"trans": False, "mode": 0, "is_cross": True,
                   "v_threshold": 0.0, "e_threshold": 0.0},
        "requires_grad_params": [],
    },

    # npu_mla_prolog_v2 (requires int8/bfloat16, complex attention)
    "npu_mla_prolog_v2": {
        "input_gen": {
            "token_x":          {"shape": [2, 1, 7168], "dtype": "int8"},
            "weight_dq":        {"shape": [7168, 1536], "dtype": "int8"},
            "weight_uq_qr":     {"shape": [1536, 6144], "dtype": "int8"},
            "weight_uk":        {"shape": [32, 128, 512], "dtype": "bfloat16"},
            "weight_dkv_kr":    {"shape": [7168, 576], "dtype": "int8"},
            "rmsnorm_gamma_cq": {"shape": [1536], "dtype": "bfloat16", "create_func": "rand"},
            "rmsnorm_gamma_ckv": {"shape": [512], "dtype": "bfloat16", "create_func": "rand"},
            "rope_sin":         {"shape": [2, 1, 64], "dtype": "bfloat16", "create_func": "rand"},
            "rope_cos":         {"shape": [2, 1, 64], "dtype": "bfloat16", "create_func": "rand"},
            "cache_index":      {"shape": [2, 1], "dtype": "int64", "value_range": [0, 127]},
            "kv_cache":         {"shape": [96, 128, 1, 512], "dtype": "int8"},
            "kr_cache":         {"shape": [96, 128, 1, 64], "dtype": "bfloat16"},
        },
        "kwargs": {
            "dequant_scale_x": None, "dequant_scale_w_dq": None,
            "dequant_scale_w_uq_qr": None, "dequant_scale_w_dkv_kr": None,
            "quant_scale_ckv": None, "quant_scale_ckr": None,
            "smooth_scales_cq": None,
            "rmsnorm_epsilon_cq": 1e-5, "rmsnorm_epsilon_ckv": 1e-5,
            "cache_mode": "PA_BSND",
        },
        "requires_grad_params": [],
    },

    # npu_mla_prolog_v3 (requires int8/bfloat16, complex attention)
    "npu_mla_prolog_v3": {
        "input_gen": {
            "token_x":          {"shape": [2, 1, 7168], "dtype": "int8"},
            "weight_dq":        {"shape": [7168, 1536], "dtype": "int8"},
            "weight_uq_qr":     {"shape": [1536, 6144], "dtype": "int8"},
            "weight_uk":        {"shape": [32, 128, 512], "dtype": "bfloat16"},
            "weight_dkv_kr":    {"shape": [7168, 576], "dtype": "int8"},
            "rmsnorm_gamma_cq": {"shape": [1536], "dtype": "bfloat16", "create_func": "rand"},
            "rmsnorm_gamma_ckv": {"shape": [512], "dtype": "bfloat16", "create_func": "rand"},
            "rope_sin":         {"shape": [2, 1, 64], "dtype": "bfloat16", "create_func": "rand"},
            "rope_cos":         {"shape": [2, 1, 64], "dtype": "bfloat16", "create_func": "rand"},
            "kv_cache":         {"shape": [96, 128, 1, 512], "dtype": "int8"},
            "kr_cache":         {"shape": [96, 128, 1, 64], "dtype": "bfloat16"},
            "cache_index":      {"shape": [2, 1], "dtype": "int64", "value_range": [0, 127]},
        },
        "kwargs": {
            "dequant_scale_x": None, "dequant_scale_w_dq": None,
            "dequant_scale_w_uq_qr": None, "dequant_scale_w_dkv_kr": None,
            "quant_scale_ckv": None, "smooth_scales_cq": None,
            "rmsnorm_epsilon_cq": 1e-5, "rmsnorm_epsilon_ckv": 1e-5,
            "cache_mode": "PA_BSND",
            "query_norm_flag": True, "weight_quant_mode": 2,
            "kv_cache_quant_mode": 1, "query_quant_mode": 1,
            "ckvkr_repo_mode": 0, "quant_scale_repo_mode": 0,
            "tile_size": 128, "k_nope_clip_alpha": None,
            "qc_qr_scale": 10.0, "kc_scale": 10.0,
        },
        "requires_grad_params": [],
    },

    # npu_mla_prolog_v3_functional (same as v3)
    "npu_mla_prolog_v3_functional": {
        "input_gen": {
            "token_x":          {"shape": [2, 1, 7168], "dtype": "int8"},
            "weight_dq":        {"shape": [7168, 1536], "dtype": "int8"},
            "weight_uq_qr":     {"shape": [1536, 6144], "dtype": "int8"},
            "weight_uk":        {"shape": [32, 128, 512], "dtype": "bfloat16"},
            "weight_dkv_kr":    {"shape": [7168, 576], "dtype": "int8"},
            "rmsnorm_gamma_cq": {"shape": [1536], "dtype": "bfloat16", "create_func": "rand"},
            "rmsnorm_gamma_ckv": {"shape": [512], "dtype": "bfloat16", "create_func": "rand"},
            "rope_sin":         {"shape": [2, 1, 64], "dtype": "bfloat16", "create_func": "rand"},
            "rope_cos":         {"shape": [2, 1, 64], "dtype": "bfloat16", "create_func": "rand"},
            "kv_cache":         {"shape": [96, 128, 1, 512], "dtype": "int8"},
            "kr_cache":         {"shape": [96, 128, 1, 64], "dtype": "bfloat16"},
            "cache_index":      {"shape": [2, 1], "dtype": "int64", "value_range": [0, 127]},
        },
        "kwargs": {
            "dequant_scale_x": None, "dequant_scale_w_dq": None,
            "dequant_scale_w_uq_qr": None, "dequant_scale_w_dkv_kr": None,
            "quant_scale_ckv": None, "smooth_scales_cq": None,
            "rmsnorm_epsilon_cq": 1e-5, "rmsnorm_epsilon_ckv": 1e-5,
            "cache_mode": "PA_BSND",
            "query_norm_flag": True, "weight_quant_mode": 2,
            "kv_cache_quant_mode": 1, "query_quant_mode": 1,
            "ckvkr_repo_mode": 0, "quant_scale_repo_mode": 0,
            "tile_size": 128, "k_nope_clip_alpha": None,
            "qc_qr_scale": 10.0, "kc_scale": 10.0,
        },
        "requires_grad_params": [],
    },

    # npu_multi_head_attention_backward
    "npu_multi_head_attention_backward": {
        "input_gen": {
            "query":           {"shape": [512, 1024], "dtype": "float16"},
            "key":             {"shape": [512, 1024], "dtype": "float16"},
            "value":           {"shape": [512, 1024], "dtype": "float16"},
            "query_weight":    {"shape": [1024, 1024], "dtype": "float16"},
            "key_weight":      {"shape": [1024, 1024], "dtype": "float16"},
            "value_weight":    {"shape": [1024, 1024], "dtype": "float16"},
            "out_proj_weight": {"shape": [1024, 1024], "dtype": "float16"},
            "query_bias":      {"shape": [1024], "dtype": "float16"},
            "key_bias":        {"shape": [1024], "dtype": "float16"},
            "value_bias":      {"shape": [1024], "dtype": "float16"},
            "out_proj_bias":   {"shape": [1024], "dtype": "float16"},
            "grad_output":     {"shape": [512, 1024], "dtype": "float16"},
        },
        "kwargs": {
            "attn_head_num": 16, "attn_dim_per_head": 64,
            "src_len": 64, "tgt_len": 64,
            "dropout_prob": 0.0, "softmax_use_float": True,
        },
        "requires_grad_params": [],
    },

    # _dropout_with_byte_mask_backward
    "_dropout_with_byte_mask_backward": {
        "input_gen": {
            "grad_output": {"shape": [4, 4], "dtype": "float16"},
            "mask": {"shape": [4, 4], "dtype": "uint8"},
        },
        "kwargs": {"p": 0.2},
        "requires_grad_params": [],
    },

    # _npu_index_add
    "_npu_index_add": {
        "input_gen": {
            "self": {"shape": [5, 3], "dtype": "float32"},
            "index": {"shape": [3], "dtype": "int32", "value_range": [0, 4]},
            "source": {"shape": [3, 3], "dtype": "float32"},
        },
        "kwargs": {"dim": 0},
        "requires_grad_params": [],
    },

    # npu_nsa_compress_attention
    "npu_nsa_compress_attention": {
        "input_gen": {
            "query": {"shape": [2633, 7, 8], "dtype": "float16"},
            "key": {"shape": [4072, 7, 8], "dtype": "float16"},
            "value": {"shape": [4072, 7, 7], "dtype": "float16"},
            "topk_mask": {"shape": [1384, 567], "dtype": "uint8"},
            "atten_mask": {"shape": [1384, 2266], "dtype": "uint8"},
        },
        "kwargs": {
            "scale_value": 0.3, "head_num": 7,
            "compress_block_size": 32, "compress_stride": 16,
            "select_block_size": 64, "select_block_count": 16,
            "actual_seq_qlen": [1384, 2633],
            "actual_cmp_seq_kvlen": [2266, 4072],
            "actual_sel_seq_kvlen": [567, 1019],
        },
        "requires_grad_params": [],
    },

    # npu_nsa_compress_attention_infer
    "npu_nsa_compress_attention_infer": {
        "input_gen": {
            "query": {"shape": [1, 32, 65], "dtype": "float16"},
            "key": {"shape": [25, 48, 65], "dtype": "float16"},
            "value": {"shape": [25, 48, 18], "dtype": "float16"},
            "block_table": {"shape": [1, 25], "dtype": "int32"},
        },
        "kwargs": {
            "scale_value": 0.01, "head_num": 32,
            "key_value_head_num": 1, "select_block_size": 32,
            "select_block_count": 397, "page_block_size": 48,
            "compress_block_size": 32, "compress_stride": 16,
            "layout": "TND",
            "actual_cmp_seq_kvlen": [1180],
        },
        "requires_grad_params": [],
    },

    # npu_scatter_pa_cache
    "npu_scatter_pa_cache": {
        "input_gen": {
            "key": {"shape": [256, 16, 16], "dtype": "float32"},
            "key_cache": {"shape": [16, 16, 16, 16], "dtype": "float32"},
            "slot_mapping": {"shape": [256], "dtype": "int32"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # ===== 新增：根据隔离测试报错推导的数据 =====

    # npu_deformable_conv2d: input has to be more than 4D
    "npu_deformable_conv2d": {
        # From op-plugin test: x[1,32,32,32] w[32,32,5,5] offset[1,75,32,32] ksize=[5,5] stride=[1,1,1,1] pad=[2,2,2,2]
        "input_gen": {
            "input":  {"shape": [1, 32, 32, 32], "dtype": "float32", "value_range": [0, 10]},
            "weight": {"shape": [32, 32, 5, 5], "dtype": "float32", "value_range": [0, 10]},
            "offset": {"shape": [1, 75, 32, 32], "dtype": "float32", "value_range": [0, 10]},
        },
        "kwargs": {"kernel_size": [5, 5], "stride": [1, 1, 1, 1], "padding": [2, 2, 2, 2], "dilation": [1, 1, 1, 1], "groups": 1, "deformable_groups": 1, "modulated": True},
        "requires_grad_params": [],
    },

    # npu_convert_weight_to_int4pack: expected scalar type Int but found Float
    "npu_convert_weight_to_int4pack": {
        "input_gen": {
            "weight": {"shape": [64, 64], "dtype": "int32"},
        },
        "kwargs": {"inner_k_tiles": 0},
        "requires_grad_params": [],
    },

    # npu_dequant_rope_quant_kvcache: x dtype should be Int32
    "npu_dequant_rope_quant_kvcache": {
        "input_gen": {
            "x":       {"shape": [1, 32, 128], "dtype": "float16"},
            "cos":     {"shape": [1, 1, 128],  "dtype": "float16", "create_func": "rand"},
            "sin":     {"shape": [1, 1, 128],  "dtype": "float16", "create_func": "rand"},
            "k_cache": {"shape": [16, 1, 32, 128], "dtype": "int8"},
            "v_cache": {"shape": [16, 1, 32, 128], "dtype": "int8"},
            "indices": {"shape": [1], "dtype": "int32", "value_range": [0, 15]},
            "scale_k": {"shape": [1], "dtype": "float32", "create_func": "rand"},
            "scale_v": {"shape": [1], "dtype": "float32", "create_func": "rand"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # npu_random_choice_with_mask: input.dtype should be bool
    "npu_random_choice_with_mask": {
        "input_gen": {
            "x": {"shape": [4, 16], "dtype": "bool"},
        },
        "kwargs": {"count": 256, "seed": 0, "seed2": 0},
        "requires_grad_params": [],
    },

    # npu_layernorm_grad: normalized_shape=[0] wrong
    "npu_layernorm_grad": {
        "input_gen": {
            "grad_out": {"shape": [4, 16], "dtype": "float32"},
            "input":    {"shape": [4, 16], "dtype": "float32"},
            "mean":     {"shape": [4, 1],  "dtype": "float32"},
            "rstd":     {"shape": [4, 1],  "dtype": "float32"},
        },
        "kwargs": {"normalized_shape": [16]},
        "requires_grad_params": [],
    },

    # npu_giou_backward: requires trans=True, is_cross=False, mode=0
    "npu_giou_backward": {
        "input_gen": {
            "grad":    {"shape": [4],    "dtype": "float32"},
            "bboxes":  {"shape": [4, 4], "dtype": "float32"},
            "gtboxes": {"shape": [4, 4], "dtype": "float32"},
        },
        "kwargs": {"trans": True, "is_cross": False, "mode": 0},
        "requires_grad_params": [],
    },

    # npu_kv_rmsnorm_rope_cache: 4D tensor expected for kv
    "npu_kv_rmsnorm_rope_cache": {
        # From test: kv[B,S,head_num_kv,head_dim], gamma[head_dim_kv]
        # k_cache/ckv_cache are PagedAttention caches [num_blocks, block_size, num_heads, head_dim]
        "input_gen": {
            "kv":       {"shape": [64, 1, 1, 576],    "dtype": "bfloat16", "create_func": "rand"},
            "gamma":    {"shape": [512],               "dtype": "bfloat16", "create_func": "rand"},
            "cos":      {"shape": [64, 1, 1, 64],     "dtype": "bfloat16", "create_func": "rand"},
            "sin":      {"shape": [64, 1, 1, 64],     "dtype": "bfloat16", "create_func": "rand"},
            "index":    {"shape": [64],                "dtype": "int64", "value_range": [0, 127]},
            "k_cache":  {"shape": [576, 128, 1, 64],  "dtype": "bfloat16"},
            "ckv_cache":{"shape": [576, 128, 1, 512], "dtype": "bfloat16"},
        },
        "kwargs": {"cache_mode": "PA_BNSD", "epsilon": 1e-5, "is_output_kv": False},
        "requires_grad_params": [],
    },

    # npu_kv_rmsnorm_rope_cache_v2: 4D tensor expected for kv
    "npu_kv_rmsnorm_rope_cache_v2": {
        "input_gen": {
            "kv":       {"shape": [64, 1, 1, 576],    "dtype": "bfloat16", "create_func": "rand"},
            "gamma":    {"shape": [512],               "dtype": "bfloat16", "create_func": "rand"},
            "cos":      {"shape": [64, 1, 1, 64],     "dtype": "bfloat16", "create_func": "rand"},
            "sin":      {"shape": [64, 1, 1, 64],     "dtype": "bfloat16", "create_func": "rand"},
            "index":    {"shape": [64],                "dtype": "int64", "value_range": [0, 127]},
            "k_cache":  {"shape": [576, 128, 1, 64],  "dtype": "bfloat16"},
            "ckv_cache":{"shape": [576, 128, 1, 512], "dtype": "bfloat16"},
        },
        "kwargs": {"cache_mode": "PA_BNSD", "epsilon": 1e-5, "is_output_kv": False},
        "requires_grad_params": [],
    },

    # npu_kv_rmsnorm_rope_cache_v2_functional: 4D tensor expected for kv
    "npu_kv_rmsnorm_rope_cache_v2_functional": {
        "input_gen": {
            "kv":       {"shape": [64, 1, 1, 576],    "dtype": "bfloat16", "create_func": "rand"},
            "gamma":    {"shape": [512],               "dtype": "bfloat16", "create_func": "rand"},
            "cos":      {"shape": [64, 1, 1, 64],     "dtype": "bfloat16", "create_func": "rand"},
            "sin":      {"shape": [64, 1, 1, 64],     "dtype": "bfloat16", "create_func": "rand"},
            "index":    {"shape": [64],                "dtype": "int64", "value_range": [0, 127]},
            "k_cache":  {"shape": [576, 128, 1, 64],  "dtype": "bfloat16"},
            "ckv_cache":{"shape": [576, 128, 1, 512], "dtype": "bfloat16"},
        },
        "kwargs": {"cache_mode": "PA_BNSD", "epsilon": 1e-5, "is_output_kv": False},
        "requires_grad_params": [],
    },

    # npu_moe_token_unpermute_grad: sorted_indices should be 1D
    "npu_moe_token_unpermute_grad": {
        "input_gen": {
            "permuted_tokens":       {"shape": [16, 64], "dtype": "float16"},
            "grad_unpermuted_tokens": {"shape": [16, 64], "dtype": "float16"},
            "sorted_indices":        {"shape": [16],     "dtype": "int32", "create_func": "randperm"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # npu_rotated_overlaps: boxes dim should be 3
    "npu_rotated_overlaps": {
        "input_gen": {
            "self":        {"shape": [1, 4, 5], "dtype": "float32"},
            "query_boxes": {"shape": [1, 4, 5], "dtype": "float32"},
        },
        "kwargs": {"trans": False},
        "requires_grad_params": [],
    },

    # npu_sign_bits_pack: input must be 1D
    "npu_sign_bits_pack": {
        "input_gen": {
            "self": {"shape": [256], "dtype": "float32"},
        },
        "kwargs": {"size": 32},
        "requires_grad_params": [],
    },

    # npu_transpose_batchmatmul: input/weight dim must be 3
    "npu_transpose_batchmatmul": {
        # x1[M, Batch, K], x2[Batch, K, N], from test: (32,32,512), (32,512,128)
        "input_gen": {
            "input":  {"shape": [32, 32, 512], "dtype": "float16"},
            "weight": {"shape": [32, 512, 128], "dtype": "float16"},
        },
        "kwargs": {"scale": None, "perm_x1": [1, 0, 2], "perm_x2": [0, 1, 2], "perm_y": [1, 0, 2]},
        "requires_grad_params": [],
    },

    # npu_recurrent_gated_delta_rule: beta must not be null
    "npu_recurrent_gated_delta_rule": {
        "input_gen": {
            "query": {"shape": [1, 4, 64], "dtype": "float32"},
            "key":   {"shape": [1, 4, 64], "dtype": "float32"},
            "value": {"shape": [1, 4, 64], "dtype": "float32"},
            "state": {"shape": [1, 4, 64, 64], "dtype": "float32"},
            "beta":  {"shape": [1, 4, 64], "dtype": "float32"},
        },
        "kwargs": {"scale": 0.125},
        "requires_grad_params": [],
    },

    # npu_recurrent_gated_delta_rule_functional: beta must not be null
    "npu_recurrent_gated_delta_rule_functional": {
        "input_gen": {
            "query": {"shape": [1, 4, 64], "dtype": "float32"},
            "key":   {"shape": [1, 4, 64], "dtype": "float32"},
            "value": {"shape": [1, 4, 64], "dtype": "float32"},
            "state": {"shape": [1, 4, 64, 64], "dtype": "float32"},
            "beta":  {"shape": [1, 4, 64], "dtype": "float32"},
        },
        "kwargs": {"scale": 0.125},
        "requires_grad_params": [],
    },

    # npu_rope_quant_kvcache: 4D tensor expected for cache
    "npu_rope_quant_kvcache": {
        # From test: x[1,1,384](=128*3 for q+k+v split), cos/sin[1,1,1,128]
        # k_cache/v_cache int8 [max_seq, 1, num_heads, head_dim]
        "input_gen": {
            "x":       {"shape": [1, 1, 384],     "dtype": "bfloat16"},
            "cos":     {"shape": [1, 1, 1, 128],  "dtype": "bfloat16", "create_func": "rand"},
            "sin":     {"shape": [1, 1, 1, 128],  "dtype": "bfloat16", "create_func": "rand"},
            "k_cache": {"shape": [1, 2, 1, 128],  "dtype": "int8"},
            "v_cache": {"shape": [1, 2, 1, 128],  "dtype": "int8"},
            "indices": {"shape": [1],             "dtype": "int32", "value_range": [0, 1]},
            "scale_k": {"shape": [128],           "dtype": "float32", "create_func": "rand"},
            "scale_v": {"shape": [128],           "dtype": "float32", "create_func": "rand"},
        },
        "kwargs": {"size_splits": [128, 128, 128], "quant_mode": 0},
        "requires_grad_params": [],
    },

    # npu_grouped_dynamic_mx_quant: Group_index dimNum should be 1
    "npu_grouped_dynamic_mx_quant": {
        "input_gen": {
            "x":           {"shape": [64, 64], "dtype": "float16"},
            "group_index": {"shape": [2],      "dtype": "int64"},
        },
        "kwargs": {"round_mode": "rint", "dst_type": 23, "blocksize": 32},
        "requires_grad_params": [],
    },

    # npu_matmul_all_to_all: K-axis mismatch (x1_k=16 vs x2_k=4)
    "npu_matmul_all_to_all": {
        "input_gen": {
            "x1": {"shape": [4, 16], "dtype": "float16"},
            "x2": {"shape": [16, 4], "dtype": "float16"},
        },
        "kwargs": {"hcom": "hccl_world_group", "world_size": 1},
        "requires_grad_params": [],
    },

    # npu_mm_all_reduce_base: K of x1 and x2 should be same
    "npu_mm_all_reduce_base": {
        "input_gen": {
            "x1": {"shape": [4, 16], "dtype": "float16"},
            "x2": {"shape": [16, 4], "dtype": "float16"},
        },
        "kwargs": {"hcom": "hccl_world_group", "reduce_op": "sum"},
        "requires_grad_params": [],
    },

    # npu_softmax_cross_entropy_with_logits_backward: grad is [batch], self/labels [batch, classes]
    "npu_softmax_cross_entropy_with_logits_backward": {
        "input_gen": {
            "grad":   {"shape": [4], "dtype": "float32"},
            "self":   {"shape": [4, 16], "dtype": "float32"},
            "labels": {"shape": [4, 16], "dtype": "float32"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # npu_ffn_worker_batching: schedule_context should be int8 (1024-dim)
    "npu_ffn_worker_batching": {
        "input_gen": {
            "schedule_context": {"shape": [1024], "dtype": "int8"},
        },
        "kwargs": {"expert_num": 8, "max_out_shape": [8, 64, 1, 1]},
        "requires_grad_params": [],
    },

    # npu_quant_matmul_all_to_all: K-axis mismatch
    "npu_quant_matmul_all_to_all": {
        "input_gen": {
            "x1": {"shape": [4, 16], "dtype": "int8"},
            "x2": {"shape": [16, 4], "dtype": "int8"},
        },
        "kwargs": {"hcom": "hccl_world_group", "world_size": 1},
        "requires_grad_params": [],
    },

    # ===== 以下为第三批修复的 enabled 算子 =====

    # fused_cross_entropy_loss_with_max_sum: logitsMax must be 1D and DT_FLOAT (not float16)
    "fused_cross_entropy_loss_with_max_sum": {
        "input_gen": {
            "logits_max":      {"shape": [4], "dtype": "float32"},
            "sum_exp_logits":  {"shape": [4], "dtype": "float32"},
            "predicted_logits": {"shape": [4], "dtype": "float32"},
        },
        "kwargs": {"label_smoothing": 0.0},
        "requires_grad_params": [],
    },

    # npu_add_rms_norm_cast: needs DT_FLOAT16 or DT_BFLOAT16
    "npu_add_rms_norm_cast": {
        "input_gen": {
            "x1":    {"shape": [4, 16], "dtype": "float16"},
            "x2":    {"shape": [4, 16], "dtype": "float16"},
            "gamma": {"shape": [16],    "dtype": "float16"},
        },
        "kwargs": {"epsilon": 1e-6},
        "requires_grad_params": [],
    },

    # npu_attention_update: lse[0] must equal local_out first dim
    "npu_attention_update": {
        "input_gen": {
            "lse":       {"tensor_list": [[4], [4]], "dtype": "float32"},
            "local_out": {"tensor_list": [[4, 16], [4, 16]], "dtype": "float32"},
        },
        "kwargs": {"update_type": 0},
        "requires_grad_params": [],
    },

    # npu_cross_entropy_loss: target must be DT_INT64
    "npu_cross_entropy_loss": {
        "input_gen": {
            "input":  {"shape": [4, 16], "dtype": "float32"},
            "target": {"shape": [4],     "dtype": "int64"},
        },
        "kwargs": {"reduction": "mean", "ignore_index": -100, "label_smoothing": 0.0,
                   "lse_square_scale_for_zloss": 0.0, "return_zloss": False},
        "requires_grad_params": [],
    },

    # npu_dropout_backward: mask must be DT_UINT8
    "npu_dropout_backward": {
        "input_gen": {
            "grad_output": {"shape": [4, 16], "dtype": "float32"},
            "mask":        {"shape": [4, 16], "dtype": "uint8"},
        },
        "kwargs": {"p": 0.5},
        "requires_grad_params": [],
    },

    # npu_gather_backward: self_size must match grad/index dims
    "npu_gather_backward": {
        "input_gen": {
            "grad":  {"shape": [4, 16], "dtype": "float16"},
            "index": {"shape": [4, 16], "dtype": "int64"},
        },
        "kwargs": {"self_size": [10, 16], "dim": 0, "sparse_grad": False},
        "requires_grad_params": [],
    },

    # npu_linear_backward: grad must be [batch, out_features], weight [out_features, in_features]
    "npu_linear_backward": {
        "input_gen": {
            "grad":   {"shape": [4, 32], "dtype": "float32"},
            "input":  {"shape": [4, 16], "dtype": "float32"},
            "weight": {"shape": [32, 16], "dtype": "float32"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # npu_moe_compute_expert_tokens: sorted_expert must be DT_INT32
    "npu_moe_compute_expert_tokens": {
        "input_gen": {
            "sorted_expert_for_source_row": {"shape": [16], "dtype": "int32"},
        },
        "kwargs": {"num_expert": 4},
        "requires_grad_params": [],
    },

    # npu_nsa_compress_infer: needs DT_FLOAT16 or DT_BFLOAT16
    "npu_nsa_compress_infer": {
        "input_gen": {
            "input":       {"shape": [1, 4, 16], "dtype": "float16"},
            "weight":      {"shape": [16, 16],   "dtype": "float16"},
            "slot_mapping": {"shape": [4],       "dtype": "int32"},
            "cache":       {"shape": [4, 4, 16], "dtype": "float16"},
        },
        "kwargs": {"compress_block_size": 4, "compress_stride": 2, "page_block_size": 4},
        "requires_grad_params": [],
    },

    # npu_quantize: dtype must be Int8/UInt8/Int32/Float8
    "npu_quantize": {
        "input_gen": {
            "self":   {"shape": [4, 16], "dtype": "float32"},
            "scales": {"shape": [16],    "dtype": "float32", "create_func": "rand"},
        },
        "kwargs": {"dtype": 1, "axis": 1, "div_mode": True},
        "requires_grad_params": [],
    },

    # ===== 第四批修复：dtype_wrong_161002 =====

    # npu_interleave_rope: layout [batch, numHead, seq, dim]; cos/sin numHead=1
    "npu_interleave_rope": {
        "input_gen": {
            "x":   {"shape": [2, 4, 128, 64], "dtype": "float16"},
            "cos": {"shape": [2, 1, 128, 64], "dtype": "float16", "create_func": "rand"},
            "sin": {"shape": [2, 1, 128, 64], "dtype": "float16", "create_func": "rand"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # npu_mrope: positions must be int64, query/key/cos_sin_cache float16
    "npu_mrope": {
        "input_gen": {
            "positions":      {"shape": [8],        "dtype": "int64"},
            "query":          {"shape": [8, 1024],  "dtype": "float16"},
            "key":            {"shape": [8, 1024],  "dtype": "float16"},
            "cos_sin_cache":  {"shape": [128, 128], "dtype": "float16", "create_func": "rand"},
        },
        "kwargs": {"head_size": 128, "mrope_section": [0, 0, 0], "rotary_mode": "half"},
        "requires_grad_params": [],
    },

    # npu_moe_token_permute_grad: tokens/grad bf16/fp16, sorted_indices int32
    "npu_moe_token_permute_grad": {
        "input_gen": {
            "tokens":                {"shape": [128, 256], "dtype": "float16"},
            "grad_permuted_tokens":  {"shape": [512, 256], "dtype": "float16"},
            "indices":               {"shape": [128, 4],   "dtype": "int64"},
            "sorted_indices":        {"shape": [512],      "dtype": "int32", "value_range": [0, 127]},
        },
        "kwargs": {"padded_mode": False},
        "requires_grad_params": [],
    },

    # npu_nsa_compress_grad: all inputs float16
    "npu_nsa_compress_grad": {
        "input_gen": {
            "grad":   {"shape": [1, 128, 192], "dtype": "float16"},
            "input":  {"shape": [49, 128, 192], "dtype": "float16"},
            "weight": {"shape": [32, 128],      "dtype": "float16"},
        },
        "kwargs": {
            "actual_seq_len": [0, 5, 49],
            "compress_block_size": 32,
            "compress_stride": 16,
        },
        "requires_grad_params": [],
    },

    # repeat_interleave_backward_tensor: repeats must be int32
    "repeat_interleave_backward_tensor": {
        "input_gen": {
            "grad":    {"shape": [12, 16], "dtype": "float32"},
            "self":    {"shape": [4, 16],  "dtype": "float32"},
            "repeats": {"shape": [4],      "dtype": "int32"},
        },
        "kwargs": {"dim": 0},
        "requires_grad_params": [],
    },

    # fused_linear_online_max_sum: input must be float16/bfloat16
    "fused_linear_online_max_sum": {
        "input_gen": {
            "input":  {"shape": [4, 64],   "dtype": "float16"},
            "weight": {"shape": [128, 64], "dtype": "float16"},
            "target": {"shape": [4],       "dtype": "int64"},
        },
        "kwargs": {"vocab_start_index": 0, "vocab_end_index": 128, "return_logits": False},
        "requires_grad_params": [],
    },

    # npu_moe_token_unpermute_with_routing_map: sorted_indices must be int32
    # func: (Tensor permuted_tokens, Tensor sorted_indices, int[] restore_shape, *, Tensor? probs=None, Tensor? routing_map=None, bool drop_and_pad=False)
    "npu_moe_token_unpermute_with_routing_map": {
        "input_gen": {
            "permuted_tokens": {"shape": [32, 64],  "dtype": "float16"},
            "sorted_indices":  {"shape": [32],       "dtype": "int32", "create_func": "randperm"},
        },
        "kwargs": {"restore_shape": [8, 64], "probs": None, "routing_map": None, "drop_and_pad": False},
        "requires_grad_params": [],
    },

    # _npu_moe_token_unpermute_with_routing_map: sorted_indices must be int32
    # func: (Tensor permuted_tokens, Tensor sorted_indices, int[] restore_shape, *, Tensor? probs=None, Tensor? routing_map=None, bool drop_and_pad=False)
    "_npu_moe_token_unpermute_with_routing_map": {
        "input_gen": {
            "permuted_tokens": {"shape": [32, 64],  "dtype": "float16"},
            "sorted_indices":  {"shape": [32],       "dtype": "int32", "create_func": "randperm"},
        },
        "kwargs": {"restore_shape": [8, 64], "probs": None, "routing_map": None, "drop_and_pad": False},
        "requires_grad_params": [],
    },

    # npu_moe_re_routing: tokens fp16, expertTokenNumPerRank int32
    "npu_moe_re_routing": {
        "input_gen": {
            "tokens":                    {"shape": [128, 256], "dtype": "float16"},
            "expert_token_num_per_rank": {"shape": [4, 8],    "dtype": "int32", "create_func": "full", "value_range": [4]},
        },
        "kwargs": {"expert_token_num_type": 1, "idx_type": 0},
        "requires_grad_params": [],
    },

    # npu_moe_token_unpermute_with_routing_map_grad: outIndex/tokenId int32, tokens fp16
    "npu_moe_token_unpermute_with_routing_map_grad": {
        "input_gen": {
            "unpermuted_tokens_grad": {"shape": [8, 64],  "dtype": "float16", "create_func": "rand"},
            "out_index":              {"shape": [32],      "dtype": "int32", "value_range": [0, 7]},
            "permuted_token_id":      {"shape": [32],      "dtype": "int32", "value_range": [0, 31]},
            "routing_map":            {"shape": [8, 4],    "dtype": "bool", "pass_tensor": True},
            "permuted_tokens":        {"shape": [32, 64],  "dtype": "float16", "create_func": "rand", "pass_tensor": True},
            "probs":                  {"shape": [8, 4],    "dtype": "float16", "create_func": "rand", "pass_tensor": True},
        },
        "kwargs": {"drop_and_pad": False, "restore_shape": [8, 64]},
        "requires_grad_params": [],
    },

    # attention_worker_scheduler: input must be 1D (1024) int8
    "attention_worker_scheduler": {
        "input_gen": {
            "self": {"shape": [1024], "dtype": "int8"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # ffn_worker_scheduler: input must be 1D (1024) int8
    "ffn_worker_scheduler": {
        "input_gen": {
            "self": {"shape": [1024], "dtype": "int8"},
        },
        "kwargs": {"sync_group_size": 1, "execute_mode": 0},
        "requires_grad_params": [],
    },

    # _npu_silent_check: all tensors should be 1D
    # func: _npu_silent_check(Tensor(a!) input_grad, Tensor val, Tensor(b!) pre_val, Tensor(c!) min_val, Tensor(d!) max_val, Tensor val_counter, ...)
    "_npu_silent_check": {
        "input_gen": {
            "input_grad":  {"shape": [16], "dtype": "float32"},
            "val":         {"shape": [16], "dtype": "float32"},
            "pre_val":     {"shape": [16], "dtype": "float32"},
            "min_val":     {"shape": [16], "dtype": "float32", "create_func": "full", "value_range": [-100]},
            "max_val":     {"shape": [16], "dtype": "float32", "create_func": "full", "value_range": [100]},
            "val_counter": {"shape": [16], "dtype": "float32", "create_func": "full", "value_range": [0]},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # _npu_silent_check_v2: step must be int64
    "_npu_silent_check_v2": {
        # func: _npu_silent_check_v2(Tensor val, Tensor input_grad, Tensor sfda, Tensor step, ...)
        # val must be 0-dim (scalar), sfda must be 1-dim
        "input_gen": {
            "val":        {"shape": [], "dtype": "float32"},
            "input_grad": {"shape": [], "dtype": "float32"},
            "sfda":       {"shape": [1],     "dtype": "float32"},
            "step":       {"shape": [1],     "dtype": "int64"},
        },
        "kwargs": {
            "c_min_steps": 100, "c_thresh_l1": 1000.0, "c_coeff_l1": 1.0,
            "c_thresh_l2": 100.0, "c_coeff_l2": 1.0, "npu_asd_detect": 0,
        },
        "requires_grad_params": [],
    },

    # _npu_silent_check_v3: step must be int64
    "_npu_silent_check_v3": {
        # func: _npu_silent_check_v3(Tensor val, Tensor input_grad, Tensor step, Tensor max, Tensor avg, ...)
        "input_gen": {
            "val":        {"shape": [16], "dtype": "float32"},
            "input_grad": {"shape": [16], "dtype": "float32"},
            "step":       {"shape": [1],     "dtype": "int64", "create_func": "full", "value_range": [0]},
            "max":        {"shape": [1],     "dtype": "float32", "create_func": "full", "value_range": [0]},
            "avg":        {"shape": [1],     "dtype": "float32", "create_func": "full", "value_range": [0]},
        },
        "kwargs": {
            "c_thresh_l1": 1000.0, "c_thresh_l2": 100.0, "betal": 0.99, "npu_asd_detect": 0,
        },
        "requires_grad_params": [],
    },

    # npu_nms_v4: boxes [N,4], scores [N], iou/scores_threshold are 0-dim tensors
    "npu_nms_v4": {
        # func: npu_nms_v4(Tensor self, Tensor scores, Scalar max_output_size, Tensor iou_threshold, Tensor scores_threshold, ...)
        "input_gen": {
            "self":              {"shape": [100, 4], "dtype": "float32", "value_range": [0, 100]},
            "scores":            {"shape": [100],    "dtype": "float32", "create_func": "rand"},
            "iou_threshold":     {"shape": [],       "dtype": "float32", "create_func": "full", "value_range": [0.5, 0.5]},
            "scores_threshold":  {"shape": [],       "dtype": "float32", "create_func": "full", "value_range": [0.3, 0.3]},
        },
        "kwargs": {"max_output_size": 20, "pad_to_max_output_size": False},
        "requires_grad_params": [],
    },

    # npu_add_quant_gmm: x1_scale must not be null
    "npu_add_quant_gmm": {
        # func: npu_add_quant_gmm(Tensor self, Tensor x1, Tensor x2, Tensor x2_scale, Tensor group_list, *, Tensor? x1_scale=None, ...)
        "input_gen": {
            "self":       {"shape": [128, 64], "dtype": "float16"},
            "x1":         {"shape": [128, 32], "dtype": "int8"},
            "x2":         {"shape": [2, 32, 64], "dtype": "int8"},
            "x2_scale":   {"shape": [2, 64],  "dtype": "float32"},
            "group_list":  {"shape": [2],      "dtype": "int64"},
            "x1_scale":   {"shape": [128],     "dtype": "float32"},
        },
        "kwargs": {"group_list_type": 0},
        "requires_grad_params": [],
    },

    # npu_add_quant_matmul: x1_scale must not be null
    "npu_add_quant_matmul": {
        # func: npu_add_quant_matmul(Tensor self, Tensor x1, Tensor x2, Tensor x2_scale, *, Tensor? x1_scale=None, ...)
        "input_gen": {
            "self":       {"shape": [64, 128], "dtype": "float16"},
            "x1":         {"shape": [64, 32],  "dtype": "int8"},
            "x2":         {"shape": [32, 128], "dtype": "int8"},
            "x2_scale":   {"shape": [128],     "dtype": "float32"},
            "x1_scale":   {"shape": [64],      "dtype": "float32"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # npu_scatter: dim size of var should be bigger than indices
    "npu_scatter": {
        # func: npu_scatter(Tensor self, Tensor indices, Tensor updates, int dim)
        "input_gen": {
            "self":    {"shape": [16, 16], "dtype": "float16"},
            "indices": {"shape": [4, 16],  "dtype": "int32", "create_func": "randint", "value_range": [0, 16]},
            "updates": {"shape": [4, 16],  "dtype": "float16"},
        },
        "kwargs": {"dim": 0},
        "requires_grad_params": [],
    },

    # npu_moe_token_permute_with_routing_map_grad: experts_num must be > 0
    "npu_moe_token_permute_with_routing_map_grad": {
        "input_gen": {
            "permuted_token_out_grad": {"shape": [32, 64], "dtype": "float16"},
            "sorted_indices":          {"shape": [32],      "dtype": "int32", "create_func": "randperm"},
            "routing_map":             {"shape": [8, 4],    "dtype": "bool", "pass_tensor": True},
        },
        "kwargs": {"experts_num": 4, "tokens_num": 8, "drop_and_pad": False},
        "requires_grad_params": [],
    },

    # _npu_fused_infer_attention_score_get_max_workspace: BNSD format, 4D tensors
    "_npu_fused_infer_attention_score_get_max_workspace": {
        "input_gen": {
            "query": {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "key":   {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "value": {"shape": [1, 32, 128, 128], "dtype": "float16"},
        },
        "kwargs": {"num_heads": 32, "input_layout": "BNSD", "num_key_value_heads": 0, "sparse_mode": 0, "inner_precise": 0, "block_size": 0, "antiquant_mode": 0, "key_antiquant_mode": 0, "value_antiquant_mode": 0, "softmax_lse_flag": False},
        "requires_grad_params": [],
    },

    # _npu_fused_infer_attention_score_v2_get_max_workspace: BNSD format, 4D tensors
    "_npu_fused_infer_attention_score_v2_get_max_workspace": {
        "input_gen": {
            "query": {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "key":   {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "value": {"shape": [1, 32, 128, 128], "dtype": "float16"},
        },
        "kwargs": {"num_query_heads": 32, "input_layout": "BNSD", "num_key_value_heads": 0, "sparse_mode": 0, "inner_precise": 0, "block_size": 0},
        "requires_grad_params": [],
    },

    # fused_linear_cross_entropy_loss_with_max_sum_grad: grad=float32, target_mask=bool, softmax=float32
    "fused_linear_cross_entropy_loss_with_max_sum_grad": {
        # func: (Tensor grad, Tensor input, Tensor weight, Tensor target_mask, Tensor masked_target,
        #         float label_smoothing, Tensor? logits_max, Tensor? sum_exp_logits, Tensor? softmax)
        "input_gen": {
            "grad":           {"shape": [64],        "dtype": "float32"},
            "input":          {"shape": [64, 256],   "dtype": "float16"},
            "weight":         {"shape": [1024, 256], "dtype": "float16"},
            "target_mask":    {"shape": [64],        "dtype": "bool", "create_func": "full", "value_range": [1]},
            "masked_target":  {"shape": [64],        "dtype": "int64", "create_func": "randint", "value_range": [0, 1024]},
            "logits_max":     {"shape": [64],        "dtype": "float32", "pass_tensor": True},
            "sum_exp_logits": {"shape": [64],        "dtype": "float32", "create_func": "rand", "pass_tensor": True},
            "softmax":        {"shape": [64, 1024],  "dtype": "float32", "pass_tensor": True},
        },
        "kwargs": {"label_smoothing": 0.0},
        "requires_grad_params": [],
    },

    # ===== 以下为数据不匹配修复新增条目 =====

    # _npu_ciou: 与 npu_ciou 相同，box格式 [4, N]，trans=True 表示每列 (cx, cy, w, h)
    "_npu_ciou": {
        "input_gen": {
            "self":    {"shape": [4, 32], "dtype": "float32", "create_func": "rand", "value_range": [0, 10]},
            "gtboxes": {"shape": [4, 32], "dtype": "float32", "create_func": "rand", "value_range": [0, 10]},
        },
        "kwargs": {"trans": True, "is_cross": False, "mode": 0},
        "requires_grad_params": [],
    },

    # npu_rotated_box_encode: 旋转框编码，每个 box 5个参数 (cx, cy, w, h, angle)
    # npu_rotated_box_encode: from op-plugin, boxes are [1,5,1], weight=[5] all ones
    "npu_rotated_box_encode": {
        "input_gen": {
            "self":      {"shape": [1, 5, 1], "dtype": "float32", "create_func": "rand", "value_range": [0, 100]},
            "gt_bboxes": {"shape": [1, 5, 1], "dtype": "float32", "create_func": "rand", "value_range": [0, 100]},
            "weight":    {"shape": [5],        "dtype": "float32", "create_func": "full", "value_range": [1]},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },
    "npu_rotated_box_decode": {
        "input_gen": {
            "self":   {"shape": [1, 5, 1], "dtype": "float32", "create_func": "rand", "value_range": [0, 100]},
            "deltas": {"shape": [1, 5, 1], "dtype": "float32", "create_func": "rand", "value_range": [-2, 2]},
            "weight": {"shape": [5],        "dtype": "float32", "create_func": "full", "value_range": [1]},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # npu_masked_fill_range: start/end 为 int32 索引，value 为填充值
    "npu_masked_fill_range": {
        "input_gen": {
            "self":  {"shape": [32, 64, 128], "dtype": "float32"},
            "start": {"shape": [32, 1],       "dtype": "int32", "value_range": [0, 64]},
            "end":   {"shape": [32, 1],       "dtype": "int32", "value_range": [32, 128]},
            "value": {"shape": [32, 1],       "dtype": "float32"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # npu_dropout_do_mask: mask 需要特殊生成（uint8 bit mask），p 为 keep 概率
    "npu_dropout_do_mask": {
        "input_gen": {
            "self": {"shape": [32, 16], "dtype": "float32"},
            "mask": {"shape": [32, 16], "dtype": "uint8", "create_func": "rand"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # npu_dropout_with_add_softmax_backward
    "npu_dropout_with_add_softmax_backward": {
        "input_gen": {
            "grad":        {"shape": [8, 16, 64, 64], "dtype": "float16"},
            "mask":        {"shape": [8, 16, 64, 64], "dtype": "uint8", "create_func": "rand"},
            "softmax_out": {"shape": [8, 16, 64, 64], "dtype": "float16", "create_func": "rand"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # npu_fused_attention_qkv_grad: attention QKV backward
    "npu_fused_attention_qkv_grad": {
        "input_gen": {
            "grad_output_query":  {"shape": [512, 1024], "dtype": "float16"},
            "grad_output_key":    {"shape": [512, 1024], "dtype": "float16"},
            "grad_output_value":  {"shape": [512, 1024], "dtype": "float16"},
            "query_kernel":       {"shape": [1024, 1024], "dtype": "float16"},
            "key_kernel":         {"shape": [1024, 1024], "dtype": "float16"},
            "value_kernel":       {"shape": [1024, 1024], "dtype": "float16"},
            "hidden_states":      {"shape": [512, 1024], "dtype": "float16"},
            "grad_output_ln":     {"shape": [512, 1024], "dtype": "float16"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # npu_group_norm_swish_grad: weight=[C], bias=[C], mean/rstd=[N,groups]
    # npu_group_norm_swish_grad: num_groups=C, grad_input_mask=[True,True,True]
    "npu_group_norm_swish_grad": {
        "input_gen": {
            "grad":   {"shape": [3, 6, 7, 2], "dtype": "float32"},
            "input":  {"shape": [3, 6, 7, 2], "dtype": "float32"},
            "weight": {"shape": [6],           "dtype": "float32"},
            "bias":   {"shape": [6],           "dtype": "float32"},
            "mean":   {"shape": [3, 6],        "dtype": "float32"},
            "rstd":   {"shape": [3, 6],        "dtype": "float32", "create_func": "rand"},
        },
        "kwargs": {"num_groups": 6, "grad_input_mask": [True, True, True], "swish_scale": 1.0},
        "requires_grad_params": [],
    },

    # npu_gru_backward: GRU backward 需要与 forward 输出一致的 shape
    # input_size=16, hidden_size=32, batch=4, seq=8
    "npu_gru_backward": {
        "input_gen": {
            "input":          {"shape": [8, 4, 16], "dtype": "float16"},
            "weight_input":   {"shape": [16, 96],   "dtype": "float16"},
            "weight_hidden":  {"shape": [32, 96],   "dtype": "float16"},
            "bias_input":     {"shape": [96],        "dtype": "float16"},
            "bias_hidden":    {"shape": [96],        "dtype": "float16"},
            "seq_length":     {"shape": [4],         "dtype": "int32", "value_range": [1, 8]},
            "hx":             {"shape": [1, 4, 32],  "dtype": "float16"},
            "y_output":       {"shape": [8, 4, 32],  "dtype": "float16"},
            "h_output":       {"shape": [1, 4, 32],  "dtype": "float16"},
            "output_updata":  {"shape": [8, 4, 32],  "dtype": "float16"},
            "output_reset":   {"shape": [8, 4, 32],  "dtype": "float16"},
            "output_new":     {"shape": [8, 4, 32],  "dtype": "float16"},
            "hidden_new":     {"shape": [8, 4, 32],  "dtype": "float16"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # npu_sub_sample: 需要 label tensor (0/1/-1)
    "npu_sub_sample": {
        "input_gen": {
            "self": {"shape": [128], "dtype": "int32", "value_range": [-1, 1]},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # npu_lstm_backward: 需要与 forward 输出一致的 shape
    # seq=5, batch=3, input_size=10, hidden_size=5
    # npu_lstm_backward: func starts with Tensor? grady, gradh, gradc (positional optional)
    "npu_lstm_backward": {
        "input_gen": {
            "grady":    {"shape": [5, 3, 5],  "dtype": "float16", "pass_tensor": True},
            "gradh":    {"shape": [1, 3, 5],  "dtype": "float16", "pass_tensor": True},
            "gradc":    {"shape": [1, 3, 5],  "dtype": "float16", "pass_tensor": True},
            "input":    {"shape": [5, 3, 10], "dtype": "float16"},
            "weight":   {"shape": [15, 20],   "dtype": "float16"},
            "bias":     {"shape": [20],        "dtype": "float16"},
            "hx":       {"shape": [1, 3, 5],  "dtype": "float16"},
            "cx":       {"shape": [1, 3, 5],  "dtype": "float16"},
            "y_output": {"shape": [5, 3, 5],  "dtype": "float16"},
            "h_output": {"shape": [1, 3, 5],  "dtype": "float16"},
            "c_output": {"shape": [1, 3, 5],  "dtype": "float16"},
            "i":        {"shape": [5, 3, 5],  "dtype": "float16", "create_func": "rand"},
            "j":        {"shape": [5, 3, 5],  "dtype": "float16", "create_func": "rand"},
            "f":        {"shape": [5, 3, 5],  "dtype": "float16", "create_func": "rand"},
            "o":        {"shape": [5, 3, 5],  "dtype": "float16", "create_func": "rand"},
            "tanhc":    {"shape": [5, 3, 5],  "dtype": "float16", "create_func": "rand"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # npu_lstm_data: packed sequence LSTM
    # npu_lstm_data: packed-sequence LSTM, weight=[input_size+hidden_size, 4*hidden_size]
    "npu_lstm_data": {
        # batch_sizes must sum to input.shape[0]=15, use constant 3 (5*3=15)
        "input_gen": {
            "input":       {"shape": [15, 10],   "dtype": "float16"},
            "batch_sizes": {"shape": [5],         "dtype": "int32", "create_func": "full", "value_range": [3]},
            "weight":      {"shape": [15, 20],    "dtype": "float16"},
            "bias":        {"shape": [20],         "dtype": "float16"},
            "seq_mask":    {"shape": [3],          "dtype": "float16", "create_func": "full", "value_range": [1]},
            "h":           {"shape": [1, 3, 5],   "dtype": "float16"},
            "c":           {"shape": [1, 3, 5],   "dtype": "float16"},
        },
        "kwargs": {
            "has_biases": True, "num_layers": 1, "dropout": 0.0,
            "train": False, "bidirectional": False, "batch_first": False,
            "flag_seq": False, "direction": False,
        },
        "requires_grad_params": [],
    },

    # npu_lstm_data_backward: func starts with grady_opt?, gradh_opt?, gradc_opt? (positional optional)
    "npu_lstm_data_backward": {
        "input_gen": {
            "grady_opt":   {"shape": [15, 5],  "dtype": "float16", "pass_tensor": True},
            "gradh_opt":   {"shape": [1, 3, 5], "dtype": "float16", "pass_tensor": True},
            "gradc_opt":   {"shape": [1, 3, 5], "dtype": "float16", "pass_tensor": True},
            "input":       {"shape": [15, 10],  "dtype": "float16"},
            "batch_sizes": {"shape": [5],        "dtype": "int32", "create_func": "full", "value_range": [3]},
            "weight":      {"shape": [15, 20],   "dtype": "float16"},
            "bias":        {"shape": [20],        "dtype": "float16"},
            "init_h":      {"shape": [1, 3, 5], "dtype": "float16"},
            "init_c":      {"shape": [1, 3, 5], "dtype": "float16"},
            "y":           {"shape": [15, 5],    "dtype": "float16"},
            "h":           {"shape": [1, 3, 5],  "dtype": "float16"},
            "c":           {"shape": [1, 3, 5],  "dtype": "float16"},
            "i":           {"shape": [15, 5],    "dtype": "float16", "create_func": "rand"},
            "j":           {"shape": [15, 5],    "dtype": "float16", "create_func": "rand"},
            "f":           {"shape": [15, 5],    "dtype": "float16", "create_func": "rand"},
            "o":           {"shape": [15, 5],    "dtype": "float16", "create_func": "rand"},
            "tanhc":       {"shape": [15, 5],    "dtype": "float16", "create_func": "rand"},
        },
        "kwargs": {"flag_direction": False},
        "requires_grad_params": [],
    },

    # ===== 新增：第二轮修复（根据 eager test 报错 + op-plugin 测试推导）=====

    # npu_fused_attention_score_grad: query_layer must be at least 4-dimensional
    "npu_fused_attention_score_grad": {
        "input_gen": {
            "grad_output":    {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "softmax_output": {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "query_layer":    {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "key_layer":      {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "value_layer":    {"shape": [1, 32, 128, 128], "dtype": "float16"},
            "mask":           {"shape": [1, 1, 128, 128],  "dtype": "float16"},
        },
        "kwargs": {"scale": 0.08838, "keep_prob": 1.0},
        "requires_grad_params": [],
    },

    # npu_fused_attention_layernorm_qkv_fwd: from op-plugin test
    # x.size(0) divisible by seq_len, x.size(1) divisible by num_heads
    "npu_fused_attention_layernorm_qkv_fwd": {
        # bias_query/key/value must be actual tensors, not None (UndefinedTensorImpl error)
        "input_gen": {
            "x":            {"shape": [8192, 1024], "dtype": "float16"},
            "kernel_query": {"shape": [1024, 1024], "dtype": "float16"},
            "kernel_key":   {"shape": [1024, 1024], "dtype": "float16"},
            "kernel_value": {"shape": [1024, 1024], "dtype": "float16"},
            "gamma":        {"shape": [1024], "dtype": "float32"},
            "beta":         {"shape": [1024], "dtype": "float32"},
            "bias_query":   {"shape": [1024], "dtype": "float16", "pass_tensor": True},
            "bias_key":     {"shape": [1024], "dtype": "float16", "pass_tensor": True},
            "bias_value":   {"shape": [1024], "dtype": "float16", "pass_tensor": True},
        },
        "kwargs": {
            "seq_len": 512, "num_heads": 16, "eps": 1e-5,
        },
        "requires_grad_params": [],
    },

    # npu_dense_lightning_indexer_softmax_lse: query should be 3 or 4 dimensional
    # func param names: query_index, key_index, weights (not query, key, value!)
    "npu_dense_lightning_indexer_softmax_lse": {
        "input_gen": {
            "query_index": {"shape": [1, 128, 32, 128], "dtype": "float16"},
            "key_index":   {"shape": [1, 128, 32, 128], "dtype": "float16"},
            "weights":     {"shape": [1, 128, 32], "dtype": "float16", "create_func": "rand"},
        },
        "kwargs": {"layout": "BSND", "sparse_mode": 3},
        "requires_grad_params": [],
    },

    # npu_sparse_flash_attention_grad: query should be 3 or 4 dimensional
    # npu_sparse_flash_attention_grad: func param names: query, key, value, sparse_indices, d_out, out, softmax_max, softmax_sum
    "npu_sparse_flash_attention_grad": {
        "input_gen": {
            "query":         {"shape": [1, 128, 32, 128], "dtype": "float16"},
            "key":           {"shape": [1, 128, 32, 128], "dtype": "float16"},
            "value":         {"shape": [1, 128, 32, 128], "dtype": "float16"},
            "sparse_indices": {"shape": [1, 32, 128, 1], "dtype": "int32", "value_range": [0, 127]},
            "d_out":         {"shape": [1, 128, 32, 128], "dtype": "float16"},
            "out":           {"shape": [1, 128, 32, 128], "dtype": "float16"},
            "softmax_max":   {"shape": [1, 32, 128, 8], "dtype": "float32"},
            "softmax_sum":   {"shape": [1, 32, 128, 8], "dtype": "float32", "create_func": "rand"},
        },
        "kwargs": {"scale_value": 0.08838, "sparse_block_size": 64},
        "requires_grad_params": [],
    },

    # fft_r2c_backward: self=[10], grad_output=[5,2] for onesided=True, n_fft=8
    # fft_r2c_backward: schema(grad, dim, normalization, onesided, last_dim_size)
    "fft_r2c_backward": {
        # grad must be complex tensor; NPU randn doesn't support complex, use full
        "input_gen": {
            "grad": {"shape": [10, 6], "dtype": "complex64", "create_func": "full", "value_range": [1]},
        },
        "kwargs": {"dim": [0, 1], "normalization": 0, "onesided": True, "last_dim_size": 10},
        "requires_grad_params": [],
    },

    # npu_grouped_matmul: group_type=-1 required for separate x/weight lists
    "npu_grouped_matmul": {
        "input_gen": {
            "x":          {"tensor_list": [[128, 64], [128, 64]], "dtype": "float16"},
            "weight":     {"tensor_list": [[64, 32], [64, 32]], "dtype": "float16"},
        },
        "kwargs": {"split_item": 0, "group_type": -1},
        "requires_grad_params": [],
    },
    # npu_grouped_matmul.List: same as above but with int[] group_list overload
    "npu_grouped_matmul.List": {
        "input_gen": {
            "x":          {"tensor_list": [[128, 64], [128, 64]], "dtype": "float16"},
            "weight":     {"tensor_list": [[64, 32], [64, 32]], "dtype": "float16"},
        },
        "kwargs": {"split_item": 0, "group_type": -1},
        "requires_grad_params": [],
    },

    # npu_grouped_matmul_finalize_routing: x and w must be 2D, group_list defines groups
    "npu_grouped_matmul_finalize_routing": {
        "input_gen": {
            "x":          {"shape": [256, 128], "dtype": "int8"},
            "w":          {"shape": [4, 128, 64], "dtype": "int8"},
            "group_list": {"shape": [4], "dtype": "int64", "create_func": "full", "value_range": [64]},
        },
        "kwargs": {
            "group_list_type": 0,
        },
        "requires_grad_params": [],
    },

    # npu_moe_distribute_dispatch: requires HCCL group_ep, single-card will fail
    "npu_moe_distribute_dispatch": {
        "input_gen": {
            "x":           {"shape": [32, 128], "dtype": "float16"},
            "expert_ids":  {"shape": [32, 4],   "dtype": "int32", "value_range": [0, 7]},
        },
        "kwargs": {
            "group_ep": "", "ep_world_size": 1, "ep_rank_id": 0, "moe_expert_num": 8,
        },
        "requires_grad_params": [],
    },

    # npu_moe_distribute_dispatch_v2: requires HCCL group_ep, single-card will fail
    "npu_moe_distribute_dispatch_v2": {
        "input_gen": {
            "x":           {"shape": [32, 128], "dtype": "float16"},
            "expert_ids":  {"shape": [32, 4],   "dtype": "int32", "value_range": [0, 7]},
        },
        "kwargs": {
            "group_ep": "", "ep_world_size": 1, "ep_rank_id": 0, "moe_expert_num": 8,
        },
        "requires_grad_params": [],
    },

    # npu_dense_lightning_indexer_grad_kl_loss: query should be 3 or 4D
    "npu_dense_lightning_indexer_grad_kl_loss": {
        "input_gen": {
            "query": {"shape": [1, 128, 32, 128], "dtype": "float16"},
            "key":   {"shape": [1, 128, 32, 128], "dtype": "float16"},
            "value": {"shape": [1, 128, 32, 128], "dtype": "float16"},
        },
        "kwargs": {"scale_value": 0.08838},
        "requires_grad_params": [],
    },

    # npu_sparse_lightning_indexer_grad_kl_loss: similar to dense version
    "npu_sparse_lightning_indexer_grad_kl_loss": {
        "input_gen": {
            "query": {"shape": [1, 128, 32, 128], "dtype": "float16"},
            "key":   {"shape": [1, 128, 32, 128], "dtype": "float16"},
            "value": {"shape": [1, 128, 32, 128], "dtype": "float16"},
        },
        "kwargs": {"scale_value": 0.08838},
        "requires_grad_params": [],
    },

    # batch_norm_gather_stats_update: from op-plugin test, C=3, process_count=4
    "batch_norm_gather_stats_update": {
        "input_gen": {
            "self":        {"shape": [2, 3, 12, 12], "dtype": "float32"},
            "mean":        {"shape": [4, 3], "dtype": "float32"},
            "invstd":      {"shape": [4, 3], "dtype": "float32", "create_func": "rand"},
            "counts":      {"shape": [4],     "dtype": "float32", "create_func": "rand", "value_range": [1, 10]},
        },
        "kwargs": {
            "running_mean": None, "running_var": None,
            "momentum": 0.001, "eps": 1e-5,
        },
        "requires_grad_params": [],
    },

    # stft_backward: func uses "self" not "input", window is positional Tensor?
    "stft_backward": {
        # With n_fft=8, hop_length=4, self=[16], onesided=False:
        # n_frames = (16-8)/4+1 = 3, freq_bins = n_fft = 8
        # grad_output = [freq_bins, n_frames, 2] = [8, 3, 2]
        "input_gen": {
            "grad_output": {"shape": [8, 3, 2], "dtype": "float32"},
            "self": {"shape": [16], "dtype": "float32"},
            "window": {"shape": [8], "dtype": "float32", "pass_tensor": True},
        },
        "kwargs": {"n_fft": 8, "hop_length": 4, "win_length": 8, "normalized": False, "onesided": False, "return_complex": False},
        "requires_grad_params": ["self"],
    },

    # npu_quant_lightning_indexer: BSND layout, 4D inputs
    "npu_quant_lightning_indexer": {
        "input_gen": {
            "query": {"shape": [1, 1, 64, 128], "dtype": "int32"},
            "key":   {"shape": [2, 64, 1, 128], "dtype": "int8"},
        },
        "kwargs": {"sparse_count": 128, "sparse_mode": 3},
        "requires_grad_params": [],
    },

    # npu_lightning_indexer_grad: schema(query, key, dy, sparse_indices, weights, ...)
    "npu_lightning_indexer_grad": {
        "input_gen": {
            "query":          {"shape": [1, 1, 64, 128], "dtype": "bfloat16"},
            "key":            {"shape": [1, 128, 1, 128], "dtype": "bfloat16"},
            "dy":             {"shape": [1, 1, 64, 128], "dtype": "bfloat16"},
            "sparse_indices": {"shape": [1, 1, 64, 128], "dtype": "int32", "value_range": [0, 127]},
            "weights":        {"shape": [1, 1, 64], "dtype": "bfloat16", "create_func": "rand"},
        },
        "kwargs": {"layout": "BSND", "sparse_mode": 3},
        "requires_grad_params": [],
    },

    # npu_nsa_compress: actual_seq_len must be provided (bad optional access otherwise)
    # func: npu_nsa_compress(Tensor input, Tensor weight, int compress_block_size, int compress_stride, *, int[]? actual_seq_len=None) -> Tensor
    "npu_nsa_compress": {
        # weight.shape[0] must equal compress_block_size; compress_stride must be > 0
        "input_gen": {
            "input":  {"shape": [1, 128, 64], "dtype": "float16"},
            "weight": {"shape": [16, 64],     "dtype": "float16"},
        },
        "kwargs": {"compress_block_size": 16, "compress_stride": 16, "actual_seq_len": [128]},
        "requires_grad_params": [],
    },

    # npu_fused_attention_score: attention score computation
    # func: npu_fused_attention_score(Tensor query_layer, Tensor key_layer, Tensor value_layer, Tensor attention_mask, Scalar scale, float keep_prob, ...)
    "npu_fused_attention_score": {
        "input_gen": {
            "query_layer": {"shape": [1, 16, 32, 64], "dtype": "float16"},
            "key_layer":   {"shape": [1, 16, 32, 64], "dtype": "float16"},
            "value_layer": {"shape": [1, 16, 32, 64], "dtype": "float16"},
            "attention_mask": {"shape": [1, 1, 32, 32], "dtype": "float16", "create_func": "full", "value_range": [0]},
        },
        "kwargs": {"scale": 0.125, "keep_prob": 1.0},
        "requires_grad_params": [],
    },

    # npu_fused_attention_score_fwd: same as score but returns extra outputs
    "npu_fused_attention_score_fwd": {
        "input_gen": {
            "query_layer": {"shape": [1, 16, 32, 64], "dtype": "float16"},
            "key_layer":   {"shape": [1, 16, 32, 64], "dtype": "float16"},
            "value_layer": {"shape": [1, 16, 32, 64], "dtype": "float16"},
            "attention_mask": {"shape": [1, 1, 32, 32], "dtype": "float16", "create_func": "full", "value_range": [0]},
        },
        "kwargs": {"scale": 0.125, "keep_prob": 1.0},
        "requires_grad_params": [],
    },

    # npu_fused_matmul: x1 @ x2 + bias
    "npu_fused_matmul": {
        "input_gen": {
            "x1": {"shape": [32, 64], "dtype": "float16"},
            "x2": {"shape": [64, 32], "dtype": "float16"},
        },
        "kwargs": {},
        "requires_grad_params": [],
    },

    # npu_gru_backward: GRU backward op
    "npu_gru_backward": {
        "input_gen": {
            "grady":          {"shape": [8, 4, 32], "dtype": "float16", "pass_tensor": True},
            "gradh":          {"shape": [1, 4, 32], "dtype": "float16", "pass_tensor": True},
            "input":          {"shape": [8, 4, 16], "dtype": "float16"},
            "weight_input":   {"shape": [48, 16],   "dtype": "float16"},
            "weight_hidden":  {"shape": [48, 32],   "dtype": "float16"},
            "bias_input":     {"shape": [48],        "dtype": "float16"},
            "bias_hidden":    {"shape": [48],        "dtype": "float16"},
            "seq_length":     {"shape": [4],         "dtype": "int32", "create_func": "full", "value_range": [8]},
            "hx":             {"shape": [1, 4, 32],  "dtype": "float16"},
            "y_output":       {"shape": [8, 4, 32],  "dtype": "float16"},
            "h_output":       {"shape": [1, 4, 32],  "dtype": "float16"},
            "output_updata":  {"shape": [8, 4, 32],  "dtype": "float16", "create_func": "rand"},
            "output_reset":   {"shape": [8, 4, 32],  "dtype": "float16", "create_func": "rand"},
            "output_new":     {"shape": [8, 4, 32],  "dtype": "float16", "create_func": "rand"},
            "hidden_new":     {"shape": [8, 4, 32],  "dtype": "float16", "create_func": "rand"},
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
