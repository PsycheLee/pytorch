import os
import re
import sys
import types
import atexit
import traceback

from typing import Set, Type
from functools import wraps

from . import _ld_preload  # noqa: F401

import torch
import torch_npu
try:
    import torch_npu.npu
except ImportError as e:
    if "libhccl.so" in str(e):
        if ("ASCEND_OPP_PATH" in os.environ):
            raise Exception(f"Please check that the compiler package is installed, " \
                            "Please run 'source set_env.sh' in the CANN installation path.")
        else:
            raise Exception(f"Please check that the cann package is installed, " \
                            "Please run 'source set_env.sh' in the CANN installation path.")
    
    if "libascendcl.so" in str(e):
        raise Exception(f"Please check that the runtime package is installed, " \
                        "Please run 'source set_env.sh' in the CANN installation path.")

    else:
        traceback.print_exc()
import torch_npu.npu.amp
import torch_npu.npu.aclnn
import torch_npu._C
import torch_npu.npu.npu_print as _npu_print

from torch_npu.contrib.function import npu_functional
from torch_npu.contrib.module import npu_modules
from torch_npu.utils import apply_module_patch, add_tensor_methods, \
     add_storage_methods
from torch_npu.npu.profiler import add_profiler_methods
from .version import __version__ as __version__


cann_pytorch_version_map = {
    "6.3.RC2" : ["1.8.1.post2", "1.11.0.post1", "2.0.0.rc1"],
    "6.3.RC1" : ["1.8.1.post1", "1.11.0"],
    "6.1.RC1" : ["1.8.1.post1", "1.11.0"],
    "6.0.1" : ["1.8.1", "1.11.0.rc2"],
    "6.0.RC1" : ["1.8.1", "1.11.0.rc1"]
}

def get_cann_version(ascend_home_path):
    cann_version = ""
    for dirpath, _, filenames in os.walk(os.path.realpath(ascend_home_path)):
        if cann_version:
            break
        install_files = [file for file in filenames if re.match(r"ascend_.*_install\.info", file)]
        if install_files:
            filepath = os.path.join(dirpath, install_files[0])
            with open(filepath, "r") as f:
                for line in f:
                    if line.find("version") != -1:
                        cann_version = line.strip().split("=")[-1]
                        break
    return cann_version

def cann_package_check():
    if "ASCEND_HOME_PATH" in os.environ:
        ascend_home_path = os.environ["ASCEND_HOME_PATH"]
        if not os.path.exists(ascend_home_path):
            raise Exception(f"ASCEND_HOME_PATH : {ascend_home_path} does not exist." \
                            "Please run 'source set_env.sh' in the CANN installation path.")
        
        # check whether environment variables are correctly configured
        if "ASCEND_OPP_PATH" not in os.environ:
            raise Exception(f"ASCEND_OPP_PATH environment variable is not set." \
                            "Please run 'source set_env.sh' in the CANN installation path.")

        ascend_opp_path = os.environ["ASCEND_OPP_PATH"]
        if not os.path.exists(ascend_opp_path):
            raise Exception(f"ASCEND_OPP_PATH : {ascend_opp_path} does not exist." \
                            "Please run 'source set_env.sh' in the CANN installation path.")

        ascend_runtime_path = os.path.join(ascend_home_path, "runtime")
        if not os.path.exists(ascend_runtime_path):
            raise Exception(f"{ascend_runtime_path} does not exist, " \
                            "Please run 'source set_env.sh' in the CANN installation path.")

        ascend_compiler_path = os.path.join(ascend_home_path, "compiler")
        if not os.path.exists(ascend_compiler_path):
            raise Exception(f"{ascend_compiler_path} does not exist, " \
                            "Please run 'source set_env.sh' in the CANN installation path.")

        # get the cann version
        cann_version = get_cann_version(ascend_home_path)

        # check whether the CANN package version matches the pytorch version
        if cann_version in cann_pytorch_version_map and \
            torch_npu.__version__ not in cann_pytorch_version_map[cann_version]:
            print(f"Warning : CANN package version {cann_version} and PyTorch version {torch_npu.__version__}" \
                  "is not matched, please check the README in repo of https://gitee.com/ascend/pytorch")
    else:
        print(f"Warning : ASCEND_HOME_PATH environment variable is not set.")

cann_package_check()

graph_printer = _npu_print.GraphPrinter()

__all__ = []


def wrap_torch_error_func(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        raise RuntimeError(f"torch.{func.__name__} is deprecated and will be removed in future version. "
                           f"Use torch_npu.{func.__name__} instead.")
    return wrapper

npu_functions = {
    "npu_change_data_ptr", "npu_transpose", "npu_broadcast", "npu_dtype_cast_", "npu_alloc_float_status", 
    "npu_get_float_status", "npu_clear_float_status", "one_", "fast_gelu", "npu_fast_gelu_backward", 
    "_amp_foreach_non_finite_check", "npu_sign_bits_pack", "npu_bert_apply_adam", "npu_conv_transpose2d_backward", 
    "npu_conv_transpose3d_backward", "npu_convolution_backward", "npu_conv_transpose2d", "npu_conv2d", 
    "npu_conv2d_backward", "npu_conv3d", "npu_conv3d_backward", "get_npu_format", "npu_format_cast", 
    "npu_format_cast_", "empty_with_format", "unsafe_empty_with_format", "empty_with_format", 
    "copy_memory_", "npu_stride_add", "npu_slice", "npu_indexing", "npu_softmax_cross_entropy_with_logits_backward", 
    "npu_stride_copy", "npu_roi_align", "npu_roi_alignbk", "npu_ps_roi_pooling_backward", "npu_sort_v2", 
    "npu_confusion_transpose_backward", "npu_one_hot", "npu_linear_backward", "npu_anchor_response_flags", 
    "npu_dropout_backward", "npu_nms_rotated", "npu_masked_fill_range", "npu_sub_sample", "npu_yolo_boxes_encode", 
    "npu_scatter", "npu_layer_norm_eval", "npu_max_backward", "npu_rotated_box_encode", "npu_rotated_box_decode", 
    "npu_rotated_overlaps", "npu_silu_backward", "npu_rotated_iou", "npu_nms_with_mask", "npu_gru_backward", 
    "npu_mish_backward", "npu_min_backward", "npu_reshape", "npu_batch_nms", "npu_bounding_box_encode", 
    "npu_bounding_box_decode", "npu_apply_adam", "npu_apply_adam_w", "npu_deformable_conv2dbk", "npu_giou_backward", 
    "npu_diou_backward", "npu_iou", "npu_nms_v4", "npu_pad", "npu_random_choice_with_mask", "npu_normalize_batch", 
    "npu_ptiou", "npu_lstm_backward", "_dropout_with_byte_mask_backward", "dropout_with_byte_mask", 
    "npu_dropout_with_add_softmax_backward", "npu_multi_head_attention_backward", "npu_dropout_gen_mask", 
    "npu_ciou_backward", "npu_sign_bits_unpack", "decode_jpeg", "crop_and_resize", "reverse", "image_normalize", 
    "image_normalize_", "img_to_tensor", "_conv_depthwise2d_backward", "slow_conv_dilated2d_backward", 
    "slow_conv_transpose2d_backward", "npu_lstm_cell_backward", "batch_norm_reduce", "batch_norm_gather_stats_update",
    "npu_fused_attention_score_backward", "npu_fused_attention_score_fwd", "npu_fused_attention_score_grad", 
    "npu_fused_attention_qkv_grad", "npu_fused_attention_layernorm_qkv_fwd", "npu_layernorm_grad", "format_contiguous",
    "check_match", "check_memory_overlaps", "npu_ifmr", "npu_grid_assign_positive", "get_storage_size", 
    "npu_hcom_allreduce", "npu_enque_tensor", "npu_hcom_allgather", "npu_convolution", "npu_fast_gelu"
    "npu_convolution_transpose", "npu_confusion_transpose", "npu_ps_roi_pooling", "npu_linear", "_npu_dropout", 
    "npu_softmax_cross_entropy_with_logits", "npu_max", "npu_format_cast", "npu_bmmV2", "npu_dtype_cast", "npu_silu",
    "npu_silu_", "npu_gru", "npu_mish", "npu_min", "npu_deformable_conv2d", "npu_giou", "npu_diou", "npu_lstm", 
    "_dropout_with_byte_mask", "npu_dropout_with_add_softmax", "npu_scaled_masked_softmax", "npu_multi_head_attention",
    "npu_dropout_do_mask", "npu_ciou", "npu_lstm_cell", "npu_fused_attention_score", "empty_with_format"
}


for name in dir(torch_npu._C._VariableFunctions):
    if name.startswith('__'):
        continue
    globals()[name] = getattr(torch_npu._C._VariableFunctions, name)
    __all__.append(name)
    if name in npu_functions:
        setattr(torch, name, wrap_torch_error_func(getattr(torch_npu._C._VariableFunctions, name)))
    else:
        setattr(torch, name, getattr(torch_npu._C._VariableFunctions, name))

all_monkey_patches = [
    ["nn.functional", npu_functional],
    ["nn", npu_modules],
]

def _apply_patches(monkey_patches):
    
    def _getattr(module_list, root_module=torch):
        if len(module_list) <= 1:
            return root_module

        if hasattr(root_module, module_list[0]):
            return _getattr(module_list[1:], getattr(root_module, module_list[0]))
        else:
            empty_module_name = f'{root_module.__name__}.{module_list[0]}'
            sys.modules[empty_module_name] = types.ModuleType(empty_module_name)
            setattr(root_module, module_list[0], sys.modules.get(empty_module_name))
            return _getattr(module_list[1:], getattr(root_module, module_list[0]))

    for patch_pair in monkey_patches:
        dest, patch = patch_pair
        dest_module = _getattr(dest.split('.'), root_module=torch)
        last_module_level = dest.split(".")[-1]
        if not isinstance(patch, types.ModuleType):
            setattr(dest_module, last_module_level, patch)
            continue

        if not hasattr(dest_module, last_module_level) or not hasattr(patch, '__all__'):
            setattr(dest_module, last_module_level, patch)
            sys.modules[f'{dest_module.__name__}.{last_module_level}'] = patch
            continue

        assert hasattr(patch, '__all__'), "Patch module must have __all__ definition."
        dest_module = getattr(dest_module, last_module_level)
        for attr in patch.__all__:
            setattr(dest_module, attr, getattr(patch, attr))


def apply_class_patches():
    add_storage_methods()
    apply_module_patch()
    add_tensor_methods()
    add_profiler_methods()

# rename device name to 'npu' and register funcs
torch._register_device_module('npu', torch_npu.npu)
unsupported_dtype = [torch.quint8, torch.quint4x2, torch.quint2x4, torch.qint32, torch.qint8]
torch.utils.generate_methods_for_privateuse1_backend(for_tensor=True, for_module=True, for_storage=True,
                                                     unsupported_dtype=unsupported_dtype)

# Apply monkey-patches.
_apply_patches(all_monkey_patches)
apply_class_patches()
torch.distributed.is_hccl_available = lambda : True

# this must be placed at the end
torch_npu._C._initExtension()

# init and register hccl backend
torch_npu._C._c10d_npu_init()
torch.distributed.Backend.register_backend("hccl", lambda store, group_rank, group_size, timeout :
    torch_npu._C._distributed_c10d.ProcessGroupHCCL(store, group_rank, group_size, timeout), devices=["npu"])

# set default device type for gradient checkpointing
from torch.utils.checkpoint import DefaultDeviceType
DefaultDeviceType.set_device_type("npu")
del DefaultDeviceType

# NPU exit, need to synchronize devices
def _npu_shutdown():
    torch_npu._C._npu_shutdown()

#register npu shutdown hook on exit
atexit.register(_npu_shutdown)
