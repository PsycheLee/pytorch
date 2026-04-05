import os
import inspect
import pytest
import torch
import torch_npu
import torch_npu._inductor
import json
import sys
from torch.nn.attention.flex_attention import (
    flex_attention,
    create_block_mask,
    noop_mask,
)
from conftest import run_with_profiler

# Import mask functions from tasks_gpt2_unsup_utils_flex_mask_mod.py
#sys.path.insert(0, 'd:/codeRepo/zjop')
from tasks_gpt2_unsup_utils_flex_mask_mod import (
    create_block_diffusion_mask_mod,
    create_block_diffusion_mask_mod_concat,
    create_block_diffusion_more_causal_mask_mod_concat,
    create_causal_mask_mod,
    causal_mask,
    create_causal_block_mask,
    create_in_block_mask,
    create_between_block_mask,
    create_diff_head_for_decoupling_block_mask,
    create_causal_block_mask_sparse,
)

CU_SEQ=[0, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192]
SEQ_LEN=8192
# Mask function test configuration
MASK_FUNCTION_CONFIGS = {
    'create_block_diffusion_mask_mod': {
        'params': {
            'cu_seqlens': torch.tensor(CU_SEQ), #[0, 128, 256]
            'block_size': 32,
            'input_len': SEQ_LEN,
        },
        'description': 'Block diffusion mask with cu_seqlens=[0,128,256], block_size=32'
    },
    'create_block_diffusion_mask_mod_concat': {
        'params': {
            'block_size': 32,
            'n': 128,
            'reverse': False,
        },
        'description': 'Block diffusion mask concat with block_size=32, n=128'
    },
    'create_block_diffusion_more_causal_mask_mod_concat': {
        'params': {
            'block_size': 32,
            'n': 128,
            'reverse': False,
        },
        'description': 'Block diffusion more causal mask concat with block_size=32, n=128'
    },
    'create_causal_mask_mod': {
        'params': {
            'cu_seqlens': torch.tensor(CU_SEQ),
            'causal': True,
        },
        'description': 'Causal mask with cu_seqlens=[0,128,256]'
    },
    'causal_mask': {
        'params': {},
        'description': 'Simple causal mask'
    },
    'create_causal_block_mask': {
        'params': {
            'cu_seqlens': torch.tensor(CU_SEQ),
            'block_size': 32,
            'input_len': SEQ_LEN,
            'n_inter_head': 4,
        },
        'description': 'Causal block mask with cu_seqlens=[0,128,256], block_size=32'
    },
    'create_in_block_mask': {
        'params': {
            'cu_seqlens': torch.tensor(CU_SEQ),
            'block_size': 32,
            'input_len': SEQ_LEN,
        },
        'description': 'In block mask with cu_seqlens=[0,128,256], block_size=32'
    },
    'create_between_block_mask': {
        'params': {
            'cu_seqlens': torch.tensor(CU_SEQ),
            'block_size': 32,
            'input_len': SEQ_LEN,
        },
        'description': 'Between block mask with cu_seqlens=[0,128,256], block_size=32'
    },
    'create_diff_head_for_decoupling_block_mask': {
        'params': {
            'cu_seqlens': torch.tensor(CU_SEQ),
            'block_size': 32,
            'input_len': SEQ_LEN,
            'n_inter_head': 4,
        },
        'description': 'Diff head for decoupling block mask with cu_seqlens=[0,128,256], block_size=32'
    },
    'create_causal_block_mask_sparse': {
        'params': {
            'cu_seqlens': torch.tensor(CU_SEQ),
            'block_size': 32,
            'input_len': SEQ_LEN,
            'n_inter_head': 4,
        },
        'description': 'Causal block mask sparse with cu_seqlens=[0,128,256], block_size=32'
    },
}


def _identity_score_mod(score, b, h, m, n):
    """Identity score modification - no modification."""
    return score


def _causal_score_mod(score, b, h, m, n):
    """Causal mask score modification."""
    return torch.where(m >= n, score, float("-inf"))


def _rel_bias_score_mod(score, b, h, m, n):
    """Relative position bias score modification."""
    return score + (m - n)


def _causal_mask_mod(b, h, m, n):
    """Causal mask modification."""
    return m >= n


def _get_score_mod(name):
    """Get score_mod function by name."""
    score_mods = {
        'identity': _identity_score_mod,
        'causal': _causal_score_mod,
        'rel_bias': _rel_bias_score_mod,
    }
    return score_mods.get(name)


def _get_mask_mod(name):
    """Get mask_mod function by name."""
    mask_mods = {
        'noop': noop_mask,
        'causal': _causal_mask_mod,
    }
    return mask_mods.get(name)

def create_mask_factory(mask_func, params, device):
    """Create a mask_mod function while only passing supported keyword arguments."""
    def move_to_device(value):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, dict):
            return {key: move_to_device(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return tuple(move_to_device(item) for item in value)
        if isinstance(value, list):
            return [move_to_device(item) for item in value]
        return value

    signature = inspect.signature(mask_func)
    kwargs = move_to_device(dict(params))
    if 'device' in signature.parameters:
        kwargs['device'] = device
    return mask_func(**kwargs)

@pytest.mark.parametrize('mask_func_name', list(MASK_FUNCTION_CONFIGS.keys()))
@pytest.mark.parametrize('dtype', ['bfloat16'])#['float16', 'float32', 'bfloat16'])
def test_flex_attention_mask_functions(mask_func_name, dtype):
    """
    Test flex_attention with various mask functions from tasks_gpt2_unsup_utils_flex_mask_mod.py.
    
    This test covers 10 different mask functions with default parameters:
    - create_block_diffusion_mask_mod
    - create_block_diffusion_mask_mod_concat
    - create_block_diffusion_more_causal_mask_mod_concat
    - create_causal_mask_mod
    - causal_mask
    - create_causal_block_mask
    - create_in_block_mask
    - create_between_block_mask
    - create_diff_head_for_decoupling_block_mask
    - create_causal_block_mask_sparse
    
    Args:
        mask_func_name: Name of the mask function to test
        dtype: Data type for tensors
    
    Output:
    - Inductor generated code: outputcode/flex_attention_masks/
    - Performance profiles: profile/flex_attention_masks/
    """
    # Get mask function configuration
    config = MASK_FUNCTION_CONFIGS[mask_func_name]
    params = config['params']
    
    # Setup directories
    outcode_dir = f"./outputcode/flex_attention_masks"
    profile_dir = f"./profile/flex_attention_masks"
    os.makedirs(outcode_dir, exist_ok=True)
    os.makedirs(profile_dir, exist_ok=True)
    
    # Create mask function
    mask_func = eval(mask_func_name)
    
    # Determine sequence length from params
    if 'cu_seqlens' in params:
        seqlen = params['cu_seqlens'][-1].item()
    elif 'input_len' in params:
        seqlen = params['input_len']
    else:
        seqlen = SEQ_LEN  # Default sequence length
    
    # Create mask_mod or block_mask
    if mask_func_name == 'causal_mask':
        # causal_mask is already a mask_mod function
        mask_mod = causal_mask
        block_mask = create_block_mask(mask_mod, 1, 4, seqlen, seqlen, device='npu')
    else:
        # Other functions return mask_mod
        mask_mod = create_mask_factory(mask_func, params, device='npu')
        block_mask = create_block_mask(mask_mod, 1, 4, seqlen, seqlen, device='npu')
    
    # Create input tensors (B, H, S, D)
    B, H, D = 1, 4, 128
    query = torch.randn((B, H, seqlen, D), dtype=eval('torch.' + dtype), device="npu")
    key = torch.randn((B, H, seqlen, D), dtype=eval('torch.' + dtype), device="npu")
    value = torch.randn((B, H, seqlen, D), dtype=eval('torch.' + dtype), device="npu")
    
    # Identity score mod
    def score_mod(score, b, h, m, n):
        return score
    
    def op_func(query, key, value):
        return flex_attention(
            query,
            key,
            value,
            score_mod=score_mod,
            block_mask=block_mask,
        )
    
    # Eager mode
    eager_out = op_func(query, key, value)
    
    # Inductor mode with code saving
    from torch._inductor.utils import run_and_get_code
    inductor_func = torch.compile(op_func, backend="inductor", dynamic=False)
    
    case_idx = f"{mask_func_name}_{dtype}"
    
    _, source_codes = run_and_get_code(inductor_func, query, key, value)
    if len(source_codes) > 0:
        code_path = f"{outcode_dir}/inductor_code_{case_idx}.py"
        with open(code_path, "w") as f:
            f.write(source_codes[0])
            
    inductor_out = inductor_func(query, key, value)
    
    # Performance profiling
    prof_path_eager = f"{profile_dir}/prof_eager_{case_idx}"
    run_with_profiler(prof_path_eager, op_func, query, key, value)
    
    prof_path_inductor = f"{profile_dir}/prof_inductor_{case_idx}"
    run_with_profiler(prof_path_inductor, inductor_func, query, key, value)
