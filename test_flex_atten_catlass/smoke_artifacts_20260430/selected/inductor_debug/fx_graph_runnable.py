
import os
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/tmp/flexatten_inductor_cache_smoke_manual_20260429'
os.environ['TORCHINDUCTOR_NPU_CATLASS_DIR'] = '/home/whzhang/catlass-flexatten'
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '1'
os.environ['TORCH_WARM_POOL'] = '0'

import torch
from torch import tensor, device
import torch.fx as fx
from torch._dynamo.testing import rand_strided
from math import inf
import torch._inductor.inductor_prims

import torch._dynamo.config
import torch._inductor.config
import torch._functorch.config
import torch.fx.experimental._config
torch._dynamo.config.assume_static_by_default = True
torch._dynamo.config.automatic_dynamic_shapes = False
import torch_npu._inductor.fx_passes.ascend_custom_passes
torch._inductor.config.allow_buffer_reuse = False
torch._inductor.config.post_grad_custom_post_pass = torch_npu._inductor.fx_passes.ascend_custom_passes.run_register_post_custom_passes
torch._inductor.config.fallback_random = True
torch._inductor.config.comprehensive_padding = False
torch._inductor.config.triton.unique_kernel_names = True
torch._inductor.config.trace.enabled = False
torch._inductor.config.trace.save_real_tensors = False
torch._functorch.config.functionalize_rng_ops = False
torch._functorch.config.fake_tensor_allow_unsafe_data_ptr_access = True
torch._functorch.config.unlift_effect_tokens = True



isolate_fails_code_str = None




# torch version: 2.7.1+cpu
# torch cuda version: None
# torch git version: e2d141dbde55c2a4370fac5165b0561b6af4798b


# torch.cuda.is_available()==False, no GPU info collected

from torch.nn import *
class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.sdpa_score0 = <lambda>()
        self.sdpa_mask0 = <lambda>()

    
    
    def forward(self, arg0_1, arg1_1, arg2_1):
        full = torch.ops.aten.full.default([1, 1, 1], 1, dtype = torch.int32, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        full_default = torch.ops.aten.full.default([1, 1, 1, 1], 0, dtype = torch.int32, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        full_default_1 = torch.ops.aten.full.default([1, 1, 1, 2], 0, dtype = torch.int32, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        iota = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int32, device = device(type='npu', index=0), requires_grad = False)
        unsqueeze = torch.ops.aten.unsqueeze.default(iota, -1);  iota = None
        iota_1 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int32, device = device(type='npu', index=0), requires_grad = False)
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(full, 3)
        lt = torch.ops.aten.lt.Tensor(iota_1, unsqueeze_1);  iota_1 = unsqueeze_1 = None
        full_default_2 = torch.ops.aten.full.default([], 1, dtype = torch.int32, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(lt, full_default, full_default_2);  lt = full_default_2 = None
        iota_2 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='npu', index=0), requires_grad = False)
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(iota_2, -1);  iota_2 = None
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        full_default_3 = torch.ops.aten.full.default([1, 1, 1, 1], 1, dtype = torch.int32, layout = torch.strided, device = device(type='npu', index=0), pin_memory = False)
        iota_3 = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='npu', index=0), requires_grad = False)
        unsqueeze_4 = torch.ops.aten.unsqueeze.default(iota_3, -1);  iota_3 = None
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(unsqueeze_4, -1);  unsqueeze_4 = None
        unsqueeze_6 = torch.ops.aten.unsqueeze.default(unsqueeze_5, -1);  unsqueeze_5 = None
        index_put = torch.ops.aten.index_put.default(full_default_1, [unsqueeze_6, unsqueeze_3, unsqueeze, where], full_default_3);  full_default_1 = unsqueeze_6 = unsqueeze_3 = unsqueeze = where = full_default_3 = None
        slice_4 = torch.ops.aten.slice.Tensor(index_put, 3, 0, 1);  index_put = None
        permute_1 = torch.ops.aten.permute.default(slice_4, [0, 1, 3, 2]);  slice_4 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(permute_1, [-1])
        sort = torch.ops.aten.sort.stable(permute_1, stable = True, descending = True);  permute_1 = None
        getitem_1 = sort[1];  sort = None
        convert_element_type = torch.ops.prims.convert_element_type.default(sum_1, torch.int32);  sum_1 = None
        convert_element_type_1 = torch.ops.prims.convert_element_type.default(getitem_1, torch.int32);  getitem_1 = None
        sdpa_score0 = self.sdpa_score0
        sdpa_mask0 = self.sdpa_mask0
        flex_attention = torch.ops.higher_order.flex_attention(arg0_1, arg1_1, arg2_1, sdpa_score0, (1, 1, full, full_default, None, None, convert_element_type, convert_element_type_1, None, None, 1073741824, 1073741824, sdpa_mask0), 0.08838834764831843, {'BACKEND': 'CATLASS_FAI', 'PRESCALE_QK': False, 'ROWS_GUARANTEED_SAFE': False, 'BLOCKS_ARE_CONTIGUOUS': False, 'WRITE_DQ': True, 'OUTPUT_LOGSUMEXP': True}, (), ());  arg0_1 = arg1_1 = arg2_1 = sdpa_score0 = full = full_default = convert_element_type = convert_element_type_1 = sdpa_mask0 = None
        getitem_2 = flex_attention[0];  flex_attention = None
        return (getitem_2,)
        
def load_args(reader):
    buf0 = reader.storage(None, 262144, device=device(type='npu', index=0), dtype_hint=torch.float16)
    reader.tensor(buf0, (1, 8, 128, 128), dtype=torch.float16, is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 262144, device=device(type='npu', index=0), dtype_hint=torch.float16)
    reader.tensor(buf1, (1, 8, 128, 128), dtype=torch.float16, is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 262144, device=device(type='npu', index=0), dtype_hint=torch.float16)
    reader.tensor(buf2, (1, 8, 128, 128), dtype=torch.float16, is_leaf=True)  # arg2_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)