import torch
import torch_npu
import torch_npu._inductor
import pytest
__TIME_LIMIT = 100
from torch import device
device_npu = 'npu'

@pytest.mark.timeout(__TIME_LIMIT)
def test_opensora_cases_model_9_inference():
    def forward(primals_1: "f32[1, 9600, 2304]"):
        permute: "f32[9600, 1, 2304]" = torch.ops.aten.permute.default(primals_1, [1, 0, 2]);
        return permute
    primals_2 = torch.randn((1, 9600, 2304), device = device_npu, dtype=torch.float32)
    ref = forward(primals_2)
    forward_calc = torch.compile(forward, backend="inductor", dynamic=False)
    calc = forward_calc(primals_2)
    assert torch.allclose(ref, calc, equal_nan=True, rtol=1e-4, atol=1e-4)
    primals_3 = torch.randn((1, 512, 2304), device=device_npu, dtype=torch.float32)
    forward_calc = torch.compile(forward, backend="inductor", dynamic=False)
    calc = forward_calc(primals_3)
    ref = forward(primals_3)
    assert torch.allclose(ref, calc, equal_nan=True, rtol=1e-4, atol=1e-4)
    primals_4 = torch.randn((9600, 1, 2304), device=device_npu, dtype=torch.float32)
    forward_calc = torch.compile(forward, backend="inductor", dynamic=False)
    calc = forward_calc(primals_4)
    ref = forward(primals_4)
    assert torch.allclose(ref, calc, equal_nan=True, rtol=1e-4, atol=1e-4)

@pytest.mark.skip
@pytest.mark.timeout(__TIME_LIMIT)
def test_opensora_cases_model_11_inference():
    def forward(arg0_1: "f32[1, 1, 9600]", arg1_1: "f32[1, 1, 512]"):
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:119 in prepare_sparse_mask, code: video_mask = video_mask.unsqueeze(1)
        unsqueeze: "f32[1, 1, 1, 9600]" = torch.ops.aten.unsqueeze.default(arg0_1, 1);
        arg0_1 = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:120 in prepare_sparse_mask, code: prompt_mask = prompt_mask.unsqueeze(1)
        unsqueeze_1: "f32[1, 1, 1, 512]" = torch.ops.aten.unsqueeze.default(arg1_1, 1);
        arg1_1 = None
        # File: /root/anaconda3/envs/inductor2.3_sora/lib/python3.9/site-packages/torch/nn/functional.py:4522 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd: "f32[1, 1, 1, 9600]" = torch.ops.aten.constant_pad_nd.default(unsqueeze, [0, 0, 0, 0],
                                                                                       -9980.0);
        unsqueeze = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:128 in prepare_sparse_mask, code: video_mask_sparse_1d = rearrange(
        view: "f32[1, 9600, 1]" = torch.ops.aten.view.default(constant_pad_nd, [1, 9600, 1])
        permute: "f32[1, 1, 9600]" = torch.ops.aten.permute.default(view, [2, 0, 1]);
        view = None
        view_1: "f32[1, 1, 1, 9600]" = torch.ops.aten.view.default(permute, [1, 1, 1, 9600]);
        permute = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:133 in prepare_sparse_mask, code: video_mask_sparse_1d_group = rearrange(
        view_2: "f32[1, 9600, 1, 1]" = torch.ops.aten.view.default(constant_pad_nd, [1, 9600, 1, 1]);
        constant_pad_nd = None
        permute_1: "f32[1, 1, 9600, 1]" = torch.ops.aten.permute.default(view_2, [2, 0, 1, 3]);
        view_2 = None
        view_3: "f32[1, 1, 1, 9600]" = torch.ops.aten.view.default(permute_1, [1, 1, 1, 9600]);
        permute_1 = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:139 in prepare_sparse_mask, code: prompt_mask_sparse = prompt_mask.repeat(sparse_n, 1, 1, 1)
        repeat: "f32[1, 1, 1, 512]" = torch.ops.aten.repeat.default(unsqueeze_1, [1, 1, 1, 1]);
        unsqueeze_1 = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:142 in get_attention_mask, code: mask = mask.to(torch.bool)
        npu_dtype_cast: "b8[1, 1, 1, 9600]" = torch.ops.npu.npu_dtype_cast.default(view_1, torch.bool);
        view_1 = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:143 in get_attention_mask, code: mask = mask.repeat(1, 1, repeat_num, 1)
        repeat_1: "b8[1, 1, 9600, 9600]" = torch.ops.aten.repeat.default(npu_dtype_cast, [1, 1, 9600, 1]);
        npu_dtype_cast = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:142 in get_attention_mask, code: mask = mask.to(torch.bool)
        npu_dtype_cast_1: "b8[1, 1, 1, 9600]" = torch.ops.npu.npu_dtype_cast.default(view_3, torch.bool);
        view_3 = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:143 in get_attention_mask, code: mask = mask.repeat(1, 1, repeat_num, 1)
        repeat_2: "b8[1, 1, 9600, 9600]" = torch.ops.aten.repeat.default(npu_dtype_cast_1, [1, 1, 9600, 1]);
        npu_dtype_cast_1 = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:142 in get_attention_mask, code: mask = mask.to(torch.bool)
        npu_dtype_cast_2: "b8[1, 1, 1, 512]" = torch.ops.npu.npu_dtype_cast.default(repeat, torch.bool);
        repeat = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:143 in get_attention_mask, code: mask = mask.repeat(1, 1, repeat_num, 1)
        repeat_3: "b8[1, 1, 9600, 512]" = torch.ops.aten.repeat.default(npu_dtype_cast_2, [1, 1, 9600, 1]);
        npu_dtype_cast_2 = None
        return (repeat_1, repeat_3, repeat_2)
    arg0_1 = torch.rand((1, 1, 9600), device=device_npu, dtype=torch.float32)
    arg1_1 = torch.rand((1, 1, 512), device=device_npu, dtype=torch.float32)
    ref = forward(arg0_1, arg1_1)
    forward_calc = torch.compile(forward, backend="inductor", dynamic=False)
    calc = forward_calc(arg0_1, arg1_1)
    for i in range(len(ref)):
        print(ref[i])
        assert torch.allclose(ref[i], calc[i], equal_nan=True, rtol=1e-4, atol=1e-4)

@pytest.mark.skip
@pytest.mark.timeout(__TIME_LIMIT)
def test_opensora_cases_model_14_backward():
    def forward(primals_5: "f32[1, 9600, 2304]", getitem_3: "f32[1, 9600, 1]", rsqrt: "f32[1, 9600, 1]",
                add_2: "f32[1, 1, 2304]", view: "f32[9600, 2304]", permute_1: "f32[32, 2304]",
                tangents_1: "f32[1, 9600, 32]"):
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:384 in _get_output_for_patched_inputs, code: latents = self.norm_out(latents)
        sub: "f32[1, 9600, 2304]" = torch.ops.aten.sub.Tensor(primals_5, getitem_3);
        primals_5 = getitem_3 = None
        mul: "f32[1, 9600, 2304]" = torch.ops.aten.mul.Tensor(sub, rsqrt);
        sub = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:387 in _get_output_for_patched_inputs, code: latents = self.proj_out(latents)
        view_2: "f32[9600, 32]" = torch.ops.aten.view.default(tangents_1, [9600, 32]);
        tangents_1 = None
        mm: "f32[9600, 2304]" = torch.ops.aten.mm.default(view_2, permute_1);
        permute_1 = None
        permute_2: "f32[32, 9600]" = torch.ops.aten.permute.default(view_2, [1, 0])
        mm_1: "f32[32, 2304]" = torch.ops.aten.mm.default(permute_2, view);
        permute_2 = view = None
        permute_3: "f32[2304, 32]" = torch.ops.aten.permute.default(mm_1, [1, 0]);
        mm_1 = None
        sum_1: "f32[1, 32]" = torch.ops.aten.sum.dim_IntList(view_2, [0], True);
        view_2 = None
        view_3: "f32[32]" = torch.ops.aten.view.default(sum_1, [32]);
        sum_1 = None
        permute_4: "f32[32, 2304]" = torch.ops.aten.permute.default(permute_3, [1, 0]);
        permute_3 = None
        view_4: "f32[1, 9600, 2304]" = torch.ops.aten.view.default(mm, [1, 9600, 2304]);
        mm = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:386 in _get_output_for_patched_inputs, code: latents = latents * (1 + scale) + shift
        sum_2: "f32[1, 1, 2304]" = torch.ops.aten.sum.dim_IntList(view_4, [1], True)
        mul_2: "f32[1, 9600, 2304]" = torch.ops.aten.mul.Tensor(view_4, mul)
        mul_3: "f32[1, 9600, 2304]" = torch.ops.aten.mul.Tensor(view_4, add_2);
        view_4 = add_2 = None
        sum_3: "f32[1, 1, 2304]" = torch.ops.aten.sum.dim_IntList(mul_2, [1], True);
        mul_2 = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:384 in _get_output_for_patched_inputs, code: latents = self.norm_out(latents)
        mul_5: "f32[1, 9600, 2304]" = torch.ops.aten.mul.Tensor(mul_3, 2304)
        sum_4: "f32[1, 9600, 1]" = torch.ops.aten.sum.dim_IntList(mul_3, [2], True)
        mul_6: "f32[1, 9600, 2304]" = torch.ops.aten.mul.Tensor(mul_3, mul);
        mul_3 = None
        sum_5: "f32[1, 9600, 1]" = torch.ops.aten.sum.dim_IntList(mul_6, [2], True);
        mul_6 = None
        mul_7: "f32[1, 9600, 2304]" = torch.ops.aten.mul.Tensor(mul, sum_5);
        mul = sum_5 = None
        sub_2: "f32[1, 9600, 2304]" = torch.ops.aten.sub.Tensor(mul_5, sum_4);
        mul_5 = sum_4 = None
        sub_3: "f32[1, 9600, 2304]" = torch.ops.aten.sub.Tensor(sub_2, mul_7);
        sub_2 = mul_7 = None
        div: "f32[1, 9600, 1]" = torch.ops.aten.div.Tensor(rsqrt, 2304);
        rsqrt = None
        mul_8: "f32[1, 9600, 2304]" = torch.ops.aten.mul.Tensor(div, sub_3);
        div = sub_3 = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:383 in _get_output_for_patched_inputs, code: shift, scale = (self.scale_shift_table[None] + embedded_timestep[:, None]).chunk(2, dim=1)
        cat: "f32[1, 2, 2304]" = torch.ops.aten.cat.default([sum_2, sum_3], 1);
        sum_2 = sum_3 = None
        sum_6: "f32[1, 1, 2304]" = torch.ops.aten.sum.dim_IntList(cat, [1], True)
        squeeze_1: "f32[1, 2304]" = torch.ops.aten.squeeze.dim(sum_6, 1);
        sum_6 = None
        full_default: "f32[1, 2304]" = torch.ops.aten.full.default([1, 2304], 0, dtype=torch.float32,
                                                                   layout=torch.strided,
                                                                   device=device(type='npu', index=0), pin_memory=False)
        slice_scatter: "f32[1, 2304]" = torch.ops.aten.slice_scatter.default(full_default, squeeze_1, 0, 0,
                                                                             9223372036854775807);
        full_default = squeeze_1 = None
        squeeze_2: "f32[2, 2304]" = torch.ops.aten.squeeze.dim(cat, 0);
        cat = None
        return [squeeze_2, permute_4, view_3, slice_scatter, mul_8]
    primals_5 = torch.randn((1, 9600, 2304), device=device_npu, dtype=torch.float32)
    getitem_3 = torch.randn((1, 9600, 1), device=device_npu, dtype=torch.float32)
    rsqrt = torch.randn((1, 9600, 1), device=device_npu, dtype=torch.float32)
    add_2 = torch.randn((1, 1, 2304), device=device_npu, dtype=torch.float32)
    view = torch.randn((9600, 2304), device=device_npu, dtype=torch.float32)
    permute_1 = torch.randn((32, 2304), device=device_npu, dtype=torch.float32)
    tangents_1 = torch.randn((1, 9600, 32), device=device_npu, dtype=torch.float32)
    ref = forward(primals_5, getitem_3, rsqrt,
                add_2, view, permute_1,tangents_1)
    forward_calc = torch.compile(forward, backend="inductor", dynamic=False)
    calc = forward_calc(primals_5, getitem_3, rsqrt,
                add_2, view, permute_1,tangents_1)
    for i in range(len(ref)):
        # 1e-3 can not pass, should check reduction accuracy
        assert torch.allclose(ref[i], calc[i], equal_nan=True, rtol=1e-4, atol=1e-4)

@pytest.mark.timeout(__TIME_LIMIT)
def test_opensora_cases_model_14_forward():
    def forward(primals_1: "f32[2, 2304]", primals_2: "f32[32, 2304]", primals_3: "f32[32]",
                primals_4: "f32[1, 2304]", primals_5: "f32[1, 9600, 2304]"):
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:383 in _get_output_for_patched_inputs, code: shift, scale = (self.scale_shift_table[None] + embedded_timestep[:, None]).chunk(2, dim=1)
        unsqueeze: "f32[1, 2, 2304]" = torch.ops.aten.unsqueeze.default(primals_1, 0);
        primals_1 = None
        slice_1: "f32[1, 2304]" = torch.ops.aten.slice.Tensor(primals_4, 0, 0, 9223372036854775807);
        primals_4 = None
        unsqueeze_1: "f32[1, 1, 2304]" = torch.ops.aten.unsqueeze.default(slice_1, 1);
        slice_1 = None
        add: "f32[1, 2, 2304]" = torch.ops.aten.add.Tensor(unsqueeze, unsqueeze_1);
        unsqueeze = unsqueeze_1 = None
        split = torch.ops.aten.split.Tensor(add, 1, 1);
        add = None
        getitem: "f32[1, 1, 2304]" = split[0]
        getitem_1: "f32[1, 1, 2304]" = split[1];
        split = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:384 in _get_output_for_patched_inputs, code: latents = self.norm_out(latents)
        var_mean = torch.ops.aten.var_mean.correction(primals_5, [2], correction=0, keepdim=True)
        getitem_2: "f32[1, 9600, 1]" = var_mean[0]
        getitem_3: "f32[1, 9600, 1]" = var_mean[1];
        var_mean = None
        add_1: "f32[1, 9600, 1]" = torch.ops.aten.add.Tensor(getitem_2, 1e-06);
        getitem_2 = None
        rsqrt: "f32[1, 9600, 1]" = torch.ops.aten.rsqrt.default(add_1);
        add_1 = None
        sub: "f32[1, 9600, 2304]" = torch.ops.aten.sub.Tensor(primals_5, getitem_3)
        mul: "f32[1, 9600, 2304]" = torch.ops.aten.mul.Tensor(sub, rsqrt);
        sub = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:386 in _get_output_for_patched_inputs, code: latents = latents * (1 + scale) + shift
        add_2: "f32[1, 1, 2304]" = torch.ops.aten.add.Tensor(getitem_1, 1);
        getitem_1 = None
        mul_1: "f32[1, 9600, 2304]" = torch.ops.aten.mul.Tensor(mul, add_2);
        mul = None
        add_3: "f32[1, 9600, 2304]" = torch.ops.aten.add.Tensor(mul_1, getitem);
        mul_1 = getitem = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:387 in _get_output_for_patched_inputs, code: latents = self.proj_out(latents)
        view: "f32[9600, 2304]" = torch.ops.aten.view.default(add_3, [9600, 2304]);
        add_3 = None
        permute: "f32[2304, 32]" = torch.ops.aten.permute.default(primals_2, [1, 0]);
        primals_2 = None
        addmm: "f32[9600, 32]" = torch.ops.aten.addmm.default(primals_3, view, permute);
        primals_3 = None
        view_1: "f32[1, 9600, 32]" = torch.ops.aten.view.default(addmm, [1, 9600, 32]);
        addmm = None
        # No stacktrace found for following nodes
        squeeze: "f32[1, 9600, 32]" = torch.ops.aten.squeeze.dim(view_1, 1);
        view_1 = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:387 in _get_output_for_patched_inputs, code: latents = self.proj_out(latents)
        permute_1: "f32[32, 2304]" = torch.ops.aten.permute.default(permute, [1, 0]);
        permute = None
        return [squeeze, primals_5, getitem_3, rsqrt, add_2, view, permute_1]
    primals_1 = torch.ones((2, 2304), device=device_npu, dtype=torch.float32)
    primals_2 = torch.ones((32, 2304), device=device_npu, dtype=torch.float32)
    primals_3 = torch.ones((32,), device=device_npu, dtype=torch.float32)
    primals_4 = torch.ones((1, 2304), device=device_npu, dtype=torch.float32)
    primals_5 = torch.ones((1, 9600, 2304), device=device_npu, dtype=torch.float32)
    ref = forward(primals_1, primals_2, primals_3,primals_4, primals_5)
    forward_calc = torch.compile(forward, backend="inductor", dynamic=False)
    calc = forward_calc(primals_1, primals_2, primals_3,primals_4, primals_5)
    for i in range(len(ref)):
        assert torch.allclose(ref[i], calc[i], equal_nan=True, rtol=1e-4, atol=1e-4)

@pytest.mark.timeout(__TIME_LIMIT)
def test_opensora_cases_model_15_forward():
    def forward(primals_1: "f32[1, 8, 30, 40, 1, 2, 2, 8]", primals_2: "i64[]", primals_3: "i64[]",
                primals_4: "i64[]"):
        permute: "f32[1, 8, 8, 1, 30, 2, 40, 2]" = torch.ops.aten.permute.default(primals_1, [0, 7, 1, 4, 2, 5, 3, 6]);
        mul: "i64[]" = torch.ops.aten.mul.Tensor(primals_2, 1);
        mul_1: "i64[]" = torch.ops.aten.mul.Tensor(primals_3, 2);
        mul_2: "i64[]" = torch.ops.aten.mul.Tensor(primals_4, 2);
        return [permute, mul, mul_1, mul_2]

    primals_1 = torch.randn((1, 8, 30, 40, 1, 2, 2, 8), device=device_npu, dtype=torch.float32)
    primals_2 = torch.tensor((1), device=device_npu, dtype=torch.int64)
    primals_3 = torch.tensor((1), device=device_npu, dtype=torch.int64)
    primals_4 = torch.tensor((1), device=device_npu, dtype=torch.int64)
    ref = forward(primals_1, primals_2, primals_3,
                primals_4)
    forward_calc = torch.compile(forward, backend="inductor", dynamic=False)
    calc = forward_calc(primals_1, primals_2, primals_3,
                primals_4)
    for i in range(len(ref)):
        assert torch.allclose(ref[i], calc[i], equal_nan=True, rtol=1e-4, atol=1e-4)

def find_first_mismatch(output_calc, out, rtol=1e-2, atol=1e-2):
    for index in torch.cartesian_prod(*[torch.arange(s) for s in output_calc.shape]):
        index = tuple(index.tolist())
        diff = torch.abs(output_calc[index] - out[index])
        rel_diff = diff / torch.abs(out[index]) if torch.abs(out[index]) > 0 else 0
        if diff > atol or rel_diff > rtol:
            return index
    return None

@pytest.mark.skip
@pytest.mark.timeout(__TIME_LIMIT)
def test_opensora_cases_model_16_forward():
    def forward(primals_1: "f32[2, 2304]", primals_2: "f32[32, 2304]", primals_3: "f32[32]", primals_4: "f32[1, 2304]", primals_5: "f32[1, 9600, 2304]"):
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:407 in _get_output_for_patched_inputs, code: shift, scale = (self.scale_shift_table[None] + embedded_timestep[:, None]).chunk(2, dim=1)
        unsqueeze: "f32[1, 2, 2304]" = torch.ops.aten.unsqueeze.default(primals_1, 0);  primals_1 = None
        slice_1: "f32[1, 2304]" = torch.ops.aten.slice.Tensor(primals_4, 0, 0, 9223372036854775807);  primals_4 = None
        unsqueeze_1: "f32[1, 1, 2304]" = torch.ops.aten.unsqueeze.default(slice_1, 1);  slice_1 = None
        add: "f32[1, 2, 2304]" = torch.ops.aten.add.Tensor(unsqueeze, unsqueeze_1);  unsqueeze = unsqueeze_1 = None
        split = torch.ops.aten.split.Tensor(add, 1, 1);  add = None
        getitem: "f32[1, 1, 2304]" = split[0]
        getitem_1: "f32[1, 1, 2304]" = split[1];  split = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:408 in _get_output_for_patched_inputs, code: latents = self.norm_out(latents)
        var_mean = torch.ops.aten.var_mean.correction(primals_5, [2], correction = 0, keepdim = True)
        getitem_2: "f32[1, 9600, 1]" = var_mean[0]
        getitem_3: "f32[1, 9600, 1]" = var_mean[1];  var_mean = None
        add_1: "f32[1, 9600, 1]" = torch.ops.aten.add.Tensor(getitem_2, 1e-06);  getitem_2 = None
        rsqrt: "f32[1, 9600, 1]" = torch.ops.aten.rsqrt.default(add_1);  add_1 = None
        sub: "f32[1, 9600, 2304]" = torch.ops.aten.sub.Tensor(primals_5, getitem_3)
        mul: "f32[1, 9600, 2304]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:410 in _get_output_for_patched_inputs, code: latents = latents * (1 + scale) + shift
        add_2: "f32[1, 1, 2304]" = torch.ops.aten.add.Tensor(getitem_1, 1);  getitem_1 = None
        mul_1: "f32[1, 9600, 2304]" = torch.ops.aten.mul.Tensor(mul, add_2);  mul = None
        add_3: "f32[1, 9600, 2304]" = torch.ops.aten.add.Tensor(mul_1, getitem);  mul_1 = getitem = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:411 in _get_output_for_patched_inputs, code: latents = self.proj_out(latents)
        view: "f32[9600, 2304]" = torch.ops.aten.view.default(add_3, [9600, 2304]);  add_3 = None
        permute: "f32[2304, 32]" = torch.ops.aten.permute.default(primals_2, [1, 0]);  primals_2 = None
        addmm: "f32[9600, 32]" = torch.ops.aten.addmm.default(primals_3, view, permute);  primals_3 = None
        #import pdb;pdb.set_trace()
        view_1: "f32[1, 9600, 32]" = torch.ops.aten.view.default(addmm, [1, 9600, 32]);
        # No stacktrace found for following nodes
        squeeze: "f32[1, 9600, 32]" = torch.ops.aten.squeeze.dim(view_1, 1);
        # import pdb;
        # pdb.set_trace()
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:418 in _get_output_for_patched_inputs, code: latents = latents.reshape(
        view_2: "f32[1, 8, 30, 40, 1, 2, 2, 8]" = torch.ops.aten.view.default(squeeze, [1, 8, 30, 40, 1, 2, 2, 8]);  squeeze = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:428 in _get_output_for_patched_inputs, code: latents = latents.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()
        permute_1: "f32[1, 8, 8, 1, 30, 2, 40, 2]" = torch.ops.aten.permute.default(view_2, [0, 7, 1, 4, 2, 5, 3, 6]);  view_2 = None
        clone: "f32[1, 8, 8, 1, 30, 2, 40, 2]" = torch.ops.aten.clone.default(permute_1);  permute_1 = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:429 in _get_output_for_patched_inputs, code: output = latents.reshape(
        clone_1: "f32[1, 8, 8, 1, 30, 2, 40, 2]" = torch.ops.aten.clone.default(clone, memory_format = torch.contiguous_format);  clone = None
        view_3: "f32[1, 8, 8, 60, 80]" = torch.ops.aten.view.default(clone_1, [1, 8, 8, 60, 80]);  clone_1 = None
        # File: /home/w00685865/osl1.3/mindspeed_mm/models/predictor/dits/video_dit_sparse.py:411 in _get_output_for_patched_inputs, code: latents = self.proj_out(latents)
        permute_3: "f32[32, 2304]" = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        return [view_3, primals_5, getitem_3, rsqrt, add_2, view, permute_3]

    import random
    import numpy as np
    import os
    def seed_all(seed=1234, mode=False):
        random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(mode)
        torch_npu.npu.manual_seed_all(seed)
        torch_npu.npu.manual_seed(seed)

    seed_all(True)
    primals_1 = torch.randn((2, 2304), device=device_npu,dtype=torch.float32)
    print(primals_1)
    primals_2 = torch.randn((32, 2304), device=device_npu,dtype=torch.float32)
    primals_3 = torch.randn((32,), device=device_npu,dtype=torch.float32)
    primals_4 = torch.randn((1, 2304), device=device_npu,dtype=torch.float32)
    primals_5 = torch.randn((1, 9600, 2304), device=device_npu,dtype=torch.float32)

    ref = forward(primals_1, primals_2, primals_3, primals_4, primals_5)
    forward_calc = torch.compile(forward, backend="inductor", dynamic=False)
    calc = forward_calc(primals_1, primals_2, primals_3, primals_4, primals_5)
    for i in range(len(ref)):
        print("i=", i)
        assert torch.allclose(ref[i], calc[i], equal_nan=True, rtol=1e-3, atol=1e-3)

if __name__ == '__main__':
    test_opensora_cases_model_15_forward()
    #test_opensora_cases_model_15_forward()
    #test_opensora_cases_model_16_forward()
