# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
import torch.nn.functional as F
import torch
import torch_npu
import torch_npu._inductor

def op_sum(npu_dropout_backward_9):
    view_337: "f32[32768, 256]" = torch.ops.aten.view.default(npu_dropout_backward_9, [32768, 256]);
    sum_63: "f32[1, 256]" = torch.ops.aten.sum.dim_IntList(view_337, [0], True);
    view_338: "f32[256]" = torch.ops.aten.view.default(sum_63, [256]);
    return view_338

device='npu'

def test_high_order_sum():
    npu_dropout_backward_9 = torch.randn((32768, 256), device=device, dtype=torch.float32)
    ref = op_sum(npu_dropout_backward_9)
    func = torch.compile(op_sum, backend="inductor", dynamic=False)
    calc = func(npu_dropout_backward_9)

    torch.testing.assert_close(ref, calc, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(ref, calc, rtol=1e-3, atol=1e-3)

if __name__ == "__main__":
    npu_dropout_backward_9 = torch.randn((32768, 256), device=device, dtype=torch.float32)
    ref = op_sum(npu_dropout_backward_9)
    func = torch.compile(op_sum, backend="inductor", dynamic=False)
    calc = func(npu_dropout_backward_9)

    torch.testing.assert_close(ref, calc, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(ref, calc, rtol=1e-3, atol=1e-3)

    experimental_config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1, l2_cache=False
    )
    with torch_npu.profiler.profile(
        activities=[  # torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU],
        with_stack=False, #采集torch 算子的函数调用栈的开关，该参数选填，默认关闭
        record_shapes=False,  # 采集torch 算子的input shape和input type的开关，该参数选填，默认关闭
        profile_memory=False,  # 采集memory相关数据的开关，该参数选填，默认关闭
        schedule=torch_npu.profiler.schedule(wait=1,
                                             warmup=1,
                                             active=10,
                                             repeat=1,
                                             skip_first=1),
        # schedule=torch_npu.profiler.schedule(wait=1, warmup=1, active=1, skip_first=6),
        # warmup默认为0，老版本torch_npu包该参数为必填项
        experimental_config=experimental_config,  # 该参数选填，默认为Level0
        # 产生的profling文件的位置
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler("./result_dir")
        # 导出tensorboard可呈现的数据形式，可指定worker_name, 默认为：{host名称}_{进程id}
    ) as prof:
        for i in range(20):
            # ref1 = call(args)
            op_sum(npu_dropout_backward_9)
            func(npu_dropout_backward_9)
            prof.step()






