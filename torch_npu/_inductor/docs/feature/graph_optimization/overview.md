# 图优化特性介绍
## 图优化特性简介
在CANN异构计算架构中支持多种AI框架，基于开源PyTorch适配昇腾AI处理器，提供PyTorch适配框架(torch_npu)，torch_npu利用开源PyTorch中Inductor能力，实现对模型的加速编译。由于开源PyTorch中对昇腾适配性不强，且针对不同模型图优化能力不足，所以需要通过自定义优化pass方式增强图优化能力，更好地优化模型的性能。
![Alt text](image.png)
当前pass主要应用在模型推理过程中，pre/post两个图优化阶段，包含pass如下所示
```
# pre
cat_slice_cat_fold_pass
pad_slice_fold
```

```
# post
fold_four_op_pass
fold_cast
fold_cat
fold_clone
fold_expand
fold_detach
fold_reduce
fold_sink_view
fold_slice
fold_squeeze
fold_to_copy
view_fold_pass
fold_where
fold_redundant_ops
```
## 图优化特性使用示例
```
import torch
import torch.nn.functional as F
from torch._dynamo.testing import rand_strided
import torch_npu


def forward_mm(a, b):
    x = torch.mm(a, b)
    x = F.silu(x)
    return x


torch_npu.npu.matmul.allow_hf32 = True

shapeA, strideA = (512, 256), (256, 1)
shapeB, strideB = (256, 1024), (1024, 1)
a = rand_strided(shapeA, strideA, device="npu", dtype=torch.float32)
b = rand_strided(shapeB, strideB, device="npu", dtype=torch.float32)

forward_mm = torch.compile(forward_mm, backend="inductor")  # 使用PyTorch编译模式，选择后端backend="inductor",编译时默认使能图优化pass
compile_result = forward_mm(a, b)  # 获取运行结果
```

## 图优化特性应用效果
### 编译进行中
在编译执行的过程中，将inductor日志级别设置为INFO(export INDUCTOR_ASCEND_LOG_LEVEL=INFO)，出现如下打印即为pass生效：
```
# 编译器pass生效日志
2026-02-03 07:08:20.682 - DEBUG - Registering function cat_slice_cat_fold pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
2026-02-03 07:08:20.682 - DEBUG - Registering function pad_slice_fold pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.PRE, fx_pass_level=FxPassLevel.LEVEL1
2026-02-03 07:08:20.682 - DEBUG - Registering function fold_four_op_pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
2026-02-03 07:08:20.682 - DEBUG - Registering function fold_cast pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
2026-02-03 07:08:20.682 - DEBUG - Registering function fold_clone pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
2026-02-03 07:08:20.682 - DEBUG - Registering function fold_detach pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
2026-02-03 07:08:20.682 - DEBUG - Registering function fold_expand pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
2026-02-03 07:08:20.682 - DEBUG - Registering function fold_reduce pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
2026-02-03 07:08:20.682 - DEBUG - Registering function fold_sink_view pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
2026-02-03 07:08:20.682 - DEBUG - Registering function fold_slice pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
2026-02-03 07:08:20.682 - DEBUG - Registering function fold_squeeze pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
2026-02-03 07:08:20.682 - DEBUG - Registering function fold_to_copy pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
2026-02-03 07:08:20.682 - DEBUG - Registering function fold_view_fold pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
2026-02-03 07:08:20.682 - DEBUG - Registering function fold_where pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
2026-02-03 07:08:20.682 - DEBUG - Registering function fold_redundant_ops pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
2026-02-03 07:08:20.682 - DEBUG - Registering function dtype_optimal_pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.PRE, fx_pass_level=FxPassLevel.LEVEL1
2026-02-03 07:08:20.682 - DEBUG - Registering function unfold_dual_reduction_pass from module torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass with pass_type=PassType.POST, fx_pass_level=FxPassLevel.LEVEL1
```

### 运行结果
当前图优化特性提供了多个图优化pass，经过优化的图，以 pad_slice_fold pass为例， 在优化前和优化后的代码如下所示：
```
# 优化前
def op_calc(self, t1):
      inputPad = torch._C._nn.pad(t1, [0, 0, 0, 50], "constant", 0.0)
      inputSlice = inputPad[:, :50]
      output = torch.relu(inputSlice)
      return output
```
```
# 优化后
def op_calc(self, t1):
      output = torch.relu(t1)
      return output
```