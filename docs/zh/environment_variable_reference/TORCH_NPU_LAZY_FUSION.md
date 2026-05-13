# TORCH\_NPU\_LAZY\_FUSION

## 功能描述

通过此环境变量可开启Ascend Extension for PyTorch Eager模式下的DVM算子融合。DVM将多个相邻的小算子合并成单个融合kernel，减少kernel下发次数和中间张量的搬运，从而加速训练和推理。

环境变量的值由一个布尔开关加可选的flag组成（空格分隔）：开关为`True`/`1`/`on`时启用、`False`/`0`/`off`或不设置环境变量时禁用。当前支持一个flag：

- `enable_all`：在默认融合算子基础上额外启用其他算子（`matmul`/`mm`/`bmm`/`addmm`、`sum`、`native_batch_norm_backward`、`npu_swiglu`），这些算子收益依赖具体workload，需要用户确认有正收益再开启。

## 配置示例

```bash
# 启用默认算子DVM融合
export TORCH_NPU_LAZY_FUSION=True

# 启用全量算子DVM融合
export TORCH_NPU_LAZY_FUSION="True enable_all=True"

# 显式关闭
export TORCH_NPU_LAZY_FUSION=False
```

## 使用约束

- 必须开启`TASK_QUEUE_ENABLE`（任务队列），否则DVM自动禁用并回退到原aclnn / acl\_op派发路径。
- 在sync launch stream上自动禁用，相关算子回退到aclnn路径。
- 仅在autograd主线程及其反向线程生效，其它独立线程（如dataloader worker）自动禁用。

## 支持的型号

- <term>Atlas A2 训练系列产品</term>
- <term>Atlas A3 训练系列产品</term>
