# INDUCTOR\_ASCEND\_CHECK\_ACCURACY

## 功能描述

INDUCTOR_ASCEND_CHECK_ACCURACY 是 Ascend Extension for PyTorch 提供的精度校验工具，用于在图编译模式（Triton 后端）下自动检测融合算子的数值精度。

该工具可捕获融合算子对应的 FX 子图，生成独立可执行的单算子测试用例，并在相同输入条件下比对 eager 与 triton 的输出差异。当差异超出预设阈值时，自动输出精度校验失败日志及诊断信息，辅助开发者快速定位精度问题。

## 配置示例

示例一：启用精度工具，使用默认精度阈值配置

```
export INDUCTOR_ASCEND_CHECK_ACCURACY=1
```
<div style="margin-left: 10%;">

**表 1** 默认精度阈值

</div>

| 数据类型 | 相对误差 rtol | 绝对误差 atol |
|:---:|:---:|:---:|
| float32 | 1.3e-6 | 1e-5 |
| float16 | 1e-3 | 1e-5 |
| bfloat16 | 1.6e-2 | 1e-5 |
| 其他 | 1.3e-6 | 1e-5 |


示例二：启用精度工具，并设置精度对比阈值

```
export INDUCTOR_ASCEND_CHECK_ACCURACY=1
# 设置精度对比时相对误差阈值为1e-6，绝对误差阈值为1e-7
export INDUCTOR_ASCEND_CHECK_ACCURACY_RTOL_ATOL="rtol=1e-6,atol=1e-7"
```

> 注：也可手动修改源码[config](../../../torch_npu/_inductor/config.py)中的acc_comp_tol，根据数据类型配置不同的阈值

## 使用约束

本工具不支持 aclgraph

## 支持的型号

-   <term>Atlas A2 训练系列产品</term>
-   <term>Atlas A3 训练系列产品</term>
