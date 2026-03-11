# TORCHINDUCTOR\_NPU\_BACKEND

## 功能描述

通过此环境变量可配置图模式（Inductor）下的后端优化策略，支持在 Triton、MLIR、DVM 等后端之间切换。

-   配置为“default”或未配置时：使用默认后端策略，走 triton。
-   配置为“mlir”时：走 mlir 后端策略。
-   配置为“dvm”时：走 dvm 后端策略。


此环境变量默认配置为“default”。

## 配置示例

使用默认后端策略（triton）：

```
export TORCHINDUCTOR_NPU_BACKEND="default"
```

切换到 mlir 后端策略：

```
export TORCHINDUCTOR_NPU_BACKEND="mlir"
```

切换到 dvm 后端策略：

```
export TORCHINDUCTOR_NPU_BACKEND="dvm"
```

## 使用约束

-   此环境变量必须在导入torch之前设置，否则不生效。

## 支持的型号

-   <term>Atlas 训练系列产品</term>
-   <term>Atlas A2 训练系列产品</term>
-   <term>Atlas A3 训练系列产品</term>
