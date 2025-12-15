# TORCH\_NPUGRAPH\_GC

## 功能描述

通过此环境变量可控制NPUGraph capture过程中是否主动触发Python GC。

 * 配置为"0"，NPUGraph capture时不主动触发Python GC。
 * 配置为"1"，NPUGraph capture时会主动触发Python GC。

此环境变量默认配置为"0"。

## 配置示例

```
export TORCH_NPUGRAPH_GC=1
```

## 使用约束

-   TORCH\_NPUGRAPH\_GC的可选值为"0"或"1"。
-   TORCH\_NPUGRAPH\_GC设置为"1"时，会导致NPUGraph capture性能下降。

## 支持的型号

-   <term>Atlas 训练系列产品</term>
-   <term>Atlas A2 训练系列产品</term>
-   <term>Atlas A3 训练系列产品</term>
-   <term>Atlas 推理系列产品</term>