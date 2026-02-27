# TORCH\_NPU\_LOGS

## 功能描述

通过此环境变量可配置是否打印Ascend Extension for PyTorch的指定模块的预设日志信息, 便于开发者在Debugging时候调试定位。
torch\_npu对原生的logging日志打印功能进行了增强，支持C++侧的日志打印功能。

-   配置时，开启logging信息打印，指定模块的日志信息会正常打印在首节点的屏幕上。
-   未配置时，关闭logging信息打印，日志信息不会打印在屏幕上。

此环境变量默认未配置。

## 配置示例

开启logging日志信息打印：

```
export TORCH_NPU_LOGS=memory,+dispatch,-all
```
torch\_npu新增的模块不支持通过`TORCH_LOGS`进行设置，如需使用torch\_npu新增的模块，需要使用`TORCH_NPU_LOGS`
设置格式为 [+-]\<component\>，"+"表示DEBUG级别日志信息，""表示INFO级别日志信息，"-"表示ERROR级别日志信息

当前支持模块如下：

| 字段名 | 对应模块 | 功能 |
| --- | ---- | --- |
| memory | 内存管理 | 打印内存相关日志 |
| dispatch | 算子下发 | 打印算子下发相关日志 |
| dispatch\_time | 算子下发时间 | 打印算子下发时间日志 |
| silent | 静默检测 | 打印静默检测相关日志 |
| recovery | 快恢 | 打印快恢相关日志 |
| op\_plugin | 算子适配 | 打印算子适配相关日志 |
| shmem | 共享内存 | 打印共享内存相关日志 |
| env | 环境变量 | 打印调用环境变量日志 |
| acl | acl | 打印acl相关日志 |
| aclgraph | aclgraph | 打印aclgraph相关日志 |

关闭logging日志信息打印：

```
unset TORCH_NPU_LOGS
```

## 使用约束

1. 该环境变量的部分模块（如：env）仅在PyTorch2.6.0及以上版本生效。

2. 分布式场景下的LOG日志打印与logging不同，可以通过如下环境变量开启
    ```
    export TORCH_CPP_LOG_LEVEL="INFO"
    export TORCH_DISTRIBUTED_DEBUG="DETAIL"
    ​```

3. torch\_npu的一些日志打印，需要通过如下环境变量开启
    ```
    export LOGLEVEL="INFO"
    ```

## 支持的型号

-   <term>Atlas 训练系列产品</term>
-   <term>Atlas A2 训练系列产品</term>
-   <term>Atlas A3 训练系列产品</term>
-   <term>Atlas 800I A2 推理产品</term>
-   <term>Atlas 推理系列产品</term>
