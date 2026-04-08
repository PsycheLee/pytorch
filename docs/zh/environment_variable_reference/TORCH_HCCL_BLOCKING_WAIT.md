# TORCH_HCCL\_BLOCKING\_WAIT

## 功能描述

当使用HCCL作为通信后端时，通过此环境变量可控制 `ProcessGroupHCCL` 返回的 `wait()` 和 `synchronize()` 是否采用阻塞等待模式。

- `0`：关闭阻塞等待。
- `1`：开启阻塞等待。

当前版本中，为与PyTorch原生 `ProcessGroupNCCL` 的环境变量命名规则保持一致，推荐使用 `TORCH_HCCL_BLOCKING_WAIT`。

> [!NOTE]
>
> - 当前版本同时兼容旧名称 `HCCL_BLOCKING_WAIT`。
> - 当 `TORCH_HCCL_BLOCKING_WAIT` 和 `HCCL_BLOCKING_WAIT` 同时配置时，优先使用 `TORCH_HCCL_BLOCKING_WAIT`。
> - 当前版本中，此环境变量支持的布尔写法与PyTorch原生行为保持一致，可配置为 `1/0`、`true/false`、`yes/no`、`y/n`、`t/f`。
> - 开启此环境变量后，`wait()` 和 `synchronize()` 会在主机侧等待本次HCCL通信真正完成、报错或超时后再返回。
> - 开启此环境变量后，不会创建 watchdog 线程。

## 配置示例

推荐配置方式如下：

```bash
export TORCH_HCCL_BLOCKING_WAIT=1
```

兼容旧名称的配置方式如下：

```bash
export HCCL_BLOCKING_WAIT=1
```

## 使用约束

- 此环境变量仅在使用HCCL作为通信后端时生效。
- 此环境变量在 `ProcessGroupHCCL` 初始化时读取；若在 `init_process_group` 或 `new_group` 创建进程组之后再修改，不会影响已创建的进程组。
- 建议新脚本统一使用 `TORCH_HCCL_BLOCKING_WAIT`，旧脚本中的 `HCCL_BLOCKING_WAIT` 可继续使用，但建议逐步迁移。
- 关闭此环境变量时，`wait()` 不会在CPU侧持续轮询等待通信真正完成；开启后，主机侧等待时间会变长，更适合需要更早在主机侧感知通信完成、超时或错误的场景。
- PyTorch原生NCCL后端从 `v2.2.0` 开始，将 `NCCL_BLOCKING_WAIT` 重命名为 `TORCH_NCCL_BLOCKING_WAIT`，同时保持对旧名称的兼容。当前HCCL环境变量采用与PyTorch原生一致的命名和兼容策略。

## 支持的型号

- <term>Atlas 训练系列产品</term>
- <term>Atlas A2 训练系列产品</term>
- <term>Atlas A3 训练系列产品</term>
- <term>Atlas 推理系列产品</term>
