# torch_npu 显存 Dump 使用指南

## 1. 概述

torch_npu 提供了多种方式来 dump 显存使用情况，用于内存问题诊断和优化。主要包括：
- OOM 自动 dump（推荐）
- 手动 dump 内存快照
- 内存使用信息 CSV 导出

## 2. OOM 自动 Dump（推荐方式）

### 2.1 环境变量配置

通过设置环境变量，当发生 OOM（Out of Memory）错误时，torch_npu 会自动 dump 内存快照。

#### 必需的环境变量

```bash
# 启用 OOM 自动 dump
export OOM_SNAPSHOT_ENABLE=1

# 设置 dump 文件保存路径（可选，默认为当前目录）
export OOM_SNAPSHOT_PATH=/path/to/dump/directory
```

#### OOM_SNAPSHOT_ENABLE 取值说明

| 值 | 说明 |
|----|------|
| 0 | 禁用 OOM dump（默认） |
| 1 | 启用 OOM dump，记录所有分配历史 |
| 2 | 启用 OOM dump，仅记录当前活跃分配状态 |

**区别**：
- `OOM_SNAPSHOT_ENABLE=1`：记录完整的内存分配历史，包括已释放的内存块
- `OOM_SNAPSHOT_ENABLE=2`：只记录当前活跃的内存分配，性能开销更小

### 2.2 使用示例

```bash
# 方式1：在命令行中设置
export OOM_SNAPSHOT_ENABLE=1
export OOM_SNAPSHOT_PATH=/tmp/npu_memory_dumps
python your_training_script.py

# 方式2：在 Python 脚本中设置
import os
os.environ['OOM_SNAPSHOT_ENABLE'] = '1'
os.environ['OOM_SNAPSHOT_PATH'] = '/tmp/npu_memory_dumps'

import torch_npu
# ... 你的训练代码
```

### 2.3 Dump 文件格式

当发生 OOM 时，会在指定目录下生成文件：

```
oom_snapshot_<pid>_<timestamp>.pickle
```

例如：`oom_snapshot_12345_20240108143025.pickle`

文件包含：
- 内存段（segments）信息
- 内存块（blocks）信息
- 分配历史（如果启用）
- 堆栈跟踪信息

### 2.4 工作原理

```cpp
// OptionsManager.cpp
bool OptionsManager::IsOomSnapshotEnable()
{
    const static char *env_val = get_and_log_env("OOM_SNAPSHOT_ENABLE");
    int64_t envFlag = (env_val != nullptr) ? strtol(env_val, nullptr, 10) : 0;
    
    if (envFlag != 0) {
        // 注册 OOM 观察者
        c10_npu::NPUCachingAllocator::attachOutOfMemoryObserver(oom_observer);
        
        // 启用内存历史记录
        if (envFlag == 2) {
            torch_npu::_record_memory_history("state", "all", "python", UINT64_MAX);
        } else {
            torch_npu::_record_memory_history("all", "all", "python", UINT64_MAX);
        }
    }
    return (envFlag != 0);
}

// OOM 发生时自动调用
void oom_observer(int64_t device, int64_t allocated, int64_t device_total, int64_t device_free)
{
    auto dumppath = OptionsManager::GetOomSnapshotDumpPath();
    // 生成文件名：oom_snapshot_<pid>_<timestamp>.pickle
    // 调用 _dump_snapshot() 保存快照
}
```

## 3. 手动 Dump 内存快照

### 3.1 Python API

```python
import torch_npu

# 方式1：dump 为 pickle 文件（推荐）
torch_npu.npu.memory._dump_snapshot("my_memory_snapshot.pickle")

# 方式2：获取内存快照字典
snapshot = torch_npu.npu.memory._snapshot()
# snapshot 是一个字典，包含 segments 和 device_traces

# 方式3：获取内存快照的 segments 部分
segments = torch_npu.npu.memory.memory_snapshot()
```

### 3.2 _dump_snapshot 功能

```python
def _dump_snapshot(filename="dump_snapshot.pickle"):
    """
    保存内存快照到 pickle 文件
    
    Args:
        filename: 保存的文件名，默认为 "dump_snapshot.pickle"
    
    功能：
    1. 保存内存快照到 pickle 文件（可用于可视化）
    2. 尝试保存设备内存使用信息到 CSV 文件
    3. 如果 CSV 保存失败，使用 profiler 导出内存信息
    """
```

**保存的文件**：
- `filename.pickle`：内存快照文件，可在 https://pytorch.org/memory_viz 可视化
- `device_mem_usage_<device>_<timestamp>.csv`：设备内存使用详情（如果成功）

### 3.3 使用示例

```python
import torch_npu
import torch

# 在训练过程中某个时刻 dump
def checkpoint_memory():
    torch_npu.npu.memory._dump_snapshot(f"memory_checkpoint_{step}.pickle")

# 在 OOM 前手动 dump
try:
    # 你的训练代码
    model(tensor)
except RuntimeError as e:
    if "out of memory" in str(e).lower():
        torch_npu.npu.memory._dump_snapshot("oom_before_crash.pickle")
    raise
```

## 4. 内存使用信息 CSV 导出

### 4.1 自动导出

`_dump_snapshot()` 会自动尝试导出 CSV 文件：

```python
torch_npu.npu.memory._dump_snapshot("snapshot.pickle")
# 会尝试保存：device_mem_usage_<device>_<timestamp>.csv
```

### 4.2 手动导出

```python
import torch_npu

device = torch_npu.npu.current_device()
success = torch_npu._C._npu_saveDevMemUsageInfo(device)
if success:
    print(f"内存使用信息已保存到 CSV 文件")
else:
    print("CSV 保存失败，将使用 profiler 导出")
```

### 4.3 CSV 文件内容

CSV 文件包含以下信息（通过 `aclrtGetMemUsageInfo` 获取）：
- 模块名称
- 分配的内存大小
- 使用的内存大小
- 峰值内存使用

## 5. 内存快照数据结构

### 5.1 Snapshot 字典结构

```python
snapshot = {
    "segments": [
        {
            "device": 0,
            "address": 0x7f8a00000000,
            "total_size": 20971520,      # 段总大小（字节）
            "allocated_size": 10485760,  # 已分配大小
            "active_size": 10485760,      # 活跃大小
            "requested_size": 10485760,   # 请求大小
            "stream": 0x7f8a10000000,     # 关联的流
            "segment_type": "large",      # "small" 或 "large"
            "segment_pool_id": (0, 0),    # 内存池 ID
            "blocks": [
                {
                    "size": 10485760,
                    "requested_size": 10485760,
                    "address": 0x7f8a00000000,
                    "state": "active_allocated",  # 状态
                    "frames": [...]              # 堆栈跟踪
                }
            ]
        }
    ],
    "device_traces": [
        [
            {
                "action": "alloc",        # 操作类型
                "addr": 0x7f8a00000000,
                "size": 10485760,
                "stream": 0x7f8a10000000,
                "device": 0,
                "frames": [...]           # 堆栈跟踪
            }
        ]
    ]
}
```

### 5.2 Block 状态说明

| 状态 | 说明 |
|------|------|
| `active_allocated` | 当前被 tensor 使用 |
| `active_awaiting_free` | 等待其他流完成使用后释放 |
| `inactive` | 空闲，可被复用 |

### 5.3 TraceEntry Action 类型

| Action | 说明 |
|--------|------|
| `alloc` | 内存分配请求 |
| `free_requested` | 释放请求 |
| `free_completed` | 释放完成 |
| `segment_alloc` | 段分配（调用 aclrtMalloc） |
| `segment_free` | 段释放（调用 aclrtFree） |
| `oom` | OOM 错误 |
| `snapshot` | 快照记录点 |

## 6. 可视化内存快照

### 6.1 PyTorch Memory Viz

保存的 pickle 文件可以在 PyTorch 官方工具中可视化：

1. 访问：https://pytorch.org/memory_viz
2. 上传 `dump_snapshot.pickle` 文件
3. 查看内存分配时间线、段使用情况等

### 6.2 本地可视化工具

```python
import torch_npu

# 保存为 SVG 格式
torch_npu.npu.memory._save_memory_usage("memory_usage.svg")
torch_npu.npu.memory._save_segment_usage("segment_usage.svg")
```

## 7. 完整使用示例

### 7.1 训练脚本中的内存监控

```python
import os
import torch
import torch_npu

# 1. 启用 OOM 自动 dump
os.environ['OOM_SNAPSHOT_ENABLE'] = '1'
os.environ['OOM_SNAPSHOT_PATH'] = './memory_dumps'

# 2. 定期手动 dump（可选）
def save_memory_snapshot(step):
    if step % 100 == 0:
        torch_npu.npu.memory._dump_snapshot(f"step_{step}_snapshot.pickle")

# 3. 训练循环
for step, data in enumerate(dataloader):
    try:
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        # 定期保存内存快照
        save_memory_snapshot(step)
        
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            # OOM 时会自动 dump，这里可以额外保存一次
            torch_npu.npu.memory._dump_snapshot("final_oom_snapshot.pickle")
            raise
```

### 7.2 调试内存问题

```python
import torch_npu

# 1. 在问题发生前 dump
torch_npu.npu.memory._dump_snapshot("before_issue.pickle")

# 2. 执行可能有问题的代码
problematic_code()

# 3. 在问题发生后 dump
torch_npu.npu.memory._dump_snapshot("after_issue.pickle")

# 4. 对比两个快照找出内存变化
```

### 7.3 内存使用统计

```python
import torch_npu

# 获取当前内存统计
stats = torch_npu.npu.memory.memory_stats()
print(f"已分配: {stats['allocated_bytes.all.current'] / 1024**2:.2f} MB")
print(f"保留: {stats['reserved_bytes.all.current'] / 1024**2:.2f} MB")

# 打印详细内存摘要
print(torch_npu.npu.memory.memory_summary())
```

## 8. 注意事项

### 8.1 性能影响

- `OOM_SNAPSHOT_ENABLE=1`：记录完整历史，性能开销较大
- `OOM_SNAPSHOT_ENABLE=2`：只记录当前状态，性能开销较小
- 建议在调试时启用，生产环境可关闭

### 8.2 文件大小

- pickle 文件可能很大（几百MB到几GB），取决于内存使用情况
- 确保有足够的磁盘空间

### 8.3 权限要求

- 确保 `OOM_SNAPSHOT_PATH` 目录有写权限
- 如果路径不存在，需要先创建

### 8.4 多进程/多卡场景

- 每个进程会生成独立的 dump 文件（文件名包含 pid）
- 多卡训练时，每个卡的内存信息会分别记录

## 9. 故障排查

### 9.1 Dump 文件未生成

检查：
1. 环境变量是否正确设置
2. 目录权限是否足够
3. 是否真的发生了 OOM（查看日志）

### 9.2 CSV 文件保存失败

如果 CSV 保存失败，`_dump_snapshot()` 会自动使用 profiler 导出内存信息。

### 9.3 内存快照为空

可能原因：
- 在初始化前调用
- 没有实际的内存分配
- 使用了自定义分配器（可能不支持快照）

## 10. 相关 API 参考

### 10.1 内存快照相关

```python
# 获取内存快照
torch_npu.npu.memory.memory_snapshot()      # 返回 segments 列表
torch_npu.npu.memory._snapshot()            # 返回完整快照字典
torch_npu.npu.memory._dump_snapshot(filename)  # 保存到文件

# 可视化
torch_npu.npu.memory._save_memory_usage(filename)
torch_npu.npu.memory._save_segment_usage(filename)
```

### 10.2 内存统计相关

```python
# 内存统计
torch_npu.npu.memory.memory_stats(device)
torch_npu.npu.memory.memory_summary(device)
torch_npu.npu.memory.memory_allocated(device)
torch_npu.npu.memory.memory_reserved(device)

# 重置统计
torch_npu.npu.memory.reset_peak_memory_stats(device)
torch_npu.npu.memory.reset_accumulated_memory_stats(device)
```

### 10.3 内存历史记录

```python
# 启用内存历史记录（用于快照）
torch_npu.npu.memory._record_memory_history(
    enabled="all",      # "all", "state", None
    context="all",      # "all", "alloc", "state", None
    stacks="all",       # "all", "python"
    max_entries=...     # 最大记录数
)
```

---

文档版本：1.0
更新日期：2026-01-08

