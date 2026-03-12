# RAWNPUSTREAM 规则详解

## 1. 规则概述

| 属性 | 值 |
|------|-----|
| 规则代码 | `RAWNPUSTREAM` |
| 优先级 | 高 (High Priority) |
| 规则类型 | 流同步 API 检查 |
| 来源 | pytorch-npu 自定义规则 |

**规则目的**：禁止直接调用原生 Ascend 流同步 API，强制使用 `c10_npu` 命名空间的包装函数。

## 2. 检测的 API

| 原生 ACL API | 推荐替代 |
|-------------|----------|
| `aclrtSynchronizeStream(stream)` | `c10_npu::stream_synchronize(stream)` 或 `NPUStream::synchronize()` |

## 3. 规则原理

### 3.1 为什么需要这个规则

直接调用 `aclrtSynchronizeStream` 会绕过 PyTorch NPU 的流管理抽象层，导致以下问题：

1. **调试困难**：无法通过 Profiler 跟踪流同步操作
2. **同步调试模式失效**：无法利用同步警告/错误机制
3. **错误处理不一致**：缺乏统一的异常处理机制

### 3.2 c10_npu 包装层的优势

#### 3.2.1 同步调试模式

```cpp
// NPUFunctions.cpp
void stream_synchronize(aclrtStream stream) {
    // 支持同步调试模式，在开发阶段捕获过度同步
    if (C10_UNLIKELY(warning_state().get_sync_debug_mode() != SyncDebugMode::L_DISABLED)) {
        warn_or_error_on_sync();
    }
    ...
}

void warn_or_error_on_sync() {
    if (warning_state().get_sync_debug_mode() == SyncDebugMode::L_ERROR) {
        TORCH_CHECK(false, "called a synchronizing NPU operation", PTA_ERROR(ErrCode::ACL));
    } else if (warning_state().get_sync_debug_mode() == SyncDebugMode::L_WARN) {
        TORCH_NPU_WARN("called a synchronizing NPU operation");
    }
}
```

#### 3.2.2 Profiler 集成

```cpp
void stream_synchronize(aclrtStream stream) {
    ...
#ifndef BUILD_LIBTORCH
    // 自动触发 Profiler 事件跟踪
    const c10_npu::impl::PyCallbackTrigger *trigger = c10_npu::impl::NPUTrace::getTrace();
    if (C10_UNLIKELY(trigger)) {
        trigger->traceNpuStreamSynchronization(reinterpret_cast<uintptr_t>(stream));
    }
#endif
    NPU_CHECK_ERROR(aclrtSynchronizeStream(stream));
}
```

#### 3.2.3 统一错误处理

```cpp
// 使用 NPU_CHECK_ERROR 宏统一处理错误
NPU_CHECK_ERROR(aclrtSynchronizeStream(stream));
// 会自动抛出包含详细信息的异常
```

## 4. 架构图

```
┌─────────────────────────────────────────────────────────────┐
│                    应用层代码                                │
│   (应该使用 c10_npu::stream_synchronize 或 NPUStream)        │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    c10_npu 包装层                            │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ stream_synchronize()                                 │   │
│  │ - 同步调试模式检查 (warn_or_error_on_sync)           │   │
│  │ - Profiler 事件跟踪 (traceNpuStreamSynchronization) │   │
│  │ - 统一错误处理 (NPU_CHECK_ERROR)                     │   │
│  └──────────────────────┬──────────────────────────────┘   │
└─────────────────────────┼───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                    Ascend ACL Runtime API                   │
│                    aclrtSynchronizeStream                   │
└─────────────────────────────────────────────────────────────┘
```

## 5. 白名单文件

以下文件被排除检查，允许直接调用原生 ACL API：

| 文件 | 排除原因 |
|------|---------|
| `torch_npu/csrc/core/npu/NPUFunctions.cpp` | 核心包装函数实现 |
| `torch_npu/csrc/core/npu/NPUStream.cpp` | 流管理底层实现 |
| `torch_npu/csrc/core/npu/NPUCachingAllocator.cpp` | 内存分配器底层实现 |
| `torch_npu/csrc/core/npu/CachingHostAllocator.cpp` | 主机内存分配器 |
| `torch_npu/csrc/core/npu/NPUEvent.cpp` | 事件管理底层实现 |

## 6. 正确用法示例

### 6.1 错误用法

```cpp
// ❌ 错误：直接调用原生 ACL API
aclrtSynchronizeStream(stream);
```

### 6.2 正确用法

```cpp
// ✅ 正确方式 1：使用 c10_npu 包装函数
c10_npu::stream_synchronize(stream);

// ✅ 正确方式 2：使用 NPUStream 对象
c10_npu::NPUStream npu_stream = c10_npu::getCurrentNPUStream();
npu_stream.synchronize();

// ✅ 正确方式 3：获取原生流后使用包装函数
aclrtStream raw_stream = npu_stream.stream();
c10_npu::stream_synchronize(raw_stream);
```

## 7. 与 PyTorch 官方规则对比

| PyTorch 官方规则 | 检测的 API | pytorch-npu 对应规则 |
|-----------------|-----------|---------------------|
| RAWCUDA | `cudaStreamSynchronize` | RAWNPUSTREAM |

**对应关系**：

| CUDA API | Ascend ACL API |
|----------|---------------|
| `cudaStreamSynchronize` | `aclrtSynchronizeStream` |

## 8. 配置位置

规则定义在 `.lintrunner.toml` 文件中：

```toml
[[linter]]
code = 'RAWNPUSTREAM'
include_patterns = ['torch_npu/**']
exclude_patterns = [
    'torch_npu/csrc/core/npu/NPUFunctions.cpp',
    'torch_npu/csrc/core/npu/NPUStream.cpp',
    # ... 其他白名单文件
]
command = [
    'python3',
    'tools/linter/adapters/grep_linter.py',
    '--pattern=aclrtSynchronizeStream\s*\(',
    '--linter-name=RAWNPUSTREAM',
    '--error-name=raw Ascend stream API usage',
    '--error-description=This line calls raw Ascend stream API directly; please use c10_npu::stream_synchronize() or NPUStream::synchronize() instead.',
    '--',
    '@{{PATHSFILE}}'
]
```

## 9. 相关规则

| 规则 | 说明 |
|------|------|
| [RAWNPUDEVICE](./RAWNPUDEVICE.md) | 禁止直接调用原生 Ascend 设备管理 API |

## 10. 参考资料

- [PyTorch 代码静态检查能力详解](../code_linting_guide.md)
- [PyTorch 与 pytorch-npu Linter 规则对比](../lint-comparison.md)
- [NPUStream 实现](../../torch_npu/csrc/core/npu/NPUStream.h)