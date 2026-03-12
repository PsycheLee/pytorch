# RAWNPUDEVICE 规则详解

## 1. 规则概述

| 属性 | 值 |
|------|-----|
| 规则代码 | `RAWNPUDEVICE` |
| 优先级 | 高 (High Priority) |
| 规则类型 | 设备管理 API 检查 |
| 来源 | pytorch-npu 自定义规则 |

**规则目的**：禁止直接调用原生 Ascend 设备管理 API，强制使用 `c10_npu` 命名空间的包装函数。

## 2. 检测的 API

| 原生 ACL API | 推荐替代 |
|-------------|----------|
| `aclrtSetDevice(device)` | `c10_npu::SetDevice(device)` 或 `c10_npu::set_device(device)` |
| `aclrtGetDevice(&device)` | `c10_npu::GetDevice(&device)` 或 `c10_npu::current_device()` |
| `aclrtSynchronizeDevice()` | `c10_npu::device_synchronize()` |

## 3. 规则原理

### 3.1 为什么需要这个规则

直接调用原生 ACL API 会绕过 PyTorch NPU 的设备管理抽象层，导致以下问题：

1. **性能损失**：无法利用线程本地缓存优化
2. **状态不同步**：设备状态与框架内部状态不一致
3. **调试困难**：无法通过 Profiler 跟踪设备操作
4. **错误处理不一致**：缺乏统一的异常处理机制

### 3.2 c10_npu 包装层的优势

#### 3.2.1 线程本地缓存优化

```cpp
// NPUFunctions.cpp
static thread_local int local_device = -1;  // 线程本地缓存

aclError GetDevice(int32_t *device) {
    // 优先从缓存读取，避免频繁调用 ACL 接口
    if (local_device >= 0) {
        *device = local_device;
        return ACL_ERROR_NONE;
    }
    // 仅在缓存未命中时调用底层 API
    aclError err = aclrtGetDevice(device);
    ...
}
```

#### 3.2.2 设备状态跟踪

```cpp
// NPUFunctions.cpp
static std::unordered_map<int8_t, aclrtContext> used_devices;  // 跟踪已使用的设备

aclError SetDevice(c10::DeviceIndex device) {
    aclError err = aclrtSetDevice(device);
    if (err == ACL_ERROR_NONE) {
        local_device = device;  // 更新缓存
        // 记录设备上下文，用于后续资源管理
        if (used_devices.find(local_device) == used_devices.end()) {
            NPU_CHECK_ERROR_WITHOUT_UCE(aclrtGetCurrentContext(&used_devices[local_device]));
        }
    }
    return err;
}
```

#### 3.2.3 延迟设置支持

```cpp
// 支持延迟设备设置，优化初始化流程
thread_local int targetDeviceIndex = -1;

aclError MaybeSetDevice(c10::DeviceIndex device) {
    if (isDeviceCtxActive(device)) {
        NPU_CHECK_ERROR_WITHOUT_UCE(SetDevice(device));
    } else {
        targetDeviceIndex = device;  // 延迟设置
    }
    return ACL_ERROR_NONE;
}
```

#### 3.2.4 线程亲和性绑定

```cpp
aclError SetDevice(c10::DeviceIndex device) {
    if (c10_npu::NeedMainThreadBind()) {
        c10_npu::SetThreadAffinity(device);  // CPU-NPU 亲和性优化
    }
    ...
}
```

#### 3.2.5 Profiler 集成

```cpp
void device_synchronize() {
    NPU_CHECK_ERROR_WITHOUT_UCE(c10_npu::acl::AclrtSynchronizeDeviceWithTimeout());
#ifndef BUILD_LIBTORCH
    // 自动触发 Profiler 事件跟踪
    const c10_npu::impl::PyCallbackTrigger* trigger = c10_npu::impl::NPUTrace::getTrace();
    if (C10_UNLIKELY(trigger)) {
        trigger->traceNpuDeviceSynchronization();
    }
#endif
}
```

## 4. 架构图

```
┌─────────────────────────────────────────────────────────────┐
│                    应用层代码                                │
│   (应该使用 c10_npu::SetDevice/GetDevice/device_synchronize) │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    c10_npu 包装层                            │
│  ┌─────────────────┐  ┌─────────────────┐  ┌──────────────┐ │
│  │ SetDevice()     │  │ GetDevice()     │  │ device_      │ │
│  │ - 线程本地缓存  │  │ - 线程本地缓存  │  │ synchronize()│ │
│  │ - 设备跟踪      │  │ - 延迟设置支持  │  │ - Profiler   │ │
│  │ - 亲和性绑定    │  │                 │  │   跟踪       │ │
│  └────────┬────────┘  └────────┬────────┘  └──────┬───────┘ │
└───────────┼────────────────────┼─────────────────┼─────────┘
            │                    │                 │
            ▼                    ▼                 ▼
┌─────────────────────────────────────────────────────────────┐
│                    Ascend ACL Runtime API                   │
│         aclrtSetDevice  │  aclrtGetDevice  │  aclrtSync...  │
└─────────────────────────────────────────────────────────────┘
```

## 5. 白名单文件

以下文件被排除检查，允许直接调用原生 ACL API：

| 文件 | 排除原因 |
|------|---------|
| `torch_npu/csrc/core/npu/NPUFunctions.cpp` | 核心包装函数实现 |
| `torch_npu/csrc/core/npu/NPUCachingAllocator.cpp` | 内存分配器底层实现 |
| `torch_npu/csrc/core/npu/CachingHostAllocator.cpp` | 主机内存分配器 |
| `torch_npu/csrc/core/npu/NPUEvent.cpp` | 事件管理底层实现 |
| `torch_npu/csrc/core/npu/impl/NPUGuardImpl.cpp` | Guard 实现底层 |
| `torch_npu/csrc/core/npu/Module.cpp` | 模块初始化 |
| `torch_npu/csrc/aten/InitNpuBindings.cpp` | 底层绑定初始化 |
| `torch_npu/csrc/inductor/aoti_runtime/model.h` | AOTI 运行时，独立部署环境 |
| `torch_npu/csrc/core/npu/sys_ctrl/npu_sys_ctrl.cpp` | 系统控制初始化 |

### 5.1 特殊白名单说明

#### AOTI 运行时 (`model.h`)

AOTI (Ahead-Of-Time Inductor) 运行时是独立部署环境，生成的代码无法依赖完整的 c10_npu 运行时库，因此需要直接调用底层 ACL API：

```cpp
// model.h - AOTI 环境特殊处理
#ifdef USE_NPU
    if (device_idx_ == -1) {
        AOTI_RUNTIME_DEVICE_CHECK(aclrtSetDevice(0));
        AOTI_RUNTIME_DEVICE_CHECK(aclrtGetDevice(&device_idx_));
    } else {
        AOTI_RUNTIME_DEVICE_CHECK(aclrtSetDevice(device_idx_));
    }
#endif
```

#### 系统控制初始化 (`npu_sys_ctrl.cpp`)

系统控制器初始化逻辑在 `c10_npu::SetDevice` 等包装函数完全可用之前执行：

```cpp
// npu_sys_ctrl.cpp - 初始化阶段的特殊处理
if (!c10_npu::is_lazy_set_device()) {
    auto ret = aclrtGetDevice(&device_id_);  // 包装层可能未初始化
    if (ret != ACL_ERROR_NONE) {
        device_id_ = (device_id == -1) ? 0 : device_id;
        NPU_CHECK_ERROR(c10_npu::SetDevice(device_id_));
    }
}
```

## 6. 正确用法示例

### 6.1 错误用法

```cpp
// ❌ 错误：直接调用原生 ACL API
aclrtSetDevice(0);
int device;
aclrtGetDevice(&device);
aclrtSynchronizeDevice();
```

### 6.2 正确用法

```cpp
// ✅ 正确：使用 c10_npu 包装函数

// 设置设备
c10_npu::SetDevice(0);
// 或
c10_npu::set_device(0);

// 获取当前设备
int device;
c10_npu::GetDevice(&device);
// 或
auto device = c10_npu::current_device();

// 同步设备
c10_npu::device_synchronize();
```

## 7. 与 PyTorch 官方规则对比

| PyTorch 官方规则 | 检测的 API | pytorch-npu 对应规则 |
|-----------------|-----------|---------------------|
| RAWCUDA | `cudaStreamSynchronize` | RAWNPUSTREAM |
| RAWCUDADEVICE | `cudaSetDevice`, `cudaGetDevice` | RAWNPUDEVICE |

**pytorch-npu 额外覆盖**：`aclrtSynchronizeDevice` 比 PyTorch 官方规则更全面。

## 8. 配置位置

规则定义在 `.lintrunner.toml` 文件中：

```toml
[[linter]]
code = 'RAWNPUDEVICE'
include_patterns = ['torch_npu/**']
exclude_patterns = [
    'torch_npu/csrc/core/npu/NPUFunctions.cpp',
    'torch_npu/csrc/core/npu/NPUCachingAllocator.cpp',
    # ... 其他白名单文件
]
command = [
    'python3',
    'tools/linter/adapters/grep_linter.py',
    '--pattern=(aclrtSetDevice|aclrtGetDevice|aclrtSynchronizeDevice)\(',
    '--linter-name=RAWNPUDEVICE',
    '--error-name=raw Ascend API usage',
    '--error-description=This line calls raw Ascend APIs directly; please use c10_npu wrappers (SetDevice, GetDevice, current_device, device_synchronize) instead.',
    '--',
    '@{{PATHSFILE}}'
]
```

## 9. 相关规则

| 规则 | 说明 |
|------|------|
| [RAWNPUSTREAM](./RAWNPUSTREAM.md) | 禁止直接调用原生 Ascend 流同步 API |

## 10. 参考资料

- [PyTorch 代码静态检查能力详解](../code_linting_guide.md)
- [PyTorch 与 pytorch-npu Linter 规则对比](../lint-comparison.md)
- [c10_npu 命名空间实现](../../torch_npu/csrc/core/npu/NPUFunctions.h)