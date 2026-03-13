# pytorch-npu 静态检查规则详解

本目录包含 pytorch-npu 项目自定义 Linter 规则的详细文档。

## 概述

pytorch-npu 基于 lintrunner 框架实现代码静态检查，除了继承 PyTorch 官方的 Linter 规则外，还新增了针对 Ascend NPU 的专用规则，并从 PyTorch 迁移了部分 C++ 现代化检查规则。

## 规则列表

### NPU Ascend Runtime API 检查

| 规则 | 说明 | 优先级 |
|------|------|--------|
| [RAWNPUDEVICE](./RAWNPUDEVICE.md) | 禁止直接调用原生 Ascend 设备管理 API | 高 |
| [RAWNPUSTREAM](./RAWNPUSTREAM.md) | 禁止直接调用原生 Ascend 流同步 API | 高 |

### C++ 现代化属性检查

| 规则 | 说明 | 优先级 |
|------|------|--------|
| [C10_NODISCARD](./C10_NODISCARD.md) | 推动使用 C++17 标准 `[[nodiscard]]` 属性 | 高 |

## 与 PyTorch 官方规则对比

### Ascend Runtime API 检查

| PyTorch 官方规则 | 检测的 CUDA API | pytorch-npu 对应规则 | 检测的 Ascend API |
|-----------------|----------------|---------------------|------------------|
| RAWCUDA | `cudaStreamSynchronize` | RAWNPUSTREAM | `aclrtSynchronizeStream` |
| RAWCUDADEVICE | `cudaSetDevice`, `cudaGetDevice` | RAWNPUDEVICE | `aclrtSetDevice`, `aclrtGetDevice`, `aclrtSynchronizeDevice` |

**pytorch-npu 额外覆盖**：`aclrtSynchronizeDevice` 比 PyTorch 官方规则更全面。

### C++ 现代化属性检查

| PyTorch 官方规则 | 检测内容 | pytorch-npu 状态 |
|-----------------|---------|-----------------|
| C10_NODISCARD | 使用 `C10_NODISCARD` 宏替代 `[[nodiscard]]` | ✅ 已迁移 |
| C10_UNUSED | 使用 `C10_UNUSED` 宏替代 `[[maybe_unused]]` | 未迁移（pytorch-npu 不独立维护 c10） |

## 规则设计原则

### 1. 抽象层封装

所有 Ascend Runtime API 调用应通过 `c10_npu` 命名空间的包装函数进行，以确保：

- **性能优化**：线程本地缓存、延迟设置
- **状态管理**：设备状态跟踪、资源管理
- **调试支持**：Profiler 集成、同步调试模式
- **错误处理**：统一的异常处理机制

### 2. 白名单机制

对于必须直接调用原生 API 的场景（如包装层实现本身），通过白名单机制排除检查。

## 相关文档

- [代码静态检查指南](../code_linting_guide.md)
- [PyTorch 与 pytorch-npu Linter 对比](../lint-comparison.md)

## 配置文件

规则定义在项目根目录的 `.lintrunner.toml` 文件中。

## 本地使用

```bash
# 初始化 linter
lintrunner init

# 运行所有检查
lintrunner

# 只运行 NPU 相关规则
lintrunner --take RAWNPUDEVICE,RAWNPUSTREAM

# 只运行 C++ 现代化检查
lintrunner --take C10_NODISCARD

# 自动修复可修复的问题
lintrunner -a

# 增量检查（只检查变更文件）
lintrunner -m origin/main
```