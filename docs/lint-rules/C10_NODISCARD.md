# C10_NODISCARD 规则详解

## 1. 规则概述

| 属性 | 值 |
|------|-----|
| 规则代码 | `C10_NODISCARD` |
| 优先级 | 高 (High Priority) |
| 规则类型 | C++ 现代化属性检查 |
| 来源 | PyTorch 官方规则，pytorch-npu 迁移 |
| 支持自动修复 | 是 |

**规则目的**：推动使用 C++17 标准属性 `[[nodiscard]]` 替代自定义宏 `C10_NODISCARD`。

## 2. 规则原理

### 2.1 C10_NODISCARD 宏的来源

`C10_NODISCARD` 是 PyTorch 在 C++17 标准化之前定义的兼容性宏，位于 `c10/macros/Macros.h`：

```cpp
// PyTorch 源码中的定义 (torch/headeronly/macros/Macros.h)
#ifndef FBCODE_CAFFE2
/// DEPRECATED: Warn if a type or return value is discarded.
#define C10_NODISCARD [[nodiscard]]

/// DEPRECATED: Suppress an unused variable.
#define C10_UNUSED [[maybe_unused]]
#endif
```

### 2.2 为什么弃用该宏

| 原因 | 说明 |
|------|------|
| **C++17 标准化** | `[[nodiscard]]` 已成为 C++17 标准属性，无需自定义宏 |
| **减少间接层** | 直接使用标准属性更清晰，减少自定义宏的维护成本 |
| **编译器支持** | 现代编译器 (GCC 7+, Clang 3.9+, MSVC 2017+) 原生支持 |
| **代码可读性** | `[[nodiscard]]` 是标准语法，开发者更熟悉 |
| **一致性** | 新代码应使用标准属性，与代码库中已有的 `[[nodiscard]]` 保持一致 |

### 2.3 [[nodiscard]] 属性的作用

`[[nodiscard]]` 属性用于标记函数返回值或类型不应被忽略：

```cpp
// 使用 [[nodiscard]] 后，忽略返回值会产生编译警告
[[nodiscard]] bool important_function();

void bad_usage() {
    important_function();  // 警告: 忽略了 nodiscard 返回值
}

void good_usage() {
    if (important_function()) {  // 正确：使用了返回值
        // ...
    }
}
```

**典型使用场景**：
- 错误码返回值（避免忽略错误）
- 资源获取函数（避免资源泄漏）
- 纯函数/不可变操作
- 状态查询函数

## 3. pytorch-npu 迁移分析

### 3.1 迁移前的代码现状

在 pytorch-npu 中发现以下使用情况：

| 文件 | 使用方式 |
|------|----------|
| `torch_npu/csrc/distributed/Init.cpp:66` | `C10_NODISCARD T* get() const noexcept` |
| `torch_npu/csrc/core/npu/CachingHostAllocator.cpp:552` | `[[nodiscard]] size_t size() const`（已使用标准属性） |

### 3.2 迁移决策依据

**原判断**（lint-comparison.md）：
> pytorch-npu 不独立维护 c10 库，因此不需要此规则。

**新判断**：
> 虽然不独立维护 c10，但项目中存在使用 `C10_NODISCARD` 的代码，应推动使用 C++17 标准属性。

| 维度 | 分析 |
|------|------|
| 代码现状 | 存在 `C10_NODISCARD` 使用 |
| 现代化标准 | 已有代码使用 `[[nodiscard]]` |
| 一致性 | 统一代码风格，弃用旧宏 |
| 无副作用 | pytorch-npu 依赖 PyTorch 的 c10，使用标准属性更规范 |

### 3.3 执行的迁移

```cpp
// 迁移前
C10_NODISCARD T* get() const noexcept {
    return impl_.get();
}

// 迁移后
[[nodiscard]] T* get() const noexcept {
    return impl_.get();
}
```

## 4. 架构图

```
┌─────────────────────────────────────────────────────────────┐
│                    源码分析流程                              │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. grep 扫描 C/C++ 源文件                                  │
│     grep -nEHI "C10_NODISCARD" <files>                      │
│                                                             │
│  2. 发现匹配 → 报告错误                                      │
│     "deprecated C10_NODISCARD macro"                        │
│                                                             │
│  3. 自动修复 (lintrunner -a)                                │
│     sed -r "s/C10_NODISCARD/[[nodiscard]]/g"                │
│                                                             │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                    宏展开对比                                │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  迁移前:                                                     │
│  ┌─────────────────┐                                        │
│  │ C10_NODISCARD   │ ──展开──> [[nodiscard]]                │
│  │ (自定义宏)       │                                        │
│  └─────────────────┘                                        │
│                                                             │
│  迁移后:                                                     │
│  ┌─────────────────┐                                        │
│  │ [[nodiscard]]   │ ──直接使用──> 编译器原生支持            │
│  │ (C++17 标准)    │                                        │
│  └─────────────────┘                                        │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## 5. 正确用法示例

### 5.1 错误用法

```cpp
// ❌ 错误：使用已弃用的自定义宏
C10_NODISCARD bool validate_input(const Tensor& input);
C10_NODISCARD Status process_data();
```

### 5.2 正确用法

```cpp
// ✅ 正确：使用 C++17 标准 [[nodiscard]] 属性
[[nodiscard]] bool validate_input(const Tensor& input);
[[nodiscard]] Status process_data();

// ✅ 正确：也可以用于类/结构体声明
struct [[nodiscard]] ErrorCode {
    int code;
    std::string message;
};

// ✅ 正确：结合其他属性使用
[[nodiscard]] [[deprecated("Use new_function instead")]]
int old_function();
```

### 5.3 实际应用示例

```cpp
// torch_npu/csrc/distributed/Init.cpp
template <typename T>
class IntrusivePtrNoGilDestructor {
    c10::intrusive_ptr<T> impl_;

public:
    // get() 返回裸指针，调用者必须处理返回值
    [[nodiscard]] T* get() const noexcept {
        return impl_.get();
    }

    // 其他方法...
};

// 使用示例
auto ptr = wrapper.get();  // 必须接收返回值
if (ptr) {                 // 正确：使用了返回值
    ptr->do_something();
}
```

## 6. 与 PyTorch 官方规则对比

| 维度 | PyTorch 官方 | pytorch-npu |
|------|-------------|-------------|
| 规则代码 | `C10_NODISCARD` | `C10_NODISCARD` |
| 检查范围 | `**/*.cpp`, `**/*.h` | `torch_npu/csrc/**/*.cpp`, `torch_npu/csrc/**/*.h` |
| 排除文件 | `torch/headeronly/macros/Macros.h` | `third_party/**` |
| 自动修复 | 是 | 是 |
| 迁移状态 | 已完成 | 已完成 |

## 7. 配置位置

规则定义在 `.lintrunner.toml` 文件中：

```toml
[[linter]]
code = 'C10_NODISCARD'
include_patterns = [
    'torch_npu/csrc/**/*.cpp',
    'torch_npu/csrc/**/*.h',
]
exclude_patterns = [
    'third_party/**',
]
command = [
    'python3',
    'tools/linter/adapters/grep_linter.py',
    '--pattern=C10_NODISCARD',
    '--linter-name=C10_NODISCARD',
    '--error-name=deprecated C10_NODISCARD macro',
    '--replace-pattern=s/C10_NODISCARD/[[nodiscard]]/g',
    '--error-description=Use [[nodiscard]] instead of C10_NODISCARD (C++17 standard attribute).',
    '--',
    '@{{PATHSFILE}}'
]
is_formatter = true
```

### 7.1 配置参数说明

| 参数 | 说明 |
|------|------|
| `--pattern=C10_NODISCARD` | grep 搜索的正则表达式 |
| `--linter-name=C10_NODISCARD` | Linter 标识符 |
| `--error-name=deprecated C10_NODISCARD macro` | 错误名称 |
| `--replace-pattern=s/C10_NODISCARD/[[nodiscard]]/g` | sed 替换模式（自动修复） |
| `--error-description` | 错误描述信息 |
| `is_formatter = true` | 标记为格式化器（支持自动修复） |

## 8. 本地使用

```bash
# 初始化 linter
cd /path/to/pytorch-npu
lintrunner init

# 只检查 C10_NODISCARD 规则
lintrunner --take C10_NODISCARD

# 自动修复所有 C10_NODISCARD 问题
lintrunner -a --take C10_NODISCARD

# 增量检查（只检查变更文件）
lintrunner -m origin/main --take C10_NODISCARD
```

## 9. 相关规则

| 规则 | 说明 |
|------|------|
| `C10_UNUSED` | C10_UNUSED 宏弃用检查（建议使用 `[[maybe_unused]]`） |

**注意**：`C10_UNUSED` 规则目前未添加到 pytorch-npu，因为 pytorch-npu 不独立维护 c10 库。如果项目中有相关使用，可参照本规则添加。

## 10. 参考资料

- [C++17 [[nodiscard]] 属性](https://en.cppreference.com/w/cpp/language/attributes/nodiscard)
- [PyTorch 代码静态检查能力详解](../code_linting_guide.md)
- [PyTorch 与 pytorch-npu Linter 规则对比](../lint-comparison.md)
- [PyTorch Macros.h 源码](https://github.com/pytorch/pytorch/blob/main/torch/headeronly/macros/Macros.h)