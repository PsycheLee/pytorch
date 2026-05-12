# torch_npu 中的 LibTorch Stable ABI 说明

本文档面向 `torch_npu` 仓库本身，描述 LibTorch Stable ABI 功能在本仓中的代码路径、
生成文件、构建脚本和测试入口，重点是给仓库实现和后续维护提供直接参考。

## 这篇文档解决什么问题

当你遇到下面这些场景时，可以先看这篇说明：

- 开发基于 stable ABI 的 C++ 自定义算子；
- 理解 NPU C shim 接口在本仓中是如何暴露出来的；
- 梳理这项功能的代码生成、构建、打包和测试路径；
- 找到可直接参考的仓库内实现文件。

如果你只是想看普通 `libtorch_npu` 推理示例，可以先看
`examples/libtorch_npu/`。那个目录是常规 LibTorch 使用路径，不是 stable ABI
专题本身。

## 从仓库实现看这项功能

本仓中的 LibTorch Stable ABI 功能可以拆成四层来看：

1. 扩展编译时会用到的 stable C++ 注册和包装头文件，例如
   `torch/csrc/stable/*` 与 `torch/headeronly/*`；
2. `torch_npu/csrc/inductor/aoti_torch/c/shim.h` 中的基础 NPU C shim 层；
3. `torch_npu/csrc/inductor/aoti_torch/generated/c_shim_npu.h` 中自动生成的
   NPU 算子 shim；
4. `build_libtorch_npu.py`、`torch_npu/utils/cpp_extension.py`、
   `test/cpp_extensions/*` 等构建、打包和测试粘合层。

阅读代码时，把这四层分开看会更清楚：头文件定义可调用表面，生成 shim 负责暴露
NPU 算子入口，脚本和测试则说明这项功能在仓库中应该如何被构建和使用。

## 本仓中与 stable ABI 直接相关的组成

### 1. 基础 NPU shim

`torch_npu/csrc/inductor/aoti_torch/c/shim.h`

这是本仓 stable ABI 功能在 NPU 侧的基础 C ABI 入口层，主要提供：

- `AtenTensorHandle` 等不透明句柄；
- `aoti_torch_device_type_npu()`；
- `aoti_torch_abi_version()`；
- `aoti_torch_get_size`、`aoti_torch_get_stride`、`aoti_torch_get_dtype`、
  `aoti_torch_delete_tensor_object` 等底层张量接口。

这个文件围绕“不透明句柄 + 显式错误码”来组织接口，使调用端不需要直接依赖内部
张量数据结构。

### 2. 自动生成的 NPU 算子 shim

`torch_npu/csrc/inductor/aoti_torch/generated/c_shim_npu.h`

它由下面这个生成器产出：

- `torchnpugen/gen_npu_c_shim.py`

该头文件暴露 `aoti_torch_npu_*` 入口，用于承接本仓代码生成管线选中的 NPU 算子子集。
在实际使用中，这一层承担的是 stable ABI 侧代码与 NPU backend 执行路径之间的桥接作用。

### 3. 运行时辅助工具

`torch_npu/csrc/inductor/aoti_runtime/utils.h`

如果你直接调用 shim 接口，这个文件很重要，里面提供了：

- `AOTI_TORCH_ERROR_CODE_CHECK(...)`
- `RAIIAtenTensorHandle`
- `MaybeOwningAtenTensorHandle`

这些工具主要解决两件事：错误码检查，以及 `AtenTensorHandle` 生命周期管理。

### 4. C++ 扩展构建辅助

`torch_npu/utils/cpp_extension.py`

其中的 `NpuExtension(...)` 是本仓用于构建 Python 加载型 C++ 扩展的辅助入口，会自动补齐：

- `torch_npu` 的 include 路径；
- ACL / HCCL 的 include 路径；
- 扩展构建所需的 include / library 路径；
- `torch`、`torch_cpu`、`torch_python`、`torch_npu` 等链接库。

当扩展同时需要 stable ABI 头文件和 `torch_npu` 头文件时，这是最直接的构建入口。

### 5. 端到端样例与测试

最直接的参考文件在这里：

- `test/cpp_extensions/test_stable_libtorch.cpp`
- `test/cpp_extensions/setup.py`
- `test/cpp_extensions/test/test_stable_libtorch.py`

这些文件展示了仓库内的典型使用方式：编译 stable ABI 扩展、注册自定义算子、加载
构建产物，并在 NPU 上执行对应算子。

## 构建与打包路径

### Python 扩展构建路径

对于 Python 加载型扩展，直接使用：

```python
from torch_npu.utils.cpp_extension import NpuExtension
```

这样可以让 include 和 library 配置保持与仓库当前布局一致。

### 源码打包路径

执行：

```bash
python build_libtorch_npu.py
```

这个脚本会构建 C++ 产物，并整理出一个 `libtorch_npu/` 目录，包含：

- `libtorch_npu/include/torch_npu/...` 下的头文件；
- `libtorch_npu/lib` 下的动态库；
- `libtorch_npu/share/cmake/Torch_npu` 下的 CMake 配置。

其中，头文件复制步骤会包含 `torch_npu/csrc/inductor/**/*.h`，因此 shim 相关头文件也会
一起进入导出的 `libtorch_npu` 目录布局。

在编译和运行 NPU 代码前，请先初始化 Ascend 环境：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 一个最小的 stable ABI + NPU shim 示例

stable 注册宏和 NPU 算子入口可以像下面这样组合：

```cpp
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <torch_npu/csrc/inductor/aoti_torch/generated/c_shim_npu.h>

using torch::stable::Tensor;

Tensor my_abs(Tensor self) {
    AtenTensorHandle ret0 = nullptr;
    auto err = aoti_torch_npu_abs(self.get(), &ret0);
    if (err != AOTI_TORCH_SUCCESS) {
        throw std::runtime_error("aoti_torch_npu_abs failed");
    }
    return Tensor(ret0);
}

STABLE_TORCH_LIBRARY_FRAGMENT(myops, m) {
    m.def("my_abs(Tensor self) -> Tensor");
}

STABLE_TORCH_LIBRARY_IMPL(myops, CompositeExplicitAutograd, m) {
    m.impl("my_abs", TORCH_BOX(&my_abs));
}
```

这个模式在 `test/cpp_extensions/test_stable_libtorch.cpp` 中会重复出现。

## 实践建议

### 当前实现里已有稳定包装层时，优先走包装层

如果当前实现已经通过 `torch::stable::*` 或 `torch::headeronly::*` 暴露了能力，
优先使用这层接口。只有在明确需要 NPU shim 入口时，再直接调用
`aoti_torch_npu_*`。

### 把 `aoti_torch_npu_*` 当成“错误码 API”

这类函数返回的是 `AOTITorchError`，不是异常。调用端应该显式检查返回值，或者统一
封装检查辅助函数。

### 让构建输入与当前分支和产物布局保持一致

这项功能依赖生成头文件、导出的 `libtorch_npu` 目录布局，以及扩展构建参数的组合。
实践上，如果这些输入都来自同一仓库分支和同一批构建产物，问题会更容易定位。

### 不要默认每个 NPU 算子都有生成 shim

`c_shim_npu.h` 是面向特定算子子集自动生成的。如果某个算子没有出现在这里，优先检查：

- 生成器本身；
- 选中的算子集合；
- backend 支持路径。

## 可继续参考的文件

- `examples/libtorch_npu/CMakeLists.txt`
- `examples/libtorch_hccl/README_HCCL.md`
- `torch_npu/csrc/libs/README.md`
- `torchnpugen/gen_npu_c_shim.py`
- `test/cpp_extensions/test_stable_libtorch.cpp`
