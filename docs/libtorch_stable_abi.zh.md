# torch_npu 中的 LibTorch Stable ABI 说明

本文档是在上游 PyTorch `LibTorch Stable ABI` 官方说明的基础上，结合
`torch_npu` 仓库现状整理的一份项目内导读，重点说明：

- 在 `torch_npu` 中哪些代码与 stable ABI 直接相关；
- 如何把上游 stable ABI 和 NPU 侧 C shim 组合起来使用；
- 在本仓库中可以参考哪些现成实现、测试和构建入口。

上游官方文档请优先阅读：

- https://docs.pytorch.org/docs/2.11/notes/libtorch_stable_abi.html

## 这篇文档解决什么问题

当你遇到下面这些场景时，可以先看这篇说明：

- 你要写一个使用 LibTorch stable ABI 的 C++ 自定义算子；
- 你希望这个扩展同时能够调用 `torch_npu` 提供的 NPU 算子能力；
- 你想弄清楚本仓里 `stable ABI`、`AOTI shim`、`libtorch_npu` 之间的关系；
- 你需要找到仓库里现成的 stable ABI 测试样例。

如果你只是想看普通 `libtorch_npu` 推理示例，可以先看
`examples/libtorch_npu/`。那个目录演示的是常规 LibTorch 用法，不是 stable ABI
专题。

## 它和上游 PyTorch Stable ABI 的关系

`torch_npu` 并没有重新定义一套独立的 stable ABI，而是在上游能力之上补充了
NPU 相关部分：

1. `torch/csrc/stable/*`、`torch/headeronly/*` 这类 stable ABI 头文件来自已安装
   的 `torch`。
2. `torch_npu` 额外提供了 NPU 侧的 C shim 和自动生成的 NPU 算子 shim。
3. `torch_npu` 的构建和打包逻辑负责把这些头文件、库文件整理成可供扩展使用的
   形式。

所以，使用规则仍然优先遵循上游 stable ABI 约束：

- 能用 `torch::stable::*`、`torch::headeronly::*` 就不要直接依赖 `at::` /
  `c10::`；
- 自定义算子注册优先使用 `STABLE_TORCH_LIBRARY`、
  `STABLE_TORCH_LIBRARY_IMPL` 和 `TORCH_BOX`；
- 把 stable ABI 看成“刻意收窄的稳定接口”，不要把它当成完整 LibTorch 的平替。

## 本仓中与 stable ABI 直接相关的组成

### 1. 基础 NPU shim

`torch_npu/csrc/inductor/aoti_torch/c/shim.h`

这是本仓 NPU 侧 stable C ABI 的基础头文件，延续了上游 AOTInductor C shim 的思路。
它主要提供：

- `AtenTensorHandle` 等不透明句柄；
- `aoti_torch_device_type_npu()`；
- `aoti_torch_abi_version()`；
- `aoti_torch_get_size`、`aoti_torch_get_stride`、`aoti_torch_get_dtype`、
  `aoti_torch_delete_tensor_object` 等底层张量接口。

这个头文件本身就明确写了设计目标：让编译出的二进制不要直接绑定不稳定的
`aten/c10` C++ 数据结构。

### 2. 自动生成的 NPU 算子 shim

`torch_npu/csrc/inductor/aoti_torch/generated/c_shim_npu.h`

它由下面这个生成器产出：

- `torchnpugen/gen_npu_c_shim.py`

该头文件暴露大量 `aoti_torch_npu_*` 入口，用于调用 NPU 侧支持的算子。生成策略
不是“把所有算子全导出一遍”，而是基于：

- AOTI / fallback 需要的算子集合；
- 当前 NPU backend 实际支持的算子集合。

另外，生成器采用的是 NPU backend 的静态分发路径，因此这批 shim 更适合明确的
NPU 执行场景，而不是通用 dispatcher 替代品。

### 3. 运行时辅助工具

`torch_npu/csrc/inductor/aoti_runtime/utils.h`

如果你直接调用 C shim，这个文件很有用，里面提供了：

- `AOTI_TORCH_ERROR_CODE_CHECK(...)`
- `RAIIAtenTensorHandle`
- `MaybeOwningAtenTensorHandle`

它们主要用于错误码检查和 `AtenTensorHandle` 生命周期管理。

### 4. C++ 扩展构建辅助

`torch_npu/utils/cpp_extension.py`

其中的 `NpuExtension(...)` 会自动补齐：

- `torch_npu` 的 include 路径；
- ACL / HCCL 的 include 路径；
- PyTorch 的 include / library 路径；
- `torch`、`torch_cpu`、`torch_python`、`torch_npu` 等链接库。

如果你要构建一个由 Python 加载的 C++ 扩展，这通常是最省事的入口。

### 5. 仓库内现成的 stable ABI 测试样例

最直接的参考文件在这里：

- `test/cpp_extensions/test_stable_libtorch.cpp`
- `test/cpp_extensions/setup.py`
- `test/cpp_extensions/test/test_stable_libtorch.py`

它们展示了本仓对 stable ABI 自定义算子的典型用法：如何编译、如何注册、如何在
NPU 上加载和执行。

## 构建与安装路径

常见有两种方式。

### 方式一：使用已安装的 `torch` 和 `torch_npu`

安装版本匹配的 `torch` 与 `torch_npu` 后，直接使用
`torch_npu.utils.cpp_extension.NpuExtension` 来构建扩展。

这种方式更适合 Python 侧加载的扩展开发。

### 方式二：从源码构建 `libtorch_npu`

执行：

```bash
python build_libtorch_npu.py
```

这个脚本会构建 C++ 产物，并整理出一个 `libtorch_npu/` 目录。它会把：

- 头文件复制到 `libtorch_npu/include/torch_npu/...`
- 动态库复制到 `libtorch_npu/lib`
- CMake 配置复制到 `libtorch_npu/share/cmake/Torch_npu`

其中，`copy_hpp()` 会把 `torch_npu/csrc/inductor/**/*.h` 一并打入安装目录，所以
NPU shim 头文件也会随 `libtorch_npu` 导出。

在编译和运行 NPU 代码前，请先初始化 Ascend 环境：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 一个最小的 stable ABI + NPU shim 示例

上游 stable ABI 宏来自 `torch`，NPU 算子入口来自 `torch_npu`：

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

这个模式在 `test/cpp_extensions/test_stable_libtorch.cpp` 里有大量实际样例。

## 给 torch_npu 使用者的实践建议

### 优先用上游 stable C++ 包装层

如果某个能力已经能通过 `torch::stable::*` 直接表达，优先使用它。只有在确实需要
NPU 特定入口时，再直接调用 `aoti_torch_npu_*`。

### 把 `aoti_torch_npu_*` 当成“错误码 API”

这类函数不会像普通 C++ API 那样抛异常，而是返回 `AOTITorchError`。调用端应该
显式检查返回值，或者统一封装一个检查辅助函数。

### `torch` 和 `torch_npu` 版本要配套

上游 stable ABI 文档中的兼容性承诺，主要针对上游 stable ABI 表面本身。对于
`torch_npu` 额外增加的 NPU 侧接口，实践上仍然应该让 `torch` 与 `torch_npu`
保持同一发布分支，例如 `2.11.x` 对 `2.11.x`。

### 不要默认每个 NPU 算子都有 stable shim

`c_shim_npu.h` 是由代码生成得到的，只覆盖生成管线挑选出的那部分算子。若某个
算子没有对应入口，优先检查：

- `torchnpugen/gen_npu_c_shim.py`
- 当前 backend 是否支持该算子
- 它是否属于 fallback / AOTI 需要导出的范围

## 可继续参考的文件

- `examples/libtorch_npu/CMakeLists.txt`
- `examples/libtorch_hccl/README_HCCL.md`
- `torch_npu/csrc/libs/README.md`
- `torchnpugen/gen_npu_c_shim.py`
- `test/cpp_extensions/test_stable_libtorch.cpp`

