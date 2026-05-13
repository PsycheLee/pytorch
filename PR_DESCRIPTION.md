# PR — v2.11.0

## 标题

为 torch.fx.Node.replace_input_with 测试用例添加 NPU 适配 patch

## 描述

### 做了什么

添加 `test_upstream/test/test_fx.py.patch` 以适配上游的 `torch.fx.Node.replace_input_with` 测试用例，使其支持 NPU。

### 为什么

上游的 `test/test_fx.py::TestFX::test_replace_input` 仅使用 CPU 张量验证 `torch.fx.Node.replace_input_with`。为确保该 API 在 Ascend 910B NPU 上行为一致，需要在 NPU 设备上运行张量操作。

### 修改内容

- 添加 `import torch_npu` 以启用 NPU 设备支持。
- 将 `torch.randn(33, 44)` 和 `torch.randn(11, 22)` 改为 `.npu()`，使 `torch.relu` 通过 patched `GraphModule` 在 NPU 上执行。

### 测试

在 Ascend 910B 上使用 torch 2.11.0 + torch_npu 2.11.0rc1 测试，直接运行 patched 后的上游 `test/test_fx.py`：

```
test_replace_input (test_fx.TestFX.test_replace_input) ... ok

----------------------------------------------------------------------
Ran 1 test in 0.408s

OK
```