# PyTorch 2.7.1 FSDP 测试在 NPU 上保持 CUDA 语义的适配方案

> 目标：在保持 PyTorch CUDA 风格原语（如 `fully_shard`、`model.to(device)` 等）不变的前提下，使 `test_root_move_forward_input_to_device` 等 FSDP 测试能在 NPU 环境（torch_npu）下通过。

- 测试用例路径：`/home/h50057456/pytorch-2.7.1/test`
- PyTorch 源码路径：`/home/h50057456/pytorch-2.7.1/`
- torch_npu 源码路径：`/home/h50057456/torch_npu`
- Python 版本：Python 3.11（可执行：`/usr/local/python311/bin/python3`）

---

## 一、当前失败现象与根因

### 1.1 失败复现命令

```bash
CI= /usr/local/python311/bin/python3 \
  pytorch-2.7.1/test/distributed/_composable/fsdp/test_fully_shard_training.py \
  -k test_root_move_forward_input_to_device
```

运行输出的核心错误为：

```text
AssertionError: Expects cuda:0 but got npu:0
```

### 1.2 相关测试代码

文件：`pytorch-2.7.1/test/distributed/_composable/fsdp/test_fully_shard_training.py`

节选：

```python
from torch.testing._internal.common_cuda import TEST_CUDA
...
TEST_CUDA = True


class TestFullyShardForwardInputs(FSDPTestMultiThread):
    @property
    def world_size(self) -> int:
        return 2

    @unittest.skipIf(not TEST_CUDA, "no cuda")
    def test_root_move_forward_input_to_device(self):
        device = torch.device("cuda", 0)

        class ParamlessModule(nn.Module):
            def forward(self, x: torch.Tensor, ys: tuple[torch.Tensor, ...]):
                # Check that FSDP moved the inputs to GPU, including recursing
                # into the tuple data structure
                assert x.device == device, f"Expects {device} but got {x.device}"
                assert (
                    ys[0].device == device
                ), f"Expects {device} but got {ys[0].device}"
                assert (
                    ys[1].device == device
                ), f"Expects {device} but got {ys[1].device}"
                y = ys[0] + ys[1]
                return x + y + 1

        model = ParamlessModule()
        fully_shard(model)
        x = torch.randn((3,))
        ys = (torch.randn((3,)), torch.randn((3,)))
        self.assertEqual(x.device, torch.device("cpu"))
        self.assertEqual(ys[0].device, torch.device("cpu"))
        self.assertEqual(ys[1].device, torch.device("cpu"))
        model(x, ys)
```

这里有几点关键：

1. 测试硬编码 `device = torch.device("cuda", 0)`，并用 `assert x.device == device` 检查 FSDP 是否把输入迁移到 GPU。
2. 测试类 `TestFullyShardForwardInputs` 继承自 `FSDPTestMultiThread`，用于在多线程环境下模拟分布式。
3. 文件顶部把 `TEST_CUDA` 强行设为 `True`，即便真实环境未必有 CUDA。

### 1.3 torch_npu 环境行为

在 NPU 环境下，`torch_npu` 做了大量 CUDA→NPU 的适配和 Monkey‑patch：

- `torch_npu/contrib/transfer_to_npu.py` 中：
  - 替换 `torch.cuda.*` 到 `torch_npu.npu.*`；
  - 提示：“The torch.Tensor.cuda and torch.nn.Module.cuda are replaced with torch.Tensor.npu and torch.nn.Module.npu...” 等；
  - 修改分布式后端为 `hccl`。

同时，分布式适配在：

- `torch_npu/torch_npu/distributed/distributed_c10d.py` 中，将 `torch.distributed` 部分接口替换为 NPU 版本（HCCL 后端）。

真实运行时，FSDP 在 NPU 上会把模型及输入张量放到 `npu:0`，因此：

- 期望值：`device = torch.device("cuda", 0)`；
- 实际值：`x.device == torch.device("npu", 0)`；
- 于是断言失败：`Expects cuda:0 but got npu:0`。

### 1.4 约束与目标

1. **希望保持 CUDA 原语**：
   - 即继续使用 PyTorch 标准 API：`model.to(device)`、`fully_shard(model)`、`torch.distributed.*` 等；
   - 不希望在测试里大量写 `.npu()` 这种 NPU 特有调用。

2. **需要在 NPU 环境下通过测试**：
   - 至少要让 `test_root_move_forward_input_to_device` 在 NPU 上通过；
   - 理想情况下，同类 FSDP 测试也能用类似方法适配。

3. **不希望破坏 PyTorch 的设备语义**：
   - 不希望出现“`torch.device("cuda", 0) == torch.device("npu", 0)`”这种违背直觉的行为；
   - 不希望对 `torch.device` 本身做危险的 Monkey-patch，避免引入隐蔽 bug。

---

## 二、可选方案对比

### 2.1 方案 A：在 torch_npu 侧深度拦截 Cuda Device（激进，不推荐）

**思路**：

- 在 `torch_npu` 的初始化阶段 Monkey‑patch `torch.device` 或相关逻辑；
- 让 `torch.device("cuda", 0)` 实际返回一个“伪装成 CUDA 的 NPU 设备”，或者在 `Tensor.device`/`device.__eq__` 中特殊处理，让 NPU 设备与 CUDA 设备比较时视为相等。

**可能做法示例**（仅为说明风险，不建议落地）：

```python
orig_device = torch.device

class _PatchedDevice(torch.device):
    def __eq__(self, other):
        if isinstance(other, torch.device):
            # 把 cuda 和 npu 人为视为相等（极不推荐）
            if (self.type, other.type) in (("cuda", "npu"), ("npu", "cuda")):
                return self.index == other.index
        return super().__eq__(other)


def device_patch(*args, **kwargs):
    return _PatchedDevice(*args, **kwargs)


torch.device = device_patch
```

**优点**：

- 理论上可以在不改 PyTorch 测试代码的情况下让断言通过。

**严重问题**：

1. 破坏了 `torch.device` 的基本语义：
   - 上游所有依赖 `device.type`、设备类型判断的逻辑都可能行为异常；
   - 例如分布式通信、缓存 key、环境配置都可能依赖设备类型区分 CUDA 与 NPU。

2. 难以维护与调试：
   - 今后如果 PyTorch 或 torch_npu 升级，任何内部对设备相等性的假设都可能被打破；
   - 很难说服上游接受此类补丁。

**结论**：

> 方案 A 虽然“表面上”保留了测试代码不变，但以牺牲设备语义为代价，风险过大，不推荐采用。

---

### 2.2 方案 B：在测试层引入设备类型抽象（推荐）

**核心思想**：

- 不去篡改 `torch.device` 的含义，而是在测试中抽象出一个 `DEVICE_TYPE`：
  
  ```python
  DEVICE_TYPE = os.getenv("TEST_DEVICE_TYPE", "cuda")
  device = torch.device(DEVICE_TYPE, 0)
  ```
- CUDA 环境下，`DEVICE_TYPE == "cuda"`，行为与上游一致；
- NPU 环境下，由 torch_npu 的测试入口把 `TEST_DEVICE_TYPE` 设为 `"npu"`，FSDP 会把输入迁到 `npu:0`，断言自然变为对 `npu:0` 的检查。

**关键点**：

1. 测试接口形式保持不变：
   - 仍然是 `device = torch.device(..., 0)`；
   - 仍然是 `assert x.device == device`；
   - 仍然是 `fully_shard(model)`，无 NPU 特有 API。

2. 抽象层只引入一层“设备类型变量”：
   - 上游 CUDA 测试完全可以在不设置环境变量的情况下照常运行；
   - NPU 环境通过环境变量/公共模块切换 `DEVICE_TYPE` 即可。

**对当前测试的改动示意**：

```python
import os
...

DEVICE_TYPE = os.getenv("TEST_DEVICE_TYPE", "cuda")
...

class TestFullyShardForwardInputs(FSDPTestMultiThread):
    ...
    @unittest.skipIf(not TEST_CUDA, "no cuda")
    def test_root_move_forward_input_to_device(self):
        device = torch.device(DEVICE_TYPE, 0)

        class ParamlessModule(nn.Module):
            def forward(self, x: torch.Tensor, ys: tuple[torch.Tensor, ...]):
                assert x.device == device, f"Expects {device} but got {x.device}"
                ...
```

**在 torch_npu 侧的配合**：

- 在 NPU 测试入口（例如 `torch_npu/torch_npu/testing/_internal/common_fsdp.py` 或统一的测试 runner）里：

  ```python
  import os

  # 告诉 PyTorch 测试：当前默认设备类型是 NPU
  os.environ.setdefault("TEST_DEVICE_TYPE", "npu")
  ```

- 确保在导入 PyTorch 测试文件前设置此环境变量。

**优点**：

1. 清晰、易维护：
   - 把“在哪种设备上跑测试”变成了一个显式的配置，而不是隐含在硬编码字符串里；
   - 日后如果要适配 XPU、MPS 等新后端，可以沿用同样的策略。

2. 不破坏核心库语义：
   - 不改动 `torch.device` 的类型和比较逻辑；
   - 不需要复杂的 Monkey‑patch。

3. 符合上游风格：
   - 上游已有测试会根据 `device_type`、`TEST_CUDA` 等变量区分 CPU/CUDA，多设备抽象本身是被接受的模式。

**潜在成本**：

- 需要改动 PyTorch 测试文件（本地分支）；
- 如果要贡献回上游，需要说明多设备支持的动机与设计。

**结论**：

> 方案 B 只在测试层引入少量抽象即可达成目标，既保持了 CUDA 原语调用，又不破坏设备语义，是最平衡、推荐的方案。

---

### 2.3 方案 C：完全依赖 transfer_to_npu 的 CUDA→NPU 映射（不可控）

**思路**：

- 利用 `torch_npu.contrib.transfer_to_npu` 中已经存在的大量 Monkey‑patch：
  - 将 `torch.cuda.*` 替换为 `torch.npu.*`；
  - 将 `torch.cuda.amp.*` 替换为 `torch.npu.amp.*`；
  - 将 `torch.distributed.init_process_group` 后端改为 `hccl`；
- 希望通过这些补丁自动让硬编码 `cuda` 的测试在 NPU 上跑通。

**问题**：

- 当前事实证明，这些补丁不足以让 `device = torch.device("cuda", 0)` 与实际 `x.device == npu:0` 对齐：
  - `torch.device("cuda", 0)` 的构造仍然是 `type == "cuda"`；
  - FSDP 内部在 NPU 环境下把模型和输入实际放到了 `npu:0`；
  - 断言比较的是 `device` 对象，无额外“自动映射”的语义。

**结论**：

> 仅仅依赖 transfer_to_npu 对 CUDA API 的拦截，不足以解决“设备对象相等性”的问题，仍然需要在测试层或设备类型层进行额外适配。

---

## 三、推荐实现方案（基于设备类型抽象）

### 3.1 在 PyTorch 测试中引入 DEVICE_TYPE

以 `test_root_move_forward_input_to_device` 为例：

1. 在文件顶部合适位置添加设备类型变量：

   ```python
   import os
   ...

   DEVICE_TYPE = os.getenv("TEST_DEVICE_TYPE", "cuda")
   ```

   或者，如果已有公共测试工具（例如 `torch.testing._internal.common_fsdp`）里定义了 `DEVICE_TYPE`，也可以：

   ```python
   from torch.testing._internal.common_fsdp import DEVICE_TYPE
   ```

2. 将测试里的硬编码设备类型替换为 `DEVICE_TYPE`：

   ```python
   class TestFullyShardForwardInputs(FSDPTestMultiThread):
       @property
       def world_size(self) -> int:
           return 2

       @unittest.skipIf(not TEST_CUDA, "no cuda")
       def test_root_move_forward_input_to_device(self):
           device = torch.device(DEVICE_TYPE, 0)

           class ParamlessModule(nn.Module):
               def forward(self, x: torch.Tensor, ys: tuple[torch.Tensor, ...]):
                   assert x.device == device, f"Expects {device} but got {x.device}"
                   assert (
                       ys[0].device == device
                   ), f"Expects {device} but got {ys[0].device}"
                   assert (
                       ys[1].device == device
                   ), f"Expects {device} but got {ys[1].device}"
                   y = ys[0] + ys[1]
                   return x + y + 1
   ```

3. 保持其它逻辑不变：

   - `fully_shard(model)` 调用不变；
   - 输入构造仍在 CPU 上：`x = torch.randn(...)`，`ys = (...)`；
   - 对 CPU 设备的断言不变。

### 3.2 在 torch_npu 侧配置 NPU 设备类型

在 torch_npu 的测试初始化代码中（例如 `torch_npu/torch_npu/testing/_internal/common_fsdp.py`，如果不存在可以新建一个测试辅助模块），做如下处理：

```python
import os

# 告诉 PyTorch 测试：当前期望的设备类型是 NPU
os.environ.setdefault("TEST_DEVICE_TYPE", "npu")

# 如有需要，还可以在这里设置：
# - PYTORCH_TEST_ENABLE_NPU=1 等环境变量
# - 以及其它 NPU 相关配置
```

确保在导入 `pytorch-2.7.1/test/...` 这些测试文件之前执行上述代码。

### 3.3 对其它 FSDP 测试的扩展思路

在同一文件中，还有大量使用 `"cuda"` 的测试，例如：

- `TestFullyShard1DTrainingCore._test_train_parity_single_group` 中：
  - `ref_model = copy.deepcopy(model).cuda()`
  - `inp = (torch.randn(..., device="cuda"),)`
- `TestFullyShard1DTrainingCore._test_train_parity_multi_group` 中参数 `device_type`：
  - `"device_type": ["cuda"]`
- `TestFullyShard1DTrainingCore.test_non_root_forward_backward` 中：
  - `ref_model = copy.deepcopy(model).cuda()`
  - `inp = torch.randn(..., device=torch.device("cuda"))`

对于这些测试，可以采用类似策略：

1. 将 `device="cuda"` 改为 `device=DEVICE_TYPE`；
2. 对 `device_type` 参数列表增加 NPU 场景（在 NPU 环境下跑 `"npu"` 分支，CUDA 下不变）；
3. 对依赖 `torch.cuda._sleep` 等强绑定 CUDA 的地方，若在 NPU 上有对应实现（例如 `torch.npu._sleep`），可以在 transfer_to_npu 中继续做映射；否则，可以在 NPU 场景中跳过该子测试或改用更通用的 `time.sleep` 等方式模拟延迟。

---

## 四、验证矩阵与注意事项

### 4.1 NPU 环境验证

1. 设置环境并运行测试：

   ```bash
   export TEST_DEVICE_TYPE=npu
   CI= /usr/local/python311/bin/python3 \
     pytorch-2.7.1/test/distributed/_composable/fsdp/test_fully_shard_training.py \
     -k test_root_move_forward_input_to_device
   ```

2. 预期行为：

   - `device = torch.device("npu", 0)`；
   - FSDP 将 `x`/`ys` 从 CPU 迁移到 `npu:0`；
   - 断言 `x.device == device` 通过；
   - 测试整体通过，无 `Expects cuda:0 but got npu:0` 错误。

### 4.2 CUDA 环境验证（如有）

在一台具有 CUDA 的机器上：

1. 不设置 `TEST_DEVICE_TYPE`（保持默认）：

   ```bash
   # 不设 TEST_DEVICE_TYPE
   CI= python pytorch-2.7.1/test/distributed/_composable/fsdp/test_fully_shard_training.py \
     -k test_root_move_forward_input_to_device
   ```

2. 预期行为：

   - `DEVICE_TYPE` 回落为默认的 `"cuda"`；
   - 测试行为与上游 PyTorch 完全一致；
   - 若上游原本通过，本地修改后也应继续通过。

### 4.3 注意事项

1. **不要修改 `torch.device` 语义**：
   - 避免任何形式的 `torch.device` Monkey‑patch；
   - 保证 `device.type` 的含义始终可靠。

2. **避免在库代码中引入 NPU 专有分支**：
   - 把适配逻辑尽量限制在：
     - 测试代码（尤其是本地分支的测试文件）；
     - torch_npu 的测试工具模块；
   - 不在核心 FSDP 实现或分布式库中混入 NPU 特有 if/else。

3. **不要同时模拟多种 device.type 的混合语义**：
   - 避免出现同一进程既跑 `cuda` 又跑 `npu` 的“合并语义”；
   - 在一次测试运行中，明确选择一个 `DEVICE_TYPE` 即可。

---

## 五、小结

- 当前失败的直接原因是：
  - 测试期望 `device == cuda:0`，
  - 但在 NPU 环境下，FSDP 实际将输入迁移到 `npu:0`，
  - 导致断言 `x.device == device` 不满足。

 - 推荐方案是：
   - 在测试层引入 `DEVICE_TYPE` 抽象；
   - CUDA 环境下默认 `"cuda"`，NPU 环境通过环境变量或测试工具设置为 `"npu"`；
   - 使用 `torch.device(DEVICE_TYPE, 0)` 和 `assert x.device == device` 这样的通用写法；
   - 在此基础上，其他依赖 `device_type` 的 FSDP 测试也可以按类似方式扩展对 NPU 的支持。

---

## 六、关于强行保持 `device = torch.device("cuda", 0)` 不变的讨论

这一节专门回答一个更“苛刻”的问题：

> 在不修改测试代码中 `device = torch.device("cuda", 0)` 这一行、也不改断言逻辑的前提下，是否有办法让 `test_root_move_forward_input_to_device` 在 NPU 环境下通过？

### 6.1 逻辑矛盾点

当前断言本质是在比较两个 `torch.device` 对象：

- 期望值：`device = torch.device("cuda", 0)` → `device.type == "cuda"`；
- 实际值：`x.device == torch.device("npu", 0)`（FSDP + torch_npu 把张量放在 NPU 上）；
- 断言：`assert x.device == device`。

如果：

- 保持 `device = torch.device("cuda", 0)` 不变；
- 又要求 FSDP 在 NPU 上真实运行（`x.device.type == "npu"`）；
- 还不想篡改 PyTorch 对设备类型的基本语义；

那就意味着必须在 Python 语义下让：

> `torch.device("npu", 0) == torch.device("cuda", 0)` 成立。

这与“不同 `device.type` 代表不同后端”的核心设计直接冲突。

### 6.2 几条理论上可行但不建议的“黑魔法”路径

从纯理论角度，可以想象几种让断言通过的方式，但都需要严重篡改底层行为：

1. **改写 `torch.device` 的比较规则**

   让 `__eq__` 在比较 `cuda` 与 `npu` 时返回 True，例如：

   - 在 C++/Python 侧重载 `torch.device.__eq__`，特殊处理 `("cuda", "npu")` / `( "npu", "cuda")` 组合；

   代价：

   - 破坏所有依赖设备类型区分后端的逻辑（分布式后端选择、autocast 策略、缓存 key 等）。

2. **篡改 `Tensor.device` 属性的返回值**

   让张量真实跑在 NPU 上，但 `x.device` 返回一个“伪装成 cuda:0” 的设备对象。

   代价：

   - 后续代码只要用 `x.device` 去构造新张量或选择后端，就会误以为是在 CUDA 上执行，行为与真实硬件后端严重错位。

3. **从内核层把 NPU 注册成名为 `"cuda"` 的设备类型**

   自己编译一份“把 NPU 当 CUDA 用”的定制 PyTorch：

   - 内部将 NPU 设备注册为 `kCUDA`，所有 `torch.device("cuda")` 实际指向 NPU；

   代价：

   - 这已经不是“官方 PyTorch + torch_npu 扩展”的模式，而是维护一份魔改内核，升级和对齐上游都非常困难。

### 6.3 现实可行性的结论

综合来看，在当前架构下（官方 PyTorch + 独立的 torch_npu 扩展）：

- 同时满足以下约束基本上是不可能的：
  - 不改 `device = torch.device("cuda", 0)` 这一行；
  - 不改断言结构（仍然是 `assert x.device == device`）；
  - 真实在 NPU 上执行（`x.device.type == "npu"`）；
  - 还保持 PyTorch 对设备类型 / 后端的基本语义不被破坏。

因此，如果目标是“正式工程场景下可维护的 NPU 适配”：

- 要么接受对测试做**最小必要的抽象**（例如引入 `DEVICE_TYPE`）；
- 要么在 NPU 环境下跳过这类**强绑定 CUDA 语义**的用例；
- 而不应通过篡改底层 `torch.device` / `Tensor.device` 语义来“硬让断言通过”。

这也是本方案推荐采用 **方案 B（设备类型抽象）** 的根本原因：

- 在不牺牲设备语义的前提下，为 CUDA / NPU / 未来其它后端提供一条干净的一致化路径；
- 同时尽量保持测试代码仍然沿用标准的 PyTorch 原语（`torch.device(...)`、`fully_shard(...)`、`model.to(device)` 等），便于与上游对齐和长期维护。
