# NPU 用例占卡规则与判断方法

> 适用范围：`c:\project\ascend-pytorch\pytorch\test\` 下全部 Python 测试文件  
> 核心目标：给定任意一个测试用例 ID，准确返回该用例运行所需的 NPU 卡数量

---

## 一、占卡划分规则

### 总体规则框架（按优先级从高到低）

```
用例
 ├─ 方法级：带 @skipIfUnsupportMultiNPU(N)           → 需要 N 张卡
 ├─ 类级：继承 MultiProcessTestCase，world_size=N     → 需要 N 张卡
 ├─ 类级：setUp 中 device_count() < N 则 raise       → 需要 N 张卡
 ├─ 文件级：mp.spawn(nprocs=N) 且 N > 1             → 需要 N 张卡
 ├─ 文件级：有真实 NPU 硬件调用（未被 mock）           → 需要 1 张卡
 ├─ 文件级：本地导入的模块有真实 NPU 硬件调用          → 需要 1 张卡
 └─ 其余（全部 mock 或纯 Python 检查）               → 需要 0 张卡
```

---

### 规则 1：多卡（N 张，N ≥ 2）

#### 1.1 方法级装饰器（最优先，最常见）

**触发条件**：测试方法上有 `@skipIfUnsupportMultiNPU(N)` 装饰器

```python
@skipIfUnsupportMultiNPU(2)          # 需要 2 卡
def test_all_reduce(self): ...

@skipIfUnsupportMultiNPU(4)          # 需要 4 卡
def test_dtensor_ops(self): ...

@skipIfUnsupportMultiNPU(8)          # 需要 8 卡
def test_3d_device_mesh(self): ...
```

**装饰器语义**（来自 `torch_npu/testing/common_distributed.py`）：
```python
def skipIfUnsupportMultiNPU(npu_number_needed):
    def skip_dec(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            if not torch.npu.is_available() or torch.npu.device_count() < npu_number_needed:
                raise unittest.SkipTest(...)   # 卡不够则跳过
            return func(self, *args, **kwargs)
        return wrapper
    return skip_dec
```

**卡数 = 装饰器参数 N**

当前代码库中出现的值：
| 卡数 | 出现次数 | 典型场景 |
|------|---------|---------|
| 2 | 339 次 | 基础集合通信、IPC 事件、多卡单进程 |
| 3 | 3 次   | RPC 单机多设备 |
| 4 | 149 次 | DTensor、FSDP、DeviceMesh、AllToAll |
| 8 | 10 次  | 3D DeviceMesh、大规模拓扑测试 |

**常与 `@with_comms` 配对出现**（两者必然同时出现）：
```python
@with_comms
@skipIfUnsupportMultiNPU(2)
def test_parallelize_mlp(self): ...
```
此时 `@with_comms` 负责初始化 HCCL 进程组，`@skipIfUnsupportMultiNPU(2)` 负责卡数检查，卡数仍由后者决定。

#### 1.2 类级：继承 MultiProcessTestCase

**触发条件**：测试类继承自 `MultiProcessTestCase`，且测试方法**没有** `@skipIfUnsupportMultiNPU` 装饰器

```python
class MultiProcessTestCase(TestCase):
    @property
    def world_size(self):
        return 4   # 默认 4 张卡
```

**示例**：
```python
class HCCLTraceTestBase(MultiProcessTestCase):
    @property
    def world_size(self):
        return 2   # 覆盖为 2 张卡

class HCCLTraceTest(HCCLTraceTestBase):
    def test_short_json(self, ...):   # 无装饰器，但需要 2 卡
        ...
```

**卡数 = 类中 `world_size` 属性值（向父类查找直到 `MultiProcessTestCase`，默认 4）**

涉及文件（`test/distributed/` 目录下）：
- `test_flight_recorder.py`（world_size=2）
- `test_distributed.py`（world_size=4，通过 `_DistTestBase` mixin）
- `test_c10d_functional_native.py`（world_size=2）
- `test_zero_redundancy_optimizer.py`（world_size=2）

#### 1.3 类级：setUp 中 device_count 检查

**触发条件**：类的 `setUp` 方法中检查 `device_count() < N` 并 raise

```python
def setUp(self):
    if torch_npu.npu.device_count() < 2:
        raise unittest.SkipTest("HCCL test requires 2+ NPUs")
```

**卡数 = N**（检查中的阈值）

涉及文件：`test/npu/test_c10d.py`

---

### 规则 2：单卡（1 张）

**触发条件**：文件中有以下任意一种真实的 NPU 硬件调用（未被 mock 拦截），且不满足多卡条件

| 调用模式 | 说明 |
|---------|------|
| `.npu()` | 将 CPU 张量移动到 NPU |
| `device="npu"` / `device='npu:0'` | 直接在 NPU 上创建张量 |
| `torch.npu.set_device(N)` | 设置当前 NPU 设备 |
| `torch.npu.Stream()` | 创建 NPU 计算流 |
| `torch.npu.Event()` | 创建 NPU 事件 |
| `torch.npu.synchronize()` | 同步 NPU |
| `torch.npu.set_option(...)` | 设置 CANN 编译选项（触发初始化） |
| `torch.npu.set_compile_mode(...)` | 设置 JIT 编译模式（触发初始化） |
| `pin_memory=True` | 使用 NPU 锁页内存 |
| `create_common_tensor(...)` | 测试工具函数（同时创建 CPU 和 NPU 张量） |
| `utils.get_soc_version()` | 查询 NPU 芯片型号（需硬件） |

**适用目录**（所有文件）：
- `test/contrib/`（算子优化测试）
- `test/trans_contiguous/`（内存连续性测试）
- `test/_inductor/`（inductor 编译测试）
- `test/_afd/`（Ascend 融合分解测试）
- `test/autograd/`（部分文件）
- `test/custom_ops/`（大部分文件）
- `test/npu/`（大部分文件）
- `test/dynamo/`（NPU 相关文件：`test_npu_backend.py` 等）

---

### 规则 3：0 卡（不需要 NPU 硬件）

**触发条件**：文件中所有 NPU API 调用被 mock 拦截，或仅做 Python 模块结构检查

#### 0 卡的标志性模式

```python
# 模式 A：MagicMock 替换 NPU 函数
with patch('torch_npu.npu._stream_check.NPUSanitizerDispatchMode') as mock_dispatch:
    ...

# 模式 B：setUp 中 monkey-patch C 层函数（替换底层实现）
torch_npu._C._mstx._mark = stub_mark   # 底层 C 函数被 stub

# 模式 C：纯 Python 模块检查（无实际 NPU 操作）
no_doc = [f for f in torch_npu.__all__ if getattr(torch_npu, f).__doc__ is None]

# 模式 D：整个测试类被 @unittest.skip
@unittest.skip("This test is not supported yet")
class TestCompatibleImpl(TestCase): ...
```

**0 卡文件清单**（`test/npu/` 目录下）：

| 文件 | 0 卡原因 |
|------|---------|
| `test_sanitizer.py` | 全部 NPU 调用用 `MagicMock`/`patch` 替换 |
| `test_kernel_check.py` | 全部 NPU 调用用 `patch` 替换 |
| `test_stream_check.py` | `NPUSanitizerDispatchMode` 用 `MagicMock` 构造 |
| `test_memory_viz.py` | 仅测试内存可视化数据解析（纯 Python dict 操作） |
| `test_npugraph_handler.py` | 仅测试 Python 注册表（dict 操作） |
| `test_public_bindings.py` | 仅 inspect/pkgutil 检查模块接口 |
| `test_compatibility.py` | 仅做 Python API 兼容性结构检查 |
| `test_ops_doc.py` | 仅检查 `__doc__` 属性 |
| `test_deterministic_level.py` | 整个类被 `@unittest.skip` |

> **注意**：`test_mstx.py` 虽然 `setUp` 中 monkey-patch 了底层 `_C._mstx.*` 桩函数，但 `test_mark()` 方法内有真实的 `torch.npu.set_device(0)` 调用，因此属于 **1 张卡**。

---

### 特殊说明

#### 混合型文件（含部分多卡装饰器）
部分文件的某些测试方法有 `@skipIfUnsupportMultiNPU(N)`，其余方法没有：
- 有装饰器的方法 → 按装饰器返回 N 卡
- 无装饰器的方法 → 按文件/类的单卡规则（通常 1 卡）

| 文件 | 多卡方法数 | 单卡方法数 |
|------|----------|----------|
| `test/npu/test_torch_npu.py` | 3 | 多数 |
| `test/npu/test_ipc_event.py` | 4 | 多数 |
| `test/distributed/test_send_recv.py` | 1（4卡） | 多数（2卡） |
| `test/distributed/test_device_mesh.py` | 10（8卡）+4（4卡） | 多数（2卡） |

#### 辅助脚本（非独立测试文件）
`test/npu/_fault_mode_cases/` 和 `test/distributed/_fault_mode_cases/` 下的脚本是被父级测试文件作为子进程调用的辅助脚本，无 `TestCase` 类，**不参与独立调度**。

---

## 二、判断任意用例所需卡数的 Python 代码

### 2.1 使用方法

```python
from multi_rank import get_test_card_count

# 指定到文件（返回文件中所有测试方法所需的最大卡数）
count = get_test_card_count("test/npu/test_c10d.py")
print(count)  # 2

# 指定到测试方法（精确返回该方法所需卡数）
count = get_test_card_count("test/distributed/test_device_mesh.py::DeviceMeshTest::test_init_process_group")
print(count)  # 2

count = get_test_card_count("test/distributed/test_device_mesh.py::DeviceMeshTestFourGPU::test_get_local_rank")
print(count)  # 4

count = get_test_card_count("test/npu/test_sanitizer.py")
print(count)  # 0
```

### 2.2 完整实现代码

完整实现见 `.claude/skills/pipeline-flow/multi_rank.py`，以下为核心逻辑摘要：

```python
"""
NPU 用例占卡数量判断工具

给定测试用例 ID，返回所需 NPU 卡数：
  0  → 不需要 NPU 卡（纯 mock/Python 测试）
  1  → 需要 1 张 NPU 卡（单卡计算测试）
  N  → 需要 N 张 NPU 卡（N ≥ 2，分布式/多卡测试）

用例 ID 格式支持：
  path/to/test_file.py                          → 文件级（返回文件内最大卡数）
  path/to/test_file.py::ClassName::test_method  → 方法级（精确返回该方法卡数）
  path/to/test_file.py::test_method             → 方法级（无 class 名）
"""

import re
import os
from pathlib import Path
from typing import Optional, Tuple


# ─────────────────────────── 正则模式 ───────────────────────────

_RE_SKIP_MULTI_NPU = re.compile(r'@skipIfUnsupportMultiNPU\((\d+)\)')
_RE_CLASS_DEF = re.compile(r'^class\s+(\w+)\s*\(([^)]*)\)\s*:')
_RE_SETUP_DEVICE_CHECK = re.compile(r'device_count\(\)\s*<\s*(\d+)')

_NPU_HARDWARE_PATTERNS = [
    re.compile(r'\.npu\(\)'),
    re.compile(r'''device\s*=\s*['"]npu'''),
    re.compile(r'torch\.npu\.set_device\('),
    re.compile(r'torch_npu\.npu\.set_device\('),
    re.compile(r'torch\.npu\.Stream\('),
    re.compile(r'torch\.npu\.Event\('),
    re.compile(r'torch\.npu\.synchronize\('),
    re.compile(r'torch\.npu\.set_option\('),
    re.compile(r'torch\.npu\.set_compile_mode\('),
    re.compile(r'pin_memory\s*=\s*True'),
    re.compile(r'create_common_tensor\('),
    re.compile(r'get_soc_version\('),
    re.compile(r'torch\.device\([\'"]npu'),
]

_MOCK_PATTERNS = [
    re.compile(r'from unittest\.mock import'),
    re.compile(r'import unittest\.mock'),
    re.compile(r'MagicMock\(\)'),
    re.compile(r'mock\.patch\('),
    re.compile(r'@patch\('),
]


# ─────────────────────────── 主函数 ───────────────────────────

def get_test_card_count(test_id: str, test_root: Optional[str] = None) -> int:
    file_path, class_name, method_name = _parse_test_id(test_id, test_root)

    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        source = f.read()
    lines = source.splitlines()

    # 规则1：方法级 @skipIfUnsupportMultiNPU(N)
    if method_name:
        n = _get_method_skip_card(lines, method_name)
        if n is not None:
            return n

    # 规则2：类级 MultiProcessTestCase + world_size
    if class_name or method_name:
        target_class = class_name or _find_class_of_method(lines, method_name)
        if target_class:
            n = _get_multiprocess_world_size(lines, target_class)
            if n is not None:
                return n

    # 规则3：setUp 中 device_count() < N 检查
    n = _get_setup_device_card(source)
    if n is not None:
        return n

    if not method_name:
        # 文件级：所有方法的 @skipIfUnsupportMultiNPU 最大值
        max_n = _get_file_max_card(lines)
        if max_n and max_n >= 2:
            return max_n

        # 文件级：扫描 MultiProcessTestCase 继承的类
        n = _get_file_multiprocess_card(lines)
        if n is not None:
            return n

        # 文件级：mp.spawn(nprocs=N) 多进程多卡模式
        n = _get_mpspawn_card(source)
        if n is not None and n >= 2:
            return n

    # 规则4：文件有真实 NPU 硬件调用 → 1 卡
    if _has_real_npu_ops(source):
        return 1

    # 规则4b：本地 import 的模块有 NPU 硬件调用 → 1 卡
    if _local_imports_have_npu(file_path):
        return 1

    return 0


# ─────────────────── 辅助检测函数 ────────────────────────────────

def _get_mpspawn_card(source: str) -> Optional[int]:
    """检测 mp.spawn(nprocs=N)，支持字面值和 world_size 变量引用。"""
    if not re.search(r'mp\.spawn\(', source):
        return None
    m = re.search(r'mp\.spawn\([^)]*nprocs\s*=\s*(\d+)', source)
    if m:
        n = int(m.group(1))
        return n if n > 1 else None
    if re.search(r'nprocs\s*=\s*world_size', source):
        m2 = re.search(r'(?:^|\n)\s*world_size\s*=\s*(\d+)', source)
        if m2:
            n = int(m2.group(1))
            return n if n > 1 else None
    return None


def _local_imports_have_npu(file_path: Path) -> bool:
    """检查同目录下被本地 import 的模块是否有 NPU 硬件调用（一层深度）。"""
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            source = f.read()
    except OSError:
        return False
    parent_dir = file_path.parent
    local_names = set()
    for m in re.finditer(r'^from\s+(\w+)\s+import', source, re.MULTILINE):
        local_names.add(m.group(1))
    for m in re.finditer(r'^import\s+(\w+)\s*$', source, re.MULTILINE):
        local_names.add(m.group(1))
    for name in local_names:
        local_file = parent_dir / f"{name}.py"
        if not local_file.exists():
            continue
        try:
            with open(local_file, 'r', encoding='utf-8', errors='ignore') as f:
                local_src = f.read()
        except OSError:
            continue
        if sum(len(p.findall(local_src)) for p in _NPU_HARDWARE_PATTERNS) > 0:
            return True
    return False


def _get_file_multiprocess_card(lines: list) -> Optional[int]:
    """文件级扫描：找所有直接继承 MultiProcessTestCase 的类，返回 world_size 最大值。"""
    max_n = None
    for line in lines:
        m = _RE_CLASS_DEF.match(line)
        if m and "MultiProcessTestCase" in m.group(2):
            ws = _find_class_world_size_in_file(lines, m.group(1))
            n = ws if ws is not None else 4
            if max_n is None or n > max_n:
                max_n = n
    return max_n


# ... 其余辅助函数见 multi_rank.py（_get_method_skip_card、
#     _get_file_max_card、_find_class_of_method、_get_multiprocess_world_size、
#     _class_inherits_multiprocess、_find_class_world_size_in_file、
#     _get_setup_device_card、_has_real_npu_ops、_parse_test_id）
```

---

## 三、规则覆盖率统计

| 规则 | 覆盖用例比例 | 涉及文件数 |
|------|------------|---------|
| 方法级 `@skipIfUnsupportMultiNPU(N)` | ~95% 的多卡用例 | 80+ 个文件 |
| 类级 `MultiProcessTestCase` + `world_size` | ~3% 的多卡用例 | 5 个文件 |
| setUp `device_count() < N` | ~2% 的多卡用例 | 1 个文件 |
| NPU 硬件调用（单卡） | 全部单卡用例 | ~300+ 个文件 |
| 全 mock / 纯 Python（0 卡） | 10 个文件 | `test/npu/` 内 |

---

## 四、典型用例验证

| 测试 ID | 预期卡数 | 判断依据 |
|---------|---------|---------|
| `test/npu/test_c10d.py` | 2 | setUp: device_count<2 + world_size=2 |
| `test/npu/test_multi_devices_single_process.py` | 2 | 所有 test_* 带 @skipIfUnsupportMultiNPU(2) |
| `test/distributed/test_allreduce.py` | 2 | 所有 test_* 带 @skipIfUnsupportMultiNPU(2) |
| `test/distributed/test_device_mesh.py::DeviceMeshTestFourGPU::test_get_local_rank` | 4 | @skipIfUnsupportMultiNPU(4) |
| `test/distributed/test_device_mesh.py::DeviceMeshTest3D::test_3d_mesh_tensor_parallel` | 8 | @skipIfUnsupportMultiNPU(8) |
| `test/distributed/test_flight_recorder.py` | 2 | MultiProcessTestCase + world_size=2 |
| `test/distributed/test_distributed.py` | 4 | MultiProcessTestCase + world_size=4（默认） |
| `test/npu/test_aclgraph_update.py` | 1 | 有 .npu()，无多卡装饰器 |
| `test/contrib/test_activations.py` | 1 | create_common_tensor (NPU 张量) |
| `test/npu/test_mstx.py` | 1 | setUp monkey-patch _C._mstx.*，但 test_mark() 有真实 torch.npu.set_device(0) |
| `test/_inductor/test_add.py` | 1 | 本身无 NPU 调用，但本地 import testutils.py 中有 device=torch.device("npu") |
| `test/npu/test_uce.py` | 2 | mp.spawn(nprocs=world_size) 且 world_size=2 |
| `test/npu/test_sanitizer.py` | 0 | 全部 NPU 调用被 MagicMock 替换 |
| `test/npu/test_ops_doc.py` | 0 | 仅 inspect 模块接口 |
| `test/npu/test_npugraph_handler.py` | 0 | 纯 Python dict 操作 |
