## 一、现状分析

### 1.1 当前代码结构

**文件**: `torch_npu/__init__.py`
**代码规模**: 约 332 行（当前版本）

**当前问题**:
- 单一文件承载过多职责
- 环境配置、模块导入、初始化、注册、补丁、清理逻辑高度耦合
- 代码段职责边界不清晰，顺序依赖隐式存在
- 难以单元测试与增量重构
- `__all__` 静态与动态导出混用，无法直接套用 torch 的排序断言范式
- Python 侧初始化与 `_C` / `csrc` 的底层 ABI 边界未被显式建模
- `utils/__init__.py` 兼具“导出层”和“运行时初始化层”双重职责，导致依赖污染
- `op_plugin / meta / custom_ops` 作为算子注册层，没有在初始化设计中单独建模
- `_C.__init__.pyi`、`version.py` 这类“非运行时模块”与运行时导入路径未区分

### 1.2 问题详细分析

| 行号范围 | 功能描述 | 问题 |
|---------|---------|------|
| 1-15 | `__all__` 初始定义 + 环境变量控制（autoload） | 固定导出与后续动态导出混用，`__all__` 策略不清晰 |
| 17-38 | 设备冲突检查（accelerator） | preflight 与主流程耦合，难复用 |
| 40-98 | 大量模块导入 | 导入顺序隐含依赖，部分模块导入即副作用 |
| 100-124 | ops 导出 + torch 兼容警告包装 | API 导出逻辑与初始化逻辑混合 |
| 125-204 | patch 相关函数定义 | 函数长且逻辑密集，职责不单一 |
| 206-239 | backend 注册 + patch 执行 + `_initExtension` | 关键顺序依赖未显式建模 |
| 241-279 | distributed backend 注册 + DefaultDeviceType 设置 | 分布式初始化分散在入口中 |
| 282-295 | shutdown hook | 生命周期管理与初始化耦合 |
| 297-325 | rpc/dtensor/sanitizer/trace/transfer_to_npu | 可选特性与核心初始化混在一起 |
| 328-332 | `_autoload()` | 收尾逻辑与入口逻辑分离不彻底 |

### 1.3 底层源码边界补充分析

#### A. `_C` / `csrc` 的边界角色
- `torch_npu/_C` 是由 `torch_npu/csrc/` 编译生成的 C++/PyTorch 绑定模块，是 Python 与底层 runtime 的桥梁
- `torch_npu/csrc/` 实现了分布式、算子注册、内存管理、设备能力等核心能力
- 因此，`_C` 不是普通 Python 模块，而是整个初始化流程中的 **ABI / runtime capability boundary**
- Python 初始化中凡是依赖 `_C` 顶层初始化、注册表、设备状态、算子能力的路径，都必须显式标注其阶段依赖

#### B. `_C._distributed_c10d.py` 的角色
- `torch_npu/_C/_distributed_c10d.py` 是 Python 侧对底层分布式能力的封装
- 它不只是普通 API 文件，而是 Python distributed 初始化与 `csrc` 分布式实现的承接层
- 因此 distributed backend 注册应单独建模，不能仅视作普通入口逻辑的一部分

#### C. `op_plugin / meta / custom_ops` 的角色
- `torch_npu/op_plugin/` 是 NPU 算子的 Python 封装与注册层，与外部 `op-plugin` 仓库协同
- `torch_npu/op_plugin/meta.py` 提供图模式下的形状/类型推导元信息注册
- `torch_npu/utils/custom_ops.py` 是 `op_plugin` 注册体系的补充层
- 因此这些模块不应简单归类为“普通导入模块”，而应建模为 **算子注册层（Operator Registration Layer）**

#### D. `version.py` 与 `_C/__init__.pyi` 的角色
- `torch_npu/version.py` 提供版本常量，属于 **构建产物信息模块**，不属于运行时初始化核心路径
- `torch_npu/_C/__init__.pyi` 仅提供类型注解，属于 **静态辅助文件**，不参与运行时初始化
- 重构时应明确区分：
  - runtime-critical modules
  - build-time metadata modules
  - typing-only modules

### 1.4 当前 `import` 模块副作用 / 依赖分析

#### A. 典型“导入即副作用”模块（需重点标注）
- `torch_npu.dynamo`：导入时会注册/准备 Dynamo backend（全局状态影响）
- `torch_npu._logging`：导入时初始化 NPU logging 相关逻辑
- `torch_npu.utils`：导入时触发部分 runtime 初始化（如 flops 相关初始化路径）
- `torch_npu.npu`：导入即触发若干 NPU 运行时初始化检查
- `torch_npu.profiler`：导入时有 profiler 初始化入口
- `torch_npu.utils.hif8_tensor`：导入涉及 `_C` 侧能力初始化
- `torch_npu.utils._afd_ops`：导入即绑定 `_afd` 命名空间符号
- `torch_npu.op_plugin.meta`：导入即触发 meta 注册
- `torch_npu.utils.custom_ops`：导入即触发自定义算子注册

#### B. 主要依赖链（顺序敏感）
1. 先禁用 `TORCH_DEVICE_BACKEND_AUTOLOAD` 再 `import torch`
2. `_C` / `npu` / `utils` 的导入先后会影响 runtime 可用性
3. privateuse1 backend 注册需在相关模块加载后执行
4. patch 应在 `_initExtension()` 前后保持既定顺序（当前实现中有强顺序约束）
5. distributed/rpc/dtensor/trace 在核心 backend 就绪后执行
6. shutdown hook 注册应在主初始化成功后进行
7. `op_plugin / meta / custom_ops` 应在核心 backend 与 `_C` 能力就绪后进入注册阶段
8. `version.py`、`_C/__init__.pyi` 不应混入 runtime 初始化阶段建模

#### C. `__all__` 风险点
- 当前入口同时存在：
  - 固定 API：`erase_stream`, `matmul_checksum`, `HiFloat8Tensor`
  - 动态 API：来自 `torch.ops.npu` 的运行时导出
- 若直接执行 `__all__ == sorted(__all__)`，动态顺序会导致非确定性失败
- `public_npu_functions` 作为公开 API 白名单，应纳入统一导出治理，而不是仅作为动态导出筛选辅助

#### D. 导入方式风险点
- `from torch_npu.utils import ...` 会先执行 `torch_npu.utils.__init__`，从而可能隐式触发 runtime 初始化
- 因此后续设计中必须区分：
  - **通过包级 `__init__.py` 导入**
  - **直接从具体子模块导入**
- 原则上：
  - 运行时初始化敏感函数不允许通过 `from torch_npu.utils import ...` 暴露
  - 应改为 `from torch_npu.utils.xxx import yyy`

### 1.5 当前流程图

```text
import torch 前关闭 autoload
    ↓
设备冲突检查
    ↓
导入核心模块（含多个导入即副作用模块）
    ↓
注册 privateuse1 backend + dynamo 设备接口
    ↓
应用 monkey/class/distributed patches
    ↓
_initExtension()
    ↓
注册 distributed/rpc/dtensor/op_plugin/meta/custom_ops 相关能力
    ↓
设置默认设备、sanitizer、trace rules
    ↓
注册退出钩子 + _autoload 收尾
````

---

## 二、重构目标

### 2.1 核心目标

1. **模块化**：将初始化逻辑拆分到多个子模块
2. **职责分离**：每个模块只负责单一职责
3. **可配置性**：使用配置类管理环境变量
4. **可测试性**：使各部分可独立测试
5. **可维护性**：清晰的代码结构和注释
6. **显式阶段边界**：明确 `_C`、`_initExtension()`、operator registration 的阶段依赖
7. **导入语义清晰化**：区分纯导出、导入即初始化、导入即注册、调用时 patch
8. **导出治理稳定化**：明确 public API、动态 API、兼容 API 的边界

### 2.2 预期指标

| 指标         | 当前值   | 目标值      |
| ---------- | ----- | -------- |
| 主入口代码行数    | ~332行 | ~80-100行 |
| 子模块数量      | 0     | 8-12个    |
| 函数平均行数     | 50+行  | <30行     |
| 圈复杂度       | 高     | 低        |
| 测试覆盖       | 低     | >80%     |
| 导入副作用可审计性  | 低     | 高        |
| 初始化阶段边界明确度 | 低     | 高        |

---

## 三、重构方案

### 3.1 推荐结构

```text
torch_npu/
├── __init__.py                              # 主入口，分段组织（声明→加载→注册→收尾）
│
├── _internal/                               # 内部初始化模块
│   ├── __init__.py                          # 初始化总入口（initialize）
│   │
│   ├── config/                              # 配置管理
│   │   ├── __init__.py
│   │   ├── env_config.py                    # 环境变量配置（autoload/sanitizer/transfer）
│   │   └── runtime_config.py                # 运行时配置（interactive/task_queue）
│   │
│   ├── core/                                # 核心初始化
│   │   ├── __init__.py
│   │   ├── pre_init.py                      # 初始化前检查（accelerator/cann）
│   │   ├── environment.py                   # 环境设置与恢复
│   │   ├── module_loader.py                 # 模块导入管理（含副作用与语义标注）
│   │   ├── validator.py                     # 初始化状态验证
│   │   └── barriers.py                      # 阶段屏障（新增）
│   │
│   ├── registry/                            # 注册中心
│   │   ├── __init__.py
│   │   ├── backend.py                       # privateuse1/backend注册
│   │   ├── distributed.py                   # hccl/lccl 注册
│   │   ├── device.py                        # device module 注册
│   │   ├── dynamo.py                        # dynamo 接口注册
│   │   └── operators.py                     # op_plugin/meta/custom_ops 注册（新增）
│   │
│   ├── patches/                             # 补丁系统
│   │   ├── __init__.py
│   │   ├── patch_manager.py                 # 统一补丁调度（幂等）
│   │   ├── monkey_patches.py                # monkey patch
│   │   ├── class_patches.py                 # class/distributed method patch
│   │   └── dynamo_patches.py                # dynamo trace rule patch
│   │
│   ├── cleanup/                             # 清理系统
│   │   ├── __init__.py
│   │   ├── shutdown.py                      # 关闭处理与 atexit
│   │   └── exception_handler.py             # 异常钩子处理
│   │
│   ├── exports/                             # 导出管理
│   │   ├── __init__.py
│   │   ├── static_exports.py                # _STATIC_ALL 定义与排序断言
│   │   ├── dynamic_exports.py               # torch.ops.npu 动态导出与去重/排序
│   │   └── public_api.py                    # public_npu_functions 治理（新增）
│   │
│   └── state/                               # 初始化状态
│       ├── __init__.py
│       └── init_state.py                    # 各阶段完成标记，保障幂等
│
└── （原有 npu/optim/dynamo/distributed/utils/op_plugin/... 模块保持不变，逐步迁移）
```

### 3.2 `__all__` 双段管理（关键设计）

#### 3.2.1 静态导出（严格排序 + 断言）

```python
_STATIC_ALL = [
    "HiFloat8Tensor",
    "erase_stream",
    "matmul_checksum",
]

if _STATIC_ALL != sorted(_STATIC_ALL):
    raise AssertionError("_STATIC_ALL must be kept sorted")
```

#### 3.2.2 动态导出（顺序无关）

```python
_DYNAMIC_ALL = []
# runtime append
__all__ = _STATIC_ALL + sorted(set(_DYNAMIC_ALL))

if len(__all__) != len(set(__all__)):
    raise AssertionError("__all__ contains duplicates")
```

#### 3.2.3 public API 白名单治理（新增）

```python
# exports/public_api.py
# public_npu_functions 是运行时动态导出的筛选基础，但也应成为 API 治理入口
```

### 3.3 入口组织风格（借鉴 torch）

`torch_npu/__init__.py` 采用 7 段式固定结构：

1. `__all__` 与基础 import
2. 环境变量与 preflight
3. 扩展/子模块加载（标注副作用）
4. patch 与 backend 注册
5. distributed/rpc/dtensor/sanitizer/trace/operator registration
6. public API 导出（静态+动态）
7. `_autoload` 与收尾

### 3.4 关键优化点（相对现有方案新增/强化）

1. 明确“阶段屏障”，把初始化拆成 7 个强顺序阶段：

   * `Bootstrap`：autoload 处理、`import torch`、preflight（accelerator/CANN）
   * `CoreLoad`：`_C` / `npu` / 必要子模块导入
   * `SideEffectLoad`：`dynamo`、`_logging`、`utils`、`profiler`、`hif8_tensor`、`_afd_ops`
   * `RegisterPatch`：privateuse1/device/dynamo 注册 + monkey/class/distributed patch
   * `ExtensionBarrier`：`torch_npu._C._initExtension()`
   * `OperatorRegistration`：`op_plugin`、`meta`、`custom_ops`
   * `PostExtension`：distributed/rpc/dtensor/trace/sanitizer/interactive/transfer_to_npu + shutdown hook

2. 在 `module_loader` 中从“核心/可选”两组升级为“Bootstrap/Core/SideEffect/Operator/Post”五组，并写入副作用注释。

3. 将 `_initExtension()` 作为显式边界函数，禁止跨阶段调用。

4. 保留并强化 `__all__` 双段机制：`_STATIC_ALL`（排序断言）+ `_DYNAMIC_ALL`（`sorted(set(...))`）+ 最终去重断言。

5. 把“导入轻、调用重”模块（如 FSDP/MSTX/reductions/rpc backend registry）标注为 `import_only`，统一在 Patch/Post 阶段执行。

6. 引入 `init_state` 幂等标记，避免重复 patch/重复 register。

7. 明确 `_C` 是 **ABI / runtime 边界**，并将依赖 `_C` 能力的模块区分为：

   * `api_only`
   * `import_init`
   * `post_extension_only`

8. 禁止经由 `torch_npu.utils.__init__` 访问 runtime-sensitive symbol，避免隐式初始化污染。

### 3.5 `_initExtension()` 边界约束（新增）

#### `_initExtension()` 前允许

* 环境变量处理
* `torch` / `_C` / `npu` / 必要 Python 子模块导入
* backend 名称注册准备
* patch 函数装载
* 纯 Python 导出绑定

#### `_initExtension()` 前禁止

* 依赖完整 NPU runtime 注册表的查询
* 依赖完整 operator registry 的逻辑
* 依赖 distributed backend fully ready 的逻辑
* 依赖 post-init trace/sanitizer/rpc/dtensor 的逻辑

#### `_initExtension()` 后允许

* distributed/rpc/dtensor/trace/sanitizer
* op_plugin/meta/custom_ops operator registration
* shutdown hook 注册
* runtime capability probing

### 3.6 导入语义分级（新增）

在 `module_loader.py` 中为每个模块增加语义标注：

* `PURE_EXPORT`：纯导出聚合
* `IMPORT_INIT`：导入即初始化
* `IMPORT_REGISTER`：导入即注册
* `IMPORT_PATCH`：导入即 patch
* `CALL_PATCH`：导入无副作用，调用时 patch
* `POST_EXTENSION_ONLY`：只能在 `_initExtension()` 后使用

---

## 四、目录与职责（补充阶段边界）

* 入口文件：`D:/code/cursor_code/pytorch-ascend/torch_npu/__init__.py`
* 内部调度：`D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/__init__.py`

**阶段控制**：

* `D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/core/pre_init.py`
* `D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/core/module_loader.py`
* `D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/core/validator.py`
* `D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/core/barriers.py`

**注册**：

* `D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/registry/backend.py`
* `D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/registry/distributed.py`
* `D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/registry/dynamo.py`
* `D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/registry/operators.py`

**补丁**：

* `D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/patches/patch_manager.py`
* `D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/patches/monkey_patches.py`
* `D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/patches/class_patches.py`
* `D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/patches/dynamo_patches.py`

**导出**：

* `D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/exports/static_exports.py`
* `D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/exports/dynamic_exports.py`
* `D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/exports/public_api.py`

**清理**：

* `D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/cleanup/shutdown.py`
* `D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/cleanup/exception_handler.py`

**幂等状态**：

* `D:/code/cursor_code/pytorch-ascend/torch_npu/_internal/state/init_state.py`

---

## 五、模块职责说明与对应实现

### 5.1 `config/` - 配置管理

**职责**：统一管理所有环境变量和运行时配置。
**迁移内容**：从入口迁移 autoload/sanitizer/transfer/task_queue/interactive 逻辑。

```python
# _internal/config/env_config.py
import os
import sys

class EnvironmentConfig:
    AUTO_LOAD = "TORCH_DEVICE_BACKEND_AUTOLOAD"
    SANITIZER = "TORCH_NPU_SANITIZER"
    TASK_QUEUE = "TASK_QUEUE_ENABLE"
    TRANSFER_TO_NPU = "TORCH_TRANSFER_TO_NPU"

    @classmethod
    def save_autoload_state(cls) -> str:
        return os.getenv(cls.AUTO_LOAD, "1")

    @classmethod
    def disable_autoload(cls) -> str:
        old = cls.save_autoload_state()
        os.environ[cls.AUTO_LOAD] = "0"
        return old

    @classmethod
    def restore_autoload_state(cls, value: str) -> None:
        os.environ[cls.AUTO_LOAD] = value

    @classmethod
    def is_sanitizer_enabled(cls) -> bool:
        return cls.SANITIZER in os.environ

    @classmethod
    def get_transfer_mode(cls) -> str:
        return os.getenv(cls.TRANSFER_TO_NPU, "0")

    @classmethod
    def get_interactive_mode(cls) -> bool:
        return hasattr(sys, "ps1") or getattr(sys.flags, "interactive", False) or ("ipykernel" in sys.modules)
```

### 5.2 `core/` - 核心初始化

**职责**：初始化前检查与模块装载。
**迁移内容**：`check_device_conflict`、`check_cann`、入口 import 列表、阶段屏障。

```python
# _internal/core/pre_init.py
import torch

class PreInitChecker:
    @staticmethod
    def check_device_conflict():
        acc = torch._C._get_accelerator()
        if acc.type != "cpu":
            raise RuntimeError(f"Two accelerators cannot be used at the same time: npu and {acc.type}")

    @staticmethod
    def check_cann_availability():
        try:
            import torch_npu.npu  # noqa: F401
        except ImportError as e:
            msg = str(e)
            if "libhccl.so" in msg:
                e.msg += ". Please check CANN/compiler package and source set_env.sh."
            elif "libascendcl.so" in msg:
                e.msg += ". Please check CANN/runtime package and source set_env.sh."
            raise
```

```python
# _internal/core/barriers.py
class InitBarriers:
    BOOTSTRAP = "bootstrap"
    CORE_LOAD = "core_load"
    SIDE_EFFECT_LOAD = "side_effect_load"
    REGISTER_PATCH = "register_patch"
    EXTENSION_BARRIER = "extension_barrier"
    OPERATOR_REGISTRATION = "operator_registration"
    POST_EXTENSION = "post_extension"
```

```python
# _internal/core/module_loader.py
import importlib

class ModuleLoader:
    BOOTSTRAP_MODULES = [
        ("torch", "PURE_EXPORT"),
    ]

    CORE_MODULES = [
        ("torch_npu._C", "IMPORT_INIT"),
        ("torch_npu.npu", "IMPORT_INIT"),
        ("torch_npu.npu.amp", "PURE_EXPORT"),
        ("torch_npu.npu.aclnn", "IMPORT_INIT"),
        ("torch_npu.optim", "PURE_EXPORT"),
    ]

    SIDE_EFFECT_MODULES = [
        ("torch_npu.dynamo", "IMPORT_REGISTER"),      # side effect: register dynamo backend
        ("torch_npu._logging", "IMPORT_INIT"),        # side effect: logging init
        ("torch_npu.utils", "IMPORT_INIT"),           # side effect: flopcount/runtime init
        ("torch_npu.profiler", "IMPORT_INIT"),        # side effect: profiler init
        ("torch_npu.utils.hif8_tensor", "IMPORT_INIT"),   # side effect: _C cd_init
        ("torch_npu.utils._afd_ops", "IMPORT_REGISTER"),  # side effect: bind afd symbols
    ]

    IMPORT_ONLY_MODULES = [
        ("torch_npu.distributed.fsdp._add_fsdp_patch", "CALL_PATCH"),
        ("torch_npu.profiler._add_mstx_patch", "CALL_PATCH"),
        ("torch_npu.multiprocessing.reductions", "CALL_PATCH"),
        ("torch_npu.distributed.rpc.backend_registry", "CALL_PATCH"),
    ]

    OPERATOR_MODULES = [
        ("torch_npu.op_plugin", "IMPORT_REGISTER"),
        ("torch_npu.op_plugin.meta", "IMPORT_REGISTER"),
        ("torch_npu.utils.custom_ops", "IMPORT_REGISTER"),
    ]

    POST_MODULES = [
        ("torch_npu._afd", "PURE_EXPORT"),
        ("torch_npu.distributed.rpc", "IMPORT_REGISTER"),
    ]

    @classmethod
    def _load_group(cls, group):
        for name, _sem in group:
            importlib.import_module(name)

    @classmethod
    def load_all(cls):
        cls._load_group(cls.CORE_MODULES)
        cls._load_group(cls.SIDE_EFFECT_MODULES)
        cls._load_group(cls.IMPORT_ONLY_MODULES)

    @classmethod
    def load_operator_modules(cls):
        cls._load_group(cls.OPERATOR_MODULES)

    @classmethod
    def load_post_modules(cls):
        for name, _sem in cls.POST_MODULES:
            try:
                importlib.import_module(name)
            except ImportError:
                pass
```

### 5.3 `registry/` - 注册中心

**职责**：后端、设备模块、dynamo、distributed、operator 注册。
**迁移内容**：privateuse1 注册、distributed 注册、默认设备类型设置、op_plugin/meta/custom_ops 注册。

```python
# _internal/registry/backend.py
import torch
import torch_npu

class BackendRegistry:
    @staticmethod
    def register_privateuse1_backend():
        torch.utils.rename_privateuse1_backend("npu")
        torch._register_device_module("npu", torch_npu.npu)
        unsupported_dtype = [torch.quint8, torch.quint4x2, torch.quint2x4, torch.qint32, torch.qint8]
        torch.utils.generate_methods_for_privateuse1_backend(
            for_tensor=True, for_module=True, for_storage=True, unsupported_dtype=unsupported_dtype
        )
        torch.nn.parameter.UninitializedTensorMixin._allowed_methods.append(torch.Tensor.npu)
```

```python
# _internal/registry/distributed.py
from torch.utils.checkpoint import DefaultDeviceType

class DistributedRegistry:
    @staticmethod
    def register_backends():
        # 封装 hccl/lccl register_backend
        ...

    @staticmethod
    def set_default_device_type():
        DefaultDeviceType.set_device_type("npu")
```

```python
# _internal/registry/operators.py
class OperatorRegistry:
    @staticmethod
    def register_all():
        # 统一承接 op_plugin / meta / custom_ops
        ...
```

### 5.4 `patches/` - 补丁系统

**职责**：统一管理 monkey/class/dynamo/distributed methods 补丁。
**迁移内容**：`_apply_patches`、`_apply_class_patches`、trace rules。

```python
# _internal/patches/patch_manager.py
from .monkey_patches import apply_monkey_patches
from .class_patches import apply_class_patches, apply_distributed_methods_patch
from .dynamo_patches import apply_trace_rule_patch

class PatchManager:
    def apply_all(self):
        apply_monkey_patches()
        apply_class_patches()
        apply_distributed_methods_patch()
        apply_trace_rule_patch()
```

### 5.5 `cleanup/` - 清理系统

**职责**：生命周期清理与异常处理。
**迁移内容**：`_npu_shutdown`、`atexit` 注册、异常钩子封装。

```python
# _internal/cleanup/shutdown.py
import atexit
import torch_npu
from torch_npu.utils._error_code import _except_handler

def _npu_shutdown():
    success = torch_npu._C._npu_shutdown_synchronize()
    torch_npu.distributed.distributed_c10d._destructor_process_group()
    torch_npu._C._npu_shutdown(success)
    _except_handler.handle_exception()
    torch_npu.asd.asd.matmul_check._cleanup()

def register_shutdown_hook():
    atexit.register(_npu_shutdown)
```

### 5.6 `exports/` - 导出管理

**职责**：静态/动态导出拆分，保证排序稳定与去重。
**迁移内容**：`__all__` 初始化与动态 append 逻辑。

```python
# _internal/exports/static_exports.py
_STATIC_ALL = ["HiFloat8Tensor", "erase_stream", "matmul_checksum"]

if _STATIC_ALL != sorted(_STATIC_ALL):
    raise AssertionError("_STATIC_ALL must be kept sorted")
```

```python
# _internal/exports/dynamic_exports.py
import torch

def collect_dynamic_exports(public_npu_functions):
    out = []
    for name in dir(torch.ops.npu):
        if name.startswith("__") or name in {"_dir", "name"}:
            continue
        if name in public_npu_functions:
            out.append(name)
    return sorted(set(out))

def build_all(static_all, dynamic_all):
    merged = list(static_all) + list(dynamic_all)
    if len(merged) != len(set(merged)):
        raise AssertionError("__all__ contains duplicates")
    return merged
```

### 5.7 `_internal/__init__.py` - 初始化总调度

**职责**：把原入口流程变成可测试的阶段化管线。
**迁移内容**：环境、precheck、loader、registry、patch、extension、operator registration、distributed、cleanup。

```python
# _internal/__init__.py
from .config.env_config import EnvironmentConfig
from .core.pre_init import PreInitChecker
from .core.module_loader import ModuleLoader
from .registry.backend import BackendRegistry
from .registry.distributed import DistributedRegistry
from .registry.operators import OperatorRegistry
from .patches.patch_manager import PatchManager
from .cleanup.shutdown import register_shutdown_hook

def initialize() -> str:
    org_autoload = EnvironmentConfig.disable_autoload()

    PreInitChecker.check_device_conflict()
    PreInitChecker.check_cann_availability()
    ModuleLoader.load_all()

    BackendRegistry.register_privateuse1_backend()
    PatchManager().apply_all()

    import torch_npu
    torch_npu._C._initExtension()

    ModuleLoader.load_operator_modules()
    OperatorRegistry.register_all()

    DistributedRegistry.register_backends()
    DistributedRegistry.set_default_device_type()

    ModuleLoader.load_post_modules()
    register_shutdown_hook()
    return org_autoload
```

---

## 六、重构步骤

### 阶段1：结构拆分（不改行为）

* 创建 `_internal/{config,core,registry,patches,cleanup,exports,state}`
* 把 `__init__.py` 逻辑“搬家”到对应模块
* `torch_npu/__init__.py` 改为 orchestrator（只调度步骤）

### 阶段2：导出体系重构（`__all__` 双段）

* 固定导出迁移到 `_STATIC_ALL`
* 动态导出集中到 `dynamic_exports.py`
* 增加排序断言与重复断言
* 将 `public_npu_functions` 纳入统一导出治理

### 阶段3：依赖显式化与副作用注释化

* 在 `module_loader.py` 中维护有序加载清单
* 对副作用模块加注释和阶段约束
* 增加 validator 检查关键状态（如 backend 已注册、_C 已初始化）
* 增加导入语义标签（`PURE_EXPORT` / `IMPORT_INIT` / `IMPORT_REGISTER` / `CALL_PATCH`）

### 阶段4：幂等与可测试增强

* 引入 `init_state` 避免重复 patch/重复注册
* 补齐核心步骤单测（mock `_C` / `torch.distributed` / `torch.ops`）
* 对 `from torch_npu.utils import ...` 路径增加保护或替换

---

## 七、详细文件迁移方案（重点模块）

### 7.1 `torch_npu/__init__.py`

* 仅保留分段调度与少量对外 API 绑定
* 所有复杂逻辑下沉到 `_internal/*`

### 7.2 `_internal/core/module_loader.py`

* 明确“必须先加载”和“可延后加载”的模块组
* 每个高风险模块附注释说明副作用
* 新增导入语义标签

### 7.3 `_internal/core/barriers.py`

* 明确初始化阶段边界
* 作为 validator / init_state / review 的统一依据

### 7.4 `_internal/registry/operators.py`

* 集中承接 `op_plugin`、`meta`、`custom_ops`
* 避免 operator registration 分散在入口文件中

### 7.5 `_internal/exports/*`

* `static_exports.py`：固定导出与排序断言
* `dynamic_exports.py`：动态导出扫描、排序合并、去重保护
* `public_api.py`：公开 API 白名单治理

### 7.6 `_internal/patches/patch_manager.py`

* 串联 monkey/class/dynamo/distributed 补丁
* 实现“已打补丁”标记，避免重复执行

### 7.7 `_internal/cleanup/*`

* 把 shutdown 和 exception hook 从入口剥离
* 统一生命周期管理

---

## 八、测试策略

### 8.1 单元测试

* `test_static_all_sorted`
* `test_all_no_duplicates`
* `test_dynamic_export_order_stable`
* `test_init_stage_order`
* `test_init_idempotent`
* `test_extension_barrier_enforced`
* `test_operator_registration_post_extension_only`

### 8.2 集成测试

* `import torch_npu` 冒烟测试
* backend/distributed/rpc 注册可用性测试
* sanitizer/trace rules 开关测试
* op_plugin/meta/custom_ops 初始化可用性测试

### 8.3 兼容性测试

* 对比改造前后导出 API 集合（而非顺序）
* 关键异常路径文案一致性（特别是 CANN 相关）
* 对比 `_autoload` 行为
* 对比 `torch.ops.npu` 动态公开符号集合

---

## 九、风险控制

### 9.1 风险点

* 导入顺序调整导致隐式依赖破坏
* 补丁重复执行导致行为叠加
* 动态导出遗漏造成 API 回归
* `_initExtension()` 前后调用边界被破坏
* operator registration 提前执行导致 runtime 注册失败
* `utils.__init__` 的隐式初始化污染未完全消除

### 9.2 控制策略

* 阶段化迁移：先搬运不改逻辑，再做 `__all__` 重构
* 引入 `init_state` 幂等保护
* 以 API 集合对比与冒烟测试作为门禁
* 把 `_initExtension()` 前后约束写进 validator
* 为 operator registration 增加 post-extension 断言

### 9.3 回滚方案

* 每阶段单独分支/提交
* 出现问题可只回滚入口调度层，不影响子模块代码

---

## 十、时间规划

### Phase 1（1周）：结构拆分

* [ ] 目录搭建
* [ ] 逻辑迁移
* [ ] 冒烟验证

### Phase 2（3天）：`__all__` 双段化

* [ ] `_STATIC_ALL` + 排序断言
* [ ] `_DYNAMIC_ALL` + 稳定合并
* [ ] 去重保护
* [ ] `public_npu_functions` 归口治理

### Phase 3（1周）：幂等与验证

* [ ] patch/registry 幂等
* [ ] 副作用导入注释与验证器
* [ ] `_initExtension()` 边界约束
* [ ] operator registration 后置约束
* [ ] 测试补齐

### Phase 4（1周）：收敛与文档

* [ ] 文档/迁移指南
* [ ] 回归与性能验证

---

## 十一、验收标准

### 功能验收

* [ ] 所有现有初始化能力行为等价
* [ ] distributed/rpc/dtensor/sanitizer/trace 正常
* [ ] `op_plugin/meta/custom_ops` 初始化行为正常
* [ ] `_autoload` 语义不变

### 代码质量验收

* [ ] 主入口 ≤ 100 行
* [ ] `__all__` 静态排序断言生效
* [ ] 动态导出不受运行时顺序影响
* [ ] 无重复导出
* [ ] `_initExtension()` 前后边界清晰

### 可维护性验收

* [ ] 初始化流程按阶段可读
* [ ] 副作用模块有清晰注释
* [ ] 关键步骤可独立测试
* [ ] `_C` / operator registration / utils 污染边界明确

---

## 十二、`torch_npu/__init__.py` 最终大致实现（融合版）

```python
"""
torch_npu package initialization entry.

组织原则（借鉴 torch/__init__.py）：
1) 声明
2) 加载
3) 注册
4) 导出
5) 收尾
"""

################################################################################
# 1) __all__ 与基础 import
################################################################################

import torch
import torch_npu

from torch_npu._internal import initialize
from torch_npu._internal.config.env_config import EnvironmentConfig
from torch_npu._internal.exports.static_exports import _STATIC_ALL
from torch_npu._internal.exports.dynamic_exports import collect_dynamic_exports, build_all

from torch_npu.npu.utils import _erase_stream as erase_stream
from torch_npu.asd.checksum import _matmul_checksum as matmul_checksum
from torch_npu.utils.hif8_tensor import _HiFloat8Tensor as HiFloat8Tensor

################################################################################
# 2)~5) 初始化总流程（环境/preflight/加载/注册/补丁/收尾）
################################################################################

_ORG_AUTOLOAD = initialize()

################################################################################
# 6) public API 导出（静态 + 动态）
################################################################################

from torch_npu.utils.exposed_api import public_npu_functions

_DYNAMIC_ALL = collect_dynamic_exports(public_npu_functions)
__all__ = build_all(_STATIC_ALL, _DYNAMIC_ALL)

################################################################################
# 7) _autoload 与收尾
################################################################################

def _autoload():
    """
    Entrypoint called by PyTorch.
    Restore autoload switch for subprocess inheritance.
    """
    EnvironmentConfig.restore_autoload_state(_ORG_AUTOLOAD)
```
