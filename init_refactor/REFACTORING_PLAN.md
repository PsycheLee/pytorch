# Torch NPU 初始化模块重构计划

## 一、现状分析

### 1.1 当前代码结构

**文件**: `torch_npu/__init__.py`

**代码规模**: 327行代码

**当前问题**:
- 单一文件承载过多职责
- 环境配置、模块导入、初始化、注册、清理逻辑全部耦合
- 代码块之间缺乏清晰分隔
- 难以测试和维护

### 1.2 问题详细分析

| 行号范围 | 功能描述 | 问题 |
|---------|---------|------|
| 1-15 | 环境变量设置和导入控制 | 硬编码，配置不灵活 |
| 17-38 | 设备检查逻辑 | 与其他逻辑耦合 |
| 40-101 | 大量模块导入 | 无分类，难以追踪依赖 |
| 103-165 | 工具函数定义 | 与业务逻辑混在一起 |
| 167-219 | 补丁应用函数 | 函数过长，职责不单一 |
| 240-273 | 分布式注册 | 逻辑分散 |
| 282-294 | 退出钩子 | 资源管理不集中 |

### 1.3 当前流程图

```
import torch
    ↓
检查设备类型 (CPU only)
    ↓
导入核心模块 (npu, optim, dynamo, _C...)
    ↓
应用Monkey Patches
    ↓
注册privateuse1后端
    ↓
应用Class Patches
    ↓
注册分布式后端
    ↓
设置关闭钩子
    ↓
完成初始化
```

---

## 二、重构目标

### 2.1 核心目标

1. **模块化**: 将初始化逻辑拆分到多个子模块
2. **职责分离**: 每个模块只负责单一职责
3. **可配置性**: 使用配置类管理环境变量
4. **可测试性**: 使各部分可独立测试
5. **可维护性**: 清晰的代码结构和注释

### 2.2 预期指标

| 指标 | 当前值 | 目标值 |
|------|--------|--------|
| 主入口代码行数 | 327行 | ~80行 |
| 子模块数量 | 0 | 8-10个 |
| 函数平均行数 | 50+行 | <30行 |
| 圈复杂度 | 高 | 低 |
| 测试覆盖 | 低 | >80% |

---

## 三、重构方案

### 3.1 推荐结构

```
torch_npu/
├── __init__.py                              # 主入口，简洁明了
│
├── _internal/                               # 内部初始化模块
│   ├── __init__.py                          # 内部模块统一入口
│   │
│   ├── config/                              # 配置管理
│   │   ├── __init__.py
│   │   ├── env_config.py                    # 环境变量配置
│   │   └── runtime_config.py                # 运行时配置
│   │
│   ├── core/                                # 核心初始化
│   │   ├── __init__.py
│   │   ├── pre_init.py                      # 初始化前检查
│   │   ├── environment.py                   # 环境设置
│   │   ├── module_loader.py                 # 模块导入管理
│   │   └── validator.py                     # 验证器
│   │
│   ├── registry/                            # 注册中心
│   │   ├── __init__.py
│   │   ├── backend.py                       # 后端注册
│   │   ├── distributed.py                   # 分布式注册
│   │   ├── device.py                        # 设备模块注册
│   │   └── dynamo.py                        # Dynamo注册
│   │
│   ├── patches/                             # 补丁系统
│   │   ├── __init__.py
│   │   ├── patch_manager.py                 # 统一补丁管理
│   │   ├── monkey_patches.py                # Monkey Patch
│   │   ├── class_patches.py                 # 类补丁
│   │   └── dynamo_patches.py                # Dynamo相关
│   │
│   ├── cleanup/                             # 清理系统
│   │   ├── __init__.py
│   │   ├── shutdown.py                      # 关闭处理
│   │   └── exception_handler.py             # 异常处理
│   │
│   └── utils/                               # 工具函数
│       ├── __init__.py
│       ├── helpers.py                       # 通用辅助函数
│       └── warning_utils.py                 # 警告工具
```

### 3.2 模块职责说明

#### 3.2.1 config/ - 配置管理

**职责**: 统一管理所有环境变量和运行时配置

```python
# _internal/config/env_config.py

class EnvironmentConfig:
    """环境变量配置管理类"""
    
    # 环境变量键
    AUTO_LOAD = "TORCH_DEVICE_BACKEND_AUTOLOAD"
    SANITIZER = "TORCH_NPU_SANITIZER"
    TASK_QUEUE = "TASK_QUEUE_ENABLE"
    ASCEND_PATH = "ASCEND_OPP_PATH"
    
    @classmethod
    def should_disable_autoload(cls) -> bool:
        """是否禁用自动加载"""
        return os.getenv(cls.AUTO_LOAD, "1") == "0"
    
    @classmethod
    def is_sanitizer_enabled(cls) -> bool:
        """是否启用Sanitizer"""
       ITIZER in os return cls.SAN.environ
    
    @classmethod
    def get_interactive_mode(cls) -> bool:
        """是否处于交互模式"""
        return hasattr(sys, 'ps1')
```

#### 3.2.2 core/ - 核心初始化

**职责**: 初始化前的检查和环境设置

```python
# _internal/core/pre_init.py

class PreInitChecker:
    """初始化前检查"""
    
    @staticmethod
    def check_device_conflict():
        """检查设备冲突"""
        acc = torch._C._get_accelerator()
        if acc.type != "cpu":
            raise RuntimeError("Two accelerators cannot be used...")
    
    @staticmethod
    def check_cann_availability():
        """检查CANN可用性"""
        # 检查libhccl.so和libascendcl.so
        pass
```

```python
# _internal/core/module_loader.py

class ModuleLoader:
    """模块加载管理"""
    
    CORE_MODULES = [
        "torch_npu.npu",
        "torch_npu.npu.amp",
        "torch_npu.npu.aclnn",
        "torch_npu.optim",
        "torch_npu.dynamo",
        "torch_npu._C",
    ]
    
    OPTIONAL_MODULES = [
        "torch_npu._afd",
        "torch_npu.op_plugin",
    ]
    
    @classmethod
    def load_core_modules(cls):
        """加载核心模块"""
        for module_name in cls.CORE_MODULES:
            importlib.import_module(module_name)
    
    @classmethod
    def load_optional_modules(cls):
        """加载可选模块"""
        for module_name in cls.OPTIONAL_MODULES:
            try:
                importlib.import_module(module_name)
            except ImportError:
                pass
```

#### 3.2.3 registry/ - 注册中心

**职责**: 统一管理系统各组件的注册

```python
# _internal/registry/backend.py

class BackendRegistry:
    """后端注册管理"""
    
    @staticmethod
    def register_privateuse1_backend():
        """注册privateuse1后端"""
        torch.utils.rename_privateuse1_backend("npu")
        torch._register_device_module('npu', torch_npu.npu)
        
        unsupported_dtype = [torch.quint8, torch.quint4x2, ...]
        torch.utils.generate_methods_for_privateuse1_backend(
            for_tensor=True,
            for_module=True,
            for_storage=True,
            unsupported_dtype=unsupported_dtype
        )
```

```python
# _internal/registry/distributed.py

class DistributedRegistry:
    """分布式注册管理"""
    
    @staticmethod
    def register_backends():
        """注册分布式后端"""
        def hccl_factory(opts, pg_opts):
            # HCCL后端工厂函数
            pass
        
        def lccl_factory(opts, pg_opts):
            # LCCL后端工厂函数
            pass
        
        torch.distributed.Backend.register_backend(
            "hccl", hccl_factory, 
            extended_api=True, devices=["npu"]
        )
        torch.distributed.Backend.register_backend(
            "lccl", lccl_factory,
            extended_api=True, devices=["npu"]
        )
```

#### 3.2.4 patches/ - 补丁系统

**职责**: 统一管理系统中的各类补丁

```python
# _internal/patches/patch_manager.py

class PatchManager:
    """统一补丁管理"""
    
    MONKEY_PATCHES = [
        ("nn.functional", npu_functional),
        ("nn", npu_modules),
    ]
    
    def __init__(self):
        self.applied_patches = []
    
    def apply_all(self):
        """应用所有补丁"""
        self._apply_monkey_patches()
        self._apply_class_patches()
        self._apply_dynamo_patches()
    
    def _apply_monkey_patches(self):
        """应用Monkey Patches"""
        for dest, patch in self.MONKEY_PATCHES:
            self._apply_module_patch(dest, patch)
    
    def _apply_class_patches(self):
        """应用类补丁"""
        _apply_npu_show_warning()
        _add_storage_methods()
        # ... 其他类补丁
```

#### 3.2.5 cleanup/ - 清理系统

**职责**: 管理系统关闭和资源清理

```python
# _internal/cleanup/shutdown.py

class ShutdownManager:
    """统一关闭管理"""
    
    def __init__(self):
        self.hooks = []
    
    def register_shutdown_hook(self, func):
        """注册关闭钩子"""
        atexit.register(func)
    
    def shutdown(self):
        """执行关闭流程"""
        success = torch_npu._C._npu_shutdown_synchronize()
        torch_npu.distributed.distributed_c10d._destructor_process_group()
        torch_npu._C._npu_shutdown(success)
        # ... 其他清理操作
```

---

## 四、重构步骤

### 阶段1：模块拆分（不改变逻辑）

**目标**: 将大文件拆分为逻辑独立的模块，保持功能不变

#### 步骤1.1: 创建目录结构

```bash
mkdir -p torch_npu/_internal/{config,core,registry,patches,cleanup,utils}
touch torch_npu/_internal/{config,core,registry,patches,cleanup,utils}/__init__.py
```

#### 步骤1.2: 迁移配置逻辑

**文件**: `_internal/config/env_config.py`

迁移内容:
- 环境变量键定义
- 环境变量读取方法
- 配置验证逻辑

#### 步骤1.3: 迁移注册逻辑

**文件**: `_internal/registry/backend.py`
**文件**: `_internal/registry/distributed.py`

迁移内容:
- `register_privateuse1_backend()` 逻辑
- `_register_distributed_backend_for_npu()` 逻辑

#### 步骤1.4: 迁移补丁逻辑

**文件**: `_internal/patches/patch_manager.py`

迁移内容:
- `_apply_patches()` 函数
- `_apply_class_patches()` 函数
- `_apply_distributed_methods_patch()` 函数

#### 步骤1.5: 迁移清理逻辑

**文件**: `_internal/cleanup/shutdown.py`

迁移内容:
- `_npu_shutdown()` 函数

#### 步骤1.6: 精简主入口

```python
# torch_npu/__init__.py

from _internal.config.env_config import EnvironmentConfig
from _internal.core.pre_init import PreInitChecker
from _internal.core.module_loader import ModuleLoader
from _internal.registry.backend import BackendRegistry
from _internal.registry.distributed import DistributedRegistry
from _internal.patches.patch_manager import PatchManager
from _internal.cleanup.shutdown import ShutdownManager

def _initialize():
    # 1. 环境检查
    PreInitChecker.check()
    
    # 2. 模块加载
    ModuleLoader.load_all()
    
    # 3. 注册后端
    BackendRegistry.register_all()
    DistributedRegistry.register_backends()
    
    # 4. 应用补丁
    PatchManager.apply_all()
    
    # 5. 设置清理
    ShutdownManager.register()

_initialize()
```

---

### 阶段2：配置类重构

**目标**: 引入配置类管理环境变量，提高可配置性

#### 2.1 创建配置类

```python
# _internal/config/runtime_config.py

class RuntimeConfig:
    """运行时配置"""
    
    def __init__(self):
        self._config = {
            'sanitizer_enabled': EnvironmentConfig.is_sanitizer_enabled(),
            'interactive_mode': EnvironmentConfig.get_interactive_mode(),
        }
    
    @property
    def sanitizer_enabled(self):
        return self._config['sanitizer_enabled']
    
    @property
    def interactive_mode(self):
        return self._config['interactive_mode']
```

#### 2.2 使用配置类

```python
# 在shutdown.py中
if RuntimeConfig().sanitizer_enabled:
    import torch_npu.npu._sanitizer as csan
    csan.enable_npu_sanitizer()
```

---

### 阶段3：面向对象重构

**目标**: 引入初始化器类，统一管理初始化流程

#### 3.1 创建初始化器

```python
# _internal/initializer.py

class NPUInitializer:
    """NPU统一初始化器"""
    
    def __init__(self):
        self.config = RuntimeConfig()
        self.checker = PreInitChecker()
        self.loader = ModuleLoader()
        self.registry = RegistryManager()
        self.patches = PatchManager()
        self.cleanup = ShutdownManager()
    
    def initialize(self):
        """执行完整初始化流程"""
        self._validate_environment()
        self._load_modules()
        self._register_backends()
        self._apply_patches()
        self._setup_cleanup()
        self._finalize()
    
    def _validate_environment(self):
        """环境验证"""
        self.checker.check_device_conflict()
        self.checker.check_cann_availability()
    
    def _load_modules(self):
        """加载模块"""
        self.loader.load_core_modules()
        self.loader.load_optional_modules()
    
    def _register_backends(self):
        """注册后端"""
        self.registry.register_privateuse1()
        self.registry.register_distributed()
    
    def _apply_patches(self):
        """应用补丁"""
        self.patches.apply_all()
    
    def _setup_cleanup(self):
        """设置清理"""
        self.cleanup.register()
    
    def _finalize(self):
        """最终处理"""
        if self.config.interactive_mode:
            os.environ["TASK_QUEUE_ENABLE"] = '0'
```

#### 3.2 使用初始化器

```python
# torch_npu/__init__.py

def _initialize():
    initializer = NPUInitializer()
    initializer.initialize()

_initialize()
```

---

### 阶段4：插件化扩展

**目标**: 支持插件化扩展，提高可维护性

#### 4.1 插件接口

```python
# _internal/plugins/base.py

class InitPlugin:
    """初始化插件基类"""
    
    name = "base"
    
    def pre_init(self, initializer: NPUInitializer):
        """初始化前钩子"""
        pass
    
    def post_init(self, initializer: NPUInitializer):
        """初始化后钩子"""
        pass
```

#### 4.2 插件管理器

```python
# _internal/plugins/manager.py

class PluginManager:
    """插件管理器"""
    
    def __init__(self):
        self.plugins = []
    
    def register_plugin(self, plugin: InitPlugin):
        self.plugins.append(plugin)
    
    def load_plugins(self):
        # 从配置加载插件
        pass
```

---

## 五、详细文件迁移方案

### 5.1 环境配置 (env_config.py)

```python
# torch_npu/_internal/config/env_config.py

import os
import sys

class EnvironmentConfig:
    """环境变量配置管理"""
    
    # 环境变量键
    AUTO_LOAD = "TORCH_DEVICE_BACKEND_AUTOLOAD"
    SANITIZER = "TORCH_NPU_SANITIZER"
    TASK_QUEUE = "TASK_QUEUE_ENABLE"
    ASCEND_PATH = "ASCEND_OPP_PATH"
    
    @classmethod
    def should_disable_autoload(cls) -> bool:
        """是否禁用自动加载"""
        return os.getenv(cls.AUTO_LOAD, "1") == "0"
    
    @classmethod
    def is_sanitizer_enabled(cls) -> bool:
        """是否启用Sanitizer"""
        return cls.SANITIZER in os.environ
    
    @classmethod
    def get_interactive_mode(cls) -> bool:
        """是否处于交互模式"""
        return hasattr(sys, 'ps1')
    
    @classmethod
    def save_autoload_state(cls) -> str:
        """保存自动加载状态"""
        return os.getenv(cls.AUTO_LOAD, "1")
    
    @classmethod
    def restore_autoload_state(cls, value: str):
        """恢复自动加载状态"""
        os.environ[cls.AUTO_LOAD] = value
```

### 5.2 核心初始化 (core/pre_init.py)

```python
# torch_npu/_internal/core/pre_init.py

import os
import time
import torch
from torch_npu.utils._error_code import ErrCode, pta_error

class DeviceConflictError(Exception):
    """设备冲突错误"""
    pass

class PreInitChecker:
    """初始化前检查器"""
    
    @staticmethod
    def check_device_conflict():
        """检查设备冲突"""
        acc = torch._C._get_accelerator()
        if acc.type != "cpu":
            error_code = "ERR00007"
            error_code_msg = "feature not supported"
            submodule_name = "PTA"
            raise DeviceConflictError(
                f"Two accelerators cannot be used at the same time "
                f"in PyTorch: npu and {acc.type}. You can install "
                f"the cpu version of PyTorch to use your npu device, "
                f"or use the {acc.type} device with "
                f"'export TORCH_DEVICE_BACKEND_AUTOLOAD=0'.\n"
                f"[ERROR] {time.strftime('%Y-%m-%d-%H:%M:%S', time.localtime())} "
                f"(PID:{os.getpid()}, Device:-1, RankID:-1) "
                f"{error_code} {submodule_name} {error_code_msg}"
            )
    
    @staticmethod
    def check_cann_availability():
        """检查CANN依赖可用性"""
        try:
            import torch_npu.npu
        except ImportError as e:
            if "libhccl.so" in str(e):
                if "ASCEND_OPP_PATH" in os.environ:
                    e.msg += ". Please check that the compiler package is installed. " \
                             "Please run 'source set_env.sh' in the CANN installation path." \
                             + pta_error(ErrCode.NOT_FOUND)
                else:
                    e.msg += ". Please check that the cann package is installed. " \
                             "Please run 'source set_env.sh' in the CANN installation path." \
                             + pta_error(ErrCode.NOT_FOUND)
            elif "libascendcl.so" in str(e):
                e.msg += ". Please check that the runtime package is installed. " \
                         "Please run 'source set_env.sh' in the CANN installation path." \
                         + pta_error(ErrCode.NOT_FOUND)
            raise
```

### 5.3 模块加载器 (core/module_loader.py)

```python
# torch_npu/_internal/core/module_loader.py

import importlib

class ModuleLoader:
    """模块加载器"""
    
    CORE_MODULES = [
        "torch_npu.npu",
        "torch_npu.npu.amp",
        "torch_npu.npu.aclnn",
        "torch_npu.optim",
        "torch_npu.dynamo",
        "torch_npu._C",
        "torch_npu._logging",
        "torch_npu._afd",
        "torch_npu.profiler",
        "torch_npu.utils._afd_ops",
        "torch_npu.utils.custom_ops",
        "torch_npu.distributed.rpc",
        "torch_npu.op_plugin",
        "torch_npu.op_plugin.meta",
    ]
    
    PATCH_MODULES = [
        "torch_npu.npu.amp.sharded_grad_scaler",
        "torch_npu.contrib.function.npu_functional",
        "torch_npu.contrib.module.npu_modules",
        "torch_npu.utils",
        "torch_npu.utils._dynamo_device",
        "torch_npu.npu._format",
        "torch_npu.multiprocessing.reductions",
        "torch_npu.profiler._add_mstx_patch",
        "torch_npu.distributed.fsdp._add_fsdp_patch",
        "torch_npu.distributed.rpc.backend_registry",
        "torch_npu.utils.exposed_api",
        "torch_npu.utils._error_code",
        "torch_npu.asd.asd",
        "torch_npu.asd.checksum",
        "torch_npu.dynamo",
        "torch_npu._C._distributed_c10d",
        "torch_npu.version",
    ]
    
    @classmethod
    def load_core_modules(cls):
        """加载核心模块"""
        for module_name in cls.CORE_MODULES:
            importlib.import_module(module_name)
    
    @classmethod
    def load_patch_modules(cls):
        """加载补丁相关模块"""
        for module_name in cls.PATCH_MODULES:
            try:
                importlib.import_module(module_name)
            except ImportError:
                pass
    
    @classmethod
    def load_all(cls):
        """加载所有模块"""
        cls.load_core_modules()
        cls.load_patch_modules()
```

### 5.4 注册管理器 (registry/backend.py)

```python
# torch_npu/_internal/registry/backend.py

import torch
import torch_npu.npu

class BackendRegistry:
    """后端注册管理器"""
    
    UNSUPPORTED_DTYPE = [
        torch.quint8,
        torch.quint4x2,
        torch.quint2x4,
        torch.qint32,
        torch.qint8,
    ]
    
    @classmethod
    def register_privateuse1_backend(cls):
        """注册privateuse1后端"""
        torch.utils.rename_privateuse1_backend("npu")
        torch._register_device_module('npu', torch_npu.npu)
        torch.utils.generate_methods_for_privateuse1_backend(
            for_tensor=True,
            for_module=True,
            for_storage=True,
            unsupported_dtype=cls.UNSUPPORTED_DTYPE
        )
        torch.nn.parameter.UninitializedTensorMixin._allowed_methods.append(
            torch.Tensor.npu
        )
    
    @classmethod
    def register_all(cls):
        """注册所有后端"""
        cls.register_privateuse1_backend()
```

### 5.5 补丁管理器 (patches/patch_manager.py)

```python
# torch_npu/_internal/patches/patch_manager.py

import sys
import types
import torch
from torch_npu.utils._error_code import ErrCode, pta_error

class PatchError(Exception):
    """补丁应用错误"""
    pass

class PatchManager:
    """统一补丁管理器"""
    
    MONKEY_PATCHES = [
        ["nn.functional", None],  # 需要从npu_functional导入
        ["nn", None],             # 需要从npu_modules导入
    ]
    
    def __init__(self):
        self.applied_patches = []
    
    def apply_all(self):
        """应用所有补丁"""
        self._apply_monkey_patches()
        self._apply_class_patches()
    
    def _get_module(self, module_list, root_module=torch):
        """获取模块"""
        if len(module_list) <= 1:
            return root_module
        
        if hasattr(root_module, module_list[0]):
            return self._get_module(module_list[1:], getattr(root_module, module_list[0]))
        else:
            empty_module_name = f'{root_module.__name__}.{module_list[0]}'
            sys.modules[empty_module_name] = types.ModuleType(empty_module_name)
            setattr(root_module, module_list[0], sys.modules.get(empty_module_name))
            return self._get_module(module_list[1:], getattr(root_module, module_list[0]))
    
    def _apply_monkey_patches(self):
        """应用Monkey Patches"""
        from torch_npu.contrib.function import npu_functional
        from torch_npu.contrib.module import npu_modules
        
        monkey_patches = [
            ["nn.functional", npu_functional],
            ["nn", npu_modules],
        ]
        
        for dest, patch in monkey_patches:
            dest_module = self._get_module(dest.split('.'), root_module=torch)
            last_module_level = dest.split(".")[-1]
            
            if not isinstance(patch, types.ModuleType):
                setattr(dest_module, last_module_level, patch)
                continue
            
            if not hasattr(dest_module, last_module_level) or not hasattr(patch, '__all__'):
                setattr(dest_module, last_module_level, patch)
                sys.modules[f'{dest_module.__name__}.{last_module_level}'] = patch
                continue
            
            if not hasattr(patch, '__all__'):
                raise PatchError("Patch module must have __all__ definition." + 
                               pta_error(ErrCode.NOT_SUPPORT))
            
            dest_module = getattr(dest_module, last_module_level)
            for attr in patch.__all__:
                setattr(dest_module, attr, getattr(patch, attr))
            
            self.applied_patches.append(dest)
    
    def _apply_class_patches(self):
        """应用类补丁"""
        from torch_npu.utils import (
            _apply_module_patch, _add_tensor_methods, _add_collect_env_methods,
            _add_storage_methods, _add_serialization_methods, add_dynamo_methods,
            add_perf_dump_patch, add_optim_method, _inductor_register_device_op_overrides,
            _apply_npu_show_warning, _apply_npugraph_tree_methods, _apply_dlpack_patch
        )
        from torch_npu.utils._dynamo_device import _dynamo_register_interface_for_device
        from torch_npu.npu._format import _apply_npu_format_patch
        from torch_npu.multiprocessing.reductions import _add_reductions_methods
        from torch_npu.profiler._add_mstx_patch import _apply_mstx_patch
        from torch_npu.distributed.fsdp._add_fsdp_patch import _apply_fsdp_patch
        from torch_npu.distributed import distributed_c10d
        from torch_npu import distributed as npu_distributed
        
        # 应用各类补丁
        _apply_npu_show_warning()
        _add_storage_methods()
        _apply_dlpack_patch()
        _apply_module_patch()
        _add_tensor_methods()
        _add_serialization_methods()
        _add_intercept_methods()
        _add_collect_env_methods()
        add_dynamo_methods()
        add_optim_method()
        
        # Sharded Grad Scaler
        from torch_npu.npu.amp.sharded_grad_scaler import _ShardedGradScaler
        torch.distributed.fsdp.sharded_grad_scaler.ShardedGradScaler = _ShardedGradScaler
        
        add_perf_dump_patch()
        self._apply_distributed_methods_patch()
        _apply_mstx_patch()
        _add_reductions_methods()
        _apply_npu_format_patch()
        _apply_fsdp_patch()
        _apply_npugraph_tree_methods()
    
    def _apply_distributed_methods_patch(self):
        """应用分布式方法补丁"""
        from torch_npu import distributed as npu_distributed
        from torch_npu import distributed_c10d as npu_dist_c10d
        
        torch._C._distributed_c10d._verify_params_across_processes = \
            npu_distributed._verify_params_across_processes
        torch.distributed.batch_isend_irecv = npu_dist_c10d._batch_isend_irecv
        torch.distributed.distributed_c10d.batch_isend_irecv = npu_dist_c10d._batch_isend_irecv
        torch.distributed.gather = npu_dist_c10d._gather
        torch.distributed.distributed_c10d.gather = npu_dist_c10d._gather
        torch.distributed.gather_object = npu_dist_c10d._gather_object
        torch.distributed.distributed_c10d.gather_object = npu_dist_c10d._gather_object
        torch.distributed.is_hccl_available = npu_distributed.is_hccl_available
        torch.distributed.reinit_process_group = npu_distributed.reinit_process_group
        torch.distributed.distributed_c10d.rendezvous = \
            npu_dist_c10d._trigger_rendezvous_decorator(
                torch.distributed.distributed_c10d.rendezvous
            )
        torch.distributed.launcher.api._get_addr_and_port = \
            npu_dist_c10d._trigger__get_addr_and_port_decorator(
                torch.distributed.launcher.api._get_addr_and_port
            )
        torch._C._distributed_c10d.ProcessGroup._get_sequence_number_for_group = \
            npu_dist_c10d._hccl_get_sequence_number_for_group
```

### 5.6 关闭管理器 (cleanup/shutdown.py)

```python
# torch_npu/_internal/cleanup/shutdown.py

import atexit
import torch_npu

class ShutdownManager:
    """关闭管理器"""
    
    def __init__(self):
        self.hooks = []
    
    def register(self):
        """注册关闭钩子"""
        atexit.register(self._npu_shutdown)
    
    def _npu_shutdown(self):
        """NPU关闭处理"""
        success = torch_npu._C._npu_shutdown_synchronize()
        torch_npu.distributed.distributed_c10d._destructor_process_group()
        torch_npu._C._npu_shutdown(success)
        
        from torch_npu.utils._error_code import _except_handler
        _except_handler.handle_exception()
        
        torch_npu.asd.asd.matmul_check._cleanup()
        
        if torch_npu.npu.aclnn._use_static_aclnn_kernel:
            from torch_npu._inductor.npu_static_kernel import uninstall_static_kernel
            uninstall_static_kernel()
    
    def shutdown(self):
        """执行关闭"""
        self._npu_shutdown()
```

### 5.7 精简后的主入口

```python
# torch_npu/__init__.py

__all__ = ["erase_stream", "matmul_checksum", "HiFloat8Tensor"]

import os
import sys

# 禁用自动加载
ORG_AUTOLOAD = os.getenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "1")
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import torch
from torch.utils.checkpoint import DefaultDeviceType

# 内部模块导入
from _internal.config.env_config import EnvironmentConfig
from _internal.core.pre_init import PreInitChecker
from _internal.core.module_loader import ModuleLoader
from _internal.registry.backend import BackendRegistry
from _internal.registry.distributed import DistributedRegistry
from _internal.patches.patch_manager import PatchManager
from _internal.cleanup.shutdown import ShutdownManager

def _initialize():
    """初始化函数"""
    # 1. 环境检查
    PreInitChecker.check_device_conflict()
    PreInitChecker.check_cann_availability()
    
    # 2. 模块加载
    ModuleLoader.load_core_modules()
    ModuleLoader.load_patch_modules()
    
    # 3. 注册后端
    BackendRegistry.register_privateuse1_backend()
    
    # 4. 应用补丁
    PatchManager().apply_all()
    
    # 5. 注册分布式后端
    DistributedRegistry.register_backends()
    
    # 6. 设置关闭钩子
    ShutdownManager().register()
    
    # 7. 最终初始化
    torch_npu._C._initExtension()
    
    # 8. 分布式设置
    DefaultDeviceType.set_device_type("npu")
    
    # 9. 动态配置
    _configure_runtime()
    
    # 10. 交互模式处理
    _handle_interactive_mode()

def _configure_runtime():
    """运行时配置"""
    from torch_npu.utils import _cann_package_check, _add_intercept_methods
    from torch_npu.utils import _register_ops_under_dtensor_rules
    from torch_npu.utils._dynamo_device import _dynamo_register_interface_for_device
    from torch_npu.profiler._add_mstx_patch import _apply_mstx_patch
    from torch_npu.distributed.rpc.backend_registry import _rpc_backend_registry
    from torch_npu.dynamo import _patch_npu_trace_rules
    
    _cann_package_check()
    _add_intercept_methods()
    _register_ops_under_dtensor_rules()
    _dynamo_register_interface_for_device()
    _apply_mstx_patch()
    _rpc_backend_registry()
    _patch_npu_trace_rules()
    
    # 注册inductor设备操作覆盖
    from torch_npu.utils import _inductor_register_device_op_overrides
    _inductor_register_device_op_overrides()
    
    # Sanitizer
    if EnvironmentConfig.is_sanitizer_enabled():
        import torch_npu.npu._sanitizer as csan
        csan.enable_npu_sanitizer()

def _handle_interactive_mode():
    """交互模式处理"""
    if hasattr(sys, 'ps1'):
        os.environ["TASK_QUEUE_ENABLE"] = '0'
        import warnings
        warnings.warn(
            "On the interactive interface, the value of TASK_QUEUE_ENABLE is set to 0 by default. "
            "Do not set it to 1 to prevent some unknown errors"
        )

def _autoload():
    """PyTorch自动加载入口"""
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = ORG_AUTOLOAD

# 执行初始化
_initialize()
```

---

## 六、测试策略

### 6.1 单元测试

```python
# test_internal/test_config.py

import pytest
from torch_npu._internal.config.env_config import EnvironmentConfig

def test_should_disable_autoload():
    assert EnvironmentConfig.should_disable_autoload() == True

def test_is_sanitizer_enabled():
    assert EnvironmentConfig.is_sanitizer_enabled() == False
```

### 6.2 集成测试

```python
# test_internal/test_initialization.py

import pytest
from torch_npu._internal import NPUInitializer

def test_full_initialization():
    initializer = NPUInitializer()
    initializer.initialize()
    # 验证初始化成功
```

### 6.3 迁移测试

```python
# test_internal/test_migration.py

def test_functional_equivalence():
    """验证重构后功能等价"""
    # 运行原始代码
    # 运行重构后代码
    # 比较结果
    pass
```

---

## 七、风险控制

### 7.1 向后兼容性

- 保持`__all__`导出不变
- 保持公开API接口不变
- 保持错误信息格式不变

### 7.2 渐进式重构

1. **第一阶段**: 模块拆分，保持逻辑不变
2. **第二阶段**: 配置类重构
3. **第三阶段**: 面向对象重构
4. **第四阶段**: 插件化扩展

每个阶段都确保代码可运行，可测试。

### 7.3 回滚方案

- 使用Git分支管理重构
- 每个阶段创建标签
- 保持主分支稳定

---

## 八、时间规划

### Phase 1: 模块拆分 (1周)
- [ ] 创建目录结构
- [ ] 迁移配置逻辑
- [ ] 迁移注册逻辑
- [ ] 迁移补丁逻辑
- [ ] 迁移清理逻辑
- [ ] 精简主入口
- [ ] 测试验证

### Phase 2: 配置重构 (3天)
- [ ] 创建配置类
- [ ] 重构环境变量读取
- [ ] 添加配置验证
- [ ] 测试验证

### Phase 3: 面向对象重构 (1周)
- [ ] 创建初始化器类
- [ ] 重构初始化流程
- [ ] 添加生命周期管理
- [ ] 测试验证

### Phase 4: 插件化扩展 (1周)
- [ ] 定义插件接口
- [ ] 实现插件管理器
- [ ] 添加插件支持
- [ ] 文档编写

**总计**: 4周

---

## 九、验收标准

### 功能验收
- [ ] 所有现有功能正常工作
- [ ] 错误信息格式保持一致
- [ ] 性能无明显下降

### 代码质量验收
- [ ] 主入口代码 < 100行
- [ ] 每个函数 < 50行
- [ ] 测试覆盖率 > 80%
- [ ] 无循环依赖

### 文档验收
- [ ] 更新README
- [ ] 添加开发者文档
- [ ] 编写迁移指南
