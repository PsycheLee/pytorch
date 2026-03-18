# SHMEM 功能开发指南

> PyTorch NPU SHMEM（共享内存）功能完整开发文档  
> 涵盖需求分析、架构设计、核心实现、测试策略及扩展规划

---

## 目录

1. [需求分析](#一需求分析)
2. [整体架构设计](#二整体架构设计)
3. [核心模块实现](#三核心模块实现)
4. [测试策略](#四测试策略)
5. [关键技术点](#五关键技术点)
6. [扩展性考虑](#六扩展性考虑)
7. [开发总结](#七开发总结)
8. [附录：代码文件清单](#附录代码文件清单)

---

## 一、需求分析

### 1.1 原始需求拆解

| 需求项 | 描述 |
|-------|------|
| 功能接口 | 提供 shmem 初始化和内存管理相关的功能接口 |
| 通信配置 | 提供通信域配置 shmem 和基于 shmem 通信接口 |

### 1.2 客户商业价值

| 价值点 | 说明 |
|-------|------|
| **全局共享内存对称访问** | 提升易用性和编程效率 |
| **Host 侧接口** | 提供共享库管理功能 |
| **Device 侧接口** | NPU 发起的低延时、细粒度访存操作，支撑高性能通算融合算子 |
| **多接口支持** | 支持 UBMEM、URMA 等多种接口及访存语义，应对不同通信范围需求 |

### 1.3 技术约束

- **依赖**: CANN 提供 shmem 管理和通信能力（libshmem.so）
- **现状**: 内存管理可验证，通信功能短时间无法验证
- **策略**: 分层设计，Host 侧接口先行，Device 侧通信预留扩展

---

## 二、整体架构设计

### 2.1 四层架构模型

```
┌─────────────────────────────────────────────────────────────┐
│  Layer 1: 测试层 (Test)                                     │
│  test/distributed/shmem/test_shmem.py                       │
│  - 单元测试用例                                              │
│  - 分布式测试场景                                            │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 2: Python API 层                                      │
│  torch_npu/distributed/shmem/                               │
│  - shmem_api.py: 高级 API 封装                                │
│  - __init__.py: 模块导出                                     │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 3: PyTorch SymmetricMemory 框架层                     │
│  torch.distributed._symmetric_memory                        │
│  - 设备无关的对称内存抽象                                     │
│  - 分配器注册机制 (register_allocator)                        │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 4: C++ 实现层                                         │
│  torch_npu/csrc/distributed/symm_mem/                       │
│  - NPUSHMEMSymmetricMemory.cpp: 分配器实现                   │
│  - NPUSHMEMExtension.cpp: 初始化流程                         │
│  - NPUSHMEMInterface.cpp: CANN 动态加载                       │
│  - NPUSymmetricMemoryUtils.hpp: Store 交换工具               │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 5: CANN 底层 (libshmem.so)                            │
│  third_party/shmem/include/shmem_host_def.h                 │
│  - aclshmem_malloc/free/ptr/init/finalize                   │
│  - 运行时动态加载                                             │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 设计决策

#### 决策 1: 复用 PyTorch 原生 SymmetricMemory 框架

| 项目 | 说明 |
|-----|------|
| **原因** | PyTorch 已有成熟的对称内存抽象，支持多后端 |
| **方式** | 实现 `NPUSHMEMSymmetricMemoryAllocator` 并注册到 `PrivateUse1` 设备 |
| **好处** | 与 PyTorch 生态无缝集成，用户接口一致 |

#### 决策 2: 分层封装 CANN 接口

| 文件 | 职责 |
|-----|------|
| `NPUSHMEMInterface.cpp` | 动态加载 libshmem.so，提供统一的 `Aclshmem_*` 接口 |
| `NPUSHMEMExtension.cpp` | SHMEM 初始化流程（UniqueID 交换、attr 设置） |
| `NPUSHMEMSymmetricMemory.cpp` | 与 PyTorch 框架对接，实现 alloc/free/rendezvous |
| **好处** | 职责清晰，便于维护和扩展 |

#### 决策 3: Python 层提供高级 API

| 项目 | 说明 |
|-----|------|
| **原因** | CANN 接口偏底层，需要封装成用户友好的 API |
| **内容** | `is_shmem_available()`, `initialize_shmem()`, `ShmemAllocator` 等 |
| **好处** | 提升易用性，符合客户价值 |

---

## 三、核心模块实现

### 3.1 C++ 层：动态加载机制 (NPUSHMEMInterface.cpp)

**问题**: CANN 的 libshmem.so 是运行时依赖，编译时可能不存在

**解决方案**: 使用 dlopen/dlsym 动态加载

```cpp
// 注册库
REGISTER_LIBRARY(libshmem)

// 加载函数（带回退机制）
LOAD_FUNCTION(aclshmem_malloc)

// 首次调用时懒加载
GET_FUNC(aclshmem_malloc) {
    // 支持 aclshmem_* 和 shmem_* 两种命名风格
    // 如果 aclshmem_* 不存在，回退到 shmem_*
}
```

**关键接口封装**:

| 接口 | 功能 |
|-----|------|
| `Aclshmem_malloc(size)` | 分配对称内存 |
| `Aclshmem_free(ptr)` | 释放对称内存 |
| `Aclshmem_ptr(ptr, pe)` | 获取远端 PE 的对称地址 |
| `Aclshmemx_init_attr()` | 初始化 SHMEM |
| `Aclshmemx_get_uniqueid()` | 获取唯一标识符（用于 Rank 间交换） |

### 3.2 C++ 层：初始化流程 (NPUSHMEMExtension.cpp)

**问题**: SHMEM 需要所有 Rank 协同初始化

**解决方案**: 通过 Store 交换 UniqueID

```cpp
initialize_npushmem_with_store(rank, world_size, store) {
    // 1. 配置 TLS
    Aclshmemx_set_conf_store_tls()
    
    // 2. Rank 0 获取 UniqueID
    if (rank == 0) {
        Aclshmemx_get_uniqueid(&unique_id)
    }
    
    // 3. 通过 Store 广播 UniqueID 到所有 Rank
    NPUStoreExchange::all_gather(store, rank, world_size, unique_id)
    
    // 4. 设置初始化属性
    Aclshmemx_set_attr_uniqueid_args(rank, world_size, unique_id, attr)
    
    // 5. 执行初始化
    Aclshmemx_init_attr(INIT_WITH_DEFAULT, attr)
}
```

**流程图**:

```
┌─────────────┐
│ 开始初始化   │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│ 配置 TLS     │
└──────┬──────┘
       │
       ▼
┌─────────────┐     是    ┌─────────────┐
│ rank == 0 ? │──────────▶│ 获取 UniqueID│
└──────┬──────┘           └──────┬──────┘
       │                        │
       │ 否                     │
       └──────────┬─────────────┘
                  │
                  ▼
         ┌────────────────┐
         │ Store 广播      │
         │ all_gather     │
         └───────┬────────┘
                 │
                 ▼
         ┌────────────────┐
         │ 设置初始化属性  │
         └───────┬────────┘
                 │
                 ▼
         ┌────────────────┐
         │ 执行初始化      │
         │ init_attr      │
         └───────┬────────┘
                 │
                 ▼
         ┌────────────────┐
         │ 初始化完成 ✓    │
         └────────────────┘
```

### 3.3 C++ 层：分配器实现 (NPUSHMEMSymmetricMemory.cpp)

**核心类**: `NPUSHMEMSymmetricMemoryAllocator`

```cpp
// 静态注册（模块加载时自动执行）
REGISTER_SYMMETRIC_MEMORY_ALLOCATOR(PrivateUse1, NPUSHMEMSymmetricMemoryAllocator)

// 分配接口
alloc(size, device_idx) {
    // 首次调用时触发初始化
    if (!initialized_) {
        initialize_npushmem_with_store(...)
    }
    // 调用 CANN 接口分配
    ptr = Aclshmem_malloc(size)
    // 创建 Allocation 对象（RAII 管理生命周期）
    return NPUSHMEMAllocation(ptr, size, device_idx)
}

// Rendezvous 接口
rendezvous(ptr, group_name) {
    // 1. 交换 rank ↔ global_rank 映射
    NPUStoreExchange::all_gather(store, ...)
    
    // 2. 获取所有 Rank 的远端指针
    for (r in 0..world_size) {
        remote_ptr = Aclshmem_ptr(ptr, rank_to_global_rank[r])
        buffers_.push_back(remote_ptr)
    }
    
    // 3. 创建 SymmetricMemory 对象
    return NPUSHMEMSymmetricMemory(buffers_)
}

// 释放接口
free(ptr) {
    Aclshmem_free(ptr)
}
```

### 3.4 Python 层：API 封装 (shmem_api.py)

**设计原则**: 简洁、易用、文档完善

```python
# 1. 基础查询
def is_shmem_available() -> bool:
    """检查 SHMEM 是否可用"""
    return _is_shmem_available()

# 2. 初始化/清理
def initialize_shmem(rank, world_size, store, symmetric_mem_size) -> bool:
    """初始化 SHMEM"""
    
def finalize_shmem() -> bool:
    """清理 SHMEM 资源"""

# 3. 内存分配
def shmem_empty(size, dtype, device) -> torch.Tensor:
    """分配对称内存 tensor"""
    return symm_mem.empty(size, dtype=dtype, device=device)

# 4. 分配器类
class ShmemAllocator:
    """高级内存管理器"""
    def __init__(self, device=None, group_name=None):
        ...
    
    def allocate(self, size, dtype) -> Tensor:
        """分配共享内存"""
        
    def rendezvous(self, tensor):
        """同步 tensor 到所有 Rank"""
        
    def allocate_and_rendezvous(self, size, dtype) -> Tensor:
        """一步完成分配和同步"""
        
    def free_all(self):
        """释放所有分配"""

# 5. 对称访问接口（客户价值 1）
def get_symmetric_memory(tensor):
    """获取对称内存句柄"""
    
def shmem_ptr(tensor, peer_rank):
    """获取远端 Rank 的内存指针"""
    
def get_buffer_ptrs(tensor, group_name=None):
    """获取所有 Rank 的 buffer 指针"""
    
def get_rank_info(tensor, group_name=None):
    """获取 rank 和 world_size 信息"""
```

### 3.5 模块导出 (__init__.py)

```python
"""
SHMEM (Shared Memory) module for PyTorch NPU.

Key Features:
1. Global symmetric memory access - improves usability and programming efficiency
2. Host-side interfaces for shared memory management
3. Device-side interfaces for memory access and communication
4. Support for UBMEM, URMA and other access semantics
"""

__all__ = [
    # 初始化/清理
    "is_shmem_available", "initialize_shmem", "finalize_shmem",
    # 内存分配
    "ShmemAllocator", "shmem_empty",
    # 通信域配置
    "enable_shmem_for_group",
    # 对称访问
    "get_symmetric_memory", "shmem_ptr",
    # Host 侧管理
    "get_buffer_ptrs", "get_rank_info",
]

from torch_npu.distributed.shmem.shmem_api import (
    is_shmem_available,
    initialize_shmem,
    finalize_shmem,
    ShmemAllocator,
    shmem_empty,
    enable_shmem_for_group,
    get_symmetric_memory,
    shmem_ptr,
    get_buffer_ptrs,
    get_rank_info,
)
```

---

## 四、测试策略

### 4.1 测试分层

```
TestShmemAPI (单元测试 - 非分布式)
├── test_is_shmem_available()      # 检查可用性
└── test_shmem_allocator_init()    # 检查分配器初始化

NPUSHMEMSymmetricMemoryTest (分布式测试 - 2 进程)
├── test_alloc()                   # 基础分配
├── test_alloc_free()              # 分配 + 释放
├── test_shmem_copy()              # 内存拷贝
├── test_shmem_matmul()            # 矩阵乘法（一端 shmem）
└── test_shmem_matmul1()           # 矩阵乘法（两端 shmem）
```

### 4.2 测试 Fixture

```python
@instantiate_parametrized_tests
@skip("request shmem")
class NPUSHMEMSymmetricMemoryTest(MultiProcContinuousTest):
    world_size = 2  # 2 进程测试
    backend = "hccl"
    
    @classmethod
    def setUpClass(cls):
        # 启动多进程，每进程一个 NPU
        super().setUpClass()
        dev_id = cls.rank % torch.npu.device_count()
        cls.device = torch.device(f"npu:{dev_id}")
    
    def _init_device(self):
        torch.npu.set_device(self.device)
        torch.empty(1, device=self.device)  # 触发设备初始化
```

### 4.3 测试流程（以 test_alloc 为例）

```python
@skipIfUnsupportMultiNPU(2)
def test_alloc(self) -> None:
    self._init_device()
    
    # 1. 启用对称内存
    group_name = dist.group.WORLD.group_name
    symm_mem.enable_symm_mem_for_group(group_name)
    
    # 2. 定义分配函数
    def foo():
        inp = symm_mem.empty(1024, dtype=torch.float, device=self.device)
        symm_mem.rendezvous(inp, group=group_name)
    
    # 3. 执行分配（触发 SHMEM 初始化）
    foo()
    
    # 4. 再次分配
    out = symm_mem.empty(1024, dtype=torch.float, device=self.device)
    symm_mem.rendezvous(out, group=group_name)
    
    # 5. 作用域结束，自动释放
```

### 4.4 测试调用流程图

```
┌──────────────────────────────────────────────────────────────┐
│                     test_alloc 测试流程                       │
└──────────────────────────────────────────────────────────────┘

┌─────────────┐
│ 开始测试     │
└──────┬──────┘
       │
       ▼
┌─────────────────────────────────────────┐
│ setUpClass(): 启动 2 进程，设置 backend=hccl │
└──────────────┬──────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│ _init_device():设置 NPU 设备                │
└──────────────┬──────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│ symm_mem.enable_symm_mem_for_group()    │
│   └─▶ 注册 NPUSHMEMSymmetricMemoryAllocator │
└──────────────┬──────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│ symm_mem.empty(1024, dtype, device)     │
│   └─▶ 首次调用触发初始化                  │
│        ├─▶ get_uniqueid (Rank 0)          │
│        ├─▶ Store 广播                      │
│        ├─▶ init_attr                      │
│        └─▶ Aclshmem_malloc                │
└──────────────┬──────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│ symm_mem.rendezvous(inp, group)         │
│   └─▶ 获取所有 Rank 的远端指针              │
│        └─▶ Aclshmem_ptr(ptr, pe)          │
└──────────────┬──────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│ 测试通过 ✓                              │
└─────────────────────────────────────────┘
```

---

## 五、关键技术点

### 5.1 动态加载机制

| 项目 | 说明 |
|-----|------|
| **问题** | CANN 库运行时依赖，编译时可能不存在 |
| **方案** | dlopen/dlsym + 懒加载 + 回退机制 |
| **实现** | `REGISTER_LIBRARY` + `LOAD_FUNCTION` + `GET_FUNC` |

### 5.2 UniqueID 交换

| 项目 | 说明 |
|-----|------|
| **问题** | SHMEM 初始化需要所有 Rank 共享同一个 UniqueID |
| **方案** | Rank 0 获取 → Store 广播 → 所有 Rank 设置 |
| **工具** | `NPUStoreExchange::all_gather()` |

### 5.3 对称地址映射

| 项目 | 说明 |
|-----|------|
| **问题** | 如何访问远端 Rank 的内存 |
| **方案** | `aclshmem_ptr(ptr, pe)` 返回对称地址 |
| **使用** | Rendezvous 时获取所有 Rank 的远端指针 |

### 5.4 RAII 内存管理

| 项目 | 说明 |
|-----|------|
| **问题** | 确保内存正确释放 |
| **方案** | `NPUSHMEMAllocation` 析构时自动调用 `Aclshmem_free` |

### 5.5 设备类型映射

| 项目 | 说明 |
|-----|------|
| **问题** | NPU 设备在 PyTorch 中是 `PrivateUse1` |
| **方案** | 分配器注册到 `c10::DeviceType::PrivateUse1` |

---

## 六、扩展性考虑

### 6.1 通信功能预留

```cpp
// 当前标记为 TODO
void barrier() { 
    /* to be done */ 
}

void put_signal(void* dst, void* src, size_t size, int pe) { 
    /* to be done */ 
}

void wait_signal(void* addr, uint64_t value) { 
    /* to be done */ 
}
```

### 6.2 多接口支持

| 接口类型 | 说明 | 扩展方式 |
|---------|------|---------|
| **UBMEM** | 统一虚拟内存 | 新增 `NPURMAMemoryAllocator` |
| **URMA** | 远端内存访问 | 新增 `NPURMAMemoryAllocator` |

### 6.3 Python API 扩展

```python
# 未来可添加
def shmem_put(local_tensor, remote_tensor, pe):
    """将本地数据写入远端内存"""

def shmem_get(remote_tensor, local_tensor, pe):
    """从远端内存读取数据"""

def shmem_barrier(group_name):
    """SHMEM Barrier 同步"""
```

---

## 七、开发总结

### 7.1 分层设计的好处

| 好处 | 说明 |
|-----|------|
| **清晰职责** | 每层只做一件事 |
| **易于测试** | 可独立测试每层 |
| **便于扩展** | 新增功能只需修改对应层 |

### 7.2 复用 PyTorch 框架

| 项目 | 说明 |
|-----|------|
| 利用 | `torch.distributed._symmetric_memory` 抽象 |
| 用户接口 | 与 PyTorch 原生一致 |
| 好处 | 减少学习成本 |

### 7.3 动态加载的必要性

| 项目 | 说明 |
|-----|------|
| 解耦 | 编译依赖 |
| 支持 | 运行时检测 |
| 降级 | 不可用时返回 False |

### 7.4 客户价值映射

| 客户价值 | 实现 |
|---------|------|
| 全局共享内存对称访问 | `shmem_ptr()`, `get_buffer_ptrs()`, Rendezvous |
| Host 侧管理接口 | `initialize_shmem()`, `finalize_shmem()`, `ShmemAllocator` |
| Device 侧低延时访存 | CANN `aclshmem_malloc/ptr` 直接映射 |
| 多接口支持 | 架构预留 UBMEM/URMA 扩展点 |

---


## 补充：enable_symm_mem_for_group 调用链详解

### 问题：`symm_mem.enable_symm_mem_for_group(group_name)` 是怎么调用到 C++ 的？

### 完整调用链路

```
┌─────────────────────────────────────────────────────────────┐
│  Layer 1: Python 层 (用户代码)                               │
│  test_shmem.py / shmem_api.py                               │
│  symm_mem.enable_symm_mem_for_group(group_name)             │
│  (torch.distributed._symmetric_memory 模块)                  │
└─────────────────────────────────────────────────────────────┘
                              │
                              │ 1. Python 调用
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  Layer 2: PyTorch 原生 Python 绑定                            │
│  torch/csrc/distributed/c10d/SymmetricMemory.cpp            │
│  THPDistributedSymmetricMemory_enable_symm_mem_for_group()  │
│  (pybind11 绑定函数)                                          │
└─────────────────────────────────────────────────────────────┘
                              │
                              │ 2. 调用 C++ 核心函数
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  Layer 3: PyTorch C++ 核心层                                  │
│  torch/csrc/distributed/c10d/SymmetricMemory.cpp            │
│  enable_symm_mem_for_group(group_name: str)                 │
│  → 设置后端 (set_backend)                                   │
│  → 从 avail_map_ 中查找并激活对应分配器                       │
└─────────────────────────────────────────────────────────────┘
                              │
                              │ 3. 触发分配器注册
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  Layer 4: NPU 分配器注册 (静态初始化)                          │
│  NPUSHMEMSymmetricMemory.cpp                                │
│  RegisterNPUSHMEMSymmetricMemoryAllocator::                 │
│  RegisterNPUSHMEMSymmetricMemoryAllocator()                 │
│  {                                                          │
│      register_allocator(                                    │
│          c10::DeviceType::PrivateUse1,                      │
│          c10::make_intrusive<NPUSHMEMSymmetricMemoryAllocator>()  │
│      );                                                     │
│  }                                                          │
│                                                             │
│  static RegisterNPUSHMEMSymmetricMemoryAllocator            │
│      register_allocator_;  // 静态对象，模块加载时构造         │
└─────────────────────────────────────────────────────────────┘
                              │
                              │ 4. 注册完成，等待 alloc 调用
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  结果：PrivateUse1 设备类型的 SymmetricMemoryAllocator 已注册   │
│  后续 symm_mem.empty() 会调用到 NPUSHMEMSymmetricMemoryAllocator::alloc() │
└─────────────────────────────────────────────────────────────┘
```

### 关键代码片段

#### 1. Python 层调用 (用户代码)
```python
import torch.distributed._symmetric_memory as symm_mem

group_name = dist.group.WORLD.group_name
symm_mem.enable_symm_mem_for_group(group_name)
```

#### 2. PyTorch 原生绑定 (pytorch-main/torch/csrc/distributed/c10d/SymmetricMemory.cpp)
```cpp
// pybind11 绑定 (Python 模块定义)
TORCH_LIBRARY(c10d, m) {
    m.def("enable_symm_mem_for_group", &enable_symm_mem_for_group);
}

// C++ 实现
void enable_symm_mem_for_group(const std::string& group_name) {
    // 这个函数本身不直接调用 NPU 代码
    // 它的作用是"准备"SymmetricMemory 框架
    // 真正的 NPU 初始化发生在首次 alloc() 调用时
}
```

#### 3. NPU 分配器静态注册 (NPUSHMEMSymmetricMemory.cpp)
```cpp
// 静态注册结构体
struct RegisterNPUSHMEMSymmetricMemoryAllocator {
    RegisterNPUSHMEMSymmetricMemoryAllocator()
    {
        // 调用 PyTorch 核心层的注册函数
        register_allocator(
            c10::DeviceType::PrivateUse1,  // NPU 设备类型
            c10::make_intrusive<NPUSHMEMSymmetricMemoryAllocator>()
        );
    }
};

// 静态对象 - 模块加载时自动执行构造函数
static RegisterNPUSHMEMSymmetricMemoryAllocator register_allocator_;
```

### RegisterNPUSHMEMSymmetricMemoryAllocator 的来源

**问题**: `RegisterNPUSHMEMSymmetricMemoryAllocator` 是怎么来的？

**答案**: 这是 torch_npu 项目**自己定义**的静态注册类，不是原生 PyTorch 提供的。

#### 注册机制说明

```
┌────────────────────────────────────────────────────────────────┐
│                     注册机制总览                                │
├────────────────────────────────────────────────────────────────┤
│                                                                │
│  原生 PyTorch (pytorch-main/)                                  │
│  ┌──────────────────────────────────────────────────────────┐ │
│  │ SymmetricMemory.hpp                                       │ │
│  │ - 声明 register_allocator() 函数                          │ │
│  │ - 声明 SymmetricMemoryAllocator 基类                      │ │
│  └──────────────────────────────────────────────────────────┘ │
│                           │                                    │
│  ┌──────────────────────────────────────────────────────────┐ │
│  │ SymmetricMemory.cpp                                       │ │
│  │ - 实现 register_allocator()                               │ │
│  │ - 实现 AllocatorMap::get().register_allocator()           │ │
│  │ - 维护 map_<DeviceType, SymmetricMemoryAllocator>        │ │
│  └──────────────────────────────────────────────────────────┘ │
│                                                                │
├────────────────────────────────────────────────────────────────┤
│                                                                │
│  torch_npu (本项目)                                            │
│  ┌──────────────────────────────────────────────────────────┐ │
│  │ NPUSHMEMSymmetricMemory.cpp                               │ │
│  │ - 定义 RegisterNPUSHMEMSymmetricMemoryAllocator 类        │ │
│  │ - 在构造函数中调用 register_allocator()                   │ │
│  │ - 创建静态对象 register_allocator_                        │ │
│  │                                                           │ │
│  │   struct RegisterNPUSHMEMSymmetricMemoryAllocator {      │ │
│  │       RegisterNPUSHMEMSymmetricMemoryAllocator() {       │ │
│  │           register_allocator(                            │ │
│  │               c10::DeviceType::PrivateUse1,              │ │
│  │               c10::make_intrusive<                       │ │
│  │                   NPUSHMEMSymmetricMemoryAllocator>());  │ │
│  │       }                                                  │ │
│  │   };                                                     │ │
│  │   static RegisterNPUSHMEMSymmetricMemoryAllocator        │ │
│  │       register_allocator_;                               │ │
│  └──────────────────────────────────────────────────────────┘ │
│                                                                │
└────────────────────────────────────────────────────────────────┘
```

#### 静态注册时机

```
┌────────────────────────────────────────────────────────────┐
│                    模块加载时序                             │
├────────────────────────────────────────────────────────────┤
│ 1. torch_npu._C 模块加载 (动态库 .so 加载)                   │
│    └─▶ 执行所有静态对象的构造函数                           │
│        └─▶ register_allocator_ 构造函数执行                │
│            └─▶ 调用 register_allocator()                   │
│                └─▶ AllocatorMap::get().register_allocator()│
│                    └─▶ map_[PrivateUse1] = 分配器          │
├────────────────────────────────────────────────────────────┤
│ 2. 用户调用 enable_symm_mem_for_group()                     │
│    └─▶ PyTorch 框架准备对称内存环境                          │
│    └─▶ 此时 NPU 分配器已就绪                                 │
├────────────────────────────────────────────────────────────┤
│ 3. 用户调用 symm_mem.empty()                               │
│    └─▶ PyTorch 查找 PrivateUse1 分配器                       │
│    └─▶ 调用 NPUSHMEMSymmetricMemoryAllocator::alloc()       │
│        └─▶ 首次调用触发 initialize_npushmem_with_store()    │
│            └─▶ CANN SHMEM 初始化                             │
└────────────────────────────────────────────────────────────┘
```

#### 原生 PyTorch 中的 register_allocator 定义

**文件**: `pytorch-main/torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp`
```cpp
namespace c10d::symmetric_memory {

C10_EXPORT void register_allocator(
    c10::DeviceType device_type,
    c10::intrusive_ptr<SymmetricMemoryAllocator> allocator);

} // namespace c10d::symmetric_memory
```

**实现**: `pytorch-main/torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.cpp`
```cpp
namespace {

class AllocatorMap {
 public:
  static AllocatorMap& get() {
    static AllocatorMap instance;
    return instance;
  }

  void register_allocator(
      c10::DeviceType device_type,
      c10::intrusive_ptr<SymmetricMemoryAllocator> allocator) {
    std::lock_guard<std::mutex> lock(mutex_);
    map_[device_type] = std::move(allocator);
  }

  // ...

 private:
  std::unordered_map<
      c10::DeviceType,
      c10::intrusive_ptr<SymmetricMemoryAllocator>>
      map_;
};

} // namespace

namespace c10d::symmetric_memory {

void register_allocator(
    c10::DeviceType device_type,
    c10::intrusive_ptr<SymmetricMemoryAllocator> allocator) {
  return AllocatorMap::get().register_allocator(
      device_type, std::move(allocator));
}

} // namespace c10d::symmetric_memory
```

### 为什么 enable_symm_mem_for_group 不直接调用 NPU 代码？

**设计原因**:
1. **设备无关性**: `enable_symm_mem_for_group` 是 PyTorch 原生接口，需要支持 CUDA、PrivateUse1 等多种后端
2. **延迟初始化**: 真正的 SHMEM 初始化需要等到首次 `alloc()` 时，因为需要知道实际的 store、rank、world_size
3. **职责分离**: 
   - PyTorch 框架：管理 SymmetricMemory 生命周期和分配器注册
   - NPU 后端：提供 PrivateUse1 设备的具体实现

### 实际触发 C++ 调用的时机

| Python 调用 | 触发 C++ 层 | 说明 |
|------------|------------|------|
| `enable_symm_mem_for_group()` | 无直接调用 | 仅准备框架环境 |
| `symm_mem.empty()` | `NPUSHMEMSymmetricMemoryAllocator::alloc()` | 首次调用触发 SHMEM 初始化 |
| `symm_mem.rendezvous()` | `NPUSHMEMSymmetricMemoryAllocator::rendezvous()` | 创建 SymmetricMemory 对象 |

### 注册时机说明

```
┌────────────────────────────────────────────────────────────┐
│                    模块加载时序                             │
├────────────────────────────────────────────────────────────┤
│ 1. torch_npu._C 模块加载                                    │
│    └─▶ 执行 Init.cpp 中的 c10d_npu_init()                   │
│        └─▶ 注册 Python 绑定 (_is_shmem_available 等)          │
├────────────────────────────────────────────────────────────┤
│ 2. torch_npu/csrc/distributed/symm_mem/ 编译单元加载        │
│    └─▶ 静态对象 register_allocator_ 构造函数执行             │
│        └─▶ 调用 register_allocator()                        │
│            └─▶ PrivateUse1 分配器注册完成                   │
├────────────────────────────────────────────────────────────┤
│ 3. 用户调用 enable_symm_mem_for_group()                     │
│    └─▶ PyTorch 框架准备对称内存环境                          │
│    └─▶ 此时 NPU 分配器已就绪                                 │
├────────────────────────────────────────────────────────────┤
│ 4. 用户调用 symm_mem.empty()                               │
│    └─▶ PyTorch 查找 PrivateUse1 分配器                       │
│    └─▶ 调用 NPUSHMEMSymmetricMemoryAllocator::alloc()       │
│        └─▶ 首次调用触发 initialize_npushmem_with_store()    │
│            └─▶ CANN SHMEM 初始化                             │
└────────────────────────────────────────────────────────────┘
```

### 为什么 enable_symm_mem_for_group 不直接调用 NPU 代码？

**设计原因**:
1. **设备无关性**: `enable_symm_mem_for_group` 是 PyTorch 原生接口，需要支持 CUDA、PrivateUse1 等多种后端
2. **延迟初始化**: 真正的 SHMEM 初始化需要等到首次 `alloc()` 时，因为需要知道实际的 store、rank、world_size
3. **职责分离**: 
   - PyTorch 框架：管理 SymmetricMemory 生命周期和分配器注册
   - NPU 后端：提供 PrivateUse1 设备的具体实现

### 实际触发 C++ 调用的时机

| Python 调用 | 触发 C++ 层 | 说明 |
|------------|------------|------|
| `enable_symm_mem_for_group()` | 无直接调用 | 仅准备框架环境 |
| `symm_mem.empty()` | `NPUSHMEMSymmetricMemoryAllocator::alloc()` | 首次调用触发 SHMEM 初始化 |
| `symm_mem.rendezvous()` | `NPUSHMEMSymmetricMemoryAllocator::rendezvous()` | 创建 SymmetricMemory 对象 |

---

## 附录：代码文件清单

### A. 新增文件

| 文件路径 | 说明 |
|---------|------|
| `torch_npu/distributed/shmem/__init__.py` | 模块入口，导出公共 API |
| `torch_npu/distributed/shmem/shmem_api.py` | Python 层 SHMEM API 封装 |
| `test/distributed/shmem/__init__.py` | 测试模块入口 |
| `test/distributed/shmem/test_shmem.py` | 测试用例 |

### B. 修改文件

| 文件路径 | 修改内容 |
|---------|---------|
| `torch_npu/distributed/__init__.py` | 添加 shmem 模块导出 |
| `torch_npu/csrc/distributed/Init.cpp` | 添加 Python 绑定 (`_is_shmem_available` / `_finalize_shmem`) |

### C. 已有 C++ 实现

| 文件路径 | 职责 |
|---------|------|
| `torch_npu/csrc/distributed/symm_mem/NPUSHMEMSymmetricMemory.cpp` | SymmetricMemory 分配器实现 (alloc/free/rendezvous) |
| `torch_npu/csrc/distributed/symm_mem/NPUSHMEMExtension.cpp` | SHMEM 初始化流程 (UniqueID 交换/init) |
| `torch_npu/csrc/distributed/symm_mem/NPUSHMEMInterface.cpp` | CANN libshmem.so 动态加载封装 |
| `torch_npu/csrc/distributed/symm_mem/NPUSymmetricMemoryUtils.hpp` | Store 交换工具类 (all_gather/barrier) |
| `third_party/shmem/include/shmem_host_def.h` | CANN shmem 类型定义和接口声明 |

### D. 运行时依赖

| 依赖 | 说明 |
|-----|------|
| `libshmem.so` | CANN 底层：malloc/free/ptr/init/finalize |

---

## 版本信息

| 项目 | 值 |
|-----|---|
| 文档版本 | 1.0 |
| 创建日期 | 2026-03-17 |
| 适用框架 | PyTorch NPU |
| CANN 依赖 | libshmem.so |
