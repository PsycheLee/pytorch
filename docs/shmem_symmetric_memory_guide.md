# SHMEM 与 torch.distributed._symmetric_memory 完全指南

> **文档版本**: 1.0  
> **创建日期**: 2026-03-19  
> **适用框架**: PyTorch NPU (torch_npu)  
> **参考项目**: PTA (pytorch), pytorch-main

---

## 目录

1. [概述](#1-概述)
2. [核心概念](#2-核心概念)
3. [架构设计](#3-架构设计)
4. [NPU SHMEM 调用流程](#4-npu-shmem 调用流程)
5. [API 参考](#5-api 参考)
6. [使用示例](#6-使用示例)
7. [常见问题解答](#7-常见问题解答)
8. [相关文件](#8-相关文件)

---

## 1. 概述

### 1.1 什么是 Symmetric Memory（对称内存）？

**Symmetric Memory（对称内存）** 是 PyTorch 分布式通信框架中的一个核心抽象概念，位于 `torch.distributed._symmetric_memory` 模块中。

对称内存指的是一块在多个设备（如多个 NPU/GPU）之间**对称分配、对称访问**的内存区域。所有参与通信的设备（Rank）都：
1. 分配**相同大小**的内存
2. 可以**直接访问**其他设备的对应内存区域
3. 通过**对称地址**进行远程内存读写

这种模式是高性能分布式计算（如 AllReduce、AllGather、NVSHMEM 等）的基础。

### 1.2 什么是 SHMEM？

**SHMEM** 是 PyTorch NPU 后端对 Symmetric Memory 框架的具体实现，基于华为 CANN 的 `libshmem.so` 库。它提供了：

- **全局共享内存对称访问** - 所有 NPU Rank 可以对称访问同一块内存区域
- **Host 侧接口** - 用于共享内存管理（初始化、分配、释放）
- **Device 侧接口** - NPU 发起的低延迟、细粒度访存操作

### 1.3 客户价值

| 价值点 | 说明 |
|-------|------|
| **全局共享内存对称访问** | 提升易用性和编程效率 |
| **Host 侧接口** | 提供共享内存管理功能 |
| **Device 侧接口** | NPU 发起的低延时、细粒度访存操作，支撑高性能通算融合算子 |
| **多接口支持** | 支持 UBMEM、URMA 等多种接口及访存语义，应对不同通信范围需求 |

---

## 2. 核心概念

### 2.1 术语表

| 术语 | 定义 |
|------|------|
| **Symmetric Memory** | PyTorch 原生的对称内存抽象框架，设备无关 |
| **SHMEM** | NPU 后端对 Symmetric Memory 的具体实现 |
| **Rank** | 分布式训练中的一个进程 |
| **World Size** | 参与通信的总进程数 |
| **Rendezvous** | 建立跨设备对称访问关联的集体操作 |
| **UniqueID** | SHMEM 初始化时用于标识通信域的唯一 ID（16 字节） |
| **Signal Pad** | 用于同步的内存区域，支持 put_signal/wait_signal 原语 |
| **PE (Processing Element)** | CANN 中的处理单元标识，用于远程访问 |
| **Store** | PyTorch 分布式 Store，用于 Rank 间的元数据交换 |

### 2.2 核心类

#### SymmetricMemory（对称内存句柄）

```cpp
class SymmetricMemory : public torch::CustomClassHolder {
  // 获取所有 Rank 的 buffer 指针
  virtual std::vector<void*> get_buffer_ptrs() = 0;
  virtual void** get_buffer_ptrs_dev() = 0;
  
  // 获取信号 pad 指针（用于同步）
  virtual std::vector<void*> get_signal_pad_ptrs() = 0;
  
  // 获取 buffer 大小
  virtual size_t get_buffer_size() = 0;
  
  // 同步原语
  virtual void barrier(int channel, size_t timeout_ms) = 0;
  virtual void put_signal(int dst_rank, int channel, size_t timeout_ms) = 0;
  virtual void wait_signal(int src_rank, int channel, size_t timeout_ms) = 0;
  
  // Rank 信息
  virtual int get_rank() = 0;
  virtual int get_world_size() = 0;
  virtual c10::Device get_device() = 0;
};
```

#### SymmetricMemoryAllocator（分配器）

```cpp
class SymmetricMemoryAllocator : public c10::intrusive_ptr_target {
  // 分配对称内存
  virtual void* alloc(size_t size, int device_idx, 
                      const std::optional<std::string>& group_name) = 0;
  
  // 释放内存
  virtual void free(void* ptr) = 0;
  
  // Rendezvous：建立跨设备的对称访问关联
  virtual c10::intrusive_ptr<SymmetricMemory> rendezvous(
      void* ptr, const std::optional<std::string>& group_name) = 0;
  
  // 获取分配器支持的设备类型
  virtual c10::DeviceType supported_device_type() = 0;
  
  // 分配器名称（如 "NVSHMEM", "NCCL", "NPUSHMEM"）
  virtual std::string name() = 0;
};
```

### 2.3 支持的后端

| 后端名称 | 设备类型 | 实现文件 |
|---------|---------|---------|
| **NVSHMEM** | CUDA | NVSHMEMSymmetricMemory.cpp |
| **NCCL** | CUDA | NCCLSymmetricMemory.cu |
| **CUDA** | CUDA | CUDASymmetricMemory.cu |
| **NPUSHMEM** | PrivateUse1 (NPU) | NPUSHMEMSymmetricMemory.cpp |

---

## 3. 架构设计

### 3.1 五层架构模型

```
┌─────────────────────────────────────────────────────────────┐
│  Layer 1: Python API 层 (用户代码)                           │
│  torch_npu.distributed.shmem                                │
│  - is_shmem_available()                                     │
│  - initialize_shmem()                                       │
│  - ShmemAllocator                                           │
│  - shmem_ptr()                                              │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 2: Python 绑定层                                      │
│  torch_npu._C._distributed_c10d                             │
│  - _is_shmem_available                                      │
│  - _initialize_shmem                                        │
│  - _finalize_shmem                                          │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 3: PyTorch 核心层                                     │
│  torch.distributed._symmetric_memory                        │
│  - enable_symm_mem_for_group()                              │
│  - empty() / rendezvous()                                   │
│  - AllocatorMap (注册表)                                    │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 4: NPU C++ 实现层                                     │
│  torch_npu/csrc/distributed/symm_mem/                       │
│  - NPUSHMEMSymmetricMemory.cpp (分配器实现)                 │
│  - NPUSHMEMExtension.cpp (初始化流程)                       │
│  - NPUSHMEMInterface.cpp (CANN 动态加载)                      │
│  - NPUSymmetricMemoryUtils.hpp (Store 交换工具)               │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 5: CANN 底层 (libshmem.so)                            │
│  - aclshmem_malloc/free                                     │
│  - aclshmem_ptr                                             │
│  - aclshmemx_init_attr                                      │
│  - aclshmemx_get_uniqueid                                   │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 各层职责

#### Layer 1: Python API 层
- **位置**: `torch_npu/distributed/shmem/shmem_api.py`
- **职责**: 用户直接调用的接口，提供高级抽象和易用性
- **关键函数**: `is_shmem_available()`, `initialize_shmem()`, `ShmemAllocator`

#### Layer 2: Python 绑定层
- **位置**: `torch_npu/csrc/distributed/Init.cpp`
- **职责**: C++ 到 Python 的桥梁，使用 pybind11 进行绑定

#### Layer 3: PyTorch 核心层
- **位置**: `pytorch-main/torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.cpp`
- **职责**: 设备无关的 SymmetricMemory 框架，分配器注册和管理机制

#### Layer 4: NPU C++ 实现层
- **位置**: `torch_npu/csrc/distributed/symm_mem/`
- **职责**: NPU 专用的分配器实现，UniqueID 交换和初始化，动态加载 CANN 库

#### Layer 5: CANN 底层
- **位置**: `third_party/shmem/include/shmem_host_def.h`
- **职责**: 华为 CANN libshmem.so，实际的内存分配和通信

---

## 4. NPU SHMEM 调用流程

### 4.1 静态注册机制

**问题**: `RegisterNPUSHMEMSymmetricMemoryAllocator` 是怎么来的？

**答案**: 这是 torch_npu 项目**自己定义**的静态注册类，在模块加载时自动执行。

```cpp
// 文件：NPUSHMEMSymmetricMemory.cpp

// 静态注册结构体 - 模块加载时自动执行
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

// 静态对象 - 模块加载时自动构造
static RegisterNPUSHMEMSymmetricMemoryAllocator register_allocator_;
```

**注册时机**:
```
torch_npu._C 模块加载 (.so 加载)
    └─▶ 执行所有静态对象的构造函数
        └─▶ register_allocator_ 构造函数执行
            └─▶ 调用 register_allocator()
                └─▶ AllocatorMap::get().register_allocator()
                    └─▶ map_[PrivateUse1] = 分配器
```

### 4.2 初始化流程

```
┌─────────────┐
│ 开始初始化   │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│ 配置 TLS     │
│ (aclshmemx_set_conf_store_tls) │
└──────┬──────┘
       │
       ▼
┌─────────────┐     是    ┌─────────────┐
│ rank == 0 ? │──────────▶│ 获取 UniqueID│
└──────┬──────┘           │ (aclshmemx_get_uniqueid) │
       │                  └──────┬──────┘
       │ 否                     │
       └──────────┬─────────────┘
                  │
                  ▼
         ┌────────────────┐
         │ Store 广播      │
         │ all_gather     │
         │ (交换 UniqueID) │
         └───────┬────────┘
                 │
                 ▼
         ┌────────────────┐
         │ 设置初始化属性  │
         │ (aclshmemx_set_attr_uniqueid_args) │
         └───────┬────────┘
                 │
                 ▼
         ┌────────────────┐
         │ 执行初始化      │
         │ (aclshmemx_init_attr) │
         └───────┬────────┘
                 │
                 ▼
         ┌────────────────┐
         │ 初始化完成 ✓    │
         └────────────────┘
```

**关键代码**:
```cpp
// 文件：NPUSHMEMExtension.cpp

void initialize_npushmem_with_store(
    c10::intrusive_ptr<Store> store,
    int rank,
    int world_size)
{
    // 1. 配置 TLS
    Aclshmemx_set_conf_store_tls();
    
    AclshmemxUniqueID unique_id;
    
    // 2. Rank 0 获取 UniqueID
    if (rank == 0) {
        Aclshmemx_get_uniqueid(&unique_id);
    }
    
    // 3. Store 广播 UniqueID
    NPUStoreExchange::all_gather(store, rank, world_size, unique_id);
    
    // 4. 设置初始化属性
    AclshmemxAttr attr;
    Aclshmemx_set_attr_uniqueid_args(rank, world_size, unique_id, &attr);
    
    // 5. 执行初始化
    Aclshmemx_init_attr(INIT_WITH_DEFAULT, &attr);
}
```

### 4.3 内存分配流程

```
用户调用 symm_mem.empty()
    │
    ▼
获取分配器 get_allocator(PrivateUse1)
    │
    ▼
是否已初始化？──否──▶ 触发初始化
    │                    (UniqueID 交换)
    │是
    ▼
调用 CANN 分配 Aclshmem_malloc(size)
    │
    ▼
ptr != nullptr ? ──否──▶ 抛出异常
    │是
    ▼
创建 NPUSHMEMAllocation (RAII)
    │
    ▼
存入映射表 allocations_[ptr]
    │
    ▼
返回 void* ptr
    │
    ▼
创建 Tensor at::from_blob()
    │
    ▼
返回 Tensor
```

**RAII 内存管理**:
```cpp
// NPUSHMEMAllocation 析构函数 - 自动释放
NPUSHMEMAllocation::~NPUSHMEMAllocation()
{
    if (is_finalizing()) {
        return;  // 避免在关闭时调用
    }
    auto device = c10::Device(at::DeviceType::PrivateUse1, device_idx);
    at::DeviceGuard device_guard(device);
    Aclshmem_free(ptr);  // 自动释放内存
}
```

### 4.4 Rendezvous（汇合）流程

```
用户调用 symm_mem.rendezvous(tensor)
    │
    ▼
检查缓存 symm_mems_.find(ptr + group_name)
    │
    ├─已存在 ──▶ 返回缓存对象
    │
    └─不存在
        │
        ▼
    查找 Allocation allocations_.find(ptr)
        │
        ▼
    验证 ptr 有效性
        │
        ▼
    创建 NPUSHMEMSymmetricMemory
        │
        ▼
    交换 Rank 映射 (rank → global_rank)
        │
        ▼
    for r in 0..world_size:
        Aclshmem_ptr(ptr, rank_to_global_rank[r])
        buffers_.push_back(remote_ptr)
        │
        ▼
    缓存结果 symm_mems_[ptr, group_name] = symm_mem
        │
        ▼
    返回 SymmetricMemory
```

**Rendezvous 核心概念**:
- **目的**: 建立本地内存与所有 Rank 的对称访问关联
- **结果**: 获取所有 Rank 的远端指针列表 (buffers_)
- **缓存**: 相同的 ptr + group_name 会返回缓存的 SymmetricMemory 对象
- **集体操作**: 所有 Rank 必须同时调用 rendezvous

### 4.5 完整时序图

```
┌─────────────────────────────────────────────────────────────────┐
│                     完整调用时序图                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  阶段 1: 初始化                                                   │
│  User   -> PyAPI -> Core -> NPU: enable_symm_mem_for_group()   │
│  Core   -> Core: 查找 PrivateUse1 分配器 (已注册)                  │
│                                                                 │
│  阶段 2: 内存分配                                                 │
│  User   -> PyAPI -> Core -> NPU: symm_mem.empty()              │
│  NPU    -> NPU: initialize_npushmem_with_store() (首次调用)     │
│  NPU    -> CANN: aclshmem_malloc(size)                         │
│  CANN   -> NPU: void* ptr                                      │
│  NPU    -> Core: void* ptr                                     │
│  Core   -> Core: at::from_blob(ptr)                            │
│  Core   -> PyAPI -> User: torch.Tensor                         │
│                                                                 │
│  阶段 3: Rendezvous                                              │
│  User   -> PyAPI -> Core -> NPU: symm_mem.rendezvous()         │
│  NPU    -> NPU: 交换 rank→global_rank 映射                        │
│  NPU    -> CANN: aclshmem_ptr(ptr, pe) (循环所有 Rank)          │
│  CANN   -> NPU: void* remote_ptr                               │
│  NPU    -> Core: SymmetricMemory                               │
│  Core   -> PyAPI -> User: SymmetricMemory handle               │
│                                                                 │
│  阶段 4: 对称访问                                                 │
│  User   -> PyAPI -> Core -> NPU: get_buffer_ptrs()             │
│  NPU    -> Core: std::vector<void*>                            │
│  Core   -> PyAPI -> User: [ptr_rank0, ptr_rank1, ...]          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 5. API 参考

### 5.1 基础查询 API

#### is_shmem_available()

检查 SHMEM 是否可用。

```python
def is_shmem_available() -> bool:
    """
    检查 SHMEM 功能是否可用。
    
    Returns:
        bool: True 如果 shmem 可用，否则 False。
    """
```

**示例**:
```python
from torch_npu.distributed.shmem import is_shmem_available

if is_shmem_available():
    print("SHMEM is available!")
else:
    print("SHMEM is not available")
```

### 5.2 初始化/清理 API

#### initialize_shmem()

初始化 SHMEM。

```python
def initialize_shmem(
    rank: int,
    world_size: int,
    store: Optional[dist.Store] = None,
    symmetric_mem_size: Optional[int] = None,
) -> bool:
    """
    初始化 SHMEM。
    
    Args:
        rank: 当前进程的 rank。
        world_size: 总进程数。
        store: 可选的分布式 store。
        symmetric_mem_size: 可选的对称内存大小。
    
    Returns:
        bool: True 如果初始化成功。
    """
```

#### finalize_shmem()

清理 SHMEM 资源。

```python
def finalize_shmem() -> bool:
    """清理 SHMEM 资源。"""
```

### 5.3 内存分配 API

#### shmem_empty()

在共享内存中分配未初始化的 tensor。

```python
def shmem_empty(
    size: Union[int, Tuple[int, ...], List[int]],
    *,
    dtype: torch.dtype = torch.float32,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """
    在共享内存中分配空 tensor。
    
    Args:
        size: tensor 形状。
        dtype: 数据类型，默认 torch.float32。
        device: 设备，默认当前 NPU。
    
    Returns:
        torch.Tensor: 共享内存中的未初始化 tensor。
    """
```

### 5.4 ShmemAllocator 类

```python
class ShmemAllocator:
    """SHMEM 内存分配器。"""
    
    def __init__(
        self,
        device: Optional[Union[str, torch.device, int]] = None,
        group_name: Optional[str] = None,
    ):
        """初始化分配器。"""
    
    def allocate(
        self,
        size: Union[int, Tuple[int, ...], List[int]],
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """分配共享内存 tensor。"""
    
    def rendezvous(self, tensor: torch.Tensor) -> None:
        """同步 tensor 到所有 Rank。"""
    
    def allocate_and_rendezvous(
        self,
        size: Union[int, Tuple[int, ...], List[int]],
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """一步完成分配和同步。"""
    
    def free_all(self) -> None:
        """释放所有分配。"""
```

### 5.5 对称访问 API

#### get_symmetric_memory()

获取对称内存句柄。

```python
def get_symmetric_memory(tensor: torch.Tensor) -> Optional[object]:
    """获取 tensor 的对称内存句柄。"""
```

#### shmem_ptr()

获取远端 Rank 的指针。

```python
def shmem_ptr(tensor: torch.Tensor, peer_rank: int) -> Optional[int]:
    """
    获取远端 Rank 的对称内存指针。
    
    Args:
        tensor: 对称内存中的 tensor。
        peer_rank: 目标 Rank。
    
    Returns:
        远端指针地址，或 None。
    """
```

#### get_buffer_ptrs()

获取所有 Rank 的 buffer 指针。

```python
def get_buffer_ptrs(
    tensor: torch.Tensor, 
    group_name: Optional[str] = None
) -> List:
    """获取所有 Rank 的 buffer 指针列表。"""
```

#### get_rank_info()

获取 Rank 信息。

```python
def get_rank_info(
    tensor: torch.Tensor, 
    group_name: Optional[str] = None
) -> Tuple[int, int]:
    """返回 (rank, world_size)。"""
```

---

## 6. 使用示例

### 6.1 基本用法

```python
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch_npu.distributed.shmem import (
    is_shmem_available,
    ShmemAllocator,
    shmem_ptr,
)

# 1. 检查 SHMEM 是否可用
if not is_shmem_available():
    print("SHMEM not available")
    exit()

# 2. 初始化分布式环境
dist.init_process_group(backend="hccl")
rank = dist.get_rank()
world_size = dist.get_world_size()

# 3. 启用对称内存
group_name = dist.group.WORLD.group_name
symm_mem.enable_symm_mem_for_group(group_name)

# 4. 分配对称内存 tensor
device = torch.device(f"npu:{rank}")
tensor = symm_mem.empty(1024, dtype=torch.float32, device=device)

# 5. Rendezvous - 建立跨 Rank 的对称访问
symm_mem.rendezvous(tensor, group=group_name)

# 6. 获取对称内存句柄
symm_mem_handle = symm_mem.get_symm_mem_workspace(
    tensor.numel() * tensor.element_size(), 
    tensor.device
)

# 7. 获取远端 Rank 的指针
peer_rank = (rank + 1) % world_size
remote_ptr = shmem_ptr(tensor, peer_rank)
print(f"Rank {rank}: remote_ptr to rank {peer_rank} = {remote_ptr}")
```

### 6.2 使用 ShmemAllocator

```python
from torch_npu.distributed.shmem import ShmemAllocator

# 创建分配器
allocator = ShmemAllocator(device="npu:0", group_name="my_group")

# 启用 SHMEM
allocator.enable()

# 分配并同步（一步完成）
tensor = allocator.allocate_and_rendezvous(
    (1024, 1024), 
    dtype=torch.float16
)

# 或者分步操作
tensor = allocator.allocate((1024, 1024), dtype=torch.float16)
allocator.rendezvous(tensor)

# 释放所有分配
allocator.free_all()
```

### 6.3 分布式训练场景

```python
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

def run_distributed():
    # 初始化
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"npu:{rank}")
    
    # 启用对称内存
    group_name = dist.group.WORLD.group_name
    symm_mem.enable_symm_mem_for_group(group_name)
    
    # 分配共享通信 buffer
    buffer_size = 1024 * 1024  # 1MB
    comm_buffer = symm_mem.empty(buffer_size, dtype=torch.uint8, device=device)
    symm_mem.rendezvous(comm_buffer, group=group_name)
    
    # 获取所有 Rank 的 buffer 指针
    ptrs = symm_mem.rendezvous(comm_buffer).get_buffer_ptrs()
    
    # 现在可以进行单边通信
    # 例如：Rank 0 可以直接写入 Rank 1 的内存
    if rank == 0:
        # 使用自定义 kernel 进行远程写入
        pass
    
    # 清理
    dist.destroy_process_group()
```

---

## 7. 常见问题解答

### Q0: 我用 NPU 设备，怎么知道调用的是 NPU 后端而不是其他设备？

**A**: 框架通过你传入的 `device` 参数自动路由到对应的后端。以下是验证方法：

#### 方法 1: 检查 Tensor 的设备类型

```python
import torch
import torch.distributed._symmetric_memory as symm_mem

# 明确指定 NPU 设备
device = torch.device("npu:0")  # 或 torch.device("npu", 0)
print(f"Device type: {device.type}")      # 输出：privateuse1
print(f"Device index: {device.index}")    # 输出：0

# 分配对称内存
tensor = symm_mem.empty(1024, dtype=torch.float32, device=device)
print(f"Tensor device: {tensor.device}")  # 输出：privateuse1:0
```

**说明**: NPU 在 PyTorch 中注册为 `PrivateUse1` 设备类型，所以看到 `privateuse1` 就表示使用的是 NPU 后端。

#### 方法 2: 查询当前后端设置

```python
from torch.distributed._symmetric_memory import get_backend

device = torch.device("npu:0")
backend = get_backend(device)
print(f"Backend for NPU: {backend}")  # 输出：NPUSHMEM (如果已启用)
```

#### 方法 3: 检查分配器是否已注册

```python
import torch
from torch.distributed._symmetric_memory import has_allocator

# 检查 PrivateUse1 (NPU) 分配器是否已注册
is_registered = has_allocator(torch.DeviceType.PrivateUse1)
print(f"NPU allocator registered: {is_registered}")  # True 表示 NPU 后端可用
```

#### 方法 4: 启用日志查看调用链路

```python
import logging
import torch_npu

# 启用 NPU 对称内存日志
logger = torch_npu.npu.logging().getLogger("torch_npu.symmetric_memory")
logger.setLevel(logging.DEBUG)

# 后续操作会输出详细日志，包括：
# - NPUSHMEMSymmetricMemoryAllocator alloc start
# - initialize_npushmem_with_store
# - Aclshmem_malloc
# 等 NPU 特有的调用信息
```

#### 方法 5: 查看 C++ 异常信息

如果后端不是 NPU，调用 NPU 特有功能时会抛出设备类型不匹配的异常：

```python
try:
    # 如果 device 是 CUDA，这里会报错
    tensor = symm_mem.empty(1024, dtype=torch.float32, device=torch.device("npu:0"))
    symm_mem.rendezvous(tensor)
except RuntimeError as e:
    print(f"Error: {e}")
    # 如果看到 "PrivateUse1" 相关错误，说明框架识别到设备类型
```

#### 设备类型对照表

| 设备 | device.type | device 创建方式 | 后端名称 |
|------|-------------|----------------|---------|
| **NPU** | `privateuse1` | `torch.device("npu:0")` | NPUSHMEM |
| **CUDA** | `cuda` | `torch.device("cuda:0")` | NVSHMEM/NCCL/CUDA |
| **CPU** | `cpu` | `torch.device("cpu")` | 不支持对称内存 |

#### 完整验证示例

```python
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch.distributed._symmetric_memory import has_allocator, get_backend

def verify_npu_backend():
    """验证当前使用的是 NPU 后端"""
    
    # 1. 检查分配器注册状态
    print("=" * 50)
    print("验证 NPU 后端")
    print("=" * 50)
    
    npu_registered = has_allocator(torch.DeviceType.PrivateUse1)
    print(f"1. NPU 分配器已注册：{npu_registered}")
    
    if not npu_registered:
        print("   ⚠️  NPU 后端未注册，请确保 torch_npu 已正确加载")
        return False
    
    # 2. 创建设备并检查类型
    device = torch.device("npu:0")
    print(f"2. 设备类型：{device.type} (期望：privateuse1)")
    print(f"   设备索引：{device.index}")
    
    if device.type != "privateuse1":
        print(f"   ⚠️  设备类型不匹配！")
        return False
    
    # 3. 分配 tensor 并验证
    tensor = torch.empty(1, device=device)
    print(f"3. Tensor 设备：{tensor.device}")
    
    # 4. 检查后端设置
    backend = get_backend(device)
    print(f"4. 当前后端：{backend}")
    
    print("=" * 50)
    print("✓ 验证完成：当前使用 NPU 后端 (NPUSHMEM)")
    print("=" * 50)
    return True

# 使用
verify_npu_backend()
```

### Q1: 为什么 enable_symm_mem_for_group 不直接调用 NPU 代码？

**A**: 设计原因有三：
1. **设备无关性**: `enable_symm_mem_for_group` 是 PyTorch 原生接口，需要支持 CUDA、PrivateUse1 等多种后端
2. **延迟初始化**: 真正的 SHMEM 初始化需要等到首次 `alloc()` 时，因为需要知道实际的 store、rank、world_size
3. **职责分离**: 
   - PyTorch 框架：管理 SymmetricMemory 生命周期和分配器注册
   - NPU 后端：提供 PrivateUse1 设备的具体实现

### Q2: 静态注册是什么时候执行的？

**A**: 在 `torch_npu._C` 模块加载时（.so 加载时），所有静态对象的构造函数会自动执行：
```
torch_npu._C 模块加载
    └─▶ 执行静态对象构造函数
        └─▶ register_allocator_ 构造
            └─▶ 调用 register_allocator()
                └─▶ PrivateUse1 分配器注册完成
```

### Q3: Rendezvous 是集体操作吗？

**A**: 是的，Rendezvous 是集体操作，所有 Rank 必须同时调用。否则会导致死锁。

### Q4: 如何调试 SHMEM 问题？

**A**: 
1. 检查 `is_shmem_available()` 返回
2. 确保所有 Rank 都调用了 `enable_symm_mem_for_group()`
3. 确保 Rendezvous 是集体调用
4. 检查 CANN libshmem.so 是否正确加载

### Q5: SHMEM 支持哪些同步原语？

**A**: 当前实现支持：
- `barrier()` - 屏障同步（TODO）
- `put_signal()` - 发送信号（TODO）
- `wait_signal()` - 等待信号（TODO）

目前标记为 TODO 的功能将在后续版本中实现。

---

## 8. 相关文件

### 8.1 项目文件

| 文件路径 | 说明 |
|---------|------|
| `docs/shmem_development_guide.md` | SHMEM 开发指南 |
| `docs/shmem_npu_call_flow.html` | NPU SHMEM 调用流程可视化 |
| `torch_npu/distributed/shmem/shmem_api.py` | Python API 实现 |
| `torch_npu/distributed/shmem/__init__.py` | 模块入口 |
| `torch_npu/csrc/distributed/symm_mem/NPUSHMEMSymmetricMemory.cpp` | C++ 分配器实现 |
| `torch_npu/csrc/distributed/symm_mem/NPUSHMEMExtension.cpp` | 初始化流程 |
| `torch_npu/csrc/distributed/symm_mem/NPUSHMEMInterface.cpp` | CANN 动态加载 |
| `torch_npu/csrc/distributed/Init.cpp` | Python 绑定 |

### 8.2 PyTorch 原生文件 (pytorch-main)

| 文件路径 | 说明 |
|---------|------|
| `torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp` | 核心头文件 |
| `torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.cpp` | 核心实现 |
| `torch/csrc/distributed/c10d/symm_mem/NVSHMEMSymmetricMemory.cpp` | NVSHMEM 实现 |
| `torch/csrc/distributed/c10d/symm_mem/NCCLSymmetricMemory.cu` | NCCL 实现 |

### 8.3 CANN 依赖

| 依赖 | 说明 |
|-----|------|
| `libshmem.so` | CANN 底层 SHMEM 库 |
| `third_party/shmem/include/shmem_host_def.h` | CANN SHMEM 类型定义 |

---

## 附录：调用链总结

### enable_symm_mem_for_group 调用链

```
Python: symm_mem.enable_symm_mem_for_group(group_name)
    │
    ▼
PyTorch Core: enable_symm_mem_for_group(group_name)
    │
    ▼
PyTorch Core: set_backend("NPUSHMEM")
    │
    ▼
PyTorch Core: 设置后端，准备环境
    │
    ▼
(此时 NPU 分配器已静态注册，等待 alloc 调用)
```

### symm_mem.empty 调用链

```
Python: symm_mem.empty(size, dtype, device)
    │
    ▼
PyTorch Core: empty_strided_p2p()
    │
    ▼
PyTorch Core: get_allocator(PrivateUse1)
    │
    ▼
NPU C++: NPUSHMEMSymmetricMemoryAllocator::alloc()
    │
    ├─▶ (首次调用) initialize_npushmem_with_store()
    │       │
    │       ├─▶ aclshmemx_get_uniqueid (Rank 0)
    │       ├─▶ Store 广播
    │       ├─▶ aclshmemx_set_attr_uniqueid_args
    │       └─▶ aclshmemx_init_attr
    │
    └─▶ Aclshmem_malloc(size)
        │
        ▼
PyTorch Core: at::from_blob(ptr)
    │
    ▼
Python: 返回 Tensor
```

### symm_mem.rendezvous 调用链

```
Python: symm_mem.rendezvous(tensor, group)
    │
    ▼
PyTorch Core: rendezvous(tensor, group_name)
    │
    ▼
NPU C++: NPUSHMEMSymmetricMemoryAllocator::rendezvous()
    │
    ├─▶ 检查缓存 (已存在则返回)
    │
    └─▶ 创建 NPUSHMEMSymmetricMemory
        │
        ├─▶ storeExchange.all_gather (交换 rank 映射)
        │
        └─▶ for r in 0..world_size:
                Aclshmem_ptr(ptr, rank_to_global_rank[r])
                buffers_.push_back(remote_ptr)
        │
        ▼
PyTorch Core: 返回 SymmetricMemory
    │
    ▼
Python: 返回 SymmetricMemory handle
```

---

*文档结束*
