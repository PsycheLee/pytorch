# torch_npu 自定义内存池 (NPUPluggableAllocator) 机制分析

## 1. 概述

torch_npu 提供了 `NPUPluggableAllocator` 机制，允许用户使用自定义的内存分配器替换默认的 `NPUCachingAllocator`。本文档详细分析该机制的实现原理、调用路径以及存在的问题。

## 2. 核心架构

### 2.1 分配器层次结构

```
NPUAllocator (抽象接口)
├── NpuCachingAllocator (默认实现)
│   └── DeviceCachingAllocator
│       ├── BlockPool
│       └── Block
└── NPUPluggableAllocator (自定义分配器包装)
    └── 用户提供的函数指针
        ├── alloc_fn_
        ├── free_fn_
        ├── record_stream_fn_ (可选)
        └── erase_stream_fn_ (可选)
```

### 2.2 全局分配器切换机制

```cpp
// NPUCachingAllocator.h
namespace c10_npu::NPUCachingAllocator {
    // 全局分配器指针 - 所有内存操作都通过它分发
    C10_NPU_API extern std::atomic<NPUAllocator*> allocator;
    
    inline NPUAllocator* get() {
        return allocator.load();
    }
}

// NPUCachingAllocator.cpp - 默认初始化
struct BackendStaticInitializer {
    BackendStaticInitializer() {
        allocator.store(&caching_allocator);  // 默认使用 NpuCachingAllocator
    }
};

// NPUPluggableAllocator.cpp - 切换到自定义分配器
void changeCurrentAllocator(
    const std::shared_ptr<NPUAllocator>& allocator)
{
    TORCH_CHECK(!c10_npu::NPUCachingAllocator::allocator.load()->initialized(),
        "Can't swap an already initialized allocator");
    c10_npu::NPUCachingAllocator::allocator.store(allocator.get());
    current_custom_allocator = allocator;
}
```

## 3. NPUPluggableAllocator 实现细节

### 3.1 核心数据结构

```cpp
// NPUPluggableAllocator.h
struct _AllocationMetadata {
    size_t size;
    int device_idx;
    aclrtStream stream;  // 注意：只记录分配时的stream
};

struct NPUPluggableAllocator : public NPUAllocator {
protected:
    std::function<void*(size_t, int, aclrtStream)> alloc_fn_;
    std::function<void(void*, size_t, int, aclrtStream)> free_fn_;
    std::function<void(void*, c10_npu::NPUStream)> record_stream_fn_;  // 可选
    std::function<void(void*, c10_npu::NPUStream)> erase_stream_fn_;   // 可选
    std::unordered_map<void*, _AllocationMetadata> allocation_metadata_;
};
```

### 3.2 关键方法实现

#### recordStream 实现

```cpp
// NPUPluggableAllocator.cpp
void NPUPluggableAllocator::recordStream(
    const c10::DataPtr& ptr,
    streamType stream)
{
    if (record_stream_fn_) {
        record_stream_fn_(ptr.get(), stream);
    }
    // 如果没有设置 record_stream_fn_，这里什么都不做！
}
```

#### eraseStream 实现

```cpp
void NPUPluggableAllocator::eraseStream(
    const c10::DataPtr& ptr,
    streamType stream)
{
    if (erase_stream_fn_) {
        erase_stream_fn_(ptr.get(), stream);
    }
    // 如果没有设置 erase_stream_fn_，这里什么都不做！
}
```

#### 不支持的方法

```cpp
// 以下方法只打印警告，不做实际操作
void eraseStreamWithBlockPtr(void* block_ptr, NPUStream stream, void* work_ptr) {
    TORCH_NPU_WARN("NPUPluggableAllocator does not yet support eraseStreamWithBlockPtr.");
}

void* getBlockPtr(const c10::DataPtr& ptr) {
    TORCH_NPU_WARN("NPUPluggableAllocator does not yet support getBlockPtr.");
    return nullptr;
}

void recordHcclWorkForBlock(void* block_ptr, void* work_ptr) {
    TORCH_NPU_WARN("NPUPluggableAllocator does not yet support recordHcclWorkForBlock.");
}
```

## 4. recordStream 调用路径分析

### 4.1 完整调用链

```
ProcessGroupHCCL::collective()
    │
    │  c10_npu::NPUCachingAllocator::recordStream(inputs[i].storage().data_ptr(), hcclStream);
    │
    ▼
NPUCachingAllocator.h: recordStream()
    │
    │  inline void recordStream(const c10::DataPtr& ptr, NPUStream stream) {
    │      return get()->recordStream(ptr, stream);
    │  }
    │
    ▼
NPUCachingAllocator.h: get()
    │
    │  inline NPUAllocator* get() {
    │      return allocator.load();  // 返回全局 allocator 指针
    │  }
    │
    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        分发到具体实现                                │
├─────────────────────────────┬───────────────────────────────────────┤
│   默认分配器                 │   自定义分配器                         │
│   NpuCachingAllocator       │   NPUPluggableAllocator               │
├─────────────────────────────┼───────────────────────────────────────┤
│   recordStream() {          │   recordStream() {                    │
│     Block* block = ...;     │     if (record_stream_fn_) {          │
│     block->stream_uses      │       record_stream_fn_(ptr, stream); │
│       .insert(stream);      │     }                                 │
│   }                         │   }                                   │
└─────────────────────────────┴───────────────────────────────────────┘
```

### 4.2 时序图

```
时间线 ──────────────────────────────────────────────────────────────────────►

1. 程序启动
   └─► BackendStaticInitializer 构造
       └─► allocator.store(&caching_allocator)  // 默认分配器

2. 用户调用 change_current_allocator(custom_allocator)
   └─► allocator.store(custom_allocator.get())  // 切换到自定义分配器

3. HCCL 通信时
   ProcessGroupHCCL::collective()
       │
       └─► c10_npu::NPUCachingAllocator::recordStream(ptr, hcclStream)
           │
           └─► get()->recordStream(ptr, stream)
               │
               └─► allocator.load()  // 返回 custom_allocator
                   │
                   └─► custom_allocator->recordStream(ptr, stream)
                       │
                       └─► if (record_stream_fn_) {
                               record_stream_fn_(ptr.get(), stream);
                           }
```

## 5. Python API 分析

### 5.1 当前 Python API 的局限性

```python
# torch_npu/npu/memory.py
class NPUPluggableAllocator(_NPUAllocator):
    def __init__(self, path_to_so_file: str, alloc_fn_name: str, free_fn_name: str):
        allocator = ctypes.CDLL(path_to_so_file)
        alloc_fn = ctypes.cast(getattr(allocator, alloc_fn_name), ctypes.c_void_p).value
        free_fn = ctypes.cast(getattr(allocator, free_fn_name), ctypes.c_void_p).value
        self._allocator = torch_npu._C._npu_customAllocator(alloc_fn, free_fn)
        # 问题：没有设置 record_stream_fn 和 erase_stream_fn！
```

**问题**：Python 层的 `NPUPluggableAllocator` 类只加载 `alloc_fn` 和 `free_fn`，完全没有提供设置 `record_stream_fn` 和 `erase_stream_fn` 的接口。

### 5.2 C++ 绑定层支持的接口

```cpp
// torch_npu/csrc/npu/Module.cpp
py::class_<NPUPluggableAllocator, ...>(m, "_NPUPluggableAllocator")
    .def("set_init_fn", ...)
    .def("set_reset_fn", ...)
    .def("set_memory_fraction_fn", ...)
    .def("set_base_alloc_fn", ...)
    .def("set_record_stream_fn", ...)      // ✅ C++ 层有绑定
    .def("set_erase_stream_fn", ...)       // ✅ C++ 层有绑定
    .def("set_get_device_stats_fn", ...)
    .def("set_reset_peak_status_fn", ...);
```

## 6. 使用自定义分配器的方法

### 6.1 方法一：使用当前 Python API（不支持 record_stream）

```python
from torch_npu.npu.memory import NPUPluggableAllocator, change_current_allocator

# 加载自定义分配器（只有 alloc 和 free）
allocator = NPUPluggableAllocator(
    "/path/to/my_allocator.so", 
    "my_alloc_fn",
    "my_free_fn"
)
change_current_allocator(allocator)

# 限制：record_stream 和 erase_stream 不会调用用户函数
```

### 6.2 方法二：直接使用 C++ 接口（完整支持）

```python
import ctypes
import torch_npu

# 1. 加载 so 文件
lib = ctypes.CDLL("/path/to/my_allocator.so")

# 2. 获取所有函数指针
alloc_fn = ctypes.cast(lib.my_alloc, ctypes.c_void_p).value
free_fn = ctypes.cast(lib.my_free, ctypes.c_void_p).value
record_stream_fn = ctypes.cast(lib.my_record_stream, ctypes.c_void_p).value
erase_stream_fn = ctypes.cast(lib.my_erase_stream, ctypes.c_void_p).value

# 3. 创建自定义分配器
allocator = torch_npu._C._npu_customAllocator(alloc_fn, free_fn)

# 4. 设置 record_stream 和 erase_stream 回调
allocator.set_record_stream_fn(record_stream_fn)
allocator.set_erase_stream_fn(erase_stream_fn)

# 5. 切换分配器（必须在初始化前调用）
torch_npu._C._npu_changeCurrentAllocator(allocator)
```

### 6.3 自定义分配器 so 文件示例

```cpp
// my_allocator.cpp
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <mutex>

typedef void* aclrtStream;

// 全局状态 - 跟踪内存块被哪些流使用
static std::mutex g_mutex;
static std::unordered_map<void*, std::unordered_set<aclrtStream>> g_ptr_to_streams;

extern "C" {

// 分配函数 - 必须实现
void* my_alloc(size_t size, int device, aclrtStream stream) {
    void* ptr = nullptr;
    // 实现你的分配逻辑
    // 例如：aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    return ptr;
}

// 释放函数 - 必须实现
void my_free(void* ptr, size_t size, int device, aclrtStream stream) {
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (g_ptr_to_streams.count(ptr)) {
            // 有其他流使用过此内存，需要同步后再释放
            for (auto& s : g_ptr_to_streams[ptr]) {
                // 在每个流上创建事件并同步...
            }
            g_ptr_to_streams.erase(ptr);
        }
    }
    // 实现你的释放逻辑
    // 例如：aclrtFree(ptr);
}

// record_stream 函数 - 可选但建议实现
// 注意：stream_obj 是 c10_npu::NPUStream 对象，不是 aclrtStream
void my_record_stream(void* ptr, void* stream_obj) {
    // 从 NPUStream 对象中提取 aclrtStream
    // c10_npu::NPUStream* npu_stream = reinterpret_cast<c10_npu::NPUStream*>(&stream_obj);
    // aclrtStream acl_stream = npu_stream->stream(false);
    
    std::lock_guard<std::mutex> lock(g_mutex);
    // g_ptr_to_streams[ptr].insert(acl_stream);
}

// erase_stream 函数 - 可选但建议实现
void my_erase_stream(void* ptr, void* stream_obj) {
    std::lock_guard<std::mutex> lock(g_mutex);
    // 移除流使用记录
    // if (g_ptr_to_streams.count(ptr)) {
    //     g_ptr_to_streams[ptr].erase(acl_stream);
    //     if (g_ptr_to_streams[ptr].empty()) {
    //         g_ptr_to_streams.erase(ptr);
    //     }
    // }
}

} // extern "C"
```

编译命令：
```bash
g++ -shared -fPIC -o my_allocator.so my_allocator.cpp \
    -I/path/to/acl/include \
    -I/path/to/torch_npu/include \
    -std=c++17
```

## 7. 多流内存复用模式兼容性

| 模式 | 环境变量值 | 自定义分配器支持情况 |
|------|-----------|---------------------|
| CLOSE | 0 | ⚠️ 部分工作：只调用 recordStream，内存效率低 |
| ERASE_RECORD_STREAM | 1 | ⚠️ 需要设置回调：需正确实现 record_stream_fn 和 erase_stream_fn |
| AVOID_RECORD_STREAM | 2 | ✅ 推荐：不依赖 recordStream，使用 tensor 暂存 |
| ERASE_RECORD_STREAM_WITH_OPTIMIZE | 3 | ❌ 不支持：getBlockPtr 返回 nullptr |

### 7.1 模式3不支持的原因

ProcessGroupHCCL 在模式3中使用的API：

```cpp
// collective() 中
auto block_ptr = c10_npu::NPUCachingAllocator::getBlockPtr(...);  // 返回 nullptr
c10_npu::NPUCachingAllocator::recordHcclWorkForBlock(block_ptr, ...);  // 只打印警告

// synchronizeInternal() 中
c10_npu::NPUCachingAllocator::eraseStreamWithBlockPtr(...);  // 只打印警告
```

## 8. 问题总结

### 8.1 当前实现存在的问题

1. **Python API 不完整**
   - `NPUPluggableAllocator` 类只加载 alloc/free，不支持设置 record_stream_fn

2. **回调函数未设置时静默失败**
   - 如果不设置 record_stream_fn，recordStream 调用被静默忽略
   - 多流场景下可能导致 Use After Free (UAF)

3. **元数据不完整**
   - `_AllocationMetadata` 不跟踪 stream_uses
   - free 时不知道内存被哪些流使用过

4. **模式3完全失效**
   - `getBlockPtr`、`recordHcclWorkForBlock`、`eraseStreamWithBlockPtr` 无实现

5. **缺少内置事件同步机制**
   - 用户需要自己实现事件同步逻辑

### 8.2 建议的修复方案

1. **修改 Python API**

```python
# torch_npu/npu/memory.py
class NPUPluggableAllocator(_NPUAllocator):
    def __init__(self, path_to_so_file: str, alloc_fn_name: str, free_fn_name: str,
                 record_stream_fn_name: str = None, erase_stream_fn_name: str = None):
        allocator = ctypes.CDLL(path_to_so_file)
        alloc_fn = ctypes.cast(getattr(allocator, alloc_fn_name), ctypes.c_void_p).value
        free_fn = ctypes.cast(getattr(allocator, free_fn_name), ctypes.c_void_p).value
        
        self._allocator = torch_npu._C._npu_customAllocator(alloc_fn, free_fn)
        
        if record_stream_fn_name:
            record_fn = ctypes.cast(getattr(allocator, record_stream_fn_name), ctypes.c_void_p).value
            if record_fn:
                self._allocator.set_record_stream_fn(record_fn)
        
        if erase_stream_fn_name:
            erase_fn = ctypes.cast(getattr(allocator, erase_stream_fn_name), ctypes.c_void_p).value
            if erase_fn:
                self._allocator.set_erase_stream_fn(erase_fn)
```

2. **添加警告日志**

```cpp
// NPUPluggableAllocator.cpp
void NPUPluggableAllocator::recordStream(const c10::DataPtr& ptr, streamType stream) {
    if (record_stream_fn_) {
        record_stream_fn_(ptr.get(), stream);
    } else {
        TORCH_NPU_WARN_ONCE("record_stream_fn_ is not set. "
            "Multi-stream memory safety may be compromised.");
    }
}
```

## 9. 最佳实践建议

1. **如果使用 HCCL 分布式通信**：
   - 推荐使用 `MULTI_STREAM_MEMORY_REUSE=2` (AVOID_RECORD_STREAM)
   - 或确保实现并设置 record_stream_fn 和 erase_stream_fn

2. **如果只使用单流**：
   - 可以只实现 alloc_fn 和 free_fn

3. **性能考虑**：
   - record_stream_fn 中的操作应尽量轻量
   - 使用高效的数据结构（如 flat_hash_set）跟踪 stream_uses

4. **线程安全**：
   - 回调函数中需要使用互斥锁保护共享状态
   - 注意避免死锁（不要在持锁时调用可能阻塞的 ACL API）

---

文档版本：1.0
更新日期：2026-01-08

