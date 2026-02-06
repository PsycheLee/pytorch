# torch_npu 内存复用机制分析

## 概述

torch_npu 是华为昇腾NPU设备的PyTorch后端，其内存分配器采用了高度优化的缓存分配策略，实现了高效的内存复用机制。本文档分析torch_npu内存复用机制的核心原理、实现细节和关键特性。

## 核心架构

### 内存分配器层次结构

```
NpuCachingAllocator (主分配器)
├── NPUAllocator (抽象接口)
├── DeviceCachingAllocator (设备级分配器)
│   ├── BlockPool (内存块池)
│   │   ├── small_blocks (小内存池)
│   │   └── large_blocks (大内存池)
│   ├── PrivatePool (私有池，用于NPU Graph)
│   └── ExpandableSegment (可扩展段)
└── Block (内存块，基本分配单元)
```

### 关键数据结构

#### Block (内存块)
- **device**: NPU设备ID
- **stream**: 关联的流
- **size**: 块大小
- **ptr**: 内存指针
- **allocated**: 是否已分配
- **stream_uses**: 使用该块的流集合
- **event_count**: 未完成事件计数器
- **gc_count**: 垃圾回收计数器

#### BlockPool (内存池)
- **blocks**: 按大小排序的空闲块集合
- **is_small**: 是否为小内存池
- **free_physical_handles_**: 空闲物理内存句柄

#### DeviceStats (设备统计)
- **allocation**: 分配请求统计
- **segment**: 段分配统计
- **active**: 活跃内存块统计
- **inactive_split**: 非活跃分割块统计
- **allocated_bytes**: 已分配字节数
- **reserved_bytes**: 保留字节数

## 内存复用策略

### 1. 池化管理 (Pool-based Management)

#### 小内存池 vs 大内存池
- **小内存池**: 处理 ≤1MB 的分配请求，块大小为2MB
- **大内存池**: 处理 >1MB 的分配请求，块大小为20MB
- **分离策略**: 避免小分配和大分配之间的碎片化

```cpp
constexpr size_t kSmallSize = 1048576;                // 1 MiB
constexpr size_t kSmallBuffer = 2097152;              // 2 MiB blocks
constexpr size_t kLargeBuffer = 20971520;             // 20 MiB blocks
```

#### 内存池选择逻辑
```cpp
BlockPool &get_pool(size_t size, aclrtStream stream) {
    if (size <= kSmallSize) {
        return small_blocks;
    } else {
        return large_blocks;
    }
}
```

### 2. 最佳匹配分配 (Best-fit Allocation)

#### 空闲块查找
- 使用`std::set<Block*, Comparison>`按大小排序维护空闲块
- `lower_bound`查找第一个不小于请求大小的块
- 支持流隔离：不同流的块不能相互复用

```cpp
bool get_free_block(AllocParams &p) {
    auto it = pool.blocks.lower_bound(&p.search_key);
    if (it == pool.blocks.end() || (*it)->stream != p.stream()) {
        return false;
    }
    // 检查块大小限制
    if (should_reject_block(*it, p.size())) {
        return false;
    }
    p.block = *it;
    pool.blocks.erase(it);
    return true;
}
```

#### 块大小限制策略
- 小请求（< max_split_size）：不允许使用超大块
- 大请求（≥ max_split_size）：允许一定程度的块大小溢出
- 超大块（≥200MB）：不允许分割

### 3. 块分割与合并 (Block Splitting & Merging)

#### 块分割机制
当找到的块大于请求大小时，会进行分割：
```cpp
Block *alloc_found_block(AllocParams params, size_t orig_size,
                        std::shared_ptr<c10::GatheredContext> context,
                        bool split_remainder, uint8_t allocator_type) {
    if (split_remainder) {
        Block *remaining = params.block;
        Block *block = new Block(device, stream, size, pool, block->ptr);

        // 更新链表关系
        block->next = remaining;
        remaining->prev = block;
        remaining->ptr = (char*)remaining->ptr + size;
        remaining->size -= size;

        // 将剩余块重新插入池中
        pool->blocks.insert(remaining);
    }
}
```

#### 内存合并
- 在释放块时，自动合并相邻的空闲块
- 通过双向链表维护块的相邻关系
- 合并条件：相邻块都为空闲且大小合适

### 4. 可扩展段机制 (Expandable Segments)

#### 原理概述
可扩展段允许内存段按需扩展，减少内存碎片：
- 预先分配大的虚拟地址空间
- 按需映射物理内存（2MB或20MB页）
- 支持段内部分释放和重新映射

#### 关键特性
```cpp
struct ExpandableSegment {
    int device_;
    size_t segment_size_;  // 2MB (小池) 或 20MB (大池)
    void* ptr_;           // 虚拟地址起始位置
    std::vector<std::optional<Handle>> handles_; // 物理页句柄

    SegmentRange map(SegmentRange range, BlockPool *pool);
    SegmentRange unmap(SegmentRange range, BlockPool *pool);
};
```

#### 优势
- **减少碎片**: 多个分配可以共享同一个段
- **内存效率**: 未使用的虚拟地址空间不占用物理内存
- **动态扩展**: 内存需求增加时可以扩展段大小

### 5. 流隔离与事件同步 (Stream Isolation & Event Synchronization)

#### 流隔离
- 每个Block绑定到特定的stream
- 不同stream的块不能相互复用
- 通过`stream_uses`跟踪跨流使用

#### 事件同步机制
```cpp
struct Block {
    stream_set stream_uses;    // 使用该块的流集合
    int event_count;           // 未完成事件计数器
};

void recordStream(Block *block, c10_npu::NPUStream stream) {
    block->stream_uses.insert(stream);
}
```

#### 延迟释放策略
- 当块被多个流使用时，不会立即释放
- 通过事件计数器跟踪异步操作完成情况
- 所有相关事件完成后才释放内存

### 6. 垃圾回收机制 (Garbage Collection)

#### 基于年龄的垃圾回收
```cpp
void garbage_collect_cached_blocks(...) {
    // 计算可释放块的总年龄
    double total_age = 0.0;
    int freeable_block_count = 0;

    // 计算平均年龄阈值
    double avg_age = total_age / freeable_block_count;
    double age_threshold = avg_age * 0.5;

    // 释放超过阈值的块
    for (auto &b : large_blocks.blocks) {
        if (b->gc_count > age_threshold && !b->is_split()) {
            release_block(b);
        }
    }
}
```

#### 触发条件
- 当总分配内存超过`garbage_collection_threshold * allowed_memory_maximum`
- 定期检查空闲块的使用频率
- 内存分配失败时的降级策略

### 7. 内存分配回退策略 (Allocation Fallback Strategies)

#### 多级回退机制
1. **尝试复用现有块**: `get_free_block()`
2. **触发内存释放回调**: `trigger_free_memory_callbacks()`
3. **垃圾回收**: `garbage_collect_cached_blocks()`
4. **释放缓存块**: `release_available_cached_blocks()`
5. **同步释放**: `release_cached_blocks()`

#### 失败处理
- OOM时提供详细的内存使用统计
- 支持内存分配重试机制
- 提供内存碎片化警告

## 配置选项

### PYTORCH_NPU_ALLOC_CONF 环境变量

#### 主要配置项
- **max_split_size**: 最大分割大小 (默认: unlimited)
- **garbage_collection_threshold**: 垃圾回收阈值 (默认: 0, 禁用)
- **expandable_segments**: 启用可扩展段 (默认: false)
- **page_size**: 内存页大小 (支持1G页)

#### 配置示例
```bash
export PYTORCH_NPU_ALLOC_CONF=max_split_size:512MB,garbage_collection_threshold:0.8,expandable_segments:True
```

## 性能优化特性

### 1. 内存对齐
- **32字节对齐**: 所有分配使用`AclrtMallocAlign32`
- **地址对齐**: 支持自定义基地址对齐大小
- **页大小优化**: 支持1G大页以减少TLB miss

### 2. 统计与监控
- **实时统计**: 提供详细的内存使用统计
- **历史跟踪**: 支持分配历史的记录和分析
- **OOM诊断**: 提供内存不足时的详细诊断信息

### 3. NPU Graph集成
- **私有池**: 为NPU Graph提供独立的内存池
- **检查点**: 支持内存状态的保存和恢复
- **生命周期管理**: 自动管理Graph相关内存的生命周期

## 总结

torch_npu的内存复用机制通过以下核心策略实现了高效的内存管理：

1. **池化分离**: 小大内存池分离管理，减少碎片化
2. **最佳匹配**: 智能的块查找和复用算法
3. **动态分割**: 块的按需分割和自动合并
4. **可扩展段**: 虚拟内存预分配，物理内存按需映射
5. **流隔离**: 确保多流环境下的内存安全
6. **垃圾回收**: 基于年龄的智能内存回收
7. **回退策略**: 多级内存分配失败处理机制

这些机制共同确保了torch_npu在昇腾NPU上的高效内存利用，减少了内存碎片，提高了内存复用率，并提供了良好的性能和可靠性保证。

---

## 多流内存复用机制 - 通信算子跨流执行

### 概述

在分布式训练场景中，通信算子（如AllReduce、AllGather、ReduceScatter等）通常在专用的HCCL流上执行，而计算tensor通常在计算流上创建和使用。这种跨流执行带来了内存管理的挑战：**在计算流上分配的tensor，被通信流使用后何时能安全释放？**

torch_npu通过环境变量`MULTI_STREAM_MEMORY_REUSE`提供了四种多流内存复用模式来解决这一问题。

### 多流内存复用模式

```cpp
// torch_npu/csrc/core/npu/register/OptionsManager.h
enum ReuseMode {
    CLOSE = 0,                         // 关闭优化
    ERASE_RECORD_STREAM = 1,           // 默认模式，延迟释放+主动清理
    AVOID_RECORD_STREAM = 2,           // 避免recordStream，使用tensor暂存
    ERASE_RECORD_STREAM_WITH_OPTIMIZE = 3,  // 优化的延迟释放模式
};
```

通过环境变量设置：
```bash
export MULTI_STREAM_MEMORY_REUSE=1  # 默认值
```

### 模式0: CLOSE - 关闭优化

最基础的模式，不进行任何跨流内存复用优化。tensor一旦被recordStream标记，该stream信息会永久保留在内存块中，直到设备同步才能释放。

**特点**：
- 最安全但内存效率最低
- 可能导致大量内存被不必要地保留

### 模式1: ERASE_RECORD_STREAM - 延迟释放+主动清理（默认模式）

这是torch_npu的默认多流内存复用策略，核心思想是：**在通信操作完成后主动清除stream使用记录**。

#### 核心流程

```
                        ┌──────────────────────────────────────────────────────────────┐
                        │                      计算流 (Compute Stream)                  │
                        │  1. 创建Tensor A (在计算流上分配内存)                           │
                        │  2. 对Tensor进行计算操作                                       │
                        └──────────────────────────────────────────────────────────────┘
                                                    │
                                                    ▼
    ┌────────────────────────────────────────────────────────────────────────────────────┐
    │                            ProcessGroupHCCL::collective()                           │
    │  ┌─────────────────────────────────────────────────────────────────────────────┐   │
    │  │ 3. recordStream(tensor, hcclStream)                                          │   │
    │  │    - 将HCCL流记录到Block的stream_uses集合中                                    │   │
    │  │    - 保存<WeakStorageImpl, hcclStream>到work->recorded_inputs_               │   │
    │  └─────────────────────────────────────────────────────────────────────────────┘   │
    │                                      │                                              │
    │                                      ▼                                              │
    │  ┌─────────────────────────────────────────────────────────────────────────────┐   │
    │  │ 4. HCCL集合通信操作 (在hcclStream上执行)                                       │   │
    │  │    - AllReduce/AllGather/ReduceScatter等                                      │   │
    │  └─────────────────────────────────────────────────────────────────────────────┘   │
    │                                      │                                              │
    │                                      ▼                                              │
    │  ┌─────────────────────────────────────────────────────────────────────────────┐   │
    │  │ 5. hcclEndEvents记录 (标记通信完成)                                            │   │
    │  │    - work->hcclEndEvents_[i].record(hcclStream)                               │   │
    │  └─────────────────────────────────────────────────────────────────────────────┘   │
    └────────────────────────────────────────────────────────────────────────────────────┘
                                                    │
                                                    ▼
    ┌────────────────────────────────────────────────────────────────────────────────────┐
    │                          WorkHCCL::synchronizeInternal()                            │
    │  ┌─────────────────────────────────────────────────────────────────────────────┐   │
    │  │ 6. hcclEndEvents_[i].block(currentStream)                                    │   │
    │  │    - 让计算流等待HCCL流完成                                                    │   │
    │  └─────────────────────────────────────────────────────────────────────────────┘   │
    │                                      │                                              │
    │                                      ▼                                              │
    │  ┌─────────────────────────────────────────────────────────────────────────────┐   │
    │  │ 7. eraseStream(storage->data_ptr(), recorded_stream)                         │   │
    │  │    - 从Block的stream_uses中移除该流                                            │   │
    │  │    - 如果event_count==0，立即释放Block                                         │   │
    │  └─────────────────────────────────────────────────────────────────────────────┘   │
    └────────────────────────────────────────────────────────────────────────────────────┘
                                                    │
                                                    ▼
                        ┌──────────────────────────────────────────────────────────────┐
                        │              内存块可被后续操作复用                              │
                        └──────────────────────────────────────────────────────────────┘
```

#### 关键代码实现

**1. recordStream - 记录跨流使用**

```cpp
// ProcessGroupHCCL.cpp: collective()
c10_npu::NPUCachingAllocator::recordStream(inputs[i].storage().data_ptr(), hcclStream);
if (multi_stream_memory_reuse_mode == c10_npu::option::ERASE_RECORD_STREAM) {
    work->recorded_inputs_.push_back(
        std::make_pair(inputs[i].storage().getWeakStorageImpl(), hcclStream));
}

// NPUCachingAllocator.cpp: recordStream()
void recordStream(Block *block, c10_npu::NPUStream stream) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    block->stream_uses.insert(stream);  // 记录该stream使用了此内存块
}
```

**2. eraseStream - 清除流使用记录**

```cpp
// ProcessGroupHCCL.cpp: synchronizeInternal()
for (auto i = 0; i < recorded_inputs_.size(); ++i) {
    auto storage = recorded_inputs_[i].first.lock();
    if (storage) {
        c10_npu::NPUCachingAllocator::eraseStream(storage->data_ptr(), 
                                                   recorded_inputs_[i].second);
    }
}

// NPUCachingAllocator.cpp: eraseStream()
void eraseStream(Block *block, c10_npu::NPUStream stream) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    block->stream_uses.erase(stream);  // 移除stream使用记录
    
    // 清理该流相关的events，释放内存块
    for (auto it = npu_events[stream].begin(); it != npu_events[stream].end();) {
        if (block != it->second) { it++; continue; }
        it = npu_events[stream].erase(it);
        block->event_count--;
        if (block->event_count == 0) {
            free_block(block, context);  // 所有事件完成，释放内存
            break;
        }
    }
}
```

**3. lazyDestroy - 延迟销毁临时tensor**

```cpp
// ProcessGroupHCCL.cpp
void ProcessGroupHCCL::WorkHCCL::lazyDestroy(std::vector<at::Tensor> tensors) {
    if (c10_npu::option::OptionsManager::GetMultiStreamMemoryReuse() 
        != c10_npu::option::ERASE_RECORD_STREAM) {
        return;
    }
    for (const auto i : c10::irange(tensors.size())) {
        lazy_destroy_tensors_.push_back(tensors[i]);  // 保持tensor引用
    }
}

// synchronizeInternal()中清理
if (c10_npu::option::OptionsManager::GetMultiStreamMemoryReuse() 
    == c10_npu::option::ERASE_RECORD_STREAM) {
    lazy_destroy_tensors_.clear();  // 同步后释放
}
```

### 模式2: AVOID_RECORD_STREAM - 避免recordStream

此模式完全避免使用recordStream机制，而是通过**保持tensor引用**来防止内存被过早释放。

#### 核心机制

```cpp
// TensorShelf - tensor暂存架
class TensorShelf {
    std::vector<at::Tensor> tVector_;
    std::mutex mutex_;
public:
    void stash(const at::Tensor& tensor) {
        std::lock_guard<std::mutex> lock(mutex_);
        tVector_.push_back(tensor);  // 增加tensor引用计数
    }
    
    void unstash() {
        this->clear();  // 释放所有tensor引用
    }
};
```

#### 工作流程

```cpp
// collective()中暂存tensor
if (multi_stream_memory_reuse_mode == c10_npu::option::AVOID_RECORD_STREAM) {
    work->stashed_for_allocator_safety_->stash(inputs[i]);  // 暂存输入
    work->stashed_for_allocator_safety_->stash(outputs[i]); // 暂存输出
}

// synchronizeInternal()中释放
if (c10_npu::option::OptionsManager::GetMultiStreamMemoryReuse() 
    == c10_npu::option::AVOID_RECORD_STREAM) {
    stashed_for_allocator_safety_->unstash();  // 释放暂存的tensor
}
```

**优点**：
- 不污染Block的stream_uses，内存块释放更快
- 逻辑简单，不依赖复杂的事件同步机制

**缺点**：
- 需要额外的tensor引用计数管理
- 对于batch_isend_irecv等无法确定同步时机的操作，会fallback到recordStream

### 模式3: ERASE_RECORD_STREAM_WITH_OPTIMIZE - 优化的延迟释放

在模式1的基础上增加了优化：**即使tensor已被释放，仍可通过Block指针清理stream记录**。

#### 关键改进

```cpp
// ProcessGroupHCCL.cpp: collective()
if (multi_stream_memory_reuse_mode == c10_npu::option::ERASE_RECORD_STREAM_WITH_OPTIMIZE) {
    // 直接保存Block指针，即使Storage被释放也能清理
    auto block_ptr = c10_npu::NPUCachingAllocator::getBlockPtr(inputs[i].storage().data_ptr());
    work->recorded_block_ptr_for_inputs_.push_back(block_ptr);
    // 将work指针记录到Block中，用于安全检查
    c10_npu::NPUCachingAllocator::recordHcclWorkForBlock(block_ptr, static_cast<void*>(work.get()));
}

// synchronizeInternal()
if (multi_stream_memory_reuse_mode == c10_npu::option::ERASE_RECORD_STREAM_WITH_OPTIMIZE) {
    auto storage = recorded_inputs_[i].first.lock();
    if (storage) {
        c10_npu::NPUCachingAllocator::eraseStream(storage->data_ptr(), recorded_inputs_[i].second);
    } else {
        // Storage已释放，直接通过Block指针清理
        c10_npu::NPUCachingAllocator::eraseStreamWithBlockPtr(
            recorded_block_ptr_for_inputs_[i], 
            recorded_inputs_[i].second, 
            static_cast<void*>(this));
    }
}
```

#### Block中的HCCL Work指针

```cpp
// NPUCachingAllocator.cpp: Block结构
struct Block {
    void* hccl_work_ptr{ nullptr };  // 关联的HCCL work指针
    // ...
};

// 通过Block指针清理stream
void eraseStreamWithBlockPtr(void* block_ptr, c10_npu::NPUStream stream, void* work_ptr) {
    Block* block = static_cast<Block*>(block_ptr);
    
    // 安全检查：确保Block仍属于当前work
    if (block->stream != c10_npu::getCurrentNPUStream(block->device).stream(false) 
        || block->hccl_work_ptr != work_ptr) {
        return;  // Block已被重新分配，不能清理
    }
    
    device_allocator[block->device]->eraseStream(block, stream);
}
```

### Block的生命周期与事件同步

#### Block释放流程

```
             Block::free() 被调用
                    │
                    ▼
        ┌──────────────────────────┐
        │  stream_uses 是否为空?    │
        └──────────────────────────┘
              │            │
          是  │            │ 否
              ▼            ▼
     ┌────────────┐  ┌─────────────────┐
     │ free_block │  │ insert_events() │
     │ 立即释放   │  │ 为每个stream    │
     └────────────┘  │ 创建Event       │
                     └─────────────────┘
                            │
                            ▼
                  ┌─────────────────────┐
                  │  block->event_count │
                  │  增加               │
                  └─────────────────────┘
                            │
                            ▼
                  ┌─────────────────────┐
                  │ process_events()    │
                  │ 定期检查Event完成   │
                  └─────────────────────┘
                            │
                            ▼
                  ┌─────────────────────┐
                  │ event_count == 0?   │
                  └─────────────────────┘
                       │         │
                   是  │         │ 否
                       ▼         ▼
              ┌────────────┐  ┌────────┐
              │ free_block │  │ 等待   │
              └────────────┘  └────────┘
```

#### insert_events - 插入同步事件

```cpp
void insert_events(Block *block) {
    stream_set streams(std::move(block->stream_uses));  // 取出所有使用的流
    
    for (auto &stream : streams) {
        EventPool::Event event = create_event_internal(stream.device_index());
        event->record(stream);  // 在使用此Block的stream上记录事件
        
        block->event_count++;
        npu_events[stream].emplace_back(std::move(event), block);
    }
}
```

#### process_events - 处理完成的事件

```cpp
void process_events(const std::shared_ptr<c10::GatheredContext> &context) {
    for (auto it = npu_events.begin(); it != npu_events.end();) {
        while (!it->second.empty()) {
            auto &e = it->second.front();
            EventPool::Event event = std::move(e.first);
            Block *block = e.second;
            
            if (!event->query()) {  // 事件未完成
                e.first = std::move(event);
                break;
            }
            
            // 事件完成
            block->event_count--;
            if (block->event_count == 0) {
                free_block(block, context);  // 所有事件完成，释放Block
            }
            it->second.pop_front();
        }
        
        if (it->second.empty()) {
            it = npu_events.erase(it);
        } else {
            it++;
        }
    }
}
```

### 通信算子跨流执行的完整示例

以AllReduce为例，展示完整的内存管理流程：

```cpp
// 用户代码
tensor = torch.randn(1024, device='npu')
dist.all_reduce(tensor)

// 内部执行流程
// 1. tensor在默认计算流上分配内存
//    Block { stream: compute_stream, stream_uses: {}, allocated: true }

// 2. ProcessGroupHCCL::allreduce() 
//    - 获取HCCL专用流
//    - recordStream(tensor, hccl_stream)
//    Block { stream: compute_stream, stream_uses: {hccl_stream}, allocated: true }

// 3. 执行HCCL AllReduce (在hccl_stream上)

// 4. 记录完成事件
//    hcclEndEvents_[0].record(hccl_stream)

// 5. 用户调用work.wait() 或 隐式同步
//    WorkHCCL::synchronizeInternal()
//    - hcclEndEvents_[0].block(current_stream)  // 同步
//    - eraseStream(tensor, hccl_stream)
//    Block { stream: compute_stream, stream_uses: {}, allocated: true }

// 6. tensor超出作用域，Python GC触发
//    Block::free()
//    - stream_uses为空，直接free_block()
//    Block { stream: compute_stream, allocated: false } -> 回到内存池

// 7. 后续操作可复用该Block
```

### WorkHCCL的数据结构

```cpp
class WorkHCCL {
protected:
    std::vector<at::Device> devices_;                    // 设备列表
    std::vector<std::shared_ptr<HCCLComm>> hcclComms_;  // HCCL通信器
    std::shared_ptr<std::vector<c10_npu::NPUEvent>> hcclEndEvents_;  // 完成事件
    
    // AVOID_RECORD_STREAM模式使用
    std::shared_ptr<TensorShelf> stashed_for_allocator_safety_;  // tensor暂存
    
private:
    // ERASE_RECORD_STREAM模式使用
    std::vector<std::pair<c10::weak_intrusive_ptr<c10::StorageImpl>, 
                          c10_npu::NPUStream>> recorded_inputs_;  // 输入记录
    std::vector<std::pair<c10::weak_intrusive_ptr<c10::StorageImpl>, 
                          c10_npu::NPUStream>> recorded_outputs_; // 输出记录
    
    // ERASE_RECORD_STREAM_WITH_OPTIMIZE模式使用
    std::vector<void*> recorded_block_ptr_for_inputs_;  // Block指针
    
    // ERASE_RECORD_STREAM模式的延迟销毁
    std::vector<at::Tensor> lazy_destroy_tensors_;  // 延迟销毁的tensor
};
```

### 模式选择建议

| 模式 | 内存效率 | 性能开销 | 适用场景 |
|------|---------|---------|---------|
| CLOSE (0) | 低 | 无 | 调试、问题排查 |
| ERASE_RECORD_STREAM (1) | 高 | 中等 | **默认推荐**，大多数场景 |
| AVOID_RECORD_STREAM (2) | 中等 | 低 | tensor生命周期明确的场景 |
| ERASE_RECORD_STREAM_WITH_OPTIMIZE (3) | 最高 | 较高 | 大规模分布式训练 |

### 注意事项

1. **batch_isend_irecv的特殊处理**
   - 此操作无法确定何时可以安全释放内存
   - 即使设置AVOID_RECORD_STREAM，也会fallback到recordStream
   
   ```cpp
   if (opType == c10d::OpType::UNKNOWN) {
       TORCH_NPU_WARN_ONCE("MULTI_STREAM_MEMORY_REUSE=2 has no effect for point-to-point collectives.");
       c10_npu::NPUCachingAllocator::recordStream(inputs[i].storage().data_ptr(), hcclStream);
   }
   ```

2. **P2P通信的特殊处理**
   - Send/Recv操作始终使用recordStream机制
   - 因为无法确定对端何时完成数据使用

3. **WeakStorageImpl的使用**
   - 使用弱引用避免循环引用
   - 允许tensor在work同步前被释放
   - 模式3提供了额外的Block指针fallback

4. **线程安全**
   - NPUCachingAllocator使用recursive_mutex保护
   - TensorShelf使用独立的mutex
   - Work对象可能被多线程访问（用户线程 + watchdog线程）

### 总结

torch_npu的多流内存复用机制通过以下策略确保通信算子跨流执行时的内存安全和效率：

1. **recordStream/eraseStream**: 精确追踪跨流内存使用，及时清理
2. **事件同步**: 通过NPUEvent确保操作完成后才释放内存
3. **多模式支持**: 提供灵活的配置选项适应不同场景
4. **延迟释放**: 平衡内存效率和安全性
5. **弱引用机制**: 避免循环引用，允许提前释放
6. **Block指针fallback**: 确保极端情况下的内存清理

这套机制是torch_npu分布式训练高效运行的关键基础设施之一。

---

## 普通计算算子的多流内存复用

除了通信算子外，普通计算算子也可能在非默认流上执行。与通信算子不同，普通计算算子的跨流内存复用需要用户显式管理。

### 典型使用场景

```python
import torch
import torch_npu

# 场景1: 数据预取
class DataPrefetcher:
    def __init__(self, loader):
        self.loader = iter(loader)
        self.stream = torch.npu.Stream()  # 创建预取专用流
        self.preload()
    
    def preload(self):
        try:
            self.next_data = next(self.loader)
        except StopIteration:
            self.next_data = None
            return
        
        with torch.npu.stream(self.stream):
            # 在预取流上执行数据搬运
            self.next_data = self.next_data.npu(non_blocking=True)
    
    def next(self):
        # 等待预取完成
        torch.npu.current_stream().wait_stream(self.stream)
        data = self.next_data
        self.preload()
        return data

# 场景2: 并行计算
s1 = torch.npu.Stream()
s2 = torch.npu.Stream()

# 在默认流上分配tensor
a = torch.randn(1000, device='npu')
b = torch.randn(1000, device='npu')

# 在不同流上并行执行计算
with torch.npu.stream(s1):
    c = a * 2  # 在s1上执行
with torch.npu.stream(s2):
    d = b * 3  # 在s2上执行

# 同步等待结果
torch.npu.current_stream().wait_stream(s1)
torch.npu.current_stream().wait_stream(s2)
result = c + d
```

### 核心API

#### 1. record_stream - 手动标记跨流使用

```python
# Python API
tensor.record_stream(stream)

# 等价于调用
c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream)
```

**作用**：将指定stream记录到tensor对应内存块的`stream_uses`集合中，防止内存被过早释放。

**使用场景**：当tensor在创建它的流之外被其他流使用时。

```cpp
// torch_npu/csrc/aten/ops/StreamAndEventKernelNpu.cpp
void NPUNativeFunctions::record_stream(at::Tensor& self, c10::Stream stream)
{
    struct c10::StreamData3 data = stream.pack3();
    c10_npu::NPUCachingAllocator::recordStream(
        self.storage().data_ptr(),
        c10_npu::NPUStream::unpack3(
            data.stream_id, data.device_index, data.device_type));
}
```

#### 2. wait_stream / wait_event - 流间同步

```python
# 方式1: 等待另一个流
target_stream.wait_stream(source_stream)

# 方式2: 等待事件
event = source_stream.record_event()
target_stream.wait_event(event)
```

**实现原理**：

```python
# streams.py
def wait_stream(self, stream):
    self.wait_event(stream.record_event())

def wait_event(self, event):
    event.wait(self)  # 内部调用 NPUEvent::block()
```

```cpp
// NPUEvent.cpp
void NPUEvent::block(const NPUStream& stream)
{
    if (is_created_) {
        NPUGuard guard(stream.device_index());
        c10_npu::queue::LaunchWaitEventTask(event_, stream, flags_);
    }
}
```

### 普通算子 vs 通信算子的区别

| 特性 | 普通计算算子 | 通信算子 (HCCL) |
|------|-------------|----------------|
| **recordStream调用** | 用户手动调用 | 框架自动调用 |
| **eraseStream清理** | 无自动清理 | 有多种自动清理模式 |
| **同步机制** | wait_stream / wait_event | hcclEndEvents + Work.wait() |
| **内存释放时机** | 依赖事件同步完成 | 可通过eraseStream主动释放 |
| **配置选项** | 无 | MULTI_STREAM_MEMORY_REUSE |

### 内存复用流程

```
┌──────────────────────────────────────────────────────────────────────────┐
│                           普通计算算子跨流执行                             │
└──────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │  1. 在默认流(Stream A)上分配tensor                                    │
    │     tensor = torch.randn(1000, device='npu')                        │
    │     Block { stream: A, stream_uses: {}, allocated: true }           │
    └─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │  2. 切换到其他流(Stream B)执行计算                                     │
    │     with torch.npu.stream(stream_b):                                │
    │         result = tensor * 2  # 在B上执行                             │
    │                                                                      │
    │     ⚠️ 此时如果不做任何处理，tensor的内存可能被A流释放后复用！          │
    └─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │  3. 正确做法: 调用record_stream标记跨流使用                            │
    │     tensor.record_stream(stream_b)                                  │
    │     Block { stream: A, stream_uses: {B}, allocated: true }          │
    └─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │  4. 同步等待B流完成                                                   │
    │     torch.npu.current_stream().wait_stream(stream_b)                │
    │     或                                                               │
    │     event = stream_b.record_event()                                 │
    │     torch.npu.current_stream().wait_event(event)                    │
    └─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │  5. tensor超出作用域，触发释放                                         │
    │     Block::free() 被调用                                             │
    │     ├─ stream_uses 非空 (包含B)                                      │
    │     └─ 调用 insert_events() 为B流创建同步事件                         │
    │        Block { ..., event_count: 1, allocated: false }              │
    └─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │  6. process_events() 定期检查事件完成状态                              │
    │     if (event->query()) {  // B流上的操作已完成                       │
    │         block->event_count--;                                       │
    │         if (block->event_count == 0) {                              │
    │             free_block(block);  // 真正释放到内存池                   │
    │         }                                                            │
    │     }                                                                │
    └─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │                     内存块可被后续操作复用                             │
    └─────────────────────────────────────────────────────────────────────┘
```

### 何时需要调用record_stream？

**需要调用的场景**：

```python
# 场景1: tensor在一个流上创建，在另一个流上使用
stream = torch.npu.Stream()
tensor = torch.randn(1000, device='npu')  # 默认流上创建

with torch.npu.stream(stream):
    tensor.record_stream(stream)  # ✅ 需要：tensor将在stream上使用
    result = tensor + 1

# 场景2: 异步数据传输
stream = torch.npu.Stream()
cpu_tensor = torch.randn(1000)
npu_tensor = torch.empty(1000, device='npu')

with torch.npu.stream(stream):
    npu_tensor.copy_(cpu_tensor, non_blocking=True)
    npu_tensor.record_stream(stream)  # ✅ 需要：确保拷贝完成前不被释放
```

**不需要调用的场景**：

```python
# 场景1: tensor创建和使用在同一个流
with torch.npu.stream(stream):
    tensor = torch.randn(1000, device='npu')  # 在stream上创建
    result = tensor + 1  # 在stream上使用
    # ✅ 不需要record_stream，因为是同一个流

# 场景2: 使用前已同步
stream = torch.npu.Stream()
tensor = torch.randn(1000, device='npu')

torch.npu.current_stream().wait_stream(stream)  # 已同步
with torch.npu.stream(stream):
    # 此时两个流已同步，内存安全
    result = tensor + 1

# 场景3: 显式同步整个设备
stream = torch.npu.Stream()
tensor = torch.randn(1000, device='npu')

with torch.npu.stream(stream):
    result = tensor + 1

torch.npu.synchronize()  # 设备级同步，所有操作完成
# 此后tensor可以安全释放
```

### 事件同步机制详解

当Block被释放但`stream_uses`非空时，会为每个使用流创建同步事件：

```cpp
// NPUCachingAllocator.cpp
void insert_events(Block *block) {
    stream_set streams(std::move(block->stream_uses));  // 取出所有使用的流
    
    for (auto &stream : streams) {
        // 为每个使用该Block的stream创建一个事件
        EventPool::Event event = create_event_internal(stream.device_index());
        event->record(stream);  // 在该stream上记录事件
        
        block->event_count++;  // 增加事件计数
        npu_events[stream].emplace_back(std::move(event), block);
    }
}

void process_events(const std::shared_ptr<c10::GatheredContext> &context) {
    for (auto it = npu_events.begin(); it != npu_events.end();) {
        while (!it->second.empty()) {
            auto &e = it->second.front();
            EventPool::Event event = std::move(e.first);
            Block *block = e.second;
            
            // 查询事件是否完成
            if (!event->query()) {
                e.first = std::move(event);
                break;  // 事件未完成，停止处理该流的事件队列
            }
            
            // 事件完成，减少计数
            block->event_count--;
            if (block->event_count == 0) {
                free_block(block, context);  // 所有事件完成，释放Block
            }
            it->second.pop_front();
        }
        
        if (it->second.empty()) {
            it = npu_events.erase(it);
        } else {
            it++;
        }
    }
}
```

### 潜在问题与最佳实践

#### 问题1: 忘记调用record_stream导致UAF（Use After Free）

```python
# ❌ 错误示例：可能导致内存被提前复用
stream = torch.npu.Stream()
tensor = torch.randn(1000, device='npu')

with torch.npu.stream(stream):
    result = tensor + 1  # 危险！tensor可能已被释放并复用

# 如果tensor在默认流被释放后，stream上的操作可能读到错误数据
```

#### 问题2: 过度使用record_stream导致内存无法复用

```python
# ❌ 错误示例：过度记录导致内存长期不释放
for i in range(1000):
    tensor = create_tensor()
    for stream in stream_list:
        tensor.record_stream(stream)  # 记录了太多流
    # 即使tensor不再使用，也要等所有流完成才能释放
```

#### 最佳实践

```python
# ✅ 正确做法1: 在需要时才记录，并及时同步
stream = torch.npu.Stream()
tensor = torch.randn(1000, device='npu')

with torch.npu.stream(stream):
    tensor.record_stream(stream)  # 标记跨流使用
    result = tensor + 1

# 在使用result之前同步，让tensor可以尽快释放
torch.npu.current_stream().wait_stream(stream)

# ✅ 正确做法2: 使用上下文管理器自动同步
with torch.npu.stream(stream):
    tensor.record_stream(stream)
    result = tensor + 1
# 退出with块时不会自动同步！需要手动同步

# ✅ 正确做法3: 对于数据预取，在使用前同步
class Prefetcher:
    def next(self):
        torch.npu.current_stream().wait_stream(self.stream)  # 先同步
        data = self.next_data  # 再使用
        self.preload()
        return data
```

### 性能考量

| 方法 | 优点 | 缺点 |
|------|------|------|
| **record_stream** | 精确控制，内存安全 | 需要事件同步，有开销 |
| **提前同步** | 简单直接 | 可能降低并行度 |
| **保持引用** | 最简单，无额外开销 | 占用内存直到引用释放 |

对于性能敏感的场景，建议：
1. 尽量在同一个流上完成相关操作
2. 批量处理多个跨流操作后统一同步
3. 对于固定的计算图，考虑使用NPU Graph自动管理

### 与通信算子的对比总结

```
                    ┌────────────────────────────────────────┐
                    │          内存跨流使用场景               │
                    └────────────────────────────────────────┘
                                       │
              ┌────────────────────────┴────────────────────────┐
              ▼                                                  ▼
    ┌─────────────────────┐                        ┌─────────────────────┐
    │   通信算子 (HCCL)    │                        │   普通计算算子       │
    └─────────────────────┘                        └─────────────────────┘
              │                                                  │
              ▼                                                  ▼
    ┌─────────────────────┐                        ┌─────────────────────┐
    │ • 框架自动管理       │                        │ • 用户手动管理       │
    │ • 支持多种复用模式   │                        │ • 依赖事件同步       │
    │ • 有Work对象追踪生命│                        │ • 无自动清理机制     │
    │   周期              │                        │                     │
    └─────────────────────┘                        └─────────────────────┘
              │                                                  │
              ▼                                                  ▼
    ┌─────────────────────┐                        ┌─────────────────────┐
    │ recordStream        │                        │ record_stream()     │
    │ + eraseStream       │                        │ + wait_stream()     │
    │ + Work.wait()       │                        │ + event同步         │
    └─────────────────────┘                        └─────────────────────┘
```
