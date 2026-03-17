# torch_npu 完整代码结构分析

## 模块架构总览

```mermaid
flowchart TB
    subgraph Python层
        User[用户代码]
        PyTorch[PyTorch Core]
    end

    subgraph torch_npu顶层
        Init[__init__.py<br/>模块初始化]
        NPUModule[torch_npu.npu<br/>NPU基础模块]
        Contrib[contrib/<br/>扩展功能]
        Inductor[_inductor/<br/>编译优化]
    end

    subgraph C++核心层
        Framework[framework/<br/>算子框架]
        Core[core/npu/<br/>核心运行时]
        ATen[aten/<br/>ATen算子]
        Distributed[distributed/<br/>分布式通信]
    end

    subgraph 工具层
        Profiler[profiler/<br/>性能分析]
        InductorCore[inductor/<br/>图编译]
        AFD[afd/<br/>调度上下文]
    end

    subgraph 底层接口
        ACL[AscendCL<br/>Runtime]
        HCCL[HCCL<br/>集合通信]
        CANN[CANN<br/>工具链]
    end

    User --> PyTorch
    PyTorch --> Init
    Init --> NPUModule
    Init --> Contrib
    Init --> Inductor
    
    NPUModule --> Framework
    NPUModule --> Core
    NPUModule --> ATen
    NPUModule --> Distributed
    
    Framework --> Core
    ATen --> Core
    Distributed --> Core
    
    Core --> ACL
    Distributed --> HCCL
    
    Inductor --> InductorCore
    InductorCore --> Core
    
    Profiler --> ACL
    AFD --> Core

    style Init fill:#f9f,stroke:#333
    style Core fill:#ff9,stroke:#333
    style ACL fill:#9f9,stroke:#333
```

## 核心模块类图

```mermaid
classDiagram
    %% ========== 框架层 (framework) ==========
    
    class OpCommand {
        +Name(string) OpCommand&
        +Input(...) OpCommand&
        +Output(...) OpCommand&
        +Attr(...) OpCommand&
        +Run() void
    }

    class FormatHelper {
        +GetFormat(const at::Tensor&) aclFormat
        +IsBaseFormatType(aclFormat) bool
        +GetStorageSizes(...) FormatShape
    }

    class InferFormat {
        +GuessBaseFormat(...) aclFormat
        +GuessStorageFormat(...) aclFormat
    }

    class OpPreparation {
        +CheckOutType(...) bool
        +GetUnifiedResult(...) UnifiedResult
    }

    class CalcuOpUtil {
        +GetScalarTensor(...) at::Tensor
        +CopyTensorToDevice(...) at::Tensor
    }

    %% ========== 核心运行时 (core) ==========

    class NPUCachingAllocator {
        +allocate(...) void*
        +deallocate(...) void
        +reset() void
        +memory_stats() dict
    }

    class NPUStream {
        +query() bool
        +synchronize() void
        +wait_event(...) void
    }

    class NPUEvent {
        +query() bool
        +synchronize() void
        +elapsed_time(...) float
    }

    class NPUGraph {
        +add_tensor(...) void
        +replay() void
        +reset() void
    }

    class NPUGuard {
        +set_device(...) void
        +device_index() int
    }

    class NPUFormat {
        +get_format(...) aclFormat
        +is_contiguous(...) bool
    }

    class NPUFunctions {
        +GetDeviceCount() int
        +SetDevice(...) void
        +GetDevice() int
    }

    class AclInterface {
        +init_stepinfo() aclprofStepInfoPtr
        +start_deliver_op(...) NpdStatus
        +stop_deliver_op(...) NpdStatus
    }

    class HcclInterface {
        +get_rank_size(...) uint32_t
        +broadcast(...) void
        +all_reduce(...) void
    }

    %% ========== ATen算子层 (aten) ==========

    class TensorFactories {
        +empty(...) at::Tensor
        +zeros(...) at::Tensor
        +ones(...) at::Tensor
    }

    class CopyKernelNpu {
        +copy(...) void
        +copy_async(...) void
    }

    class FormatCastKernelNpu {
        +format_cast(...) at::Tensor
    }

    class NPUGeneratorImpl {
        +manual_seed(...) void
        +get_rng_state(...) Tensor
        +set_rng_state(...) void
    }

    class NPUTensorImpl {
        +storage_offset() int64_t
        +data_ptr() void*
    }

    class NPUStorageImpl {
        +data_ptr() void*
        +resize_(...) void
    }

    %% ========== 分布式层 (distributed) ==========

    class ProcessGroupHCCL {
        +allreduce(...) Future
        +broadcast(...) Future
        +send(...) void
        +recv(...) void
    }

    class HCCLUtils {
        +get_rank() int
        +get_world_size() int
        +get_global_rank(...) int
    }

    %% ========== Profiler层 ==========

    class NPUProfiler {
        +start_trace(...) void
        +stop_trace(...) Trace
        +step() void
    }

    class ProfilerMgr {
        +enable() void
        +disable() void
        +get_data() list
    }

    %% ========== 依赖关系 ==========
    OpCommand --> FormatHelper
    OpCommand --> InferFormat
    OpCommand --> OpPreparation
    OpCommand --> CalcuOpUtil
    
    NPUStream --> NPUCachingAllocator
    NPUEvent --> NPUStream
    NPUGraph --> NPUStream
    
    FormatHelper --> NPUFormat
    InferFormat --> NPUFormat
    
    CopyKernelNpu --> NPUCachingAllocator
    FormatCastKernelNpu --> FormatHelper
    
    ProcessGroupHCCL --> HcclInterface
    NPUProfiler --> AclInterface
```

## 完整执行流程图

```mermaid
flowchart TD
    subgraph 用户代码
        UserCode[PyTorch模型代码<br/>torch.nn.Module]
    end

    subgraph PyTorch分发
        Dispatch[torch._C._dispatch<br/>算子分发]
    end

    subgraph torch_npu入口
        NPUMain[torch_npu.npu<br/>入口模块]
    end

    subgraph 框架层framework
        OpApi[OpCommand.Build<br/>算子构建]
        Format[FormatHelper<br/>格式处理]
        Infer[InferFormat<br/>格式推断]
    end

    subgraph 核心层core_npu
        Alloc[NPUCachingAllocator<br/>内存分配]
        Stream[NPUStream<br/>流管理]
        Guard[NPUGuard<br/>设备保护]
        Graph[NPUGraph<br/>图执行]
    end

    subgraph ATen层aten
        TensorOps[Tensor Operations<br/>张量操作]
        FormatCast[FormatCastKernel<br/>格式转换]
        Copy[CopyKernel<br/>数据拷贝]
    end

    subgraph 分布式distributed
        HCCL[ProcessGroupHCCL<br/>集合通信]
    end

    subgraph Profiler
        Profiler[NPUProfiler<br/>性能分析]
    end

    subgraph ACL底层
        ACL[AscendCL<br/>Runtime API]
    end

    subgraph CANN
        Driver[Driver API<br/>驱动层]
        Runtime[Runtime API<br/>运行时]
    end

    subgraph Ascend硬件
        NPU[Ascend NPU<br/>硬件设备]
    end

    UserCode --> Dispatch
    Dispatch --> NPUMain
    
    NPUMain --> OpApi
    NPUMain --> TensorOps
    
    OpApi --> Format
    OpApi --> Infer
    OpApi --> Alloc
    OpApi --> Stream
    
    Format --> FormatCast
    Infer --> FormatCast
    
    FormatCast --> Copy
    Copy --> Alloc
    
    TensorOps --> Alloc
    TensorOps --> Stream
    
    Stream --> Graph
    Graph --> ACL
    
    NPUMain --> HCCL
    HCCL --> ACL
    
    NPUMain --> Profiler
    Profiler --> ACL
    
    Alloc --> ACL
    Stream --> ACL
    
    ACL --> Driver
    ACL --> Runtime
    Driver --> NPU
    Runtime --> NPU

    style NPUMain fill:#f9f,stroke:#333
    style OpApi fill:#f9f,stroke:#333
    style Alloc fill:#ff9,stroke:#333
    style ACL fill:#9f9,stroke:#333
    style NPU fill:#f99,stroke:#333
```

## 模块功能详解

### 1. framework/ - 算子执行框架

| 文件 | 功能 |
|------|------|
| **OpCommand.h/cpp** | NPU算子命令构建器 |
| **FormatHelper.h/cpp** | 格式转换辅助 |
| **InferFormat.h/cpp** | 格式推断 |
| **OpPreparation.h/cpp** | 算子准备与检查 |
| **CalcuOpUtil.h/cpp** | 计算工具函数 |
| **StorageDescHelper.h/cpp** | 存储描述管理 |

### 2. core/npu/ - 核心运行时

| 文件 | 功能 |
|------|------|
| **NPUCachingAllocator** | NPU内存分配器 |
| **NPUStream** | NPU流管理 |
| **NPUEvent** | NPU事件 |
| **NPUGraph** | NPU图执行 |
| **NPUGuard** | 设备上下文保护 |
| **interface/AclInterface** | ACL接口封装 |
| **interface/HcclInterface** | HCCL通信接口 |

### 3. aten/ - ATen算子实现

| 文件 | 功能 |
|------|------|
| **CopyKernelNpu.cpp** | NPU拷贝算子 |
| **FormatCastKernelNpu.cpp** | 格式转换算子 |
| **TensorFactories.cpp** | 张量工厂 |
| **NPUGeneratorImpl.cpp** | 随机数生成器 |

### 4. distributed/ - 分布式通信

| 文件 | 功能 |
|------|------|
| **ProcessGroupHCCL.cpp** | HCCL进程组 |
| **HCCLUtils.cpp** | HCCL工具 |
| **reducer_npu.cpp** | 梯度规约 |

### 5. profiler/ - 性能分析

| 文件 | 功能 |
|------|------|
| **npu_profiler.cpp** | NPU性能分析器 |
| **profiler_mgr.cpp** | 分析器管理 |

## Python模块结构

```mermaid
flowchart LR
    subgraph torch_npu
        NPUnpu[npu/]
        Contrib[contrib/]
        Inductor[_inductor/]
        Distributed[distributed/]
        AFD[afd/]
        ASD[asd/]
        DDP[dynamo/]
    end

    subgraph npu/
        NPUMemory[memory.py<br/>内存管理]
        NPUStream[streams.py<br/>流管理]
        NPURandom[random.py<br/>随机数]
        NPUGraph[graphs.py<br/>图执行]
        NPUAmp[amp/<br/>自动混合精度]
    end

    subgraph contrib/
        Functions[function/<br/>融合算子]
        Modules[module/<br/>扩展模块]
    end

    subgraph _inductor/
        IR[inductor_patch/<br/>IR修改]
        Codegen[codegen/<br/>代码生成]
        Lowering[fx_passes/<br/>Pass优化]
    end

    NPUnpu --> NPUMemory
    NPUnpu --> NPUStream
    NPUnpu --> NPUGraph
    NPUnpu --> NPUAmp
    
    Contrib --> Functions
    Contrib --> Modules
    
    Inductor --> IR
    Inductor --> Codegen
    Inductor --> Lowering
```

## 内存管理流程

```mermaid
sequenceDiagram
    participant User as 用户代码
    participant PyTorch as PyTorch Core
    participant Alloc as NPUCachingAllocator
    participant ACL as AscendCL
    participant NPU as Ascend NPU

    User->>PyTorch: torch.tensor(...)
    PyTorch->>Alloc: allocate(size)
    
    Note over Alloc: 检查内存池
    
    alt 内存池有足够空间
        Alloc->>Alloc: 从缓存分配
    else 需要新分配
        Alloc->>ACL: aclrtMalloc()
        ACL->>NPU: 分配设备内存
        NPU-->>ACL: 返回指针
        ACL-->>Alloc: 返回指针
    end
    
    Alloc-->>PyTorch: 返回tensor
    PyTorch-->>User: tensor对象
```

## 算子执行流程

```mermaid
sequenceDiagram
    participant User as 用户代码
    participant Dispatch as PyTorch Dispatch
    participant OpCmd as OpCommand
    participant Format as FormatHelper
    participant Core as NPUCore
    participant ACL as AscendCL
    participant NPU as Ascend NPU

    User->>Dispatch: torch.add(a, b)
    Dispatch->>OpCmd: 调用NPU算子
    
    OpCmd->>Format: 检查tensor格式
    Format-->>OpCmd: 返回格式信息
    
    OpCmd->>OpCmd: 构造ACL命令
    
    OpCmd->>Core: 设置流和事件
    Core-->>OpCmd: 确认
    
    OpCmd->>ACL: aclopExecuteV2()
    ACL->>NPU: 执行算子
    NPU-->>ACL: 执行完成
    ACL-->>OpCmd: 返回状态
    
    OpCmd-->>Dispatch: 返回tensor
    Dispatch-->>User: 返回结果
```
