# op_plugin 代码结构分析

## 类图 (Class Diagram)

```mermaid
classDiagram
    %% ========== 核心工具类 ==========
    
    class OpAdapter {
        +includes: KernelNpuOutputSize, OpConstants, OpUtils, Version
        +uses: OpCommand, OpPreparation, CustomFunctions
    }

    class OpUtils {
        <<enumeration>>
        +BASE_DTYPE: ForeachTensorDtypeSupport
        +TO_INT32: ForeachTensorDtypeSupport
        +TYPE_TENSOR: ForeachInputType
        +TYPE_SCALARLIST: ForeachInputType
        +get_reduction_str() string
        +get_vector_str() string
        +make_warp_dim() int64_t
        +is_neox_style() bool
        +is_transpose_last_two_dims() bool
        +is_nz_format() bool
        +is_scalar_one() bool
        +get_scalar_float_value() float
        +convert_array_to_vector() SmallVector
        +complete_pad() int64_t
        +get_scale_value() optional~double~
        +check_foreach_tensor_dtype_spport() bool
    }

    class KernelNpuOutputSize {
        +N: int
        +SIZE: int
        +infershape_for_elewise() IntArrayRef
        +glu_npu_output_size() SmallVector
        +CeilDiv() int64_t
        +make_wrap_dim() int64_t
        +array_to_small_vector() SmallVector
        +broadcast_ops_npu_output_size() SmallVector
    }

    class KernelNpuOutputDtype {
        +get_dtype() at::ScalarType
        +infer_dtype() at::ScalarType
        +binary_op_dtype() at::ScalarType
    }

    class KernelNpuNewParams {
        +construct_npu_output() at::Tensor
        +get_npu_output() at::Tensor
        +apply_alpha() void
    }

    class OpConstants {
        <<constants>>
        +N: int
        +SIZE: int
    }

    class Version {
        +OP_PLUGIN_VERSION: string
        +get_version() string
    }

    class Export {
        +OP_PLUGIN_HIDDEN: macro
    }

    class OpLog {
        +LOG_DEBUG() void
        +LOG_INFO() void
        +LOG_WARN() void
        +LOG_ERROR() void
    }

    %% ========== 算子实现类 ==========
    
    class AclOpsInterface {
        +add() at::Tensor
        +sub() at::Tensor
        +mul() at::Tensor
        +div() at::Tensor
        +matmul() at::Tensor
        +conv2d() at::Tensor
        +layer_norm() at::Tensor
        +embedding() at::Tensor
    }

    class AddKernelNpu {
        +add_dest_output() at::Tensor
        +adds_out_npu_nocheck() Tensor&
    }

    class MatmulKernelNpu {
        +matmul_npu() at::Tensor
        +matmul_npu_out() Tensor&
    }

    class Conv2dKernelNpu {
        +conv2d_npu() at::Tensor
        +conv2d_backward() at::Tensor
    }

    class LayerNormKernelNpu {
        +layer_norm_npu() at::Tensor
        +layer_norm_backward() at::Tensor
    }

    class EmbeddingKernelNpu {
        +embedding_npu() at::Tensor
        +embedding_backward() at::Tensor
    }

    class DropoutKernelNpu {
        +npu_dropout_gen_mask() at::Tensor
    }

    class Pool2dKernelNpu {
        +max_pool2d() at::Tensor
        +avg_pool2d() at::Tensor
    }

    class RNNKernelNpu {
        +lstm() at::Tensor
        +gru() at::Tensor
        +lstm_cell() at::Tensor
    }

    class LossKernelNpu {
        +nll_loss() at::Tensor
        +mse_loss() at::Tensor
        +ctc_loss() at::Tensor
    }

    class AtbOperation {
        +LinearAtb() at::Tensor
        +SelfAttentionAtb() at::Tensor
        +PagedAttentionAtb() at::Tensor
        +GroupNormAtb() at::Tensor
        +RopeAtb() at::Tensor
    }

    %% ========== 依赖关系 ==========
    
    OpAdapter --> OpUtils : uses
    OpAdapter --> KernelNpuOutputSize : uses
    OpAdapter --> KernelNpuOutputDtype : uses
    OpAdapter --> KernelNpuNewParams : uses
    OpAdapter --> OpCommand : uses
    OpAdapter --> OpPreparation : uses
    
    AclOpsInterface --> OpAdapter : uses
    AddKernelNpu --> OpAdapter : uses
    MatmulKernelNpu --> OpAdapter : uses
    Conv2dKernelNpu --> OpAdapter : uses
    LayerNormKernelNpu --> OpAdapter : uses
    
    KernelNpuOutputSize --> OpConstants : uses
    OpUtils --> OpLog : uses
    OpUtils --> OpConstants : uses
```

## 流程图 (Flow Chart) - 算子执行流程

```mermaid
flowchart TD
    subgraph 用户层
        User[用户代码: torch.add/torch.mm/...]
    end

    subgraph PyTorch调度层
        Dispatch[PyTorch Dispatch]
    end

    subgraph op_plugin层
        AclIf[AclOpsInterface]
        
        subgraph 算子适配层
            OpPrep[OpPreparation]
            OpCmd[OpCommand]
        end
        
        subgraph 工具层
            OutSize[KernelNpuOutputSize]
            OutDtype[KernelNpuOutputDtype]
            Utils[OpUtils]
        end
        
        subgraph 核心算子层
            Add[AddKernelNpu]
            Matmul[MatmulKernelNpu]
            Conv[Conv2dKernelNpu]
            LayerNorm[LayerNormKernelNpu]
            Embed[EmbeddingKernelNpu]
            Pool[Pool2dKernelNpu]
            LSTM[RNNKernelNpu]
            Loss[LossKernelNpu]
            Atb[AtbOperation]
        end
    end

    subgraph torch_npu层
        TorchNPU[torch_npu框架]
    end

    subgraph ACL层
        ACL[AscendCL Runtime]
    end

    subgraph 硬件层
        NPU[Ascend NPU]
    end

    User --> Dispatch
    Dispatch --> AclIf
    
    AclIf --> Add
    AclIf --> Matmul
    AclIf --> Conv
    AclIf --> LayerNorm
    AclIf --> Embed
    AclIf --> Pool
    AclIf --> LSTM
    AclIf --> Loss
    AclIf --> Atb
    
    Add --> OpPrep
    Matmul --> OpPrep
    Conv --> OpPrep
    LayerNorm --> OpPrep
    Embed --> OpPrep
    
    OpPrep --> OutSize
    OpPrep --> OutDtype
    OpPrep --> Utils
    
    OutSize --> OpCmd
    OutDtype --> OpCmd
    Utils --> OpCmd
    
    OpCmd --> TorchNPU
    TorchNPU --> ACL
    ACL --> NPU
    
    style AclIf fill:#f9f,stroke:#333
    style OpCmd fill:#f9f,stroke:#333
    style NPU fill:#ff9,stroke:#333
```

## 模块说明

### 1. 核心工具层 (utils/)

| 模块 | 功能描述 |
|------|---------|
| **OpAdapter** | 统一适配器，整合所有工具类 |
| **OpUtils** | 通用工具函数：类型检查、维度处理 |
| **KernelNpuOutputSize** | NPU算子输出形状推理 |
| **KernelNpuOutputDtype** | NPU算子输出数据类型推断 |
| **KernelNpuNewParams** | 构造NPU输出tensor |
| **OpConstants** | 常量定义 |
| **OpLog** | 日志工具 |

### 2. 算子实现层 (ops/)

| 模块 | 功能描述 |
|------|---------|
| **AclOpsInterface** | ACL算子统一接口 |
| **AddKernelNpu** | 加法算子 |
| **MatmulKernelNpu** | 矩阵乘法算子 |
| **Conv2dKernelNpu** | 卷积算子 |
| **LayerNormKernelNpu** | 层归一化算子 |
| **EmbeddingKernelNpu** | 嵌入层算子 |
| **Pool2dKernelNpu** | 池化算子 |
| **RNNKernelNpu** | RNN/LSTM/GRU算子 |
| **LossKernelNpu** | 损失函数算子 |
| **AtbOperation** | ATB高性能算子 |

### 3. 执行流程

```
用户代码 → PyTorch Dispatch → AclOpsInterface
    ↓
算子实现 (Add/Matmul/Conv...)
    ↓
OpPreparation (类型检查、形状推导)
    ↓
KernelNpuOutputSize/Dtype (输出属性推断)
    ↓
OpCommand (构建ACL命令)
    ↓
torch_npu框架 → ACL Runtime → Ascend NPU
```
