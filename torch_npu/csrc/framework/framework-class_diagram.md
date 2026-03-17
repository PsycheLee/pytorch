# Class Diagram for torch_npu Framework

```mermaid
classDiagram
    %% OpCommand - Core Command Builder
    class OpCommand {
        -storage: c10::SmallVector~at::Tensor, N~
        -aclCmds: OpCommandImpls*
        -aclCmd: OpCommandImpl*
        -commonType: c10::optional~at::ScalarType~
        -commonShape: c10::optional~c10::IntArrayRef~
        -resultTypeDefined: bool
        -sync: bool
        +OpCommand()
        +Name(string) OpCommand&
        +SetCustomHandler(PROC_FUNC) OpCommand&
        +DynamicInputReg(DynamicInputRegFunc, DyNumAndIndex) OpCommand&
        +Expect(UnifiedResult) OpCommand&
        +Input(...) OpCommand&
        +Output(...) OpCommand&
        +Attr(...) OpCommand&
        +Run() void
        +Sync(...) OpCommand&
    }

    %% UnifiedResult - Result Container
    class UnifiedResult {
        +common_type: c10::optional~at::ScalarType~
        +common_shape: c10::optional~c10::IntArrayRef~
        +result_type_defined: bool
    }

    %% FormatHelper - Format Conversion Helper
    class FormatHelper {
        +IsPadded(const at::Tensor*) bool
        +GetFormatName(const at::Tensor&) char*
        +GetBaseFormat(aclFormat) aclFormat
        +GetFormat(const at::Tensor&) aclFormat
        +IsBaseFormatType(aclFormat) bool
        +GetStorageSizes(...) FormatShape
        +unsafe_format_cast(...) at::Tensor&
        +IsOpInputBaseFormat(...) bool
    }

    %% InferFormat - Format Inference
    class InferFormat {
        +GuessFormatUnit(...) tuple~aclFormat, aclFormat~
        +GuessBaseFormat(...) aclFormat
        +GuessStorageFormat(...) aclFormat
        +GuessFormatWhenContiguous(...) aclFormat
        +GuessStorageSizeWhenConvertFormat(...) FormatShape
        +IsDefiniteTensorWhenMetaDataChanges(...) bool
    }

    %% OpHook - Operation Hook
    class OpHook {
        <<interface>>
        +RunBeforeHook(ExecEvent&) void
        +RunAfterHook(ExecEvent&, OpHookCallback&) void
    }

    %% CalcuOpUtil - Calculation Utility
    class CalcuOpUtil {
        +ASCEND_REQUIRE_OK_OP() macro
        +GetScalarTensor(...) at::Tensor
        +CopyTensorToDevice(...) at::Tensor
        +CheckDynamicCompatible(...) bool
    }

    %% NPUDefinition - Type Definitions
    class NPUDefinition {
        <<enumeration>>
        MAX_FORMAT_SHAPE_SIZE: int
        FormatShape: c10::SmallVector~int64_t, 8~
        DyNumAndIndex: vector~pair~uint32_t, uint32_t~~
        DynamicInputRegFunc: function
    }

    %% AclInterface - ACL Interface
    class AclInterface {
        +init_stepinfo() aclprofStepInfoPtr
        +destroy_stepinfo(NpdStatus) NpdStatus
        +start_deliver_op(...) NpdStatus
        +stop_deliver_op(...) NpdStatus
        +AclGetErrMsg() const char*
        +AclrtCreateEventWithFlag(...) aclError
        +AclProfilingInit(...) aclError
    }

    %% StorageDescHelper - Storage Description Helper
    class StorageDescHelper {
        +SetStorageDesc(...) void
        +GetStorageDesc(...) string
        +IsContiguous(...) bool
        +GetStorageSizes(...) FormatShape
    }

    %% EnvVariables - Environment Variables
    class EnvVariables {
        +GetVar(string) string
        +GetEnv(...) string
        +IsXXXEnabled() bool
    }

    %% OpParamMaker - Parameter Maker
    class OpParamMaker {
        +MakeParam(...) OpParam
        +SetParam(...) void
        +GetParamType() ParamType
    }

    %% Relationships
    OpCommand --> UnifiedResult : uses
    OpCommand --> FormatHelper : uses
    OpCommand --> InferFormat : uses
    OpCommand --> CalcuOpUtil : uses
    
    FormatHelper --> NPUDefinition : uses
    InferFormat --> NPUDefinition : uses
    CalcuOpUtil --> AclInterface : calls
    
    StorageDescHelper --> FormatHelper : uses
    StorageDescHelper --> InferFormat : uses
    
    OpHook ..> OpCommand : hooks
```

## 类图说明

### 核心类

1. **OpCommand** - NPU操作命令构建器
   - 负责构建和执行NPU算子
   - 支持动态输入、属性设置、输出配置

2. **FormatHelper** - 格式转换助手
   - 处理tensor格式转换
   - 计算存储大小
   - 判断是否为基格式

3. **InferFormat** - 格式推断
   - 推断tensor格式
   - 处理格式与形状不匹配的情况

4. **CalcuOpUtil** - 计算工具类
   - 提供scalar转tensor
   - 设备间数据拷贝
   - 错误检查宏

5. **AclInterface** - ACL接口层
   - 初始化/销毁profiler
   - 算子分发控制
   - 事件创建

6. **StorageDescHelper** - 存储描述助手
   - 管理tensor存储描述
   - 处理连续性判断

### 依赖关系
- OpCommand 依赖 FormatHelper、InferFormat、CalcuOpUtil
- 底层使用 NPUDefinition 定义类型
- 通过 AclInterface 与 AscendCL 交互
