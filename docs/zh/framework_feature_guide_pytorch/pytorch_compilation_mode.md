# PyTorch编译模式（torch.compile）

## 简介

`torch.compile()`是PyTorch 2.0+推出的核心优化接口，通过"动态图捕获+静态图优化+高效代码生成"的方式显著加速模型训练和推理任务。Ascend Extension for PyTorch在2.6.0以上版本已支持该特性。

### 核心组件

**表 1**  torch.compile核心组件

| 组件                 |定位| 作用                                                                                                       |
|--------------------|--|----------------------------------------------------------------------------------------------------------|
| Dynamo             |前端编译器（代码转换器）| TorchDynamo能够JIT（即时）将用户的eager（动态图）代码编译为FX Graph（PyTorch的中间表示），进而交给其他lowering编译器（如Inductor-负责将图转换为高效机器码的后端编译器）进行编译，最终生成优化过后的底层机器代码，达到加速效果。 |
| Inductor           |后端编译器（高效代码生成器）| 具备基于多种模式（包括Triton/MLIR/DVM）的自动生成高性能算子能力，能够显著减少开发者手动设计Tiling、管理内存等工作量。支持算子融合等图优化策略，通过减少内存访问次数来提升性能。  |
| NPUGraph（ACLGraph） |硬件级下沉优化（NPU操作录制）| 捕获一系列NPU操作（如 kernel 调用、内存拷贝）组成静态图缓存在NPU device设备上；一次捕获、多次复跑，避免重复的 kernel 启动开销（kernel launch overhead）。   |
| NPUGraph_EX        |轻量化高性能图后端| 融合了ACLGraph的图下沉调度能力，在PyTorch FX图上叠加亲和NPU的图优化和编译缓存复用等能力，进一步加速大模型在NPU上编译运行。                                |
| NPUGraph Tree      |动态形状路由与子图管理| 管理多个有关联的 NPUGraphs，让 NPUGraph的优化收益能覆盖动态形状场景，而非仅局限于固定形状，优化段图场景多个子图的内存使用。                                  |

### 接口原型

```python
def compile(model, *, fullgraph=False, dynamic=None, backend="inductor", mode=None, options=None, disable=False)
```

### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| model | nn.Module/Callable | 必填 | 要编译的模型 |
| fullgraph | bool | False | 是否强制整图编译 |
| dynamic | bool | None | 是否需要动态shape编译 |
| backend | str | "inductor" | 编译后端，支持inductor、npugraphs、npugraph_ex |
| mode | str | None | 编译模式，支持None和"reduce-overhead" |
| options | dict | None | 编译选项，详见下方 |
| disable | bool | False | 是否关闭torch.compile能力 |

### 编译选项

inductor和npugraphs后端支持以下options参数：

| 选项 | 说明 |
|------|------|
| triton.cudagraphs | 启用Triton图下沉优化 |
| trace.enabled | 启用编译过程追踪 |
| enable_shape_handling | 动态形状处理策略 |
| npu_backend | 指定NPU算子编译器（inductor后端专用），支持"triton"（默认）、"mlir"、"dvm" |

NPUGraph_EX后端支持的参数和详细使用指导请参考：[PyTorch图模式使用(TorchAir)](https://gitcode.com/Ascend/torchair/docs) - npugraph_ex后端。

该接口详情可参考原生[torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)。

## 编译后端

torch.compile支持多种编译后端，通过`backend`参数指定：

| 后端 | 使能方式 | 适用场景 | 详细说明 |
|------|----------|----------|----------|
| Inductor | `backend="inductor"`（默认） | 算子融合、动态形状支持 | [Inductor](./pytorch_inductor_backend.md) |
| NPUGraph | `backend="npugraphs"` | 消除kernel启动开销，固定形状场景 | [NPUGraph](./pytorch_npugraph_desc.md) |
| NPUGraph_EX | `backend="npugraph_ex"` | 大模型推理加速、服务化框架对接 | [NPUGraph_EX](./pytorch_npugraph_ex_desc.md) |

## 约束说明

1. 优化器（optimizer）通常不入图，优化器的step()包含Python侧动态逻辑（如学习率调度、梯度累积、自适应更新规则），难以被静态图捕获。
2. torch.compile(backend="npugraphs")必须固定输入形状（捕获后无法修改 batch_size、序列长度等）。torch.compile(backend="inductor")支持动态形状，但会触发重新编译（增加开销），建议尽量固定形状。
3. 使用NPUGraph（ACLGraph）时需要判断算子在replay时是否需要更新，如需更新，启用update机制。
4. 仅算子全部为NN算子时，方可使用NPUGraph（ACLGraph）。
