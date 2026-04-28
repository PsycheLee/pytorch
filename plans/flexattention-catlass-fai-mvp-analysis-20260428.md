# FlexAttention 接入 CATLASS FAI MVP 分析与实现记录

日期：2026-04-28
仓库：`/home/whzhang/pytorch-flexatten`
CATLASS 源：`/home/whzhang/catlass-flexatten`

## 1. 结论先行

本次实现走的是源码级 Inductor Template 集成，不是运行时 monkey patch，也不修改服务器全局环境。当前 MVP 把 `torch.nn.attention.flex_attention` 的一个非常窄的前向子集下沉到 CATLASS `examples/23_flash_attention_infer`。

支持范围：`fp16`、逻辑形状 `[B, H, S, D] = [1, H, 128, 128]`、`q/k/v` head 数相同、默认 scale、无 `score_mod`、无 `block_mask/mask_mod`。

布局要求：逻辑仍是 `[1, H, 128, 128]`，但物理内存必须是 token-major `[S, H, D]`，对应 stride `[H*S*D, D, H*D, 1]`。

暂不支持：用户示例里的 causal block mask、`score_mod(score * 0.5)`、backward、GQA/MQA、动态 shape、标准 contiguous `[B,H,S,D]` 直接进 FAI。

不满足 MVP guard 时，AUTO 模式回落原有 NPU FlexAttention 路径；显式 `kernel_options={"BACKEND": "CATLASS_FAI"}` 时会抛出带原因的错误。

这点和之前文档中“CATLASS FAI 已支持 causal mask / GQA / 变长”的 C++ kernel 能力并不矛盾：C++ example 有这些能力，但 PyTorch FlexAttention 语义桥接还没有把 Dynamo 捕获出来的 `mask_graph/score_graph/block_mask` 翻译成 FAI 的 host 参数和 device metadata。本次先做最小闭环。

## 2. Dynamo / HigherOrder 捕获层

用户例子：

```python
compiled_fa = torch.compile(flex_attention, fullgraph=True)
out = compiled_fa(q, k, v, score_mod=score_mod, block_mask=block_mask)
```

Dynamo 侧的抽象过程基本如下：

1. `torch.compile` 捕获 `flex_attention` 调用。
2. `FlexAttentionHigherOrderVariable` 使用 `make_fx(score_mod)` 把 Python `score_mod` 追踪成 FX graph。用户例子里的 `return score * 0.5` 会变成 `aten.mul(score, 0.5)` 一类节点。
3. `create_block_mask(causal_mask, ...)` 里原始 `mask_mod` 会被追踪成 FX graph。用户例子中的 causal 逻辑会核心化为 `operator.ge(q_idx, kv_idx)`。
4. HOP 节点进入 Inductor 时，大体表现为 `torch.ops.higher_order.flex_attention(q, k, v, score_graph, block_mask, scale, kernel_options, ...)`，其中 `score_graph` 和 `mask_graph` 是子图/GraphModule 形式，block sparse 元数据作为额外输入参与 lowering。

这部分分析和现有代码/文档是一致的。关键差异在下一层：Inductor lowering 是否能把任意 `score_graph/mask_graph` 映射到 CATLASS FAI。当前不能。

## 3. Inductor lowering 层实现

新增文件：

- `torch_npu/_inductor/kernel/flex_attention_fai.py`
- `torch_npu/_inductor/codegen/catlass/fai_template.py`

修改文件：

- `torch_npu/_inductor/kernel/flex_attention.py`
- `torch_npu/_inductor/codecache.py`

Lowering 入口位于 `_register_npu_inductor_flex_attention()`，在原有 flex decoding/Triton template 选择之前先检查 CATLASS FAI guard：

```python
if should_use_catlass_fai(...):
    return create_catlass_fai_kernel(query, key, value)
```

`can_use_catlass_fai()` 做严格守卫，避免静默产生错误结果：CATLASS FAI example 源必须存在，`q/k/v` 必须是 fp16，`score_mod` 必须是默认 identity graph，`mask_graph` 必须是默认 no-mask graph，不允许 captured score/mask buffers，形状必须静态 rank-4、单 batch、`S=D=128`，scale 必须是默认 `1/sqrt(head_dim)`，stride 必须是 token-major physical layout。

显式后端控制：

```python
flex_attention(q, k, v, kernel_options={"BACKEND": "CATLASS_FAI"})
```

AUTO 模式可用环境变量关闭自动尝试：

```bash
TORCHINDUCTOR_NPU_FLEX_ATTENTION_CATLASS=0
```

## 4. CATLASS Template / CodeCache 层

`fai_template.py` 复用现有 `CATLASSTemplate` / `CATLASSTemplateKernel` / `CATLASSBenchmarkRequest` 机制，把 FAI 包成一个 mixed AIC/AIV template choice。

关键点：

- `CATLASSFAITemplate.is_mixed_template()` 返回 `True`，因此走 mixed kernel 编译链路。
- `add_catlass_fai_choice()` 把单个 `catlass_fai_fp16_mvp` choice 加进 autotune choices。
- `codecache.py` 的 include path 加入 `catlass_dir/examples/23_flash_attention_infer`，使生成源码可以 include `fai_kernel.cpp` 和 `fai_tiling.cpp`。

生成的 C++ template 负责 workspace 查询、workspace 切分、host tiling、seq len / block table / tiling data 拷贝，以及 `FAInferFp16<<<blockDim, nullptr, stream>>>(...)` launch。当前 block table 固定为 `{0}`，对应单 batch、单 KV block、block size 128。`numHeads/kvHeads` 从 Q/K 的 H 维读取，而不是从 GEMM 模板里遗留的 M/N/K 参数推断。

## 5. 和用户示例的差异

用户示例包含两类高级语义：

```python
def causal_mask(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx


def score_mod(score, b, h, q_idx, kv_idx):
    return score * 0.5
```

Dynamo 能正确捕获它们，但本次 CATLASS FAI MVP 不消费它们。原因是 FAI example 的 online softmax 内部没有通用 `score_mod` callback 插槽；causal mask 虽然 FAI C++ 支持 `MaskType::CAUSAL`，但 FlexAttention 的 `BlockMask` 语义更一般，必须先确认 `mask_graph` 等价于 causal，再设置 `maskType=2` 并正确处理 block sparse 元数据。另外用户示例 `D=64`，而当前 FAI MVP 固定 `D=128`。

因此，这份实现不是让用户示例原样走 CATLASS FAI，而是先打通 Inductor 到 CATLASS FAI 的最小 no-mask fp16 forward path。后续再逐步把 causal、scale/score_mod、GQA、layout conversion 接上。

## 6. 验证状态

已完成：

- `compile(Path(...).read_text(), ..., "exec")` 语法验证通过：`codecache.py`、`fai_template.py`、`flex_attention_fai.py`、`flex_attention.py`。
- 在 Docker `peaceful_lumiere` / image `flexatten-910b:v1` 内执行源码编译成功：

```bash
source /home/miniconda3/Ascend/cann-8.5.0/set_env.sh
cd /home/whzhang/pytorch-flexatten
GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0=* \
DISABLE_RPC_FRAMEWORK=TRUE DISABLE_INSTALL_TORCHAIR=TRUE \
python3.11 setup.py build_ext --inplace
```

运行阻塞：容器里的 `/usr/bin/python3.11` 有 `torch/torch_npu`，但缺少 `numpy`；直接导入 `torch_npu` 会在 profiler import 阶段失败。为了不修改共享环境，没有执行 pip install 或全局依赖变更。单进程 numpy stub 能跨过部分 import，但会触发额外 Inductor worker 初始化，不适合作为正式验证结果。

## 7. 下一步建议

1. 在 Docker 镜像内补齐正式 Python 依赖，至少 `numpy`，然后运行 `test_flex_atten_catlass/run_catlass_fai_mvp.py`。
2. 扩展 `mask_graph` 识别：把 `operator.ge(q_idx, kv_idx)` 等价类映射到 FAI `MaskType::CAUSAL`。
3. 扩展 scale/score_mod：先支持常数乘法 `score * c`，把它折叠进 FAI scale 或 tiling 参数。
4. 支持标准 contiguous `[B,H,S,D]`：要么在 Inductor 插入布局转换，要么修改 FAI host/kernel 按 stride 读取。
5. 补 LSE 输出语义：当前返回的是占位 `logsumexp` buffer，满足接口结构但不是 FAI 真实 LSE。
