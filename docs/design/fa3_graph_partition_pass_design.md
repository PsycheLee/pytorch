# FA v3 Graph Partition 改造设计文档

> 适用版本：torch_npu 2.9 / 2.10 / 2.11（PyTorch 同版本号）
> 状态：设计稿
> 关联模块：`torch_npu/_inductor/`、`torch_npu/npu/_npugraph_handlers/`

---

## 1. 背景

### 1.1 业务问题
`npu_fusion_attention_v3` / `npu_fusion_attention_grad_v3`（以下简称 FA v3）在 `input_layout=='TND'` 且 `keep_prob<1`（即开启 dropout）的组合下，算子内部会调用伪随机相关路径，与 ACLgraph 的捕获语义不兼容；该路径下不能让算子进入 ACLgraph，必须 fallback 到 eager 执行。

### 1.2 当前实现（HEAD = `c027ef1ac`）
两处协同：

1. **`torch_npu/_inductor/utils.py`**：自定义函数 `_fx_node_is_input_dependent_cudagraph_unsafe`，monkey-patch 到 `torch._inductor.utils` 与 `torch._inductor.lowering` 两个模块，覆盖 PyTorch 内置同名函数。inductor scheduler 在 `should_partition()` 决策时通过 `is_cudagraph_unsafe_fx_node` 间接调用该函数，从而把 TND+dropout 的 FA v3 节点判定为 cudagraph-unsafe，触发 graph partition 切到 eager。
2. **`torch_npu/npu/_npugraph_handlers/_fa3_graph_handler.py`**：`prepare_capture` 内对 TND+dropout 抛 `RuntimeError` 作为兜底（理论上 partition 已切走，handler 不应被触发到该分支）。

### 1.3 当前实现的痛点

| 维度 | 风险 |
|---|---|
| **API 稳定性** | `_fx_node_is_input_dependent_cudagraph_unsafe` 是 PyTorch **内部私有函数**，函数名带下划线、未列入公共 API。该函数 2.10 才出现、2.9 没有，跨版本签名/行为均可能再变。 |
| **作用域** | monkey-patch 是**进程全局**的，影响所有 inductor 编译，无法限制在使用 FA v3 的模型范围内。 |
| **打补丁位置耦合** | 同一个函数在 `torch._inductor.utils` 和 `torch._inductor.lowering` 各引入一份（后者通过 `from .utils import ...`），需要双点 patch；未来若 inductor 又在第三处 `from ... import` 它，会出现"漏 patch"导致行为不一致。 |
| **可扩展性** | 该函数内同时承担 `index_put` bool/uint8 判定 + FA v3 判定两件事，未来再增加 op 判定要继续往这一个函数里堆，且每条规则都需要再次 monkey-patch。 |

### 1.4 设计目标
1. 用 PyTorch 已有的 pass 容器机制（`POST_GRAD_PATTERNS` + `post_grad_fusion_options`）替代对内部私有函数的 monkey-patch。
2. 仅对真正不安全的 FA v3 节点（TND+keep_prob<1）触发 partition；BNSD、TND+无 dropout 不受影响。
3. 跨 torch 2.9 / 2.10 / 2.11 单一实现，不做版本分支。
4. 注册到 dict 容器（多 key 共存，无单值覆盖问题），最大化降低被用户/第三方意外覆盖的概率。
5. 假设本次为内部一次性改动：业务上预期 pass 实现稳定，cache 一致性可在 `config.post_grad_fusion_options[key]` 的 value 上做粗粒度版本控制。

### 1.5 非目标
- 不解决 `index_put` bool/uint8 判定（业务不需要，由本次重构一并删除）。
- 不修改算子注册侧（不动 op-plugin 的 schema、tag、yaml）。
- 不改动 ACLgraph handler 框架本身（`NpuGraphOpHandler` 注册机制保持原样）。

---

## 2. PyTorch 扩展面调研结论

### 2.1 partition 决策的信号源

inductor 决定一个 FX 节点是否进入 partition（即是否被切到 eager）的入口在 `torch/_inductor/scheduler.py` 的 `Scheduler.should_partition`。其判定来源四类：

| 信号 | 是否 per-node 输入相关 | 是否对外稳定 |
|---|---|---|
| `FORBIDDEN_CUDAGRAPH_OPS`（字符串硬编码） | 否 | — |
| **`Tag.cudagraph_unsafe in target.tags`** | 否（schema 级，但可通过"代理 op"做到 per-node 等价） | **是**（公开 Tag 常量） |
| `_fx_node_is_input_dependent_cudagraph_unsafe(fx_node)` | 是 | **否**（私有函数） |
| 输出含 sparse tensor | 否 | — |

### 2.2 可用的 FX pass 注入入口

按是否多值容器分类：

| 入口 | 形态 | 多 pass | 是否覆盖 cache | 何时跑 |
|---|---|---|---|---|
| `pre_grad_custom_pass` | 单值 callable | ❌ | 部分 | dynamo 出 IR 后、AOT 前 |
| `joint_custom_{pre,post}_pass` | 单值 `CustomGraphPass` | ❌ | ✅ | joint graph 阶段 |
| `post_grad_custom_{pre,post}_pass` | 单值 `CustomGraphPass` | ❌ | ✅ | post-grad，scheduler 前 |
| `_pre_fusion_custom_pass` / `_post_fusion_custom_pass` | 单值 callable | ❌ | 部分 | scheduler IR 上 |
| **`POST_GRAD_PATTERNS` + `config.post_grad_fusion_options`** | **dict 容器** | **✅ 任意多 key** | ⚠️ 仅 dict value 进 cache key | post-grad fusion 阶段 |
| `_fuse_ddp_communication_passes` | list | ✅ | 部分 | DDP 通信阶段 |

**单值入口的根本问题**：任意一处 `config.X = my_pass` 赋值即覆盖前任。库与库之间没有共享协议。

**`POST_GRAD_PATTERNS` 是 dict 容器**：每个 pass 用唯一 key 自己的 PMP 实例，相互之间不会覆盖。这是 inductor 内置的"无限多 pass 注册点"，pattern matcher 框架的同一个底座 —— `torch._inductor.fx_passes.split_cat:49` 定义全局 dict，`torch._inductor.fx_passes.post_grad:182`（v2.11 行号）一段 for 循环逐个 key 触发。

### 2.3 三版本 API 可用性矩阵

跨 torch 2.9 / 2.10 / 2.11 release 版本的关键接口（已逐个 release tag 拉源验证）：

| 接口 | v2.9.0 | v2.10.0 | v2.11.0 |
|---|---|---|---|
| `class CallFunctionVarArgs(target)` | ✅ pattern_matcher.py:840 | ✅ :844 | ✅ :845 |
| `def register_graph_pattern(...)` | ✅ :1809 | ✅ :1860 | ✅ :1870 |
| `class PatternMatcherPass(pass_name=...)` | ✅ :1904 | ✅ :1971 | ✅ |
| `POST_GRAD_PATTERNS: dict[str, PatternMatcherPass]` | ✅ split_cat.py:50 | ✅ :49 | ✅ :49 |
| `config.post_grad_fusion_options: dict[str, dict]` | ✅ | ✅ | ✅ |
| post_grad.py 自动遍历 `config.post_grad_fusion_options` 并查 `POST_GRAD_PATTERNS[key]` 调 `apply` | ✅ :143 | ✅ :148 | ✅ :182 |
| dispatch loop 行为 | 三版本逐字相同 |

结论：**单一份代码**覆盖三版本，无需版本分支。

> 备注：v2.10/v2.11 的 `PatternMatcherPass.__init__` 多了 `subsystem` 参数，走默认值即可，不影响兼容性。

---

## 3. 整体方案

### 3.1 核心思路（一句话）

> **注册一个带 `Tag.cudagraph_unsafe` 的"影子算子"作为 FA v3 的代理；构造一个 `PatternMatcherPass` 实例并通过 `register_graph_pattern(CallFunctionVarArgs(fa3_op), extra_check=...)` 注册"看到 FA v3 调用就检查 args"的规则，命中 TND+keep_prob<1 时把 `node.target` 改写为代理算子；将 PMP 挂到 `POST_GRAD_PATTERNS["fav3_partition"]` 并在 `config.post_grad_fusion_options["fav3_partition"] = {}` 注册 key，inductor 在 post-grad 阶段自动 dispatch。Scheduler 命中 tag 后自动 partition，eager fallback 路径上影子算子透传到原 FA v3。**

### 3.2 关键决策

| 决策点 | 选择 | 替代方案 | 选择原因 |
|---|---|---|---|
| 触发 partition 的信号 | `Tag.cudagraph_unsafe`（公开 API） | 续 patch `_fx_node_is_input_dependent_cudagraph_unsafe`（私有 API） | 公开稳定面，跨 torch 版本风险最低 |
| Tag 挂载方式 | 注册新影子算子并在其 schema 上挂 tag | 直接 `op._tags.append(Tag.cudagraph_unsafe)` | 后者会让 BNSD / TND-无 dropout 的合法 FA v3 也被强制 partition，业务不可接受 |
| 改写时机 | post-grad fusion 阶段（`POST_GRAD_PATTERNS` dispatch loop） | `post_grad_custom_pre_pass`（单值，需自建 chain）| dict 容器原生多 key，无覆盖问题；且 inductor 内置的 3 轮 pattern matcher 不会动 `npu::*` 命名空间下的算子，先 fwd 内置 pattern matcher 后我们的 PMP 不影响判定 |
| 模式形态 | `CallFunctionVarArgs(target)` + 自定义 `extra_check` | `CallFunction(target, Arg(), Arg(), ..., KeywordArg(...))` 完整描述 | FA v3 schema 21+ args，写完整 `CallFunction` 模式脆弱且与 schema 强耦合；`CallFunctionVarArgs` 只看 target 类型，args 推迟到 `extra_check` 用 `normalize_function` 按名取，schema 演进自动适应 |
| handler 改图方式 | in-place `node.target = proxy`（args/kwargs 不动） | 子图替换 / 插入新节点 | 影子 op 与原 op schema 完全一致，target 替换最小侵入；下游 `getitem` 解构与 meta 不需变 |
| 何时跳过改写（早出）| `extra_check` 顶部 `if not config.triton.cudagraphs: return False` | 不早出，永远改写 | `cudagraphs=False` 时 inductor scheduler 自身已不做 partition（`scheduler.py:5972`），影子 op 仍被替换会引入纯粹的 dispatcher 多跳浪费；早出还让 `mode="default"` 路径下 FX 节点形态不变，cache key 与 `mode="reduce-overhead"` 路径解耦 |
| FX cache 兼容 | 通过 `config.post_grad_fusion_options[key]` 的 value 进 cache key（一次性安装效应 + 必要时改 value 触发失效）| 实现 `CustomGraphPass.uuid()` | 本次为内部一次性改动，pattern 实现稳定；fusion_options dict 已自动进 cache key，无需额外机制 |

### 3.3 模块改动总览

仓库现状：`torch_npu/_inductor/fx_passes/` 目录已存在，目前只有 `joint_graph.py`（一个 monkey-patch 风格的 `patch_constant_fold_uniform_value`）。本次复用此目录追加新文件。

```
torch_npu/
├── _inductor/
│   ├── __init__.py                  # 改：去掉 patch_fx_node_is_input_dependent_cudagraph_unsafe 的 import + 调用
│   │                                #     新增：from .fx_passes import register_fav3_partition_pass; register_fav3_partition_pass()
│   ├── utils.py                     # 改：删除 _fx_node_is_input_dependent_cudagraph_unsafe
│   │                                #         + patch_fx_node_is_input_dependent_cudagraph_unsafe
│   │                                #     回退 is_same_tensor 的纯空白格式改动
│   └── fx_passes/                   # 已有目录，追加 3 个新文件
│       ├── __init__.py              # 新增：re-export register_fav3_partition_pass
│       ├── joint_graph.py           # 已有，不动
│       ├── _proxy_ops.py            # 新增：影子算子注册（npu_custom 命名空间，带 Tag.cudagraph_unsafe）
│       └── fav3_partition_pass.py    # 新增：PatternMatcherPass + register_graph_pattern + register_fav3_partition_pass()
└── npu/_npugraph_handlers/
    └── _fa3_graph_handler.py        # 不动；现有 RuntimeError 兜底保留为防御性最后一道防线
```

新增文件 3 个，修改文件 2 个，无 C++ 改动，无算子注册侧改动。

> `_fa3_graph_handler.py` 中 `prepare_capture` 对 TND+dropout 已经有 `raise RuntimeError(...)` 的兜底逻辑（设计文档 1.2 提到），保留它就够了：理论上 PMP 在 inductor 阶段已切走该路径，handler 不应被触达；万一触达（PMP 被删除/覆盖、cudagraphs 被禁等），现有的 RuntimeError 信息明确，无需改成 assert。

> **仓库约定说明**：torch_npu 当前所有 inductor 相关注册都在 `_inductor/__init__.py` 中显式调用（`register_fa_pass()` / `patch_*()` / `_register_npu_inductor_decompositons()` 等），**没有**通过 import side-effect 自动注册的先例。本次改造跟随此约定，把"影子算子注册 + PMP 挂入 dict + fusion_options 设 key"封装为 `register_fav3_partition_pass()`，由 `__init__.py` 显式调用，便于后续维护者一眼看到所有 inductor 扩展入口。

---

## 4. 详细设计

### 4.1 影子算子（Proxy Op）

#### 4.1.1 命名空间与命名
- 命名空间：`npu_custom`（与公开 `npu` 命名空间正交，避免冲突；已 grep 确认 op-plugin 与 torch_npu 当前未占用此 ns）。
- 算子名：
  - `npu_custom::npu_fusion_attention_v3_unsafe`（前向影子）
  - `npu_custom::npu_fusion_attention_grad_v3_unsafe`（反向影子）

#### 4.1.2 schema
**与原 op 完全一致**（参数顺序、类型、默认值、返回元组结构），仅命名空间和名字不同。
schema 字符串通过读取 `torch.ops.npu.npu_fusion_attention_v3.default._schema` 拼接得到，避免人工抄写出错。已实测 prefix 替换法可产出合法 schema 字符串、可被 `Library.define` 接受。

#### 4.1.3 实现
- **`CompositeExplicitAutograd`** kernel：透传到原 op
  ```python
  return torch.ops.npu.npu_fusion_attention_v3(*args, **kwargs)
  ```
  覆盖运行时 eager fallback 路径（被 partition 切走的节点会以这条路径执行）。
- **`register_fake`**：**必须**显式调用一次（同样透传到原 op）：
  ```python
  torch.library.register_fake(proxy_overload.name(), _kernel, lib=_LIB)
  ```
  覆盖 fake/meta 路径（AOT trace 阶段、inductor `FakeTensorUpdater` 阶段）。
  > **为什么不能省**：`Library.impl(..., "CompositeExplicitAutograd")` **不会**让 `OpOverload.has_kernel_for_dispatch_key('Meta')` 返回 True ——CompositeExplicitAutograd 不是 Meta 的自动 fallback。已用对照实验验证：注册同 schema 的 op，仅挂 CompositeExplicitAutograd 时 `has_kernel('Meta') == False`，混设备 fake 调用立刻抛 `Unhandled FakeTensor Device Propagation`。
  >
  > FA v3 的输入是混设备的：`q/k/v` 在 NPU 上、`actual_seq_qlen/kvlen` 是 CPU `int64` Tensor。FakeTensor 在 `wrap_meta_outputs_with_default_device_logic`（`fake_tensor.py:3017`）调 `_find_common_device`，看到 FakeTensor 输入混设备且 op 不在 `mixed_device_fns` 白名单里，就抛错。
  >
  > 原 op `npu_fusion_attention_v3` 自带 fake/meta 实现（`has_kernel('Meta') == True`），所以**透传到原 op 的 `_kernel` 在 register_fake 上下文里被调时**，进入原 op 的 fake 路径，能正确推导出 NPU 上的输出 FakeTensor。
- **Tag**：`Library.define(schema, tags=[torch._C.Tag.cudagraph_unsafe])` 在 schema 上挂 cudagraph_unsafe tag。
- **autograd**：影子算子不需要自定义反向 —— 前后向是**两个独立影子算子**，由 AOT 在原 FA v3 处生成的 fwd/bwd 节点分别被改写。
- **不注册 `.out` overload**：原 op 仅有 `.default`，影子算子也只需 `.default`。

#### 4.1.4 注册方式
使用 `torch.library.Library("npu_custom", "FRAGMENT")` + `Library.define(schema_str, tags=[...])` + `Library.impl(..., "CompositeExplicitAutograd")` + `torch.library.register_fake(name, kernel, lib=_LIB)`，在 `_proxy_ops.py` 模块级（顶层）完成。模块级 `_LIB` 变量保活，避免 GC 注销注册。

> **三步顺序的语义**：
> - `Library.define`：声明 op 的 schema 与 tag
> - `Library.impl(..., "CompositeExplicitAutograd")`：注册运行时 kernel（被 partition 切走后 eager fallback 走这条）
> - `torch.library.register_fake(..., lib=_LIB)`：注册 fake/meta kernel（AOT trace + 后续所有 FakeTensor 路径走这条）。第三步缺失会导致 `has_kernel('Meta') == False`，对混设备输入的 op（FA v3 即如此）将在 fake 阶段抛 `Unhandled FakeTensor Device Propagation`。

### 4.2 PMP 实例与规则注册

#### 4.2.1 顶层结构

```python
_FAV3_PMP = PatternMatcherPass(pass_name="fav3_partition")

# 注册两个 (target -> handler) 规则
_register_rule_for(torch.ops.npu.npu_fusion_attention_v3.default)
_register_rule_for(torch.ops.npu.npu_fusion_attention_grad_v3.default)

# register_fav3_partition_pass() 内最后两行：
POST_GRAD_PATTERNS["fav3_partition"] = _FAV3_PMP
config.post_grad_fusion_options.setdefault("fav3_partition", {})
```

#### 4.2.2 模式与 extra_check

实际实现采用**工厂闭包**：`_make_check_and_handler(target)` 给每个 target 各生成一对独立的 `(check, handler)`，闭包捕获对应的 proxy OpOverload，handler 内不再做字典查找。

```python
def _make_check_and_handler(target):
    proxy = _proxy_ops.PROXY_TARGETS[target]   # 闭包捕获，O(1)

    def _check(match):
        if not inductor_config.triton.cudagraphs:   # 早出
            return False
        ...                                          # normalize_function + keep_prob/input_layout 判定
        return input_layout.upper() == "TND" and float(keep_prob) < 1.0

    def _handler(match, *args, **kwargs):
        node = match.nodes[0]
        node.target = proxy                          # 直接用闭包里的 proxy
    return _check, _handler

def _register_rule_for(target):
    check, handler = _make_check_and_handler(target)
    register_graph_pattern(
        CallFunctionVarArgs(target),
        extra_check=check,
        pass_dict=_FAV3_PMP,
    )(handler)

_register_rule_for(torch.ops.npu.npu_fusion_attention_v3.default)
_register_rule_for(torch.ops.npu.npu_fusion_attention_grad_v3.default)
```

`_check(match)` 算法：
0. **早出**：`if not torch._inductor.config.triton.cudagraphs: return False` —— ACLgraph 未启用时改写无意义（参见 3.2 节"早出"决策）
1. `node = match.nodes[0]`
2. `normalize_function(node.target, node.args, node.kwargs, normalize_to_only_use_kwargs=True)` 归一为全 kwargs
3. 取 `keep_prob`（默认 1.0）和 `input_layout`
4. 当 `isinstance(input_layout, str) and input_layout.upper() == "TND" and isinstance(keep_prob, (int, float)) and float(keep_prob) < 1.0` 时返回 True
5. 任何字段异常（SymFloat / 非 str layout / `normalize_function` 失败）一律返回 False —— 保守不改写，留给 handler 阶段的 RuntimeError 兜底（见 4.6）

> **早出条件只检查 `config.triton.cudagraphs`，不检查 `config.graph_partition`**。
> 当 `cudagraphs=ON, graph_partition=OFF` 时，我们仍然要改写 —— 改写后 tag 命中会让整张 cudagraph 被禁用、全部回退 eager（粗糙但安全）；不改写则 FA v3 进 ACLgraph 捕获 → 运行时崩溃。两害相权取其轻。

#### 4.2.3 handler 行为

```python
def _handler(match, *args, **kwargs):
    node = match.nodes[0]
    node.target = proxy        # ← proxy 来自外层 _make_check_and_handler 的闭包，O(1) 直取
```

- 不改 args / kwargs —— 影子算子 schema 一致
- 不改 `node.meta["val"]` —— 影子算子透传，输出 shape/dtype 与原 op 相同
- 不增删节点 —— 仅 in-place 修改 target 字段
- 由 `GraphPatternEntry.apply` 包了一层 `with graph.inserting_before(node):`（pattern_matcher.py:1130），但我们不在该上下文里插入新节点，所以无副作用

### 4.3 注册函数 `register_fav3_partition_pass`

`_proxy_ops` 在 `fav3_partition_pass.py` **模块顶部** import（line 26），同时 `_FAV3_PMP` 与两条 `register_graph_pattern` 规则都在**模块加载时**就已在顶层完成。`register_fav3_partition_pass()` 函数体只剩"挂入全局 dict + 配置 fusion_options key"两行：

```python
def register_fav3_partition_pass() -> None:
    POST_GRAD_PATTERNS[_PASS_KEY] = _FAV3_PMP
    inductor_config.post_grad_fusion_options.setdefault(_PASS_KEY, {})
```

约束：
1. 影子算子必须在 PMP 规则注册之前完成定义 —— 由"`_proxy_ops` 在 `fav3_partition_pass.py` 顶部 import"自然保证。
2. `register_fav3_partition_pass()` 应可重复调用。`POST_GRAD_PATTERNS[key] = ...` 是 dict 赋值，重复执行幂等；`config.post_grad_fusion_options.setdefault(key, {})` 用 `setdefault` 避免覆盖用户可能传入的 value。
3. 不需要 chain / wrapper / uuid —— PMP dispatch 路径不走 `CustomGraphPass` 那条 cache 协议。
4. **模块级注册（`_LIB.define` 与 `register_graph_pattern`）依赖 Python 模块缓存的幂等性**——同一进程内 import 多次只执行一次。**不支持 `importlib.reload(_proxy_ops)` 或 `importlib.reload(fav3_partition_pass)`**，reload 会触发 `_LIB.define` 抛 schema 重复注册错误，或往 `_FAV3_PMP.patterns` 重复 append handler。该限制符合标准 Python 模块语义，无需特殊处理。

### 4.4 注册顺序（`torch_npu/_inductor/__init__.py`）

```python
# 关键改动（与现有 register_fa_pass、patch_* 风格一致）
from .fx_passes import register_fav3_partition_pass
...
register_fa_pass()
register_fav3_partition_pass()        # 新增
patch_cache_base_get_system()
patch_is_gpu()
patch_has_triton()
disable_foreach()
patch_get_optimization_cflags()
# 删除：patch_fx_node_is_input_dependent_cudagraph_unsafe()
```

### 4.5 cache 一致性

PMP 路线下，inductor cache key 由 `config.save_config_portable(...)` 序列化整份 inductor config 得到（`codecache.py:894`）。`config.post_grad_fusion_options` 作为普通 config 字段会被序列化进去：

- 我们注册的 `{"fav3_partition": {}}` 在第一次安装时让 cache key 变化（"安装效应"，一次性）。
- 后续只要 dict 内容不变，cache 行为稳定。
- 如果未来 PMP 内部 pattern / handler 行为需要变更，**通过修改 `config.post_grad_fusion_options["fav3_partition"]` 的 value**（如 `{"v": 2}`）即可触发一次 cache 失效。这是简陋但有效的版本控制旋钮。

### 4.6 `_fa3_graph_handler.py` 不动

`prepare_capture` 中已有 `raise RuntimeError("TND layout with dropout ...")` 兜底（HEAD 引入），保留即可。理由：
- 错误信息已明确指引"use graph partition to fallback"
- PMP 正常工作时该路径不可达
- 改成 assert 会在 `python -O` 下被剥除，错误时用户反而看不到原因；保留 raise 更稳妥
- 减少改动面，本次重构边界更干净

---

## 5. UML 类图

```mermaid
classDiagram
    class PatternMatcherPass {
        <<inductor builtin>>
        +patterns: dict
        +pass_name: str
        +apply(graph) int
    }

    class GraphPatternEntry {
        <<inductor builtin>>
        +pattern: PatternExpr
        +extra_check: Callable
        +handler: Callable
        +apply(match, graph, node) None
    }

    class CallFunctionVarArgs {
        <<inductor builtin>>
        +target: OpOverload
        +_match(node) MatchResult
    }

    class _FAV3_PMP {
        <<module-level singleton>>
        instance of PatternMatcherPass(pass_name="fav3_partition")
    }

    class _make_check_and_handler {
        <<factory function>>
        +(target) -> (check, handler) closures
        +closures capture proxy via _proxy_ops.PROXY_TARGETS[target]
    }

    class _ProxyOpRegistry {
        <<module>>
        +PROXY_TARGETS: dict[OpOverload, OpOverload]
        +_LIB: torch.library.Library
    }

    class register_fav3_partition_pass {
        <<module function>>
        +POST_GRAD_PATTERNS["fav3_partition"] = _FAV3_PMP
        +config.post_grad_fusion_options.setdefault(...)
    }

    class NpuGraphOpHandler {
        <<existing, unchanged>>
    }

    class FA3ForwardHandler {
        <<existing, unchanged>>
    }

    class FA3BackwardHandler {
        <<existing, unchanged>>
    }

    PatternMatcherPass o-- GraphPatternEntry : patterns dict 内
    GraphPatternEntry --> CallFunctionVarArgs : pattern
    GraphPatternEntry --> _make_check_and_handler : closures returned per target
    _make_check_and_handler ..> _ProxyOpRegistry : reads PROXY_TARGETS[target]
    _FAV3_PMP ..> PatternMatcherPass : instantiates
    register_fav3_partition_pass ..> _FAV3_PMP : installs
    NpuGraphOpHandler <|-- FA3ForwardHandler
    NpuGraphOpHandler <|-- FA3BackwardHandler
```

依赖说明：
- `_FAV3_PMP` 是一个进程内单例，承担"规则容器"角色。
- 各 handler 透过闭包持有对应的 proxy OpOverload 引用。
- `_FAV3_PMP` 与 `_ProxyOpRegistry` 之间无直接依赖，handler 是中介。
- `FA3ForwardHandler` / `FA3BackwardHandler` 不与新模块发生直接依赖；它们对 TND+dropout 的 `raise RuntimeError(...)` 分支保留不动，作为防御性最后防线（实际由 PMP 在 post-grad 阶段处理，handler 不应触达）。

---

## 6. 流程图

### 6.1 编译期：post-grad 阶段 PMP dispatch 与改写

```mermaid
flowchart TD
    A[torch.compile model] --> B[Dynamo Trace]
    B --> C[AOTAutograd 拆 fwd/bwd]
    C --> D[post_grad_passes fwd graph]
    C --> E[post_grad_passes bwd graph]
    D --> F1[DCE / mkldnn / remove_profiler_ops]
    E --> F2[DCE / mkldnn / remove_profiler_ops]
    F1 --> G1[内置 pass_patterns 0..2]
    F2 --> G2[内置 pass_patterns 0..2]
    G1 --> H1{for k in config.post_grad_fusion_options}
    G2 --> H2{for k in config.post_grad_fusion_options}
    H1 -- k=fav3_partition --> I1[POST_GRAD_PATTERNS fav3_partition .apply graph]
    H2 -- k=fav3_partition --> I2[POST_GRAD_PATTERNS fav3_partition .apply graph]
    I1 --> J1[graph.find_nodes call_function npu_fusion_attention_v3.default]
    I2 --> J2[graph.find_nodes call_function npu_fusion_attention_grad_v3.default]
    J1 --> K1{对每个候选 node}
    J2 --> K2{对每个候选 node}
    K1 --> L1[CallFunctionVarArgs.match 通过]
    K2 --> L2[CallFunctionVarArgs.match 通过]
    L1 --> EC1{config.triton.cudagraphs ON?}
    L2 --> EC2{config.triton.cudagraphs ON?}
    EC1 -- 否 --> Z1
    EC2 -- 否 --> Z2
    EC1 -- 是 --> M1[_check normalize_function 取 kp/layout]
    EC2 -- 是 --> M2[同上]
    M1 --> N1{TND 且 keep_prob lt 1?}
    M2 --> N2{TND 且 keep_prob lt 1?}
    N1 -- 否 --> Z1[跳过节点]
    N2 -- 否 --> Z2[跳过节点]
    N1 -- 是 --> O1[node.target = npu_custom.npu_fusion_attention_v3_unsafe.default]
    N2 -- 是 --> O2[node.target = npu_custom.npu_fusion_attention_grad_v3_unsafe.default]
    O1 --> P[Inductor lowering / scheduler]
    O2 --> P
    Z1 --> P
    Z2 --> P
    P --> Q[Scheduler.should_partition]
    Q --> R{is_cudagraph_unsafe_op?}
    R -- Tag.cudagraph_unsafe 命中 --> S[partition 出 eager 子图]
    R -- 不命中 --> T[进入 ACLgraph 捕获]
```

### 6.2 运行期：被 partition 的影子算子如何执行

```mermaid
flowchart LR
    A[捕获到 partition boundary] --> B[退出 ACLgraph 段]
    B --> C[调用 npu_fusion_attention_v3_unsafe 默认 kernel]
    C --> D[CompositeExplicitAutograd kernel]
    D --> E[透传调用 torch.ops.npu.npu_fusion_attention_v3]
    E --> F[NPU 算子执行返回原始输出]
    F --> G[继续后续 ACLgraph 段]
```

### 6.3 注册时序

```mermaid
sequenceDiagram
    participant U as User import torch_npu
    participant TI as torch_npu._inductor.__init__
    participant FX as torch_npu._inductor.fx_passes
    participant FA as fav3_partition_pass
    participant PROXY as _proxy_ops
    participant LIB as torch.library
    participant PMP as POST_GRAD_PATTERNS
    participant CFG as torch._inductor.config

    U->>TI: import torch_npu._inductor
    TI->>FX: from .fx_passes import register_fav3_partition_pass
    FX->>FA: import fav3_partition_pass (module-level)
    FA->>PROXY: import _proxy_ops
    PROXY->>LIB: Library("npu_custom", FRAGMENT)
    LIB-->>PROXY: register npu_fusion_attention_v3_unsafe with cudagraph_unsafe tag
    LIB-->>PROXY: register npu_fusion_attention_grad_v3_unsafe with cudagraph_unsafe tag
    FA->>FA: _FAV3_PMP = PatternMatcherPass(pass_name="fav3_partition")
    FA->>FA: register_graph_pattern(CallFunctionVarArgs(npu_fusion_attention_v3.default), check, pass_dict=_FAV3_PMP)
    FA->>FA: register_graph_pattern(CallFunctionVarArgs(npu_fusion_attention_grad_v3.default), check, pass_dict=_FAV3_PMP)
    TI->>FA: register_fav3_partition_pass()
    FA->>PMP: POST_GRAD_PATTERNS["fav3_partition"] = _FAV3_PMP
    FA->>CFG: config.post_grad_fusion_options.setdefault("fav3_partition", {})
```

---

## 7. 风险与缓解

| 风险 | 概率 | 影响 | 缓解 |
|---|---|---|---|
| 影子算子 schema 与原 op 不一致导致下游 getitem 错位 | 低 | 编译期 IR 校验失败 | 用 `op._schema` 字符串 prefix 替换构造（已实测通过），单测覆盖前后向 |
| `keep_prob` 在某些路径上是 SymFloat 而非 float | 极低 | `float(keep_prob)` 抛错 | `extra_check` 中 `isinstance(...)` 检查后保守跳过 |
| 用户禁用了 `config.graph_partition` | 中 | partition 不生效，整张 cudagraph 被 disable | 文档明示依赖；handler 兜底 assert 触达可定位 |
| 用户禁用了 `config.pattern_matcher` | 极低 | PMP dispatch 不跑，FA v3 不会被切走 | 默认开；禁用后 inductor 大量功能失效，用户场景极少；handler 保留的 `raise RuntimeError` 兜底 |
| 用户/第三方 `del POST_GRAD_PATTERNS["fav3_partition"]` 或 `config.post_grad_fusion_options.pop(...)` | 极低 | FA v3 保护被去掉 | 这两个 key 都是私有命名约定，用户不会主动操作；handler 保留的 `raise RuntimeError` 兜底 |
| inductor 升级移除 `POST_GRAD_PATTERNS` / `register_graph_pattern` 内部 API | 低 | 注册路径失效 | 一次性改动；CI 在 torch 升级时跑全量测试；未来需重写一次 |
| `node.meta["val"]` 在 rewrite 后被 inductor 视为陈旧 | 低 | FakeTensorUpdater 重算时签名不匹配 | 影子算子 fake impl 与原 op 完全一致，理论不会触发；CI 上覆盖测试 |
| 影子算子缺 `register_fake` | **极高（如未注册）** | AOT trace 阶段 FakeTensor 在 `wrap_meta_outputs_with_default_device_logic` 抛 `Unhandled FakeTensor Device Propagation`（FA v3 输入混设备 npu+cpu）| **必须**显式 `torch.library.register_fake(name, kernel, lib=_LIB)`，详见 4.1.3；端到端测试 `test_tnd_dropout_reduce_overhead_partitions` 即覆盖此路径 |
| inductor cache 因 fusion_options dict 不变而错误命中 | 低 | 改了 PMP 实现后 cache 仍命中旧产物 | 改 `config.post_grad_fusion_options["fav3_partition"]` 的 value（如 `{"v": 2}`）触发失效；本次为内部一次性改动，cache key 演进概率低 |

---

## 8. 测试方案

### 8.1 端到端（`test/_inductor/test_fav3_partition_pass.py`，已落地）

唯一一个测试文件，4 个用例覆盖完整决策矩阵：

| 用例 | 场景 | 期望 rewrite_count | 数值容差 |
|---|---|---|---|
| `test_tnd_dropout_reduce_overhead_partitions` | TND + keep_prob=0.5 + `mode='reduce-overhead'`（**回归目标**）| ≥ 1 | `_DROPOUT_ATOL=2e-1` |
| `test_tnd_no_dropout_reduce_overhead_no_rewrite` | TND + keep_prob=1.0 + `mode='reduce-overhead'` | 0 | `_NO_DROPOUT_ATOL=5e-3` |
| `test_bnsd_dropout_reduce_overhead_no_rewrite` | BNSD + keep_prob=0.5 + `mode='reduce-overhead'` | 0 | `_DROPOUT_ATOL=2e-1` |
| `test_tnd_dropout_default_mode_early_out` | TND + keep_prob=0.5 + `mode='default'`（cudagraphs=OFF 早出）| 0 | `_DROPOUT_ATOL=2e-1` |

每个测试方法都加 `@SupportedDevices(['Ascend910B', 'Ascend910_93'])` 限定卡型。

**rewrite_count 计数实现**：`setUp` 中包装 `_FAV3_PMP.apply` 为 `counting_apply`：apply 前后扫一遍 graph 节点，统计新增的"target 是 proxy op"节点数；`tearDown` 还原。

**回归目标的双重信号**：
- TND+dropout+reduce-overhead 用例如果**没有** rewrite，FA v3 节点会进入 ACLgraph 捕获并在运行时崩溃 → 测试自然 FAIL。
- 加上 `assertGreaterEqual(rewrite_count, 1)` 强约束改写真的发生过。
- 加上数值断言（容差 2e-1）确认输出正确（容差宽是因为 dropout RNG 路径不一致）。

#### 8.1.1 setUpClass / tearDownClass 中的 config 调整（实施时发现的必要改动）

测试文件在 `setUpClass` / `tearDownClass` 临时改了两个 config：

1. **`torch._inductor.config.fx_graph_cache = False`** —— 必须关，否则同一进程内 4 个用例之间会因为 inductor FX cache 命中而跳过 `post_grad_passes`，导致 `rewrite_count` 错误地为 0。
2. **`torch_npu._inductor.config.npugraph_trees.disable_cpu_input_check = True`** —— FA v3 TND 路径需要 cpu `actual_seq_qlen/kvlen` 输入，NPU graph 默认会拒绝混设备图，临时关掉这个检查让用例可执行。

这两处都属于"测试基础设施需要的临时关闭"，与生产代码无关；`tearDownClass` 严格还原。

### 8.2 回归
- 跑现有 `test/_inductor/` 全量。
- 跑 IFA v1/v2 既有用例确保未受影响（路径无交集，但作为防回归保险）。

---

## 9. 实施分阶段

| 阶段 | 内容 | 产出 |
|---|---|---|
| P1 | 新建 `fx_passes/_proxy_ops.py`（影子算子注册）+ `fx_passes/fav3_partition_pass.py`（PMP + handler + register 函数）+ 更新 `fx_passes/__init__.py` re-export | **已完成** |
| P2 | 修改 `_inductor/__init__.py` 与 `_inductor/utils.py`：删除 patch、回退格式改动、调用新 register 函数 | **已完成** |
| P3 | (本次不动 `_fa3_graph_handler.py`，现有 RuntimeError 兜底已足够) | — |
| P4 | 写端到端测试 `test/_inductor/test_fav3_partition_pass.py`（4 用例，覆盖 BNSD / TND-no-dropout / TND-dropout / cudagraphs-OFF 早出） | **已完成** |
| P5 | 用户文档：在 `docs/api/` 或 README 增加"FA v3 + dropout + ACLgraph"章节，明示 `config.graph_partition=True` 依赖 | **未完成** |

---

## 10. 兼容性声明

- **PyTorch**：torch 2.9 / 2.10 / 2.11；不支持 2.8 及更早（`POST_GRAD_PATTERNS` / `post_grad_fusion_options` 在更早版本可能不可用，需另行评估）。
- **Python**：与 torch_npu 当前矩阵一致。
- **算子侧**：不依赖任何 op-plugin 改动；若未来在 op-plugin 直接给原 op schema 挂 `cudagraph_unsafe` tag（且业务允许 BNSD 也走 partition），本方案可在保留代理 op 注册的前提下让 PMP 退化为空操作。

---

## 11. 已废弃替代方案备忘

| 方案 | 否决理由 |
|---|---|
| 续 patch `_fx_node_is_input_dependent_cudagraph_unsafe` | 私有 API、跨版本不稳；2.9 上根本没有该函数 |
| 直接 `op._tags.append(Tag.cudagraph_unsafe)` | OpOverload 是单例，会让 BNSD / TND-无 dropout 一起被强制 partition，业务不可接受 |
| 用 `config.custom_should_partition_ops`（2.10+） | 同上：粒度是 op 名，不带输入条件 |
| `register_should_partition_rule`（2.9 内部 API） | 仅 main 分支存在，未进入 2.9 release wheel；2.10/2.11 已移除 |
| `config.post_grad_custom_pre_pass` + `ChainedCustomGraphPass` 自建 chain | 单值 hook 的覆盖问题需要 30 行 chain 工具；且业务上确实存在用户/第三方框架使用此 hook 的场景，被覆盖风险高。PMP dict 容器路线天然规避此风险 |
| `config.joint_custom_pre_pass` | joint 阶段 fwd/bwd 节点混在一起，识别复杂度高且无收益；post-grad 阶段 fwd/bwd 各调一次更自然 |
| 在 `pre_grad_custom_pass` 改写 | IR 未规范化，op 形态不稳定 |
| `register_replacement` 子图替换 | 子图替换语义与"判定+改 target"不匹配，需写 dummy replacement 绕一圈 |
| 完整 `CallFunction(target, Arg(), ..., KeywordArg(...))` 模式 | FA v3 schema 21+ args，模式与 schema 强耦合，schema 演进就要重写；用 `CallFunctionVarArgs` + `extra_check` 解耦 |
