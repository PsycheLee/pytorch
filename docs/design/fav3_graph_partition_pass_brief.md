# FA v3 Graph Partition Pass 设计简版

> 适用版本：torch_npu 2.9 / 2.10 / 2.11
> 状态：已实现
> 关联模块：`torch_npu/_inductor/fx_passes/`
> 完整版：`fa3_graph_partition_pass_design.md`

---

## 1. 背景

`npu_fusion_attention_v3` / `npu_fusion_attention_grad_v3`（简称 FA v3）在 `input_layout=='TND'` 且 `keep_prob<1`（开启 dropout）的组合下，算子内部走伪随机路径，与 ACLgraph 的捕获语义不兼容；这条路径必须 fallback 到 eager，不能被捕获进 ACLgraph。

之前的实现是 monkey-patch `torch._inductor.utils._fx_node_is_input_dependent_cudagraph_unsafe` 这个 PyTorch 内部私有函数。三个问题：
- **私有 API 不稳定**：函数 2.10 才出现、2.9 没有，跨版本签名/行为可能再变；
- **patch 是进程全局**：影响所有 inductor 编译，无法限定作用域；
- **多入口耦合**：同一函数在 inductor 两个模块各 import 一份，需要双点 patch，未来漏 patch 风险。

本次改造改用 inductor **公开扩展点** —— `POST_GRAD_PATTERNS` + `config.post_grad_fusion_options`（dict 容器，无单值覆盖问题）+ `Tag.cudagraph_unsafe`（公开 Tag），通过注册一个带 tag 的"影子算子"作为 FA v3 的代理，在 post-grad 阶段把命中条件的 FX 节点 target 改写为影子算子，触发 inductor scheduler 的 partition 决策切到 eager。

---

## 2. 整体流程时序图

```mermaid
sequenceDiagram
    participant U as User
    participant DY as Dynamo
    participant AOT as AOTAutograd
    participant PG as post_grad_passes
    participant PMP as _FAV3_PMP
    participant SCH as Scheduler
    participant RT as Runtime

    Note over U,RT: 编译期
    U->>DY: torch.compile(model)(*inputs)
    DY->>AOT: FX trace 完成
    AOT->>PG: 拆出 fwd / bwd graph，分别调
    PG->>PG: 内置 pass_patterns 0..2
    PG->>PMP: dispatch loop 命中 key="fav3_partition"
    PMP->>PMP: find_nodes(call_function, fa_v3.default)
    loop 每个候选 node
        PMP->>PMP: extra_check: cudagraphs ON? TND? keep_prob<1?
        alt 命中
            PMP->>PMP: node.target = npu_custom.*_unsafe
        else 不命中
            PMP-->>PMP: 跳过
        end
    end
    PG->>SCH: lowering / scheduling
    SCH->>SCH: should_partition: Tag.cudagraph_unsafe in target.tags
    SCH-->>RT: 影子节点切到独立 partition (eager)；其余进 ACLgraph

    Note over U,RT: 运行期
    U->>RT: compiled_fn(*inputs)
    RT->>RT: 进入 partition 边界
    RT->>RT: 调 npu_custom.*_unsafe (CompositeExplicitAutograd kernel)
    RT->>RT: 透传到 torch.ops.npu.npu_fusion_attention_v3
    RT->>RT: 原 NPU kernel 执行 FA v3
    RT-->>U: 返回结果
```

---

## 3. 具体实现

### 3.1 类图

```mermaid
classDiagram
    class PatternMatcherPass {
        <<inductor builtin>>
        +patterns: dict
        +pass_name: str
        +apply(graph) int
    }

    class _FAV3_PMP {
        <<module-level singleton>>
        instance of PatternMatcherPass(pass_name="fav3_partition")
    }

    class _proxy_ops {
        <<module>>
        +_LIB: torch.library.Library("npu_custom", "FRAGMENT")
        +PROXY_TARGETS: dict[OpOverload, OpOverload]
        +_clone_schema_under_new_name(orig, new_name)
        +_register_proxy(orig, new_name)
    }

    class fav3_partition_pass {
        <<module>>
        +_FAV3_PMP
        +_make_check_and_handler(target)
        +_register_rule_for(target)
        +register_fav3_partition_pass()
    }

    class POST_GRAD_PATTERNS {
        <<inductor global dict>>
        ["fav3_partition"] = _FAV3_PMP
    }

    class inductor_config {
        <<inductor global config>>
        post_grad_fusion_options["fav3_partition"] = {}
        triton.cudagraphs (bool, 控制早出)
    }

    fav3_partition_pass ..> _proxy_ops : 引用 PROXY_TARGETS
    fav3_partition_pass o-- _FAV3_PMP : 持有
    _FAV3_PMP --> PatternMatcherPass : 实例化
    fav3_partition_pass ..> POST_GRAD_PATTERNS : 注册 _FAV3_PMP
    fav3_partition_pass ..> inductor_config : setdefault fusion_options key
```

### 3.2 新增的文件

```
torch_npu/_inductor/fx_passes/
├── __init__.py               re-export register_fav3_partition_pass
├── _proxy_ops.py             影子算子注册
└── fav3_partition_pass.py    PMP 实例 + handler + register 函数
```

### 3.3 新增的函数接口

#### `_proxy_ops.py`

| 函数 | 作用 |
|---|---|
| `_clone_schema_under_new_name(original_overload, new_unqualified_name) -> str` | 读取原 op 的 schema 字符串，把 `npu::npu_fusion_attention_v3` 这一段 prefix 替换成 `npu_custom::<new_name>`，产出新 schema 字符串。保证参数列表/类型/默认值/返回元组与原 op **逐字一致**。 |
| `_register_proxy(original_overload, new_unqualified_name) -> OpOverload` | 完成单个影子算子的三步注册：① `_LIB.define(schema, tags=[Tag.cudagraph_unsafe])` 声明 schema 并挂 cudagraph_unsafe tag；② `_LIB.impl(name, _kernel, "CompositeExplicitAutograd")` 注册运行时 kernel（透传到原 op）；③ `torch.library.register_fake(name, _kernel, lib=_LIB)` 注册 fake/meta kernel（透传到原 op 的 fake 实现，处理混设备输入）。返回新影子算子的 OpOverload。 |

模块级输出：

| 名字 | 类型 | 作用 |
|---|---|---|
| `_LIB` | `torch.library.Library` | `npu_custom` 命名空间的 FRAGMENT 库句柄；模块级保活避免 GC 注销 |
| `PROXY_TARGETS` | `dict[OpOverload, OpOverload]` | 原 op → 影子 op 的映射，给 `fav3_partition_pass.py` 查找用 |

#### `fav3_partition_pass.py`

| 函数 | 作用 |
|---|---|
| `_make_check_and_handler(target) -> (check, handler)` | 工厂函数：给一个 FA v3 target 生成一对**闭包** `(check, handler)`。`check` 是 `extra_check` 回调，决定是否改写（早出 cudagraphs / normalize_function 取参 / TND+keep_prob<1 判定）；`handler` 在命中时把 `node.target = proxy`。两个闭包共享对 `proxy` 的引用，避免 handler 执行时再做字典查找。 |
| `_register_rule_for(target) -> None` | 调 `_make_check_and_handler` 拿到 `(check, handler)`，再用 `register_graph_pattern(CallFunctionVarArgs(target), extra_check=check, pass_dict=_FAV3_PMP)(handler)` 注册到 PMP。 |
| `register_fav3_partition_pass() -> None` | **唯一对外公开的入口函数**。函数体只剩两行：① `POST_GRAD_PATTERNS["fav3_partition"] = _FAV3_PMP`；② `inductor_config.post_grad_fusion_options.setdefault("fav3_partition", {})`。供 `torch_npu/_inductor/__init__.py` 在 inductor 入口集中调用。幂等。 |

模块级副作用（import 时一次性执行）：

| 副作用 | 作用 |
|---|---|
| `_FAV3_PMP = PatternMatcherPass(pass_name="fav3_partition")` | 创建 PMP 单例 |
| `_register_rule_for(npu_fusion_attention_v3.default)` | 注册前向规则 |
| `_register_rule_for(npu_fusion_attention_grad_v3.default)` | 注册反向规则 |

#### `__init__.py`

re-export `register_fav3_partition_pass`，让 `from torch_npu._inductor.fx_passes import register_fav3_partition_pass` 可用。

#### `torch_npu/_inductor/__init__.py`（修改 wiring）

新增一行调用 `register_fav3_partition_pass()`，与现有 `register_fa_pass()` / `patch_*()` 风格并列；同时删除旧的 `patch_fx_node_is_input_dependent_cudagraph_unsafe()` 调用与 import。
