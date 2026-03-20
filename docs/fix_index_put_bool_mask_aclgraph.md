# index_put bool mask 场景下 NPUGraphs 未回退 eager 导致报错

## 背景

在 `torch.compile` + NPUGraphs 后端下，当模型中包含 `index_put` 操作且使用 **bool mask** 作为索引时（如 `tensor[bool_mask] = value`），运行时会触发 `aclnnNonZero` 算子调用并报错。

核心原因是：`index_put` 在 bool mask 场景下，PyTorch 会隐式调用 `.nonzero()` 将 bool mask 转换为整数索引。该操作的输出 shape 依赖于运行时数据（mask 中 True 的个数），属于**动态 shape 算子**，无法被 cudagraph/NPUGraph 正确捕获。

在 GPU 上，PyTorch 的 `get_first_incompatible_cudagraph_node` 函数会检测到这类不兼容节点，并将该子图回退到 eager 模式执行。但 torch_npu 的 `_graph_tree.py` 中通过 `from torch._inductor.utils import get_first_incompatible_cudagraph_node` 导入了该函数，而 torch_npu 对该函数的 patch 没有覆盖到 `_graph_tree` 模块的引用，导致 NPUGraphs 后端仍然使用原始版本，缺少对 bool mask `index_put` 的检测，未能正确回退。

## 修改方案

### 理想方案

在 `torch_npu/__init__.py` 中更早的位置（即在 `_graph_tree` 模块被导入之前）完成对 `get_first_incompatible_cudagraph_node` 的 patch。这样 `_graph_tree` 导入时拿到的就是已经 patch 后的版本。但该方案需要重构 `__init__.py` 中的 patch 初始化顺序和部分模块加载逻辑，改动面较大。

### 当前方案（最小修改）

在 inductor 层的 `torch_npu/_inductor/utils.py` 中，对 `patch_get_first_incompatible_cudagraph_node` 进行扩展：

1. **新增 `_fx_node_is_input_dependent_cudagraph_unsafe` 检测函数**：检查 FX node 是否为 `index_put` 系列算子且输入包含 `torch.bool` / `torch.uint8` 类型的索引，如果是则判定为 cudagraph 不兼容。

2. **扩展 `get_first_incompatible_cudagraph_node` 的 patch 范围**：除了原有的 `torch._inductor.utils`、`torch._inductor.compile_fx`、`torch._dynamo.backends.cudagraphs` 三个模块外，新增对 `torch_npu.utils._graph_tree` 模块的 patch，确保 NPUGraphs 后端的 `check_already_skip_npugraphs` 调用路径也能使用到增强后的检测逻辑。

3. **移除冗余的 `hasattr` 保护**：`compile_fx` 和 `cudagraphs` 模块中该函数始终存在，不需要 `hasattr` 检查。

### 关键代码变更

```python
# torch_npu/_inductor/utils.py

def _fx_node_is_input_dependent_cudagraph_unsafe(fx_node):
    """index_put + bool indices → .nonzero() → 动态 shape → cudagraph 不兼容"""
    target = fx_node.target
    if target in (aten.index_put.default, aten.index_put_.default, aten._unsafe_index_put.default):
        # 检查 indices 中是否包含 bool/uint8 类型
        ...
        return True
    return False

def patch_get_first_incompatible_cudagraph_node():
    def get_first_incompatible_cudagraph_node(gm):
        for node in gm.graph.nodes:
            if _fx_node_is_input_dependent_cudagraph_unsafe(node):  # 新增检测
                return node
            ...

    # patch 到所有使用方
    inductor_utils.get_first_incompatible_cudagraph_node = ...
    compile_fx.get_first_incompatible_cudagraph_node = ...
    cudagraphs.get_first_incompatible_cudagraph_node = ...
    _graph_tree.get_first_incompatible_cudagraph_node = ...  # 新增：覆盖 _graph_tree 的引用
```

## 测试

新增 `test/npu/test_acl_graph_special_op.py`，覆盖以下场景：

- `test_masked_assign_forward`：前向 bool mask 赋值 + relu，验证 compile 与 eager 结果一致
- `test_masked_assign_forward_backward`：前向 bool mask 赋值 + 反向传播，验证梯度正确性
