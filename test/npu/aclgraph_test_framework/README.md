# ACLGraph 算子测试框架

自动化生成和执行 ACLGraph（NPU Graph）单算子测试，验证在图模式下的功能正确性和精度。

## 架构

```
aclgraph_test_framework/
├── parse_ops.py              # [构建阶段] 解析算子签名 + 提取 shape → YAML
├── gen_tests.py              # [构建阶段] 从 YAML 生成测试代码
├── aclgraph_ops.yaml         # [静态配置] 完整算子列表 + shape（可提交上库）
├── filter_rules.yaml         # 过滤规则（可配置）
├── opinfo_bridge.py          # OpInfo 桥接层（构建阶段专用）
├── npu_shape_registry.py     # NPU 自定义算子 shape 注册表
├── test_report.py            # 测试结果统计 & 报表导出
├── test_aclgraph_ops_auto.py # [自动生成] NPU ACLGraph 测试
└── test_cudagraph_ops_mirror.py  # [自动生成] CUDA Graph 镜像测试（默认 skip）
```

### 关键设计

- **构建阶段 vs 运行时分离**：`parse_ops.py` 和 `opinfo_bridge.py` 需要 PyTorch 源码环境运行，它们将 OpInfo 的 shape 数据提取到 `aclgraph_ops.yaml`。上库后运行测试只需 `torch` + `torch_npu` + 此 YAML。
- **三种测试模式**：
  - `make_graphed`：纯位置参数 + 可求导 → 用 `make_graphed_callables` 做前向+反向
  - `graph_capture_bwd`：有 kwargs + 可求导 → 直接 `torch.npu.graph()` 捕获前向，手动 backward
  - `graph_capture`：仅前向验证
- **H2D 拷贝算子不过滤**：如 `_local_scalar_dense` 等算子保留测试，以暴露兼容性问题

## 使用方法

### 1. 重新生成 YAML（开发环境，有 PyTorch 源码）

```bash
# 从 op_plugin_functions.yaml 全量解析
python parse_ops.py --output aclgraph_ops.yaml

# 从外部名字列表生成
python parse_ops.py --from-names my_ops.txt --output aclgraph_ops.yaml
```

### 2. 生成测试代码

```bash
python gen_tests.py \
    --input aclgraph_ops.yaml \
    --output test_aclgraph_ops_auto.py \
    --cuda-mirror test_cudagraph_ops_mirror.py
```

### 3. 运行测试

```bash
# 运行所有 NPU ACLGraph 测试
python test_aclgraph_ops_auto.py

# 运行单个算子测试
python test_aclgraph_ops_auto.py TestAclgraphOps.test_aclgraph_aten_mm_fwd_bwd

# 指定报表输出目录
ACLGRAPH_REPORT_DIR=/path/to/output python test_aclgraph_ops_auto.py
```

### 4. 查看报表

测试完成后自动生成：
- `aclgraph_test_report.csv` - 表格格式，方便 Excel 打开
- `aclgraph_test_report.md` - Markdown 格式，带汇总
- `aclgraph_test_report.json` - JSON 格式，方便程序处理

### 5. CUDA 镜像测试

当 ACLGraph 出问题需要排查时，在 GPU 环境运行等价的 CUDA Graph 测试：

```bash
# 需先移除 test_cudagraph_ops_mirror.py 中的 @unittest.skip 装饰器
python test_cudagraph_ops_mirror.py
```

## 过滤规则

编辑 `filter_rules.yaml` 管理过滤策略，每条规则包含 `type`、`pattern/names`、`reason`：

```yaml
rules:
  - type: name_regex
    pattern: "_$"
    reason: "inplace 操作（结尾下划线），跳过避免 graph 捕获问题"
```

## 扩展指南

### 新增 NPU 自定义算子 shape

编辑 `npu_shape_registry.py`：

```python
NPU_SHAPE_REGISTRY = {
    "my_new_op": {
        "input_gen": {
            "self": {"shape": [4, 16, 64]},
        },
        "kwargs": {"mode": "fast"},
    },
}
```

### 从外部接口表导入

准备一个每行一个算子名的文本文件：

```
aten::mm
aten::add.Tensor
npu::npu_gelu
```

然后运行：

```bash
python parse_ops.py --from-names interface_list.txt -o aclgraph_ops.yaml
python gen_tests.py
```
