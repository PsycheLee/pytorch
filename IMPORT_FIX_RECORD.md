# Import 重构修复记录

## 最新 Commit
- **Commit**: `f3af6bd0c`
- **Message**: `[fix]import_fix`
- **日期**: 2026-05-08
- **作者**: cuiduo <cuiduo1@huawei.com>

## 修改的文件（核心）

| 文件 | 改动行数 |
|------|----------|
| `torch_npu/_inductor/__init__.py` | +76 -行 |
| `torch_npu/utils/_dynamo.py` | +137 -行 (重构) |
| `torch_npu/_inductor/utils.py` | -22 行 |
| `torch_npu/_inductor/ascend_npu_ir/npu/npu_inductor_plugin.py` | -2 行 |
| `test/_inductor/test_triton.py` | +6 -行 |

## 涉及的完整文件列表（含 submodule/patch 等）
- `torch_npu/_inductor/__init__.py`
- `torch_npu/_inductor/ir.py`
- `torch_npu/_inductor/utils.py`
- `torch_npu/utils/_dynamo.py`
- `torch_npu/_logging/_internal.py`
- `torch_npu/csrc/core/npu/NPUGraph.cpp`
- `torch_npu/csrc/core/npu/NPUGraph.h`
- `torch_npu/csrc/npu/Graph.cpp`
- `torch_npu/npu/_graph_tree.py`
- `torch_npu/npu/graphs.py`
- `torch_npu/utils/_graph_tree.py`
- 多个 test/npu/ 下的测试文件
- 多个 docs/ 文档文件
- third_party/op-plugin, third_party/torchair/torchair

## 合入其他分支的方法

### 方法1: Cherry-pick
```bash
git cherry-pick f3af6bd0c
```

### 方法2: 导出 patch 后应用
```bash
git format-patch -1 f3af6bd0c -o /path/to/patches/
# 到目标分支:
git am < /path/to/patches/*.patch
```

### 方法3: Merge
```bash
git checkout <目标分支>
git merge f3af6bd0c
```

## 注意事项
- 合入前建议先在目标分支测试编译和基本功能
- 部分 submodule (op-plugin, torchair) 可能需要同步更新
