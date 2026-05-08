# DT 阶段 CI 流水线分析报告

> **PR**: #34971（Ascend/pytorch）  
> **分析目标**: 量化现状耗时 → 识别可持久化/缓存环节 → 提出改进措施 → 总体节省 >50%

---

## 一、入口确认

`ci/access_control_test.py` 是 DT 阶段唯一入口。日志中可直接观察到：

```
options: Namespace(all=False, distributed=False, inductor=True, rank=1, world_size=4, network_ops=False)
```

与文件中 `argparse` 的 CLI 定义完全吻合。主流程如下：

```
access_control_test.py
  └─ TestMgr.load_inductor_ut() / load_core_ut() / load_all_ut()
  └─ TestMgr.exclude_test_files()
  └─ TestMgr.split_test_files(rank, world_size)   # 按节点分片
  └─ exec_ut(cur_test_files)
       └─ run_tests()
            └─ for each test: run_cmd_with_timeout(cmd)  # 【串行】
```

---

## 二、现状执行流分析（含实测耗时）

### 2.1 Inductor 子任务（4 节点，rank=1~4）

| 步骤 | 实测耗时 | 说明 |
|------|---------|------|
| ① Git clone + merge PR | ~8 s | shallow clone + git merge |
| ② CI 工具仓库 clone | ~14 s | ci-tooling 仓库 |
| ③ 代码 diff 计算 | ~8 s | access_control.py 分析变更文件 |
| ④ OBS 下载预构建包 | ~4 min | torch_npu.tar.gz ~37 MB，torch whl ~146 MB，torch_mlir ~60 MB |
| ⑤ pip install 全量依赖 | ~1.5 min | torch、torch_npu、triton、numpy、mypy、onnx 等 |
| ⑥ 测试文件选择 | ~6 s | access_control_test.py 分析 + 分片 |
| ⑦ 测试执行（22 个，串行） | ~18 min | 最慢节点 Part_04 达 31 min |
| **合计（最慢节点）** | **~31 min** | |

> **瓶颈**: 步骤⑦占总时长 **58~68%**；步骤④⑤合计约 **18%**。

### 2.2 ARM A2 通用子任务（3 节点，rank=1~3）

| 步骤 | 实测耗时 | 说明 |
|------|---------|------|
| ① Git clone + merge + submodule init | ~60 s | 含 submodule 初始化 |
| ② CI 工具仓库 clone | ~5 s | |
| ③ OBS 下载 triton-ascend | ~5 min | ~189 MB |
| ④ OBS 下载 torch_npu + torch whl | ~90 s | |
| ⑤ pip install 全量依赖 | ~90 s | |
| ⑥ OBS sync 测试 fixture | ~20 s | |
| ⑦ 测试环境适配脚本 | ~2 min | 路径/环境变量适配 |
| ⑧ 测试执行（25 个，串行） | ~48 min | 最慢节点 Part_01 达 57 min |
| **合计（最慢节点）** | **~57 min** | |

> **瓶颈**: 步骤⑧占总时长 **84%**；步骤③④⑤合计约 **12%**。

### 2.3 整体 DT 阶段耗时（并行节点取最慢值）

| 子任务 | 当前最慢节点耗时 |
|--------|---------------|
| Inductor（4 节点并行） | **31 min** |
| ARM A2（3 节点并行） | **57 min** |
| **DT 阶段总耗时**（两组并行） | **~57 min** |

---

*报告生成时间：2026-05-08*  
*分析数据来源：PR #34971 的 7 份 CI 日志（UT_inductor_Part_01~04，UT_ARM_A2_Part_01~03）*
