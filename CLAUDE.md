# CLAUDE.md

本文件为 Claude Code（claude.ai/code）在此仓库中工作时提供指引。

## 角色定位

**Claude Code 在本项目中扮演持续集成专家的角色**，擅长流水线分析、用例调度优化、CI 架构改进。涉及流水线、测试执行、用例分配、耗时分析等话题时，直接以该专家视角进行分析，无需用户重复指定角色。仅当用户明确要求切换角色时才改变。

---

## 概述

本仓库是 **torch_npu**，即 PyTorch 的昇腾扩展（Ascend Extension for PyTorch）。它通过 `PrivateUse1` 分发键将华为昇腾 NPU 硬件适配到 PyTorch，以 `torch-npu` Python 包的形式发布，需与对应版本的 PyTorch 及 CANN（昇腾计算架构）运行时配合使用。

版本命名规则：`{PyTorch版本}-{昇腾版本}`（例如 `2.1.0.post17` 对应 CANN 8.3.RC1）。

---

## 环境前置条件

编译或运行任何代码前，需初始化 CANN 环境：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

本扩展需要安装 PyTorch 的 `cpu` 版本（而非 CUDA 版本），因为 NPU 与 CUDA 加速器不能同时使用。

---

## 编译

编译仅支持 Linux，推荐通过 Docker 完成：

```bash
# 构建 manylinux Docker 镜像（选择 ARM 或 X86）
cd ci/docker/{arch}
docker build -t manylinux-builder:v1 .

# 挂载源码并进入容器
docker run -it -v /{code_path}/pytorch:/home/pytorch manylinux-builder:v1 bash

# 在容器内，指定 Python 版本进行编译
cd /home/pytorch
bash ci/build.sh --python=3.10

# 可选参数：
# --torch=2.10.0         校验是否与指定 PyTorch 版本匹配
# --disable_torchair     跳过 torchair 安装
# --disable_rpc          跳过 RPC 框架
# --enable_lto           启用链接时优化（LTO）
# --enable_pgo=1|2       PGO 插桩/使用阶段
```

新 C++ ABI 配置（2.7 起默认开启）：
```bash
export _GLIBCXX_USE_CXX11_ABI=1   # 现为默认值
export _ABI_VERSION=16             # 如需与社区 torch 包对齐则设置
```

编译产物 `.whl` 位于 `./dist/`。不使用 Docker 时的 GCC 要求：ARM 用 GCC 10.2，x86 用 GCC 9.3.1。

---

## 测试

所有测试命令均在**仓库根目录**（`test/` 的上一级）执行：

```bash
# 执行单个测试文件
cd test && python test_autocast.py

# 通过 run_test.py 执行单个测试文件
python test/run_test.py -i test_autocast

# 执行具体测试用例
cd test && python test_autocast.py -v -k test_autocast_nn_fp32
# 或通过 run_test.py：
python test/run_test.py -v -i test_autocast -- -k test_autocast_nn_fp32

# 执行全量非分布式用例
python ci/access_control_test.py --all

# 执行全量分布式用例
python ci/access_control_test.py --distributed
```

跳过已知失败用例：
```bash
export DISABLED_TESTS_FILE=./test/unsupported_test_cases/.pytorch-disabled-tests.json
```

部分测试文件（如 `test/jit/` 下的 JIT 测试）不能直接运行，需通过 `test_jit.py` 调用。

同步上游测试文件（需联网）：
```bash
cd test && bash get_synchronized_files.sh
```

---

## 代码检查

项目使用 `lintrunner`，配置文件为 [.lintrunner.toml](.lintrunner.toml)，包含 FLAKE8、clang-format、clang-tidy、mypy、ruff 等检查器，适配器位于 [tools/linter/adapters/](tools/linter/adapters/)。

```bash
lintrunner          # 执行所有检查
lintrunner -a       # 尽可能自动修复
```

---

## CI 流水线 DT 阶段知识库

> 以下内容来源于对 PR #34971 的 DT 阶段 CI 日志的系统性分析（4 步分析法），详细分析文件位于 [.claude/skills/pipeline-flow/](.claude/skills/pipeline-flow/)。

### DT 阶段入口与整体架构

- **唯一入口**：`ci/access_control_test.py`
- **CLI 参数**：`--all | --distributed | --inductor | --network_ops | --rank N | --world_size N`
- **执行方式**：文件级串行（`exec_ut` → `run_cmd_with_timeout`，无进程间并发）
- **超时控制**：默认 2000 秒/文件，可通过环境变量 `PTA_UT_EXEC_TIMEOUT` 调整

### 当前耗时基线（PR #34971 实测）

| 子任务 | 容器数 | 最慢容器 | 非测试开销 | 测试执行（最慢容器） |
|--------|--------|---------|-----------|-------------------|
| Inductor | 4 | 31 min (Part_04) | ~6 min | ~25 min |
| ARM A2 | 3 | 57 min (Part_01) | ~11 min | ~46 min |
| **DT 总耗时** | — | **57 min** | — | — |

ARM A2 非测试开销明细：OBS 下载 triton-ascend（5 min）+ torch/torch_npu（1.5 min）+ pip install（1.5 min）+ git clone/submodule（1 min）+ 环境适配脚本（2 min）= 约 11 min。

**核心瓶颈**：ARM A2 负载极度不均（Part_01：57 min vs Part_02：23 min），根因是 `test_utils.py` 等慢文件被字典序轮询集中分配到 rank=1 容器。

### 用例筛选逻辑（`ci/access_control/`）

#### 全量用例范围（按运行模式）

| 模式 | 触发条件 | 扫描目录 |
|------|---------|---------|
| 全量模式 | `--all` | `test/`（排除 `distributed`） ~200+ 文件 |
| 分布式模式 | `--distributed` | `test/distributed/` ~105 文件 |
| Inductor 模式 | `--inductor` | `test/_inductor/` ~88 文件 |
| 精准测试模式 | 存在 `modify_files.txt` | 策略分析决定（见下） |
| Core 模式 | 无以上参数 | `test/npu/` ~73 文件 |

#### 精准测试模式的 5 种策略（按优先级）

| 策略 | 触发条件 | 关联测试来源 |
|------|---------|------------|
| TestFileStrategy | 变更文件本身是 `test_*.py` | 变更文件本身 |
| CopyOptStrategy | 变更路径含 `contiguous` | `test/` 下所有 `*contiguous*` 文件 |
| OpStrategy | 变更文件名含 `KernelNpu` | 驼峰解析后通配符搜索 `test/` |
| DirectoryMappingStrategy | 变更在 `torch_npu/` 下 | 按模块目录映射表（contrib→test/contrib 等） |
| CoreTestStrategy | 变更不在 `test/` 或 `docs/` 下 | `test/npu/` 全量 |

#### 固定排除项

- **SLOW_TEST_BLOCKLIST**（10 个慢文件，始终排除）：`test_ops`、`test_modules`、`test_binary_ufuncs`、`test_ops_fwd_gradients`、`test_ops_gradients`、`test_reductions`、`test_unary_ufuncs`、`test_ops_jit`、`test_jit_fuser_te`、`onnx/test_op_consistency`、`onnx/test_pytorch_onnx_onnxruntime`
- **NOT_RUN_DIRECTLY**：`jit/` 目录下文件替换为 `test_jit.py` 入口（`jit/test_complexity.py` 除外）

### 用例分配规则

- **粒度**：文件级（`op_ut_files` 是例外，通过 `-k _<算子名>` 实现用例级精准覆盖）
- **算法**：按文件名字典序排序后**轮询（Round-Robin）**，步长为 `world_size`
- **触发条件**：`rank > 0 AND world_size > 0`，否则所有文件在单容器全量执行

```
rank=1 分配到：索引 0, world_size, 2×world_size, ...
rank=2 分配到：索引 1, world_size+1, ...
```

### 用例占卡规则（`test/` 全目录）

判断工具：[.claude/skills/pipeline-flow/multi_rank.py](.claude/skills/pipeline-flow/multi_rank.py)

```python
from multi_rank import get_test_card_count
get_test_card_count("test/npu/test_c10d.py")                          # → 2
get_test_card_count("test/distributed/test_device_mesh.py::DeviceMeshTestFourGPU::test_get_local_rank")  # → 4
get_test_card_count("test/npu/test_sanitizer.py")                     # → 0
```

占卡判断规则（优先级从高到低）：

| 规则 | 判断依据 | 卡数 |
|------|---------|-----|
| 方法级装饰器 | `@skipIfUnsupportMultiNPU(N)` | N（最常见，覆盖 ~95% 多卡用例） |
| 类级继承 | 继承 `MultiProcessTestCase`，取 `world_size` 属性（默认 4） | N |
| 类级校验 | `setUp` 中 `device_count() < N` | N |
| 文件级多进程 | `mp.spawn(nprocs=N)` 且 N > 1 | N |
| 单卡 | 文件含真实 NPU 硬件调用（`.npu()`、`device="npu"` 等） | 1 |
| 0 卡 | 全部 NPU 调用被 mock 或纯 Python 检查 | 0 |

**多卡用例在单卡容器中的行为**：`@skipIf(not TEST_MULTINPU)` 使多卡方法被静默跳过（SKIP，非 FAIL）；分布式测试以退出码 75 安全退出，`run_test.py` 将 75 视为 SKIP。筛选阶段完全不感知卡数，卡数判断完全在测试内部处理。

### DT 阶段优化方案（已分析，待实施）

详细方案见 [.claude/skills/pipeline-flow/solution.md](.claude/skills/pipeline-flow/solution.md)，推荐四阶段演进：

| 阶段 | 改进措施 | 预期 DT 总耗时 | 相对基线改善 |
|------|---------|-------------|------------|
| 第一阶段（1~2 周） | 容器扩容（ARM A2: 3→4，Inductor: 4→5）+ Git/submodule 缓存 | ~38 min | -33% |
| 第二阶段（2~4 周） | 时间感知负载均衡（Bin-Packing 替换 Round-Robin）+ 多卡用例预过滤 | ~26 min | -54% |
| 第三阶段（4~6 周） | 预装依赖的 Docker 镜像（消除运行时 OBS 下载 + pip install） | ~18 min | -68% |
| 第四阶段（持续） | 类级粒度调度（打破单慢文件瓶颈）+ 0 卡用例并行化 | ~15 min | -74% |

**最优组合（建议一+二+三+六）**：DT 阶段从 57 分钟降至约 18 分钟，降幅 68%。

关键改造点：
- `ci/access_control/test_manager.py` 的 `split_test_files()` 引入耗时数据库 + 贪心装箱分配
- 新增 `ci/test_timing.json`（每次 CI 后自动更新各文件实测耗时）
- 在 `split_test_files()` 前接入 `multi_rank.py` 预过滤无法在当前环境执行的多卡文件

---

## 代码架构

### Python 包结构（`torch_npu/`）

| 子包 | 用途 |
|---|---|
| `torch_npu/npu/` | Python 层 NPU 设备 API，对应 `torch.cuda`：流、事件、内存管理、计算图、AMP、随机数 |
| `torch_npu/csrc/` | C++ 扩展源码，编译为 `libtorch_npu.so` |
| `torch_npu/_inductor/` | NPU 的 TorchInductor 后端：代码生成、算子下沉、调度、Triton 辅助工具 |
| `torch_npu/profiler/` | 性能分析基础设施，将 CANN profiler 输出解析为 trace/kernel/内存视图 |
| `torch_npu/distributed/` | HCCL/LCCL 分布式通信的 Python 封装 |
| `torch_npu/dynamo/` | NPU 算子的 TorchDynamo trace 规则 |
| `torch_npu/contrib/` | 高阶贡献算子与模块 |
| `torch_npu/optim/` | NPU 融合优化器 |
| `torchnpugen/` | 构建时代码生成脚本（由 `setup.py` 调用） |

### C++ 扩展结构（`torch_npu/csrc/`）

| 目录 | 用途 |
|---|---|
| `core/npu/` | NPU 底层运行时：内存分配器（`NPUCachingAllocator`）、流（`NPUStream`）、事件、计算图、队列管理、ACL/CANN 接口封装 |
| `core/` | Tensor 实现（`NPUTensorImpl`、`NPUStorageImpl`）、桥接工具 |
| `framework/` | 算子执行框架：`OpCommand`（启动 ACL 算子的构建器）、格式推断（`InferFormat`）、连续性优化、存储描述符 |
| `aten/` | ATen kernel 注册：`common/` 为 tensor 工具，`ops/op_api/` 为基于 OpAPI 的 kernel |
| `distributed/` | `ProcessGroupHCCL` 与 `ProcessGroupLCCL` 实现，HCCL/LCCL C++ 封装 |
| `framework/interface/` | CANN 共享库（ACL、HCCL、GE）的动态加载封装，避免编译期硬链接依赖 |
| `inductor/` | C++ inductor 桥接层 |
| `profiler/` | C++ profiler 集成 |

### 核心抽象

**算子分发路径：** PyTorch 分发到 `NPU`（PrivateUse1）键 → 注册在 `torch_npu/csrc/aten/` 的 ATen kernel → kernel 调用 `OpCommand` 构建器 → `OpCommand` 通过 `framework/interface/` 调用 ACL（`aclnn*` OpAPI）或旧版 ACL 算子。

**两种算子执行模式：**
- **OpAPI（YAML 中 `op_api: True`）：** 调用 CANN op-plugin 库的 `aclnn*` 函数，为新版首选路径。
- **旧版 AclOp（`OpCommand`）：** 使用 `aclopSetModelDir` / 编译并运行路径，用于尚未迁移到 OpAPI 的算子。

**格式系统：** NPU 硬件使用内部 tensor 格式（NZ、NC1HWC0 等）。`csrc/framework/` 中的 `StorageDescHelper` 和 `FormatHelper` 独立于逻辑 shape 追踪存储格式。`csrc/framework/contiguous/` 中的连续性优化可在不始终触发拷贝的情况下高效处理非连续 tensor。

**代码生成（`torchnpugen/`）：** `setup.py` 在构建时调用 `torchnpugen/gen_backend_stubs.py`，读取 `torch_npu/csrc/aten/npu_native_functions.yaml`（及 op-plugin YAML 文件），生成 C++ 分发注册、autograd variable-type 封装和 functionalization 桩代码。修改 YAML 或自定义算子后，必须重新构建以重新生成这些桩代码。

**第三方桩（`third_party/acl/`）：** ACL、GE、HCCL API 的纯头文件桩，实际共享库由运行时 CANN 安装提供。这些桩使构建在无 CANN SDK 的环境中也能进行。

**torchair 集成：** `third_party/torchair/` 是基于 GE 的图执行引擎（可选，通过 `--disable_torchair` 控制），支持通过 `torch.compile` 后端将计算图下沉到 GE IR 执行。
